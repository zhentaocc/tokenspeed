# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""EAGLE-Harness offline verify width tables (prototypes, off by default).

``TOKENSPEED_EAGLE_HARNESS_W_TABLE`` caps each round's verify width per
(live batch size, mean cached length): a JSON object (inline, or a file's
path) ``{"step": 1024, "caps": {"BS": [W_0, W_1, ...], ...}}``, where
``W_k`` caps rounds whose mean cached length falls in ``[k * step,
(k + 1) * step)`` (the last entry covers longer ones) and the entry with the
largest ``BS`` not above the batch applies (no cap below the first). The
round's context resolution is the cost data's interval
(``cache_length_step``): each cost interval reads the table at its middle.

``TOKENSPEED_EAGLE_HARNESS_TOKEN_BUDGET`` caps each batch size's verify at
the widest verify graph whose rows (batch size x width) fit the budget ``T``
(the narrowest graph when none fits); ``auto`` takes ``T`` from the cost
data (:func:`cost_knee`).

Both only lower the device policy's choice (the least of every cap source
applies). The module's CLI builds the table from the cost data and logged
acceptance curves (``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS``), and prints the
token budget knee and the batch size from which speculation loses to plain
decoding (given server logs of both).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from dataclasses import dataclass

from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
    BatchCost,
    load_cost_data,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.measurement import (
    verify_graph_widths,
)

__all__ = [
    "WTable",
    "cost_knee",
    "parse_w_table",
    "token_budget_caps",
    "w_table_caps",
]


@dataclass(frozen=True)
class WTable:
    """Verify width caps per batch size (sorted ``rows``' first batch size)
    and mean cached length bucket of ``step`` tokens."""

    step: int
    rows: tuple[tuple[int, tuple[int, ...]], ...]

    def widths(self, bs: int) -> tuple[int, ...] | None:
        """The caps per context bucket of ``bs`` requests (None: no cap)."""
        found = None
        for first_bs, widths in self.rows:
            if first_bs > bs:
                break
            found = widths
        return found


def parse_w_table(spec: str) -> WTable | None:
    """``TOKENSPEED_EAGLE_HARNESS_W_TABLE``: inline JSON or a JSON file's
    path (empty: none).

    Raises:
        ValueError: The table is not ``{"step": S, "caps": {"BS": [W, ...]}}``
            with ``S``, ``BS`` and every ``W`` at least 1.
    """
    spec = spec.strip()
    if not spec:
        return None
    if not spec.startswith("{"):
        with open(spec) as f:
            spec = f.read()
    data = json.loads(spec)
    step = int(data.get("step", 0))
    caps = data.get("caps")
    if step < 1 or not isinstance(caps, dict) or not caps:
        raise ValueError("verify width table: needs step >= 1 and caps {BS: [W, ...]}")
    rows = []
    for bs, widths in caps.items():
        widths = tuple(int(w) for w in widths)
        if int(bs) < 1 or not widths or min(widths) < 1:
            raise ValueError(f"verify width table: batch {bs}: needs BS >= 1, W >= 1")
        rows.append((int(bs), widths))
    return WTable(step=step, rows=tuple(sorted(rows)))


def _interval_middle(interval: int, step: int) -> int:
    """A cost interval's middle cached length: begin_round's interval of a
    mean cached length ``L`` is ``clamp(L // step - 1, 0, n - 1)``, so
    interval 0 holds ``[0, 2 step)`` and interval ``i`` ``[(i + 1) step,
    (i + 2) step)``."""
    return step if interval == 0 else (2 * interval + 3) * step // 2


def w_table_caps(
    table: WTable,
    max_bs: int,
    verify_num: int,
    cost_steps: list[int],
    cost_intervals: list[int],
) -> list[list[int]]:
    """``table`` per live batch size 0..max_bs and cost interval (the most
    any batch size's cost data has): ``cost_steps[bs - 1]`` and
    ``cost_intervals[bs - 1]`` are batch size ``bs``'s cost data's
    ``cache_length_step`` and interval count."""
    num_intervals = max(cost_intervals)
    caps = [[verify_num] * num_intervals]
    for bs in range(1, max_bs + 1):
        widths = table.widths(bs)
        row = []
        for interval in range(num_intervals):
            if widths is None:
                row.append(verify_num)
                continue
            # Intervals past the batch's cost data never run (begin_round clamps).
            i = min(interval, cost_intervals[bs - 1] - 1)
            bucket = _interval_middle(i, cost_steps[bs - 1]) // table.step
            row.append(min(widths[min(bucket, len(widths) - 1)], verify_num))
        caps.append(row)
    return caps


def token_budget_caps(
    budget: int, max_bs: int, verify_num: int, *, full_only: bool = False
) -> list[int]:
    """Each live batch size's (0..max_bs) verify cap under a ``budget`` of
    verify rows: its widest verify graph within it, else its narrowest."""
    caps = [verify_num]
    for bs in range(1, max_bs + 1):
        widths = verify_graph_widths(bs, verify_num, full_only=full_only)
        fits = [w for w in widths if bs * w <= budget]
        caps.append(min(max(fits) if fits else widths[0], verify_num))
    return caps


def _verify_points(cost: BatchCost, interval: int) -> list[tuple[int, float]]:
    """(width, target cost in ms) at the measured widths."""
    target = cost.intervals[min(interval, len(cost.intervals) - 1)][0]
    return [(i + 1, v / 1000.0) for i, v in zip(target.index, target.value)]


def cost_knee(
    cost_data: dict[int, BatchCost], interval: int = 0, fraction: float = 0.5
) -> int:
    """The verify rows (batch size x width) from which the target's cost
    grows linearly: the least segment start (between two measured widths of
    a measured batch) from which every segment's cost per row is at least
    ``fraction`` of the linear slope (the median per-row cost of segments
    from 256 rows, else of the widest ones)."""
    segments = []
    for bs, cost in cost_data.items():
        points = _verify_points(cost, interval)
        # Widths below the narrowest graph forward its rows: no segment.
        window = max(w for w, _ in points)
        narrowest = verify_graph_widths(bs, window, full_only=False)[0]
        points = [(bs * w, ms) for w, ms in points if w >= narrowest]
        points = sorted({rows: ms for rows, ms in points}.items())
        for (r1, c1), (r2, c2) in zip(points, points[1:]):
            if r2 > r1:
                segments.append((r1, (c2 - c1) / (r2 - r1)))
    if not segments:
        raise ValueError("cost knee: the cost data has no two verify widths")
    wide = [s for r, s in segments if r >= 256] or [
        s for r, s in sorted(segments)[-max(1, len(segments) // 4) :]
    ]
    slope = statistics.median(wide)
    starts = sorted({r for r, _ in segments})
    for start in starts:
        if all(s >= fraction * slope for r, s in segments if r >= start):
            return start
    return starts[-1]


def resolve_token_budget(spec: str, cost_data: dict[int, BatchCost]) -> int:
    """``TOKENSPEED_EAGLE_HARNESS_TOKEN_BUDGET``: rows, ``auto`` (the cost
    data's :func:`cost_knee`) or empty / 0 (none: 0)."""
    spec = spec.strip().lower()
    if spec in ("", "0", "off"):
        return 0
    if spec == "auto":
        return cost_knee(cost_data)
    budget = int(spec)
    if budget < 1:
        raise ValueError(f"verify token budget {spec!r}: rows >= 1, auto or off")
    return budget


# ---------------------------------------------------------------- offline tool

_ACCEPT = re.compile(r"bs(\d+) w(\d+) (\d+)r(?: ([\d.]+)ms)?(?: (\d+)q \[([^\]]*)\])?")
_DECODE = re.compile(
    r"Decode batch.*?#running-req: (\d+).*?gen throughput \(token/s\): ([\d.]+)"
)


def parse_accept_logs(paths: list[str]) -> dict[int, dict[int, dict]]:
    """The last ``EAGLE-Harness accept curves`` line of each log, merged
    (rounds-weighted): cost batch size -> verify width -> {rounds, ms,
    requests, al: {w: actual accepted length}}."""
    merged: dict[int, dict[int, dict]] = {}
    for path in paths:
        last = None
        with open(path, errors="replace") as f:
            for line in f:
                if "EAGLE-Harness accept curves:" in line:
                    last = line.split("accept curves:", 1)[1]
        if last is None:
            continue
        for part in last.split("|"):
            m = _ACCEPT.search(part)
            if m is None:
                continue
            bs, width, rounds = int(m[1]), int(m[2]), int(m[3])
            ms = float(m[4]) if m[4] else 0.0
            requests = int(m[5]) if m[5] else 0
            al = {}
            for item in (m[6] or "").split():
                w, actual = item.split(":")[0], item.split(":")[1].split("/")[0]
                al[int(w)] = float(actual)
            e = merged.setdefault(bs, {}).setdefault(
                width, {"rounds": 0, "ms_sum": 0.0, "requests": 0, "al_sum": {}}
            )
            e["rounds"] += rounds
            e["ms_sum"] += ms * rounds
            e["requests"] += requests
            for w, a in al.items():
                e["al_sum"][w] = e["al_sum"].get(w, 0.0) + a * requests
    for widths in merged.values():
        for e in widths.values():
            e["ms"] = e["ms_sum"] / e["rounds"] if e["rounds"] else 0.0
            e["al"] = {
                w: s / e["requests"] for w, s in e["al_sum"].items() if e["requests"]
            }
    return merged


def _interp(points: dict[int, float], w: int) -> float | None:
    """``points`` at ``w``, linear between the measured widths."""
    if w in points:
        return points[w]
    keys = sorted(points)
    lo = [k for k in keys if k < w]
    hi = [k for k in keys if k > w]
    if not lo or not hi:
        return None
    a, b = lo[-1], hi[0]
    return points[a] + (points[b] - points[a]) * (w - a) / (b - a)


def build_w_table(
    cost_data: dict[int, BatchCost],
    accept: dict[int, dict[int, dict]],
    verify_num: int,
    table_step: int,
    max_context: int,
    min_rounds: int = 20,
) -> tuple[dict, dict]:
    """Per measured batch size with acceptance curves and context bucket:
    the verify graph width with the most accepted tokens per round time.
    A round at width ``W`` and interval ``I`` takes its measured host time
    at the calibration's width (``W`` when measured, else the widest one
    measured) plus the target cost's difference from that width at the
    calibration's interval (0) to ``W`` at ``I``; its accepted length is the
    widest measured verify's counterfactual at ``W``.

    Returns:
        The table (``TOKENSPEED_EAGLE_HARNESS_W_TABLE``'s JSON) and each
        entry's scores for the report."""
    caps, report = {}, {}
    for bs in sorted(accept):
        cost = cost_data.get(bs)
        if cost is None:
            continue
        measured = {w: e for w, e in accept[bs].items() if e["rounds"] >= min_rounds}
        curves = [w for w, e in accept[bs].items() if e.get("al")]
        if not measured or not curves:
            continue
        # The widest well-measured curve; wider widths from the wider curves.
        al = {}
        for w in sorted(curves, key=lambda w: (w in measured, w)):
            al.update(accept[bs][w]["al"])
        ref = max(measured)
        widths = verify_graph_widths(bs, verify_num, full_only=False)
        step = cost.cache_length_step
        row, scores = [], []
        for k in range(max(1, -(-max_context // table_step))):
            ctx = k * table_step + table_step // 2
            interval = min(max(ctx // step - 1, 0), len(cost.intervals) - 1)
            v0 = dict(_verify_points(cost, 0))
            vi = dict(_verify_points(cost, interval))
            best, best_score, entry = None, -1.0, {}
            for w in widths:
                a = _interp(al, w)
                base_w = w if w in measured else ref
                vw0, vwi, vb0 = _interp(v0, w), _interp(vi, w), _interp(v0, base_w)
                if a is None or vw0 is None or vwi is None or vb0 is None:
                    continue
                ms = measured[base_w]["ms"] + (vwi - vb0)
                score = a / ms
                entry[w] = (round(a, 3), round(ms, 2), round(1000 * score * bs, 1))
                if score > best_score:
                    best, best_score = w, score
            if best is None:
                break
            row.append(best)
            scores.append(entry)
        if row:
            caps[str(bs)] = row
            report[bs] = scores
    return {"step": table_step, "caps": caps}, report


def parse_decode_logs(paths: list[str]) -> dict[int, list[float]]:
    """Generation throughput per running requests over server logs'
    ``Decode batch`` lines (median per batch)."""
    seen: dict[int, list[float]] = {}
    for path in paths:
        with open(path, errors="replace") as f:
            for line in f:
                m = _DECODE.search(line)
                if m and float(m[2]) > 0:
                    seen.setdefault(int(m[1]), []).append(float(m[2]))
    return seen


def spec_threshold(
    spec: dict[int, list[float]],
    plain: dict[int, list[float]],
    buckets: tuple[int, ...] = (8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256),
) -> tuple[int | None, list[tuple[int, float, float]]]:
    """The least batch bucket from which plain decoding's median throughput
    beats speculation's in every later bucket, and the per-bucket medians
    (bucket b holds running requests in ``(previous bucket, b]``)."""
    rows = []
    for i, b in enumerate(buckets):
        lo = buckets[i - 1] if i else 0
        s = [t for n, ts in spec.items() if lo < n <= b for t in ts]
        p = [t for n, ts in plain.items() if lo < n <= b for t in ts]
        if len(s) >= 3 and len(p) >= 3:
            rows.append((b, statistics.median(s), statistics.median(p)))
    threshold = None
    for i, (b, _, _) in enumerate(rows):
        if all(p > s for _, s, p in rows[i:]):
            threshold = (rows[i - 1][0] + 1) if i else 1
            break
    return threshold, rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cost-dir", required=True, help="measure_run's <run-dir>/cost")
    ap.add_argument(
        "--accept-log", nargs="*", default=[], help="ACCEPT_STATS server logs"
    )
    ap.add_argument("--spec-log", nargs="*", default=[], help="speculative server logs")
    ap.add_argument(
        "--plain-log", nargs="*", default=[], help="non-speculative server logs"
    )
    ap.add_argument("--verify-num", type=int, default=16)
    ap.add_argument("--table-step", type=int, default=1024)
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--out", default="", help="write the W table JSON here")
    a = ap.parse_args(argv)
    cost_data = load_cost_data(a.cost_dir)
    print(f"B: token budget knee (interval 0) = {cost_knee(cost_data)} rows")
    for b in (cost_knee(cost_data), 128, 256, 512):
        caps = token_budget_caps(b, 256, a.verify_num)
        edges = [f"{bs}:{caps[bs]}" for bs in range(1, 257) if caps[bs] != caps[bs - 1]]
        print(f"   T={b}: VERIFY_CAP equivalent {','.join(edges) or '-'}")
    if a.accept_log:
        accept = parse_accept_logs(a.accept_log)
        table, report = build_w_table(
            cost_data, accept, a.verify_num, a.table_step, a.max_context
        )
        print("A: W table", json.dumps(table))
        for bs, scores in report.items():
            print(
                f"   bs{bs}: "
                + " | ".join(
                    f"k{k}:"
                    + ",".join(f"w{w}={v[0]}/{v[1]}ms/{v[2]}t/s" for w, v in e.items())
                    for k, e in enumerate(scores)
                    if k in (0, 1, 3, 7, 15)
                )
            )
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w") as f:
                json.dump(table, f)
    if a.spec_log and a.plain_log:
        threshold, rows = spec_threshold(
            parse_decode_logs(a.spec_log), parse_decode_logs(a.plain_log)
        )
        print(f"C: plain decoding wins from {threshold} requests")
        for b, s, p in rows:
            print(f"   <= {b:3d} requests: spec {s:7.0f} plain {p:7.0f} tok/s")


if __name__ == "__main__":
    main()
