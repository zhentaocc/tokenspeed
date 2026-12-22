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

"""EAGLE-Harness round costs: what one serving round costs, timed on
serving's own rounds, which the online verify width controller
(:mod:`online_w`) prices each verify cap with.

A round is one cycle of the forward's stream, from a decode forward's start
to the next one's::

    cycle(w, D) = F_w(ctx) + D * dep(ctx)

``F_w``: the verify forward at graph width ``w`` (rows per request) and all
the cycle runs whatever the depth (the draft's first step, the sampler, the
output copies, the finalize, the host's gap); ``dep``: one draft depth;
``D``: the depths the round drafts; ``ctx``: the batch's mean context
length. Each is a line ``a + b * ctx / 1000`` (milliseconds), per key: the
decode graph's padded batch, or an eager decode's batch size. A W=0 round
costs ``F_1``: its one-row verify and K/V-only first draft step, no depth.

The terms are fitted (:func:`fit_round_costs`) from the rounds a serving
engine times (:class:`RoundTimer`, ``TOKENSPEED_EAGLE_HARNESS_W_POLICY=sweep``,
which ``measure_run``'s round pass runs: every verify cap in turn, same
backends, graphs and sampler as serving), not from per-stage
microbenchmarks: those miss the cycle's fixed part (the first draft step,
sampler and copies, 1 to 11 ms on MI355X) and price a draft step's
attention two to ten times too steep at long contexts. On a shared host
another job slows stretches of rounds two to five times: the fit leaves out
a round whose depths' times spread (its W=0 neighbours too), and a key's
line far off its neighbours'.

``<speculative-data-path>/cost/round_costs.json``::

    {"version": 1, "window": 16,
     "graph": {"<bs>": entry, ...}, "eager": {"<bs>": entry, ...},
     "cf": {"<C>": ratio, ...}}

    entry: {"verify": {"<w>": [a, b], ...}, "depth": [a, b] or null,
            "caps": {"<C>": {"depth": mean depth, "mix": {"<w>": share}}},
            "samples": rounds fitted}

``caps``: the measured rounds' depth and verify graph widths per verify cap
(the online controller's priors), ``cf``: the accepted length a cap's own
rounds reach over what a wider cap's rounds accept within their first ``C``
ranks (its counterfactual's bias).
"""

from __future__ import annotations

import bisect
import collections
import json
import logging
import os
import statistics
import time
from collections.abc import Iterable

import torch

__all__ = [
    "ROUND_COSTS_FILE",
    "RoundCosts",
    "RoundTimer",
    "fit_round_costs",
    "load_round_costs",
    "read_round_samples",
    "write_round_costs",
]

logger = logging.getLogger(__name__)

ROUND_COSTS_FILE = "round_costs.json"
_VERSION = 1
# A fitted line needs this many samples: per-depth times, and rounds per width.
_MIN_DEPTH_SAMPLES = 20
_MIN_WIDTH_SAMPLES = 10
# Rounds whose host gap exceeds this (ms) stalled on something else.
_MAX_GAP_MS = 5.0
# A round whose slowest depth exceeds its median depth by this factor was
# disturbed (another job on the host or device): its depths run the same
# kernels at one context.
_DISTURBED_DEPTH = 1.3
# A key's line further than this off the line between its held neighbours
# (at the anchor contexts) was measured while disturbed: dropped.
_OFF_NEIGHBOURS = 0.15
_ANCHOR_CTX = (1000.0, 4000.0)


def _line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """``(a, b)`` of ``y = a + b * x / 1000`` by least squares, refitted
    three times without the points beyond four scaled MADs; the median
    (``b = 0``) when ``x`` spans under 500."""
    x = [v / 1000.0 for v in xs]
    keep = list(range(len(ys)))
    a = b = 0.0
    for _ in range(3):
        kx = [x[i] for i in keep]
        ky = [ys[i] for i in keep]
        if max(kx) - min(kx) < 0.5:
            a, b = statistics.median(ky), 0.0
        else:
            mx, my = statistics.fmean(kx), statistics.fmean(ky)
            sxx = sum((v - mx) ** 2 for v in kx)
            b = sum((u - mx) * (v - my) for u, v in zip(kx, ky)) / sxx
            a = my - b * mx
        res = [ys[i] - (a + b * x[i]) for i in range(len(ys))]
        kres = [res[i] for i in keep]
        med = statistics.median(kres)
        mad = statistics.median(abs(r - med) for r in kres) + 1e-6
        new = [i for i in range(len(ys)) if abs(res[i]) < 4 * 1.4826 * mad]
        if len(new) < 2:
            break
        keep = new
    return a, b


class RoundCosts:
    """Fitted round costs (``round_costs.json``), read per key: a key the
    file does not hold reads the line between its nearest held keys of its
    kind (graph or eager); a kind with no entry reads the other kind's.
    Past the keys holding a width (a large batch's measured rounds rarely
    verify the window: its device policy verifies narrower), the width
    reads the key's own nearest width scaled by the two widths' ratio at the
    last key holding both, else the nearest key's line."""

    def __init__(self, data: dict) -> None:
        if data.get("version") != _VERSION:
            raise ValueError(
                f"EAGLE-Harness round costs version {data.get('version')}, "
                f"expected {_VERSION}"
            )
        self.data = data
        self.window = data.get("window")
        self.cf = {int(c): float(r) for c, r in data.get("cf", {}).items()}
        self._kinds = {}
        for kind in ("graph", "eager"):
            entries = {int(k): v for k, v in data.get(kind, {}).items()}
            self._kinds[kind] = entries

    def _entries(self, graph: bool) -> dict[int, dict]:
        entries = self._kinds["graph" if graph else "eager"]
        return entries or self._kinds["eager" if graph else "graph"]

    def _term(self, key: int, graph: bool, pick) -> tuple[float, float] | None:
        """``pick(entry)``'s line at ``key``, interpolated linearly in the key."""
        held = sorted(k for k, e in self._entries(graph).items() if pick(e))
        if not held:
            return None
        entries = self._entries(graph)
        i = bisect.bisect_left(held, key)
        if i < len(held) and held[i] == key:
            return tuple(pick(entries[key]))
        if i == 0 or i == len(held):
            return tuple(pick(entries[held[min(i, len(held) - 1)]]))
        lo, hi = held[i - 1], held[i]
        t = (key - lo) / (hi - lo)
        (a0, b0), (a1, b1) = pick(entries[lo]), pick(entries[hi])
        return a0 + t * (a1 - a0), b0 + t * (b1 - b0)

    def _held(self, graph: bool, width: int) -> list[int]:
        entries = self._entries(graph)
        return sorted(k for k, e in entries.items() if str(width) in e["verify"])

    def _verify_line(self, key: int, graph: bool, ctx: float, width: int) -> float:
        line = self._term(key, graph, lambda e: e["verify"].get(str(width)))
        return line[0] + line[1] * ctx / 1000.0

    def verify(self, key: int, graph: bool, ctx: float, width: int) -> float | None:
        """``F_width`` (ms) at mean context ``ctx`` (None: never measured)."""
        held = self._held(graph, width)
        if not held:
            return None
        if held[0] <= key <= held[-1]:
            return self._verify_line(key, graph, ctx, width)
        edge = held[-1] if key > held[-1] else held[0]
        widths = self._entries(graph)[edge]["verify"]
        for ref in sorted((int(w) for w in widths), key=lambda w: abs(w - width)):
            ref_held = self._held(graph, ref)
            if ref == width or not ref_held[0] <= key <= ref_held[-1]:
                continue
            base = self._verify_line(edge, graph, ctx, ref)
            if base > 0:
                ratio = self._verify_line(edge, graph, ctx, width) / base
                return self._verify_line(key, graph, ctx, ref) * ratio
        return self._verify_line(key, graph, ctx, width)

    def depth(self, key: int, graph: bool, ctx: float) -> float | None:
        """One draft depth (ms) at mean context ``ctx``."""
        line = self._term(key, graph, lambda e: e.get("depth"))
        return None if line is None else line[0] + line[1] * ctx / 1000.0

    def cycle(
        self, key: int, graph: bool, ctx: float, width: int, depths: float
    ) -> float | None:
        verify = self.verify(key, graph, ctx, width)
        depth = self.depth(key, graph, ctx)
        if verify is None or depth is None:
            return None
        return verify + depths * depth

    def prior(self, key: int, graph: bool, cap: int) -> dict | None:
        """The nearest held key's measured ``{"depth", "mix"}`` at ``cap``."""
        entries = self._entries(graph)
        held = [k for k, e in entries.items() if str(cap) in e.get("caps", {})]
        if not held:
            return None
        nearest = min(held, key=lambda k: (abs(k - key), -k))
        return entries[nearest]["caps"][str(cap)]

    def widths(self, key: int, graph: bool) -> set[int]:
        """The verify widths some key of the kind holds."""
        return {int(w) for e in self._entries(graph).values() for w in e["verify"]}


def load_round_costs(cost_dir: str) -> RoundCosts | None:
    """``<cost_dir>/round_costs.json`` (None: none)."""
    path = os.path.join(cost_dir, ROUND_COSTS_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return RoundCosts(json.load(f))


def write_round_costs(cost_dir: str, fitted: dict) -> str:
    """Write (merge into the existing file: a key measured again replaces
    its entry, the others stay) ``fitted`` (:func:`fit_round_costs`)."""
    path = os.path.join(cost_dir, ROUND_COSTS_FILE)
    data = {"version": _VERSION, "graph": {}, "eager": {}, "cf": {}}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old.get("version") == _VERSION:
            data = old
    for kind in ("graph", "eager"):
        data.setdefault(kind, {}).update(fitted.get(kind, {}))
    data.setdefault("cf", {}).update(fitted.get("cf", {}))
    if fitted.get("window") is not None:
        data["window"] = fitted["window"]
    os.makedirs(cost_dir, exist_ok=True)
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return path


def read_round_samples(paths: Iterable[str]) -> list[dict]:
    """The records of :class:`RoundTimer` files."""
    records = []
    for path in paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    return records


def _disturbed(rounds: list[dict]) -> list[bool]:
    """Per round in timing order: was it disturbed? A round of two or more
    depths by their spread (``_DISTURBED_DEPTH``); another (W=0, one depth)
    if the nearest such round on either side was."""
    own = [
        (
            max(r["ds"]) > _DISTURBED_DEPTH * statistics.median(r["ds"])
            if not r["skip"] and len(r["ds"]) > 1
            else None
        )
        for r in rounds
    ]
    out = list(own)
    for order in (range(len(own)), range(len(own) - 1, -1, -1)):
        last = False
        for i in order:
            if own[i] is not None:
                last = own[i]
            elif last:
                out[i] = True
    return [bool(x) for x in out]


def round_samples(records: Iterable[dict]) -> list[dict]:
    """The timed rounds a cycle fit reads: decode rounds (no prefill, no
    joined request) whose host gap is short and that were not disturbed
    (:func:`_disturbed`), of their padded batch's live size on a graph; a
    W=0 round's own one-row verify (K/V only) as width 1."""
    rounds = [r for r in records if r.get("t") == "r"]
    out = []
    for r, disturbed in zip(rounds, _disturbed(rounds)):
        if disturbed or r["ext"] or r["joined"] != r["bs"] or r["bs"] == 0:
            continue
        if r["gap"] > _MAX_GAP_MS or (r["graph"] and r["bs"] != r["key"]):
            continue
        if r["skip"]:
            if not r["kv"]:
                continue
            width, depths = 1, []
        else:
            width, depths = r["vw"], r["ds"]
        if width <= 0:
            continue
        out.append(
            dict(
                key=r["key"],
                graph=r["graph"],
                ctx=r["ctx"],
                width=width,
                depth=len(depths),
                ds=depths,
                cycle=r["cycle"],
                cap=r.get("cap"),
                vcap=r.get("vcap"),
            )
        )
    return out


def fit_round_costs(records: list[dict]) -> dict:
    """Fit round costs (the ``round_costs.json`` layout, see the module) from
    :class:`RoundTimer` records: per key, ``dep`` from every per-depth time,
    and ``F_w`` from each round's cycle less its depths; a key's line far off
    its neighbours' (:func:`_drop_off_neighbours`) is dropped."""
    samples = round_samples(records)
    by_key = collections.defaultdict(list)
    for s in samples:
        by_key[(s["key"], s["graph"])].append(s)
    fitted = {"graph": {}, "eager": {}, "cf": {}}
    for header in (r for r in records if r.get("t") == "h"):
        fitted["window"] = header.get("window")
    for (key, graph), rows in sorted(by_key.items()):
        dx = [s["ctx"] for s in rows for _ in s["ds"]]
        dy = [d for s in rows for d in s["ds"]]
        if len(dy) < _MIN_DEPTH_SAMPLES:
            continue
        entry = {"depth": list(_line(dx, dy)), "verify": {}, "caps": {}}
        for width, n in collections.Counter(s["width"] for s in rows).items():
            if n < _MIN_WIDTH_SAMPLES:
                continue
            sel = [s for s in rows if s["width"] == width]
            entry["verify"][str(width)] = list(
                _line(
                    [s["ctx"] for s in sel],
                    [s["cycle"] - sum(s["ds"]) for s in sel],
                )
            )
        if not entry["verify"]:
            continue
        caps = collections.defaultdict(lambda: {"depths": [], "widths": []})
        for s in rows:
            if s["cap"] and s["width"] != 1:
                caps[s["cap"]]["depths"].append(s["depth"])
            if s["vcap"] and s["width"] != 1:
                caps[s["vcap"]]["widths"].append(s["width"])
        for cap, seen in caps.items():
            if not seen["depths"] or not seen["widths"]:
                continue
            mix = collections.Counter(seen["widths"])
            entry["caps"][str(cap)] = {
                "depth": statistics.fmean(seen["depths"]),
                "mix": {str(w): n / len(seen["widths"]) for w, n in mix.items()},
            }
        entry["samples"] = len(rows)
        fitted["graph" if graph else "eager"][str(key)] = entry
    for kind in ("graph", "eager"):
        _drop_off_neighbours({int(k): e for k, e in fitted[kind].items()})
    fitted["cf"] = _fit_cf(records)
    return fitted


def _drop_off_neighbours(entries: dict[int, dict]) -> None:
    """Drop, worst first, each key's line (a width's, the depth's) further
    than ``_OFF_NEIGHBOURS`` off the line between its held neighbours at an
    anchor context: the key then reads between them. A dropped depth is
    ``None``."""

    def at(line, ctx):
        return line[0] + line[1] * ctx / 1000.0

    terms = [
        (lambda e, w=w: e["verify"].get(w), lambda e, w=w: e["verify"].pop(w))
        for w in sorted({w for e in entries.values() for w in e["verify"]}, key=int)
    ]
    terms.append((lambda e: e["depth"], lambda e: e.update(depth=None)))
    for pick, drop in terms:
        while True:
            held = sorted(k for k, e in entries.items() if pick(e))
            worst, key = _OFF_NEIGHBOURS, None
            for lo, k, hi in zip(held, held[1:], held[2:]):
                t = (k - lo) / (hi - lo)
                for ctx in _ANCHOR_CTX:
                    ref = (1 - t) * at(pick(entries[lo]), ctx)
                    ref += t * at(pick(entries[hi]), ctx)
                    off = abs(at(pick(entries[k]), ctx) / ref - 1) if ref > 0 else 0
                    if off > worst:
                        worst, key = off, k
            if key is None:
                break
            drop(entries[key])


def _fit_cf(records: list[dict]) -> dict[str, float]:
    """Per cap ``C`` below the widest: the mean accepted length its own
    rounds reach over the widest cap's rounds' within their first ``C``
    ranks (the sweep interleaves the caps, so both see the same requests)."""
    caps = None
    for r in records:
        if r.get("t") == "h":
            caps = r["caps"]
    if not caps:
        return {}
    widest = max(caps)
    direct = collections.defaultdict(list)
    cf = collections.defaultdict(list)
    for r in records:
        if r.get("t") != "a" or r["bs"] <= 0:
            continue
        for i, cap in enumerate(caps):
            if r["cap"] == cap:
                direct[cap].append(r["sums"][i] / r["bs"])
            elif r["cap"] == widest and cap < widest:
                cf[cap].append(r["sums"][i] / r["bs"])
    out = {}
    for cap in caps:
        if (
            len(direct[cap]) >= _MIN_WIDTH_SAMPLES
            and len(cf[cap]) >= _MIN_WIDTH_SAMPLES
        ):
            ratio = statistics.fmean(direct[cap]) / statistics.fmean(cf[cap])
            out[str(cap)] = min(max(ratio, 0.9), 1.25)
    return out


class RoundTimer:
    """Times serving's rounds on the GPU for :func:`fit_round_costs` (the
    sweep policy only): per decode forward its verify (``fwd``: start to the
    round's open), each depth, the finalize and the gap to the next
    forward's start, from CUDA events read back once the next forward has
    started (``Event.query``, never a synchronization). Writes JSON lines to
    ``<directory>/samples_<pid>.jsonl``: a header (``"t": "h"``), a round
    (``"r"``) per timed forward, and the accepted counts per cap of each
    clean verify (``"a"``, :meth:`accepted`)."""

    def __init__(self, directory: str, header: dict) -> None:
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"samples_{os.getpid()}.jsonl")
        self._file = open(self.path, "w", buffering=1)
        self._write({"t": "h", "time": time.time(), **header})
        self._pool: list[torch.cuda.Event] = []
        self._pending: collections.deque[dict] = collections.deque()
        self._cur: dict | None = None

    def _write(self, record: dict) -> None:
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def _event(self) -> torch.cuda.Event:
        event = self._pool.pop() if self._pool else torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def forward(self, width: int, vcap: int) -> None:
        """A decode forward starts (its verify at ``width`` rows per request
        of trees drafted under cap ``vcap``), on the forward's stream."""
        prev = self._cur
        self._cur = {"e0": self._event(), "vw": width, "vcap": vcap, "d": []}
        if prev is not None:
            prev["next"] = self._cur["e0"]
            self._pending.append(prev)
        self._flush()

    def open(self, **fields) -> None:
        """The forward's round opens (after its verify and first draft step)."""
        r = self._cur
        if r is None or "e1" in r:
            # A forward without a decode layout (a prefill): untimed.
            r = self._cur = {"vw": 0, "vcap": 0, "d": []}
        r.update(fields, e1=self._event())

    def depth(self) -> None:
        r = self._cur
        if r is not None and "e1" in r:
            r["d"].append(self._event())

    def finalized(self) -> None:
        r = self._cur
        if r is not None and "e1" in r:
            r["ef"] = self._event()

    def accepted(self, record: dict) -> None:
        self._write({"t": "a", **record})

    def _flush(self) -> None:
        while self._pending:
            r = self._pending[0]
            if not r["next"].query():
                return
            self._pending.popleft()
            events = [r.get(k) for k in ("e0", "e1", "ef")] + r["d"]
            if all(r.get(k) is not None for k in ("e0", "e1", "ef")):
                prev, depths = r["e1"], []
                for event in r["d"]:
                    depths.append(prev.elapsed_time(event))
                    prev = event
                fwd = r["e0"].elapsed_time(r["e1"])
                draft = r["e1"].elapsed_time(r["ef"])
                gap = r["ef"].elapsed_time(r["next"])
                fields = {
                    k: v
                    for k, v in r.items()
                    if k not in ("e0", "e1", "ef", "d", "next")
                }
                self._write(
                    {
                        "t": "r",
                        **fields,
                        "fwd": round(fwd, 4),
                        "ds": [round(d, 4) for d in depths],
                        "fin": round(prev.elapsed_time(r["ef"]), 4),
                        "gap": round(gap, 4),
                        "cycle": round(fwd + draft + gap, 4),
                    }
                )
            self._pool.extend(e for e in events if e is not None)
