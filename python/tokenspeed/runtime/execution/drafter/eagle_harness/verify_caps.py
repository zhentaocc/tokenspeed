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

"""EAGLE-Harness verify width tables (W tables): verify width caps per live batch
size and mean cached length bucket, built offline by ``offline_w build``."""

from __future__ import annotations

import dataclasses
import json
import logging
import os

__all__ = [
    "MEASURED_W_TABLES",
    "TableCaps",
    "VerifyCaps",
    "WTable",
    "parse_w_table",
    "resolve_verify_caps",
    "run_dir_w_table",
    "target_key",
]

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class WTable:
    """Verify width caps: a batch reads the row of the largest batch size not above
    it (no cap below the first), a round at mean cached length L that row's entry
    L // step (its last for longer contexts). An entry of 0 is W=0: the round
    drafts nothing and verifies each request's root alone (``TableCaps``); a round
    that drafts there reads the nearest lower row's entry. JSON: ``{"step": S,
    "caps": {"BS": [W, ...]}}``, optionally ``"window"`` (the verify window it was
    built for), ``"capture_size"`` (the --max-cudagraph-capture-size its W=0
    rounds were timed at), ``"w0_accept"`` (``{"BS": [A, ...]}``, a row's
    entries' break-even accepted lengths: a W=0 entry's A > 0 makes it W=0 only
    while drafting rounds accept fewer tokens per request) and ``"meta"``
    (ignored)."""

    step: int
    rows: tuple[tuple[int, tuple[int, ...]], ...]
    window: int | None = None
    capture_size: int | None = None
    w0_accept: tuple[tuple[int, tuple[float, ...]], ...] = ()

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError(f"verify width table: step {self.step} is not >= 1")
        if not self.rows:
            raise ValueError("verify width table: no batch size")
        sizes = [bs for bs, _ in self.rows]
        if sizes != sorted(set(sizes)):
            raise ValueError(f"verify width table: batch sizes {sizes} unsorted")
        for bs, widths in self.rows:
            if bs < 1 or not widths or min(widths) < 0:
                raise ValueError(
                    f"verify width table: batch {bs}: needs BS >= 1 and caps >= 0"
                    " (0: W=0)"
                )
        if self.window is not None and self.window < 1:
            raise ValueError(f"verify width table: window {self.window} is not >= 1")
        if self.capture_size is not None and self.capture_size < 1:
            raise ValueError(
                f"verify width table: capture size {self.capture_size} is not >= 1"
            )
        rows = dict(self.rows)
        for bs, accept in self.w0_accept:
            if len(accept) != len(rows.get(bs, ())) or min(accept) < 0:
                raise ValueError(
                    f"verify width table: w0_accept {bs}: one accepted length "
                    "(>= 0) per entry of its caps row"
                )

    @classmethod
    def from_json(cls, data: dict) -> WTable:
        keys = {"step", "caps", "window", "capture_size", "w0_accept", "meta"}
        if not isinstance(data, dict) or set(data) - keys:
            raise ValueError(
                "verify width table: a JSON object of step, caps (window, "
                "capture_size, w0_accept and meta)"
            )
        step, caps = data.get("step"), data.get("caps")
        if not _is_int(step) or not isinstance(caps, dict):
            raise ValueError("verify width table: needs an integer step and caps")
        window, capture_size = data.get("window"), data.get("capture_size")
        if window is not None and not _is_int(window):
            raise ValueError("verify width table: an integer window")
        if capture_size is not None and not _is_int(capture_size):
            raise ValueError("verify width table: an integer capture_size")
        rows = []
        for bs, widths in caps.items():
            if not str(bs).isdigit() or not isinstance(widths, list):
                raise ValueError(f"verify width table: entry {bs!r}: BS: [W, ...]")
            if not all(_is_int(w) for w in widths):
                raise ValueError(f"verify width table: batch {bs}: integer caps")
            rows.append((int(bs), tuple(widths)))
        accept = data.get("w0_accept", {})
        if not isinstance(accept, dict) or not all(
            str(bs).isdigit()
            and isinstance(row, list)
            and all(
                isinstance(a, (int, float)) and not isinstance(a, bool) for a in row
            )
            for bs, row in accept.items()
        ):
            raise ValueError("verify width table: w0_accept: {BS: [A, ...]}")
        return cls(
            step=step,
            rows=tuple(sorted(rows)),
            window=window,
            capture_size=capture_size,
            w0_accept=tuple(
                sorted(
                    (int(bs), tuple(float(a) for a in row))
                    for bs, row in accept.items()
                )
            ),
        )

    def to_json(self) -> dict:
        data = {"step": self.step, "caps": {str(bs): list(w) for bs, w in self.rows}}
        if self.window is not None:
            data["window"] = self.window
        if self.capture_size is not None:
            data["capture_size"] = self.capture_size
        if self.w0_accept:
            data["w0_accept"] = {str(bs): list(a) for bs, a in self.w0_accept}
        return data

    @property
    def w0_from(self) -> int:
        """The smallest batch size with a W=0 entry (0: none)."""
        return next((bs for bs, widths in self.rows if min(widths) == 0), 0)

    def w0_between(self, low: int, high: int) -> bool:
        """Whether a batch of ``low`` to ``high`` requests may read a row with
        a W=0 entry: each row serves its batch size up to the next row's."""
        ends = [bs - 1 for bs, _ in self.rows[1:]] + [high]
        return any(
            min(widths) == 0 and bs <= high and end >= low
            for (bs, widths), end in zip(self.rows, ends)
        )

    def widths(self, bs: int) -> tuple[int, ...] | None:
        found = None
        for first_bs, widths in self.rows:
            if first_bs > bs:
                break
            found = widths
        return found

    def _index(self, widths: tuple[int, ...], cached_len: int) -> int:
        return min(cached_len // self.step, len(widths) - 1)

    def w0(self, bs: int, cached_len: int) -> bool:
        widths = self.widths(bs)
        return widths is not None and widths[self._index(widths, cached_len)] == 0

    def w0_accept_at(self, bs: int, cached_len: int) -> float:
        """The break-even accepted length of the entry ``bs`` requests read at
        mean cached length ``cached_len`` (0: none)."""
        row = next((bs_ for bs_, _ in reversed(self.rows) if bs_ <= bs), None)
        accept = dict(self.w0_accept).get(row)
        return 0.0 if accept is None else accept[self._index(accept, cached_len)]

    def cap(self, bs: int, cached_len: int, verify_num: int) -> int:
        """The verify width cap of a drafting round of ``bs`` requests at mean
        cached length ``cached_len`` and verify window ``verify_num``: a W=0
        entry reads as the nearest lower row's there."""
        for first_bs, widths in reversed(self.rows):
            if first_bs <= bs and (w := widths[self._index(widths, cached_len)]) > 0:
                return min(w, verify_num)
        return verify_num

    def summary(self) -> str:
        text = " ".join(f"{bs}:{list(w)}" for bs, w in self.rows)
        if self.w0_accept:
            text += "; W=0 below accepted lengths " + " ".join(
                f"{bs}:{list(a)}" for bs, a in self.w0_accept
            )
        return text


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_w_table(spec: str) -> WTable | None:
    spec = spec.strip()
    if not spec:
        return None
    if not spec.startswith("{"):
        with open(spec) as f:
            spec = f.read()
    try:
        data = json.loads(spec)
    except json.JSONDecodeError as e:
        raise ValueError(f"verify width table: not JSON ({e})") from None
    return WTable.from_json(data)


def run_dir_w_table(window: int) -> str:
    return f"w_table_h{window}.json"


# (target model_type, hidden size, layers, verify window, TP size, "<vendor>:<arch>"
# of tokenspeed_kernel's current_platform()) -> W table (offline_w build). The key
# names an architecture, not a SKU: one table serves all of its SKUs (MI350X and
# MI355X are both amd:9.5). The backends and capture size noted are provenance,
# not key fields: a server on others reads the table unless a run directory's
# (or the environment's) comes first.
# Batches within the --max-cudagraph-capture-size noted were timed on decode
# graphs, the rest eagerly, as they serve.
MEASURED_W_TABLES: dict[tuple[str, int, int, int, int, str], WTable] = {
    # Qwen3.8-27B + EAGLE-4 at window 16, measured on MI355X with mha attention
    # (cost data under --sampling-backend greedy, curves under triton) and
    # capture size 256 (every batch on decode graphs); chat c1-c256 and
    # 8k-prefix c32/c64 curves: 16 below 12 requests (8 at some contexts for
    # 5-7), 8 from 12, W=0 from 192 below 2k tokens of context while drafting
    # rounds accept under 3.72 tokens per request (3.58 from 1k).
    ("qwen3_5_text", 5120, 64, 16, 1, "amd:9.5"): WTable.from_json(
        {
            "step": 1024,
            "caps": {
                "5": [16] * 8 + [8, 16, 16, 8],
                "6": [16, 16, 8],
                "7": [16] * 7 + [8],
                "8": [16],
                "12": [8],
                "192": [0, 0, 8],
            },
            "window": 16,
            "capture_size": 256,
            "w0_accept": {"192": [3.72, 3.58, 0]},
        }
    ),
    # The same at window 32 and capture size 80 (256 runs out of memory capturing),
    # W=0 from 192 below 7k (break-even 4.49 tokens per request falling to 3.63);
    # its logs also booked unsettled rounds, so its margins are less exact.
    ("qwen3_5_text", 5120, 64, 32, 1, "amd:9.5"): WTable.from_json(
        {
            "step": 1024,
            "caps": {
                "3": [32] * 14 + [8],
                "4": [16],
                "5": [32],
                "6": [16],
                "12": [16, 8],
                "16": [16],
                "24": [16] * 11 + [8],
                "32": [8],
                "192": [0] * 7 + [8],
            },
            "window": 32,
            "capture_size": 80,
            "w0_accept": {"192": [4.49, 4.33, 4.16, 4.01, 3.87, 3.74, 3.63, 0]},
        }
    ),
}


@dataclasses.dataclass(frozen=True)
class VerifyCaps:
    w_table: WTable | None
    source: str


# A gated W=0 entry reads the drafting rounds' accepted length: a running
# mean each drafting round's mean moves by ACCEPT_WEIGHT. After every
# W0_PROBE_ROUNDS W=0 rounds in a row one round drafts to measure it again and
# moves it by PROBE_WEIGHT, as it held still through the run. Rounds turn W=0
# below the break-even by W0_MARGIN and draft again above it by as much, so a
# mean near it does not flip them back and forth.
ACCEPT_WEIGHT = 0.125
W0_PROBE_ROUNDS = 32
PROBE_WEIGHT = 0.5
W0_MARGIN = 0.05


class TableCaps:
    """The round caps (``EagleHarness.use_round_caps``) of a verify width table;
    with none, batches still verify packed, uncapped. With ``graph_floors``
    (``decode_graph_floors``), the table's W=0 entries make rounds W=0 too (a
    ``RootVerifyCaps``); one with a break-even accepted length (``"w0_accept"``)
    only while the drafting rounds' (``accepted``) stays below it, as a round
    of one accepted token beats a drafting one only there. The gate only turns
    entries off: an entry the calibration found drafting never turns W=0."""

    def __init__(
        self,
        table: WTable | None,
        window: int,
        graph_floors: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        self.table, self.window = table, window
        # The mean cached length of the batch the last round left.
        self.ctx_len = 0
        self._floors = None if graph_floors is None else dict(graph_floors)
        # The drafting rounds' accepted tokens per request (None: none yet),
        # the W=0 rounds since the last drafting one, whether rounds are W=0
        # (a probe's included), and whether the next length is a probe's.
        self.accept_len: float | None = None
        self._w0_rounds = 0
        self._in_w0 = False
        self._probe = False

    @property
    def gates_w0(self) -> bool:
        """Whether a W=0 entry reads ``accepted``'s lengths."""
        return self._floors is not None and bool(self.table.w0_accept)

    def accepted(self, mean_len: float) -> None:
        """A drafting round's verify committed ``mean_len`` tokens per request."""
        weight = PROBE_WEIGHT if self._probe else ACCEPT_WEIGHT
        self._probe = False
        if self.accept_len is None:
            self.accept_len = mean_len
        else:
            self.accept_len += weight * (mean_len - self.accept_len)

    def _w0(self, bs: int, ctx_len: int) -> tuple[bool, bool]:
        """Whether the round is W=0, and whether it drafts as a probe."""
        if self._floors is None or not self.table.w0(bs, ctx_len):
            return False, False
        accept = self.table.w0_accept_at(bs, ctx_len)
        if not accept:
            return True, False
        margin = W0_MARGIN if self._in_w0 else -W0_MARGIN
        if self.accept_len is None or self.accept_len >= accept * (1 + margin):
            return False, False
        probe = self._w0_rounds >= W0_PROBE_ROUNDS
        return not probe, probe

    def round_cap(
        self,
        *,
        bs: int,
        batch: int,
        ctx_len: int,
        graph_bs: int | None,
        num_extends: int,
    ) -> int | None:
        if batch > bs:
            # A prefill-only round joins the decode batch: the rest at its mean.
            ctx_len = (bs * ctx_len + (batch - bs) * self.ctx_len) // batch
        self.ctx_len = ctx_len
        if self.table is None:
            return None
        w0, probe = self._w0(batch, ctx_len)
        if w0:
            self.book_w0_round(bs=batch)
            return 0
        self._w0_rounds, self._in_w0 = 0, probe
        self._probe |= probe
        return self.table.cap(batch, ctx_len, self.window)

    def captures_root_verify(self, graph_bs: int) -> bool:
        return self.table.w0_between(self._floors.get(graph_bs, 0) + 1, graph_bs)

    def next_round_w0(self, *, bs: int, ctx_len: int, graph_bs: int) -> bool:
        return self._w0(bs, ctx_len)[0]

    def book_w0_round(self, *, bs: int) -> None:
        self._w0_rounds += 1
        self._in_w0 = True


def target_key(hf_text_config) -> tuple[str, int, int]:
    return (
        str(getattr(hf_text_config, "model_type", "") or ""),
        int(getattr(hf_text_config, "hidden_size", 0) or 0),
        int(getattr(hf_text_config, "num_hidden_layers", 0) or 0),
    )


def _fit_window(table: WTable | None, window: int, where: str) -> WTable | None:
    if table is None or table.window in (None, window):
        return table
    limit = min(table.window, window)
    rows = [(bs, tuple(min(w, limit) for w in widths)) for bs, widths in table.rows]
    if table.window < window and rows[0][0] > 1:
        rows.insert(0, (1, (limit,)))
    # A narrower server window is the user's limit; a wider one leaves widths unscored.
    log = logger.info if window < table.window else logger.warning
    log(
        f"EAGLE-Harness verify width table ({where}) was built for verify window "
        f"{table.window}, the server verifies {window} "
        f"(--speculative-num-draft-tokens): rounds verify at most {limit}"
    )
    return dataclasses.replace(table, rows=tuple(rows), window=window)


def resolve_verify_caps(
    target: tuple[str, int, int] | tuple[()],
    window: int,
    tp_size: int,
    arch: str,
    run_dir: str = "",
) -> VerifyCaps:
    """The first that applies: TOKENSPEED_EAGLE_HARNESS_W_TABLE, none while the
    acceptance curves are measured, the run directory's w_table_h<W>.json (W: the
    verify window), the shipped table of the target, window, TP size and
    architecture, else none. A table of another window is clamped to the
    narrower."""
    # Imported here: env -> server_args -> config imports this module.
    from tokenspeed.runtime.utils.env import envs

    table_env = envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE
    if table_env.is_set():
        table = parse_w_table(table_env.get())
        return VerifyCaps(_fit_window(table, window, "the environment's"), "env")
    if envs.TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS.get():
        return VerifyCaps(None, "accept_stats")
    path = os.path.join(run_dir, run_dir_w_table(window)) if run_dir else ""
    if path and os.path.isfile(path):
        return VerifyCaps(_fit_window(parse_w_table(path), window, path), "run_dir")
    measured = MEASURED_W_TABLES.get((*target, window, tp_size, arch))
    if measured is not None:
        return VerifyCaps(measured, "measured")
    return VerifyCaps(None, "none")
