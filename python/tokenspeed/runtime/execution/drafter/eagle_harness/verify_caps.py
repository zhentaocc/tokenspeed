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

"""EAGLE-Harness verify width tables: where W=0 rounds run.

A W=0 round drafts no tree: the next forward verifies each request's root
alone, one row per request, which at a large batch can beat drafting and
verifying a full tree (the target's verify of a full window dominates a
round). Whether it does depends on the target, the draft head, the GPU, the
verify window and the batch's context. A verify width table (:class:`WTable`)
records it per (live batch size, mean cached length bucket): an entry of 0
is W=0, any other entry a drafting round. It is built offline:
``measure_run`` measures the cost data (with the one-row root decode under
``--attention-backend mha``), serving runs with
``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS`` log the round times and accepted
lengths with every round drafting and with every round W=0, and
``offline_w build`` writes ``<speculative-data-path>/w_table_h<W>.json`` for
verify window ``W`` (``--speculative-num-draft-tokens``).

A drafter's table, the first that applies:

1. ``TOKENSPEED_EAGLE_HARNESS_W_TABLE`` when set: inline JSON or a JSON
   file's path; empty for none (every round drafts).
2. None while ``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS`` calibrates: the
   drafting rounds are measured without W=0 rounds.
3. The run directory's table of the verify window
   (``<speculative-data-path>/w_table_h<W>.json``, :func:`run_dir_w_table`).
4. The shipped table of the (target, verify window, GPU)
   (:data:`MEASURED_W_TABLES`).
5. None: every round drafts.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os

import torch

__all__ = [
    "MEASURED_W_TABLES",
    "VerifyCaps",
    "WTable",
    "gpu_arch",
    "parse_w_table",
    "resolve_verify_caps",
    "run_dir_w_table",
    "target_key",
]

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class WTable:
    """Verify widths per live batch size and mean cached length bucket.

    ``rows`` holds (batch size, widths per bucket) sorted by batch size: a
    batch of ``bs`` requests reads the row of the largest batch size not
    above ``bs`` (none below the first: it drafts), and a round whose mean
    cached length is ``L`` reads that row's entry ``L // step``, its last
    for longer contexts. An entry of 0 is W=0 (:meth:`w0`; ``[0]``: at every
    context); any other entry drafts.

    ``window`` is the verify window it was built for (None: any).
    ``capture_size`` is the ``--max-cudagraph-capture-size`` its W=0 rounds
    were timed at (None: unknown): batches within it on one-row decode
    graphs, batches past it eagerly.

    Its JSON (``TOKENSPEED_EAGLE_HARNESS_W_TABLE``, ``w_table_h<W>.json``):
    ``{"step": 1024, "caps": {"BS": [W_0, W_1, ...], ...}}``, optionally
    with ``"window": W``, ``"capture_size": C`` and a ``"meta"`` object
    (provenance, ignored).
    """

    step: int
    rows: tuple[tuple[int, tuple[int, ...]], ...]
    window: int | None = None
    capture_size: int | None = None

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
                    f"verify width table: batch {bs}: needs BS >= 1 and widths >= 0"
                    " (0: W=0)"
                )
        if self.window is not None and self.window < 1:
            raise ValueError(f"verify width table: window {self.window} is not >= 1")
        if self.capture_size is not None and self.capture_size < 1:
            raise ValueError(
                f"verify width table: capture size {self.capture_size} is not >= 1"
            )

    @classmethod
    def from_json(cls, data: dict) -> WTable:
        """A table from its JSON object.

        Raises:
            ValueError: ``data`` is not ``{"step": S, "caps": {"BS": [W,
                ...]}}`` (plus ``"window"``, ``"capture_size"`` and
                ``"meta"``) with integers ``S, BS >= 1`` (and window and
                capture size) and ``W >= 0``.
        """
        keys = {"step", "caps", "window", "capture_size", "meta"}
        if not isinstance(data, dict) or set(data) - keys:
            raise ValueError(
                "verify width table: a JSON object of step, caps (window, "
                "capture_size and meta)"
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
                raise ValueError(f"verify width table: batch {bs}: integer widths")
            rows.append((int(bs), tuple(widths)))
        return cls(
            step=step,
            rows=tuple(sorted(rows)),
            window=window,
            capture_size=capture_size,
        )

    def to_json(self) -> dict:
        """The table's JSON object (no meta)."""
        data = {"step": self.step, "caps": {str(bs): list(w) for bs, w in self.rows}}
        if self.window is not None:
            data["window"] = self.window
        if self.capture_size is not None:
            data["capture_size"] = self.capture_size
        return data

    @property
    def w0_from(self) -> int:
        """The smallest batch size with a W=0 entry (0: none)."""
        for bs, widths in self.rows:
            if min(widths) == 0:
                return bs
        return 0

    def w0_between(self, low: int, high: int) -> bool:
        """Whether a batch of ``low`` to ``high`` requests may read a row with
        a W=0 entry: each row serves its batch size up to the next row's."""
        ends = [bs - 1 for bs, _ in self.rows[1:]] + [high]
        return any(
            min(widths) == 0 and bs <= high and end >= low
            for (bs, widths), end in zip(self.rows, ends)
        )

    def w0(self, bs: int, cached_len: int) -> bool:
        """Whether rounds of ``bs`` requests at mean cached length
        ``cached_len`` are W=0."""
        widths = None
        for first_bs, row in self.rows:
            if first_bs > bs:
                break
            widths = row
        return (
            widths is not None
            and widths[min(cached_len // self.step, len(widths) - 1)] == 0
        )


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_w_table(spec: str) -> WTable | None:
    """``TOKENSPEED_EAGLE_HARNESS_W_TABLE``: inline JSON (``{...}``) or a
    JSON file's path (empty: none).

    Raises:
        ValueError: Not a table (:meth:`WTable.from_json`).
        OSError: The file does not read.
    """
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
    """The run directory's verify width table file of verify ``window``."""
    return f"w_table_h{window}.json"


# (target model_type, hidden size, layers, verify window, GPU arch) -> verify
# width table measured at the capture size (--max-cudagraph-capture-size) its
# comment states: batches within it were timed on decode graphs, batches
# past it eagerly, as they serve.
MEASURED_W_TABLES: dict[tuple[str, int, int, int, str], WTable] = {
    # Qwen3.8-27B + EAGLE-4 draft (H16), MI355X, at capture size 256 equal to
    # --max-num-seqs 256 (every batch on decode graphs), from cost data to
    # 16k tokens and the settled round times of a chat (60 rounds, c1-c256)
    # and an 8k-prefix (c32, c64) benchmark: W=0 from 192 requests below 2k
    # tokens of context (+7% at 192 and 256 with no context, +2.5% and
    # +1.9% at 1k); with no context, at 128 it loses 5% and at 96 14%, more
    # at longer contexts.
    ("qwen3_5_text", 5120, 64, 16, "gfx950"): WTable.from_json(
        {
            "step": 1024,
            "caps": {"192": [0, 0, 16]},
            "window": 16,
            "capture_size": 256,
        }
    ),
    # The same with H32 at capture size 80 (window 32 runs out of memory
    # capturing at 256), the same benchmarks: W=0 from 192 requests below 7k
    # tokens of context (+79% at 192 and +26% at 256 with no context); at 96
    # and 128 it loses 7-28%.
    ("qwen3_5_text", 5120, 64, 32, "gfx950"): WTable.from_json(
        {
            "step": 1024,
            "caps": {"192": [0, 0, 0, 0, 0, 0, 0, 32]},
            "window": 32,
            "capture_size": 80,
        }
    ),
}


@dataclasses.dataclass(frozen=True)
class VerifyCaps:
    """A drafter's verify width table ``w_table`` (None: none) and where it
    came from (``env``, ``accept_stats``, ``run_dir``, ``measured`` or
    ``none``)."""

    w_table: WTable | None
    source: str


def target_key(hf_text_config) -> tuple[str, int, int]:
    """A target's (model_type, hidden size, layers) for the measured table."""
    return (
        str(getattr(hf_text_config, "model_type", "") or ""),
        int(getattr(hf_text_config, "hidden_size", 0) or 0),
        int(getattr(hf_text_config, "num_hidden_layers", 0) or 0),
    )


def gpu_arch(device: torch.device | str) -> str:
    """The GPU architecture (``gfx950``, ``sm_90``; empty off the GPU)."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return ""
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "") or ""
    return arch.split(":")[0] if arch else f"sm_{props.major}{props.minor}"


def resolve_verify_caps(
    target: tuple[str, int, int] | tuple[()],
    window: int,
    arch: str,
    run_dir: str = "",
) -> VerifyCaps:
    """The verify width table of ``target`` (:func:`target_key`) at verify
    ``window`` on ``arch`` with cost data in ``run_dir``: the first that
    applies in the module docstring's order. A table built for another verify
    window runs as it is, with a warning: its W=0 entries were priced
    against that window's rounds.

    Raises:
        ValueError: A table (the environment's or the run directory's) is
            not one (:func:`parse_w_table`).
        OSError: The environment's table file does not read.
    """
    # Imported here: env imports server_args, which imports the config that
    # imports this module.
    from tokenspeed.runtime.utils.env import envs

    table_env = envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE
    path = os.path.join(run_dir, run_dir_w_table(window)) if run_dir else ""
    if table_env.is_set():
        caps = VerifyCaps(parse_w_table(table_env.get()), "env")
    elif envs.TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS.get():
        return VerifyCaps(None, "accept_stats")
    elif path and os.path.isfile(path):
        caps = VerifyCaps(parse_w_table(path), "run_dir")
    else:
        measured = MEASURED_W_TABLES.get((*target, window, arch))
        return VerifyCaps(measured, "none" if measured is None else "measured")
    table = caps.w_table
    if table is not None and table.window not in (None, window):
        logger.warning(
            f"EAGLE-Harness verify width table ({caps.source}) was built for "
            f"verify window {table.window}, the server verifies {window} "
            "(--speculative-num-draft-tokens): its W=0 entries were priced "
            f"against window-{table.window} rounds"
        )
    return caps
