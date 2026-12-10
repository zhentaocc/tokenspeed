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

"""EAGLE-Harness default verify caps.

Whether a narrower verify pays depends on the target, the draft head, the
GPU and the batch's context: the share of accepted tokens the narrower width
keeps, against how much faster its rounds run. A verify width table
(:class:`WTable`) caps each round's width per (live batch size, mean cached
length bucket); ``offline_w build`` derives one from measure_run's cost data
and logged acceptance curves (``TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS``).

A drafter's caps, the first that applies:

1. The environment, when ``TOKENSPEED_EAGLE_HARNESS_W_TABLE``,
   ``TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP`` or
   ``TOKENSPEED_EAGLE_HARNESS_AUTO_CAP`` is set (only what is set):
   ``W_TABLE`` a table, ``VERIFY_CAP`` caps per batch size (both apply,
   the least wins), and ``AUTO_CAP`` automatic caps' epoch rounds (0: off),
   starting from :data:`AUTO_CAP_PRIOR` unless caps are set too.
2. The run directory's table (``<speculative-data-path>/w_table.json``,
   :data:`RUN_DIR_W_TABLE`), which ``offline_w build`` writes next to the
   cost data it was built from.
3. The measured table of the (target, verify window, GPU)
   (:data:`MEASURED_W_TABLES`).
4. Automatic caps (:mod:`auto_cap`) starting from :data:`AUTO_CAP_PRIOR`.
"""

from __future__ import annotations

import dataclasses
import json
import os

import torch

__all__ = [
    "AUTO_CAP_EPOCH_ROUNDS",
    "AUTO_CAP_PRIOR",
    "MEASURED_W_TABLES",
    "RUN_DIR_W_TABLE",
    "SkipRounds",
    "VerifyCaps",
    "WTable",
    "gpu_arch",
    "parse_skip_rounds",
    "parse_w_table",
    "resolve_skip_rounds",
    "resolve_verify_caps",
    "target_key",
    "w_table_caps",
]


@dataclasses.dataclass(frozen=True)
class WTable:
    """Verify width caps per live batch size and mean cached length bucket.

    ``rows`` holds (batch size, caps per bucket) sorted by batch size: a
    batch of ``bs`` requests reads the row of the largest batch size not
    above ``bs`` (the nearest lower measured one; no cap below the first),
    and a round whose mean cached length is ``L`` reads that row's entry
    ``L // step``, its last for longer contexts.

    Its JSON (``TOKENSPEED_EAGLE_HARNESS_W_TABLE``, ``w_table.json``):
    ``{"step": 1024, "caps": {"BS": [W_0, W_1, ...], ...}}``, optionally
    with a ``"meta"`` object (provenance, ignored).
    """

    step: int
    rows: tuple[tuple[int, tuple[int, ...]], ...]

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError(f"verify width table: step {self.step} is not >= 1")
        if not self.rows:
            raise ValueError("verify width table: no batch size")
        sizes = [bs for bs, _ in self.rows]
        if sizes != sorted(set(sizes)):
            raise ValueError(f"verify width table: batch sizes {sizes} unsorted")
        for bs, widths in self.rows:
            if bs < 1 or not widths or min(widths) < 1:
                raise ValueError(
                    f"verify width table: batch {bs}: needs BS >= 1 and caps >= 1"
                )

    @classmethod
    def from_json(cls, data: dict) -> WTable:
        """A table from its JSON object.

        Raises:
            ValueError: ``data`` is not ``{"step": S, "caps": {"BS": [W,
                ...]}}`` (plus ``"meta"``) with integers ``S, BS, W >= 1``.
        """
        if not isinstance(data, dict) or set(data) - {"step", "caps", "meta"}:
            raise ValueError(
                "verify width table: a JSON object of step, caps (and meta)"
            )
        step, caps = data.get("step"), data.get("caps")
        if not _is_int(step) or not isinstance(caps, dict):
            raise ValueError("verify width table: needs an integer step and caps")
        rows = []
        for bs, widths in caps.items():
            if not str(bs).isdigit() or not isinstance(widths, list):
                raise ValueError(f"verify width table: entry {bs!r}: BS: [W, ...]")
            if not all(_is_int(w) for w in widths):
                raise ValueError(f"verify width table: batch {bs}: integer caps")
            rows.append((int(bs), tuple(widths)))
        return cls(step=step, rows=tuple(sorted(rows)))

    def to_json(self) -> dict:
        """The table's JSON object (no meta)."""
        return {"step": self.step, "caps": {str(bs): list(w) for bs, w in self.rows}}

    def widths(self, bs: int) -> tuple[int, ...] | None:
        """The caps per context bucket of ``bs`` requests (None: no cap)."""
        found = None
        for first_bs, widths in self.rows:
            if first_bs > bs:
                break
            found = widths
        return found

    def cap(self, bs: int, cached_len: int, verify_num: int) -> int:
        """The verify width cap of ``bs`` requests at mean cached length
        ``cached_len`` and verify window ``verify_num``."""
        widths = self.widths(bs)
        if widths is None:
            return verify_num
        return min(widths[min(cached_len // self.step, len(widths) - 1)], verify_num)

    def summary(self) -> str:
        """The rows, one ``BS:[W, ...]`` each."""
        return " ".join(f"{bs}:{list(w)}" for bs, w in self.rows)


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
    """``table``'s caps per live batch size 0..max_bs and cost context
    interval, which the policy resolves a round's context to (its columns:
    the most intervals any batch size's cost data has). Batch size ``bs``
    reads its cost data's (``cache_length_step`` ``cost_steps[bs - 1]``,
    ``cost_intervals[bs - 1]`` intervals) interval at its middle; the
    intervals past its cost data repeat its last (begin_round clamps), so a
    table resolves contexts as far as the cost data measured."""
    num_intervals = max(cost_intervals)
    caps = [[verify_num] * num_intervals]
    for bs in range(1, max_bs + 1):
        row = []
        for interval in range(num_intervals):
            i = min(interval, cost_intervals[bs - 1] - 1)
            row.append(
                table.cap(bs, _interval_middle(i, cost_steps[bs - 1]), verify_num)
            )
        caps.append(row)
    return caps


# The run directory's verify width table (offline_w build's default output).
RUN_DIR_W_TABLE = "w_table.json"

# (target model_type, hidden size, layers, verify window, GPU arch) -> verify
# width table measured (offline_w build).
MEASURED_W_TABLES: dict[tuple[str, int, int, int, str], WTable] = {
    # Qwen3.8-27B + EAGLE-4 draft (H16), MI355X, built from cost data to 16k
    # tokens and the curves of a chat (60 rounds, c1-c256) and an 8k-prefix
    # (c32, c64) benchmark: width 8 from 24 requests at every context (below,
    # width 16 accepts 15-17% more tokens for 7-14% longer rounds; from 24,
    # width 8 keeps 75-85% of them for 21-32% shorter rounds).
    ("qwen3_5_text", 5120, 64, 16, "gfx950"): WTable.from_json(
        {"step": 1024, "caps": {"24": [8]}}
    ),
}
# Automatic caps of an unmeasured target: epoch rounds, and the caps they
# start from (each batch size's widest arm not above it).
AUTO_CAP_EPOCH_ROUNDS = 32
AUTO_CAP_PRIOR = "16:8"


@dataclasses.dataclass(frozen=True)
class VerifyCaps:
    """A drafter's verify caps: fixed ``cap`` (``"BS:WIDTH,..."``, empty for
    none), automatic caps' ``auto_epoch_rounds`` (0: off) and their starting
    ``auto_prior`` (empty: no cap), a verify width table ``w_table`` (None:
    none), and where they came from."""

    cap: str
    auto_epoch_rounds: int
    auto_prior: str
    source: str
    w_table: WTable | None = None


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
    """The verify caps of ``target`` (:func:`target_key`) at verify
    ``window`` on ``arch`` with cost data in ``run_dir``: the environment's,
    else the run directory's table, else the measured table, else automatic
    caps from :data:`AUTO_CAP_PRIOR` (none for an unknown, empty, target).

    Raises:
        ValueError: A table (the environment's or the run directory's) is
            not one (:func:`parse_w_table`).
    """
    # Imported here: env imports server_args, which imports the config that
    # imports this module.
    from tokenspeed.runtime.utils.env import envs

    cap_env = envs.TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP
    auto_env = envs.TOKENSPEED_EAGLE_HARNESS_AUTO_CAP
    table_env = envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE
    if cap_env.is_set() or auto_env.is_set() or table_env.is_set():
        cap = cap_env.get() if cap_env.is_set() else ""
        auto = auto_env.get() if auto_env.is_set() else 0
        table = parse_w_table(table_env.get()) if table_env.is_set() else None
        # Automatic caps start from the prior unless caps are set too
        # (VERIFY_CAP="" with AUTO_CAP: automatic caps from no cap).
        fixed = cap_env.is_set() or table is not None
        prior = AUTO_CAP_PRIOR if auto > 0 and not fixed else ""
        return VerifyCaps(cap or "", auto, prior, "env", table)
    if run_dir:
        path = os.path.join(run_dir, RUN_DIR_W_TABLE)
        if os.path.isfile(path):
            return VerifyCaps("", 0, "", "run_dir", parse_w_table(path))
    if len(target) != 3:
        # A drafter built without its target (tests, tools): no caps.
        return VerifyCaps("", 0, "", "none")
    measured = MEASURED_W_TABLES.get((*target, window, arch))
    if measured is not None:
        return VerifyCaps("", 0, "", "measured", measured)
    return VerifyCaps("", AUTO_CAP_EPOCH_ROUNDS, AUTO_CAP_PRIOR, "auto")


@dataclasses.dataclass(frozen=True)
class SkipRounds:
    """W=0 rounds (``TOKENSPEED_EAGLE_HARNESS_W0``): rounds that draft
    nothing, each request verifying its tree's root alone. ``auto``: the
    automatic caps weigh W=0 as their narrowest width; ``from_bs``: every
    round of at least that many requests (0: none)."""

    auto: bool = False
    from_bs: int = 0

    @property
    def enabled(self) -> bool:
        return self.auto or self.from_bs > 0


def parse_skip_rounds(spec: str) -> SkipRounds:
    """``TOKENSPEED_EAGLE_HARNESS_W0``: ``"auto"``, a batch size ``"BS"``
    (>= 1), or ``""``/``"0"`` (off).

    Raises:
        ValueError: Anything else.
    """
    spec = spec.strip().lower()
    if spec in ("", "0", "off"):
        return SkipRounds()
    if spec == "auto":
        return SkipRounds(auto=True)
    if spec.isdigit() and int(spec) >= 1:
        return SkipRounds(from_bs=int(spec))
    raise ValueError(
        f"TOKENSPEED_EAGLE_HARNESS_W0 {spec!r}: 'auto', a batch size, or '' (off)"
    )


def resolve_skip_rounds(caps: VerifyCaps) -> tuple[SkipRounds, VerifyCaps]:
    """The environment's W=0 rounds, and ``caps`` with the automatic caps
    on (``AUTO_CAP_EPOCH_ROUNDS``) when W=0 is automatic and they were off:
    automatic W=0 is an automatic cap. Off unless set (W=0 trades accepted
    tokens for shorter rounds, which pays only under load the caps measure)."""
    from tokenspeed.runtime.utils.env import envs

    skip = parse_skip_rounds(envs.TOKENSPEED_EAGLE_HARNESS_W0.get())
    if skip.auto and caps.auto_epoch_rounds <= 0:
        caps = dataclasses.replace(caps, auto_epoch_rounds=AUTO_CAP_EPOCH_ROUNDS)
    return skip, caps
