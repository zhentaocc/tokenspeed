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

Whether a narrower verify pays depends on the target, the draft head and the
GPU: the share of accepted tokens the narrower width keeps, against how much
faster its rounds run. A (target, verify window, GPU) whose best caps were
measured runs them (:data:`MEASURED_VERIFY_CAPS`); any other runs automatic
caps (:mod:`auto_cap`) starting from :data:`AUTO_CAP_PRIOR`. Either
environment variable, when set, overrides the default:
``TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP`` fixes the caps (no automatic caps
unless ``TOKENSPEED_EAGLE_HARNESS_AUTO_CAP`` is set too), and
``TOKENSPEED_EAGLE_HARNESS_AUTO_CAP`` sets the automatic caps' epoch rounds
(0: off), starting from :data:`AUTO_CAP_PRIOR` unless the caps are set too.
"""

from __future__ import annotations

import dataclasses

import torch

__all__ = [
    "AUTO_CAP_EPOCH_ROUNDS",
    "AUTO_CAP_PRIOR",
    "MEASURED_VERIFY_CAPS",
    "SkipRounds",
    "VerifyCaps",
    "gpu_arch",
    "parse_skip_rounds",
    "resolve_skip_rounds",
    "resolve_verify_caps",
    "target_key",
]

# (target model_type, hidden size, layers, verify window, GPU arch) -> verify
# caps (TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP's syntax) measured best.
MEASURED_VERIFY_CAPS: dict[tuple[str, int, int, int, str], str] = {
    # Qwen3.8-27B + EAGLE-4 draft, MI355X: width 8 keeps 94-100% of width
    # 16's accepted tokens from batch 16 up, at 8-22% shorter rounds.
    ("qwen3_5_text", 5120, 64, 16, "gfx950"): "16:8",
}
# Automatic caps of an unmeasured target: epoch rounds, and the caps they
# start from (each batch size's widest arm not above it).
AUTO_CAP_EPOCH_ROUNDS = 32
AUTO_CAP_PRIOR = "16:8"


@dataclasses.dataclass(frozen=True)
class VerifyCaps:
    """A drafter's verify caps: fixed ``cap`` (``"BS:WIDTH,..."``, empty for
    none), automatic caps' ``auto_epoch_rounds`` (0: off) and their starting
    ``auto_prior`` (empty: no cap), and where they came from."""

    cap: str
    auto_epoch_rounds: int
    auto_prior: str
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
    target: tuple[str, int, int] | tuple[()], window: int, arch: str
) -> VerifyCaps:
    """The verify caps of ``target`` (:func:`target_key`) at verify
    ``window`` on ``arch``: the environment's, else the measured table's,
    else automatic caps from :data:`AUTO_CAP_PRIOR` (none for an unknown,
    empty, target)."""
    # Imported here: env imports server_args, which imports the config that
    # imports this module.
    from tokenspeed.runtime.utils.env import envs

    cap_env = envs.TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP
    auto_env = envs.TOKENSPEED_EAGLE_HARNESS_AUTO_CAP
    if cap_env.is_set() or auto_env.is_set():
        cap = cap_env.get() if cap_env.is_set() else ""
        auto = auto_env.get() if auto_env.is_set() else 0
        # Automatic caps start from the prior unless the caps are set too
        # (VERIFY_CAP="" with AUTO_CAP: automatic caps from no cap).
        prior = AUTO_CAP_PRIOR if auto > 0 and not cap_env.is_set() else ""
        return VerifyCaps(cap or "", auto, prior, "env")
    if len(target) != 3:
        # A drafter built without its target (tests, tools): no caps.
        return VerifyCaps("", 0, "", "none")
    measured = MEASURED_VERIFY_CAPS.get((*target, window, arch))
    if measured is not None:
        return VerifyCaps(measured, 0, "", "measured")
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
