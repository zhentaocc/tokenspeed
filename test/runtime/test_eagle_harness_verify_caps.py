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

"""EAGLE-Harness default verify caps: the measured table, the automatic
fallback and the environment's override (host only)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (  # noqa: E402
    AUTO_CAP_EPOCH_ROUNDS,
    AUTO_CAP_PRIOR,
    MEASURED_VERIFY_CAPS,
    VerifyCaps,
    gpu_arch,
    resolve_verify_caps,
    target_key,
)

QWEN = ("qwen3_5_text", 5120, 64)
_ENV = ("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP", "TOKENSPEED_EAGLE_HARNESS_AUTO_CAP")


@pytest.fixture(autouse=True)
def _no_env(monkeypatch) -> None:
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


def test_measured_target_runs_its_caps() -> None:
    assert MEASURED_VERIFY_CAPS[(*QWEN, 16, "gfx950")] == "16:8"
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps(
        "16:8", 0, "", "measured"
    )


@pytest.mark.parametrize(
    "target, window, arch",
    [
        (("llama", 4096, 32), 16, "gfx950"),
        (QWEN, 8, "gfx950"),  # another verify window
        (QWEN, 16, "gfx942"),  # another GPU
    ],
)
def test_unmeasured_target_runs_auto_caps_from_the_prior(target, window, arch) -> None:
    assert resolve_verify_caps(target, window, arch) == VerifyCaps(
        "", AUTO_CAP_EPOCH_ROUNDS, AUTO_CAP_PRIOR, "auto"
    )


def test_unknown_target_runs_no_caps() -> None:
    assert resolve_verify_caps((), 16, "gfx950") == VerifyCaps("", 0, "", "none")


def test_environment_overrides_the_default(monkeypatch) -> None:
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP", "16:4")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps("16:4", 0, "", "env")
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_AUTO_CAP", "64")
    assert resolve_verify_caps(("llama", 1, 1), 16, "") == VerifyCaps(
        "16:4", 64, "", "env"
    )
    # Automatic caps alone start from the prior; with caps set, from them.
    monkeypatch.delenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps(
        "", 64, AUTO_CAP_PRIOR, "env"
    )
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP", "")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps("", 64, "", "env")
    # Automatic caps off, no cap: the measured caps do not apply either.
    monkeypatch.delenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP")
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_AUTO_CAP", "0")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps("", 0, "", "env")


def test_target_key_and_arch() -> None:
    config = SimpleNamespace(
        model_type="qwen3_5_text", hidden_size=5120, num_hidden_layers=64
    )
    assert target_key(config) == QWEN
    assert target_key(SimpleNamespace()) == ("", 0, 0)
    assert gpu_arch("cpu") == ""
