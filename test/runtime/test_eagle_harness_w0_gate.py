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

"""EAGLE-Harness W=0 gate: W=0 rounds by the batch's accepted length
(warm-up, margins, probes) and the accepted lengths' lagged host reads."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.w0_gate import (  # noqa: E402
    AcceptSamples,
    W0Gate,
)

BREAK_EVEN = 3.0


def _decide(gate: W0Gate, rounds: int, break_even: float = BREAK_EVEN) -> str:
    """``rounds`` decisions: W (W=0), P (probe) or D (drafting), each checked
    against the prediction before it."""
    out = []
    for _ in range(rounds):
        predicted = gate.skips(break_even)
        skip, probe = gate.open(break_even)
        assert skip == predicted and not (skip and probe)
        out.append("W" if skip else "P" if probe else "D")
    return "".join(out)


def test_gate_drafts_until_warm_then_follows_the_break_even() -> None:
    gate = W0Gate()
    for _ in range(W0Gate.WARMUP - 1):
        gate.accepted(2.0, False)
        assert _decide(gate, 1) == "D"
    gate.accepted(2.0, False)
    assert gate.rounds == W0Gate.WARMUP and gate.al == 2.0
    assert _decide(gate, 1) == "W" and gate.w0


def test_gate_margin_on_either_side() -> None:
    gate = W0Gate()
    for _ in range(W0Gate.WARMUP):
        gate.accepted(BREAK_EVEN * 0.97, False)
    # Within the margin below the break-even AL: keeps drafting.
    assert _decide(gate, 4) == "DDDD" and not gate.w0
    for _ in range(40):
        gate.accepted(2.0, False)
    assert gate.al < BREAK_EVEN * (1 - W0Gate.MARGIN)
    assert _decide(gate, 1) == "W"
    # Within the margin above it: stays W=0 ...
    gate.al = BREAK_EVEN * 1.04
    assert _decide(gate, 1) == "W" and gate.w0
    # ... past it: drafts again, and enters W=0 again only below the margin.
    gate.al = BREAK_EVEN * 1.06
    assert _decide(gate, 1) == "D" and not gate.w0
    gate.al = BREAK_EVEN * 0.97
    assert _decide(gate, 1) == "D"
    gate.al = BREAK_EVEN * 0.94
    assert _decide(gate, 1) == "W"


def test_gate_without_break_even_is_w0_and_keeps_its_state() -> None:
    gate = W0Gate()
    assert gate.skips(0.0) and gate.open(0.0) == (True, False)
    assert (gate.w0, gate.rounds, gate._since, gate.probes) == (False, 0, 0, 0)
    for _ in range(W0Gate.WARMUP):
        gate.accepted(2.0, False)
    assert _decide(gate, 3) == "WWW"
    since = gate._since
    assert gate.open(0.0) == (True, False) and gate._since == since


def test_gate_probes_at_doubling_intervals() -> None:
    gate = W0Gate()
    for _ in range(W0Gate.WARMUP):
        gate.accepted(2.0, False)
    # PROBE_FIRST = 32 doubling up to PROBE_MAX = 256.
    intervals = (32, 64, 128, 256, 256, 256)
    want = "".join("W" * (n - 1) + "P" for n in intervals)
    assert _decide(gate, len(want)) == want
    assert gate.probes == len(intervals) and gate.w0
    # A probe confirming W=0 (weighed PROBE_WEIGHT) keeps it.
    gate.accepted(2.0, True)
    assert _decide(gate, 1) == "W"


def test_gate_probe_brings_a_shift_in() -> None:
    gate = W0Gate()
    for _ in range(W0Gate.WARMUP):
        gate.accepted(2.0, False)
    assert _decide(gate, W0Gate.PROBE_FIRST) == "W" * (W0Gate.PROBE_FIRST - 1) + "P"
    # The probe's acceptance weighs PROBE_WEIGHT: one probe of 5 leaves W=0.
    gate.accepted(5.0, True)
    assert gate.al == pytest.approx(2.0 + W0Gate.PROBE_WEIGHT * 3.0)
    assert _decide(gate, 2) == "DD" and not gate.w0
    # A drafting round weighs WEIGHT.
    al = gate.al
    gate.accepted(1.0, False)
    assert gate.al == pytest.approx(al + W0Gate.WEIGHT * (1.0 - al))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_accept_samples_read_lag_rounds_later() -> None:
    samples = AcceptSamples("cuda")
    pushed = []
    got = []
    for i in range(10):
        if i % 4 != 3:  # Some rounds sample nothing (W=0 rounds).
            lengths = torch.tensor([1 + i, 3 + i, 2], dtype=torch.int32, device="cuda")
            samples.push(lengths, probe=i % 2 == 1)
            pushed.append((i, (6 + 2 * i) / 3, i % 2 == 1))
        ready = samples.advance()
        want = [(al, probe) for r, al, probe in pushed if r == i - AcceptSamples.LAG]
        assert ready == want
        got += ready
    assert len(got) == len([r for r, _, _ in pushed if r <= 9 - AcceptSamples.LAG])
