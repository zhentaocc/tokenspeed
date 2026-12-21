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


"""EAGLE-Harness accepted-length round policies (alcost, alp, e4p): the
accepted length bookkeeping, the W=0 decision against the verify width
table's round prices and the join rounds' batch (host only)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.al_rounds import (  # noqa: E402
    AlDecision,
    AlRounds,
    RequestAL,
    _LaggedCopy,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.drafter import (  # noqa: E402
    EagleHarness,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (  # noqa: E402
    WTable,
)

MAX_BS, VERIFY_NUM = 96, 16


# Cost data batch 64's drafting round at width cap 8 takes 30 ms (31 ms from
# 1024 tokens), its W=0 round 12 ms (13 ms): break-even AL 2.5.
COST_BS = [0] + [8 if bs < 36 else 64 for bs in range(1, MAX_BS + 1)]
TABLE = WTable(
    step=1024,
    rows=((8, (8,)), (64, (16, 4))),
    w0_ms=((64, (12.0, 13.0)),),
    draft_ms=(
        (8, ((4, (9.0,)), (8, (10.0,)))),
        (64, ((4, (22.0, 23.0)), (8, (30.0, 31.0)), (16, (40.0, 41.0)))),
    ),
)
# Rows past the first W=0 ms row (batch 64): from live batch 36.
SLOTS = tuple(range(40))
# EAGLE-4's predicted accepted length per verify width (root included).
CURVE = [1.001, 1.5, 1.8, 2.0, 2.3, 2.6, 2.9, 3.2]
CURVE += [3.25, 3.3, 3.35, 3.4, 3.42, 3.45, 3.48, 3.5]


def _rounds(mode: str, **kwargs) -> AlRounds:
    return AlRounds(mode, COST_BS, VERIFY_NUM, TABLE, MAX_BS, "cpu", **kwargs)


def _round(
    al: AlRounds,
    accepts: list[int] | None,
    *,
    slots: tuple[int, ...] = SLOTS,
    num_extends: int = 0,
    ctx: int = 0,
    last_scored: bool = False,
) -> AlDecision:
    """A forward that verified ``slots`` (accepting ``accepts``), then its
    round's decision and booking."""
    if accepts is not None:
        al.requests.accepts[: len(accepts)] = torch.tensor(accepts, dtype=torch.int32)
    decision = al.decide(len(slots), ctx, slots)
    al.opened(decision, slots, num_extends, decision.w0, last_scored)
    return decision


def test_lagged_copy_reads_each_push_two_pushes_late() -> None:
    src = torch.zeros((4,), dtype=torch.int32)
    copy = _LaggedCopy(src)
    src[:] = torch.tensor([1, 2, 3, 4])
    assert copy.push(2, "a") is None
    src[:] = torch.tensor([5, 6, 7, 8])
    assert copy.push(3, "b") is None
    # Nothing copied: nothing read two pushes later.
    assert copy.push(0, "c") == ([1, 2], "a")
    assert copy.push(1, "d") == ([5, 6, 7], "b")
    assert copy.push(0, "e") is None
    assert copy.push(0, "f") == ([5], "d")


def test_request_al_books_the_verifies_of_drafted_trees_late() -> None:
    req = RequestAL(8, "cpu")
    slots = (3, 5)

    def forward(accepts: list[int], num_extends: int = 0, drafts: bool = True):
        req.accepts[:2] = torch.tensor(accepts, dtype=torch.int32)
        req.push(slots, num_extends, drafts)

    # A prefill (nothing verified), then drafting rounds' verifies.
    forward([9, 9], num_extends=2)
    forward([3, 5])
    # Its round is W=0: the next verify (the roots) does not count.
    forward([2, 4], drafts=False)
    assert req.mean(slots) is None
    forward([1, 1])
    assert req.mean(slots) == (4.0, 2)
    forward([6, 6])
    assert req.mean(slots) == (3.5, 2)
    forward([7, 7])
    assert req.mean(slots) == (3.5, 2)
    # A new request in slot 5: its predecessor's samples, also those in
    # flight, are dropped.
    req.forget([5])
    forward([8, 8])
    assert req.mean(slots) == (pytest.approx(11 / 3), 1)
    assert req.mean([5]) is None and req.mean([1]) is None
    # Every slot (a recapture): nothing in flight lands either.
    req.forget(None)
    forward([8, 8])
    forward([8, 8])
    assert req.mean(slots) is None


def test_al_rounds_price_rounds_by_the_tables_round_times() -> None:
    al = _rounds("alcost")
    # Both kinds priced from cost data batch 64 (live 36).
    assert al.w0_from == 36 and al.cost_bs(36) == 64 and al.cost_bs(35) == 8
    # The narrowest priced graph holding the width, the window's at most;
    # the context bucket, its last past the row's end.
    assert al.t_draft(64, 0, 8) == al.t_draft(64, 0, 5) == 30.0
    assert al.t_draft(64, 1023, 16) == 40.0 and al.t_draft(64, 1024, 20) == 41.0
    assert al.t_draft(64, 99999, 4) == 23.0 and al.t_draft(8, 0, 16) == 10.0
    # No accepted length yet: the round drafts (the table caps batch 40 at 8).
    assert al.decide(40, 0, SLOTS) == AlDecision(64, False, None, None, 30.0, 12.0)
    # Below the first row priced for both: never W=0.
    assert al.decide(8, 0, SLOTS) == AlDecision(8, False)


@pytest.mark.parametrize("mode, period", [("e4", 1024), ("alp", 0)])
def test_al_rounds_reject_bad_settings(mode, period) -> None:
    with pytest.raises(ValueError):
        _rounds(mode, period=period)
    # A table without both round times prices no round.
    for ms in ({}, {"w0_ms": TABLE.w0_ms}, {"draft_ms": TABLE.draft_ms}):
        table = WTable(1024, ((8, (8,)),), **ms)
        with pytest.raises(ValueError):
            AlRounds("alcost", COST_BS, VERIFY_NUM, table, 8, "cpu")


@pytest.mark.parametrize("mode, first_w0", [("alcost", 5), ("alp", 6)])
def test_al_rounds_go_w0_below_the_break_even(mode, first_w0) -> None:
    """The requests accept 3 tokens, then 1 a round: alcost goes W=0 once
    their mean (read two rounds late) falls below 0.95 of the break-even
    (2.5), alp at its next refresh (every 3 decode rounds)."""
    al = _rounds(mode, period=3)
    _round(al, None, num_extends=len(SLOTS))
    decisions = [_round(al, [3] * 40) for _ in range(2)]
    decisions += [_round(al, [1] * 40) for _ in range(6)]
    # The means read from the third decode round on: 3.0, 3.0, 7 / 3, 2.0.
    assert [d.al for d in decisions[:3]] == [None] * 3
    assert decisions[0].t_draft == 30.0 and decisions[0].t_w0 == 12.0
    w0 = [d.w0 for d in decisions]
    assert w0 == [False] * first_w0 + [True] * (8 - first_w0)
    d = decisions[first_w0]
    assert (d.t_draft, d.t_w0) == (pytest.approx(30.0), 12.0)
    assert d.al == (pytest.approx(7 / 3) if mode == "alcost" else 2.0)
    if mode == "alp":
        # Not refreshed since the first read.
        assert decisions[first_w0 - 1].al == 3.0
    # W=0 rounds' root verifies (9 here) do not count: the verifies of the
    # drafted trees (3, 3, then 1 until W=0) do.
    for _ in range(3):
        assert _round(al, [9] * 40).w0
    mean = {"alcost": 10 / 6, "alp": 11 / 7}[mode]
    assert al.requests.mean(SLOTS) == (pytest.approx(mean), 40)
    # Hysteresis around the break-even.
    assert al._switch(64, 1.04) and not al._switch(64, 1.06)
    al._w0[64] = False
    assert al._switch(64, 0.94) and not al._switch(64, 0.96)
    # New requests without a sample read the last batch's.
    al._w0[64] = True
    al.forget(SLOTS)
    assert al.decide(40, 0, SLOTS).al == pytest.approx(mean)
    assert "bs64" in al.summary() and "BE 2.500" in al.summary()


def test_e4p_decides_and_caps_by_the_path_scores() -> None:
    """e4p reads the batch-mean ranked path scores of drafting decode rounds
    two rounds late (not a flat round's): the verify width with the most
    predicted tokens per drafting ms caps the round (whatever the table's
    cap), W=0 when the W=0 round's rate beats it."""
    ranked = torch.zeros((MAX_BS * VERIFY_NUM,), dtype=torch.float32)
    flat = torch.zeros((1,), dtype=torch.int32)
    al = _rounds("e4p", ranked=ranked, flat=flat)
    assert al.requests is None and al.scores is not None
    ranked[:VERIFY_NUM] = torch.tensor(CURVE)
    decisions = [_round(al, None, last_scored=i > 0) for i in range(4)]
    assert [d.cap for d in decisions] == [None] * 4
    # The table's widths 4, 8, 16: 2.0 / 22, 3.2 / 30, 3.5 / 40 ms; the W=0
    # rate 1 / 12.
    d = al.decide(40, 0, SLOTS)
    assert (d.w0, d.cap, d.al, d.t_draft, d.t_w0) == (
        False,
        8,
        pytest.approx(3.2),
        pytest.approx(30.0),
        12.0,
    )
    # The table caps batch 64 at 4 from 1024 tokens; e4p does not.
    assert al.decide(64, 1024, SLOTS).cap == 8
    # Below the W=0 rows it still caps (batch 8: 3.2 / 10 beats 2.0 / 9 ms).
    assert al.decide(8, 0, SLOTS) == AlDecision(8, False, 8, pytest.approx(3.2), 10.0)
    # A flat round's scores, and a round not drafting, do not count.
    ranked[:VERIFY_NUM] = torch.tensor(CURVE) * 0.6
    flat.fill_(1)
    for _ in range(3):
        _round(al, None, last_scored=True)
    flat.fill_(0)
    for _ in range(3):
        _round(al, None, last_scored=False)
    assert al.decide(40, 0, SLOTS).cap == 8 and not al.decide(40, 0, SLOTS).w0
    # 1.92 / 30 ms is below 0.95 of 1 / 12 ms.
    for _ in range(3):
        _round(al, None, last_scored=True)
    d = al.decide(40, 0, SLOTS)
    assert d.w0 and d.cap == 8 and d.al == pytest.approx(1.92)
    assert "caps {8: " in al.summary()


class _Al:
    """An alcost policy's recorded decisions."""

    def __init__(self, mode: str = "alcost", w0: bool = False, cap=None) -> None:
        self.mode, self.w0, self.cap = mode, w0, cap
        self.decided, self.opened_rounds = [], []

    def decide(self, bs, ctx_len, slots):
        self.decided.append((bs, ctx_len, sorted(slots)))
        return AlDecision(0, self.w0, self.cap)

    def opened(self, decision, slots, num_extends, w0, last_scored):
        self.opened_rounds.append((tuple(slots), num_extends, w0, last_scored))


def _drafter(al: _Al, join: str = "decode", decode_bs: int = 4) -> SimpleNamespace:
    caps = []
    return SimpleNamespace(
        _al_rounds=al,
        _al_join=join,
        _decode_bs=decode_bs,
        _decode_ctx=1500,
        _last_scored=True,
        _round_slots=frozenset({1, 2, 3, 4, 7, 8}),
        input_buffers=SimpleNamespace(req_pool_indices_host=(7, 8, 1, 2, 3, 4)),
        policy=SimpleNamespace(set_verify_cap=lambda bs, cap: caps.append((bs, cap))),
        spec_num_tokens=16,
        caps=caps,
    )


def test_a_join_round_decides_by_the_last_decode_rounds_batch() -> None:
    open_round = EagleHarness._open_al_round
    al = _Al()
    drafter = _drafter(al)
    # A decode round: its own batch, context and requests.
    assert open_round(drafter, 6, 0, 6, 900, False) == (False, 6)
    assert al.decided[-1] == (6, 900, [1, 2, 3, 4, 7, 8])
    assert al.opened_rounds[-1] == ((7, 8, 1, 2, 3, 4), 0, False, True)
    assert drafter._last_scored
    # A prefill-only round of 2 joining a decode batch of 4: the last decode
    # round's batch and context, the joined requests' accepted lengths.
    assert open_round(drafter, 2, 2, 6, 700, False) == (False, 4)
    assert al.decided[-1] == (4, 1500, [1, 2, 3, 4, 7, 8])
    assert al.opened_rounds[-1] == ((7, 8), 2, False, True)
    assert not drafter._last_scored
    # "joined": the joined batch's, as offline; so before any decode round.
    assert open_round(_drafter(al, "joined"), 2, 2, 6, 700, False) == (False, 6)
    assert al.decided[-1] == (6, 700, [1, 2, 3, 4, 7, 8])
    assert open_round(_drafter(al, decode_bs=0), 2, 2, 6, 700, False) == (False, 6)
    # A mixed round verifies its whole batch: its own.
    assert open_round(drafter, 6, 2, 6, 800, False) == (False, 6)
    assert al.decided[-1] == (6, 800, [1, 2, 3, 4, 7, 8])
    # A K/V-only step's round is W=0 whatever the decision.
    assert open_round(drafter, 6, 0, 6, 900, True) == (True, 6)
    assert al.opened_rounds[-1][2] and not drafter._last_scored
    assert drafter.caps == []


def test_an_e4p_drafting_round_caps_its_verify_batchs_width() -> None:
    open_round = EagleHarness._open_al_round
    drafter = _drafter(_Al("e4p", cap=8))
    open_round(drafter, 6, 0, 6, 900, False)
    open_round(drafter, 2, 2, 6, 700, False)
    assert drafter.caps == [(6, 8), (4, 8)]
    # No prediction yet: the verify window.
    drafter._al_rounds.cap = None
    open_round(drafter, 6, 0, 6, 900, False)
    assert drafter.caps[-1] == (6, 16)
    # W=0 rounds publish no verify.
    drafter._al_rounds.w0 = True
    open_round(drafter, 6, 0, 6, 900, False)
    assert len(drafter.caps) == 3
