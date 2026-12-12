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

"""EAGLE-Harness automatic verify caps: the cap bandit and the epochs that
score it (host; device totals on the GPU)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.auto_cap import (  # noqa: E402
    W0_ARM,
    AutoCapRounds,
    CapBandit,
)

WINDOW = 16
ARMS = (4, 8, 16)


def test_bandit_explores_widest_first_around_the_running_epoch() -> None:
    """Every arm runs once, widest first; the running (unscored) arm is
    never chosen again while others are unscored."""
    bandit = CapBandit(ARMS, min_epochs=1)
    assert bandit.arms == [16, 8, 4] and bandit.current == 16
    # The first epoch's score lands while the second runs the same arm.
    bandit.record(16, 100.0)
    assert bandit.choose() == 8
    bandit.record(16, 100.0)
    assert bandit.choose() == 4
    bandit.record(8, 120.0)
    # Explored: the best.
    assert bandit.choose() == 8
    assert bandit.incumbent == 8


def test_bandit_switches_only_past_the_margin() -> None:
    bandit = CapBandit(ARMS, alpha=1.0, margin=0.05, hold_epochs=100, min_epochs=1)
    for arm, score in ((16, 100.0), (8, 110.0), (4, 90.0)):
        bandit.record(arm, score)
    assert bandit.choose() == 8
    # 4% better: not enough.
    bandit.record(16, 114.0)
    assert bandit.choose() == 8
    bandit.record(16, 120.0)
    assert bandit.choose() == 16 and bandit.incumbent == 16


def test_bandit_averages_scores() -> None:
    bandit = CapBandit(ARMS, alpha=0.25)
    bandit.record(8, 100.0)
    bandit.record(8, 200.0)
    assert bandit.scores[8] == pytest.approx(125.0)
    assert bandit.epochs[8] == 2


def test_bandit_probes_neighbours_alternately() -> None:
    """After ``hold_epochs`` decisions on the incumbent it runs a narrower
    neighbour, then the incumbent, then a wider neighbour."""
    bandit = CapBandit(ARMS, hold_epochs=2, min_epochs=1, max_hold=2, prune=1.0)
    for arm, score in ((16, 100.0), (8, 120.0), (4, 90.0)):
        bandit.record(arm, score)
    picks = [bandit.choose() for _ in range(9)]
    assert picks == [8, 8, 4, 8, 8, 16, 8, 8, 4]
    # At an end, the only neighbour.
    edge = CapBandit(ARMS, hold_epochs=0, min_epochs=1, prune=1.0)
    for arm, score in ((16, 90.0), (8, 100.0), (4, 120.0)):
        edge.record(arm, score)
    assert [edge.choose() for _ in range(2)] == [8, 8]


def test_bandit_backs_off_and_prunes_probes() -> None:
    """Probes that keep the incumbent double the interval (up to
    ``max_hold``); a neighbour scored past ``prune`` below is not probed."""
    bandit = CapBandit(ARMS, hold_epochs=1, min_epochs=1, max_hold=4, prune=0.1)
    for arm, score in ((16, 100.0), (8, 105.0), (4, 80.0)):
        bandit.record(arm, score)
    picks = [bandit.choose() for _ in range(16)]
    # 4 is pruned (24% below): every probe is the wider 16, at intervals 1, 2, 4, 4.
    assert picks == [8, 16, 8, 8, 16, 8, 8, 8, 8, 16, 8, 8, 8, 8, 16, 8]
    # A new incumbent resets the interval.
    bandit.record(16, 140.0)
    assert [bandit.choose() for _ in range(3)] == [16, 8, 16]
    # Both neighbours pruned: no probe.
    lone = CapBandit(ARMS, hold_epochs=0, min_epochs=1, prune=0.05)
    for arm, score in ((16, 80.0), (8, 100.0), (4, 80.0)):
        lone.record(arm, score)
    assert [lone.choose() for _ in range(3)] == [8, 8, 8]


def test_bandit_starts_from_a_prior() -> None:
    """A prior arm is the first incumbent: no warm-up or trial epochs, the
    first probe wider; it holds until it is scored itself."""
    bandit = CapBandit(ARMS, prior=8, hold_epochs=1, max_hold=1, prune=1.0)
    assert bandit.seeded and bandit.current == 8 and bandit.incumbent == 8
    assert [bandit.choose() for _ in range(4)] == [8, 16, 8, 4]
    # Only a challenger scored: the prior holds.
    bandit.record(16, 200.0)
    assert bandit.choose() == 8 and bandit.incumbent == 8
    bandit.record(8, 100.0)
    assert bandit.choose() == 16 and bandit.incumbent == 16
    # The widest arm, or no arm, is no prior.
    assert not CapBandit(ARMS, prior=16).seeded
    assert not CapBandit(ARMS, prior=5).seeded


def test_auto_cap_applies_its_prior_at_once() -> None:
    """Prior caps apply before the first round; a bandit seeded with its
    cost data batch size's prior arm never runs the widest arm unasked."""
    policy, clock = _FakePolicy(), _Clock()
    auto = _auto(policy, clock, prior=[WINDOW] * 6 + [8] * 3, hold_epochs=100)
    assert policy.verify_cap == [WINDOW] * 6 + [8] * 3
    _serve(auto, policy, clock, 7, 8 * 3, extends=False)
    bandit = auto.bandits[8]
    assert bandit.seeded and bandit.incumbent == 8
    assert bandit.epochs[16] == 0 and bandit.epochs[8] >= 1
    assert policy.verify_cap == [WINDOW] * 6 + [8] * 3
    # Batch size 1's arms (8, 16) under a prior of 16: unseeded.
    _serve(auto, policy, clock, 1, 8, extends=False)
    assert not auto.bandits[1].seeded


def test_bandit_holds_the_widest_arm_for_min_epochs() -> None:
    bandit = CapBandit(ARMS, min_epochs=3)
    bandit.record(16, 100.0)
    assert bandit.choose() == 16
    bandit.record(16, 100.0)
    assert bandit.choose() == 16
    bandit.record(16, 100.0)
    assert bandit.choose() == 8


def test_bandit_retreats_to_the_safe_arm() -> None:
    bandit = CapBandit(ARMS, min_epochs=1, hold_epochs=1, prune=1.0)
    bandit.record(16, 100.0)
    assert bandit.choose() == 8
    # Exploring, nothing held yet: back to the widest.
    bandit.retreat()
    assert bandit.current == 16
    for arm, score in ((8, 120.0), (4, 90.0)):
        bandit.record(arm, score)
    assert bandit.choose() == 8
    # A probe of the incumbent 8: back to it.
    assert bandit.choose() == 4
    bandit.retreat()
    assert bandit.current == 8


def test_bandit_refuses_bad_arguments() -> None:
    with pytest.raises(ValueError, match="at least one arm"):
        CapBandit(())
    with pytest.raises(ValueError, match="alpha"):
        CapBandit(ARMS, alpha=0.0)
    with pytest.raises(ValueError, match="min_epochs"):
        CapBandit(ARMS, min_epochs=0)
    with pytest.raises(ValueError, match="not an arm"):
        CapBandit(ARMS).record(2, 1.0)


W0_ARMS = (*ARMS, W0_ARM)


def test_bandit_enters_w0_by_a_wider_margin_than_it_leaves() -> None:
    """W=0 takes over a drafting incumbent only past ``w0_margin``, and a
    drafting arm takes it back past ``margin``: switches need a clear lead."""
    bandit = CapBandit(W0_ARMS, alpha=1.0, hold_epochs=100, min_epochs=1)
    assert bandit.w0 and bandit.arms == [16, 8, 4, 1]
    for arm, score in ((16, 100.0), (8, 110.0), (4, 90.0), (W0_ARM, 100.0)):
        bandit.record(arm, score)
    assert bandit.choose() == 8
    # 2.7% better: under the W=0 margin (it would pass the drafting one).
    bandit.record(W0_ARM, 113.0)
    assert bandit.choose() == 8
    bandit.record(W0_ARM, 116.0)
    assert bandit.choose() == W0_ARM and bandit.incumbent == W0_ARM
    # 1% better: W=0 holds; 2.6% better: drafting resumes.
    bandit.record(8, 117.0)
    assert bandit.choose() == W0_ARM
    bandit.record(8, 119.0)
    assert bandit.choose() == 8 and bandit.incumbent == 8
    # W=0 alone, or no W=0 arm: no W=0 handling.
    assert not CapBandit((W0_ARM,)).w0 and not CapBandit(ARMS).w0


def test_bandit_probes_w0_every_other_probe() -> None:
    """A drafting incumbent's probes alternate between W=0 and its
    neighbours; a pruned W=0 is not probed; a W=0 incumbent probes the best
    drafting arm."""
    bandit = CapBandit(W0_ARMS, hold_epochs=2, min_epochs=1, max_hold=2, prune=1.0)
    for arm, score in ((16, 100.0), (8, 120.0), (4, 90.0), (W0_ARM, 80.0)):
        bandit.record(arm, score)
    picks = [bandit.choose() for _ in range(12)]
    assert picks == [8, 8, 4, 8, 8, 1, 8, 8, 16, 8, 8, 1]
    pruned = CapBandit(W0_ARMS, hold_epochs=2, min_epochs=1, max_hold=2, prune=0.15)
    for arm, score in ((16, 110.0), (8, 120.0), (4, 90.0), (W0_ARM, 80.0)):
        pruned.record(arm, score)
    assert [pruned.choose() for _ in range(6)] == [8, 8, 16, 8, 8, 16]
    w0 = CapBandit(W0_ARMS, hold_epochs=2, min_epochs=1, max_hold=2, prune=1.0)
    for arm, score in ((16, 100.0), (8, 110.0), (4, 90.0), (W0_ARM, 130.0)):
        w0.record(arm, score)
    assert [w0.choose() for _ in range(6)] == [1, 1, 8, 1, 1, 8]
    # Every drafting arm pruned: the W=0 incumbent is not probed away.
    lone = CapBandit(W0_ARMS, hold_epochs=0, min_epochs=1, prune=0.05)
    for arm, score in ((16, 100.0), (8, 110.0), (4, 90.0), (W0_ARM, 130.0)):
        lone.record(arm, score)
    assert [lone.choose() for _ in range(3)] == [1, 1, 1]


def test_paired_scores_judge_outliers_by_their_kind() -> None:
    """W=0 rounds are far shorter than drafting ones: an epoch is an outlier
    against the fastest arm of its own kind only."""
    bandit = CapBandit((16, 8, W0_ARM), min_epochs=1)
    tokens = [float(min(w, 5)) * 10 for w in range(1, WINDOW + 1)]
    assert bandit.record_epoch(16, 10, 1.0, tokens)
    assert bandit.record_epoch(W0_ARM, 10, 0.3, tokens)
    # 0.08 s rounds: over twice W=0's, within twice 16's.
    assert bandit.record_epoch(8, 10, 0.8, tokens)
    # W=0's share is the root's: one token of five.
    assert bandit.shares[W0_ARM] == pytest.approx(0.2)
    assert bandit.scores[W0_ARM] == pytest.approx(0.2 * 5 / 0.03)
    # A stalled W=0 epoch.
    assert not bandit.record_epoch(W0_ARM, 10, 0.7, tokens)
    assert bandit.epochs[W0_ARM] == 1


class _FakePolicy:
    """The policy calls auto cap rounds make (caps the least of every source's)."""

    def __init__(self, max_bs: int = 8, base_cap: int = WINDOW) -> None:
        self.cost_batch_size = [0, 1, 2, 4, 4, 4, 8, 8, 8][: max_bs + 1]
        self.base_verify_cap = [base_cap] * (max_bs + 1)
        self.verify_cap = list(self.base_verify_cap)
        self.sources: dict[str, list[int]] = {}

    def set_verify_cap(self, caps, *, source):
        self.sources[source] = list(caps)
        caps = list(self.base_verify_cap)
        for source_caps in self.sources.values():
            caps = [min(c, s) for c, s in zip(caps, source_caps)]
        self.verify_cap = caps


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _arms(bs: int) -> tuple[int, ...]:
    return (8, 16) if bs == 1 else ARMS


def _auto(policy, clock, **kwargs) -> AutoCapRounds:
    kwargs.setdefault("epoch_rounds", 8)
    return AutoCapRounds(
        policy,
        _arms,
        window=WINDOW,
        recorder=True,
        file_group=None,
        max_bs=8,
        device=torch.device("cpu"),
        clock=clock,
        **kwargs,
    )


# Each request's accepted path slots (5 tokens; 4 in the first 8 slots, 3 in the
# first 4) and the round seconds at each verify cap: cap 8 serves best.
_PATH = (0, 1, 3, 6, 12)
_SECONDS = {16: 1.0, 8: 0.7, 4: 0.6}


def _accept(auto: AutoCapRounds, bs: int, cap: int) -> None:
    """A round verified at width ``cap``: the path within its first ``cap`` slots."""
    slots = [s for s in _PATH if s < cap]
    auto.path.fill_(-1)
    for b in range(bs):
        auto.path[b, : len(slots)] = torch.tensor(slots) + b * WINDOW


def _serve(auto: AutoCapRounds, policy, clock, bs: int, rounds: int, **kw) -> None:
    for _ in range(rounds):
        cap = policy.verify_cap[bs]
        _accept(auto, bs, cap)
        clock.now += _SECONDS[cap]
        auto.next_round(bs, **kw)


def test_auto_cap_settles_on_the_fastest_width() -> None:
    """Serving a batch of 7 (cost batch size 8) explores 16, 8, 4 and then
    holds 8, capping every live size of cost batch size 8 alone."""
    policy, clock = _FakePolicy(), _Clock()
    auto = _auto(policy, clock, hold_epochs=100, min_epochs=1)
    _serve(auto, policy, clock, 7, 8 * 6, extends=False)
    bandit = auto.bandits[8]
    # Clean rounds: 6 per epoch, past the first epoch's first round and the warmup.
    # Each arm: its share of the widest arm's tokens per round over its round time.
    assert bandit.round_seconds == pytest.approx({16: 1.0, 8: 0.7, 4: 0.6})
    assert bandit.shares == pytest.approx({16: 1.0, 8: 0.8, 4: 0.6})
    assert bandit.scores[16] == pytest.approx(7 * 5 / 1.0)
    assert bandit.scores[8] == pytest.approx(7 * 4 / 0.7)
    assert bandit.scores[4] == pytest.approx(7 * 3 / 0.6)
    assert bandit.incumbent == 8
    assert policy.verify_cap == [WINDOW] * 6 + [8, 8, 8]
    assert policy.sources.keys() == {"auto_cap"}
    assert auto.epochs_booked == 6 and auto.epochs_dropped == 0
    assert auto.summary() == (
        "bs8 cap=8 [16:35 8:40* 4:35] ms[16:1000.0 8:700.0 4:600.0] "
        "share[8:0.800 4:0.600] (epochs 6 booked, 0 dropped)"
    )


def test_paired_scores_drop_stalled_epochs() -> None:
    """An epoch of rounds over twice the fastest arm's (a host stall) books
    nothing; the arms keep their scores."""
    bandit = CapBandit(ARMS, min_epochs=1)
    tokens = [float(min(w, 5)) * 10 for w in range(1, WINDOW + 1)]
    assert bandit.record_epoch(16, 10, 1.0, tokens)
    assert bandit.record_epoch(8, 10, 0.8, tokens)
    scores = dict(bandit.scores)
    assert scores[8] == pytest.approx(50 / 0.8)
    assert not bandit.record_epoch(8, 10, 1.7, tokens)
    assert bandit.scores == scores and bandit.epochs[8] == 1


def test_auto_cap_books_clean_rounds_only() -> None:
    """Prefill rounds, the rounds after them and a changed batch are not
    clean; an epoch with under half its rounds clean books nothing."""
    policy, clock = _FakePolicy(), _Clock()
    auto = _auto(policy, clock)
    _serve(auto, policy, clock, 7, 4, extends=False)
    _serve(auto, policy, clock, 7, 2, extends=True)
    _serve(auto, policy, clock, 7, 2, extends=False)
    # Rounds 2, 3 and 7 clean (0: no previous, 1: warmup, 4..6 prefill or after).
    assert auto.epochs_dropped == 1 and auto.epochs_booked == 0
    assert int(auto._total[-1]) == 3 * 7 * 5
    _serve(auto, policy, clock, 7, 4, extends=False)
    _serve(auto, policy, clock, 6, 4, extends=False)
    # Rounds 10, 11, 13..15 (8, 9: warmup, 12: the batch changed), all of cost batch size 8.
    assert auto.epochs_booked == 1 and auto.epochs_dropped == 1
    assert int(auto._total[-1]) == 3 * 7 * 5 + 2 * 7 * 5 + 3 * 6 * 5


def test_auto_cap_drops_epochs_of_two_batch_sizes() -> None:
    policy, clock = _FakePolicy(), _Clock()
    auto = _auto(policy, clock)
    _serve(auto, policy, clock, 7, 5, extends=False)
    _serve(auto, policy, clock, 2, 3, extends=False)
    assert auto.epochs_dropped == 1 and auto.epochs_booked == 0


def test_auto_cap_skips_rounds_another_source_caps() -> None:
    """A round whose cap another source narrowed below the bandit's arm is
    not the arm's."""
    policy, clock = _FakePolicy(), _Clock()
    auto = _auto(policy, clock)
    policy.set_verify_cap([4] * 9, source="live_costs_seed")
    _serve(auto, policy, clock, 7, 8, extends=False)
    assert auto.epochs_dropped == 1 and int(auto._total[-1]) == 0


def test_auto_cap_arms_stay_under_the_base_cap() -> None:
    policy, clock = _FakePolicy(base_cap=8), _Clock()
    auto = _auto(policy, clock, min_epochs=1)
    _serve(auto, policy, clock, 7, 8 * 4, extends=False)
    assert auto.bandits[8].arms == [8, 4]
    assert set(auto.bandits[8].scores) == {8, 4}


def test_auto_cap_rare_batch_sizes_retreat_uncapped() -> None:
    """A cost data batch size whose trial epoch is never booked (served
    for a few rounds now and then) goes back to no cap; the one served keeps
    its bandit's choice."""
    policy, clock = _FakePolicy(), _Clock()
    auto = _auto(policy, clock, min_epochs=1, hold_epochs=100)
    # An epoch of batch 3 (cost batch size 4) books 16; it then tries 8.
    _serve(auto, policy, clock, 3, 8, extends=False)
    assert auto.bandits[4].current == 8 and policy.verify_cap[3] == 8
    # Batch 7 alone from now on: past two decisions batch 3 is uncapped again.
    _serve(auto, policy, clock, 7, 8 * 2, extends=False)
    assert policy.verify_cap[3] == 8
    _serve(auto, policy, clock, 7, 8, extends=False)
    assert auto.bandits[4].current == 16
    assert policy.verify_cap[3:6] == [WINDOW] * 3
    assert auto.bandits[8].current == 8 and policy.verify_cap[7] == 8


def test_auto_cap_refuses_short_epochs() -> None:
    with pytest.raises(ValueError, match="more than 2 rounds"):
        _auto(_FakePolicy(), _Clock(), epoch_rounds=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_auto_cap_books_device_totals_an_epoch_late() -> None:
    """On the GPU the total lands in pinned memory behind an event; an
    epoch is booked once its snapshot landed, by the next epoch at latest."""
    policy, clock = _FakePolicy(), _Clock()
    auto = AutoCapRounds(
        policy,
        _arms,
        window=WINDOW,
        epoch_rounds=4,
        recorder=True,
        file_group=None,
        max_bs=8,
        device=torch.device("cuda"),
        clock=clock,
    )
    for _ in range(12):
        cap = policy.verify_cap[7]
        _accept(auto, 7, cap)
        clock.now += _SECONDS[cap]
        auto.next_round(7, extends=False)
        torch.cuda.synchronize()
    # Epochs 1 and 2 booked (by the closes of 2 and 3), epoch 3 at the latest pending.
    assert auto.epochs_booked >= 2
    assert auto.bandits[8].scores[16] == pytest.approx(7 * 5 / 1.0)


def _serve_w0(auto: AutoCapRounds, policy, clock, bs: int, rounds: int, seconds):
    """``_serve`` with W=0 rounds (the root alone accepted) where chosen."""
    for _ in range(rounds):
        cap = W0_ARM if auto.skip[bs] else policy.verify_cap[bs]
        _accept(auto, bs, cap)
        clock.now += seconds[cap]
        auto.next_round(bs, extends=False)


@pytest.mark.parametrize("w0_seconds, chosen", [(0.15, W0_ARM), (0.25, 8)])
def test_auto_cap_weighs_w0_rounds(w0_seconds, chosen) -> None:
    """With ``w0`` every bandit also scores W=0 rounds (one accepted token
    per request): one fast enough runs W=0 for its cost batch size alone,
    leaving its verify cap at the base; one too slow is never chosen."""
    policy, clock = _FakePolicy(), _Clock()
    auto = _auto(policy, clock, hold_epochs=100, min_epochs=1, w0=True)
    seconds = {**_SECONDS, W0_ARM: w0_seconds}
    _serve_w0(auto, policy, clock, 7, 8 * 8, seconds)
    bandit = auto.bandits[8]
    assert bandit.arms == [16, 8, 4, W0_ARM]
    assert bandit.shares[W0_ARM] == pytest.approx(0.2)
    assert bandit.scores[W0_ARM] == pytest.approx(7 * 1 / w0_seconds)
    assert bandit.incumbent == chosen
    assert auto.skip == [False] * 6 + [chosen == W0_ARM] * 3
    cap = WINDOW if chosen == W0_ARM else chosen
    assert policy.verify_cap == [WINDOW] * 6 + [cap] * 3
    assert auto.epochs_dropped == 0
