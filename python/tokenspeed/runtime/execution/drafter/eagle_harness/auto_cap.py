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

"""EAGLE-Harness automatic verify caps: each batch size's verify width cap
chosen by the accepted tokens per second its rounds reach.

The policy sizes each round's verify from modelled costs and acceptance; a
cap (``DevicePolicy.set_verify_cap``) bounds it to a narrower verify graph.
Which cap serves fastest depends on the batch, the context and the requests,
so :class:`AutoCapRounds` measures it: serving runs in epochs of
``epoch_rounds`` rounds, each at one cap per cost data batch size, booking
the host time and the accepted tokens of its clean rounds (same batch, no
prefill, the cap applied). The tokens are booked at every narrower width
too: a verify tree lists its nodes in rank order, so the accepted path's
nodes in the first ``w`` slots are what a verify of width ``w`` would have
accepted. A cap's score (:meth:`CapBandit.record_epoch`) is then the widest
width's tokens per round times the cap's share of them on the same rounds,
over the cap's own round time: paired on the same requests, the acceptance
is compared without the noise of which requests each epoch served, and the
round time carries every cost of the cap (the verify, and the drafting
sized to the verify widths). :class:`CapBandit` turns the scores into the
next epoch's cap: once the widest width (no cap) has
``min_epochs`` epochs it tries every narrower width once, then holds the
best, and every ``hold_epochs`` epochs probes a neighbouring width so the
choice follows the context as it grows; the interval doubles after each
probe that keeps the incumbent (up to ``max_hold``), and a width scored
``prune`` below the best is not probed, so a settled choice spends little
on exploring. A batch size served too rarely to
book its trial or probe epoch soon goes back to its safe width, so rare
batch sizes run uncapped instead of at an unscored width.

With W=0 rounds (``TOKENSPEED_EAGLE_HARNESS_W0=auto``) every bandit has a
width-1 arm, :data:`W0_ARM`: rounds that draft nothing and verify each
request's root alone. Its paired share is the root's (one token per request
and round) over the widest width's tokens, over its own, shorter, rounds.
Every other probe tries it (unless pruned), and it takes over only by
``w0_margin``, so serving switches in or out of W=0 on a clear, lasting
difference alone.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import TYPE_CHECKING

import torch

from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    first_rank_value,
)

if TYPE_CHECKING:
    import torch.distributed as dist

    from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (
        DevicePolicy,
    )

__all__ = ["AutoCapRounds", "CapBandit", "W0_ARM"]

logger = logging.getLogger(__name__)

# The W=0 arm: rounds drafting nothing, each request's root verified alone.
W0_ARM = 1


class CapBandit:
    """One cost data batch size's verify cap: arms are its verify graph
    widths (the widest, the window, is no cap), scored by their throughput:
    an exponential average of their epochs' scores (:meth:`record`), or of
    the measures paired scores combine (:meth:`record_epoch`).

    :meth:`choose` returns the next epoch's arm, given that the current one's
    epoch is still running (its score lands a decision later): the widest
    arm until it has ``min_epochs`` epochs, then an arm never scored, widest
    first; else the best (a challenger must beat the
    incumbent by ``margin``), except every ``hold_epochs`` decisions on it a
    neighbour, alternately narrower and wider, for one epoch. Each probe
    that leaves the incumbent in place doubles the interval up to
    ``max_hold``; a new incumbent resets it. A neighbour scored over
    ``prune`` (a fraction) below the incumbent is not probed. A ``prior``
    arm narrower than the widest starts as the incumbent, explored only by
    the probes (the first one wider).

    A :data:`W0_ARM` among several arms is W=0: every other probe of a
    drafting incumbent tries it instead of a neighbour (unless pruned),
    and it takes over by ``w0_margin`` (it leaves by ``margin``), a wider
    band so the choice does not flap between drafting and W=0. A W=0
    incumbent's probe is the best drafting arm. Outlier epochs are judged
    against the arms of their kind (W=0 rounds are much shorter).
    """

    def __init__(
        self,
        arms: tuple[int, ...] | list[int],
        *,
        alpha: float = 0.3,
        margin: float = 0.02,
        hold_epochs: int = 6,
        min_epochs: int = 3,
        outlier: float = 2.0,
        max_hold: int = 48,
        prune: float = 0.08,
        prior: int | None = None,
        w0_margin: float = 0.05,
    ) -> None:
        if not arms:
            raise ValueError("a verify cap bandit needs at least one arm")
        if min_epochs < 1:
            raise ValueError(f"min_epochs is at least 1, got {min_epochs}")
        if not 0 < alpha <= 1:
            raise ValueError(f"score average alpha is in (0, 1], got {alpha}")
        self.arms = sorted(set(arms), reverse=True)
        self.alpha = alpha
        self.margin = margin
        self.hold_epochs = hold_epochs
        self.min_epochs = min_epochs
        self.outlier = outlier
        self.max_hold = max(max_hold, hold_epochs)
        self.prune = prune
        self.w0_margin = w0_margin
        # Whether W=0 is an arm beside drafting ones.
        self.w0 = W0_ARM in self.arms and len(self.arms) > 1
        # Whether the next probe of a drafting incumbent tries W=0.
        self._probe_w0 = False
        self.scores: dict[int, float] = {}
        self.epochs: dict[int, int] = {arm: 0 for arm in self.arms}
        # Paired scores: each arm's seconds per round, the widest arm's tokens
        # per round and each arm's share of them on the widest arm's rounds.
        self.round_seconds: dict[int, float] = {}
        self.widest_tokens: float | None = None
        self.shares: dict[int, float] = {}
        self.current = self.arms[0]
        self.incumbent: int | None = None
        self._held = 0
        self._hold = hold_epochs
        self._probe_down = True
        # A prior narrower than the widest arm starts as the incumbent: no
        # warm-up or trial epochs; the first probe is wider (it books the
        # shares that score the prior).
        self.seeded = prior is not None and prior in self.arms and prior != self.arms[0]
        if self.seeded:
            self.current = self.incumbent = prior
            self._probe_down = False

    def record(self, arm: int, score: float) -> None:
        """Book an epoch of ``arm`` that reached ``score`` (tokens per second)."""
        if arm not in self.epochs:
            raise ValueError(f"verify cap {arm} is not an arm of {self.arms}")
        self.epochs[arm] += 1
        last = self.scores.get(arm)
        self.scores[arm] = score if last is None else last + self.alpha * (score - last)

    def record_epoch(
        self, arm: int, rounds: int, seconds: float, tokens: list[float]
    ) -> bool:
        """Book an epoch of ``arm``: ``rounds`` rounds in ``seconds``, whose
        verifies accepted ``tokens[w - 1]`` tokens in their first ``w``
        slots. Then every arm with a round time and a share (the widest
        arm's epochs book the shares) scores its share of the widest arm's
        tokens per round over its own seconds per round.

        Returns False, booking nothing, for an epoch whose rounds took over
        ``outlier`` times the fastest arm's (a host stall, not the cap)."""
        if arm not in self.epochs:
            raise ValueError(f"verify cap {arm} is not an arm of {self.arms}")
        round_seconds = seconds / rounds
        # W=0 rounds draft nothing: judged against their own kind's.
        peers = [
            s
            for a, s in self.round_seconds.items()
            if (a == W0_ARM) == (arm == W0_ARM) or not self.w0
        ]
        if peers and round_seconds > self.outlier * min(peers):
            return False
        self.epochs[arm] += 1
        self.round_seconds[arm] = self._average(
            self.round_seconds.get(arm), round_seconds
        )
        widest = self.arms[0]
        total = tokens[arm - 1]
        if arm == widest and total > 0:
            self.widest_tokens = self._average(self.widest_tokens, total / rounds)
            for a in self.arms:
                self.shares[a] = self._average(
                    self.shares.get(a), tokens[a - 1] / total
                )
        if self.widest_tokens is not None:
            for a, round_seconds in self.round_seconds.items():
                if a in self.shares and round_seconds > 0:
                    self.scores[a] = self.shares[a] * self.widest_tokens / round_seconds
        return True

    def _average(self, last: float | None, value: float) -> float:
        return value if last is None else last + self.alpha * (value - last)

    def choose(self) -> int:
        """The next epoch's arm (also :attr:`current`)."""
        if not self.seeded:
            if self.epochs[self.arms[0]] < self.min_epochs:
                self.current = self.arms[0]
                return self.current
            unscored = [
                a for a in self.arms if a not in self.scores and a != self.current
            ]
            if unscored:
                self.current = unscored[0]
                return self.current
            if not self.scores:
                return self.current
        incumbent = self.incumbent
        if self.scores and (incumbent is None or incumbent in self.scores):
            best = max(self.scores, key=lambda a: (self.scores[a], a))
            margin = self.w0_margin if self.w0 and best == W0_ARM else self.margin
            if incumbent is None or (
                best != incumbent
                and self.scores[best] > self.scores[incumbent] * (1 + margin)
            ):
                if best != incumbent:
                    self._held = 0
                    self._hold = self.hold_epochs
                incumbent = self.incumbent = best
        self._held += 1
        if self._held > self._hold and len(self.arms) > 1:
            self._held = 0
            # Back off (a probe that wins resets it with the new incumbent).
            self._hold = min(2 * self._hold, self.max_hold)
            self.current = self._probe(incumbent)
            return self.current
        self.current = incumbent
        return self.current

    def retreat(self) -> None:
        """Back to the safe arm (the incumbent, else the widest) when the
        current one's epoch could not be booked."""
        self.current = self.arms[0] if self.incumbent is None else self.incumbent
        self._held = 0

    def _probe(self, incumbent: int) -> int:
        """The arm a probe of ``incumbent`` tries: with W=0 an arm, every
        other probe of a drafting incumbent W=0 (unless pruned), and a W=0
        incumbent's the best drafting arm (unless pruned); else
        :meth:`_neighbour`."""
        if not self.w0:
            return self._neighbour(incumbent)
        floor = self.scores.get(incumbent, 0.0) * (1 - self.prune)
        if incumbent == W0_ARM:
            drafting = [a for a in self.arms if a != W0_ARM]
            best = max(drafting, key=lambda a: (self.scores.get(a, floor), a))
            return best if self.scores.get(best, floor) >= floor else incumbent
        probe_w0, self._probe_w0 = self._probe_w0, not self._probe_w0
        if probe_w0 and self.scores.get(W0_ARM, floor) >= floor:
            return W0_ARM
        return self._neighbour(incumbent)

    def _neighbour(self, arm: int) -> int:
        """The neighbour of ``arm`` to probe, alternately narrower and wider
        (``arm`` itself when both are pruned)."""
        i = self.arms.index(arm)
        floor = self.scores.get(arm, 0.0) * (1 - self.prune)
        near = [
            j
            for j in (i + 1, i - 1)
            if 0 <= j < len(self.arms) and self.scores.get(self.arms[j], floor) >= floor
        ]
        if not near:
            return arm
        down = self._probe_down
        self._probe_down = not down
        if len(near) == 1 or down:
            return self.arms[near[0]]
        return self.arms[near[1]]

    def summary(self) -> str:
        scores = " ".join(
            f"{a}:{self.scores[a]:.0f}" + ("*" if a == self.incumbent else "")
            for a in self.arms
            if a in self.scores
        )
        text = f"cap={self.current} [{scores}]"
        if self.round_seconds:
            ms = " ".join(
                f"{a}:{1000 * self.round_seconds[a]:.1f}"
                for a in self.arms
                if a in self.round_seconds
            )
            shares = " ".join(
                f"{a}:{self.shares[a]:.3f}" for a in self.arms[1:] if a in self.shares
            )
            text += f" ms[{ms}] share[{shares}]"
        return text


class AutoCapRounds:
    """A tree drafter's automatic verify caps
    (``TOKENSPEED_EAGLE_HARNESS_AUTO_CAP``).

    Rank 0 counts each round's accepted tokens at every width on the device
    (``draft`` copies the round's accepted paths into :attr:`path`, inside
    the decode graph; :meth:`next_round` adds the live rows' path nodes
    below each width to a device total on clean rounds) and the host time
    between rounds. Every
    ``epoch_rounds`` rounds it snapshots the total into pinned memory, books
    the epoch the previous snapshot closed (landed by then, so the host never
    waits), and the TP ranks apply rank 0's caps (``first_rank_value``).

    A round is clean when its batch and the previous round's are the same, no
    request prefills in either, its batch size's cap is its bandit's arm, and
    it is past the epoch's first ``warmup_rounds`` rounds (the last epoch's
    cap may still size them). An epoch with fewer than half its rounds clean,
    or clean rounds of more than one cost data batch size, books nothing. A
    cost data batch size none of whose epochs was booked in the last
    ``stale_epochs`` decisions retreats to its safe arm (:meth:`CapBandit.retreat`).

    Args:
        policy: The device policy whose caps it sets.
        arms: The verify graph widths of a live batch size (its arms).
        window: The verify window (slots per request of an accepted path).
        epoch_rounds: Rounds per epoch.
        recorder: This rank measures (rank 0).
        file_group: The TP ranks' CPU group (None: this rank alone).
        max_bs: The largest batch ``draft`` copies accept lengths of.
        device: The accept lengths' device.
        prior: Caps per live batch size (index 0..max_bs) the bandits start
            from: each cost data batch size's widest arm not above its own
            entry is its first incumbent, applied at once (None: no cap).
        stale_epochs: Decisions without a booked epoch before a cost data
            batch size retreats to its safe arm.
        w0: Every bandit also weighs W=0 (:data:`W0_ARM`); a batch size whose
            bandit's arm is W=0 runs W=0 rounds (:attr:`skip`), its verify
            cap left at the base (W=0 rounds run no policy).
        bandit_kwargs: Passed to each :class:`CapBandit`.
    """

    def __init__(
        self,
        policy: DevicePolicy,
        arms,
        *,
        window: int,
        epoch_rounds: int,
        recorder: bool,
        file_group: dist.ProcessGroup | None,
        max_bs: int,
        device: torch.device,
        warmup_rounds: int = 2,
        stale_epochs: int = 2,
        clock=time.perf_counter,
        prior: list[int] | None = None,
        w0: bool = False,
        **bandit_kwargs,
    ) -> None:
        if epoch_rounds <= warmup_rounds:
            raise ValueError(
                f"auto cap epochs need more than {warmup_rounds} rounds, "
                f"got {epoch_rounds}"
            )
        self.policy = policy
        self.arms = arms
        self.epoch_rounds = epoch_rounds
        self.recorder = recorder
        self.file_group = file_group
        self.warmup_rounds = warmup_rounds
        self.stale_epochs = stale_epochs
        self.clock = clock
        self.bandit_kwargs = bandit_kwargs
        self.bandits: dict[int, CapBandit] = {}
        # Decisions since each cost data batch size's last booked epoch.
        self._stale: dict[int, int] = {}
        self.rounds = 0
        self.epochs_booked = 0
        self.epochs_dropped = 0
        self.window = window
        # The verify's accepted paths: flat indices (request * window + slot), -1 past.
        self.path = torch.full((max_bs, window), -1, dtype=torch.int32, device=device)
        self._widths = torch.arange(1, window + 1, device=device)
        # Accepted path nodes in the first w slots, at w - 1.
        self._total = torch.zeros((window,), dtype=torch.int64, device=device)
        # Snapshots of the total not yet booked: (event, pinned total, epoch).
        self._snapshots: deque = deque()
        self._last_total = [0] * window
        # The open epoch: its clean rounds' host time, count and cost batch sizes.
        self._epoch_time = 0.0
        self._epoch_clean = 0
        self._epoch_buckets: set[int] = set()
        self._prev: tuple[float, int, bool] | None = None
        self.w0 = w0
        # Per live batch size (index 0..max_bs): its rounds are W=0 rounds.
        self.skip = [False] * len(policy.base_verify_cap)
        self.prior = prior
        if prior is not None:
            caps = list(policy.base_verify_cap)
            for bs in range(1, len(caps)):
                arm = self._prior_arm(bs)
                if arm is not None:
                    caps[bs] = min(caps[bs], arm)
            policy.set_verify_cap(caps, source="auto_cap")

    def next_round(self, bs: int, *, extends: bool) -> None:
        """Before each round of ``bs`` live requests (on the forward's
        stream, after the forward that wrote :attr:`path`)."""
        if self.recorder:
            now = self.clock()
            prev, self._prev = self._prev, (now, bs, extends)
            if self._clean(bs, extends, prev):
                path = self.path[:bs]
                slots = torch.where(path >= 0, path % self.window, self.window)
                self._total.add_(
                    (slots[:, :, None] < self._widths[None, None, :]).sum(dim=(0, 1))
                )
                self._epoch_time += now - prev[0]
                self._epoch_clean += 1
                self._epoch_buckets.add(self.policy.cost_batch_size[bs])
        self.rounds += 1
        if self.rounds % self.epoch_rounds == 0:
            self._close_epoch()

    def _clean(self, bs: int, extends: bool, prev) -> bool:
        if prev is None or bs <= 0 or extends or prev[2] or prev[1] != bs:
            return False
        if self.rounds % self.epoch_rounds < self.warmup_rounds:
            return False
        bucket = self.policy.cost_batch_size[bs]
        bandit = self.bandits.get(bucket)
        if bandit is None:
            self.bandits[bucket] = bandit = CapBandit(
                self._arms(bs), prior=self._prior_arm(bs), **self.bandit_kwargs
            )
            # Its first epoch is its prior arm, else the widest, already applied.
        if self.skip[bs]:
            return bandit.current == W0_ARM
        cap = min(self.policy.verify_cap[bs], max(bandit.arms))
        return cap == bandit.current

    def _prior_arm(self, bs: int) -> int | None:
        """The widest arm of ``bs`` not above its cost data batch size's
        prior cap (None: no prior, or that is the widest)."""
        if self.prior is None:
            return None
        bucket = self.policy.cost_batch_size[bs]
        cap = self.prior[min(bucket, len(self.prior) - 1)]
        arms = self._arms(bs)
        fitting = [a for a in arms if a <= cap]
        arm = max(fitting) if fitting else min(arms)
        return None if arm == max(arms) else arm

    def _arms(self, bs: int) -> list[int]:
        limit = self.policy.base_verify_cap[bs]
        arms = [a for a in self.arms(bs) if a <= limit] or [limit]
        if self.w0 and W0_ARM not in arms:
            arms.append(W0_ARM)
        return arms

    def _close_epoch(self) -> None:
        epoch = None
        if self.recorder:
            if self._epoch_clean * 2 >= self.epoch_rounds and (
                len(self._epoch_buckets) == 1
            ):
                (bucket,) = self._epoch_buckets
                epoch = (
                    bucket,
                    self.bandits[bucket].current,
                    self._epoch_clean,
                    self._epoch_time,
                )
            event = torch.cuda.Event() if self._total.is_cuda else None
            pinned = torch.zeros(
                (self.window,), dtype=torch.int64, pin_memory=self._total.is_cuda
            )
            pinned.copy_(self._total, non_blocking=True)
            if event is not None:
                event.record()
            self._snapshots.append((event, pinned, epoch))
            self._epoch_time, self._epoch_clean = 0.0, 0
            self._epoch_buckets = set()
        caps, self.skip = first_rank_value(self._decide, self.file_group)
        self.policy.set_verify_cap(caps, source="auto_cap")

    def _decide(self) -> tuple[list[int], list[bool]]:
        """Rank 0: book the landed epochs, then each batch size's cap and
        whether it runs W=0 rounds."""
        decided = set()
        while self._snapshots and (
            self._snapshots[0][0] is None or self._snapshots[0][0].query()
        ):
            _, pinned, epoch = self._snapshots.popleft()
            total = pinned.tolist()
            last, self._last_total = self._last_total, total
            if epoch is None:
                self.epochs_dropped += 1
                continue
            bucket, arm, rounds, seconds = epoch
            bandit = self.bandits[bucket]
            if seconds <= 0 or arm not in bandit.epochs:
                self.epochs_dropped += 1
                continue
            if not bandit.record_epoch(
                arm, rounds, seconds, [t - l for t, l in zip(total, last)]
            ):
                self.epochs_dropped += 1
                continue
            self.epochs_booked += 1
            decided.add(bucket)
        for bucket, bandit in self.bandits.items():
            if bucket in decided:
                self._stale[bucket] = 0
                bandit.choose()
                continue
            self._stale[bucket] = stale = self._stale.get(bucket, 0) + 1
            if stale > self.stale_epochs:
                bandit.retreat()
        caps = list(self.policy.base_verify_cap)
        skip = [False] * len(caps)
        for bs in range(1, len(caps)):
            bandit = self.bandits.get(self.policy.cost_batch_size[bs])
            if bandit is None:
                continue
            if self.w0 and bandit.current == W0_ARM:
                skip[bs] = True
            elif bandit.current < max(bandit.arms):
                caps[bs] = min(caps[bs], bandit.current)
        return caps, skip

    def summary(self) -> str:
        """``bs<N> cap=<arm> [<arm>:<tokens/s>...]`` per cost batch size
        (``*``: the incumbent), for the round stats log."""
        return " ".join(
            f"bs{b} {bandit.summary()}" for b, bandit in sorted(self.bandits.items())
        ) + (f" (epochs {self.epochs_booked} booked, {self.epochs_dropped} dropped)")
