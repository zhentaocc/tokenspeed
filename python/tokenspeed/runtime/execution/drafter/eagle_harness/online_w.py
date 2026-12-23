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

"""EAGLE-Harness online verify width: each round's verify cap chosen while
serving, from the accepted lengths the rounds just verified and the round
costs (:mod:`round_costs`). Without it (the default) every round's verify
takes the full window as its cap.

``TOKENSPEED_EAGLE_HARNESS_W_POLICY=online``. Before each drafting round the
host picks the cap ``C`` maximizing accepted tokens per millisecond::

    rate(C) = AL(C) / (sum_w mix_C(w) * F_w(ctx) + D_C * dep(ctx))

over the batch's verify graph widths. The device policy still decides each
round's depth and ``verify_num`` (at most ``C``) as EAGLE-4 does; ``D_C`` and
``mix_C`` (the verify graph widths its rounds land on) are what the rounds at
``C`` did (the measured rounds' before any ran). ``AL(C)``, the accepted
tokens per request (the root included), is an EMA of each round's batch
mean, weighted per request: a round of ``bs`` requests weighs
``1 - (1 - alpha) ** (bs / full_bs)``, ``alpha`` from ``full_bs`` requests on
(one request's accepted length is too noisy to move the estimate by
``alpha``: at batch 1 that switched caps every few dozen rounds):

- at the cap a round ran: its accepted lengths;
- below it: the accepted nodes within each tree's first ``C`` ranks (a
  tree puts its nodes in rank order, so those are what verifying ``C``
  would have accepted of that tree; a tree drafted for ``C`` accepts a
  little more, ``cf``, from the round costs);
- above it: nothing new, so a wider cap's estimate is the running cap's
  times the gains between them as they last ran in the batch's size band
  (``bs`` from a power of two to the next: a batch draining to a few long
  requests gains more from a wider cap than the full batch did), and the
  controller probes the widest cap for a few rounds now and then (an
  interval doubling while probes change nothing, reset when the accepted
  length drifts or the cap moves) and on a band's first round.

Where the target's attention verifies a root alone exactly (``w0``), cap
0 is a candidate too: a W=0 round drafts nothing and the next forward
verifies each request's root alone, one row (``rate(0) = 1 / F_1(ctx)``,
one token per request). W=0 rounds teach no accepted length; the probes of
the widest cap keep every cap's (and so the way back) current.

Every round counts, a fully accepted or fully rejected one too: keeping only
rounds with ``1 < AL < verify`` biases the mean (by +10 % to -28 % in
measured serving) toward the middle. A switch needs a ``hysteresis`` gain and
``dwell`` rounds since the last one. The counts come back from the device
a round late (``AcceptCounts``, in the decode graph, read once the next
forward waited for its tree anyway); every decision is host arithmetic on a
few numbers, the same on every TP rank.
"""

from __future__ import annotations

import collections
import logging
from collections.abc import Callable, Sequence

import torch

from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (
    RoundCosts,
)

__all__ = ["AcceptCounts", "OnlineVerifyWidth", "SweepVerifyWidth", "size_band"]

logger = logging.getLogger(__name__)


def size_band(bs: int) -> int:
    """The batch size band of ``bs`` live requests: 1, 2-3, 4-7, 8-15, ..."""
    return max(int(bs), 1).bit_length()


class OnlineVerifyWidth:
    """The online cap decisions (see the module).

    Args:
        costs: The round costs.
        caps: Every cap any batch may run, ascending (the verify graph
            widths, the window last); ``AcceptCounts`` counts per cap in this
            order.
        caps_of: A key's caps (its verify graph widths).
        w0: Whether cap 0 (a W=0 round) is a candidate too.
        alpha: An accepted length's EMA weight per round of ``full_bs`` or
            more requests (and per round for the depths and widths).
        full_bs: The requests a round needs for the full ``alpha``.
        hysteresis: The rate gain a switch needs.
        dwell: Rounds between switches.
        probe_rounds: Rounds a probe of the widest cap runs.
        probe_interval: Rounds between probes, first and longest.
        drift: The relative accepted length change that probes again soon.
    """

    def __init__(
        self,
        costs: RoundCosts,
        *,
        caps: Sequence[int],
        caps_of: Callable[[int], Sequence[int]],
        w0: bool = False,
        alpha: float = 0.3,
        full_bs: int = 16,
        hysteresis: float = 0.02,
        dwell: int = 8,
        probe_rounds: int = 4,
        probe_interval: tuple[int, int] = (64, 1024),
        drift: float = 0.1,
    ) -> None:
        self.costs = costs
        self.caps = tuple(caps)
        self._index = {cap: i for i, cap in enumerate(self.caps)}
        self._caps_of = caps_of
        self.w0 = w0
        self.alpha = alpha
        self.full_bs = full_bs
        self.hysteresis = hysteresis
        self.dwell = dwell
        self.probe_rounds = probe_rounds
        self.min_interval, self.max_interval = probe_interval
        self.drift = drift
        # AL(C): EMA of the batch's mean accepted tokens (None: never seen),
        # and per size band of its ratio (at least 1) over the next narrower
        # cap's.
        self.al: dict[int, float | None] = {cap: None for cap in self.caps}
        self.gain: dict[int, dict[int, float]] = {}
        # Per cap: the EMA of its rounds' depth, and of its verify widths.
        self.depth: dict[int, float | None] = {cap: None for cap in self.caps}
        self.mix: dict[int, dict[int, float]] = {cap: {} for cap in self.caps}
        self.cur = self.caps[-1]
        self.rounds = 0
        self._since_switch = dwell
        self._probe_left = 0
        self._interval = self.min_interval
        self._next_probe = self.min_interval
        self._probe_switched = False
        self._probe_al: float | None = None
        # The size bands a probe (or a round at the widest cap) covered.
        self._bands: set[int] = set()
        # Rounds per cap since the last summary, and switches and probes.
        self._counts: collections.Counter[int] = collections.Counter()
        self.switches = 0
        self.probes = 0

    # --- Estimates ---

    def _gains(self, band: int, cap: int) -> float | None:
        """``cap``'s gain in ``band``, else in the nearest band holding one."""
        held = [b for b, gains in self.gain.items() if cap in gains]
        if not held:
            return None
        nearest = min(held, key=lambda b: (abs(b - band), -b))
        return self.gain[nearest][cap]

    def estimate(self, cap: int, band: int = 1) -> float | None:
        """``AL(cap)`` for a batch in size ``band``: its EMA, at least a
        narrower cap's (a wider verify accepts at least as much), None before
        anything was seen. A cap wider than the running one, whose rounds have
        not run since, is the running cap's estimate times the band's gains
        between them as they last ran: the acceptance moves together, the
        wider caps' gain over it changes slowly."""
        cur = self.cur
        if cur < cap and self.al.get(cur) is not None:
            value = self.estimate(cur, band)
            for c in self.caps:
                if cur < c <= cap:
                    gain = self._gains(band, c)
                    if gain is not None:
                        value *= gain
            return value
        best = None
        for c in self.caps:
            if c > cap:
                break
            value = self.al[c]
            if value is not None and (best is None or value > best):
                best = value
        return best

    def _depth(self, key: int, cap: int) -> float:
        """``D_C``: its rounds' EMA, else the measured rounds' depth at ``C``
        scaled by the running cap's EMA over its measured one."""
        if self.depth[cap] is not None:
            return self.depth[cap]
        prior = self.costs.prior(key, cap)
        base = prior["depth"] if prior else 1.0
        ref = self.costs.prior(key, self.cur)
        if ref and self.depth.get(self.cur) is not None and ref["depth"] > 0:
            base *= self.depth[self.cur] / ref["depth"]
        return base

    def _mix(self, key: int, cap: int) -> dict[int, float]:
        if self.mix[cap]:
            return self.mix[cap]
        prior = self.costs.prior(key, cap)
        if prior:
            return {int(w): s for w, s in prior["mix"].items()}
        return {cap: 1.0}

    def rate(self, key: int, ctx: float, cap: int, bs: int = 1) -> float | None:
        """Accepted tokens per millisecond at ``cap`` for ``bs`` requests
        (None: unpriced); cap 0 (W=0) accepts one token in ``F_1``."""
        costs = self.costs
        if cap == 0:
            ms = costs.verify(key, ctx, 1)
            return None if ms is None or ms <= 0 else 1.0 / ms
        al = self.estimate(cap, size_band(bs))
        dep = costs.depth(key, ctx)
        if al is None or dep is None:
            return None
        verify = 0.0
        for width, share in self._mix(key, cap).items():
            ms = costs.verify(key, ctx, width)
            if ms is None:
                ms = costs.verify(key, ctx, cap)
                if ms is None:
                    return None
            verify += share * ms
        cycle = verify + self._depth(key, cap) * dep
        return None if cycle <= 0 else al / cycle

    def candidates(self, key: int) -> list[int]:
        caps = [c for c in self._caps_of(key) if c in self._index]
        return [0, *caps] if self.w0 else caps

    # --- Decisions ---

    def _probe_due(self, bs: int) -> bool:
        """Whether a probe of the widest cap starts with the next round of
        ``bs`` requests: its interval passed, or the band never ran it."""
        if self._probe_left > 0 or self.cur == self.caps[-1]:
            return False
        return self.rounds >= self._next_probe or size_band(bs) not in self._bands

    def plan(self, key: int, ctx: float, bs: int) -> int:
        """The cap the next round of ``bs`` requests on decode graph ``key``
        at mean context ``ctx`` takes; changes nothing (:meth:`start_round` commits
        it)."""
        candidates = self.candidates(key)
        widest = candidates[-1]
        if self._probe_left > 0 or (self._probe_due(bs) and self.cur != widest):
            return widest
        cur = self.cur if self.cur in candidates else widest
        rates = {c: self.rate(key, ctx, c, bs) for c in candidates}
        if rates.get(cur) is None:
            # Nothing priced at the running cap (none of it seen; W=0: no F_1
            # here): the widest.
            return widest if cur == 0 or rates.get(widest) is None else cur
        best = max((c for c in candidates if rates[c] is not None), key=rates.get)
        if (
            best != cur
            and self._since_switch >= self.dwell
            and rates[best] > rates[cur] * (1.0 + self.hysteresis)
        ):
            return best
        return cur

    def start_round(self, cap: int, bs: int) -> None:
        """Commit the cap of a round of ``bs`` requests (:meth:`plan`'s)."""
        probe = self._probe_left == 0 and self._probe_due(bs) and cap != self.cur
        self.rounds += 1
        self._counts[cap] += 1
        if cap == self.caps[-1]:
            self._bands.add(size_band(bs))
        if probe:
            # A probe starts (plan returned the widest cap for it).
            self.probes += 1
            self._probe_left = self.probe_rounds
            self._probe_al = self.estimate(self.cur)
        if self._probe_left > 0:
            self._probe_left -= 1
            if self._probe_left == 0:
                self._end_probe()
            return
        if cap != self.cur:
            self.cur = cap
            self.switches += 1
            self._since_switch = 0
            self._probe_switched = True
            self._probe_al = self.estimate(cap)
            self._interval = self.min_interval
            self._next_probe = self.rounds + self._interval
        else:
            self._since_switch += 1
            if self.rounds >= self._next_probe and self.cur == self.caps[-1]:
                self._next_probe = self.rounds + self._interval
            self._check_drift()

    def _end_probe(self) -> None:
        """A probe's rounds were committed: the next probe doubles its
        interval unless a switch happened since the last one."""
        if self._probe_switched:
            self._interval = self.min_interval
        else:
            self._interval = min(self._interval * 2, self.max_interval)
        self._probe_switched = False
        self._next_probe = self.rounds + self._interval

    def _check_drift(self) -> None:
        if self._probe_al is None:
            return
        al = self.estimate(self.cur)
        if al is not None and abs(al / self._probe_al - 1.0) > self.drift:
            self._probe_al = al
            if self._interval > self.min_interval:
                self._interval = self.min_interval
                self._next_probe = min(
                    self._next_probe, self.rounds + self.min_interval
                )

    # --- Observations ---

    def observe(self, cap: int, bs: int, sums: Sequence[int]) -> None:
        """A clean verify of ``bs`` requests' trees drafted under ``cap``
        accepted ``sums[i]`` nodes in their first ``caps[i]`` ranks, summed
        over the batch."""
        if bs <= 0 or cap not in self._index:
            return
        a = 1.0 - (1.0 - self.alpha) ** min(bs / self.full_bs, 1.0)
        cf = self.costs.cf
        gains = self.gain.setdefault(size_band(bs), {})
        narrower = None
        for i, c in enumerate(self.caps):
            if c > cap:
                break
            value = sums[i] / bs
            if c < cap:
                value *= cf.get(c, 1.0)
            old = self.al[c]
            self.al[c] = value if old is None else old + a * (value - old)
            if narrower is not None and narrower > 0:
                ratio = max(value / narrower, 1.0)
                old = gains.get(c)
                gains[c] = ratio if old is None else old + a * (ratio - old)
            narrower = value

    def observe_round(self, cap: int, depth: int) -> None:
        """A drafting round under ``cap`` ran ``depth`` depths."""
        if cap not in self._index:
            return
        old = self.depth[cap]
        self.depth[cap] = depth if old is None else old + self.alpha * (depth - old)

    def observe_width(self, cap: int, width: int) -> None:
        """A verify of trees drafted under ``cap`` ran at graph width ``width``."""
        if cap not in self._index:
            return
        mix = self.mix[cap]
        a = self.alpha
        if not mix:
            mix[width] = 1.0
            return
        for w in mix:
            mix[w] *= 1.0 - a
        mix[width] = mix.get(width, 0.0) + a

    def summary(self) -> str:
        al = " ".join(f"{c}:{v:.2f}" for c, v in self.al.items() if v is not None)
        rounds = " ".join(f"{c}:{n}" for c, n in sorted(self._counts.items()))
        self._counts.clear()
        return (
            f"online W cap {self.cur}, AL {al or '-'}, rounds {rounds}, "
            f"switches {self.switches}, probes {self.probes}"
        )


class SweepVerifyWidth:
    """Runs every cap in turn, ``block`` rounds each, widest first (W=0,
    cap 0, last when ``w0``), for the round cost measurement
    (``measure_run``'s round pass)."""

    def __init__(
        self,
        *,
        caps: Sequence[int],
        caps_of: Callable[[int], Sequence[int]],
        w0: bool = False,
        block: int = 6,
    ) -> None:
        self.caps = tuple(caps)
        self._caps_of = caps_of
        self.w0 = w0
        self.block = block
        self.rounds = 0
        self._counts: collections.Counter[int] = collections.Counter()

    def plan(self, key: int, ctx: float, bs: int) -> int:
        cycle = sorted((c for c in self._caps_of(key) if c in self.caps), reverse=True)
        if self.w0:
            cycle.append(0)
        return cycle[(self.rounds // self.block) % len(cycle)]

    def start_round(self, cap: int, bs: int) -> None:
        self.rounds += 1
        self._counts[cap] += 1

    def observe(self, cap: int, bs: int, sums: Sequence[int]) -> None:
        pass

    def observe_round(self, cap: int, depth: int) -> None:
        pass

    def observe_width(self, cap: int, width: int) -> None:
        pass

    def summary(self) -> str:
        rounds = " ".join(f"{c}:{n}" for c, n in sorted(self._counts.items()))
        self._counts.clear()
        return f"sweep W rounds {rounds}"


class AcceptCounts:
    """Each request's accepted nodes within its tree's first ``caps[i]``
    ranks, counted on the device inside the decode graph (:meth:`count`),
    copied to pinned host memory behind the forward (:meth:`enqueue`) and
    read at the next round's open (:meth:`harvest`): a fixed lag, so every
    TP rank learns from the same rounds. By then the round the copy
    precedes has finalized (the next forward's ``verify_num`` wait), so
    the event wait returns at once."""

    def __init__(self, caps: Sequence[int], window: int, max_bs: int, device) -> None:
        self.window = window
        self.caps = torch.tensor(list(caps), dtype=torch.int64, device=device)
        self.counts = torch.zeros((max_bs, len(caps)), dtype=torch.int32, device=device)
        self._free = [
            (
                torch.zeros((max_bs, len(caps)), dtype=torch.int32, pin_memory=True),
                torch.cuda.Event(),
            )
            for _ in range(2)
        ]
        self._pending: collections.deque = collections.deque()

    def count(self, path: torch.Tensor) -> None:
        """From the verify's accepted path (``[bs, window]`` flat node
        indices, -1 past its end); graph-capturable."""
        bs = path.shape[0]
        ranks = torch.where(path >= 0, path % self.window, self.window)
        self.counts[:bs].copy_((ranks[:, :, None] < self.caps).sum(dim=1))

    def enqueue(self, bs: int, meta: dict) -> None:
        """Copy the first ``bs`` requests' counts behind the current
        stream's work, for the next :meth:`harvest`."""
        if not self._free:
            raise RuntimeError("EAGLE-Harness accepted counts queued unharvested")
        counts, event = self._free.pop()
        counts[:bs].copy_(self.counts[:bs], non_blocking=True)
        event.record()
        self._pending.append((counts, event, bs, meta))

    def harvest(self) -> list[tuple[dict, list[int]]]:
        """Every copy queued so far, oldest first: (meta, per-cap sums)."""
        out = []
        while self._pending:
            counts, event, bs, meta = self._pending.popleft()
            event.synchronize()
            out.append((meta, counts[:bs].sum(dim=0).tolist()))
            self._free.append((counts, event))
        return out
