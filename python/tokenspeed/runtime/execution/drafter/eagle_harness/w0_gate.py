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

"""EAGLE-Harness W=0 gate: W=0 rounds by the batch's acceptance.

A verify width table's W=0 entry wins only while a drafting round accepts too
few tokens to pay for its draft and its wider verify: below the entry's
break-even AL (:meth:`~.verify_caps.WTable.w0_break_even`, built offline
from the round times). The round times are the hardware's, but the
acceptance is the workload's (on Qwen3.8-27B + EAGLE-4 at width 8, chat
accepts about 3.5 tokens per request and round, GSM8K 5.5), so the gate
keeps the table's costs and tracks the acceptance alone: no round time is
measured online.

The accepted length is an EMA over drafting rounds from the batch sizes the
table's W=0 rows serve (their verify width; ``WEIGHT`` per round). A server
starts drafting and decides once ``WARMUP`` rounds counted; it then runs a
W=0 entry's rounds W=0 while the EMA is below the entry's break-even AL by
``MARGIN``, and drafts again once it is above it by ``MARGIN``. W=0 rounds
measure no acceptance: every ``PROBE_FIRST`` W=0 rounds one drafts (a
probe), the interval doubling up to ``PROBE_MAX`` while probes confirm W=0,
and a probe weighs ``PROBE_WEIGHT``, so one probe brings a workload shift in.

The accepted lengths reach the host ``AcceptSamples.LAG`` rounds after
their verify, by then long done, so the host never waits on the round it
launches, and every TP rank reads them at the same round.
"""

from __future__ import annotations

from collections import deque

import torch

__all__ = ["AcceptSamples", "W0Gate"]


class AcceptSamples:
    """Sampled verifies' accepted lengths: summed on the device behind the
    verify and read on the host ``LAG`` rounds later (``advance``)."""

    LAG = 2

    def __init__(self, device: torch.device | str) -> None:
        slots = self.LAG + 1
        self._sums = torch.zeros((slots,), dtype=torch.int64, device=device)
        self._host = torch.zeros((slots,), dtype=torch.int64, pin_memory=True)
        self._done = [torch.cuda.Event() for _ in range(slots)]
        # (round, slot, requests, probe) of the samples not read yet.
        self._pending: deque[tuple[int, int, int, bool]] = deque()
        self._round = 0
        self._slot = 0

    def push(self, lengths: torch.Tensor, probe: bool) -> None:
        """Sample this round's verify, behind it on the current stream:
        ``lengths`` per request (``probe``: a probe's trees)."""
        slot = self._slot
        self._sums[slot].copy_(lengths.sum())
        self._host[slot].copy_(self._sums[slot], non_blocking=True)
        self._done[slot].record()
        self._pending.append((self._round, slot, lengths.numel(), probe))
        self._slot = (slot + 1) % len(self._done)

    def advance(self) -> list[tuple[float, bool]]:
        """End this round: the accepted length per request and the probe flag
        of each sample ``LAG`` rounds old (waiting on its copy, which is done
        but for a host far ahead of its GPU)."""
        ready = []
        while self._pending and self._pending[0][0] <= self._round - self.LAG:
            _, slot, requests, probe = self._pending.popleft()
            self._done[slot].synchronize()
            ready.append((self._host[slot].item() / requests, probe))
        self._round += 1
        return ready


class W0Gate:
    """The W=0 decisions of a drafter's rounds at W=0 entries.

    The drafter feeds :meth:`accepted` each sampled drafting round's accepted
    length per request, a fixed number of rounds later (accepted lengths are
    agreed across TP ranks, so every rank decides alike), asks
    :meth:`skips` what the next round at a W=0 entry would be (no state
    change) and decides each such round with :meth:`open`.
    """

    # EMA weight of a drafting round's accepted length, and of a probe's.
    WEIGHT = 1 / 8
    PROBE_WEIGHT = 1 / 2
    # Relative margin around the break-even AL on either side.
    MARGIN = 0.05
    # Rounds counted before the first W=0 round.
    WARMUP = 8
    # W=0 rounds before a probe: from PROBE_FIRST, doubling up to PROBE_MAX.
    PROBE_FIRST = 32
    PROBE_MAX = 256

    def __init__(self) -> None:
        # Accepted length per request (EMA) and the rounds it counted.
        self.al = 0.0
        self.rounds = 0
        # Whether the last decided round was W=0 (or a probe from W=0).
        self.w0 = False
        # W=0 rounds since W=0 began or the last probe, and the interval.
        self._since = 0
        self._interval = self.PROBE_FIRST
        self.probes = 0

    def accepted(self, al: float, probe: bool) -> None:
        """Count a drafting round's accepted length per request (``probe``:
        a probe's)."""
        weight = self.PROBE_WEIGHT if probe else self.WEIGHT
        self.al = al if self.rounds == 0 else self.al + weight * (al - self.al)
        self.rounds += 1

    def skips(self, break_even: float) -> bool:
        """Whether the next round at a W=0 entry of ``break_even`` (0: W=0
        whatever the acceptance) is W=0."""
        if break_even <= 0:
            return True
        if self.w0:
            return (
                self.al <= break_even * (1 + self.MARGIN)
                and self._since + 1 < self._interval
            )
        return self.rounds >= self.WARMUP and self.al < break_even * (1 - self.MARGIN)

    def open(self, break_even: float) -> tuple[bool, bool]:
        """Decide a round at a W=0 entry of ``break_even``: whether it is W=0,
        and whether it is a probe (a drafting round W=0 would have run)."""
        if self.skips(break_even):
            if break_even > 0:
                if not self.w0:
                    self.w0, self._since, self._interval = True, 0, self.PROBE_FIRST
                self._since += 1
            return True, False
        if self.w0 and self.al <= break_even * (1 + self.MARGIN):
            self._since = 0
            self._interval = min(2 * self._interval, self.PROBE_MAX)
            self.probes += 1
            return False, True
        self.w0 = False
        return False, False
