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


"""EAGLE-Harness online round policy (``TOKENSPEED_EAGLE_HARNESS_POLICY=online``).

The offline policy decides with thresholds tuned to the measured cost data
and a verify width table built from logged acceptance curves. The online
one decides every tree round by the accepted tokens per millisecond it
measures while serving, as a fractional (Dinkelbach) program: a round
maximizes ``E[accepted] / E[round time]`` when it drafts a step or verifies
a node whose marginal accepted length per marginal cost is at least the
current rate ``R = EMA(accepted) / EMA(round ms)``. On the device
(``DevicePolicy(online=True)``, no host synchronization):

* the cost data gives the marginal cost (a draft step's and a verify
  width's milliseconds, by batch size and context interval);
* the tree's own path scores give the marginal accepted length (the work
  deltas of the next two draft steps; the ranked score prefix sums of the
  verify widths), scaled by a calibration ``kappa = EMA(actual - 1) /
  EMA(predicted - 1)`` of the verified accepted lengths against the round's
  ranked prediction at its verify width;
* ``R`` per cost data batch size, from the round times the host measures.

This module's :class:`OnlineRounds` (host) times the rounds on the GPU (an
event at each round's start, read once the next one completed, without a
synchronization) and decides W=0
rounds (no draft, the root verified alone): a W=0 round's rate is
``1 / EMA(W=0 round ms)`` per request (one token each), against the drafting
rounds' ``R``; the batch size's rounds go W=0 when that is higher (by a
hysteresis margin), and probe the other kind a few rounds every so often.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch

from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (
    DevicePolicy,
)

__all__ = ["OnlineRounds"]

# EMA weights of a round time sample, and of one taken while probing.
_ALPHA = 0.1
_PROBE_ALPHA = 0.3
# A W=0 switch needs its rate this much above (back: below) the drafting rate.
_HYSTERESIS = 0.03
# Rounds of a cost data batch size between probes of the other kind, and
# drafting rounds before the first W=0 probe; rounds per probe.
_PROBE_PERIOD = 64
_FIRST_W0_PROBE = 16
_PROBE_ROUNDS = 4
# A sample this many times its kind's EMA is an idle gap, not a round.
_OUTLIER = 4.0
# Round starts whose GPU time is not read yet, at most (older ones are dropped).
_MAX_PENDING = 32


class _Mark(Protocol):
    """A point on the GPU stream: a round's start."""

    def done(self) -> bool:
        """Whether the GPU passed it (no synchronization)."""

    def ms_to(self, later: _Mark) -> float:
        """GPU milliseconds from it to ``later`` (both done)."""


class _GpuMark:
    """A timing event recorded on the current stream."""

    __slots__ = ("event",)

    def __init__(self) -> None:
        self.event = torch.cuda.Event(enable_timing=True)
        self.event.record()

    def done(self) -> bool:
        return self.event.query()

    def ms_to(self, later: _GpuMark) -> float:
        return self.event.elapsed_time(later.event)


@dataclass
class _Bucket:
    """One cost data batch size's W=0 state."""

    # Rounds go W=0 (else they draft) outside probes.
    w0: bool = False
    # Probe rounds left (of the other kind) and rounds since the last probe.
    probe_left: int = 0
    since: int = 0
    # EMAs of the W=0 and of the drafting round milliseconds (0: none; the
    # device reads the drafting one for the rate).
    w0_ms: float = 0.0
    draft_ms: float = 0.0
    # The drafting rounds' rate when last read (accepted tokens per request per ms).
    rate: float = 0.0


@dataclass
class _Opened:
    bs: int
    w0: bool
    probe: bool
    decode_only: bool
    mark: _Mark


class OnlineRounds:
    """The host side of the online policy: times each round on the GPU from
    its start to the next round's (the draft and the verify forward, with
    every overhead the cost data misses, and no host run-ahead), hands the
    device the drafting rounds' time EMA (``DevicePolicy.set_round_ms``) and
    whether each verify is an accepted length sample
    (``DevicePolicy.set_round_sample``), and decides W=0 rounds per cost data
    batch size (``w0``).

    A time sample is a round followed by a decode-only round of the same
    batch size; a W=0 round's needs a W=0 round both sides (the first
    verifies a tree, the last's verify graph drafts). The samples are read
    once the GPU passed the next round's start (a round or two late).
    ``w0`` changes only in ``opened``: the verify graph of the forward
    before a round (``prepare_decode_graph_token_layout``) and the round
    agree.
    """

    def __init__(
        self,
        policy: DevicePolicy,
        w0_from: int,
        mark: Callable[[], _Mark] = _GpuMark,
    ) -> None:
        self.policy = policy
        self.w0_from = w0_from
        self._mark = mark
        self._buckets = [_Bucket() for _ in range(policy.num_costs)]
        self._last: _Opened | None = None
        self._pending: deque[_Opened] = deque()

    def _cost_id(self, bs: int) -> int:
        return self.policy.cost_ids[min(bs, self.policy.max_bs)]

    def _bucket(self, bs: int) -> _Bucket:
        return self._buckets[self._cost_id(bs)]

    def w0(self, bs: int) -> bool:
        """Whether the next round of ``bs`` live requests is W=0."""
        if not 0 < self.w0_from <= bs:
            return False
        bucket = self._bucket(bs)
        return bucket.w0 != (bucket.probe_left > 0)

    def opened(self, bs: int, decode_only: bool, w0: bool) -> None:
        """A round of ``bs`` requests opens (W=0 when ``w0``), after its
        forward (decode-only when ``decode_only``) and before its depth 1:
        marks its start, books the round times the GPU finished, then
        updates the batch size's W=0 decision."""
        last, policy = self._last, self.policy
        bucket = self._bucket(bs)
        if w0:
            # No round books the last tree's verify: the next accepted lengths are W=0's.
            policy.cancel_pending()
        else:
            policy.set_round_sample(
                last is not None and last.bs == bs and decode_only,
                _PROBE_ALPHA if last is not None and last.probe else _ALPHA,
            )
        probe = bucket.probe_left > 0
        self._last = _Opened(bs, w0, probe, decode_only, self._mark())
        self._pending.append(self._last)
        self._book()
        if probe:
            bucket.probe_left -= 1
        self._decide(bucket, bs)

    def _book(self) -> None:
        """Books each round whose next round's start the GPU passed."""
        pending = self._pending
        while len(pending) >= 2 and pending[1].mark.done():
            round_, after = pending.popleft(), pending[0]
            if round_.bs != after.bs or not after.decode_only:
                continue
            ms = round_.mark.ms_to(after.mark)
            if ms <= 0.0:
                continue
            bucket = self._bucket(round_.bs)
            alpha = _PROBE_ALPHA if round_.probe else _ALPHA
            if round_.w0:
                if after.w0:
                    bucket.w0_ms = self._ema(bucket.w0_ms, ms, alpha)
                continue
            draft_ms = self._ema(bucket.draft_ms, ms, alpha)
            if draft_ms != bucket.draft_ms:
                bucket.draft_ms = draft_ms
                self.policy.set_round_ms(self._cost_id(round_.bs), draft_ms)
        while len(pending) > _MAX_PENDING:
            pending.popleft()

    @staticmethod
    def _ema(old: float, sample: float, alpha: float) -> float:
        if old <= 0.0:
            return sample
        if sample > _OUTLIER * old:
            return old
        return old + alpha * (sample - old)

    def _decide(self, bucket: _Bucket, bs: int) -> None:
        bucket.rate = self.policy.rate(self._cost_id(bs))
        if bucket.w0_ms > 0.0 and bucket.rate > 0.0:
            gain = 1.0 / bucket.w0_ms / bucket.rate
            if (not bucket.w0 and gain > 1.0 + _HYSTERESIS) or (
                bucket.w0 and gain < 1.0 - _HYSTERESIS
            ):
                # The probe found the other kind faster: switch, ending it.
                bucket.w0 = not bucket.w0
                bucket.probe_left = 0
                bucket.since = 0
        if bucket.probe_left > 0 or not 0 < self.w0_from <= bs:
            return
        bucket.since += 1
        first = (
            not bucket.w0 and bucket.w0_ms <= 0.0 and bucket.since >= _FIRST_W0_PROBE
        )
        if first or bucket.since >= _PROBE_PERIOD:
            bucket.probe_left = _PROBE_ROUNDS
            bucket.since = 0

    def summary(self) -> str:
        """Each cost data batch size's W=0 decision, round times and rate."""
        parts = []
        for bs, cost_id in sorted(
            {
                self.policy.cost_batch_size[b]: self.policy.cost_ids[b]
                for b in range(1, self.policy.max_bs + 1)
            }.items()
        ):
            b = self._buckets[cost_id]
            if b.rate <= 0.0 and b.w0_ms <= 0.0:
                continue
            parts.append(
                f"bs_{bs}: {'W0' if b.w0 else 'draft'} rate {b.rate:.4f}/ms "
                f"draft {b.draft_ms:.1f}ms W0 {b.w0_ms:.1f}ms"
            )
        return "; ".join(parts) or "no samples"
