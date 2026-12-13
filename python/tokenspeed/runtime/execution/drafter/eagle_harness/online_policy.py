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
synchronization), and

* puts the marginal costs in the unit of ``R``: the cost data's milliseconds
  miss what serving adds to a round (launches, sampling, the scheduler),
  so a round's measured time is regressed on its cost data prediction (its
  draft steps' and its verify's milliseconds, ``DevicePolicy.predicted``),
  and the device scales the cost data's draft step and verify milliseconds
  by the fitted slopes (``cost="fit"``), or both by the measured over the
  predicted round time (``cost="ratio"``), or not at all (``cost="off"``,
  the default: on MI355X the measured rounds are 1.0-1.3x the cost data's,
  and scaling the marginal costs by it over-penalizes them);
* decides W=0 rounds (no draft, the root verified alone): a W=0 round's rate
  is ``1 / EMA(W=0 round ms)`` per request (one token each), against the
  drafting rounds' ``R``; the batch size's rounds go W=0 when that is higher
  by a margin (back: lower), and probe the other kind a few rounds every so
  often, less often (exponentially) while the probes lose, rarely once one
  kind clearly wins.

The hybrid policy (``TOKENSPEED_EAGLE_HARNESS_POLICY=hybrid``,
``DevicePolicy(online=True, hybrid=True)``) takes only the W=0 decisions:
its drafting rounds keep the offline thresholds and verify width table
(a W=0 entry caps as its nearest lower row), and the device books the
accepted lengths for ``R`` without rewriting them.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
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
_HYSTERESIS = 0.05
# Rounds of a cost data batch size between probes of the other kind (the
# first period; doubled after each probe that did not switch, up to the
# longest, which follows a probe whose kind lost by more than _DOMINANT), and
# drafting rounds before the first W=0 probe; rounds per probe, and rounds
# after a probe until its samples are in.
_PROBE_PERIOD = 64
_MAX_PROBE_PERIOD = 2048
_DOMINANT = 0.25
_FIRST_W0_PROBE = 16
_PROBE_ROUNDS = 4
_PROBE_SETTLE = 4
# The cost fit's EMA weight (at least 1 / samples), the samples before its
# slopes replace the ratio, its ridge (relative to each feature's variance,
# toward the ratio), and the scales' ranges (draft step, verify).
_COST_ALPHA = 0.01
_COST_MIN_SAMPLES = 64
_COST_RIDGE = 0.05
_DRAFT_SCALE = (0.5, 8.0)
_VERIFY_SCALE = (0.5, 4.0)
_COST_MODES = ("fit", "ratio", "off")
# Feature variance floor (share of its second moment), and the feature
# correlation from which the fit takes the ratio for both slopes.
_COST_VAR_FLOOR = 0.01
_COST_MAX_CORR = 0.95
# Samples before the device gets cost scales (the first may be off).
_COST_WARM = 8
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


class _CostFit:
    """A cost data batch size's round times against their cost data
    prediction: EMAs of ``x = (1, depth * Cd, Cv)`` products and of ``x``
    times the measured milliseconds ``y``."""

    __slots__ = ("samples", "xx", "xy")

    def __init__(self) -> None:
        self.samples = 0
        self.xx = [[0.0] * 3 for _ in range(3)]
        self.xy = [0.0] * 3

    def add(self, draft_ms: float, verify_ms: float, ms: float) -> None:
        self.samples += 1
        alpha = max(_COST_ALPHA, 1.0 / self.samples)
        x = (1.0, draft_ms, verify_ms)
        for i in range(3):
            self.xy[i] += alpha * (x[i] * ms - self.xy[i])
            row = self.xx[i]
            for j in range(3):
                row[j] += alpha * (x[i] * x[j] - row[j])

    def ratio(self) -> float:
        """Mean measured over mean predicted round milliseconds."""
        predicted = self.xx[0][1] + self.xx[0][2]
        return self.xy[0] / predicted if predicted > 0.0 else 1.0

    def slopes(self) -> tuple[float, float]:
        """The least squares slopes of ``y`` on the draft and the verify
        milliseconds (with an intercept: the time no cost data covers),
        ridged toward the ratio; the ratio for both until enough samples."""
        ratio = self.ratio()
        if self.samples < _COST_MIN_SAMPLES:
            return ratio, ratio
        a = [row[:] for row in self.xx]
        b = self.xy[:]
        # The features' variances (EMA second moments less squared means;
        # floored at a share of the second moment for a near-constant
        # feature) and squared correlation: deep trees verify wide, and
        # collinear features cannot tell the draft from the verify slope.
        var = [0.0] + [
            max(a[i][i] - a[0][i] ** 2, _COST_VAR_FLOOR * a[i][i]) for i in (1, 2)
        ]
        cov = a[1][2] - a[0][1] * a[0][2]
        corr2 = cov * cov / (var[1] * var[2]) if var[1] * var[2] > 0.0 else 1.0
        if corr2 > _COST_MAX_CORR**2:
            return ratio, ratio
        for i in (1, 2):
            # Relative to the feature's variance, more as they correlate.
            ridge = _COST_RIDGE * var[i] / (1.0 - corr2)
            a[i][i] += ridge
            b[i] += ridge * ratio
        theta = _solve3(a, b)
        if theta is None:
            return ratio, ratio
        return theta[1], theta[2]


def _solve3(a: list[list[float]], b: list[float]) -> list[float] | None:
    """``a x = b`` for a 3x3 ``a`` (Gaussian elimination with partial
    pivoting; None when singular). Overwrites ``a`` and ``b``."""
    n = 3
    tol = 1e-9 * max(abs(v) for row in a for v in row)
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) <= tol:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        b[col], b[pivot] = b[pivot], b[col]
        for r in range(col + 1, n):
            f = a[r][col] / a[col][col]
            for c in range(col, n):
                a[r][c] -= f * a[col][c]
            b[r] -= f * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (b[r] - sum(a[r][c] * x[c] for c in range(r + 1, n))) / a[r][r]
    return x


@dataclass
class _Bucket:
    """One cost data batch size's W=0 and cost scale state."""

    # Rounds go W=0 (else they draft) outside probes.
    w0: bool = False
    # Probe rounds left (of the other kind) and rounds since the last probe.
    probe_left: int = 0
    since: int = 0
    # Rounds between probes (backed off while they do not switch), and rounds
    # until the last probe's samples are in (0: none to review).
    period: int = _PROBE_PERIOD
    settle: int = 0
    # W=0 switches so far, and whether the last probe lost by far.
    switches: int = 0
    lost_far: bool = False
    # EMAs of the W=0 and of the drafting round milliseconds (0: none; the
    # device reads the drafting one for the rate).
    w0_ms: float = 0.0
    draft_ms: float = 0.0
    # The drafting rounds' rate when last read (accepted tokens per request per ms).
    rate: float = 0.0
    # The drafting rounds' times against their cost data predictions, and the
    # draft step and verify cost scales the device reads.
    fit: _CostFit = field(default_factory=_CostFit)
    draft_scale: float = 1.0
    verify_scale: float = 1.0


@dataclass
class _Opened:
    bs: int
    w0: bool
    probe: bool
    decode_only: bool
    mark: _Mark
    # Its id for its cost data prediction (-1: a W=0 round, none).
    round_id: int = -1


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
        cost: str = "off",
    ) -> None:
        if cost not in _COST_MODES:
            raise ValueError(f"online cost scale {cost!r}: one of {_COST_MODES}")
        self.policy = policy
        self.w0_from = w0_from
        self.cost = cost
        self._mark = mark
        self._buckets = [_Bucket() for _ in range(policy.num_costs)]
        self._last: _Opened | None = None
        self._pending: deque[_Opened] = deque()
        self._round_id = 0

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
        round_id = -1
        if not w0:
            round_id = self._round_id
            self._round_id += 1
            policy.set_round_id(round_id)
        self._last = _Opened(bs, w0, probe, decode_only, self._mark(), round_id)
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
            if bucket.draft_ms > 0.0 and ms > _OUTLIER * bucket.draft_ms:
                continue
            self._fit_cost(bucket, round_, ms)
            bucket.draft_ms = self._ema(bucket.draft_ms, ms, alpha)
            self.policy.set_round_ms(self._cost_id(round_.bs), bucket.draft_ms)
        while len(pending) > _MAX_PENDING:
            pending.popleft()

    def _fit_cost(self, bucket: _Bucket, round_: _Opened, ms: float) -> None:
        """Books a drafting round's time (no outlier) against its cost data
        prediction into the bucket's cost scales."""
        if self.cost == "off":
            return
        predicted = self.policy.predicted(round_.round_id)
        if predicted is None:
            return
        depth, step_ms, verify_ms = predicted
        fit = bucket.fit
        fit.add(depth * step_ms, verify_ms, ms)
        if fit.samples < _COST_WARM:
            return
        if self.cost == "fit":
            draft, verify = fit.slopes()
        else:
            draft = verify = fit.ratio()
        bucket.draft_scale = min(max(draft, _DRAFT_SCALE[0]), _DRAFT_SCALE[1])
        bucket.verify_scale = min(max(verify, _VERIFY_SCALE[0]), _VERIFY_SCALE[1])
        self.policy.set_cost_scale(
            self._cost_id(round_.bs), bucket.draft_scale, bucket.verify_scale
        )

    @staticmethod
    def _ema(old: float, sample: float, alpha: float) -> float:
        if old <= 0.0:
            return sample
        if sample > _OUTLIER * old:
            return old
        return old + alpha * (sample - old)

    def _decide(self, bucket: _Bucket, bs: int) -> None:
        bucket.rate = self.policy.rate(self._cost_id(bs))
        # The W=0 rate over the drafting rate (0: not both measured).
        gain = 0.0
        if bucket.w0_ms > 0.0 and bucket.rate > 0.0:
            gain = 1.0 / bucket.w0_ms / bucket.rate
            if (not bucket.w0 and gain > 1.0 + _HYSTERESIS) or (
                bucket.w0 and gain < 1.0 - _HYSTERESIS
            ):
                # The probe found the other kind faster: switch, ending it.
                bucket.w0 = not bucket.w0
                bucket.probe_left = 0
                bucket.since = 0
                bucket.period = _PROBE_PERIOD
                bucket.settle = 0
                bucket.switches += 1
                bucket.lost_far = False
        if bucket.probe_left > 0 or not 0 < self.w0_from <= bs:
            return
        if bucket.settle > 0:
            bucket.settle -= 1
            if bucket.settle == 0 and gain > 0.0:
                # The probe's kind lost: probe less often, rarely when by far
                # twice in a row (one probe is a few samples).
                lost_by = gain - 1.0 if bucket.w0 else 1.0 / gain - 1.0
                far = lost_by > _DOMINANT
                bucket.period = (
                    _MAX_PROBE_PERIOD
                    if far and bucket.lost_far
                    else min(2 * bucket.period, _MAX_PROBE_PERIOD)
                )
                bucket.lost_far = far
        bucket.since += 1
        first = (
            not bucket.w0 and bucket.w0_ms <= 0.0 and bucket.since >= _FIRST_W0_PROBE
        )
        if first or bucket.since >= bucket.period:
            bucket.probe_left = _PROBE_ROUNDS
            bucket.since = 0
            bucket.settle = _PROBE_SETTLE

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
                f"draft {b.draft_ms:.1f}ms W0 {b.w0_ms:.1f}ms "
                f"probe/{b.period} switches {b.switches} "
                f"cost x{b.draft_scale:.2f}/x{b.verify_scale:.2f} "
                f"({b.fit.samples}, ratio {b.fit.ratio():.2f})"
            )
        return "; ".join(parts) or "no samples"
