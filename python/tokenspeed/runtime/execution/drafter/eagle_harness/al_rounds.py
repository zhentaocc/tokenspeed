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

"""EAGLE-Harness accepted-length round policies
(``TOKENSPEED_EAGLE_HARNESS_POLICY=alcost|alp|e4p``).

The offline policy's drafting rounds (the cost data's depth thresholds and
EAGLE-4's verify rule), with each round's W=0 decision taken on the host from
an accepted length and the verify width table's round prices, without timing
anything while serving. The prices are offline_w's (its build's, one source
for both kinds of round): a round logged by a calibration serve, moved to
the round's width and context by measure_run's cost data:

* a drafting round of ``bs`` requests at mean cached length ``L`` costs
  ``t_draft`` = ``WTable.draft_round_ms`` (offline_w's ``draft_ms``) of its
  cost data batch size, at the round's verify width cap ``W`` (the narrowest
  priced graph holding it): the calibration's logged drafting round at
  ``W`` (else its widest well-logged width ``R``) plus the cost data's
  verify cost ``cost(W, L) - cost(R, 0)``;
* a W=0 round costs ``t_W0`` = ``WTable.w0_round_ms`` (``w0_ms``): the
  logged W=0 round plus the root verify's ``cost(1, L) - cost(1, 0)``, and
  accepts the root alone;
* the round is W=0 when ``1 / t_W0`` beats ``AL / t_draft`` (offline_w's
  objective, accepted tokens per round millisecond, with the round's
  accepted length ``AL`` in place of the calibration's acceptance curve): a
  drafting batch size goes W=0 below ``(1 - margin)`` of the break-even
  ``AL = t_draft / t_W0``, a W=0 one drafts again above ``(1 + margin)`` of
  it.

The accepted length ``AL``:

* ``alcost``: the mean over the round's requests of each one's own mean
  accepted length over its verifies of drafted trees (W=0 rounds' roots do
  not count), read from the device a few rounds late without a
  synchronization (:class:`RequestAL`); requests without one yet (new
  requests) do not count; none has one: the last batch's;
* ``alp``: the same means, refreshed for the running requests every
  ``period`` decode rounds (first as soon as one is measured), constant
  between refreshes;
* ``e4p``: no accepted length. EAGLE-4's acceptance proxy, the batch-mean
  prefix sums of the last drafting decode round's ranked path scores
  (``DevicePolicy.ranked``, its verify rule's), predict ``AL(W)`` at every
  width: they also cap the verify width, at the priced graph width with the
  most predicted tokens per ``t_draft`` (in place of the verify width
  table's caps).

A prefill-only round (its requests join the decode batch) decides by the
last decode round's batch size and context (the drafter's
``TOKENSPEED_EAGLE_HARNESS_ALCOST_JOIN`` "decode"; "joined": the joined
batch's, as offline).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import torch

from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import WTable

__all__ = ["AL_POLICIES", "AlDecision", "AlRounds", "PathScoreAL", "RequestAL"]

AL_POLICIES = ("alcost", "alp", "e4p")
# Rounds between a booking's device copy and its read (no synchronization).
_LAG = 2
# A W=0 switch needs the W=0 rate this much above (back: below) the drafting one.
_MARGIN = 0.05


class _LaggedCopy:
    """A device vector copied to pinned host memory at each push and read
    ``lag`` pushes later, when its copy has long landed: the read waits on
    its event, which has passed (off the GPU, the copy is synchronous)."""

    def __init__(self, src: torch.Tensor, lag: int = _LAG) -> None:
        self.src = src
        on_gpu = src.is_cuda
        self._host = torch.zeros((lag, src.numel()), dtype=src.dtype, pin_memory=on_gpu)
        self._events = [torch.cuda.Event() if on_gpu else None for _ in range(lag)]
        self._meta: list = [None] * lag
        self._count = 0

    def push(self, n: int, meta) -> tuple[list, object] | None:
        """Copy ``src[:n]`` (0: nothing) tagged ``meta`` on the current
        stream; returns the push ``lag`` before's values and meta (None: it
        copied nothing, or there was none)."""
        k = self._count % len(self._meta)
        self._count += 1
        done = None
        if self._meta[k] is not None:
            old_n, old_meta = self._meta[k]
            if self._events[k] is not None:
                self._events[k].synchronize()
            done = (self._host[k, :old_n].tolist(), old_meta)
        self._meta[k] = None
        if n > 0:
            self._host[k, :n].copy_(self.src[:n], non_blocking=True)
            if self._events[k] is not None:
                self._events[k].record()
            self._meta[k] = (n, meta)
        return done


class RequestAL:
    """Each request slot's accepted length per verify of a drafted tree, on
    the host: ``accepts`` (the drafter copies each verify's accepted lengths
    into it, in its graphs) is read ``_LAG`` rounds late. A slot reset
    (``forget``) drops its samples, also those in flight."""

    def __init__(self, max_bs: int, device: torch.device | str) -> None:
        self.accepts = torch.zeros((max_bs,), dtype=torch.int32, device=device)
        self._copy = _LaggedCopy(self.accepts)
        self._sum: dict[int, float] = {}
        self._n: dict[int, int] = {}
        # Whether the slot's last round drafted its tree (False: W=0).
        self._drafted: dict[int, bool] = {}
        self._gen: dict[int, int] = {}
        self._epoch = 0

    def push(self, slots: Sequence[int], num_extends: int, drafts: bool) -> None:
        """After the forward that verified ``slots``' rows (its first
        ``num_extends`` prefills), before its round: book the decode rows
        whose verified tree a round drafted (late), then mark every row's
        tree as this round's (``drafts``: it drafts; else W=0)."""
        rows = [
            (i, s, self._gen.get(s, 0))
            for i, s in enumerate(slots)
            if i >= num_extends and self._drafted.get(s, False)
        ]
        done = self._copy.push(len(slots) if rows else 0, (self._epoch, rows))
        if done is not None:
            self._book(*done)
        for s in slots:
            self._drafted[s] = drafts

    def _book(self, values: list, meta: tuple[int, list]) -> None:
        epoch, rows = meta
        if epoch != self._epoch:
            return
        for i, s, gen in rows:
            if self._gen.get(s, 0) == gen:
                self._sum[s] = self._sum.get(s, 0.0) + values[i]
                self._n[s] = self._n.get(s, 0) + 1

    def forget(self, slots: Sequence[int] | None) -> None:
        """Drop ``slots``' samples (None: every slot's): a new request."""
        if slots is None:
            self._epoch += 1
            self._sum.clear()
            self._n.clear()
            self._drafted.clear()
            return
        for s in slots:
            s = int(s)
            self._gen[s] = self._gen.get(s, 0) + 1
            self._sum.pop(s, None)
            self._n.pop(s, None)
            self._drafted.pop(s, None)

    def mean(self, slots: Sequence[int]) -> tuple[float, int] | None:
        """The mean over ``slots`` with a sample of each one's mean accepted
        length, and how many (None: none has one)."""
        total, count = 0.0, 0
        for s in slots:
            n = self._n.get(s)
            if n:
                total += self._sum[s] / n
                count += 1
        return (total / count, count) if count else None


class PathScoreAL:
    """EAGLE-4's acceptance proxy, on the host: the predicted accepted length
    per verify width (``AL(W) = ranked[W - 1]``, root included) of the last
    drafting decode round's batch-mean ranked path score prefix sums
    (``DevicePolicy.ranked``; a flat round's are of the flattened batch and
    do not count), read ``_LAG`` rounds late."""

    def __init__(
        self, ranked: torch.Tensor, flat: torch.Tensor, verify_num: int
    ) -> None:
        self._ranked, self._flat, self.verify_num = ranked, flat, verify_num
        self._stage = torch.zeros(
            (verify_num + 1,), dtype=torch.float32, device=ranked.device
        )
        self._copy = _LaggedCopy(self._stage)
        self.curve: list[float] | None = None

    def push(self, scored: bool) -> None:
        """After a forward, before its round: stage the last round's prefix
        sums when it was a drafting decode round (``scored``)."""
        n = 0
        if scored:
            n = self.verify_num + 1
            self._stage[: self.verify_num].copy_(self._ranked[: self.verify_num])
            self._stage[self.verify_num :].copy_(self._flat)
        done = self._copy.push(n, None)
        if done is not None:
            values, _ = done
            if values[self.verify_num] == 0:
                self.curve = values[: self.verify_num]

    def forget(self) -> None:
        self.curve = None


@dataclasses.dataclass(frozen=True)
class AlDecision:
    """A round's decision: its cost data batch size, whether it is W=0, its
    verify width cap (e4p; None: the table's), and the inputs (None: not
    compared)."""

    cost_bs: int
    w0: bool
    cap: int | None = None
    al: float | None = None
    t_draft: float | None = None
    t_w0: float | None = None


class AlRounds:
    """The host's W=0 decisions (and e4p's verify width caps) of an alcost
    policy (module docstring)."""

    def __init__(
        self,
        mode: str,
        cost_batch_size: list[int],
        verify_num: int,
        table: WTable,
        max_bs: int,
        device: torch.device | str,
        *,
        period: int = 1024,
        ranked: torch.Tensor | None = None,
        flat: torch.Tensor | None = None,
    ) -> None:
        if mode not in AL_POLICIES:
            raise ValueError(f"alcost policy {mode!r}: one of {AL_POLICIES}")
        if not table.w0_ms or not table.draft_ms:
            raise ValueError(
                f"the {mode} EAGLE-Harness policy prices rounds with the verify "
                "width table's round times (w0_ms and draft_ms), which it lacks: "
                "add them with python -m tokenspeed.runtime.execution.drafter."
                "eagle_harness.offline_w roundms"
            )
        if mode == "alp" and period < 1:
            raise ValueError(f"alp period {period} is not >= 1")
        self.mode, self.table, self.verify_num = mode, table, verify_num
        self.period = period
        self.cost_batch_size = cost_batch_size
        # Both round kinds priced from the later first row.
        first = max(table.w0_ms[0][0], table.draft_ms[0][0])
        self.w0_from = next(
            (
                bs
                for bs in range(1, len(cost_batch_size))
                if cost_batch_size[bs] >= first
            ),
            0,
        )
        self.requests = RequestAL(max_bs, device) if mode != "e4p" else None
        self.scores = PathScoreAL(ranked, flat, verify_num) if mode == "e4p" else None
        # Per cost data batch size: W=0 (else drafting), rounds and W=0
        # rounds; e4p's caps' counts.
        self._w0: dict[int, bool] = {}
        self._rounds: dict[int, int] = {}
        self._w0_rounds: dict[int, int] = {}
        self._caps: dict[int, int] = {}
        # alp: the refreshed accepted length and decode rounds since; the
        # last batch's (alcost) when no request has one.
        self._al: float | None = None
        self._al_count = 0
        self._since_refresh = 0
        self._last: AlDecision | None = None

    def cost_bs(self, bs: int) -> int:
        return self.cost_batch_size[min(bs, len(self.cost_batch_size) - 1)]

    def t_draft(self, cost_bs: int, ctx_len: int, width: int) -> float | None:
        """A drafting round's ms at verify width cap ``width`` (None: the
        table prices none at ``cost_bs``)."""
        width = min(max(width, 1), self.verify_num)
        return self.table.draft_round_ms(cost_bs, width, ctx_len)

    def _al_of(self, slots: Sequence[int]) -> float | None:
        if self.mode == "alp":
            return self._al
        measured = self.requests.mean(slots)
        return measured[0] if measured is not None else self._al

    def decide(self, bs: int, ctx_len: int, slots: Sequence[int]) -> AlDecision:
        """The decision of a round of ``bs`` requests at mean cached length
        ``ctx_len`` whose accepted length is ``slots``' (pure: the
        state changes in ``opened``)."""
        cost_bs = self.cost_bs(bs)
        t_w0 = (
            self.table.w0_round_ms(cost_bs, ctx_len) if 0 < self.w0_from <= bs else None
        )
        if self.mode == "e4p":
            curve = self.scores.curve
            if curve is None:
                return AlDecision(cost_bs, False)
            best, best_rate, best_t = None, 0.0, None
            for w in self.table.draft_widths(cost_bs):
                t = self.t_draft(cost_bs, ctx_len, w)
                rate = curve[min(w, self.verify_num) - 1] / t
                if rate > best_rate:
                    best, best_rate, best_t = w, rate, t
            if best is None:
                return AlDecision(cost_bs, False)
            al = curve[min(best, self.verify_num) - 1]
            if t_w0 is None:
                return AlDecision(cost_bs, False, best, al, best_t)
            w0 = self._switch(cost_bs, best_rate * t_w0)
            return AlDecision(cost_bs, w0, best, al, best_t, t_w0)
        if t_w0 is None:
            return AlDecision(cost_bs, False)
        al = self._al_of(slots)
        t = self.t_draft(cost_bs, ctx_len, self.table.cap(bs, ctx_len, self.verify_num))
        if al is None:
            return AlDecision(cost_bs, False, None, al, t, t_w0)
        return AlDecision(
            cost_bs, self._switch(cost_bs, al * t_w0 / t), None, al, t, t_w0
        )

    def _switch(self, cost_bs: int, ratio: float) -> bool:
        """W=0 at the drafting over the W=0 rate ``ratio``, by the batch
        size's state: a drafting one goes W=0 below 1 - margin, a W=0 one
        drafts again above 1 + margin."""
        if self._w0.get(cost_bs, False):
            return ratio <= 1.0 + _MARGIN
        return ratio < 1.0 - _MARGIN

    def opened(
        self,
        decision: AlDecision,
        slots: Sequence[int],
        num_extends: int,
        w0: bool,
        last_scored: bool,
    ) -> None:
        """A round opened by ``decision`` (``w0``: it is W=0, also when its
        K/V-only graph forced it) after the forward that verified ``slots``'
        rows (its first ``num_extends`` prefills; ``last_scored``: the round
        before was a drafting decode round)."""
        cost_bs = decision.cost_bs
        if decision.t_w0 is not None and decision.al is not None:
            # The decision's (a forced W=0 round does not switch the state).
            self._w0[cost_bs] = decision.w0
        if self.requests is not None:
            self.requests.push(slots, num_extends, not w0)
        if self.scores is not None:
            self.scores.push(last_scored)
        self._rounds[cost_bs] = self._rounds.get(cost_bs, 0) + 1
        self._w0_rounds[cost_bs] = self._w0_rounds.get(cost_bs, 0) + int(w0)
        if decision.cap is not None and not w0:
            self._caps[decision.cap] = self._caps.get(decision.cap, 0) + 1
        self._last = decision
        if self.requests is None or num_extends > 0:
            return
        measured = self.requests.mean(slots)
        if self.mode == "alcost":
            if measured is not None:
                self._al, self._al_count = measured
            return
        # alp: refresh every period decode rounds (first: once measured).
        self._since_refresh += 1
        if measured is not None and (
            self._al is None or self._since_refresh >= self.period
        ):
            self._al, self._al_count = measured
            self._since_refresh = 0

    def forget(self, slots: Sequence[int] | None) -> None:
        if self.requests is not None:
            self.requests.forget(slots)
        if slots is None and self.scores is not None:
            self.scores.forget()

    def summary(self) -> str:
        """Per cost data batch size: rounds, W=0 share and state; the last
        decision's inputs; e4p's caps."""
        parts = [
            f"bs{cost_bs} {rounds}r w0 "
            f"{100.0 * self._w0_rounds[cost_bs] / rounds:.1f}%"
            f"{' W0' if self._w0.get(cost_bs, False) else ''}"
            for cost_bs, rounds in sorted(self._rounds.items())
        ]
        d = self._last
        last = "-"
        if d is not None:
            last = (
                f"bs{d.cost_bs} AL "
                f"{'-' if d.al is None else f'{d.al:.3f}'}"
                f" draft {'-' if d.t_draft is None else f'{d.t_draft:.2f}'}ms"
                f" w0 {'-' if d.t_w0 is None else f'{d.t_w0:.2f}'}ms"
            )
            if d.t_draft and d.t_w0:
                last += f" BE {d.t_draft / d.t_w0:.3f}"
            if d.cap is not None:
                last += f" cap {d.cap}"
        text = f"{self.mode}: {' | '.join(parts)}; last {last}"
        if self.mode == "alp":
            text += f"; AL {'-' if self._al is None else f'{self._al:.3f}'}"
            text += f" ({self._al_count} requests, {self._since_refresh} rounds ago)"
        if self._caps:
            text += f"; caps {dict(sorted(self._caps.items()))}"
        return text
