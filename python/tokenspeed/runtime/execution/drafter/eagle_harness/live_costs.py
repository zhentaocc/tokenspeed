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

"""EAGLE-Harness live verify costs: the offline cost data corrected by the
verify forwards serving times.

The offline data (``measure_run``) prices each swept verify width at short
contexts and extrapolates the rest with an attention microbenchmark. Serving
times every verify forward it runs (the decode graph's replay) and books the
sample as a correction factor, its time over the offline cost of the verify
graph it replayed, into a cell per (cost data batch size, verify graph width,
context group). A cell's first ``seed_samples`` samples keep their minimum;
later ones move an exponential average by ``alpha``, each clipped to within
``outlier`` times the average. :meth:`LiveCosts.cost_data` then scales the
offline target cost of every swept width by its graph's factor, so the tables
keep their shapes (the captured policy graphs read them in place) and the
widths' ratios, tiers and cost deltas follow the measured costs.

A context group spans ``group_tokens`` of context (table intervals grouped);
the last table interval, which every longer context reads, is a group of its
own. A width whose cell has no seeded factor reads its graph's factor at the
nearest seeded group, else the mean of the batch size's other graphs' factors
at its group (each the same way), else none (offline).
Draft costs stay offline.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    first_rank_value,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
    BatchCost,
    IntervalCost,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.measurement import (
    verify_graph_width,
)

from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (
    _HUGE,
    _LARGE,
    _MEDIUM,
    _SMALL,
    _cost_state,
    _cost_tier,
)

if TYPE_CHECKING:
    import torch.distributed as dist

    from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (
        DevicePolicy,
    )

__all__ = ["LiveCostRounds", "LiveCosts"]

logger = logging.getLogger(__name__)

_TIER_NAMES = {_SMALL: "SMALL", _MEDIUM: "MEDIUM", _LARGE: "LARGE", _HUGE: "HUGE"}


@dataclass
class _Cell:
    """A correction factor's average and its samples."""

    factor: float = 0.0
    samples: int = 0


class LiveCosts:
    """Live verify cost corrections over offline cost data (host only).

    Args:
        cost_data: The offline cost data per measured batch size.
        graph_width: ``(batch size, verify width) -> rows per request`` the
            verify forward of that width runs (``verify_graph_width``).
        seed_samples: Samples a cell takes the minimum of before averaging.
        alpha: The exponential average's weight of a new sample.
        outlier: A sample is clipped to within this factor of the average.
        group_tokens: Context tokens a context group spans at least.
    """

    def __init__(
        self,
        cost_data: dict[int, BatchCost],
        graph_width: Callable[[int, int], int],
        *,
        seed_samples: int = 3,
        alpha: float = 0.05,
        outlier: float = 2.0,
        group_tokens: int = 1024,
    ) -> None:
        if seed_samples < 1 or not 0 < alpha <= 1 or outlier <= 1:
            raise ValueError(
                f"live costs need seed_samples >= 1, 0 < alpha <= 1 and outlier > 1, "
                f"got {seed_samples}, {alpha}, {outlier}"
            )
        self.offline = cost_data
        self.graph_width = graph_width
        self.seed_samples = seed_samples
        self.alpha = alpha
        self.outlier = outlier
        self.group_tokens = group_tokens
        self.cells: dict[tuple[int, int, int], _Cell] = {}
        # Per measured batch size: the graph widths its swept widths run.
        self.graph_widths = {
            bs: sorted(
                {graph_width(bs, w + 1) for t, _ in cost.intervals for w in t.index}
            )
            for bs, cost in cost_data.items()
        }

    def group(self, batch_size: int, interval: int) -> int:
        """The context group of ``batch_size``'s cost data's table ``interval``."""
        cost = self.offline[batch_size]
        last = len(cost.intervals) - 1
        interval = min(max(interval, 0), last)
        span = max(self.group_tokens // cost.cache_length_step, 1)
        if interval == last:
            return (last - 1) // span + 1 if last > 0 else 0
        return interval // span

    def offline_graph_cost(
        self, batch_size: int, graph_width: int, interval: int
    ) -> float | None:
        """The offline target cost (us) of the verify graph ``graph_width`` at
        ``interval``: its widest swept width's (None: no swept width runs it)."""
        cost = self.offline[batch_size]
        target = cost.intervals[min(max(interval, 0), len(cost.intervals) - 1)][0]
        value = None
        for w, v in zip(target.index, target.value):
            if self.graph_width(batch_size, w + 1) == graph_width:
                value = v
        return value

    def record(
        self, batch_size: int, graph_width: int, interval: int, elapsed_us: float
    ) -> bool:
        """Book a verify forward of the cost data batch size ``batch_size`` on
        the graph forwarding ``graph_width`` rows per request at table
        ``interval``, which took ``elapsed_us``; whether it was booked (its
        graph has an offline cost)."""
        if batch_size not in self.offline or elapsed_us <= 0:
            return False
        offline = self.offline_graph_cost(batch_size, graph_width, interval)
        if not offline:
            return False
        sample = elapsed_us / offline
        key = (batch_size, graph_width, self.group(batch_size, interval))
        cell = self.cells.setdefault(key, _Cell())
        if cell.samples < self.seed_samples:
            cell.factor = sample if cell.samples == 0 else min(cell.factor, sample)
        else:
            sample = min(
                max(sample, cell.factor / self.outlier), cell.factor * self.outlier
            )
            cell.factor += self.alpha * (sample - cell.factor)
        cell.samples += 1
        return True

    def seeded(self, batch_size: int, graph_width: int, group: int) -> bool:
        cell = self.cells.get((batch_size, graph_width, group))
        return cell is not None and cell.samples >= self.seed_samples

    def unseeded_widths(self, batch_size: int, group: int) -> list[int]:
        """``batch_size``'s graph widths without a seeded factor at ``group``,
        narrowest first."""
        return [
            g
            for g in self.graph_widths.get(batch_size, ())
            if not self.seeded(batch_size, g, group)
        ]

    def factor(self, batch_size: int, graph_width: int, group: int) -> float | None:
        """The correction of ``graph_width`` at ``group``: its graph's
        (``_graph_factor``), else the mean of the batch size's other graphs'
        there, else None."""
        own = self._graph_factor(batch_size, graph_width, group)
        if own is not None:
            return own
        others = [
            f
            for w in self.graph_widths.get(batch_size, ())
            if w != graph_width
            and (f := self._graph_factor(batch_size, w, group)) is not None
        ]
        return sum(others) / len(others) if others else None

    def _graph_factor(
        self, batch_size: int, graph_width: int, group: int
    ) -> float | None:
        """The seeded factor of ``graph_width`` at ``group``, else at its
        nearest seeded group (the lower on a tie), else None."""
        groups = sorted(
            (abs(g - group), g)
            for (bs, w, g) in self.cells
            if bs == batch_size and w == graph_width and self.seeded(bs, w, g)
        )
        if not groups:
            return None
        return self.cells[(batch_size, graph_width, groups[0][1])].factor

    def cost_data(self) -> dict[int, BatchCost]:
        """The offline cost data with every swept width's target cost scaled
        by its graph's correction (intervals without any as they are); the same
        batch sizes, intervals and widths, so the tables keep their shapes.
        The target over draft ratio follows the corrected width-1 cost."""
        data = {}
        for bs, cost in self.offline.items():
            intervals, model_ratio = [], []
            for i, (target, draft) in enumerate(cost.intervals):
                group = self.group(bs, i)
                factors = [
                    self.factor(bs, self.graph_width(bs, w + 1), group)
                    for w in target.index
                ]
                if all(f is None for f in factors):
                    intervals.append((target, draft))
                    model_ratio.append(cost.model_ratio[i])
                    continue
                values = [
                    v if f is None else v * f for v, f in zip(target.value, factors)
                ]
                ratio = (
                    [round(v / values[0], 4) for v in values]
                    if values and values[0] > 0
                    else list(target.ratio)
                )
                intervals.append(
                    (IntervalCost(value=values, ratio=ratio, index=target.index), draft)
                )
                draft_v0 = draft.value[0] if draft.value else 0
                model_ratio.append(
                    round(values[0] / draft_v0, 4)
                    if draft_v0 > 0 and values
                    else cost.model_ratio[i]
                )
            data[bs] = replace(cost, intervals=intervals, model_ratio=model_ratio)
        return data

    def summary(self) -> str:
        """``bs<N> g<group> w<graph width>=<factor>[*]`` per cell (``*``:
        still seeding), for the refresh log."""
        return " ".join(
            f"bs{bs} g{g} w{w}={c.factor:.3f}{'' if c.samples >= self.seed_samples else '*'}"
            for (bs, w, g), c in sorted(self.cells.items())
        )


class LiveCostRounds:
    """A tree drafter's live costs (``TOKENSPEED_EAGLE_HARNESS_LIVE_COSTS``):
    times each verify graph replay (rank 0, events around the replay, read
    once done), books it into :class:`LiveCosts`, seeds every captured
    narrower graph width of each batch size at its latest context group by
    capping the verify width there (``DevicePolicy.set_verify_cap``) for a
    few rounds, and every ``refresh_rounds`` rounds rebuilds the policy's
    tables from the corrected costs in place. The TP ranks apply rank 0's
    caps and costs at the same rounds (``first_rank_value``).

    Args:
        policy: The device policy whose tables and caps it updates.
        cost_data: The offline cost data the policy was built from.
        window: The verify window (``--speculative-num-draft-tokens``).
        refresh_rounds: Rounds between table refreshes.
        recorder: This rank times the verifies (rank 0).
        file_group: The TP ranks' CPU group (None: this rank alone).
        seed_period: Rounds between cap updates while some width seeds.
        seed_tries: Cap updates a (batch size, context group) seeds for at
            most (a width its rounds never reach stays unseeded).
    """

    def __init__(
        self,
        policy: DevicePolicy,
        cost_data: dict[int, BatchCost],
        *,
        window: int,
        refresh_rounds: int,
        recorder: bool,
        file_group: dist.ProcessGroup | None,
        seed_period: int = 4,
        seed_tries: int = 16,
    ) -> None:
        if refresh_rounds <= 0:
            raise ValueError(
                f"live costs refresh every N > 0 rounds, got {refresh_rounds}"
            )
        self.policy = policy
        self.window = window
        self.costs = LiveCosts(
            cost_data,
            lambda bs, w: verify_graph_width(bs, w, window, full_only=False),
        )
        self.refresh_rounds = refresh_rounds
        self.recorder = recorder
        self.file_group = file_group
        self.seed_period = seed_period
        self.seed_tries = seed_tries
        self.rounds = 0
        self.seeding = True
        self.refreshes = 0
        self.last_error: str | None = None
        # (cost batch size, graph width, interval) of the verify the next replay runs.
        self._next: tuple[int, int, int] | None = None
        # Replays timed, oldest first: (start, end, cost batch size, graph width, interval).
        self._timed: deque = deque()
        self._free_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        # Cost batch size -> the context group of its latest verify.
        self._last_group: dict[int, int] = {}
        # Cost batch size -> the table interval of its latest verify.
        self._last_interval: dict[int, int] = {}
        # (cost batch size, group) -> cap updates it seeded for.
        self._tries: dict[tuple[int, int], int] = {}
        # The cost data the policy's tables hold.
        self.applied = cost_data

    def verify_layout(self, bs: int, width: int, interval: int) -> None:
        """The next replay verifies ``bs`` live requests at ``width`` rows each
        in context ``interval``."""
        cost_bs = self.policy.cost_batch_size[bs]
        self._next = (cost_bs, width, interval)
        self._last_group[cost_bs] = self.costs.group(cost_bs, interval)
        self._last_interval[cost_bs] = interval

    def replay(self, graph: torch.cuda.CUDAGraph) -> None:
        """Replay a decode graph, timed when ``verify_layout`` described it."""
        meta, self._next = self._next, None
        if not self.recorder or meta is None:
            graph.replay()
            return
        start, end = (
            self._free_events.pop()
            if self._free_events
            else tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
        )
        start.record()
        graph.replay()
        end.record()
        self._timed.append((start, end, *meta))

    def _harvest(self) -> None:
        while self._timed and self._timed[0][1].query():
            start, end, cost_bs, width, interval = self._timed.popleft()
            self.costs.record(cost_bs, width, interval, start.elapsed_time(end) * 1000)
            self._free_events.append((start, end))

    def next_round(self) -> None:
        """Before each round (on the forward's stream): book the finished
        replays, then on a seeding or refresh round apply rank 0's caps (and
        on a refresh round its costs)."""
        if self.recorder:
            self._harvest()
        self.rounds += 1
        refresh = self.rounds % self.refresh_rounds == 0
        if not refresh and not (self.seeding and self.rounds % self.seed_period == 0):
            return
        caps, seeding, cost_data = first_rank_value(
            lambda: self._decide(refresh), self.file_group
        )
        self.seeding = seeding
        self.policy.set_verify_cap(caps, source="live_costs_seed")
        if cost_data is None:
            return
        self.refreshes += 1
        try:
            self.policy.refresh_tables(cost_data)
            self.applied = cost_data
            self.last_error = None
        except ValueError as exc:
            if str(exc) != self.last_error:
                logger.warning(f"EAGLE-Harness live costs kept the last tables: {exc}")
            self.last_error = str(exc)

    def tiers(self) -> str:
        """``bs<N> i<interval> state=<cost state> <tier>`` per cost batch size
        at its latest verify's interval, from the tables' cost data (the
        load tier EAGLE-4's tree widths follow), for the round stats log."""
        out = []
        for cost_bs, interval in sorted(self._last_interval.items()):
            cost = self.applied[cost_bs]
            target = cost.intervals[min(interval, len(cost.intervals) - 1)][0]
            state = _cost_state(target)
            tier = _TIER_NAMES[_cost_tier(state, cost_bs)]
            out.append(f"bs{cost_bs} i{interval} state={state:.2f} {tier}")
        return " ".join(out)

    def _decide(self, refresh: bool) -> tuple[list[int], bool, dict | None]:
        """Rank 0: each live batch size's cap (its cost batch size's narrowest
        unseeded graph width below the window at its latest group, while it
        has tries left), whether any seeds, and on a refresh the costs."""
        policy = self.policy
        caps = list(policy.base_verify_cap)
        seeding = False
        for cost_bs, group in self._last_group.items():
            unseeded = [
                w for w in self.costs.unseeded_widths(cost_bs, group) if w < self.window
            ]
            tries = self._tries.get((cost_bs, group), 0)
            if not unseeded or tries >= self.seed_tries:
                continue
            seeding = True
            self._tries[(cost_bs, group)] = tries + 1
            for bs in range(1, len(caps)):
                if policy.cost_batch_size[bs] == cost_bs:
                    caps[bs] = min(caps[bs], unseeded[0])
        return caps, seeding, (self.costs.cost_data() if refresh else None)
