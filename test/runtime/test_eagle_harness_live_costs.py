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

"""EAGLE-Harness live verify costs: the correction cells (host), the verify
graph widths they key on, and the device policy's in-place table refresh,
verify caps and published context interval (GPU)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402
from tokenspeed_kernel.platform import current_platform  # noqa: E402

register_cuda_ci(
    est_time=10,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-mi45*"],
    disabled_on_runners_reason="the eagle_harness kernels are built for NVIDIA and gfx950 only",
)

from tokenspeed.runtime.execution.drafter.eagle_harness import (  # noqa: E402
    device_policy,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (  # noqa: E402
    BatchCost,
    IntervalCost,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (  # noqa: E402
    DevicePolicy,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.live_costs import (  # noqa: E402
    LiveCostRounds,
    LiveCosts,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.measurement import (  # noqa: E402
    verify_graph_width,
    verify_graph_widths,
)
from tokenspeed.runtime.utils.env import envs  # noqa: E402

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (current_platform().is_nvidia or current_platform().is_cdna4),
    reason="the eagle_harness kernels are built for NVIDIA and gfx950 only",
)

WINDOW, TOPK, DEPTH = 16, 4, 8
# Swept verify widths minus one, and draft widths minus one.
TARGET, DRAFT = [0, 3, 7, 15], [0, 1, 3, 7]
STEP, INTERVALS = 256, 9


def _costs(
    batch_sizes=(1, 2, 4, 8), *, slope: float = 0.01, num_intervals: int = INTERVALS
) -> dict[int, BatchCost]:
    """Verify cost growing ``slope`` per width and 5% per interval; draft
    cost 1% per width. Nine 256-token intervals: groups 0..3 of four
    intervals (1024 tokens), the last interval its own."""
    data = {}
    for bs in batch_sizes:
        intervals = []
        for i in range(num_intervals):
            v0 = 1000.0 * (1 + 0.1 * bs) * (1 + 0.05 * i)
            t = [v0 * (1 + slope * w) for w in TARGET]
            d = [100.0 * (1 + 0.01 * w) for w in DRAFT]
            intervals.append(
                (
                    IntervalCost(value=t, ratio=[v / t[0] for v in t], index=TARGET),
                    IntervalCost(value=d, ratio=[v / d[0] for v in d], index=DRAFT),
                )
            )
        data[bs] = BatchCost(
            intervals=intervals,
            cache_length_step=STEP,
            model_ratio=[iv[0].value[0] / iv[1].value[0] for iv in intervals],
        )
    return data


def _live(data=None, **kwargs) -> LiveCosts:
    return LiveCosts(
        data or _costs(),
        lambda bs, w: verify_graph_width(bs, w, WINDOW, full_only=False),
        **kwargs,
    )


# --- Verify graph widths ---


def test_verify_graph_widths() -> None:
    """One request: 8, 16 and the window; a batch also 4; full only: the
    window; a width picks the narrowest graph holding it."""
    assert verify_graph_widths(1, 60, full_only=False) == (8, 16, 60)
    assert verify_graph_widths(4, 60, full_only=False) == (4, 8, 16, 60)
    assert verify_graph_widths(4, 16, full_only=False) == (4, 8, 16)
    assert verify_graph_widths(4, 60, full_only=True) == (60,)
    assert [
        verify_graph_width(4, w, 60, full_only=False) for w in (1, 4, 5, 17, 70)
    ] == [
        4,
        4,
        8,
        60,
        60,
    ]
    assert verify_graph_width(1, 3, 60, full_only=False) == 8


# --- Correction cells (host) ---


def test_graph_widths_and_groups() -> None:
    live = _live()
    assert live.graph_widths[1] == [8, 16]
    assert live.graph_widths[4] == [4, 8, 16]
    # Four 256-token intervals a group; the last interval (8) a group of its own.
    assert [live.group(4, i) for i in range(INTERVALS)] == [0, 0, 0, 0, 1, 1, 1, 1, 2]
    assert live.group(4, 100) == 2 and live.group(4, -1) == 0
    # A graph's offline cost: its widest swept width's (width 8: swept 4..8).
    assert live.offline_graph_cost(4, 8, 0) == _costs()[4].intervals[0][0].value[2]
    assert live.offline_graph_cost(4, 60, 0) is None


def test_seed_minimum_then_clipped_average() -> None:
    """The first three samples keep their minimum; later ones move an
    exponential average by alpha, clipped to within 2x of it."""
    live = _live()
    cost = live.offline_graph_cost(4, 8, 0)
    for f in (1.5, 1.2, 1.4):
        assert live.record(4, 8, 0, f * cost)
        assert not live.seeded(4, 8, 0) or f == 1.4
    assert live.seeded(4, 8, 0)
    assert live.cells[(4, 8, 0)].factor == pytest.approx(1.2)
    live.record(4, 8, 1, 1.0 * live.offline_graph_cost(4, 8, 1))  # group 0 too
    assert live.cells[(4, 8, 0)].factor == pytest.approx(1.2 + 0.05 * (1.0 - 1.2))
    before = live.cells[(4, 8, 0)].factor
    live.record(4, 8, 0, 100.0 * cost)  # clipped to 2x the average
    assert live.cells[(4, 8, 0)].factor == pytest.approx(before + 0.05 * before)
    # Unknown batch sizes, graphs without offline cost and empty samples are not booked.
    assert not live.record(3, 8, 0, cost)
    assert not live.record(4, 60, 0, cost)
    assert not live.record(4, 8, 0, 0.0)


def test_factor_fallbacks() -> None:
    """A cell's own seeded factor, else its graph's at the nearest seeded
    group, else the other graphs' mean at the group, else none."""
    live = _live()

    def seed(bs, w, interval, f):
        for _ in range(3):
            live.record(bs, w, interval, f * live.offline_graph_cost(bs, w, interval))

    assert live.factor(4, 8, 0) is None
    seed(4, 8, 0, 1.3)
    assert live.factor(4, 8, 0) == pytest.approx(1.3)
    assert live.factor(4, 8, 2) == pytest.approx(1.3)  # nearest group
    seed(4, 8, 8, 1.7)
    assert live.factor(4, 8, 2) == pytest.approx(1.7)  # group 2 is the last interval's
    assert live.factor(4, 8, 1) == pytest.approx(1.3)  # tie: the lower group
    seed(4, 16, 0, 1.5)
    assert live.factor(4, 4, 0) == pytest.approx((1.3 + 1.5) / 2)  # other graphs' mean
    assert live.factor(4, 4, 2) == pytest.approx((1.7 + 1.5) / 2)
    assert live.factor(2, 8, 0) is None
    assert live.unseeded_widths(4, 0) == [4]
    assert live.unseeded_widths(4, 1) == [4, 8, 16]


def test_cost_data_scales_targets_and_keeps_shapes() -> None:
    """Corrected cost data: every swept width's target cost times its
    graph's factor, the same shapes, ratios and model ratios recomputed,
    draft costs offline."""
    data = _costs()
    live = _live(data)
    assert live.cost_data() == data  # no samples: offline
    for _ in range(3):
        live.record(4, 4, 0, 2.0 * live.offline_graph_cost(4, 4, 0))
        live.record(4, 16, 0, 3.0 * live.offline_graph_cost(4, 16, 0))
    out = live.cost_data()
    for bs in (1, 2, 8):
        assert out[bs] == data[bs]
    for i, ((t, d), (t0, d0)) in enumerate(zip(out[4].intervals, data[4].intervals)):
        assert t.index == t0.index and d == d0
        # Widths 1 and 4 run graph 4 (x2), 16 x3, 8 the others' mean (x2.5);
        # every group reads the graphs' nearest seeded group (0).
        factors = [2.0, 2.0, 2.5, 3.0]
        assert t.value == pytest.approx([v * f for v, f in zip(t0.value, factors)])
        assert t.ratio == pytest.approx([round(v / t.value[0], 4) for v in t.value])
        assert out[4].model_ratio[i] == pytest.approx(round(t.value[0] / d.value[0], 4))
    assert out[4].cache_length_step == data[4].cache_length_step


def test_live_costs_move_the_tier() -> None:
    """A batch whose offline width-8 verify costs 1.2x width 1 (small) but
    serves at 2x lands in the large tier (EAGLE-4's 8 -> 4 rule) once its
    width-8 graph is corrected."""
    data = _costs(slope=0.2 / 7)
    live = _live(data)
    assert (
        device_policy._cost_tier(device_policy._cost_state(data[8].intervals[0][0]), 8)
        == device_policy._SMALL
    )
    for _ in range(3):
        live.record(8, 4, 0, 1.0 * live.offline_graph_cost(8, 4, 0))
        live.record(8, 8, 0, 1.6 * live.offline_graph_cost(8, 8, 0))
    state = device_policy._cost_state(live.cost_data()[8].intervals[0][0])
    assert 1.6 <= state < 2.2
    assert device_policy._cost_tier(state, 8) == device_policy._LARGE


def test_bad_parameters_are_refused() -> None:
    for kwargs in (
        {"seed_samples": 0},
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"outlier": 1.0},
    ):
        with pytest.raises(ValueError, match="live costs"):
            _live(**kwargs)


# --- Device policy (GPU) ---


def _policy(data=None, device=torch.device("cuda")) -> DevicePolicy:
    return DevicePolicy(
        data or _costs(),
        verify_num=WINDOW,
        node_top_k=TOPK,
        tree_depth=DEPTH,
        compute_intensity="high_intensity",
        is_moe_target=False,
        exec_mode=0,
        benchmark_config="/nonexistent",
        file_group=None,
        chain_width_table=(),
        device=device,
    )


def _tables(policy: DevicePolicy) -> dict[str, torch.Tensor]:
    return {
        name: getattr(policy._tables, name)
        for name in policy._tables.__dataclass_fields__
    }


@needs_gpu
def test_refresh_tables_in_place() -> None:
    """A refresh rewrites the tables the captured graphs read in place, as a
    fresh policy on the corrected costs builds them; cost data of another
    shape is refused and leaves them unchanged."""
    data = _costs()
    policy = _policy(data)
    ptrs = {n: t.data_ptr() for n, t in _tables(policy).items()}
    live = _live(data)
    for _ in range(3):
        live.record(4, 8, 0, 3.0 * live.offline_graph_cost(4, 8, 0))
    corrected = live.cost_data()
    policy.refresh_tables(corrected)
    torch.cuda.synchronize()
    fresh = _policy(corrected)
    for name, t in _tables(policy).items():
        assert t.data_ptr() == ptrs[name]
        assert torch.equal(t, getattr(fresh._tables, name)), name
    # A changed table really changed (the tree's per-interval costs).
    assert not torch.equal(
        policy._tables.interval_f64, _policy(data)._tables.interval_f64
    )
    before = {n: t.clone() for n, t in _tables(policy).items()}
    with pytest.raises(ValueError):
        policy.refresh_tables(_costs(batch_sizes=(1, 2)))
    with pytest.raises(ValueError):
        policy.refresh_tables(_costs(num_intervals=INTERVALS + 1))
    torch.cuda.synchronize()
    for name, t in _tables(policy).items():
        assert torch.equal(t, before[name]), name


@needs_gpu
def test_set_verify_cap_takes_the_least_source() -> None:
    """Each batch size's cap is the least of every source's and the base."""
    with envs.TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP.override("4:8"):
        policy = _policy()
    n = policy.max_bs + 1
    assert policy.base_verify_cap[:4] == [WINDOW] * 4 and policy.base_verify_cap[4] == 8
    policy.set_verify_cap([4] * n, source="a")
    assert policy._verify_cap.tolist() == [4] * n
    policy.set_verify_cap([WINDOW] * n, source="a")
    assert policy._verify_cap.tolist() == policy.base_verify_cap
    policy.set_verify_cap([WINDOW, 4] + [WINDOW] * (n - 2), source="a")
    policy.set_verify_cap([WINDOW] * 3 + [8] * (n - 3), source="b")
    assert policy._verify_cap.tolist() == [WINDOW, 4, WINDOW] + [8] * (n - 3)
    with pytest.raises(ValueError):
        policy.set_verify_cap([4] * (n - 1), source="a")


@needs_gpu
def test_refresh_and_caps_on_a_device_named_by_string() -> None:
    """Serving names the policy's device by a string ("cuda:0")."""
    policy = _policy(device="cuda:0")
    policy.refresh_tables(_costs())
    policy.set_verify_cap([4] * (policy.max_bs + 1), source="a")
    assert policy._verify_cap.tolist() == [4] * (policy.max_bs + 1)


@needs_gpu
def test_cost_batch_sizes() -> None:
    policy = _policy()
    # Nearest measured batch size, the larger on a tie.
    assert policy.cost_batch_size[1:9] == [1, 2, 4, 4, 4, 8, 8, 8]
    assert policy.cost_batch_size[policy.max_bs] == 8


class _FakePolicy:
    """The policy calls live cost rounds make."""

    def __init__(self, max_bs: int = 8) -> None:
        self.cost_batch_size = [0, 1, 2, 4, 4, 4, 8, 8, 8][: max_bs + 1]
        self.base_verify_cap = [WINDOW] * (max_bs + 1)
        self.caps: list[list[int]] = []
        self.refreshed: list[dict] = []

    def set_verify_cap(self, caps, *, source):
        assert source == "live_costs_seed"
        self.caps.append(list(caps))

    def refresh_tables(self, cost_data):
        self.refreshed.append(cost_data)


def test_live_cost_rounds_seed_then_refresh() -> None:
    """Seeding caps a batch size's verify at its narrowest unseeded graph
    width every ``seed_period`` rounds (for each live size of its cost batch
    size), lifts the caps once its graphs below the window are seeded, and
    refreshes the tables every ``refresh_rounds`` rounds."""
    policy = _FakePolicy()
    data = _costs()
    rounds = LiveCostRounds(
        policy,
        data,
        window=WINDOW,
        refresh_rounds=8,
        recorder=False,
        file_group=None,
        seed_period=2,
    )
    rounds.verify_layout(4, 16, 0)  # bs 4 at group 0: graphs 4, 8 unseeded
    rounds.next_round()
    assert policy.caps == []
    rounds.next_round()
    assert policy.caps[-1] == [16, 16, 16, 4, 4, 4, 16, 16, 16]
    for _ in range(3):
        rounds.costs.record(4, 4, 0, rounds.costs.offline_graph_cost(4, 4, 0))
    rounds.next_round()
    rounds.next_round()
    assert policy.caps[-1] == [16, 16, 16, 8, 8, 8, 16, 16, 16]
    for _ in range(3):
        rounds.costs.record(4, 8, 0, rounds.costs.offline_graph_cost(4, 8, 0))
    rounds.next_round()
    rounds.next_round()
    assert policy.caps[-1] == [WINDOW] * 9 and not rounds.seeding
    assert len(policy.refreshed) == 0
    rounds.next_round()
    rounds.next_round()
    assert len(policy.refreshed) == 1 and rounds.refreshes == 1


def test_live_cost_rounds_report_tiers() -> None:
    """The tier each cost batch size's latest verify reads, from the applied
    cost data: a corrected width-8 cost of 1.6x width 1 at batch 8 is LARGE."""
    policy = _FakePolicy()
    rounds = LiveCostRounds(
        policy,
        _costs(slope=0.2 / 7),
        window=WINDOW,
        refresh_rounds=1,
        recorder=False,
        file_group=None,
    )
    rounds.verify_layout(8, 8, 0)
    rounds.verify_layout(1, 8, 5)
    assert rounds.tiers() == "bs1 i5 state=1.20 SMALL bs8 i0 state=1.20 SMALL"
    for _ in range(3):
        rounds.costs.record(8, 4, 0, rounds.costs.offline_graph_cost(8, 4, 0))
        rounds.costs.record(8, 8, 0, 1.6 * rounds.costs.offline_graph_cost(8, 8, 0))
    rounds.next_round()
    assert "bs8 i0 state=1.92 LARGE" in rounds.tiers()


def test_live_cost_rounds_give_up_on_unreached_widths() -> None:
    policy = _FakePolicy()
    rounds = LiveCostRounds(
        policy,
        _costs(),
        window=WINDOW,
        refresh_rounds=1000,
        recorder=False,
        file_group=None,
        seed_period=1,
        seed_tries=3,
    )
    rounds.verify_layout(8, 4, 0)
    for _ in range(4):
        rounds.next_round()
    assert policy.caps[:3] == [[16] * 6 + [4] * 3] * 3
    assert policy.caps[3] == [WINDOW] * 9 and not rounds.seeding


@needs_gpu
def test_live_cost_rounds_time_replays() -> None:
    """The recording rank times each described replay and books it at the
    next round."""
    policy = _FakePolicy()
    rounds = LiveCostRounds(
        policy,
        _costs(),
        window=WINDOW,
        refresh_rounds=1000,
        recorder=True,
        file_group=None,
    )
    x = torch.zeros(1 << 20, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x.add_(1)
    for _ in range(3):
        rounds.verify_layout(4, 8, 2)
        rounds.replay(graph)
    rounds.replay(graph)  # undescribed: untimed
    torch.cuda.synchronize()
    rounds.next_round()
    cell = rounds.costs.cells[(4, 8, 0)]
    assert cell.samples == 3 and cell.factor > 0
    assert x[0].item() == 4
