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


"""EAGLE-Harness online policy: the device thresholds from the measured rate
and calibration (AMD's host-launched rounds), and the host's round timing
and W=0 decisions on fake GPU marks."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness import (  # noqa: E402
    device_policy,
    online_policy,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (  # noqa: E402
    load_cost_data,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (  # noqa: E402
    DevicePolicy,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.online_policy import (  # noqa: E402
    OnlineRounds,
)

_TOPK, _DEPTH, _VERIFY = 4, 8, 16


def _amd_gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    from tokenspeed_kernel.platform import current_platform

    return current_platform().is_cdna4


def _write_cost_dir(root: str, batch_sizes: tuple[int, ...]) -> None:
    """Two context intervals per batch size; target widths 1, 4, 8, 16."""
    for bs in batch_sizes:
        for model, widths, base, slope in (
            ("model_llm", [0, 3, 7, 15], 4000.0, 0.03),
            ("model_slm", [0, 1, 3], 250.0, 0.01),
        ):
            path = os.path.join(root, "cost", f"bs_{bs}", model)
            os.makedirs(path, exist_ok=True)
            for interval in range(2):
                v0 = base * (1 + 0.15 * (bs - 1)) * (1 + 0.05 * interval)
                values = [round(v0 * (1 + slope * w), 4) for w in widths]
                data = {
                    "value": values,
                    "index": widths,
                    "ratio": [round(v / values[0], 4) for v in values],
                    "cache_length_step": 512,
                }
                with open(
                    os.path.join(path, f"model_interval_{interval}.json"), "w"
                ) as f:
                    json.dump(data, f)


class _Rounds:
    """Drives an online DevicePolicy's tree rounds eagerly, as the drafter
    does: begin_round, every decision on fixed work deltas, select_verify on
    fixed ranked scores."""

    def __init__(self, policy: DevicePolicy, max_bs: int) -> None:
        device = policy.device
        self.policy = policy
        self.live_rows = torch.zeros((1,), dtype=torch.int32, device=device)
        self.frontier = torch.full((max_bs,), 100, dtype=torch.int64, device=device)
        self.sampled = torch.zeros((1,), dtype=torch.bool, device=device)
        # Each depth adds 0.4 accepted tokens over 4 more nodes.
        self.work_deltas = torch.tensor(
            [1.0, 1.1, 1.2, 1.3, 1.4], dtype=torch.float32, device=device
        )
        # Ranked node scores: the root, then 0.8, 0.7, ... halving every 4.
        scores = [1.001] + [0.8 * 0.5 ** (i // 4) for i in range(_VERIFY - 1)]
        self.top_scores = torch.tensor(
            [scores] * max_bs, dtype=torch.float32, device=device
        )

    def run(self, bs: int) -> tuple[int, int]:
        """A round of ``bs`` requests: its last drafted depth and verify_num."""
        policy = self.policy
        policy.next_round(bs)
        self.live_rows.fill_(bs)
        policy.begin_round(self.live_rows, self.frontier[:bs], self.sampled)
        for d in range(1, policy.tree_depth):
            policy.decide(d, self.work_deltas)
        policy.select_verify(self.top_scores[:bs])
        torch.cuda.synchronize()
        last_depth = int(policy._state[device_policy._LAST_DEPTH])
        return last_depth, int(policy.verify_num.item())


@pytest.fixture
def online(tmp_path) -> DevicePolicy:
    if not _amd_gfx950():
        pytest.skip("the online policy runs host-launched rounds (AMD gfx950)")
    _write_cost_dir(str(tmp_path), (1, 2, 4))
    return DevicePolicy(
        load_cost_data(str(tmp_path / "cost")),
        verify_num=_VERIFY,
        node_top_k=_TOPK,
        tree_depth=_DEPTH,
        compute_intensity="high_intensity",
        is_moe_target=False,
        exec_mode=0,
        benchmark_config="/nonexistent",
        file_group=None,
        chain_width_table=(),
        device=torch.device("cuda"),
        online=True,
    )


def test_online_rejects_offline_only_rounds(tmp_path) -> None:
    _write_cost_dir(str(tmp_path), (1, 2))
    cost = load_cost_data(str(tmp_path / "cost"))
    with pytest.raises(ValueError, match="online"):
        DevicePolicy(
            cost,
            verify_num=_VERIFY,
            node_top_k=_TOPK,
            tree_depth=_DEPTH,
            compute_intensity="high_intensity",
            is_moe_target=False,
            exec_mode=1,
            benchmark_config="/nonexistent",
            file_group=None,
            chain_width_table=(),
            device=torch.device("cpu"),
            online=True,
        )


def test_online_tables_follow_the_cost_ids(tmp_path) -> None:
    _write_cost_dir(str(tmp_path), (1, 4))
    cost = load_cost_data(str(tmp_path / "cost"))
    nearest = [0] + [min(cost, key=lambda m: (abs(m - b), -m)) for b in range(1, 9)]
    ids, cv1, cd = device_policy._online_tables(cost, nearest, torch.device("cpu"))
    # Batch sizes 1, 2 read bs_1; 3 and up bs_4 (the larger on a tie).
    assert ids[1:] == [0, 0, 1, 1, 1, 1, 1, 1]
    target, draft = cost[4].intervals[1]
    assert cv1[1, 1].item() == pytest.approx(target.value[0] / 1000)
    assert cd[1, 1].item() == pytest.approx(draft.value[-1] / 1000)


def test_online_rounds_draft_everything_before_a_rate(online) -> None:
    """Without a measured rate the thresholds are 0: the round drafts every
    depth and verifies its widest measured width within the pool."""
    rounds = _Rounds(online, 4)
    last_depth, verify_num = rounds.run(2)
    assert last_depth == _DEPTH - 1
    assert verify_num == _VERIFY
    f64 = online._round_f64.cpu()
    cost_id = online.cost_ids[2]
    assert f64[0].item() == pytest.approx(2 * online._cd_ms[cost_id, 0].item())
    assert f64[1].item() == 1.0
    assert f64[2:].abs().max().item() == 0.0
    # Its prediction is pending, booked by the next round with a sample.
    assert online._online[device_policy._ON_PENDING].item() == 1.0
    pred = online._online[device_policy._ON_PRED].item()
    assert pred == pytest.approx(online.ranked[_VERIFY - 1].item())


def test_online_books_the_rate_and_calibration(online) -> None:
    rounds = _Rounds(online, 4)
    rounds.run(2)
    pred = online._online[device_policy._ON_PRED].item()
    # The verify accepted 3 tokens per request, the rounds take 10 ms.
    cost_id = online.cost_ids[2]
    online.accepts[:2].fill_(3.0)
    online.set_round_sample(True, 0.1)
    online.set_round_ms(cost_id, 10.0)
    rounds.run(2)
    rate = 3.0 / 10.0
    assert online.rate(cost_id) == pytest.approx(rate)
    kappa = min(max(2.0 / (pred - 1.0), 0.3), 1.5)
    f64 = online._round_f64.cpu()
    assert f64[1].item() == pytest.approx(kappa)
    assert f64[2 : 2 + _DEPTH].tolist() == pytest.approx([rate] * _DEPTH)
    cv1 = online._cv1_ms[cost_id, 0].item()
    row = online._tables.verify_f64[1, 0].tolist()
    assert row == pytest.approx([rate * cv1 / kappa] * 2)
    # The thresholds size the round on its own scores.
    assert online._state[device_policy._RANKED_COUNT].item() > 0
    # No sample: nothing booked, the pending round dropped.
    online.accepts[:2].fill_(9.0)
    online.set_round_sample(False, 0.1)
    rounds.run(2)
    assert online.rate(cost_id) == pytest.approx(rate)
    # A W=0 round cancels the pending booking.
    online.cancel_pending()
    online.set_round_sample(True, 0.1)
    rounds.run(2)
    assert online.rate(cost_id) == pytest.approx(rate)


def test_online_higher_rate_drafts_and_verifies_less(online) -> None:
    rounds = _Rounds(online, 4)
    rounds.run(2)
    online.accepts[:2].fill_(3.0)
    # A high rate: one more pair of steps (0.8 tokens) or 4 more nodes pay too little.
    online.set_round_sample(True, 1.0)
    online.set_round_ms(online.cost_ids[2], 0.05)
    low_depth, low_verify = rounds.run(2)
    assert low_depth < _DEPTH - 1
    assert low_verify < _VERIFY


def test_online_rounds_time_the_rounds_on_the_gpu(online) -> None:
    """The default marks are GPU events: a round's time is the GPU's from its
    start to the next's (a sleeping kernel here), read without a
    synchronization once the GPU passed the next start."""
    rounds = OnlineRounds(online, 0)
    for _ in range(3):
        rounds.opened(2, True, False)
        torch.cuda._sleep(20_000_000)
    torch.cuda.synchronize()
    rounds.opened(2, True, False)
    cost_id = online.cost_ids[2]
    ms = rounds._buckets[cost_id].draft_ms
    assert ms > 0.0
    assert online.ms_host[cost_id].item() == ms


class _FakePolicy:
    """The device policy's surface OnlineRounds reads: one cost id per batch
    size bucket (1..15: 0, 16..: 1), and a rate the test sets."""

    def __init__(self) -> None:
        self.max_bs = 64
        self.num_costs = 2
        self.cost_ids = [0] + [0 if b < 16 else 1 for b in range(1, 65)]
        self.cost_batch_size = [0] + [8 if b < 16 else 32 for b in range(1, 65)]
        self.rates = [0.0, 0.0]
        self.samples: list[tuple[bool, float]] = []
        self.ms = [0.0, 0.0]
        self.cancelled = 0

    def rate(self, cost_id: int) -> float:
        return self.rates[cost_id]

    def set_round_sample(self, valid: bool, alpha: float) -> None:
        self.samples.append((valid, alpha))

    def set_round_ms(self, cost_id: int, ms: float) -> None:
        self.ms[cost_id] = ms

    def cancel_pending(self) -> None:
        self.cancelled += 1


class _Mark:
    def __init__(self, ms: float) -> None:
        self.ms = ms
        self.passed = True

    def done(self) -> bool:
        return self.passed

    def ms_to(self, later: _Mark) -> float:
        return later.ms - self.ms


class _Clock:
    """GPU marks at a fake time (ms) the test advances, passed at once."""

    def __init__(self) -> None:
        self.now = 0.0
        self.passed = True
        self.marks: list[_Mark] = []

    def __call__(self) -> _Mark:
        self.marks.append(_Mark(self.now))
        self.marks[-1].passed = self.passed
        return self.marks[-1]


def _serve(rounds: OnlineRounds, clock: _Clock, bs: int, n: int, *, draft_ms, w0_ms):
    """``n`` decode rounds of ``bs`` requests; returns their kinds (W=0: True)."""
    kinds = []
    for _ in range(n):
        w0 = rounds.w0(bs)
        rounds.opened(bs, True, w0)
        kinds.append(w0)
        clock.now += w0_ms if w0 else draft_ms
    return kinds


def test_w0_probe_switches_when_it_is_faster() -> None:
    policy, clock = _FakePolicy(), _Clock()
    rounds = OnlineRounds(policy, 16, clock)
    # Drafting: 3 tokens in 10 ms (0.3/ms); W=0: 1 token in 2 ms (0.5/ms).
    policy.rates[1] = 0.3
    kinds = _serve(rounds, clock, 32, 16, draft_ms=10.0, w0_ms=2.0)
    assert not any(kinds)
    # Accepted length samples from the second round; its time is the first's.
    assert [valid for valid, _ in policy.samples] == [False] + [True] * 15
    assert policy.ms[1] == pytest.approx(10.0)
    # The first W=0 probe (4 rounds) measures it, then the rounds stay W=0.
    kinds = _serve(rounds, clock, 32, 8, draft_ms=10.0, w0_ms=2.0)
    assert all(kinds)
    assert rounds._buckets[1].w0
    assert rounds._buckets[1].w0_ms == pytest.approx(2.0)
    assert policy.cancelled == 8
    # Every 64 rounds a drafting probe of 4.
    kinds = _serve(rounds, clock, 32, 70, draft_ms=10.0, w0_ms=2.0)
    assert 0 < kinds.count(False) <= 4


def test_w0_probe_keeps_drafting_when_slower() -> None:
    policy, clock = _FakePolicy(), _Clock()
    rounds = OnlineRounds(policy, 16, clock)
    policy.rates[1] = 0.3
    kinds = _serve(rounds, clock, 32, 100, draft_ms=10.0, w0_ms=5.0)
    # 1/5 ms = 0.2/ms < 0.3/ms: only the probes run W=0.
    assert 0 < kinds.count(True) <= 2 * 4
    assert not rounds._buckets[1].w0
    assert rounds._buckets[1].w0_ms == pytest.approx(5.0)


def test_w0_needs_the_batch_size_and_decode_samples() -> None:
    policy, clock = _FakePolicy(), _Clock()
    rounds = OnlineRounds(policy, 16, clock)
    policy.rates[0] = 0.01
    # Below w0_from: never W=0, however slow drafting is.
    assert not any(_serve(rounds, clock, 8, 100, draft_ms=100.0, w0_ms=1.0))
    policy.samples.clear()
    # A prefill forward or a batch size change is no sample.
    for bs, decode_only in ((8, False), (9, True), (9, True)):
        clock.now += 10.0
        rounds.opened(bs, decode_only, False)
    assert [valid for valid, _ in policy.samples] == [False, False, True]


def test_round_time_outliers_are_dropped() -> None:
    policy, clock = _FakePolicy(), _Clock()
    rounds = OnlineRounds(policy, 16, clock)
    _serve(rounds, clock, 32, 4, draft_ms=10.0, w0_ms=2.0)
    clock.now += 1000.0  # an idle second
    rounds.opened(32, True, False)
    assert rounds._buckets[1].draft_ms == pytest.approx(10.0)
    assert policy.ms[1] == pytest.approx(10.0)


def test_round_times_wait_for_the_gpu() -> None:
    """A round's time is booked once the GPU passed the next round's start."""
    policy, clock = _FakePolicy(), _Clock()
    rounds = OnlineRounds(policy, 16, clock)
    _serve(rounds, clock, 32, 2, draft_ms=10.0, w0_ms=2.0)
    assert policy.ms[1] == pytest.approx(10.0)
    clock.passed = False
    rounds.opened(32, True, False)
    clock.now += 30.0
    rounds.opened(32, True, False)
    # The GPU has not passed the third start: the second round waits.
    assert len(rounds._pending) == 3
    for mark in clock.marks:
        mark.passed = True
    clock.passed = True
    clock.now += 10.0
    rounds.opened(32, True, False)
    # Then the second (10 ms), third (30 ms) and fourth (10 ms) book in order.
    assert policy.ms[1] == pytest.approx(12.0 + 0.1 * (10.0 - 12.0))


def test_online_module_constants() -> None:
    # The probes are shorter than the period between them.
    assert online_policy._PROBE_ROUNDS < online_policy._FIRST_W0_PROBE
    assert online_policy._PROBE_ROUNDS < online_policy._PROBE_PERIOD
