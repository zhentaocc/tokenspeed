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


"""EAGLE-Harness online verify width: the round cost fit and file, the
online cap decisions (estimates, switches, probes, W=0) and the sweep (host
only), and the accepted counts per cap (device)."""

from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.online_w import (  # noqa: E402
    AcceptCounts,
    OnlineVerifyWidth,
    SweepVerifyWidth,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (  # noqa: E402
    ROUND_COSTS_FILE,
    RoundCosts,
    fit_round_costs,
    load_round_costs,
    read_round_samples,
    round_samples,
    write_round_costs,
)

# A cycle per graph width w at batch 8: F_w = 10 + w / 4 + ctx / 1000 ms (W=0's
# width 1 alike), and 0.5 + 0.1 * ctx / 1000 ms per depth.
_CAPS = (4, 8, 16)


def _f(width: int, ctx: float) -> float:
    return 10.0 + width / 4.0 + ctx / 1000.0


def _dep(ctx: float) -> float:
    return 0.5 + 0.1 * ctx / 1000.0


def _round(key, ctx, width, depth, *, cap, vcap, skip=0, kv=0, gap=0.1, noise=0.0):
    ds = [_dep(ctx) + noise for _ in range(depth)]
    cycle = _f(width, ctx) + sum(ds)
    return {
        "t": "r",
        "bs": key,
        "ext": 0,
        "key": key,
        "graph": True,
        "ctx": ctx,
        "joined": key,
        "skip": skip,
        "kv": kv,
        "cap": cap,
        "vw": width,
        "vcap": vcap,
        "fwd": cycle - sum(ds) - 0.2,
        "ds": ds,
        "fin": 0.1,
        "gap": gap,
        "cycle": cycle,
    }


def _records(key: int = 8) -> list[dict]:
    rng = random.Random(0)
    out = [{"t": "h", "caps": list(_CAPS), "window": 16, "max_bs": 256}]
    for ctx in (256, 2048, 4096, 7552):
        for _ in range(30):
            for cap in _CAPS:
                depth = {4: 3, 8: 5, 16: 7}[cap]
                out.append(
                    _round(
                        key, ctx + rng.randint(0, 500), cap, depth, cap=cap, vcap=cap
                    )
                )
            # W=0: the K/V-only one-row verify, no depth.
            out.append(_round(key, ctx, 1, 0, cap=0, vcap=0, skip=1, kv=1))
    # Rounds the fit leaves out: a joined batch, a host stall, a W=0 round's
    # first (full) verify, a prefill.
    out.append({**_round(key, 256, 16, 7, cap=16, vcap=16), "joined": key + 1})
    out.append({**_round(key, 256, 16, 7, cap=16, vcap=16), "gap": 50.0})
    out.append(_round(key, 256, 16, 0, cap=0, vcap=16, skip=1, kv=0))
    out.append({**_round(key, 256, 16, 7, cap=16, vcap=16), "ext": 2})
    # Accepted counts: cap 16's rounds accept 4.0 in their first 4 ranks,
    # cap 4's own rounds 4.4 (cf 1.1).
    for _ in range(12):
        out.append({"t": "a", "cap": 16, "bs": 2, "sums": [8, 10, 12]})
        out.append({"t": "a", "cap": 4, "bs": 2, "sums": [9, 9, 9]})
    return out


def test_fit_round_costs_recovers_the_cycle_terms() -> None:
    fitted = fit_round_costs(_records())
    entry = fitted["graph"]["8"]
    a, b = entry["depth"]
    assert a == pytest.approx(0.5, abs=1e-6) and b == pytest.approx(0.1, abs=1e-6)
    assert sorted(int(w) for w in entry["verify"]) == [1, 4, 8, 16]
    for width, (a, b) in entry["verify"].items():
        assert a == pytest.approx(_f(int(width), 0.0), abs=1e-6)
        assert b == pytest.approx(1.0, abs=1e-6)
    assert entry["caps"]["8"]["depth"] == pytest.approx(5.0)
    assert entry["caps"]["8"]["mix"] == {"8": 1.0}
    assert fitted["cf"]["4"] == pytest.approx(4.5 / 4.0)
    assert fitted["window"] == 16
    costs = RoundCosts({"version": 1, **fitted})
    assert costs.cycle(8, True, 3000, 8, 5) == pytest.approx(
        _f(8, 3000) + 5 * _dep(3000)
    )


def test_round_samples_leave_out_disturbed_rounds() -> None:
    # A stretch another job slowed threefold: its depths spread (one thrice
    # the others), and the W=0 rounds among them.
    slow = []
    for i in range(40):
        r = _round(8, 1024, 8, 5, cap=8, vcap=8)
        r["ds"][2] *= 3
        slow.append({**r, "cycle": 3 * r["cycle"]})
        if i % 8 == 4:
            w0 = _round(8, 1024, 1, 0, cap=0, vcap=0, skip=1, kv=1)
            slow.append({**w0, "cycle": 3 * w0["cycle"]})
    assert round_samples(_records() + slow) == round_samples(_records())


def test_fit_round_costs_drops_a_key_off_its_neighbours() -> None:
    # Batch 16's rounds all ran twice as slow (no spread to tell by): its
    # widths' lines read between batches 8 and 24 instead.
    slow = [
        {**r, "cycle": r["cycle"] + _f(r["vw"] if not r["skip"] else 1, r["ctx"])}
        for r in _records(16)
        if r.get("t") == "r"
    ]
    fitted = fit_round_costs(_records(8) + slow + _records(24))
    assert fitted["graph"]["16"]["verify"] == {}
    assert fitted["graph"]["16"]["depth"] == pytest.approx([0.5, 0.1])
    costs = RoundCosts({"version": 1, **fitted})
    assert costs.verify(16, True, 2000, 8) == pytest.approx(_f(8, 2000))
    assert sorted(fitted["graph"]["8"]["verify"]) == ["1", "16", "4", "8"]


def test_round_costs_interpolate_between_keys_and_fall_back_by_kind() -> None:
    def entry(scale: float) -> dict:
        return {"verify": {"16": [10.0 * scale, 1.0]}, "depth": [scale, 0.0]}

    costs = RoundCosts(
        {"version": 1, "graph": {"8": entry(1.0), "16": entry(2.0)}, "eager": {}}
    )
    assert costs.verify(12, True, 0, 16) == pytest.approx(15.0)
    assert costs.verify(4, True, 1000, 16) == pytest.approx(11.0)  # nearest
    assert costs.verify(64, True, 0, 16) == pytest.approx(20.0)
    # No eager entry: the graphs' terms.
    assert costs.depth(12, False, 0) == pytest.approx(1.5)
    assert costs.verify(12, True, 0, 4) is None
    with pytest.raises(ValueError):
        RoundCosts({"version": 99})


def test_round_costs_scale_a_width_past_the_keys_holding_it() -> None:
    # Batch 256's measured rounds never verified 16: its 8 scaled by 16/8 at
    # 128, the last key holding both.
    costs = RoundCosts(
        {
            "version": 1,
            "graph": {
                "128": {"verify": {"8": [70.0, 0.0], "16": [112.0, 0.0]}},
                "256": {"verify": {"8": [130.0, 0.0]}},
            },
            "eager": {},
        }
    )
    assert costs.verify(256, True, 0, 16) == pytest.approx(130.0 * 112.0 / 70.0)
    assert costs.verify(192, True, 0, 16) == pytest.approx(100.0 * 112.0 / 70.0)
    assert costs.verify(128, True, 0, 16) == pytest.approx(112.0)


def test_write_round_costs_merges_and_loads(tmp_path) -> None:
    cost_dir = str(tmp_path / "cost")
    assert load_round_costs(cost_dir) is None
    fitted = fit_round_costs(_records(8))
    write_round_costs(cost_dir, fitted)
    write_round_costs(cost_dir, fit_round_costs(_records(16)))
    with open(os.path.join(cost_dir, ROUND_COSTS_FILE)) as f:
        data = json.load(f)
    assert sorted(data["graph"]) == ["16", "8"] and data["window"] == 16
    costs = load_round_costs(cost_dir)
    assert costs.verify(8, True, 0, 16) == pytest.approx(_f(16, 0))
    # Samples round-trip through the JSON lines.
    path = tmp_path / "samples_1.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in _records()) + "\n")
    assert read_round_samples([str(path)]) == _records()


def _costs() -> RoundCosts:
    return RoundCosts({"version": 1, **fit_round_costs(_records())})


def _controller(costs=None, *, w0=True, **kwargs) -> OnlineVerifyWidth:
    return OnlineVerifyWidth(
        costs or _costs(),
        caps=_CAPS,
        caps_of=lambda key: (8, 16) if key == 1 else _CAPS,
        w0=lambda key: w0,
        **kwargs,
    )


def _feed(ctrl: OnlineVerifyWidth, al: dict[int, float], rounds: int, key=8, ctx=2000):
    """Run ``rounds`` rounds whose trees accept ``al[C]`` per request within
    their first ``C`` ranks (a round's counts come back a round late)."""
    caps = []
    pending = None
    for _ in range(rounds):
        if pending is not None:
            ctrl.observe(*pending)
            pending = None
        cap = ctrl.plan(key, True, ctx)
        ctrl.start_round(cap)
        caps.append(cap)
        if cap:
            ctrl.observe_round(cap, {4: 3, 8: 5, 16: 7}[cap])
            ctrl.observe_width(cap, cap)
            sums = [al[c] * 10 if c <= cap else 0 for c in _CAPS]
            pending = (cap, 10, sums)
    return caps


def test_online_starts_wide_and_settles_on_the_best_rate() -> None:
    ctrl = _controller(alpha=0.3, dwell=4)
    # Before anything is seen the widest cap runs.
    assert ctrl.plan(8, True, 2000) == 16
    # A high acceptance: 16's extra nodes pay for their verify.
    caps = _feed(ctrl, {4: 3.0, 8: 5.0, 16: 8.0}, 40)
    assert caps[-1] == 16 and ctrl.switches == 0
    # The acceptance drops: 4 wins (W=0 does not: 1 / F_1 is below it).
    caps = _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 40)
    assert caps[-1] == 4 and ctrl.cur == 4
    assert ctrl.switches == 1
    rates = {c: ctrl.rate(8, True, 2000, c) for c in (0, 4, 8, 16)}
    assert max(rates, key=rates.get) == 4


def test_online_picks_w0_when_nothing_is_accepted() -> None:
    ctrl = _controller(dwell=2)
    caps = _feed(ctrl, {4: 1.0, 8: 1.0, 16: 1.0}, 30)
    assert 0 in caps and caps[-1] == 0
    # Without W=0 forwards the narrowest cap.
    ctrl = _controller(w0=False, dwell=2)
    assert _feed(ctrl, {4: 1.0, 8: 1.0, 16: 1.0}, 30)[-1] == 4


def test_online_hysteresis_and_dwell_hold_a_near_tie() -> None:
    ctrl = _controller(hysteresis=0.5, dwell=4)
    caps = _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 30)
    # 4's rate gain over 16 is below 50 %: no switch.
    assert set(caps) == {16} and ctrl.switches == 0


def test_online_probes_the_widest_cap_and_backs_off() -> None:
    ctrl = _controller(dwell=2, probe_rounds=3, probe_interval=(16, 64))
    caps = _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 400)
    # Settled on 4, it probes 16 for 3 rounds, at doubling intervals.
    first = caps.index(4)
    probes = [i for i in range(first, len(caps)) if caps[i] == 16]
    runs = [i for i in probes if i - 1 not in probes]
    assert len(runs) >= 3
    gaps = [b - a for a, b in zip(runs, runs[1:])]
    assert gaps == sorted(gaps) and gaps[-1] > gaps[0]
    assert all(caps[i : i + 3] == [16, 16, 16] for i in runs if i + 3 <= len(caps))
    # A probe that finds a higher acceptance moves the cap there.
    caps = _feed(ctrl, {4: 2.5, 8: 5.0, 16: 9.0}, 200)
    assert caps[-1] == 16


def test_online_estimates_a_wider_cap_at_least_a_narrower_one() -> None:
    ctrl = _controller()
    ctrl.observe(8, 10, [30, 50, 0])
    assert ctrl.estimate(4) == pytest.approx(3.0 * ctrl.costs.cf[4])
    assert ctrl.estimate(8) == pytest.approx(5.0)
    assert ctrl.estimate(16) == pytest.approx(5.0)
    # A W=0 round's roots teach nothing.
    ctrl.observe(0, 10, [10, 10, 10])
    assert ctrl.estimate(8) == pytest.approx(5.0)


def test_online_scales_a_wider_cap_with_the_running_one() -> None:
    ctrl = _controller(full_bs=10)
    # At 16: 4 accepts 2.0 (2.25 with cf), 8 3.0, 16 4.0: gains 4/3, 4/3.
    ctrl.observe(16, 10, [20, 30, 40])
    assert ctrl.gain[8] == pytest.approx(3.0 / 2.25)
    assert ctrl.gain[16] == pytest.approx(4.0 / 3.0)
    # Running 4, its acceptance rises: the wider caps' estimates with it.
    ctrl.cur = 4
    ctrl.observe(4, 10, [30, 0, 0])
    al = 2.25 + 0.3 * (3.0 - 2.25)
    assert ctrl.estimate(4) == pytest.approx(al)
    assert ctrl.estimate(8) == pytest.approx(al * 3.0 / 2.25)
    assert ctrl.estimate(16) == pytest.approx(al * 3.0 / 2.25 * 4.0 / 3.0)
    # W=0 runs nothing: the estimates as last seen.
    ctrl.cur = 0
    assert ctrl.estimate(16) == pytest.approx(4.0)


def test_online_weighs_a_round_by_its_requests() -> None:
    ctrl = _controller(alpha=0.3, full_bs=16)
    ctrl.observe(16, 16, [32, 48, 64])
    # One request moves the estimate by 1 - 0.7 ** (1 / 16), 16 or more by 0.3.
    ctrl.observe(16, 1, [3, 5, 8])
    a = 1 - 0.7 ** (1 / 16)
    assert ctrl.estimate(16) == pytest.approx(4.0 + a * (8.0 - 4.0))
    ctrl = _controller(alpha=0.3, full_bs=16)
    ctrl.observe(16, 16, [32, 48, 64])
    ctrl.observe(16, 64, [64 * 3, 64 * 5, 64 * 8])
    assert ctrl.estimate(16) == pytest.approx(4.0 + 0.3 * (8.0 - 4.0))


def test_sweep_runs_every_cap_in_blocks() -> None:
    sweep = SweepVerifyWidth(
        caps=_CAPS,
        caps_of=lambda key: (8, 16) if key == 1 else _CAPS,
        w0=lambda key: key > 1,
        block=2,
    )
    seen = []
    for _ in range(16):
        cap = sweep.plan(8, True, 0)
        sweep.start_round(cap)
        seen.append(cap)
    assert seen == [16, 16, 8, 8, 4, 4, 0, 0] * 2
    assert sweep.plan(1, True, 0) in (16, 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_accept_counts_per_cap_from_the_accepted_path() -> None:
    device = torch.device("cuda")
    counts = AcceptCounts(_CAPS, 16, 4, device)
    # Flat node indices (request * window + rank), -1 past the path's end.
    path = torch.tensor(
        [
            [0, 2, 5, 9, -1, -1],
            [16, 17, -1, -1, -1, -1],
            [32, 33, 34, 35, 44, 47],
        ],
        device=device,
    )
    counts.count(path)
    seq_lens = torch.tensor([100, 201, 302, 1], dtype=torch.int32, device=device)
    counts.enqueue(3, {"cap": 16}, seq_lens)
    (meta, sums, ctx), *rest = counts.harvest()
    assert not rest and meta == {"cap": 16}
    # Ranks < 4: 2 + 2 + 4; < 8: 3 + 2 + 4; < 16: 4 + 2 + 6.
    assert sums == [8, 9, 12]
    # The first 3 requests' mean context length.
    assert ctx == 201
    assert counts.harvest() == []
