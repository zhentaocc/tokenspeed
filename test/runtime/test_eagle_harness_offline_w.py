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

"""EAGLE-Harness offline verify width tables: the table and token budget
caps (host), and the publish kernel's per-interval cap (GPU)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (  # noqa: E402
    BatchCost,
    IntervalCost,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.offline_w import (  # noqa: E402
    build_w_table,
    cost_knee,
    parse_accept_logs,
    parse_w_table,
    resolve_token_budget,
    token_budget_caps,
    w_table_caps,
)


def _cost(
    bs: int, ms_per_width: dict[int, float], intervals: int = 1, step: int = 1024
):
    widths = sorted(ms_per_width)
    target = IntervalCost(
        value=[1000 * ms_per_width[w] for w in widths],
        ratio=[ms_per_width[w] / ms_per_width[widths[0]] for w in widths],
        index=[w - 1 for w in widths],
    )
    draft = IntervalCost(value=[100.0], ratio=[1.0], index=[0])
    return BatchCost(
        intervals=[(target, draft)] * intervals,
        cache_length_step=step,
        model_ratio=[1.0] * intervals,
    )


def test_w_table_parses_inline_and_file(tmp_path) -> None:
    assert parse_w_table("") is None
    table = parse_w_table('{"step": 1024, "caps": {"16": [8, 16], "1": [16]}}')
    assert table.step == 1024
    assert table.widths(0) is None
    assert table.widths(1) == (16,)
    assert table.widths(15) == (16,)
    assert table.widths(40) == (8, 16)
    path = tmp_path / "w.json"
    path.write_text('{"step": 512, "caps": {"4": [4]}}')
    assert parse_w_table(str(path)).widths(4) == (4,)
    for bad in ('{"step": 0, "caps": {"1": [8]}}', '{"step": 64, "caps": {"1": [0]}}'):
        with pytest.raises(ValueError):
            parse_w_table(bad)


def test_w_table_reads_each_cost_interval_at_its_middle() -> None:
    table = parse_w_table('{"step": 1024, "caps": {"2": [4, 8, 16]}}')
    # Cost intervals of 512 tokens: interval 0 holds [0, 1024), i [(i+1)512, (i+2)512).
    caps = w_table_caps(table, 3, 16, [512] * 3, [5] * 3)
    assert caps[0] == [16] * 5
    assert caps[1] == [16] * 5  # below the first batch size: no cap
    # Middles 512, 1280, 1792, 2304, 2816 -> buckets 0, 1, 1, 2, 2.
    assert caps[2] == [4, 8, 8, 16, 16]
    assert caps[3] == caps[2]


def test_token_budget_caps_take_the_widest_graph_within_the_budget() -> None:
    caps = token_budget_caps(128, 40, 16)
    assert caps[1] == 16  # one request: graphs 8 and 16
    assert caps[8] == 16
    assert caps[9] == 8 and caps[16] == 8
    assert caps[17] == 4 and caps[32] == 4
    assert caps[33] == 4  # nothing fits: the narrowest graph
    assert token_budget_caps(64, 2, 16, full_only=True) == [16, 16, 16]


def test_cost_knee_is_where_the_cost_turns_linear() -> None:
    # Flat to 64 rows, then 0.04 ms per row.
    def ms(rows: int) -> float:
        return 10.0 + 0.04 * max(rows - 64, 0)

    data = {
        bs: _cost(bs, {w: ms(bs * max(w, 4)) for w in (1, 4, 8, 16)})
        for bs in (4, 8, 16, 32, 64)
    }
    assert cost_knee(data) == 64
    assert resolve_token_budget("auto", data) == 64
    assert resolve_token_budget("", data) == 0
    assert resolve_token_budget("256", data) == 256


def test_w_table_from_acceptance_curves(tmp_path) -> None:
    log = tmp_path / "server.log"
    log.write_text(
        "x EAGLE-Harness accept curves: bs16 w16 100r 30.00ms 1600q "
        "[1:1.000/1.0 2:1.700/1.7 4:2.600/2.6 8:3.600/3.6 16:4.000/4.2] | "
        "bs16 w8 100r 24.00ms 1600q [1:1.000/1.0 2:1.700/1.7 4:2.600/2.6 8:3.500/3.6]\n"
    )
    accept = parse_accept_logs([str(log)])
    assert accept[16][16]["rounds"] == 100
    assert accept[16][16]["al"][8] == pytest.approx(3.6)
    data = {16: _cost(16, {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}, intervals=2)}
    table, report = build_w_table(data, accept, 16, 1024, 2048)
    # w8: 3.6 / 24 ms beats w16: 4.0 / 30 ms and w4: 2.6 / (24 - 3) ms.
    assert table == {"step": 1024, "caps": {"16": [8, 8]}}
    assert set(report[16][0]) == {4, 8, 16}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_publish_caps_at_the_rounds_interval_entry() -> None:
    from tokenspeed.runtime.execution.drafter.eagle_harness import device_policy as dp

    device = torch.device("cuda")
    state = torch.zeros((dp._NUM_STATE,), dtype=torch.int32, device=device)
    rounds = torch.full((1,), 7, dtype=torch.int64, device=device)
    host = torch.zeros((1,), dtype=torch.int64, device=device)
    cap = torch.full((5,), 16, dtype=torch.int32, device=device)
    table = torch.tensor(
        [[16, 16, 16]] * 4 + [[4, 8, 16]], dtype=torch.int32, device=device
    )
    hist = torch.full((4, 3), 16, dtype=torch.int32, device=device)

    def publish(bs: int, interval: int, verify_num: int, intervals: int = 3) -> int:
        state[dp._BATCH_SIZE] = bs
        state[dp._INTERVAL] = interval
        state[dp._VERIFY_NUM] = verify_num
        dp._publish_verify_num_kernel[(1,)](
            state, rounds, host, cap, table, intervals, hist, hist.shape[1],
            BATCH_SIZE=dp._BATCH_SIZE, VERIFY_NUM=dp._VERIFY_NUM,
            INTERVAL=dp._INTERVAL, VERIFY_INTERVAL_SHIFT=dp._VERIFY_INTERVAL_SHIFT,
            VERIFY_TAG_SHIFT=dp._VERIFY_TAG_SHIFT,
        )  # fmt: skip
        torch.cuda.synchronize()
        value = int(host.item())
        assert value >> dp._VERIFY_TAG_SHIFT == 7
        return value & 0xFF

    assert publish(4, 0, 12) == 4
    assert int(hist[3, -1]) == 4
    assert publish(4, 1, 12) == 8
    assert publish(4, 9, 12) == 12  # past the table: its last interval (16)
    assert publish(3, 0, 12) == 12  # an uncapped batch size
    assert publish(4, 0, 12, intervals=0) == 12  # no table
