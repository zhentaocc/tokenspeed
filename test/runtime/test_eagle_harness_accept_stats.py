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

"""EAGLE-Harness round times and accepted lengths for the offline W=0 table
(CPU)."""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness import (  # noqa: E402
    accept_stats,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.accept_stats import (  # noqa: E402
    AcceptStats,
    booked_batch_sizes,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (  # noqa: E402
    BatchCost,
    IntervalCost,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.offline_w import (  # noqa: E402
    MIN_ROUNDS,
    build_w_table,
    parse_accept_logs,
)


def _stats() -> AcceptStats:
    return AcceptStats(8, [0, 1, 2, 4, 4], 4, torch.device("cpu"))


def _clock(monkeypatch, times) -> None:
    clock = iter(times)
    monkeypatch.setattr(
        accept_stats, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )


def test_accepted_length_at_each_narrower_width() -> None:
    stats = _stats()
    # The batch's round before, at the same width (settled: the next round
    # books its time).
    stats.open_round(2, extends=False, skip=False)
    stats.verify_width(8)
    stats.open_round(2, extends=False, skip=False)
    stats.verify_width(8)
    # Request 0 accepts slots 0, 2, 5; request 1 slots 0, 1 (flat indices
    # b * 8 + slot).
    stats.path[:2] = torch.tensor(
        [[0, 2, 5, -1, -1, -1, -1, -1], [8, 9, -1, -1, -1, -1, -1, -1]],
        dtype=torch.int32,
    )
    stats.accepted(2, 0)
    # Booked into the sums allocated with the drafter: nothing allocates here.
    assert stats._sums[(2, 8)].data_ptr() == stats._all_sums[1, 7].data_ptr()
    stats.open_round(2, extends=False, skip=False)
    text = stats.summary()
    assert text.startswith("bs2 w8 1r")
    # Width 1: 1 + 1, width 2: 1 + 2, width 4: 2 + 2, width 8: 3 + 2 (per
    # request / 2).
    assert text.endswith("2q [1:1.000 2:1.500 4:2.000 8:2.500]"), text


def test_skips_unclean_rounds() -> None:
    stats = _stats()
    # No tree drafted yet, then a prefill round: each verify sets its width,
    # so only the round's state skips it.
    stats.verify_width(4)
    stats.accepted(2, 0)
    stats.open_round(2, extends=True, skip=False)
    stats.verify_width(4)
    stats.accepted(2, 0)
    stats.open_round(3, extends=False, skip=False)
    # The round's open consumed the width: a verify that set none books nothing.
    stats.accepted(3, 0)
    assert stats.summary() == ""
    # A batch change, then a mixed round.
    stats.verify_width(4)
    stats.accepted(2, 0)
    stats.accepted(3, 1)
    assert stats.summary() == ""
    # The tree's batch: 3 requests book under row 4.
    stats.path[:3, 0] = torch.arange(3, dtype=torch.int32) * 8
    stats.accepted(3, 0)
    assert stats.summary() == "bs4 w4 0r 3q [1:1.000 2:1.000 4:1.000]"


def test_rounds_book_under_the_row_their_batch_reads() -> None:
    sizes = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    booked = booked_batch_sizes(sizes, 130)
    # The largest cost data batch size not above it, whose table row it reads.
    rows = {1: 1, 3: 2, 13: 12, 15: 12, 16: 16, 23: 16, 80: 64}
    rows |= {81: 64, 96: 96, 97: 96, 128: 128, 129: 128}
    assert {bs: booked[bs] for bs in rows} == rows
    # None below the cost data.
    assert booked_batch_sizes((4, 8), 9) == [0, 0, 0, 0, 4, 4, 4, 4, 8, 8]


def test_a_calibrated_batch_builds_its_own_row(tmp_path, monkeypatch) -> None:
    # 15 requests, cost data at 12 and 16: the rounds build row 12, which
    # 15 requests read (row 16 starts at 16).
    _clock(monkeypatch, (0.02 * i for i in range(MIN_ROUNDS + 2)))
    stats = AcceptStats(8, booked_batch_sizes((12, 16), 16), 16, torch.device("cpu"))
    # Every request accepts slots 0, 2, 5 (flat indices b * 8 + slot).
    slots = torch.tensor([0, 2, 5, -1, -1, -1, -1, -1], dtype=torch.int32)
    path = torch.where(slots >= 0, slots + 8 * torch.arange(15)[:, None], -1)
    stats.open_round(15, extends=False, skip=False)
    stats.verify_width(8)
    for _ in range(MIN_ROUNDS):
        stats.open_round(15, extends=False, skip=False)
        stats.verify_width(8)
        stats.path[:15] = path
        stats.accepted(15, 0)
    stats.open_round(15, extends=False, skip=False)
    text = stats.summary()
    assert text == (
        f"bs12 w8 {MIN_ROUNDS}r 20.00ms {15 * MIN_ROUNDS}q "
        "[1:1.000 2:1.000 4:2.000 8:3.000]"
    )
    log = tmp_path / "acc_c15.log"
    log.write_text(f"x EAGLE-Harness accept curves: {text}\n")
    accept = parse_accept_logs([str(log)])
    assert accept[12][8]["al"] == {1: 1.0, 2: 1.0, 4: 2.0, 8: 3.0}
    target = IntervalCost(value=[9000.0, 9000.0], ratio=[1.0, 1.0], index=[0, 7])
    draft = IntervalCost(value=[100.0], ratio=[1.0], index=[0])
    cost = BatchCost(
        intervals=[(target, draft)], cache_length_step=1024, model_ratio=[90.0]
    )
    table, report = build_w_table({12: cost, 16: cost}, accept, verify_num=8)
    assert table.rows == ((12, (8, 8)),)
    assert report[12][0][8] == (3.0, 20.0, 1800.0)


def test_a_batch_booked_nowhere_books_nothing() -> None:
    stats = AcceptStats(8, [0, 0], 1, torch.device("cpu"))
    stats.open_round(1, extends=False, skip=False)
    stats.verify_width(8)
    stats.path[0, :2] = torch.tensor([0, 1], dtype=torch.int32)
    stats.accepted(1, 0)
    stats.open_round(1, extends=False, skip=False)
    assert stats.summary() == "" and stats._all_sums.numel() == 0


def test_w0_rounds_book_time_and_no_accepted_lengths() -> None:
    """A W=0 round's verify forwards the roots alone (one row per request,
    or the full window when the batch left W=0): its time is booked at that
    width, never accepted lengths, which would read every width's as 1."""
    roots = torch.tensor([[0] + [-1] * 7, [8] + [-1] * 7], dtype=torch.int32)
    for width in (1, 8):
        stats = _stats()
        stats.open_round(2, extends=False, skip=False)
        stats.verify_width(width)
        stats.open_round(2, extends=False, skip=True)
        stats.verify_width(width)
        stats.path[:2] = roots
        stats.accepted(2, 0)
        stats.open_round(2, extends=False, skip=False)
        text = stats.summary()
        assert text.startswith(f"bs2 w{width} 1r ") and text.endswith("ms"), text
        assert not stats._all_sums.any()


def _clocked(monkeypatch, opens: list[tuple[int, bool, float]]) -> AcceptStats:
    """Stats over rounds opened at ``(batch size, extends, ms since the last
    open)``, each verified at width 8."""
    times = []
    for _, _, ms in opens:
        times.append((times[-1] if times else 0.0) + ms / 1000)
    _clock(monkeypatch, times)
    stats = _stats()
    for bs, extends, _ in opens:
        stats.open_round(bs, extends=extends, skip=False)
        stats.verify_width(8)
    return stats


def test_the_round_after_a_batch_change_books_no_time(monkeypatch) -> None:
    """The host runs a forward ahead of the device: the first clean round
    after a prefill joined the batch also holds the device time of the
    join's verify, so it books nothing; nor does the round after a batch
    size change or the join itself."""
    steady = [(3, False, 10.0)] * 3
    join = [(1, True, 12.0), (3, False, 6.0), (3, False, 40.0)]
    stats = _clocked(monkeypatch, steady + join + steady)
    # The 10 ms rounds alone book (3 requests book under row 4): not the
    # first (nothing settled before it), the join, the round it joined nor
    # the 40 ms one holding the join's verify.
    assert stats.summary() == "bs4 w8 4r 10.00ms"
    shrink = [(3, False, 10.0)] * 3 + [(2, False, 30.0), (2, False, 30.0)]
    stats = _clocked(monkeypatch, shrink + [(2, False, 10.0)] * 2)
    assert stats.summary() == "bs2 w8 2r 10.00ms | bs4 w8 1r 10.00ms"


def test_the_round_after_a_width_change_books_no_time(monkeypatch) -> None:
    """A round's time holds the verify before it: a round verified at
    another width than the round before it books nothing."""
    _clock(monkeypatch, (0.01 * i for i in range(6)))
    stats = _stats()
    for width in (8, 8, 8, 1, 1, 1):
        stats.open_round(2, extends=False, skip=False)
        stats.verify_width(width)
    # The first round has no clean round before it; of the rest, all but the
    # first width 1 round book.
    assert stats.summary() == "bs2 w1 1r 10.00ms | bs2 w8 2r 10.00ms"


def test_an_interrupted_round_books_no_time(monkeypatch) -> None:
    """A forward that opens no round (a prefill-only forward of mid-chunk
    extends) or a host sync logging the stats inside a round: neither the
    round nor the next books its time; the accepted lengths still book."""
    _clock(monkeypatch, (0.01 * i for i in range(7)))
    stats = _stats()
    stats.path[:2] = torch.tensor([[0] + [-1] * 7, [8] + [-1] * 7], dtype=torch.int32)
    for i in range(7):
        stats.accepted(2, 0)
        stats.open_round(2, extends=False, skip=False)
        stats.verify_width(8)
        if i == 2:
            stats.interrupt()
    # Opens 0-6: the round opened at 2 is interrupted, the one at 3 unsettled.
    text = stats.summary()
    assert text.startswith("bs2 w8 3r 10.00ms 12q "), text
