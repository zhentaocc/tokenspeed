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

"""EAGLE-Harness offline verify width table build: acceptance log parsing,
where W=0 rounds win per (batch size, context bucket), compaction and the
build CLI (host only)."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness import (  # noqa: E402
    offline_w,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (  # noqa: E402
    BatchCost,
    IntervalCost,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.offline_w import (  # noqa: E402
    build_w_table,
    compact_w_table,
    parse_accept_logs,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (  # noqa: E402
    VerifyCaps,
    WTable,
    parse_w_table,
    resolve_verify_caps,
    run_dir_w_table,
)


def _cost(
    ms_per_width: list[dict[int, float]],
    step: int = 1024,
    root_decode: list[float] | None = None,
) -> BatchCost:
    """Cost data with one interval per ``ms_per_width`` entry (its target
    verify ms per width) and, if given, its one-row ``root_decode`` (us)."""
    intervals = []
    for ms in ms_per_width:
        widths = sorted(ms)
        target = IntervalCost(
            value=[1000 * ms[w] for w in widths],
            ratio=[ms[w] / ms[widths[0]] for w in widths],
            index=[w - 1 for w in widths],
        )
        intervals.append((target, IntervalCost(value=[100.0], ratio=[1.0], index=[0])))
    return BatchCost(
        intervals=intervals,
        cache_length_step=step,
        model_ratio=[1.0] * len(intervals),
        root_decode=root_decode,
    )


def _curves(bs: int, width: int, rounds: int, ms: float, al: dict[int, float]) -> str:
    """An accept curves item as AcceptStats.summary logs it."""
    points = " ".join(f"{w}:{a:.3f}" for w, a in al.items())
    return f"bs{bs} w{width} {rounds}r {ms:.2f}ms {bs * rounds}q [{points}]"


_AL = {1: 1.0, 2: 1.7, 4: 2.6, 8: 3.6, 16: 4.0}
# Two cost intervals: the full window (16) 2 ms dearer from 2k tokens, the
# width-1 verify 1 ms.
_COSTS = [{1: 5.0, 8: 10.0, 16: 12.0}, {1: 6.0, 8: 11.0, 16: 14.0}]


def _logs(bs: int, w0_ms: float | None, w0_rounds: int = 100) -> dict:
    """A batch's logs: drafting rounds at the full window (16) of 30 ms
    accepting 3.0, and W=0 rounds of ``w0_ms`` (logged at width 1, no
    curve)."""
    al = {1: 1.0, 8: 2.9, 16: 3.0}
    logs = {16: {"rounds": 100, "ms": 30.0, "requests": 100 * bs, "al": al}}
    if w0_ms is not None:
        logs[1] = {"rounds": w0_rounds, "ms": w0_ms, "requests": 0, "al": {}}
    return logs


def test_parse_accept_logs_reads_each_logs_last_line(tmp_path) -> None:
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text(
        "x EAGLE-Harness accept curves: " + _curves(16, 16, 10, 99.0, _AL) + "\n"
        "noise\n"
        "x EAGLE-Harness accept curves: "
        + _curves(16, 16, 100, 30.0, _AL)
        + " | bs16 w1 50r 9.00ms\n"
    )
    b.write_text(
        "x EAGLE-Harness accept curves: "
        + _curves(16, 16, 300, 34.0, {1: 1.0, 16: 4.4})
        + " | bs1 w16 5r\n"
    )
    accept = parse_accept_logs([str(a), str(b)])
    e = accept[16][16]
    assert e["rounds"] == 400 and e["requests"] == 16 * 400
    assert e["ms"] == pytest.approx((100 * 30.0 + 300 * 34.0) / 400)
    # Requests-weighted: 100 rounds at 4.0, 300 at 4.4.
    assert e["al"][16] == pytest.approx(4.3)
    # W=0 rounds: time alone.
    assert accept[16][1] == {"rounds": 50, "ms": 9.0, "requests": 0, "al": {}}
    assert accept[1][16] == {"rounds": 5, "ms": 0.0, "requests": 0, "al": {}}
    empty = tmp_path / "empty.log"
    empty.write_text("nothing\n")
    assert parse_accept_logs([str(empty)]) == {}


def test_build_makes_each_bucket_w0_from_its_first_win() -> None:
    data = {bs: _cost(_COSTS) for bs in (8, 64, 96, 128)}
    # Buckets 0, 1 read interval 0, buckets 2-4 interval 1. Drafting scores
    # 3.0 per 30 ms (32 ms in interval 1), so W=0 wins below 10 ms (below
    # 32 / 3 ms with its root verify 1 ms dearer).
    accept = {
        8: _logs(8, 9.9),
        64: _logs(64, 8.5),
        96: _logs(96, 9.8),
        128: _logs(128, 8.0),
    }
    kw = {"verify_num": 16, "max_context": 4096}
    table, report = build_w_table(data, accept, **kw)
    # Every row wins interval 0: buckets 0 and 1 are W=0 from 8. bs8 loses
    # interval 1 (10.9 ms), bs64 wins it, but bs96 does not (10.8 ms):
    # buckets 2-4 are W=0 from 128.
    short = (0, 0, 16, 16, 16)
    assert table.rows == ((8, short), (64, short), (96, short), (128, (0,) * 5))
    assert table.w0_from == 8 and table.w0(96, 2047) and not table.w0(96, 2048)
    assert report[128][2][0] == (1.0, 9.0, round(1000 * 128 / 9.0, 1))
    assert report[128][2][16] == (3.0, 32.0, 12000.0)
    assert report[128][0][16] == (3.0, 30.0, 12800.0)
    accept[96] = _logs(96, 9.5)
    table, _ = build_w_table(data, accept, **kw)
    assert compact_w_table(table, 16) == WTable(
        step=1024, rows=((8, (0, 0, 16)), (64, (0,)))
    )
    # Without W=0 logs (or too few rounds) at the largest batch size, no
    # entry is W=0.
    accept[128] = _logs(128, 8.0, w0_rounds=5)
    assert build_w_table(data, accept, **kw)[0].w0_from == 0
    accept[128] = _logs(128, None)
    assert build_w_table(data, accept, **kw)[0].w0_from == 0
    # A batch size without cost data has no row.
    accept[256] = _logs(256, 50.0)
    table, _ = build_w_table(data, accept, **kw)
    assert [bs for bs, _ in table.rows] == [8, 64, 96, 128]


def test_build_prices_w0_context_from_the_one_row_root_decode() -> None:
    accept = {bs: _logs(bs, ms) for bs, ms in ((8, 9.5), (64, 8.5), (96, 9.8))}
    kw = {"verify_num": 16, "max_context": 4096}
    # Priced on width 1, bs96's W=0 round costs 10.8 ms in interval 1 and
    # loses it to drafting (10.67 ms per accepted token): buckets 2-4 draft.
    data = {bs: _cost(_COSTS) for bs in accept}
    table, report = build_w_table(data, accept, **kw)
    assert table.rows[-1] == (96, (0, 0, 16, 16, 16))
    assert report[96][2][0] == (1.0, 10.8, round(1000 * 96 / 10.8, 1))
    # Priced on the root decode (0.2 ms dearer), it costs 10 ms and wins
    # every bucket.
    data = {bs: _cost(_COSTS, root_decode=[2000.0, 2200.0]) for bs in accept}
    table, report = build_w_table(data, accept, **kw)
    assert table.rows[-1] == (96, (0,) * 5)
    assert report[96][2][0] == (1.0, 10.0, 9600.0)
    assert report[96][0][0] == (1.0, 9.8, round(1000 * 96 / 9.8, 1))


def test_build_needs_a_well_measured_drafting_round() -> None:
    data = {4: _cost([{1: 10.0, 16: 11.0}])}
    accept = {4: {16: {"rounds": 5, "ms": 20.0, "requests": 20, "al": _AL}}}
    with pytest.raises(ValueError):
        build_w_table(data, accept, verify_num=16)
    # W=0 rounds alone score nothing.
    with pytest.raises(ValueError):
        build_w_table(data, {4: {1: _logs(4, 5.0)[1]}}, verify_num=16)
    # One interval of 1k: buckets [0, 1k) and [1k, ...).
    table, _ = build_w_table(data, accept, verify_num=16, min_rounds=5)
    assert table.rows == ((4, (16, 16)),)


def test_compact_drops_what_reads_the_same() -> None:
    table = WTable(
        step=1024,
        rows=(
            (1, (16, 16)),
            (2, (16, 16)),
            (16, (0, 16, 16)),
            (24, (0, 16)),
            (32, (0, 0, 0)),
        ),
    )
    compact = compact_w_table(table, 16)
    assert compact == WTable(step=1024, rows=((16, (0, 16)), (32, (0,))))
    for bs in (1, 8, 16, 23, 24, 31, 32, 256):
        for cached in (0, 1023, 1024, 3000, 100_000):
            assert compact.w0(bs, cached) == table.w0(bs, cached)
    drafting = WTable(step=512, rows=((4, (16,)), (8, (16, 16))))
    assert compact_w_table(drafting, 16) == WTable(step=512, rows=((4, (16,)),))


def test_build_cli_writes_the_run_dirs_table(tmp_path, monkeypatch, capsys) -> None:
    data = {bs: _cost(_COSTS) for bs in (16, 128)}
    data[128] = _cost(_COSTS, root_decode=[2000.0, 2200.0])
    loaded = []

    def load(path):
        loaded.append(path)
        return data

    monkeypatch.setattr(offline_w, "load_cost_data", load)
    drafting, w0 = tmp_path / "acc_a.log", tmp_path / "acc_b.log"
    drafting.write_text(
        "x EAGLE-Harness accept curves: "
        + " | ".join(_curves(bs, 16, 100, 30.0, _AL) for bs in data)
        + "\n"
    )
    # Served with every round W=0: 16 requests' rounds lose (12 ms against
    # 4.0 per 30 ms), 128's win.
    w0.write_text(
        "x EAGLE-Harness accept curves: bs16 w1 100r 12.00ms | bs128 w1 100r 7.00ms\n"
    )
    run = tmp_path / "run"
    run.mkdir()
    logs = ["--accept-log", str(drafting), str(w0)]
    offline_w.main(["build", "--run-dir", str(run), *logs])
    assert loaded == [os.path.join(str(run), "cost")]
    written = json.loads((run / run_dir_w_table(16)).read_text())
    assert written["step"] == 1024 and written["caps"] == {"128": [0]}
    assert written["window"] == 16 and "capture_size" not in written
    assert written["meta"]["accept_logs"] == ["acc_a.log", "acc_b.log"]
    assert written["meta"]["verify_num"] == 16
    # No timed root decode at 16: W=0's context cost comes from width 1.
    assert written["meta"]["width1_root_batch_sizes"] == [16]
    printed = capsys.readouterr().out
    assert "width-1 verify at batch sizes [16]" in printed
    assert "bs128: ctx>=0: w16=4.0/30.0ms" in printed
    # The served table reads the same file.
    table = parse_w_table(str(run / run_dir_w_table(16)))
    assert table == WTable(step=1024, rows=((128, (0,)),), window=16)
    for name in ("W_TABLE", "ACCEPT_STATS"):
        monkeypatch.delenv(f"TOKENSPEED_EAGLE_HARNESS_{name}", raising=False)
    assert resolve_verify_caps((), 16, "", str(run)) == VerifyCaps(table, "run_dir")
    # The capture size the logs were served at, recorded.
    offline_w.main(["build", "--run-dir", str(run), *logs, "--capture-size", "256"])
    table = parse_w_table(str(run / run_dir_w_table(16)))
    assert table == WTable(step=1024, rows=((128, (0,)),), window=16, capture_size=256)
    # A table a server would refuse is not written.
    with pytest.raises(SystemExit):
        offline_w.main(["build", "--run-dir", str(run), *logs, "--capture-size", "0"])
    assert parse_w_table(str(run / run_dir_w_table(16))) == table
    # -: stdout only.
    (run / run_dir_w_table(16)).unlink()
    offline_w.main(["build", "--run-dir", str(run), *logs, "--out", "-"])
    assert not (run / run_dir_w_table(16)).exists()
    assert '"caps": {"128": [0]}' in capsys.readouterr().out
    # Without W=0 logs every round drafts: one uncapped row.
    offline_w.main(["build", "--run-dir", str(run), "--accept-log", str(drafting)])
    written = json.loads((run / run_dir_w_table(16)).read_text())
    assert written["caps"] == {"16": [16]}
