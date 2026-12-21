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


"""EAGLE-Harness offline verify width table builder: acceptance log
parsing, the per (batch size, context bucket) widths, compaction and the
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


def _cost(ms_per_width: list[dict[int, float]], step: int = 1024) -> BatchCost:
    """Cost data with one interval per ``ms_per_width`` entry (its target
    verify ms per width)."""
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
    )


def _curves(bs: int, width: int, rounds: int, ms: float, al: dict[int, float]) -> str:
    points = " ".join(f"{w}:{a:.3f}/{a:.1f}" for w, a in al.items())
    return f"bs{bs} w{width} {rounds}r {ms:.2f}ms {bs * rounds}q [{points}]"


_AL = {1: 1.0, 2: 1.7, 4: 2.6, 8: 3.6, 16: 4.0}


def test_parse_accept_logs_reads_each_logs_last_line(tmp_path) -> None:
    a, b = tmp_path / "a.log", tmp_path / "b.log"
    a.write_text(
        "x EAGLE-Harness accept curves: " + _curves(16, 16, 10, 99.0, _AL) + "\n"
        "noise\n"
        "x EAGLE-Harness accept curves: "
        + _curves(16, 16, 100, 30.0, _AL)
        + " | "
        + _curves(16, 8, 50, 24.0, {1: 1.0, 8: 3.5})
        + "\n"
    )
    b.write_text(
        "x EAGLE-Harness accept curves: "
        + _curves(16, 16, 300, 34.0, {1: 1.0, 8: 4.0})
        + " | bs1 w16 5r\n"
    )
    accept = parse_accept_logs([str(a), str(b)])
    e = accept[16][16]
    assert e["rounds"] == 400 and e["requests"] == 16 * 400
    assert e["ms"] == pytest.approx((100 * 30.0 + 300 * 34.0) / 400)
    # Requests-weighted: 100 rounds at 3.6, 300 at 4.0.
    assert e["al"][8] == pytest.approx(3.9)
    assert accept[16][8]["al"] == {1: 1.0, 8: 3.5}
    assert accept[1][16] == {"rounds": 5, "ms": 0.0, "requests": 0, "al": {}}
    empty = tmp_path / "empty.log"
    empty.write_text("nothing\n")
    assert parse_accept_logs([str(empty)]) == {}


def test_build_takes_the_most_tokens_per_round_time() -> None:
    # Widths 1, 4, 8, 16; a second interval 2 ms dearer at 16 only.
    flat = {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}
    data = {
        4: _cost([{1: 10.0, 4: 10.0, 8: 10.5, 16: 11.0}]),
        16: _cost([flat, {**flat, 16: 30.0}], step=1024),
    }
    accept = {
        # bs4: w16 well measured, cheap: 4.0 / 20 ms beats 3.6 / 19.5 ms.
        4: {16: {"rounds": 100, "ms": 20.0, "requests": 400, "al": _AL}},
        # bs16 at width 16: 4.0 / 30 ms vs 3.6 / (30 - 5) ms at width 8
        # (from width 16's time); a curve without enough rounds still counts.
        16: {
            16: {"rounds": 100, "ms": 30.0, "requests": 1600, "al": _AL},
            8: {"rounds": 5, "ms": 1.0, "requests": 80, "al": {8: 3.0}},
        },
        # No cost data: no row.
        32: {16: {"rounds": 100, "ms": 30.0, "requests": 3200, "al": _AL}},
    }
    table, report = build_w_table(data, accept, verify_num=16, step=1024)
    # The cost data tells 2 buckets apart: [0, 1k), [1k, 2k); begin_round
    # puts both middles (512, 1536) in interval 0.
    assert table.rows == ((4, (16, 16)), (16, (8, 8)))
    # The drafting round times it priced, per measured width and bucket.
    assert table.draft_ms == (
        (4, ((4, (19.0, 19.0)), (8, (19.5, 19.5)), (16, (20.0, 20.0)))),
        (16, ((4, (22.0, 22.0)), (8, (25.0, 25.0)), (16, (30.0, 30.0)))),
    )
    assert offline_w.draft_round_ms(data, accept, verify_num=16) == table.draft_ms
    assert table.w0_ms == ()
    assert set(report[16][0]) == {4, 8, 16}
    a, ms, tps = report[16][0][8]
    assert (a, ms) == (3.6, 25.0) and tps == pytest.approx(1000 * 3.6 * 16 / 25.0, 0.01)
    # Buckets past the cost data: middles 2560, 3584 read interval 1, where
    # width 16 is 7 ms dearer.
    table, _ = build_w_table(data, accept, verify_num=16, step=1024, max_context=4096)
    assert table.rows[1] == (16, (8, 8, 8, 8))
    # A narrower window: no wider candidates.
    table, _ = build_w_table(data, accept, verify_num=8, step=1024)
    assert table.rows == ((4, (8, 8)), (16, (8, 8)))
    assert table.draft_widths(16) == (4, 8)
    # Its own well-measured time at a width beats the reference's.
    accept[16][8]["rounds"] = 100
    accept[16][8]["ms"] = 40.0
    table, _ = build_w_table(data, accept, verify_num=16, step=1024)
    assert table.rows[1] == (16, (16, 16))
    assert table.draft_ms[1][1][1] == (8, (40.0, 40.0))


def test_build_scores_w0_and_makes_each_bucket_w0_from_its_first_win() -> None:
    # Root verify (width 1) 5 ms, 1 ms dearer in the second interval.
    costs = [{1: 5.0, 8: 10.0, 16: 12.0}, {1: 6.0, 8: 11.0, 16: 14.0}]
    data = {bs: _cost(costs) for bs in (8, 64, 96, 128)}
    al = {1: 1.0, 8: 3.0, 16: 3.1}

    def logs(bs: int, w0_ms: float | None) -> dict:
        e = {8: {"rounds": 100, "ms": 30.0, "requests": 100 * bs, "al": al}}
        if w0_ms is not None:
            # W=0 rounds: time at width 1, no curve.
            e[1] = {"rounds": 100, "ms": w0_ms, "requests": 0, "al": {}}
        return e

    # Buckets 0, 1 read interval 0, buckets 2, 3 interval 1. Width 8 wins
    # the drafting widths: 3.0 / 30 ms (31 ms in interval 1), so W=0 wins
    # below 10 ms (below 31 / 3 ms with its root verify 1 ms dearer).
    accept = {
        8: logs(8, 9.5),
        64: logs(64, 8.5),
        96: logs(96, 9.4),
        128: logs(128, 8.0),
    }
    kw = {"verify_num": 16, "max_context": 4096}
    table, report = build_w_table(data, accept, **kw)
    # Every row wins interval 0: buckets 0 and 1 are W=0 from 8. bs8 loses
    # interval 1 (10.5 ms), bs64 wins it, but bs96 does not (10.4 ms):
    # buckets 2 and 3 are W=0 from 128.
    short = (0, 0, 8, 8)
    assert table.rows == ((8, short), (64, short), (96, short), (128, (0,) * 4))
    # Each row's W=0 round times per bucket (alcost policies).
    assert table.w0_ms == (
        (8, (9.5, 9.5, 10.5, 10.5)),
        (64, (8.5, 8.5, 9.5, 9.5)),
        (96, (9.4, 9.4, 10.4, 10.4)),
        (128, (8.0, 8.0, 9.0, 9.0)),
    )
    assert offline_w.w0_round_ms(data, accept, max_context=4096) == table.w0_ms
    assert table.w0_from == 8 and table.w0(96, 2047) and not table.w0(96, 2048)
    assert report[128][2][0] == (1.0, 9.0, round(1000 * 128 / 9.0, 1))
    accept[96] = logs(96, 8.9)
    table, _ = build_w_table(data, accept, **kw)
    assert compact_w_table(table, 16) == WTable(
        step=1024,
        rows=((8, (0, 0, 8)), (64, (0,))),
        w0_ms=table.w0_ms,
        draft_ms=table.draft_ms,
    )
    # Without W=0 logs (or too few rounds) no entry is W=0.
    accept[128][1]["rounds"] = 5
    table, _ = build_w_table(data, accept, **kw)
    assert table.w0_from == 0 and [bs for bs, _ in table.w0_ms] == [8, 64, 96]
    for bs in accept:
        accept[bs].pop(1, None)
    assert build_w_table(data, accept, **kw)[0].w0_from == 0


def test_parse_accept_logs_reads_w0_rounds(tmp_path) -> None:
    log = tmp_path / "w0.log"
    log.write_text("x EAGLE-Harness accept curves: bs96 w1 300r 25.00ms\n")
    assert parse_accept_logs([str(log)]) == {
        96: {1: {"rounds": 300, "ms": 25.0, "requests": 0, "al": {}}}
    }


def test_build_needs_a_well_measured_curve() -> None:
    data = {4: _cost([{1: 10.0, 8: 11.0}])}
    accept = {4: {8: {"rounds": 5, "ms": 20.0, "requests": 20, "al": _AL}}}
    with pytest.raises(ValueError):
        build_w_table(data, accept, verify_num=8)
    assert build_w_table(data, accept, verify_num=8, min_rounds=5)[0].rows == (
        (4, (8,)),
    )


def test_compact_drops_what_reads_the_same() -> None:
    table = WTable(
        step=1024,
        rows=(
            (1, (16, 16)),
            (2, (16, 16)),
            (8, (32, 32)),  # past the window: 16
            (16, (8, 16, 16)),
            (24, (8, 16)),
            (32, (8, 8, 8)),
        ),
    )
    compact = compact_w_table(table, 16)
    assert compact == WTable(step=1024, rows=((16, (8, 16)), (32, (8,))))
    for bs in (1, 8, 16, 23, 24, 31, 32, 256):
        for cached in (0, 1023, 1024, 3000, 100_000):
            assert compact.cap(bs, cached, 16) == table.cap(bs, cached, 16)
    uncapped = compact_w_table(WTable(step=512, rows=((4, (16,)),)), 16)
    assert uncapped == WTable(step=512, rows=((4, (16,)),))


def test_build_cli_writes_the_run_dirs_table(tmp_path, monkeypatch, capsys) -> None:
    flat = {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}
    data = {1: _cost([{1: 9.0, 8: 9.0, 16: 9.5}]), 16: _cost([flat])}
    loaded = []

    def load(path):
        loaded.append(path)
        return data

    monkeypatch.setattr(offline_w, "load_cost_data", load)
    log = tmp_path / "acc_c16.log"
    log.write_text(
        "x EAGLE-Harness accept curves: "
        + _curves(1, 16, 100, 12.0, _AL)
        + " | "
        + _curves(16, 16, 100, 30.0, _AL)
        + "\n"
    )
    run = tmp_path / "run"
    run.mkdir()
    offline_w.main(["build", "--run-dir", str(run), "--accept-log", str(log)])
    assert loaded == [os.path.join(str(run), "cost")]
    written = json.loads((run / run_dir_w_table(16)).read_text())
    assert written["step"] == 1024 and written["caps"] == {"16": [8]}
    assert written["window"] == 16
    assert written["meta"]["accept_logs"] == ["acc_c16.log"]
    assert written["meta"]["verify_num"] == 16
    # The served table reads the same file.
    assert written["draft_ms"] == {
        "1": {"8": [11.5], "16": [12.0]},
        "16": {"4": [22.0], "8": [25.0], "16": [30.0]},
    }
    table = parse_w_table(str(run / run_dir_w_table(16)))
    assert table.rows == ((16, (8,)),) and table.window == 16
    for name in ("W_TABLE", "ACCEPT_STATS"):
        monkeypatch.delenv(f"TOKENSPEED_EAGLE_HARNESS_{name}", raising=False)
    assert resolve_verify_caps((), 16, "", str(run)) == VerifyCaps(table, "run_dir")
    assert "bs16" in capsys.readouterr().out
    # -: stdout only.
    (run / run_dir_w_table(16)).unlink()
    offline_w.main(
        ["build", "--run-dir", str(run), "--accept-log", str(log), "--out", "-"]
    )
    assert not (run / run_dir_w_table(16)).exists()
    assert '"caps": {"16": [8]}' in capsys.readouterr().out


def test_roundms_cli_adds_the_round_times_to_a_table(
    tmp_path, monkeypatch, capsys
) -> None:
    flat = {1: 15.0, 4: 15.0, 8: 18.0, 16: 23.0}
    data = {16: _cost([flat, {**flat, 1: 17.0}], step=1024)}
    monkeypatch.setattr(offline_w, "load_cost_data", lambda path: data)
    w0_log, draft_log = tmp_path / "w0_c16.log", tmp_path / "acc_c16.log"
    w0_log.write_text("x EAGLE-Harness accept curves: bs16 w1 300r 25.00ms\n")
    draft_log.write_text(
        "x EAGLE-Harness accept curves: " + _curves(16, 16, 300, 40.0, _AL) + "\n"
    )
    run, out = tmp_path / "run", tmp_path / "t.json"
    run.mkdir()
    base = '{"step": 1024, "caps": {"24": [8], "96": [0, 0, 0, 8]}}'
    logs = ["--accept-log", str(w0_log), str(draft_log)]
    args = ["roundms", "--run-dir", str(run), *logs, "--table", base]
    offline_w.main(args + ["--out", str(out)])
    written = json.loads(out.read_text())
    # Bucket 1's middle reads interval 0, past it interval 1 (the root 2 ms
    # dearer); drafting rounds from width 16's 40 ms.
    assert written["w0_ms"] == {"16": [25.0, 25.0]}
    assert written["draft_ms"] == {
        "16": {"4": [32.0, 32.0], "8": [35.0, 35.0], "16": [40.0, 40.0]}
    }
    assert written["caps"] == {"24": [8], "96": [0, 0, 0, 8]}
    assert written["meta"]["accept_logs"] == ["w0_c16.log", "acc_c16.log"]
    table = parse_w_table(str(out))
    assert table.w0_from == 96 and table.w0_round_ms(16, 0) == 25.0
    assert table.draft_round_ms(16, 5, 0) == 35.0
    offline_w.main(args + ["--max-context", "4096"])
    assert '"w0_ms": {"16": [25.0, 25.0, 27.0, 27.0]}' in capsys.readouterr().out
    offline_w.main(args + ["--verify-num", "8"])
    assert '"draft_ms": {"16": {"4": [32.0, 32.0], "8": [35.0, 35.0]}}' in (
        capsys.readouterr().out
    )
    # Too few rounds, or no drafting logs: nothing to price with.
    with pytest.raises(ValueError):
        offline_w.main(args + ["--min-rounds", "301"])
    with pytest.raises(ValueError):
        offline_w.main(["roundms", "--run-dir", str(run), *logs[:2], "--table", base])
