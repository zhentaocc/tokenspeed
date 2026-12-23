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

"""EAGLE-Harness verify width tables: parsing, where W=0 rounds run, the
shipped and run directory tables, the environment's override and the
calibration's none (host only)."""

import os
import sys
from types import SimpleNamespace

import pytest

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=2, suite="runtime-1gpu")

import tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps as verify_caps
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (
    MEASURED_W_TABLES,
    VerifyCaps,
    WTable,
    gpu_arch,
    parse_w_table,
    resolve_verify_caps,
    run_dir_w_table,
    target_key,
)

QWEN = ("qwen3_5_text", 5120, 64)
_TABLE = '{"step": 1024, "caps": {"16": [8, 0], "4": [16, 4]}}'


@pytest.fixture(autouse=True)
def _no_env(monkeypatch) -> None:
    for name in ("W_TABLE", "ACCEPT_STATS"):
        monkeypatch.delenv(f"TOKENSPEED_EAGLE_HARNESS_{name}", raising=False)


def test_w_table_parses_inline_and_file(tmp_path) -> None:
    assert parse_w_table("") is None
    assert parse_w_table("  ") is None
    assert parse_w_table(_TABLE) == WTable(step=1024, rows=((4, (16, 4)), (16, (8, 0))))
    path = tmp_path / "w.json"
    path.write_text(
        '{"step": 512, "caps": {"4": [0]}, "window": 16, "capture_size": 80,'
        ' "meta": {"by": "test"}}'
    )
    assert parse_w_table(str(path)) == WTable(
        step=512, rows=((4, (0,)),), window=16, capture_size=80
    )
    with pytest.raises(OSError):
        parse_w_table(str(tmp_path / "missing.json"))
    path.write_text("[]")
    with pytest.raises(ValueError):
        parse_w_table(str(path))


@pytest.mark.parametrize(
    "bad",
    [
        "{",  # not JSON
        '{"step": 64, "caps": [[1, 8]]}',
        '{"caps": {"1": [8]}}',  # no step
        '{"step": 0, "caps": {"1": [8]}}',
        '{"step": 1.5, "caps": {"1": [8]}}',
        '{"step": true, "caps": {"1": [8]}}',
        '{"step": 64, "caps": {}}',
        '{"step": 64, "caps": {"0": [8]}}',
        '{"step": 64, "caps": {"x": [8]}}',
        '{"step": 64, "caps": {"1": []}}',
        '{"step": 64, "caps": {"1": [-1]}}',
        '{"step": 64, "caps": {"1": [true]}}',
        '{"step": 64, "caps": {"1": 8}}',
        '{"step": 64, "caps": {"1": [8]}, "stpe": 1}',  # an unknown key
        '{"step": 64, "caps": {"1": [8]}, "window": 0}',
        '{"step": 64, "caps": {"1": [8]}, "capture_size": 0}',
        '{"step": 64, "caps": {"1": [8]}, "capture_size": "80"}',
    ],
)
def test_w_table_rejects_malformed(bad) -> None:
    with pytest.raises(ValueError):
        parse_w_table(bad)


def test_w_table_w0_entries_per_batch_size_and_context() -> None:
    # A bs-only W=0 row (``[0]``: W=0 at every context).
    every = parse_w_table('{"step": 1024, "caps": {"4": [16, 8], "96": [0]}}')
    assert every.w0_from == 96
    assert every.w0(96, 0) and every.w0(500, 100_000)
    assert not every.w0(95, 0) and not every.w0(4, 0) and not every.w0(3, 0)
    assert parse_w_table('{"step": 64, "caps": {"1": [8]}}').w0_from == 0
    # W=0 at short contexts alone: drafting from 3072 tokens.
    table = parse_w_table('{"step": 1024, "caps": {"24": [8], "96": [0, 0, 0, 8]}}')
    assert table.w0_from == 96
    assert table.w0(96, 0) and table.w0(256, 3071)
    assert not table.w0(256, 3072) and not table.w0(256, 100_000)
    assert not table.w0(95, 0) and not table.w0(8, 0)
    # A later row's drafting entry ends an earlier row's W=0.
    mixed = parse_w_table('{"step": 1024, "caps": {"4": [0, 16], "8": [8, 0]}}')
    assert mixed.w0_from == 4 and mixed.w0(4, 0) and not mixed.w0(4, 1024)
    assert not mixed.w0(8, 0) and mixed.w0(8, 5000)


def test_w_table_w0_rows_a_batch_range_reads() -> None:
    # Row 2 serves 2 and 3, row 4 serves 4 to 15, row 16 every batch above.
    table = parse_w_table('{"step": 1024, "caps": {"2": [0], "4": [8], "16": [8, 0]}}')
    assert not table.w0_between(1, 1)
    assert table.w0_between(1, 2) and table.w0_between(3, 4)
    assert not table.w0_between(4, 15)
    assert table.w0_between(15, 16) and table.w0_between(500, 1000)
    assert not parse_w_table('{"step": 64, "caps": {"1": [8]}}').w0_between(1, 99)


def test_measured_h16_table() -> None:
    table = MEASURED_W_TABLES[(*QWEN, 16, "gfx950")]
    assert table.window == 16 and table.capture_size == 256
    # W=0 from 192 requests below 2k tokens of context.
    assert table.w0_from == 192
    assert table.w0(192, 2 * 1024 - 1) and table.w0(256, 0)
    assert not table.w0(128, 0) and not table.w0(191, 0)
    assert not table.w0(192, 2 * 1024) and not table.w0(256, 64 * 1024)
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps(table, "measured")


def test_measured_h32_table() -> None:
    table = MEASURED_W_TABLES[(*QWEN, 32, "gfx950")]
    assert table.window == 32 and table.capture_size == 80
    # W=0 from 192 requests below 7k tokens of context.
    assert table.w0_from == 192
    assert table.w0(192, 7 * 1024 - 1) and table.w0(256, 0)
    assert not table.w0(191, 0) and not table.w0(192, 7 * 1024)
    assert resolve_verify_caps(QWEN, 32, "gfx950") == VerifyCaps(table, "measured")


def test_run_dir_table_overrides_the_measured(tmp_path) -> None:
    run = str(tmp_path)
    assert resolve_verify_caps(QWEN, 16, "gfx950", run).source == "measured"
    (tmp_path / run_dir_w_table(16)).write_text(_TABLE)
    want = VerifyCaps(parse_w_table(_TABLE), "run_dir")
    assert resolve_verify_caps(QWEN, 16, "gfx950", run) == want
    # Any target, measured or not.
    assert resolve_verify_caps(("llama", 1, 1), 16, "", run) == want
    # Another verify window reads its own file (none here).
    assert resolve_verify_caps(QWEN, 8, "gfx950", run) == VerifyCaps(None, "none")
    (tmp_path / run_dir_w_table(16)).write_text('{"step": 0}')
    with pytest.raises(ValueError):
        resolve_verify_caps(QWEN, 16, "gfx950", run)


def test_a_table_of_another_window_runs_with_a_warning(tmp_path, monkeypatch) -> None:
    warnings = []
    monkeypatch.setattr(verify_caps.logger, "warning", warnings.append)
    h32 = '{"step": 1024, "caps": {"192": [0]}, "window": 32}'
    (tmp_path / run_dir_w_table(16)).write_text(h32)
    caps = resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path))
    assert caps == VerifyCaps(parse_w_table(h32), "run_dir")
    assert len(warnings) == 1 and "verify window 32" in warnings[0]
    # Its own window's table, or a window-free one: no warning.
    (tmp_path / run_dir_w_table(32)).write_text(h32)
    resolve_verify_caps(QWEN, 32, "gfx950", str(tmp_path))
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", _TABLE)
    resolve_verify_caps(QWEN, 16, "gfx950")
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "target, window, arch",
    [
        (("llama", 4096, 32), 16, "gfx950"),
        (QWEN, 8, "gfx950"),  # another verify window
        (QWEN, 16, "gfx942"),  # another GPU
        ((), 16, "gfx950"),  # unknown target
    ],
)
def test_unmeasured_target_runs_no_table(target, window, arch) -> None:
    assert resolve_verify_caps(target, window, arch) == VerifyCaps(None, "none")


def test_environment_table(monkeypatch, tmp_path) -> None:
    (tmp_path / run_dir_w_table(16)).write_text('{"step": 64, "caps": {"1": [4]}}')
    table = parse_w_table(_TABLE)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", _TABLE)
    # The environment's table beats the run directory's and the measured one.
    want = VerifyCaps(table, "env")
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == want
    # A table file's path.
    path = tmp_path / "other.json"
    path.write_text(_TABLE)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", str(path))
    assert resolve_verify_caps(("llama", 1, 1), 16, "") == want
    # Empty: no table, not even the run directory's or the measured one.
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", "")
    want = VerifyCaps(None, "env")
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == want
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", "{bad")
    with pytest.raises(ValueError):
        resolve_verify_caps(QWEN, 16, "gfx950")


def test_accept_stats_calibrates_without_a_table(monkeypatch, tmp_path) -> None:
    (tmp_path / run_dir_w_table(16)).write_text(_TABLE)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS", "1")
    # Neither the run directory's table nor the measured one.
    want = VerifyCaps(None, "accept_stats")
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == want
    # The environment's table still runs (every round W=0 times W=0 rounds).
    monkeypatch.setenv(
        "TOKENSPEED_EAGLE_HARNESS_W_TABLE", '{"step": 1024, "caps": {"1": [0]}}'
    )
    caps = resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path))
    assert caps.source == "env" and caps.w_table.w0_from == 1


def test_w_table_json_round_trips() -> None:
    for text in (
        _TABLE,
        '{"step": 512, "caps": {"4": [0]}, "window": 16, "capture_size": 80}',
    ):
        table = parse_w_table(text)
        assert WTable.from_json(table.to_json()) == table
    assert parse_w_table(_TABLE).to_json() == {
        "step": 1024,
        "caps": {"4": [16, 4], "16": [8, 0]},
    }


def test_target_key_and_arch() -> None:
    config = SimpleNamespace(
        model_type="qwen3_5_text", hidden_size=5120, num_hidden_layers=64
    )
    assert target_key(config) == QWEN
    assert target_key(SimpleNamespace()) == ("", 0, 0)
    assert gpu_arch("cpu") == ""
