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

"""EAGLE-Harness default verify caps: verify width tables (parsing,
lookup, per cost interval), the measured and run directory tables, the
automatic fallback and the environment's override (host only)."""

from __future__ import annotations

import dataclasses
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (  # noqa: E402
    AUTO_CAP_EPOCH_ROUNDS,
    AUTO_CAP_PRIOR,
    MEASURED_W_TABLES,
    RUN_DIR_W_TABLE,
    SkipRounds,
    VerifyCaps,
    WTable,
    gpu_arch,
    parse_skip_rounds,
    parse_w_table,
    resolve_skip_rounds,
    resolve_verify_caps,
    target_key,
    w_table_caps,
)

QWEN = ("qwen3_5_text", 5120, 64)
_ENV = (
    "TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP",
    "TOKENSPEED_EAGLE_HARNESS_AUTO_CAP",
    "TOKENSPEED_EAGLE_HARNESS_W_TABLE",
    "TOKENSPEED_EAGLE_HARNESS_W0",
)
_TABLE = '{"step": 1024, "caps": {"16": [8, 16], "4": [16, 4]}}'


@pytest.fixture(autouse=True)
def _no_env(monkeypatch) -> None:
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)


def test_w_table_parses_inline_and_file(tmp_path) -> None:
    assert parse_w_table("") is None
    assert parse_w_table("  ") is None
    table = parse_w_table(_TABLE)
    assert table == WTable(step=1024, rows=((4, (16, 4)), (16, (8, 16))))
    assert WTable.from_json(table.to_json()) == table
    path = tmp_path / "w.json"
    path.write_text('{"step": 512, "caps": {"4": [4]}, "meta": {"by": "test"}}')
    assert parse_w_table(str(path)) == WTable(step=512, rows=((4, (4,)),))
    with pytest.raises(OSError):
        parse_w_table(str(tmp_path / "missing.json"))


@pytest.mark.parametrize(
    "bad",
    [
        "{",  # not JSON
        '{"step": 64, "caps": [[1, 8]]}',
        '{"caps": {"1": [8]}}',  # no step
        '{"step": 0, "caps": {"1": [8]}}',
        '{"step": 1.5, "caps": {"1": [8]}}',
        '{"step": 64, "caps": {}}',
        '{"step": 64, "caps": {"0": [8]}}',
        '{"step": 64, "caps": {"x": [8]}}',
        '{"step": 64, "caps": {"1": []}}',
        '{"step": 64, "caps": {"1": [0]}}',
        '{"step": 64, "caps": {"1": [true]}}',
        '{"step": 64, "caps": {"1": 8}}',
        '{"step": 64, "caps": {"1": [8]}, "stpe": 1}',  # an unknown key
    ],
)
def test_w_table_rejects_malformed(bad) -> None:
    with pytest.raises(ValueError):
        parse_w_table(bad)


def test_w_table_reads_the_nearest_lower_batch_and_last_bucket() -> None:
    table = parse_w_table(_TABLE)
    # Below the first batch size: no cap.
    assert table.widths(3) is None and table.cap(3, 0, 16) == 16
    assert table.widths(4) == (16, 4) and table.widths(15) == (16, 4)
    assert table.widths(16) == (8, 16) and table.widths(10_000) == (8, 16)
    assert table.cap(8, 1023, 16) == 16
    assert table.cap(8, 1024, 16) == 4
    # Past the table's buckets: its last.
    assert table.cap(8, 100_000, 16) == 4
    assert table.cap(20, 0, 16) == 8 and table.cap(20, 5000, 16) == 16
    # Never past the verify window.
    assert table.cap(20, 5000, 12) == 12


def test_w_table_caps_per_cost_interval() -> None:
    table = parse_w_table('{"step": 1024, "caps": {"2": [4, 8, 16]}}')
    # Cost intervals of 512 tokens: interval 0 holds [0, 1024), i [(i+1)512,
    # (i+2)512): middles 512, 1280, 1792, 2304, 2816 -> buckets 0, 1, 1, 2, 2.
    caps = w_table_caps(table, 3, 16, [512, 512, 512], [5, 5, 5])
    assert caps == [[16] * 5, [16] * 5, [4, 8, 8, 16, 16], [4, 8, 8, 16, 16]]
    # Batch size bs reads cost_*[bs - 1]; with fewer intervals it repeats its
    # last (begin_round clamps): step 256 middles 256, 640 -> buckets 0, 0.
    caps = w_table_caps(table, 2, 16, [512, 256], [5, 2])
    assert caps[1] == [16] * 5 and caps[2] == [4] * 5


def test_measured_target_runs_its_table() -> None:
    table = MEASURED_W_TABLES[(*QWEN, 16, "gfx950")]
    assert [table.cap(bs, 0, 16) for bs in (1, 16, 23, 24, 256)] == [16, 16, 16, 8, 8]
    assert table.cap(24, 64 * 1024, 16) == 8
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps(
        "", 0, "", "measured", table
    )


def test_run_dir_table_overrides_the_measured(tmp_path) -> None:
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)).source == "measured"
    (tmp_path / RUN_DIR_W_TABLE).write_text(_TABLE)
    want = VerifyCaps("", 0, "", "run_dir", parse_w_table(_TABLE))
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == want
    # Any target, measured or not.
    assert resolve_verify_caps(("llama", 1, 1), 16, "", str(tmp_path)) == want
    (tmp_path / RUN_DIR_W_TABLE).write_text('{"step": 0}')
    with pytest.raises(ValueError):
        resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path))


@pytest.mark.parametrize(
    "target, window, arch",
    [
        (("llama", 4096, 32), 16, "gfx950"),
        (QWEN, 8, "gfx950"),  # another verify window
        (QWEN, 16, "gfx942"),  # another GPU
    ],
)
def test_unmeasured_target_runs_auto_caps_from_the_prior(target, window, arch) -> None:
    assert resolve_verify_caps(target, window, arch) == VerifyCaps(
        "", AUTO_CAP_EPOCH_ROUNDS, AUTO_CAP_PRIOR, "auto"
    )


def test_unknown_target_runs_no_caps() -> None:
    assert resolve_verify_caps((), 16, "gfx950") == VerifyCaps("", 0, "", "none")


def test_environment_overrides_the_default(monkeypatch) -> None:
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP", "16:4")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps("16:4", 0, "", "env")
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_AUTO_CAP", "64")
    assert resolve_verify_caps(("llama", 1, 1), 16, "") == VerifyCaps(
        "16:4", 64, "", "env"
    )
    # Automatic caps alone start from the prior; with caps set, from them.
    monkeypatch.delenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps(
        "", 64, AUTO_CAP_PRIOR, "env"
    )
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP", "")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps("", 64, "", "env")
    # Automatic caps off, no cap: the measured caps do not apply either.
    monkeypatch.delenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP")
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_AUTO_CAP", "0")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps("", 0, "", "env")


def test_environment_table(monkeypatch, tmp_path) -> None:
    (tmp_path / RUN_DIR_W_TABLE).write_text('{"step": 64, "caps": {"1": [4]}}')
    table = parse_w_table(_TABLE)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", _TABLE)
    # The environment's table beats the run directory's and the measured one.
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == VerifyCaps(
        "", 0, "", "env", table
    )
    # With caps, both apply; automatic caps start from no prior then.
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP", "64:4")
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_AUTO_CAP", "16")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps(
        "64:4", 16, "", "env", table
    )
    monkeypatch.delenv("TOKENSPEED_EAGLE_HARNESS_VERIFY_CAP")
    assert resolve_verify_caps(QWEN, 16, "gfx950") == VerifyCaps(
        "", 16, "", "env", table
    )
    # W_TABLE="" (calibration): no table, no cap, and no default either.
    monkeypatch.delenv("TOKENSPEED_EAGLE_HARNESS_AUTO_CAP")
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", "")
    assert resolve_verify_caps(QWEN, 16, "gfx950", str(tmp_path)) == VerifyCaps(
        "", 0, "", "env"
    )
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W_TABLE", "{bad")
    with pytest.raises(ValueError):
        resolve_verify_caps(QWEN, 16, "gfx950")


def test_target_key_and_arch() -> None:
    config = SimpleNamespace(
        model_type="qwen3_5_text", hidden_size=5120, num_hidden_layers=64
    )
    assert target_key(config) == QWEN
    assert target_key(SimpleNamespace()) == ("", 0, 0)
    assert gpu_arch("cpu") == ""


def test_w0_rounds_parse() -> None:
    """``TOKENSPEED_EAGLE_HARNESS_W0``: off, automatic, or from a batch size."""
    for off in ("", "0", "off", " OFF "):
        assert parse_skip_rounds(off) == SkipRounds() and not SkipRounds().enabled
    assert parse_skip_rounds("auto") == SkipRounds(auto=True)
    assert parse_skip_rounds("64") == SkipRounds(from_bs=64)
    assert parse_skip_rounds("64").enabled
    for bad in ("-1", "on", "1.5", "auto:8"):
        with pytest.raises(ValueError, match="TOKENSPEED_EAGLE_HARNESS_W0"):
            parse_skip_rounds(bad)


def test_w0_rounds_are_off_unless_set(monkeypatch) -> None:
    """W=0 is off by default, whatever the caps; automatic W=0 turns the
    automatic caps on where they were off (measured caps stay their base),
    a fixed batch size leaves the caps alone."""
    measured = resolve_verify_caps(QWEN, 16, "gfx950")
    auto = resolve_verify_caps(("llama", 4096, 32), 16, "gfx950")
    assert resolve_skip_rounds(measured) == (SkipRounds(), measured)
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W0", "auto")
    assert resolve_skip_rounds(measured) == (
        SkipRounds(auto=True),
        dataclasses.replace(measured, auto_epoch_rounds=AUTO_CAP_EPOCH_ROUNDS),
    )
    assert resolve_skip_rounds(auto) == (SkipRounds(auto=True), auto)
    none = VerifyCaps("", 0, "", "none")
    assert resolve_skip_rounds(none) == (
        SkipRounds(auto=True),
        VerifyCaps("", AUTO_CAP_EPOCH_ROUNDS, "", "none"),
    )
    monkeypatch.setenv("TOKENSPEED_EAGLE_HARNESS_W0", "32")
    assert resolve_skip_rounds(measured) == (SkipRounds(from_bs=32), measured)
