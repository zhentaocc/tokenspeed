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

"""The fused q/kv RMSNorm's options on its first row set: the per-128-group
FP8 output and the vocab shard embedding gather."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.embedding import vocab_shard_embedding
from tokenspeed_kernel.ops.layernorm.triton import rmsnorm_fused_parallel
from tokenspeed_kernel.ops.quantization.triton import _fp8_token_group_quantize_kernel
from utils import assert_no_triton_compile

if not torch.cuda.is_available():
    pytest.skip("requires a GPU", allow_module_level=True)

from tokenspeed_kernel.ops.layernorm.triton import _rmsnorm_fused_parallel_kernel


def quantize_reciprocal(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The standalone token-group quantizer in its reciprocal form."""
    m, k = x.shape
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m, k // 128), device=x.device, dtype=torch.float32)
    groups = m * (k // 128)
    _fp8_token_group_quantize_kernel[(groups,)](
        x,
        codes,
        scales,
        groups,
        128,
        1e-10,
        -448.0,
        448.0,
        BLOCK=128,
        GROUPS_PER_PROGRAM=1,
        USE_RECIPROCAL=True,
        num_warps=1,
    )
    return codes, scales


def operands(rows: int, seed: int = 0):
    # GLM's fused QKV-A output: q_a (2048) next to kv_a (512) and the rope part.
    torch.manual_seed(seed)
    qkv = torch.randn(rows, 2048 + 576, device="cuda") * torch.exp2(
        torch.randint(-4, 5, (rows, 1), device="cuda").float()
    )
    qkv = qkv.bfloat16()
    q_a, kv_a = qkv[:, :2048], qkv[:, 2048 : 2048 + 512]
    w1 = (torch.rand(2048, device="cuda") + 0.5).bfloat16()
    w2 = (torch.rand(512, device="cuda") + 0.5).bfloat16()
    return q_a, kv_a, w1, w2


@pytest.mark.parametrize("rows", [1, 4, 32, 129])
def test_fp8_rows_match_the_quantizer_and_bf16_rows_are_unchanged(rows):
    q_a, kv_a, w1, w2 = operands(rows)
    plain_q, plain_kv = torch.empty_like(q_a), kv_a.clone()
    rmsnorm_fused_parallel(q_a, w1, plain_q, kv_a, w2, plain_kv, 1e-6)
    out_q, out_kv = torch.empty_like(q_a), kv_a.clone()
    codes = torch.empty(q_a.shape, device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 16), device="cuda", dtype=torch.float32)
    rmsnorm_fused_parallel(
        q_a, w1, out_q, kv_a, w2, out_kv, 1e-6, group_fp8_out1=(codes, scales)
    )
    assert torch.equal(out_q, plain_q) and torch.equal(out_kv, plain_kv)
    want_codes, want_scales = quantize_reciprocal(out_q)
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales)


def test_row_counts_reuse_one_binary():
    q_a, kv_a, w1, w2 = operands(64)

    def run(rows):
        codes = torch.empty((rows, 2048), device="cuda", dtype=torch.float8_e4m3fn)
        scales = torch.empty((rows, 16), device="cuda", dtype=torch.float32)
        rmsnorm_fused_parallel(
            q_a[:rows],
            w1,
            torch.empty_like(q_a[:rows]),
            kv_a[:rows],
            w2,
            kv_a[:rows].clone(),
            1e-6,
            group_fp8_out1=(codes, scales),
        )

    run(1)
    with assert_no_triton_compile(_rmsnorm_fused_parallel_kernel):
        for rows in (3, 17, 64):
            run(rows)


def test_rejects_widths_off_the_group_grid():
    x = torch.randn(4, 200, device="cuda").bfloat16()
    w = torch.ones(200, device="cuda").bfloat16()
    codes = torch.empty((4, 200), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.empty((4, 1), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="multiple of 128"):
        rmsnorm_fused_parallel(
            x,
            w,
            torch.empty_like(x),
            x.clone(),
            w,
            x.clone(),
            1e-6,
            group_fp8_out1=(codes, scales),
        )


def _shard_lookup(rows: int, index_dtype: torch.dtype):
    """An EAGLE draft input: a 5120-wide vocab shard (original rows, padding,
    added rows) and ids inside, between and past its ranges."""
    torch.manual_seed(rows)
    org, padding, added = (500, 1000), 24, (2000, 2016)
    table = torch.randn(
        org[1] - org[0] + padding + added[1] - added[0] + 8, 5120, device="cuda"
    )
    table = table * torch.exp2(torch.randint(-4, 5, (table.shape[0], 1)).cuda())
    edges = torch.tensor([0, 499, 500, 999, 1000, 1999, 2000, 2015, 2016, 5000])
    ids = torch.cat([edges, torch.randint(0, 2100, (max(rows - 10, 0),))])[:rows]
    hidden = torch.randn(rows, 5120, device="cuda").bfloat16()
    w1 = (torch.rand(5120, device="cuda") + 0.5).bfloat16()
    w2 = (torch.rand(5120, device="cuda") + 0.5).bfloat16()
    return (
        table.bfloat16(),
        ids.to("cuda", index_dtype),
        (org, padding, added),
        (
            hidden,
            w1,
            w2,
        ),
    )


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows", [1, 4, 10, 48, 129])
def test_gathered_rows_match_the_lookup_then_the_norm(rows, index_dtype):
    """Bit for bit ``vocab_shard_embedding`` then the norm, into the two
    halves of one output row (the EAGLE input norm's layout); ids outside
    the shard norm a zero row, and the FP8 output follows the gathered
    rows."""
    table, ids, (org, padding, added), (hidden, w1, w2) = _shard_lookup(
        rows, index_dtype
    )
    embeds = vocab_shard_embedding(table, ids, org, padding, added)
    expected = torch.empty(rows, 2 * 5120, device="cuda", dtype=torch.bfloat16)
    rmsnorm_fused_parallel(
        embeds, w1, expected[:, :5120], hidden, w2, expected[:, 5120:], 1e-6
    )
    out = torch.full_like(expected, float("nan"))
    rmsnorm_fused_parallel(
        table,
        w1,
        out[:, :5120],
        hidden,
        w2,
        out[:, 5120:],
        1e-6,
        gather1=(ids, org, padding, added),
    )
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))

    codes = torch.empty((rows, 5120), device="cuda", dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 40), device="cuda", dtype=torch.float32)
    rmsnorm_fused_parallel(
        table,
        w1,
        out[:, :5120],
        hidden,
        w2,
        out[:, 5120:],
        1e-6,
        group_fp8_out1=(codes, scales),
        gather1=(ids, org, padding, added),
    )
    want_codes, want_scales = quantize_reciprocal(expected[:, :5120].contiguous())
    assert torch.equal(codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(scales, want_scales)


def test_gathered_rows_replay_in_a_graph_and_reuse_one_binary():
    table, ids, (org, padding, added), (hidden, w1, w2) = _shard_lookup(64, torch.int64)
    out = torch.empty(64, 2 * 5120, device="cuda", dtype=torch.bfloat16)

    def run(rows):
        rmsnorm_fused_parallel(
            table,
            w1,
            out[:rows, :5120],
            hidden[:rows],
            w2,
            out[:rows, 5120:],
            1e-6,
            gather1=(ids[:rows], org, padding, added),
        )

    run(1)
    with assert_no_triton_compile(_rmsnorm_fused_parallel_kernel):
        for rows in (3, 17, 64):
            run(rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(8)
    ids[:8].copy_(torch.arange(990, 998, device="cuda").flip(0))
    graph.replay()
    expected = torch.empty_like(out[:8])
    rmsnorm_fused_parallel(
        vocab_shard_embedding(table, ids[:8], org, padding, added),
        w1,
        expected[:, :5120],
        hidden[:8],
        w2,
        expected[:, 5120:],
        1e-6,
    )
    assert torch.equal(out[:8].view(torch.int16), expected.view(torch.int16))
