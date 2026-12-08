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

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 MXFP4-A8 linear tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.gemm import (  # noqa: E402
    mxfp4_a8_linear,
    prepare_mxfp4_a8_linear,
)
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp4 import a8_skinny  # noqa: E402

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequantize_mxfp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1, device=weight.device)
    lut = torch.cat([lut, -lut])
    codes = torch.stack([weight & 0xF, weight >> 4], dim=-1).flatten(-2).long()
    values = lut[codes]
    scales = torch.exp2(scale.float() - 127).repeat_interleave(32, dim=-1)
    return values * scales


def _quantize_mxfp8(x: torch.Tensor) -> torch.Tensor:
    """The kernel's activation recipe, dequantized back to FP32."""
    groups = x.float().unflatten(-1, (-1, 32))
    amax = groups.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    exp = torch.floor(torch.log2(amax)) - 8
    q = (groups * torch.exp2(-exp)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * torch.exp2(exp)).flatten(-2)


def _operands(m: int, n: int, k: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, k), device="cuda", generator=g).to(torch.bfloat16)
    w = (torch.randn((n, k), device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    w_fp4, w_scale = mxfp4_quantize(w)
    return x, w, w_fp4, w_scale


def _reference(x, w_fp4, w_scale) -> torch.Tensor:
    return _quantize_mxfp8(x) @ _dequantize_mxfp4(w_fp4, w_scale).T


def _check(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # One BF16 output rounding: the measured error equals that floor. The
    # absolute term covers outputs that cancel to near zero.
    atol = 1e-3 * expected.abs().max().item()
    torch.testing.assert_close(
        actual.float(), expected, rtol=2.0**-8, atol=atol, check_dtype=False
    )


# Qwen3.8-27B EAGLE-4 draft layers: o (split K) and fc, plus a narrow N.
@pytest.mark.parametrize("m", [1, 5, 16, 17, 32, 40])
@pytest.mark.parametrize("n,k", [(5120, 5120), (5120, 15360), (512, 1024)])
def test_mxfp4_a8_linear_matches_quantized_reference(m: int, n: int, k: int) -> None:
    x, _, w_fp4, w_scale = _operands(m, n, k)
    out = mxfp4_a8_linear(x, prepare_mxfp4_a8_linear(w_fp4, w_scale))
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    _check(out, _reference(x, w_fp4, w_scale))


def test_mxfp4_a8_linear_error_against_bf16_is_the_weight_quantization() -> None:
    m, n, k = 16, 5120, 5120
    x, w, w_fp4, w_scale = _operands(m, n, k)
    out = mxfp4_a8_linear(x, prepare_mxfp4_a8_linear(w_fp4, w_scale)).float()
    bf16 = x.float() @ w.float().T
    # Gaussian weights lose ~11% (relative Frobenius) to E2M1; the MXFP8
    # activations add well under 1% on top.
    rel = ((out - bf16).norm() / bf16.norm()).item()
    weight_only = x.float() @ _dequantize_mxfp4(w_fp4, w_scale).T
    rel_weight_only = ((weight_only - bf16).norm() / bf16.norm()).item()
    assert rel < 0.13
    assert abs(rel - rel_weight_only) < 0.01


def test_mxfp4_a8_linear_writes_strided_out() -> None:
    m, n, k = 9, 512, 1024
    x, _, w_fp4, w_scale = _operands(m, n, k)
    buf = torch.full((m, n + 64), 7.0, device="cuda", dtype=torch.bfloat16)
    out = buf[:, :n]
    result = mxfp4_a8_linear(x, prepare_mxfp4_a8_linear(w_fp4, w_scale), out=out)
    assert result.data_ptr() == out.data_ptr()
    _check(out, _reference(x, w_fp4, w_scale))
    assert torch.all(buf[:, n:] == 7.0)


def test_mxfp4_a8_linear_rows_do_not_recompile() -> None:
    n, k = 512, 1024
    _, _, w_fp4, w_scale = _operands(1, n, k)
    weight = prepare_mxfp4_a8_linear(w_fp4, w_scale)
    xs = {
        m: torch.randn((m, k), device="cuda").to(torch.bfloat16) for m in range(1, 65)
    }
    # One binary for one 16-row tile and one for two per program.
    for m in (1, 17):
        mxfp4_a8_linear(xs[m], weight)
    with assert_no_triton_compile(
        a8_skinny._mxfp4_a8_linear_kernel, a8_skinny._mxfp4_a8_linear_reduce_kernel
    ):
        for m in range(1, 65):
            mxfp4_a8_linear(xs[m], weight)
