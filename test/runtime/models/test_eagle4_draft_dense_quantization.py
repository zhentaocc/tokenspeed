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

"""The EAGLE-4 draft's MXFP4 dense projections for small forwards
(--speculative-draft-dense-quantization)."""

import pytest
import torch

from tokenspeed.runtime.utils.server_args import ServerArgs

_FLAG = "--speculative-draft-dense-quantization"


def _is_gfx950() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


_requires_gfx950 = pytest.mark.skipif(not _is_gfx950(), reason="requires gfx950")


def test_dense_quantization_flag_resolves_and_refuses():
    assert ServerArgs(model="test-model").speculative_draft_dense_quantization == "none"
    args = ServerArgs(
        model="test-model",
        speculative_algorithm="EAGLE4",
        speculative_draft_dense_quantization="mxfp4",
    )
    assert args.speculative_draft_dense_quantization == "mxfp4"
    assert args.speculative_draft_dense_quantization_max_rows == 32
    with pytest.raises(ValueError, match=f"{_FLAG} must be one of"):
        ServerArgs(model="test-model", speculative_draft_dense_quantization="int4")
    with pytest.raises(ValueError, match="not --speculative-algorithm MTP"):
        ServerArgs(
            model="test-model",
            speculative_algorithm="MTP",
            speculative_draft_dense_quantization="mxfp4",
        )
    with pytest.raises(ValueError, match="max-rows must be at least 1"):
        ServerArgs(
            model="test-model",
            speculative_algorithm="EAGLE4",
            speculative_draft_dense_quantization="mxfp4",
            speculative_draft_dense_quantization_max_rows=0,
        )
    with pytest.raises(ValueError, match=f"{_FLAG} mxfp4 cannot run with"):
        ServerArgs(
            model="test-model",
            speculative_algorithm="EAGLE4",
            speculative_draft_dense_quantization="mxfp4",
            model_update_config="{}",
            model_update_sdk_module="test_sdk",
            model_update_engine_type="fluent_llm",
            model_update_draft_weights="retain",
        )


@_requires_gfx950
def test_small_forwards_take_the_mxfp4_copy_and_large_ones_the_bf16_weight():
    from tokenspeed_kernel.ops.gemm import mxfp4_a8_linear

    from tokenspeed.runtime.layers.dense.small_m_mxfp4 import (
        SmallMMxfp4LinearMethod,
    )
    from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
    from tokenspeed.runtime.layers.linear import ReplicatedLinear

    torch.manual_seed(0)
    linear = ReplicatedLinear(1024, 512, bias=False, params_dtype=torch.bfloat16)
    linear = linear.cuda()
    with torch.no_grad():
        linear.weight.copy_(torch.randn_like(linear.weight) * 0.02)
    source = linear.weight.detach().clone()
    x = torch.randn(48, 1024, device="cuda", dtype=torch.bfloat16)
    bf16_out, _ = linear(x)

    SmallMMxfp4LinearMethod.install(linear, max_rows=32)
    method = linear.quant_method
    assert isinstance(method, SmallMMxfp4LinearMethod)
    assert isinstance(method.bf16_method, UnquantizedLinearMethod)

    small, _ = linear(x[:32])
    torch.testing.assert_close(
        small, mxfp4_a8_linear(x[:32], method.mxfp4_weight), rtol=0, atol=0
    )
    # MXFP4 weights lose ~11% of a Gaussian weight's norm; still the BF16 map.
    rel = (small.float() - bf16_out[:32].float()).norm() / bf16_out[:32].float().norm()
    assert rel < 0.15
    large, _ = linear(x)
    torch.testing.assert_close(large, bf16_out, rtol=0, atol=0)
    out = torch.empty(5, 512, device="cuda", dtype=torch.bfloat16)
    method.apply_into(linear, x[:5], None, None, torch.bfloat16, out)
    torch.testing.assert_close(out, small[:5], rtol=0, atol=0)
    assert torch.equal(linear.weight, source)


@_requires_gfx950
def test_the_copy_refuses_a_quantized_layer():
    from tokenspeed.runtime.layers.dense.small_m_mxfp4 import (
        SmallMMxfp4LinearMethod,
    )
    from tokenspeed.runtime.layers.linear import ReplicatedLinear

    linear = ReplicatedLinear(256, 64, bias=False, params_dtype=torch.float32)
    with pytest.raises(TypeError, match="quantizes BF16 weights"):
        SmallMMxfp4LinearMethod(linear, max_rows=32)
