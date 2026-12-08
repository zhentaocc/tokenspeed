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

"""A BF16 linear that projects small forwards through an MXFP4 copy."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.gemm import mxfp4_a8_linear, prepare_mxfp4_a8_linear
from tokenspeed_kernel.ops.quantization.triton import mxfp4_quantize

from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.quantization.base_config import LinearMethodBase


class SmallMMxfp4LinearMethod(LinearMethodBase):
    """Run forwards of up to ``max_rows`` rows on an MXFP4 weight copy.

    Few rows make a projection a weight stream, so the MXFP4 copy (a quarter
    of the BF16 bytes) cuts its time; activations are scaled per 32 values
    into E4M3 (``mxfp4_a8_linear``). Larger forwards keep the layer's BF16
    weight, which stays loaded. Installed on a loaded BF16 layer by
    ``install``; the copy is made once and no weight update rebuilds it.
    """

    def __init__(self, layer: torch.nn.Module, max_rows: int) -> None:
        if not isinstance(layer.quant_method, UnquantizedLinearMethod):
            raise TypeError(
                "an MXFP4 small-row copy needs a BF16 linear, not "
                f"{type(layer.quant_method).__name__}"
            )
        if layer.weight.dtype != torch.bfloat16:
            raise TypeError(
                f"an MXFP4 small-row copy quantizes BF16 weights, not {layer.weight.dtype}"
            )
        self.bf16_method: UnquantizedLinearMethod = layer.quant_method
        self.max_rows = max_rows
        weight, weight_scale = mxfp4_quantize(layer.weight.data)
        self.mxfp4_weight = prepare_mxfp4_a8_linear(weight, weight_scale)

    @classmethod
    def install(cls, layer: torch.nn.Module, max_rows: int) -> None:
        """Make ``layer``'s MXFP4 copy and route its forwards through it."""
        layer.quant_method = cls(layer, max_rows)

    def create_weights(self, *args, **kwargs):
        raise TypeError(
            "SmallMMxfp4LinearMethod is installed on a loaded layer; it creates no weights"
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def _small(self, x: torch.Tensor) -> bool:
        return x.numel() // x.shape[-1] <= self.max_rows

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self._small(x):
            return self.bf16_method.apply(layer, x, bias)
        output = mxfp4_a8_linear(x.reshape(-1, x.shape[-1]), self.mxfp4_weight)
        if bias is not None:
            output += bias
        return output.reshape(*x.shape[:-1], output.shape[-1])

    def apply_into(self, layer, x, bias, block_scale, output_dtype, out):
        if not self._small(x):
            return self.bf16_method.apply_into(
                layer, x, bias, block_scale, output_dtype, out
            )
        if block_scale is not None:
            raise ValueError("an MXFP4 small-row linear takes no activation scales")
        if output_dtype != x.dtype or out.dtype != x.dtype:
            raise ValueError("an MXFP4 small-row linear writes its input dtype")
        mxfp4_a8_linear(
            x.reshape(-1, x.shape[-1]),
            self.mxfp4_weight,
            out=out.view(-1, out.shape[-1]),
        )
        if bias is not None:
            out += bias
        return out
