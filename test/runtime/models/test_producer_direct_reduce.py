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

"""Producer-direct reduction input: the row-parallel projections and gated
MLP write a caller's ``out`` bitwise as their own output, and every layer of
the decision (comm ops, CommManager, Qwen3.5 and Qwen4 layers) falls back to
an ordinary tensor where the reduction would not read it in place."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.distributed import comm_manager as comm_manager_module
from tokenspeed.runtime.distributed import comm_ops
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.layers.activation import SiluAndMul
from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod
from tokenspeed.runtime.layers.linear import RowParallelLinear
from tokenspeed.runtime.layers.mlp import GatedMLP
from tokenspeed.runtime.models import qwen4_exp
from tokenspeed.runtime.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    _writes_reduction_input,
)

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def _down_proj(reduce_results=False, dtype=torch.bfloat16, input_is_parallel=True):
    return RowParallelLinear(
        512,
        256,
        bias=False,
        input_is_parallel=input_is_parallel,
        reduce_results=reduce_results,
        params_dtype=dtype,
        tp_rank=0,
        tp_size=1,
        prefix="layers.0.mlp.down_proj",
    )


def _ctx(idle=False, narrowing=None):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: idle),
        draft_narrowing=narrowing,
    )


def test_only_unquantized_bf16_partials_write_reduction_input():
    assert _writes_reduction_input(_down_proj())
    assert not _writes_reduction_input(_down_proj(reduce_results=True))
    assert not _writes_reduction_input(_down_proj(dtype=torch.float32))
    assert not _writes_reduction_input(_down_proj(input_is_parallel=False))
    quantized = _down_proj()
    quantized.quant_method = SimpleNamespace()
    assert not _writes_reduction_input(quantized)


class _FusedActivation(UnquantizedLinearMethod):
    """A method fusing the activation into its own kernel."""

    def apply_with_activation(self, layer, x, activation, bias=None):
        return self.apply(layer, activation(x), bias=bias)


@torch.no_grad()
@pytest.mark.parametrize("fused", [False, True])
def test_forward_with_activation_writes_out_bitwise(fused):
    torch.manual_seed(0)
    layer = _down_proj().cuda()
    layer.weight.normal_(0, 0.05)
    if fused:
        layer.quant_method = _FusedActivation()
    gate_up = torch.randn(17, 1024, device="cuda", dtype=torch.bfloat16)
    expected, _ = layer.forward_with_activation(gate_up, SiluAndMul())
    storage = torch.full((32, 256), float("nan"), device="cuda").bfloat16()
    out = storage[:17]
    actual, _ = layer.forward_with_activation(gate_up, SiluAndMul(), out=out)
    assert actual.data_ptr() == out.data_ptr()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert torch.isnan(storage[17:]).all()


@torch.no_grad()
def test_gated_mlp_writes_out_bitwise():
    torch.manual_seed(1)
    mlp = GatedMLP.tensor_parallel(
        256,
        512,
        SiluAndMul(),
        tp_rank=0,
        tp_size=1,
        tp_group=None,
        reduce_results=False,
        fusions=(),
        quant_config=None,
        prefix="layers.0.mlp",
    )
    mlp = mlp.to(device="cuda", dtype=torch.bfloat16)
    for proj in (mlp.gate_up_proj, mlp.down_proj):
        proj.weight.normal_(0, 0.05)
    x = torch.randn(9, 256, device="cuda", dtype=torch.bfloat16)
    expected = mlp(x)
    out = torch.empty_like(expected)
    actual = mlp(x, out=out)
    assert actual.data_ptr() == out.data_ptr()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_norm_input_falls_back_off_the_symmetric_route(monkeypatch):
    calls = []
    import tokenspeed_kernel.ops.communication as kernel_comm

    monkeypatch.setattr(
        kernel_comm,
        "allreduce_residual_rmsnorm_input",
        lambda *args, **kwargs: calls.append(args) or "view",
    )
    monkeypatch.setattr(comm_ops, "_get_process_group", lambda group: group)
    gpu = torch.empty(1, device="cuda", dtype=torch.bfloat16)
    # One rank, a non-BF16 partial, a host tensor: no symmetric reduction.
    assert comm_ops.acquire_all_reduce_norm_input(4, 256, gpu, (0,), 2048) is None
    assert (
        comm_ops.acquire_all_reduce_norm_input(4, 256, gpu.float(), (0, 1), 2048)
        is None
    )
    assert (
        comm_ops.acquire_all_reduce_norm_input(4, 256, gpu.cpu(), (0, 1), 2048) is None
    )
    assert not calls
    assert comm_ops.acquire_all_reduce_norm_input(4, 256, gpu, (0, 1), 2048) == "view"
    assert calls == [((0, 1), 4, 256)]


@pytest.mark.parametrize(
    "fuse,quantized,expected",
    [(True, False, "view"), (False, False, None), (True, True, None)],
)
def test_fused_reduce_input_needs_an_unquantized_fused_reduction(
    monkeypatch, fuse, quantized, expected
):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    seen = []
    monkeypatch.setattr(
        comm_manager_module, "quantized_allreduce_selected", lambda n: quantized
    )
    monkeypatch.setattr(
        comm_ops,
        "acquire_all_reduce_norm_input",
        lambda *args: seen.append(args) or "view",
    )
    monkeypatch.setitem(global_server_args_dict, "comm_fusion_max_num_tokens", 2048)
    manager = SimpleNamespace(
        should_fuse=lambda n: fuse,
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_group=(0, 1))),
    )
    like = torch.empty(1, dtype=torch.bfloat16)
    assert CommManager.fused_reduce_input(manager, 8, 256, like) == expected
    if expected is not None:
        assert seen == [(8, 256, like, (0, 1), 2048)]


def test_qwen3_5_layer_lends_reduction_input_to_direct_writers_only():
    requests = []
    layer = SimpleNamespace(
        comm_manager=SimpleNamespace(
            fused_reduce_input=lambda *args: requests.append(args) or "view"
        )
    )
    like = torch.empty(1, dtype=torch.bfloat16)
    lend = Qwen3_5DecoderLayer._fused_reduce_out
    assert lend(layer, _down_proj(), 4, like, _ctx()) == "view"
    assert requests == [(4, 256, like)]
    assert lend(layer, _down_proj(), 4, like, _ctx(idle=True)) is None
    assert lend(layer, _down_proj(), 4, like, _ctx(narrowing=object())) is None
    assert lend(layer, _down_proj(reduce_results=True), 4, like, _ctx()) is None
    assert len(requests) == 1


def test_qwen4_all_reduce_out_falls_back(monkeypatch):
    acquired = []
    can = {"value": True}
    monkeypatch.setattr(
        qwen4_exp, "can_acquire_all_reduce_outputs", lambda *args: can["value"]
    )
    monkeypatch.setattr(
        qwen4_exp,
        "acquire_all_reduce_outputs",
        lambda shapes, like, group: acquired.append(shapes) or ["memory"],
    )
    layer = SimpleNamespace(hidden_size=256)
    take = qwen4_exp._Qwen4ExpDecoderMixin._all_reduce_out
    bf16 = torch.empty(1, dtype=torch.bfloat16)
    assert take(layer, 4, bf16, (0, 1), _ctx()) == "memory"
    assert acquired == [((4, 256),)]
    assert take(layer, 4, bf16, None, _ctx()) is None
    assert take(layer, 4, bf16, (0, 1), _ctx(idle=True)) is None
    assert take(layer, 4, bf16, (0, 1), _ctx(narrowing=object())) is None
    assert take(layer, 4, bf16.float(), (0, 1), _ctx()) is None
    can["value"] = False
    assert take(layer, 4, bf16, (0, 1), _ctx()) is None
    assert len(acquired) == 1
