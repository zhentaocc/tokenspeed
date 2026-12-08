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

"""Skinny MXFP4-weight linear with in-kernel MXFP8 activations.

``y = mxfp8(x) @ W.T``: each 32-value K group of a BF16 row is scaled by a
power of two (UE8M0, ``floor(log2(amax)) - 8``) into E4M3, and multiplied by
the packed E2M1 weight with its UE8M0 group scales through the scaled MFMA
(``tl.dot_scaled``). Built for few rows (speculative draft layers): the
weight streams once per N tile and K split for all the rows of an M tile, and
narrow N splits K across programs whose FP32 partials one reduce launch sums.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from tokenspeed_kernel_amd._triton import tl, triton

_BLOCK_K = 256


@triton.jit
def _quantize_mxfp8_rows(
    X, rows, row_mask, stride_xm, rk, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr
):
    """A ``[BLOCK_M, BLOCK_K]`` BF16 tile as E4M3 with UE8M0 scales per 32 values."""
    x = tl.load(
        X + rows[:, None] * stride_xm + rk[None, :], mask=row_mask[:, None], other=0.0
    ).to(tl.float32)
    # E4M3's largest normal is 1.75 * 2^8: scale each group's amax below 2^9.
    x3 = tl.reshape(x, (BLOCK_M, BLOCK_K // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(x3), 2), 1e-30)
    e = tl.floor(tl.log2(amax)) - 8
    xq = tl.reshape(
        tl.clamp(x3 * tl.exp2(-e)[:, :, None], -448.0, 448.0), (BLOCK_M, BLOCK_K)
    ).to(tl.float8e4nv)
    return xq, tl.clamp(e + 127, 0, 254).to(tl.uint8)


@triton.jit(do_not_specialize=["M"])
def _mxfp4_a8_linear_kernel(
    X,
    W,
    W_scales,
    Y,
    P,
    M,
    stride_xm,
    stride_ym,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT: tl.constexpr,
    TWO_TILES: tl.constexpr,
):
    """One program: BLOCK_N weight rows over one K split for 16 rows, or 32
    as two 16-row tiles sharing each weight tile load (one 32-row tile
    spills its quantization registers)."""
    BLOCK_M: tl.constexpr = 16
    pid_n = tl.program_id(0)
    split = tl.program_id(1)
    pid_m = tl.program_id(2)
    # M is a runtime count: advance the row bases once in int64.
    row0 = pid_m.to(tl.int64) * (2 * BLOCK_M if TWO_TILES else BLOCK_M)
    X += row0 * stride_xm
    rm = tl.arange(0, BLOCK_M)
    mask0 = (row0 + rm) < M
    mask1 = (row0 + BLOCK_M + rm) < M
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc0 = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    acc1 = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    k_begin = split * K_PER_SPLIT
    for k0 in range(k_begin, k_begin + K_PER_SPLIT, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        ws = tl.load(
            W_scales
            + rn[:, None] * (K // 32)
            + (k0 // 32 + tl.arange(0, BLOCK_K // 32))[None, :]
        )
        w = tl.trans(
            tl.load(
                W
                + rn[:, None] * (K // 2)
                + (k0 // 2 + tl.arange(0, BLOCK_K // 2))[None, :]
            )
        )
        xq, xs = _quantize_mxfp8_rows(X, rm, mask0, stride_xm, rk, BLOCK_M, BLOCK_K)
        acc0 = tl.dot_scaled(xq, xs, "e4m3", w, ws, "e2m1", acc0)
        if TWO_TILES:
            xq, xs = _quantize_mxfp8_rows(
                X, BLOCK_M + rm, mask1, stride_xm, rk, BLOCK_M, BLOCK_K
            )
            acc1 = tl.dot_scaled(xq, xs, "e4m3", w, ws, "e2m1", acc1)
    if SPLIT == 1:
        Y += row0 * stride_ym
        out_ty = Y.dtype.element_ty
        tl.store(
            Y + rm[:, None] * stride_ym + rn[None, :],
            acc0.to(out_ty),
            mask=mask0[:, None],
        )
        if TWO_TILES:
            tl.store(
                Y + (BLOCK_M + rm)[:, None] * stride_ym + rn[None, :],
                acc1.to(out_ty),
                mask=mask1[:, None],
            )
    else:
        # Partials [SPLIT, M, N]: the base grows with M, offset in int64.
        P += (split * M + row0) * N
        tl.store(P + rm[:, None] * N + rn[None, :], acc0, mask=mask0[:, None])
        if TWO_TILES:
            tl.store(
                P + (BLOCK_M + rm)[:, None] * N + rn[None, :], acc1, mask=mask1[:, None]
            )


@triton.jit(do_not_specialize=["M"])
def _mxfp4_a8_linear_reduce_kernel(
    P,
    Y,
    M,
    stride_ym,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    acc = tl.zeros([BLOCK], tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(P + (s * M + row) * N + cols, mask=mask, other=0.0)
    tl.store(Y + row * stride_ym + cols, acc.to(Y.dtype.element_ty), mask=mask)


@lru_cache(maxsize=None)
def _num_compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def mxfp4_a8_linear_config(n: int, k: int, num_cus: int) -> tuple[int, int, int]:
    """``(block_n, split, num_warps)`` for an ``[N, K]`` weight.

    Few rows make the GEMM a weight stream: the grid needs about two
    programs per compute unit to saturate HBM. Wide N reaches that with N
    tiles alone; narrow N splits K (a power of two that divides the K
    blocks), its partials summed by one reduce launch.
    """
    block_n = 64 if n % 64 == 0 else 32
    n_tiles = n // block_n
    k_blocks = k // _BLOCK_K
    split = 1
    while n_tiles * split < 2 * num_cus and k_blocks % (2 * split) == 0 and split < 8:
        split *= 2
    return block_n, split, 4


def launch_triton_mxfp4_a8_linear_gfx950(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """``mxfp8(x) @ W.T`` in ``x``'s dtype.

    Args:
        x: BF16 ``[M, K]`` activations with unit inner stride.
        weight: Packed E2M1 ``[N, K/2]`` uint8, the low nibble the even K
            (``mxfp4_quantize`` order).
        weight_scale: UE8M0 ``[N, K/32]`` uint8.
        out: Optional ``[M, N]`` destination in ``x``'s dtype with unit inner
            stride.

    Returns:
        ``[M, N]``; ``out`` when provided.
    """
    m, k = x.shape
    n = weight.shape[0]
    if weight.dtype != torch.uint8 or weight_scale.dtype != torch.uint8:
        raise TypeError("MXFP4-A8 linear expects packed uint8 weights")
    if weight.shape[1] * 2 != k or weight_scale.shape != (n, k // 32):
        raise ValueError(
            f"MXFP4 weight {tuple(weight.shape)} / scales {tuple(weight_scale.shape)} "
            f"do not match K={k}"
        )
    if k % _BLOCK_K != 0 or n % 32 != 0:
        raise ValueError(f"MXFP4-A8 linear needs K % {_BLOCK_K} == 0 and N % 32 == 0")
    if (
        x.stride(1) != 1
        or not weight.is_contiguous()
        or not weight_scale.is_contiguous()
    ):
        raise ValueError("MXFP4-A8 linear needs unit inner strides")
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    elif out.shape != (m, n) or out.stride(1) != 1:
        raise ValueError(f"out {tuple(out.shape)} is not a unit-stride [{m}, {n}]")
    if m == 0:
        return out
    two_tiles = m > 16
    block_n, split, num_warps = mxfp4_a8_linear_config(
        n, k, _num_compute_units(x.device.index)
    )
    partials = (
        torch.empty((split, m, n), dtype=torch.float32, device=x.device)
        if split > 1
        else out
    )
    grid = (n // block_n, split, triton.cdiv(m, 32 if two_tiles else 16))
    _mxfp4_a8_linear_kernel[grid](
        x, weight, weight_scale, out, partials, m, x.stride(0), out.stride(0),
        N=n, K=k, K_PER_SPLIT=k // split, BLOCK_N=block_n, BLOCK_K=_BLOCK_K,
        SPLIT=split, TWO_TILES=two_tiles, num_warps=num_warps, num_stages=2,
    )  # fmt: skip
    if split > 1:
        block = 1024
        _mxfp4_a8_linear_reduce_kernel[(triton.cdiv(n, block), m)](
            partials, out, m, out.stride(0), N=n, SPLIT=split, BLOCK=block,
            num_warps=4,
        )  # fmt: skip
    return out
