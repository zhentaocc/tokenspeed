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

"""Dense16 GEMM on gfx950 with a non-power-of-two weight tile (144, 160, ...).

``C[M, N] = A[M, K] @ B[N, K].T`` in BF16, all three contiguous. Gluon layouts
need power-of-two dimensions, so a ``BLOCK_N0 + BLOCK_N1`` wide weight tile
(144 = 128 + 16, 160 = 128 + 32, 80 = 64 + 16, ...) is held as two
power-of-two sub-tiles, each with its own LDS ring and FP32 accumulator; both
read the same A fragment. The waves split the token rows (``WARPS_M x 1``),
so every wave runs ``BLOCK_N / 16`` MFMA columns, the odd factor included,
and LDS padding runs along K only.

Every program computes one ``BLOCK_M x BLOCK_N`` output tile over all of K
(or one ``SPLIT_K`` slice of it, accumulated into an FP32 output), with
direct-to-LDS buffer loads ``NUM_STAGES - 1`` K tiles ahead of the MFMA. A
weight tile narrower than 2048 elements per stage is loaded by part of the
waves; the rest repeat the same addresses. The odd tile widths exist to make
``cdiv(N, BLOCK_N) * cdiv(M, BLOCK_M)`` fill the 256 CUs in one round.

The programs of one weight tile are consecutive and, after the XCD remap,
share an XCD, so the row tiles of a weight tile meet it in that XCD's L2.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950._xcd import _remap_xcd

cdna4 = gl.amd.cdna4
async_copy = gl.amd.cdna4.async_copy

_POINTER_ALIGN_BYTES = gl.constexpr(16)


def _np2_launch_metadata(grid, kernel, args):
    m, n, k = args["M"], args["N"], args["K"]
    elem = args["a_ptr"].element_size()
    block_n = args["BLOCK_N0"] + args["BLOCK_N1"]
    column_tiles = triton.cdiv(n, block_n)
    row_tiles = triton.cdiv(m, args["BLOCK_M"])
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}, BN={block_n}]",
        "flops16": 2 * m * n * k,
        "bytes": (column_tiles * m * k + row_tiles * n * k + m * n) * elem,
    }


@gluon.constexpr_function
def _direct_load_layout(shared_layout, num_warps: int):
    """Register layout whose waves each write one contiguous LDS span.

    The first three offset bases of the padded shared layout are the eight
    elements of a lane's 16-byte load and the next six its lane, so one wave
    fills 512 elements; the following bases pick the wave, then the further
    loads of a lane. A tile of fewer than ``512 * num_warps`` elements leaves
    the top wave bits empty: those waves repeat the lower waves' loads.
    """
    bases = [list(b) for b in shared_layout.offset_bases]
    warp_bits = num_warps.bit_length() - 1
    rank = len(shared_layout.shape)
    warp = bases[9 : 9 + warp_bits]
    warp = warp + [[0] * rank for _ in range(warp_bits - len(warp))]
    return gl.DistributedLinearLayout(
        reg_bases=bases[0:3] + bases[9 + warp_bits :],
        lane_bases=bases[3:9],
        warp_bases=warp,
        block_bases=[],
        shape=shared_layout.shape,
    )


@gluon.constexpr_function
def _padded_layout(dot_layout, shape):
    """K-contiguous padded LDS layout for one operand tile.

    The library helper has no layout for 16-row tiles. Those take the 32-row
    layout less its top row bit, which keeps the same padding and lane-to-bank
    pattern.
    """
    layout = cdna4.compute_efficient_padded_shared_layout(
        dot_layout, shape, gl.bfloat16, is_k_contig=True
    )
    if layout is not None:
        return layout
    row_dim = 0 if dot_layout.operand_index == 0 else 1
    assert shape[row_dim] == 16, f"no padded layout for {shape}"
    wide = list(shape)
    wide[row_dim] = 32
    layout = cdna4.compute_efficient_padded_shared_layout(
        dot_layout, wide, gl.bfloat16, is_k_contig=True
    )
    top = [0, 0]
    top[row_dim] = 16
    return gl.PaddedSharedLayout(
        interval_padding_pairs=layout.interval_padding_pairs,
        offset_bases=[b for b in layout.offset_bases if list(b) != top],
        cga_layout=[],
        shape=list(shape),
    )


@gluon.jit
def _store_tile(
    c_ptr,
    acc,
    row0,
    col0,
    M,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    ATOMIC: gl.constexpr,
):
    lanes_n: gl.constexpr = BLOCK_N // 8 if BLOCK_N // 8 < 64 else 64
    if ATOMIC:
        # FP32 split-K partials: 4 contiguous outputs per lane.
        lanes_a: gl.constexpr = BLOCK_N // 4 if BLOCK_N // 4 < 64 else 64
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [64 // lanes_a, lanes_a], [NUM_WARPS, 1], [1, 0]
        )
        out = gl.convert_layout(acc, layout)
    else:
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [64 // lanes_n, lanes_n], [NUM_WARPS, 1], [1, 0]
        )
        out = gl.convert_layout(acc.to(c_ptr.dtype.element_ty), layout)
    offs_cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    offs_cn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    # N and every column offset are multiples of 16 elements.
    c_base = gl.multiple_of(c_ptr + row0.to(gl.int64) * N + col0, _POINTER_ALIGN_BYTES)
    mask = ((row0 + offs_cm)[:, None] < M) & ((col0 + offs_cn)[None, :] < N)
    offs = offs_cm[:, None] * N + offs_cn[None, :]
    if ATOMIC:
        gl.atomic_add(c_base + offs, out, mask=mask, sem="relaxed")
    else:
        cdna4.buffer_store(ptr=c_base, offsets=offs, stored_value=out, mask=mask)


@gluon.jit(
    launch_metadata=_np2_launch_metadata,
    do_not_specialize=("M", "a_ptr", "b_ptr", "c_ptr"),
)
def gluon_mm_a16w16_np2_gfx950(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N0: gl.constexpr,
    BLOCK_N1: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    SPLIT_K: gl.constexpr,
    LDS_PREFETCH: gl.constexpr,
):
    """One ``BLOCK_M x (BLOCK_N0 + BLOCK_N1)`` output tile; see the module doc.

    ``a_ptr`` is a contiguous ``[M, K]`` array, ``b_ptr`` a contiguous
    ``[N, K]`` one and ``c_ptr`` a contiguous ``[M, N]`` one (FP32 and zeroed
    when ``SPLIT_K > 1``), all 16-byte aligned. ``BLOCK_N1`` may be 0.
    """
    NUM_WARPS: gl.constexpr = WARPS_M * WARPS_N
    BLOCK_N: gl.constexpr = BLOCK_N0 + BLOCK_N1
    HAS_N1: gl.constexpr = BLOCK_N1 > 0
    BN1: gl.constexpr = BLOCK_N1 if HAS_N1 else 16
    gl.static_assert(K % (BLOCK_K * SPLIT_K) == 0, "np2 GEMM needs whole K tiles")
    K_TILES: gl.constexpr = K // BLOCK_K // SPLIT_K
    gl.static_assert(NUM_STAGES >= 2 + LDS_PREFETCH and K_TILES >= NUM_STAGES)
    ELEM_BYTES: gl.constexpr = a_ptr.dtype.element_ty.primitive_bitwidth // 8
    gl.static_assert(
        (BLOCK_M + 1) * K * ELEM_BYTES < 2**31
        and (BLOCK_N + 1) * K * ELEM_BYTES < 2**31
        and (BLOCK_M + 1) * N * 4 < 2**31,
        "np2 GEMM tile byte offsets must fit int32",
    )

    pid = gl.program_id(axis=0)
    num_m = gl.cdiv(M, BLOCK_M)
    num_n: gl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_tiles = num_m * num_n
    if NUM_XCDS > 1:
        pid = _remap_xcd(pid, num_tiles * SPLIT_K, NUM_XCDS)
    tile = pid // SPLIT_K
    k_split = pid % SPLIT_K
    pid_m = tile % num_m
    pid_n = tile // num_m
    row0 = pid_m * BLOCK_M
    col0 = pid_n * BLOCK_N
    col1 = col0 + BLOCK_N0
    k0 = k_split * (K_TILES * BLOCK_K)

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    shared_a: gl.constexpr = _padded_layout(dot_a, [BLOCK_M, BLOCK_K])
    shared_b0: gl.constexpr = _padded_layout(dot_b, [BLOCK_K, BLOCK_N0])
    shared_b1: gl.constexpr = _padded_layout(dot_b, [BLOCK_K, BN1])
    load_b0: gl.constexpr = _direct_load_layout(shared_b0, NUM_WARPS)
    load_b1: gl.constexpr = _direct_load_layout(shared_b1, NUM_WARPS)
    smem_b0 = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_K, BLOCK_N0], shared_b0
    )

    # Rows past M and weight rows past N clamp onto the last one, so every
    # load stays in bounds; the store mask drops their outputs.
    a_base = gl.multiple_of(a_ptr + row0.to(gl.int64) * K, _POINTER_ALIGN_BYTES)
    load_a: gl.constexpr = _direct_load_layout(shared_a, NUM_WARPS)
    smem_a = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_M, BLOCK_K], shared_a
    )
    offs_am = gl.arange(0, BLOCK_M, gl.SliceLayout(1, load_a))
    offs_ak = gl.arange(0, BLOCK_K, gl.SliceLayout(0, load_a))
    rows = gl.minimum(row0 + offs_am, M - 1) - row0
    a_offs = rows[:, None] * K + (k0 + offs_ak)[None, :]

    offs_b0n = gl.arange(0, BLOCK_N0, gl.SliceLayout(0, load_b0))
    offs_b0k = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b0))
    cols0 = gl.minimum(col0 + offs_b0n, N - 1) - col0
    b0_base = gl.multiple_of(b_ptr + col0.to(gl.int64) * K, _POINTER_ALIGN_BYTES)
    b0_offs = cols0[None, :] * K + (k0 + offs_b0k)[:, None]

    if HAS_N1:
        smem_b1 = gl.allocate_shared_memory(
            b_ptr.dtype.element_ty, [NUM_STAGES, BLOCK_K, BN1], shared_b1
        )
        offs_b1n = gl.arange(0, BN1, gl.SliceLayout(0, load_b1))
        offs_b1k = gl.arange(0, BLOCK_K, gl.SliceLayout(1, load_b1))
        cols1 = gl.minimum(col1 + offs_b1n, N - 1) - col0
        b1_offs = cols1[None, :] * K + (k0 + offs_b1k)[:, None]

    for s in gl.static_range(NUM_STAGES - 1):
        async_copy.buffer_load_to_shared(smem_a.index(s), a_base, a_offs + s * BLOCK_K)
        async_copy.buffer_load_to_shared(
            smem_b0.index(s), b0_base, b0_offs + s * BLOCK_K
        )
        if HAS_N1:
            async_copy.buffer_load_to_shared(
                smem_b1.index(s), b0_base, b1_offs + s * BLOCK_K
            )
        async_copy.commit_group()

    acc0 = gl.zeros((BLOCK_M, BLOCK_N0), gl.float32, mfma)
    acc1 = gl.zeros((BLOCK_M, BN1), gl.float32, mfma)
    if LDS_PREFETCH:
        # The fragments of tile t + 1 are read from LDS while the MFMAs of
        # tile t run, so the K tiles in flight are NUM_STAGES - 2.
        async_copy.wait_group(NUM_STAGES - 2)
        gl.barrier()
        a = async_copy.load_shared_relaxed(smem_a.index(0), dot_a)
        b0 = async_copy.load_shared_relaxed(smem_b0.index(0), dot_b)
        if HAS_N1:
            b1 = async_copy.load_shared_relaxed(smem_b1.index(0), dot_b)
        else:
            b1 = gl.zeros((BLOCK_K, BN1), b_ptr.dtype.element_ty, dot_b)
        for t in range(K_TILES):
            # Tile t + 1 has landed, and every wave is done with the buffer
            # of tile t - 1, which the next load refills.
            async_copy.wait_group(NUM_STAGES - 3)
            gl.barrier()
            k_next = gl.minimum(t + NUM_STAGES - 1, K_TILES - 1) * BLOCK_K
            refill = (t + NUM_STAGES - 1) % NUM_STAGES
            async_copy.buffer_load_to_shared(
                smem_a.index(refill), a_base, a_offs + k_next
            )
            async_copy.buffer_load_to_shared(
                smem_b0.index(refill), b0_base, b0_offs + k_next
            )
            if HAS_N1:
                async_copy.buffer_load_to_shared(
                    smem_b1.index(refill), b0_base, b1_offs + k_next
                )
            async_copy.commit_group()
            # Past the last tile this reads a reloaded copy nobody uses.
            nxt = (t + 1) % NUM_STAGES
            a_n = async_copy.load_shared_relaxed(smem_a.index(nxt), dot_a)
            b0_n = async_copy.load_shared_relaxed(smem_b0.index(nxt), dot_b)
            acc0 = cdna4.mfma(a, b0, acc0)
            if HAS_N1:
                b1_n = async_copy.load_shared_relaxed(smem_b1.index(nxt), dot_b)
                acc1 = cdna4.mfma(a, b1, acc1)
                b1 = b1_n
            a = a_n
            b0 = b0_n
    else:
        for t in range(K_TILES):
            async_copy.wait_group(NUM_STAGES - 2)
            gl.barrier()
            # The last NUM_STAGES - 1 iterations reload the last tile (an L2
            # hit) into a buffer no MFMA reads, which keeps the wait counts
            # uniform.
            k_next = gl.minimum(t + NUM_STAGES - 1, K_TILES - 1) * BLOCK_K
            refill = (t + NUM_STAGES - 1) % NUM_STAGES
            async_copy.buffer_load_to_shared(
                smem_a.index(refill), a_base, a_offs + k_next
            )
            async_copy.buffer_load_to_shared(
                smem_b0.index(refill), b0_base, b0_offs + k_next
            )
            if HAS_N1:
                async_copy.buffer_load_to_shared(
                    smem_b1.index(refill), b0_base, b1_offs + k_next
                )
            async_copy.commit_group()
            cur = t % NUM_STAGES
            a = async_copy.load_shared_relaxed(smem_a.index(cur), dot_a)
            b0 = async_copy.load_shared_relaxed(smem_b0.index(cur), dot_b)
            acc0 = cdna4.mfma(a, b0, acc0)
            if HAS_N1:
                b1 = async_copy.load_shared_relaxed(smem_b1.index(cur), dot_b)
                acc1 = cdna4.mfma(a, b1, acc1)
    async_copy.wait_group(0)

    ATOMIC: gl.constexpr = SPLIT_K > 1
    _store_tile(c_ptr, acc0, row0, col0, M, N, BLOCK_M, BLOCK_N0, NUM_WARPS, ATOMIC)
    if HAS_N1:
        _store_tile(c_ptr, acc1, row0, col1, M, N, BLOCK_M, BN1, NUM_WARPS, ATOMIC)


class Np2Config(NamedTuple):
    block_m: int
    block_n0: int
    block_n1: int
    block_k: int
    warps_m: int
    warps_n: int
    num_stages: int
    num_xcds: int = 8
    split_k: int = 1
    # Read the next K tile's fragments from LDS during this tile's MFMAs.
    prefetch: int = 0

    @property
    def block_n(self) -> int:
        return self.block_n0 + self.block_n1


def _pow2(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


def lds_bytes(cfg: Np2Config) -> int:
    """LDS of the rings, padding (1/64 or less with these layouts) included."""
    raw = cfg.num_stages * cfg.block_k * (cfg.block_m + cfg.block_n) * 2
    return raw + raw // 32


def config_fits(cfg: Np2Config, M: int, N: int, K: int) -> bool:
    """Whether the kernel accepts ``cfg`` for this problem."""
    c = cfg
    nw = c.warps_m * c.warps_n
    # Row strides keep the 16-byte alignment the kernel states (multiple_of).
    if N % 16 or K % 16:
        return False
    if not (_pow2(c.block_m) and _pow2(c.block_n0) and _pow2(c.block_k)):
        return False
    if c.block_n1 and not _pow2(c.block_n1):
        return False
    if nw not in (4, 8) or not _pow2(c.warps_m):
        return False
    if c.block_m < 16 * c.warps_m:
        return False
    for width in (c.block_n0, c.block_n1 or 16):
        if width < 16 * c.warps_n:
            return False
    # Every direct-to-LDS load is one 16-byte run per lane of a full wave.
    for rows in (c.block_m, c.block_n0, c.block_n1 or 16):
        if rows * c.block_k < 512:
            return False
    if K % (c.block_k * c.split_k) or K // c.block_k // c.split_k < c.num_stages:
        return False
    if c.num_stages < 2 + c.prefetch:
        return False
    # In-tile offsets are int32 (the kernel's static_assert).
    if (
        max((c.block_m + 1) * K * 2, (c.block_n + 1) * K * 2, (c.block_m + 1) * N * 4)
        >= 2**31
    ):
        return False
    return lds_bytes(c) <= 160 * 1024


def num_tiles(cfg: Np2Config, M: int, N: int) -> int:
    return triton.cdiv(M, cfg.block_m) * triton.cdiv(N, cfg.block_n)


def _options(cfg: Np2Config, N: int, K: int) -> dict[str, int]:
    return dict(
        N=N,
        K=K,
        BLOCK_M=cfg.block_m,
        BLOCK_N0=cfg.block_n0,
        BLOCK_N1=cfg.block_n1,
        BLOCK_K=cfg.block_k,
        WARPS_M=cfg.warps_m,
        WARPS_N=cfg.warps_n,
        NUM_STAGES=cfg.num_stages,
        NUM_XCDS=cfg.num_xcds,
        SPLIT_K=cfg.split_k,
        LDS_PREFETCH=cfg.prefetch,
        num_warps=cfg.warps_m * cfg.warps_n,
        waves_per_eu=1,
    )


def launch_gluon_mm_a16w16_np2_gfx950(
    A: torch.Tensor,
    B: torch.Tensor,
    out: torch.Tensor | None,
    cfg: Np2Config,
    *,
    partials: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute dense ``A @ B.T`` with ``cfg``'s np2 tiles in one launch.

    Args:
        A: Contiguous ``[M, K]`` BF16 activation.
        B: Contiguous ``[N, K]`` BF16 weight.
        out: Contiguous ``[M, N]`` BF16 destination or None.
        cfg: Tile config; ``config_fits(cfg, M, N, K)`` must hold.
        partials: With ``cfg.split_k > 1``, a ``[M, N]`` FP32 scratch the
            launch zeroes and accumulates into (allocated when None).

    Returns:
        ``[M, N]`` BF16 product.
    """
    M, K = A.shape
    N = B.shape[0]
    if not config_fits(cfg, M, N, K):
        raise ValueError(f"np2 GEMM config {cfg} does not fit M={M}, N={N}, K={K}")
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise ValueError(f"np2 GEMM expects BF16 inputs, got {A.dtype} {B.dtype}")
    if not A.is_contiguous() or not B.is_contiguous() or B.shape[1] != K:
        raise ValueError("np2 GEMM expects contiguous [M, K] and [N, K] inputs")
    if out is not None and (
        out.shape != (M, N) or not out.is_contiguous() or out.dtype != torch.bfloat16
    ):
        raise ValueError(f"np2 GEMM out must be a contiguous [{M}, {N}] BF16 tensor")
    if partials is not None and (
        partials.shape != (M, N)
        or not partials.is_contiguous()
        or partials.dtype != torch.float32
    ):
        raise ValueError(
            f"np2 GEMM partials must be a contiguous [{M}, {N}] FP32 tensor"
        )
    align = _POINTER_ALIGN_BYTES.value
    for t in (A, B, out, partials):
        if t is not None and t.data_ptr() % align:
            raise ValueError(f"np2 GEMM operands must be {align}-byte aligned")
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=A.device)
    grid = num_tiles(cfg, M, N) * cfg.split_k
    if cfg.split_k == 1:
        gluon_mm_a16w16_np2_gfx950[(grid,)](A, B, out, M, **_options(cfg, N, K))
        return out
    if partials is None:
        partials = torch.empty((M, N), dtype=torch.float32, device=A.device)
    partials.zero_()
    gluon_mm_a16w16_np2_gfx950[(grid,)](A, B, partials, M, **_options(cfg, N, K))
    out.copy_(partials)
    return out


NP2_ENV = "TOKENSPEED_GLUON_NP2"
_ENABLED = os.environ.get(NP2_ENV, "0") == "1"
# (N, K) -> (min M, max M, config): the M ranges where the kernel beat tuned
# hipBLASLt on MI355X in three separate runs (median; cold weights, HIP
# graph; research/gluon_decode_gemm/bench_np2.py).
_CONFIGS: dict[tuple[int, int], tuple[tuple[int, int, Np2Config], ...]] = {
    # Qwen3.8-27B gdn_in: 64 x 80 tiles (206 weight tiles) at 17-64 rows, and
    # 128 x 144 tiles (2 x 115) at 225-256 rows.
    (16480, 5120): (
        # 16 rows and fewer stay on the GEMV path (gemv.py buckets).
        (17, 64, Np2Config(64, 64, 16, 128, 4, 1, 3)),
        (225, 256, Np2Config(128, 128, 16, 64, 4, 1, 4)),
    ),
}


def select_gluon_mm_a16w16_np2_gfx950(M: int, N: int, K: int) -> Np2Config | None:
    """The measured config for ``(M, N, K)``, or None to leave it to hipBLASLt."""
    for lo, hi, cfg in _CONFIGS.get((N, K), ()):
        if lo <= M <= hi:
            return cfg
    return None


def supports_gluon_mm_a16w16_np2_gfx950(M: int, N: int, K: int) -> bool:
    """Whether the opt-in (``TOKENSPEED_GLUON_NP2=1``) kernel takes (M, N, K)."""
    return _ENABLED and select_gluon_mm_a16w16_np2_gfx950(M, N, K) is not None


def gluon_mm_a16w16_np2_gfx950_mm(
    A: torch.Tensor, W: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``A @ W.T`` in BF16 with the measured config for this shape."""
    M, K = A.shape
    N = W.shape[0]
    cfg = select_gluon_mm_a16w16_np2_gfx950(M, N, K)
    if cfg is None:
        raise ValueError(f"no np2 GEMM config for M={M} N={N} K={K}")
    align = _POINTER_ALIGN_BYTES.value
    if any(t is not None and t.data_ptr() % align for t in (A, W, out)):
        # The registry has no alignment trait for dense BF16 GEMMs.
        return torch.mm(A, W.t(), out=out)
    return launch_gluon_mm_a16w16_np2_gfx950(A, W, out, cfg)
