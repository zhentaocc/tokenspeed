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

"""Sparse MoE stages with BF16 or block-FP8 experts (``moe.py`` for MXFP4
experts).

The block computes what ``moe.py`` computes, with BF16 weights and
activations and the roundings of TokenSpeed's BF16 MoE path at one row
(``gluon_bf16_moe`` with FP32 atomic combine, and BF16 dense projections for
the shared expert):

* a routed expert's gate and up projections stay FP32, and its intermediate
  is ``bf16(silu(gate) * up)``;
* the shared expert's gate and up projections are rounded to BF16 first;
* each routed expert's down projection stays FP32: the routed sum
  ``sum_k w_k down_k`` is rounded to BF16 once. The shared expert's down
  projection is rounded to BF16.

Routing (M3 and :func:`moe.routing`) and the block output are as in
``moe.py``. The stages read the weights in place: the routed experts'
``w13`` (gate rows, then up rows) and ``w2``, and the shared expert's fused
``gate_up_proj`` and ``down_proj``, all row-major.

* expert up (M4), ``RANKS INTER / 16`` tasks (in rounds past the grid):
  rank ``r`` (``TOP_K``: the shared expert) x 16 intermediate columns; at
  one row, half as many tasks of two such blocks each, loaded together. A routed task streams one unit per row
  (the row's expert), two in flight; a shared task reads its weights once
  for every row. M4 publishes the intermediates as BF16 pairs (``dnb``).
* expert down (M5), ``HIDDEN / 16`` tasks of 16 hidden columns. A task's chains are the
  (row, rank) down projections, 16 per rank-3 BF16 MFMA, as in ``moe.py``.
  The epilogue is ``moe.down_epilogue``.

Block-FP8 routed experts (E4M3 ``w13`` / ``w2`` with one FP32 scale per
128 x 128 block, TokenSpeed's ``gluon_fp8_block_precomputed_moe_apply``
checkpoints) run the same stages: each weight tile widens exactly to BF16
in registers (every E4M3 value is a BF16 value), and each 128-value K
block's MFMA sum is multiplied by its FP32 scale in FP32, as TokenSpeed's
block-FP8 warp-decode MoE scales in FP32. (Widening to ``bf16(value *
scale)`` first, as the exact block-FP8 MFMA prefill path does, rounds every
weight to BF16 and lowered Qwen4-35B-A3B's MTP acceptance at one request
from 3.3 to 3.0 tokens per step.) The loads stay FP8, so the stages stream
half the bytes of BF16 experts. The shared expert stays BF16, so
M5 orders the chains routed first, then the shared ones
(:func:`moe.split_chain_rows`): a chain group then loads one type, except
at most one group that holds both.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_uniform_i32
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import bf16, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import moe
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.dims import Dims

COLUMNS = gl.constexpr(16)  # intermediate columns of an M4 task
# Blocks an M4 task streams at one row: two, in flight together (a row's
# one unit alone left most of a task's load latency exposed, in two rounds).
ROW_BLOCKS = gl.constexpr(2)
# M5 holds a chain's intermediate in LDS as its first LO_PAIRS BF16 pairs
# and the rest, each a power of two.
LO_PAIRS = gl.constexpr(256)


def _hi_pairs(inter: int) -> int:
    return max(0, inter // 2 - int(LO_PAIRS))


def unsupported(dims: Dims) -> list[str]:
    """The preconditions of the BF16 expert stages that ``dims`` breaks."""
    pairs, hi = dims.inter // 2, _hi_pairs(dims.inter)
    if pairs < int(LO_PAIRS) or (hi and hi & (hi - 1)) or (pairs // 64) * 64 != pairs:
        # M5's LDS rows: 256 pairs, then a power of two, in parts of 64.
        return [f"BF16 experts: inter {dims.inter} is not 512 plus a power of two"]
    return []


def up_blocks(dims: Dims) -> int:
    """16-column blocks of every rank's intermediate."""
    return dims.ranks * (dims.inter // int(COLUMNS))


def up_tasks(rows: int, dims: Dims) -> int:
    """M4's tasks at ``rows`` rows: one per block, or past one row one per
    ``ROW_BLOCKS`` blocks of a rank."""
    return up_blocks(dims) // (int(ROW_BLOCKS) if rows == 1 else 1)


def regions(dims: Dims) -> tuple[tuple[str, int], ...]:
    """The mailbox regions of M3 to M5."""
    return (
        ("lg", dims.experts // 2),  # router logits, BF16 pairs
        ("sg", 1),  # shared expert gate logit (f32)
        # each rank's intermediate, BF16 pairs (RANKS * INTER / 2)
        ("dnb", dims.ranks * dims.inter // 2),
    )


def stages(
    bases: dict[str, int], rows: int, X: str, W: str, OUT: tuple[str, ...], dims: Dims
) -> tuple[Stage, ...]:
    """M3-M5 for ``rows`` rows (arguments as ``moe.stages``)."""
    m3, m4, m5 = placement(bases, ("m3", "m4", "m5"))
    return (
        Stage(
            "m3",
            dims.router_tasks * -(-rows // moe.router_rows(rows)),
            m3,
            reads=(X + "xbf",),
            writes=("lg", "sg"),
        ),
        Stage("m4", up_tasks(rows, dims), m4, reads=("lg", X + "xbf"), writes=("dnb",)),
        Stage(
            "m5",
            dims.column_tasks,
            m5,
            reads=("lg", "dnb", W, X + "inj", "sg"),
            writes=OUT,
        ),
    )


@aggregate
class Weights:
    """The MoE block's BF16 weights (``weights.MoeBf16Weights``), read in
    place."""

    router_w: gl.tensor  # router, BF16 [EXPERTS, HIDDEN]
    gate_w: gl.tensor  # shared expert gate, BF16 [HIDDEN]
    w13: gl.tensor  # routed gate / up, BF16 [EXPERTS, 2 INTER, HIDDEN]
    w2: gl.tensor  # routed down, BF16 [EXPERTS, HIDDEN, INTER]
    shared_gu: gl.tensor  # shared gate / up, BF16 [2 INTER, HIDDEN]
    shared_dn: gl.tensor  # shared down, BF16 [HIDDEN, INTER]
    # Block-FP8 experts' FP32 scales [EXPERTS, 2 INTER / 128, HIDDEN / 128]
    # and [EXPERTS, HIDDEN / 128, INTER / 128]; unread for BF16 experts.
    w13_s: gl.tensor
    w2_s: gl.tensor


@gluon.jit
def _up_tiles(w, PLAN: gl.constexpr):
    """Issue the loads of one M4 unit: the gate rows of the task's 16
    columns (16-row block ``q`` of ``w``) and their up rows (block
    ``BLOCKS + q``). ``w`` points at block ``q`` of an expert's gate / up."""
    HIDDEN: gl.constexpr = schedule.dims(PLAN).hidden
    BLOCKS: gl.constexpr = schedule.dims(PLAN).inter // COLUMNS
    return bf16.load_row_major_tiles(
        w,
        nb0=0,
        K=HIDDEN,
        kit0=0,
        KITS=HIDDEN // 32,
        SPLIT=4,
        NW=2,
        GROUP=1,
        GROUP_STRIDE=BLOCKS,
    )


@gluon.jit
def _up_scales(weights, expert, q, PLAN: gl.constexpr):
    """The block-FP8 scales of one M4 unit's chain steps (:func:`_up_tiles`
    of block ``q`` of ``expert``): step ``i`` reads K block ``i`` (4 split
    waves of 32 values), and its columns 0-15 the gate rows' scale row, 16-31
    the up rows'. One ``[32]`` vector per step, in the MFMA result's column
    layout."""
    HIDDEN: gl.constexpr = schedule.dims(PLAN).hidden
    INTER: gl.constexpr = schedule.dims(PLAN).inter
    KB: gl.constexpr = HIDDEN // 128
    ml: gl.constexpr = bf16.mfma_layout(4, 2)
    n = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, ml)))
    row = (gl.where(n < 16, 0, INTER) + q * COLUMNS) // 128
    base = weights.w13_s + (expert.to(gl.int64) * (2 * INTER // 128) + row) * KB
    scales = ()
    for i in gl.static_range(KB):
        scales += (gl.load(base + i),)
    return scales


@gluon.jit
def _scaled_gemv(x_smem, tiles, scales, FIRST: gl.constexpr):
    """``bf16.gemv`` of row ``FIRST`` and an M4 unit's FP8 tiles ``[4, 32,
    32]``, one per 128-value K block: each block's MFMA sum of the tile's
    values (every E4M3 value is a BF16 value), times its columns' scales
    (:func:`_up_scales`) in FP32."""
    SPLIT: gl.constexpr = tiles[0].shape[0]
    NW: gl.constexpr = tiles[0].shape[2] // 16
    al: gl.constexpr = bf16.a_layout(SPLIT, NW)
    ml: gl.constexpr = bf16.mfma_layout(SPLIT, NW)
    zero = gl.zeros([SPLIT, 16, 16 * NW], gl.float32, ml)
    acc = zero
    for i in gl.static_range(len(tiles)):
        a = bf16._a_tile(x_smem, i * SPLIT, FIRST, 1, SPLIT, al)
        block = gl.amd.cdna4.mfma(a, tiles[i].to(gl.bfloat16), zero)
        acc += block * gl.expand_dims(gl.expand_dims(scales[i], 0), 1)
    return mx.gemv_result(acc, 1)


@gluon.jit
def _swiglu(out, ROUND: gl.constexpr):
    """``bf16(silu(gate) * up)`` of a GEMV result ``out [RP, 32]`` (gate in
    columns 0-15, up in 16-31), as FP32 ``[RP, 16]``. With ``ROUND``, gate
    and up are rounded to BF16 first."""
    RP: gl.constexpr = out.shape[0]
    if ROUND:
        out = out.to(gl.bfloat16).to(gl.float32)
    out = gl.reshape(out, [RP, 2, 16])
    lay: gl.constexpr = out.type.layout
    half = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(2, lay)))[None, :, None]
    gate = gl.sum(gl.where(half == 0, out, 0.0), axis=1)
    up = gl.sum(gl.where(half == 1, out, 0.0), axis=1)
    sig = 1.0 / (1.0 + gl.exp(-gate))
    return ((gate * sig) * up).to(gl.bfloat16).to(gl.float32)


@gluon.jit
def up_stage(mb, task, weights, X: gl.constexpr):
    """M4 task ``task``: rank ``task // BLOCKS``, intermediate columns
    ``16 (task % BLOCKS) ..`` of every row (``BLOCKS = INTER / 16``),
    published as BF16 pairs of ``dnb``.
    At one row, a task streams ``ROW_BLOCKS`` blocks of a rank
    (:func:`_row_up_stage`).

    Args:
        weights: The block's :class:`Weights`.
        X: Region prefix of the MLP mixer (its BF16 rows ``xbf``).
    """
    mb.stamp("m4", trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    if R == 1:
        _row_up_stage(mb, task, weights, X)
    else:
        _rows_up_stage(mb, task, weights, X)
    mb.stamp("m4", trace.COMPUTED)
    mb.stamp("m4", trace.END)


@gluon.jit
def _row_up_stage(mb, task, weights, X: gl.constexpr):
    """M4 task ``task`` of a one-row launch: blocks ``q`` and ``q + BLOCKS /
    ROW_BLOCKS ..`` of rank ``task // (BLOCKS / ROW_BLOCKS)``, their loads in
    flight together. Each block's GEMV and epilogue are those of a block
    task (:func:`_rows_up_stage`), so the bits are the same."""
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    INTER: gl.constexpr = D.inter
    TOP_K: gl.constexpr = D.top_k
    BLOCKS: gl.constexpr = INTER // COLUMNS
    gl.static_assert(BLOCKS % ROW_BLOCKS == 0)
    PER: gl.constexpr = BLOCKS // ROW_BLOCKS
    rank = task // PER
    q = task % PER
    FP8: gl.constexpr = weights.w13.dtype.element_ty == gl.float8e4nv
    x_smem, _ = bf16.load_rows(mb, X + "xbf", 0, HIDDEN, 1)
    routes = moe.routing(mb)
    mb.stamp("m4", trace.READY)
    if FP8:
        # The routed (FP8) and shared (BF16) weights differ in type, so each
        # takes its own branch, with its own names.
        if rank < TOP_K:
            expert = _expert(routes, rank, 0)
            w8 = _expert_rows(weights, expert, q, mb.plan)
            loaded8 = ()
            scales = ()
            for j in gl.static_range(ROW_BLOCKS):
                loaded8 += (_up_tiles(w8 + j * (PER * COLUMNS * HIDDEN), mb.plan),)
                scales += (_up_scales(weights, expert, q + j * PER, mb.plan),)
            gl.amd.hint.sched_barrier()
            for j in gl.static_range(ROW_BLOCKS):
                out = _scaled_gemv(x_smem, loaded8[j], scales[j], 0)
                pair = (rank * INTER + (q + j * PER) * COLUMNS) // 2
                mx.put_bf16(mb, "dnb", pair, gl.reshape(_swiglu(out, False), [16]))
        else:
            ws = weights.shared_gu + q * (COLUMNS * HIDDEN)
            loaded16 = ()
            for j in gl.static_range(ROW_BLOCKS):
                loaded16 += (_up_tiles(ws + j * (PER * COLUMNS * HIDDEN), mb.plan),)
            gl.amd.hint.sched_barrier()
            for j in gl.static_range(ROW_BLOCKS):
                out = bf16.gemv(x_smem, loaded16[j], FIRST=0, ROWS=1)
                pair = (rank * INTER + (q + j * PER) * COLUMNS) // 2
                mx.put_bf16(mb, "dnb", pair, gl.reshape(_swiglu(out, True), [16]))
    else:
        if rank < TOP_K:
            w = _expert_rows(weights, _expert(routes, rank, 0), q, mb.plan)
        else:
            w = weights.shared_gu + q * (COLUMNS * HIDDEN)
        loaded = ()
        for j in gl.static_range(ROW_BLOCKS):
            loaded += (_up_tiles(w + j * (PER * COLUMNS * HIDDEN), mb.plan),)
        gl.amd.hint.sched_barrier()
        for j in gl.static_range(ROW_BLOCKS):
            out = bf16.gemv(x_smem, loaded[j], FIRST=0, ROWS=1)
            pair = (rank * INTER + (q + j * PER) * COLUMNS) // 2
            # The shared expert rounds gate and up to BF16 first.
            if rank < TOP_K:
                values = _swiglu(out, False)
            else:
                values = _swiglu(out, True)
            mx.put_bf16(mb, "dnb", pair, gl.reshape(values, [16]))


@gluon.jit
def _rows_up_stage(mb, task, weights, X: gl.constexpr):
    """M4 task ``task`` past one row: rank ``task // BLOCKS``, block ``task %
    BLOCKS`` (see :func:`up_stage`)."""
    D: gl.constexpr = schedule.dims(mb.plan)
    HIDDEN: gl.constexpr = D.hidden
    INTER: gl.constexpr = D.inter
    TOP_K: gl.constexpr = D.top_k
    BLOCKS: gl.constexpr = INTER // COLUMNS
    R: gl.constexpr = schedule.rows(mb.plan)
    rank = task // BLOCKS
    q = task % BLOCKS
    # M2 published the rows before M3 ran: the poll returns at once, and each
    # GEMV then waits only for its own weights.
    x_smem, _ = bf16.load_rows(mb, X + "xbf", 0, HIDDEN, R)
    routes = moe.routing(mb)
    mb.stamp("m4", trace.READY)
    pair = (rank * INTER + q * COLUMNS) // 2
    FP8: gl.constexpr = weights.w13.dtype.element_ty == gl.float8e4nv
    if rank < TOP_K:
        # One unit per row: the row's expert. Two in flight; unit u + 2
        # issues once unit u's registers are free.
        loaded = ()
        scales = ()
        for u in gl.static_range(min(R, 2)):
            expert = _expert(routes, rank, u)
            loaded += (_up_tiles(_expert_rows(weights, expert, q, mb.plan), mb.plan),)
            if FP8:
                scales += (_up_scales(weights, expert, q, mb.plan),)
        for u in gl.static_range(R):
            if FP8:
                out = _scaled_gemv(x_smem, loaded[u], scales[u], u)
            else:
                out = bf16.gemv(x_smem, loaded[u], FIRST=u, ROWS=1)
            gl.amd.hint.sched_barrier()
            if u + 2 < R:
                expert = _expert(routes, rank, u + 2)
                loaded += (
                    _up_tiles(_expert_rows(weights, expert, q, mb.plan), mb.plan),
                )
                if FP8:
                    scales += (_up_scales(weights, expert, q, mb.plan),)
            mx.put_bf16(mb.row(u), "dnb", pair, gl.reshape(_swiglu(out, False), [16]))
    else:
        tiles = _up_tiles(weights.shared_gu + q * (COLUMNS * HIDDEN), mb.plan)
        rows = bf16.gemv(x_smem, tiles, FIRST=0, ROWS=R)
        mx.put_bf16_rows(mb, "dnb", pair, _swiglu(rows, True))


@gluon.jit
def _expert(routes, rank, r: gl.constexpr):
    """Row ``r``'s rank-``rank`` expert. Wave-uniform, so the loads take a
    scalar base."""
    return wave_uniform_i32(moe._pick(moe._route_row(routes, r)[0], rank))


@gluon.jit
def _expert_rows(weights, expert, q, PLAN: gl.constexpr):
    """The gate rows of block ``q`` of ``expert``."""
    HIDDEN: gl.constexpr = schedule.dims(PLAN).hidden
    INTER: gl.constexpr = schedule.dims(PLAN).inter
    return weights.w13 + (expert.to(gl.int64) * (2 * INTER) + q * COLUMNS) * HIDDEN


@gluon.constexpr_function
def _batch_layouts(num_warps):
    """Rank-3 BF16 MFMA over a group of 16 M5 chains, and its operands."""
    return (
        bf16.mfma_layout(num_warps, 1),
        bf16.a_layout(num_warps, 1),
        bf16.b_layout(num_warps, 1),
    )


@gluon.constexpr_function
def _group_kind(fp8, group, rows, top_k):
    """How M5's chain group ``group`` loads its weights: ``BF16`` (BF16
    experts), or with FP8 experts (split chain order) ``ROUTED`` (FP8 only),
    ``SHARED`` (BF16 only) or ``MIXED`` (both)."""
    if not fp8:
        return BF16.value
    if (group + 1) * 16 <= rows * top_k:
        return ROUTED.value
    if group * 16 >= rows * top_k:
        return SHARED.value
    return MIXED.value


BF16 = gl.constexpr(0)
ROUTED = gl.constexpr(1)
SHARED = gl.constexpr(2)
MIXED = gl.constexpr(3)


@gluon.jit
def _down_tiles(
    task, group: gl.constexpr, experts, weights, R: gl.constexpr, PLAN: gl.constexpr
):
    """Issue the weight loads of chains ``16 group ..`` of M5 task ``task``:
    each chain's ``[16 hidden columns, INTER]`` rows, one ``[16, 32, 16]``
    B tile per k-iteration. Chains past the last row load nothing. FP8
    experts' chains are in :func:`moe.split_chain_rows` order, so most groups
    load one type (:func:`_group_kind`)."""
    D: gl.constexpr = schedule.dims(PLAN)
    HIDDEN: gl.constexpr = D.hidden
    INTER: gl.constexpr = D.inter
    TOP_K: gl.constexpr = D.top_k
    RANKS: gl.constexpr = D.ranks
    FP8: gl.constexpr = weights.w2.dtype.element_ty == gl.float8e4nv
    KIND: gl.constexpr = _group_kind(FP8, group, R, TOP_K)
    NW: gl.constexpr = gl.num_warps()
    bl: gl.constexpr = _batch_layouts(NW)[2]
    cb = group * 16 + gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(2, bl)))
    kb = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, bl)))
    nb = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(1, bl)))
    eb = moe._chain_values(experts, cb, R, RANKS, FP8)
    if FP8:
        used, _, rank = moe.split_chain_rows(cb, R, TOP_K)
    else:
        used, _, rank = moe._chain_rows(cb, R, RANKS)
    routed = used & (rank < TOP_K)
    rows = (task * 16 + nb)[None, None, :] * INTER + kb[None, :, None]
    shared = used & (rank >= TOP_K)
    routed_base = weights.w2 + eb.to(gl.int64)[:, None, None] * (HIDDEN * INTER) + rows
    shared_base = weights.shared_dn + rows
    # The routed chains' scales of each K block of their 16 hidden columns,
    # in the MFMA result's chain layout (1 for the shared chains).
    sl: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, _batch_layouts(NW)[0]))
    if FP8:
        scale_base = gl.convert_layout(
            weights.w2_s
            + (eb.to(gl.int64) * (HIDDEN // 128) + task * 16 // 128) * (INTER // 128),
            sl,
        )
    if KIND == ROUTED:
        # Every chain routed: unmasked FP8 loads.
        scales = ()
        for j in gl.static_range(INTER // 128):
            scales += (gl.load(scale_base + j),)
        tiles = ()
        for i in gl.static_range(INTER // 32):
            tiles += ((gl.load(routed_base + i * 32), scales[i // 4]),)
    elif KIND == SHARED:
        tiles = ()
        for i in gl.static_range(INTER // 32):
            tiles += (gl.load(shared_base + i * 32, mask=shared[:, None, None]),)
    elif KIND == MIXED:
        # Two loads, each masked to its chains (the other's lanes hold 0).
        routed_s = gl.convert_layout(routed, sl)
        scales = ()
        for j in gl.static_range(INTER // 128):
            scales += (gl.load(scale_base + j, mask=routed_s, other=1.0),)
        tiles = ()
        for i in gl.static_range(INTER // 32):
            tiles += (
                (
                    gl.load(
                        routed_base + i * 32, mask=routed[:, None, None], other=0.0
                    ),
                    gl.load(
                        shared_base + i * 32, mask=shared[:, None, None], other=0.0
                    ),
                    scales[i // 4],
                ),
            )
    else:
        base = gl.where(
            routed[:, None, None],
            weights.w2 + eb.to(gl.int64)[:, None, None] * (HIDDEN * INTER) + rows,
            weights.shared_dn + rows,
        )
        tiles = ()
        for i in gl.static_range(INTER // 32):
            tiles += (gl.load(base + i * 32, mask=used[:, None, None], other=0.0),)
    return tiles


@gluon.jit
def _down_tile(tile, KIND: gl.constexpr):
    """A :func:`_down_tiles` tile as the BF16 B operand: a BF16 tile itself,
    an FP8 tile's values (every E4M3 value is a BF16 value; the chain group
    scales its sums), and a ``MIXED`` tile its routed chains' FP8 values or
    the shared chains' BF16 values (a chain's other load holds 0, so the sum
    is exactly one of them)."""
    if KIND == ROUTED:
        b = tile[0].to(gl.bfloat16)
    elif KIND == MIXED:
        fp8, shared, _ = tile
        b = (fp8.to(gl.float32) + shared.to(gl.float32)).to(gl.bfloat16)
    else:
        b = tile
    return b


@gluon.jit
def _down_inputs(mb, task, M: gl.constexpr, W: gl.constexpr, SPLIT: gl.constexpr):
    """Poll M5 task ``task``'s inputs for every row: ``moe.block_inputs``,
    then each chain's intermediate into LDS.

    Returns:
        ``(x_lo, x_hi, block)``: BF16 ``[S, 512]`` and ``[S, INTER - 512]``
        (``x_lo`` again when INTER is 512) in LDS, values ``0 .. 511`` and ``512 ..``
        of each chain (chain ``c`` in row ``c``, ``S =
        moe._chain_slots(rows)``, or with ``SPLIT`` in
        :func:`moe.split_chain_rows` order; rows past the chains hold 0; LDS shapes
        are powers of 2), and ``moe.block_inputs``.
    """
    D: gl.constexpr = schedule.dims(mb.plan)
    INTER: gl.constexpr = D.inter
    RANKS: gl.constexpr = D.ranks
    PAIRS: gl.constexpr = INTER // 2  # a chain's pairs
    PARTS: gl.constexpr = PAIRS // 64
    HI: gl.constexpr = PAIRS - LO_PAIRS
    R: gl.constexpr = schedule.rows(mb.plan)
    S: gl.constexpr = moe._chain_slots(R, RANKS)
    NW: gl.constexpr = gl.num_warps()
    block = moe.block_inputs(mb, task, M, W)
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    lo = gl.allocate_shared_memory(gl.int32, [S, LO_PAIRS], flat)
    hi = None
    if HI > 0:
        hi = gl.allocate_shared_memory(gl.int32, [S, HI], flat)
    # A chain's pairs in parts of 64, a part's chains across the waves.
    # Throttle: wave 0 first waits for M4's tasks.
    wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    cs = gl.arange(0, S, gl.SliceLayout(1, wl))
    if SPLIT:
        ok, row, rank = moe.split_chain_rows(cs, R, RANKS - 1)
    else:
        ok, row, rank = moe._chain_rows(cs, R, RANKS)
    p = gl.arange(0, 64, gl.SliceLayout(0, wl))[None, :]
    first = mb.row_offset(row)[:, None] + gl.where(
        ok[:, None], rank[:, None] * PAIRS, 0
    )
    mb.row(R - 1).pre_poll_spread("dnb", RANKS * PAIRS)
    for part in gl.static_range(0, PARTS, 4):
        offsets = ()
        for j in gl.static_range(part, min(part + 4, PARTS)):
            offsets += (mb.pairs("dnb", first + j * 64 + p),)
        got = mb.poll_pairs(offsets)
        for j in gl.static_range(len(got)):
            value = gl.where(ok[:, None], got[j], 0)
            if part + j < LO_PAIRS // 64:
                lo.slice((part + j) * 64, 64, 1).store(value)
            else:
                hi.slice((part + j) * 64 - LO_PAIRS, 64, 1).store(value)
    gl.barrier()
    x_lo = lo.reinterpret(gl.bfloat16, [S, 2 * LO_PAIRS], flat)
    # Without values past 511 nothing reads x_hi (:func:`_down_chain_group`).
    x_hi = x_lo
    if HI > 0:
        x_hi = hi.reinterpret(gl.bfloat16, [S, 2 * HI], flat)
    return x_lo, x_hi, block


@gluon.jit
def _down_chain_group(
    x_lo, x_hi, tiles, group: gl.constexpr, INTER: gl.constexpr, KIND: gl.constexpr
):
    """The rank-batched MFMA chain of chains ``16 group ..``: each chain's
    intermediate (LDS rows of :func:`_down_inputs`, broadcast to every MFMA
    row) times its tiles. With FP8 routed chains each 128-value K block's
    sum is multiplied by the chain's scale of the block in FP32 (1 for a
    shared chain of a ``MIXED`` group)."""
    mma: gl.constexpr = _batch_layouts(gl.num_warps())[0]
    al: gl.constexpr = _batch_layouts(gl.num_warps())[1]
    a_full = gl.zeros([16, 16, 32], gl.bfloat16, al)
    acc = gl.zeros([16, 16, 16], gl.float32, mma)
    lo = x_lo.slice(group * 16, 16, 0)
    hi = x_hi.slice(group * 16, 16, 0)
    for i in gl.static_range(INTER // 32):
        if i < 16:
            x = lo.slice(i * 32, 32, 1).load(gl.SliceLayout(1, al))
        else:
            x = hi.slice((i - 16) * 32, 32, 1).load(gl.SliceLayout(1, al))
        a, _ = gl.broadcast(gl.expand_dims(x, 1), a_full)
        if KIND == ROUTED or KIND == MIXED:
            if i % 4 == 0:
                block = gl.zeros([16, 16, 16], gl.float32, mma)
            block = gl.amd.cdna4.mfma(a, _down_tile(tiles[i], KIND), block)
            if i % 4 == 3:
                scale = tiles[i][len(tiles[i]) - 1]
                acc += block * gl.expand_dims(gl.expand_dims(scale, 1), 2)
        else:
            acc = gl.amd.cdna4.mfma(a, _down_tile(tiles[i], KIND), acc)
    return acc


@gluon.jit
def down_stage(
    mb, task, weights, out, M: gl.constexpr, W: gl.constexpr, OUT: gl.constexpr
):
    """M5 task ``task``: hidden columns ``16 task .. 16 task + 15`` of every
    row's block output, combined into the layer's output streams (arguments
    as ``moe.down_stage``).

    The first chain group's weights issue before the input poll; each later
    group's issue once the group before it computed (a group's tiles take
    160 registers).
    """
    mb.stamp("m5", trace.START)
    HIDDEN: gl.constexpr = schedule.dims(mb.plan).hidden
    routes = moe.routing(mb)
    # The rows run in passes, as moe.py's down stage does.
    for p in gl.static_range(moe.down_passes(mb.plan)):
        _down_pass(
            moe.pass_mailbox(mb, p),
            task,
            moe.pass_routes(routes, p, mb.plan),
            weights,
            out + p * moe.DOWN_PASS_ROWS * (4 * HIDDEN),
            M,
            W,
            OUT,
        )
    mb.stamp("m5", trace.END)


@gluon.jit
def _down_pass(
    mb, task, routes, weights, out, M: gl.constexpr, W: gl.constexpr, OUT: gl.constexpr
):
    """:func:`down_stage` for the rows of ``mb``, a pass's mailbox."""
    R: gl.constexpr = schedule.rows(mb.plan)
    D: gl.constexpr = schedule.dims(mb.plan)
    G: gl.constexpr = moe._chain_groups(R, D.ranks)
    FP8: gl.constexpr = weights.w2.dtype.element_ty == gl.float8e4nv
    tiles = _down_tiles(task, 0, routes[0], weights, R, mb.plan)
    x_lo, x_hi, block = _down_inputs(mb, task, M, W, FP8)
    mb.stamp("m5", trace.READY)
    accs = ()
    for g in gl.static_range(G):
        accs += (
            _down_chain_group(
                x_lo, x_hi, tiles, g, D.inter, _group_kind(FP8, g, R, D.top_k)
            ),
        )
        gl.amd.hint.sched_barrier()
        if g + 1 < G:
            tiles = _down_tiles(task, g + 1, routes[0], weights, R, mb.plan)
    mb.stamp("m5", trace.COMPUTED)
    moe.down_epilogue(mb, task, accs, routes, block, out, OUT, False, FP8)


__all__ = [
    "ROW_BLOCKS",
    "regions",
    "unsupported",
    "up_blocks",
    "up_tasks",
    "Weights",
    "down_stage",
    "stages",
    "up_stage",
]
