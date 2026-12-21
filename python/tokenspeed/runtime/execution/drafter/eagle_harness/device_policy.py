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

"""EAGLE-Harness tree policy: how wide and how deep a round drafts, and how
many draft nodes it verifies, from the measured cost data. The decisions are
EAGLE-4's, bit for bit, taken by kernels that read and write
device memory only, so a round needs no host synchronization. A chain round
of a batch size the width table covers decides nothing: its width is fixed
(``begin_round`` writes the whole round).

Every value the cost data determines is computed here, on the host, with
EAGLE-4's expressions and constants in Python double precision, and
uploaded as tables; the kernels compare against them and evaluate only the
arithmetic on device inputs (work deltas, ranked scores), one IEEE rounding
per Python operation, in EAGLE-4's order.

Batch sizes fall in tiers by the target's verify cost at eight nodes relative
to one (``_cost_tier``): small (or batch size one), medium, large, huge; a
batch of one also counts as tiny once its first compared decision has run.
Chains (``chain_intensity``, one child per node) stop every other depth when
one more pair of draft steps gains too little accepted length per cost, and
verify every drafted node.

A round, on one stream (every launch graph-capturable, sizes on the device):

0. On the host, eagerly: ``next_round`` (the round count, and exec mode 1's
   benchmark batch size).
1. ``begin_round``: depth 0's decision, depth 1's slots (a width table
   round: every depth's slots and go flags and the round's counts, which its
   decisions leave as they are; its slots queue no work deltas).
2. Depth 0's work deltas when ``work_sizes[0]`` (node count 1).
3. For ``d = 1, 2, ...`` while ``go[d]``: ``decide(d, work_deltas)`` (its
   decision reads only depth ``d - 1``'s work deltas, so it runs before depth
   ``d`` drafts and leaves ``go[d + 1]`` one depth ahead), then draft depth
   ``d`` (``widths[d]`` lanes, children from ``cumu_starts[d]``) and queue
   its work deltas when ``work_sizes[d]`` (that node count). The work deltas
   of every depth take ``past_verify_num`` as their verify width (the batch
   size's widest recent verify, at least its tier's floor bounded by its
   verify cap). The
   decision that stops the round also writes ``verify_count`` and ``flat``
   and, in a sampled round, the next sampled round's planned stop depth.
4. Rank the pool's best ``verify_count`` of ``cumu_count`` nodes;
   ``select_verify`` on their scores (which size the next round's verify,
   averaged over the batch unless ``flat``); verify ``verify_num`` nodes.

``go_host`` mirrors ``go`` in mapped pinned memory, tagged with the round's
``begin_round`` count (``next_round``'s on the host), for polling without a
CUDA synchronization (``go_ready``); ``verify_host`` mirrors a tree round's
``verify_num`` the same way (``verify_ready``), so the host can pick the
narrowest verify graph that holds the round's tree. Cost data EAGLE-4's decisions would
reject in some round is refused when the tables are built instead.
MeasurePolicy (exec mode 2) decides on the host.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_device_chain_available,
    eagle_harness_policy_begin_round,
    eagle_harness_policy_decide_chain,
    eagle_harness_policy_decide_tree,
    eagle_harness_policy_load,
    eagle_harness_policy_select_verify,
)

from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    ChainWidthTable,
    chain_table_width,
    first_rank_value,
    load_run_config,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (
    BatchCost,
    IntervalCost,
    max_batch_size,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (
    WTable,
    w_table_caps,
)
from tokenspeed.runtime.utils.triton import tl, triton

__all__ = ["DevicePolicy", "write_round_slots"]


# Scalars of the int32 state tensor (``State`` in eagle_harness_policy.cu).
(
    _TINY,
    _TIER,
    _SAMPLED_NEXT,
    _SAMPLED_PLAN,
    _SAMPLED_SEEN,
    _BENCH_BATCH_SIZE,
    _RANKED_COUNT,
    _BATCH_SIZE,
    _SAMPLED,
    _COST_ID,
    _INTERVAL,
    _VARIANT,
    _HIST_MAX,
    _PAST_VERIFY_NUM,
    _LAST_DEPTH,
    _STOP_WIDTH,
    _CUMU_COUNT,
    _VERIFY_COUNT,
    _FLAT,
    _VERIFY_NUM,
    _TABLE_WIDTH,
    _VERIFY_CAP,
    _NUM_STATE,
) = range(23)
# Rows of the slot tensor (``SlotRow``).
_WIDTH_ROW, _CUMU_START_ROW, _WORK_SIZE_ROW, _GO_ROW, _NUM_SLOT_ROWS = range(5)
# Columns of the batch table (``BatchCol``).
(
    _COST_ID_COL,
    _CHAIN_TIER_ROW_COL,
    _INTERVALS_COL,
    _CACHE_STEP_COL,
    _TABLE_WIDTH_COL,
    _BATCH_COLS,
) = range(6)
# Columns of the interval tables (``IntervalI32Col`` / ``IntervalF64Col``).
_NUM_WIDTHS_COL, _WIDTHS_COL = range(2)
_DRAFT_COST_COL, _MODEL_COST_RATIO_COL, _STOP_THRESHOLD_COL = range(3)
# Entries of the chain table (``ChainF64``).
(
    _GAIN_DENOM,
    _STEP_COST,
    _CHAIN_THRESHOLD,
    _CLIFF_GAIN_DENOM,
    _CLIFF_COST,
    _CHAIN_F64,
) = range(6)
# Entries of a tree round's cost row copy (``RoundF64``), its thresholds last.
_ROUND_DRAFT_COST, _ROUND_MODEL_COST_RATIO, _ROUND_THRESHOLDS = range(3)

# Pass threshold of a draft step's gain per cost.
_THRESHOLD = 2.5
# Per-depth growth of the pass threshold for an EAGLE-4 draft (doubled for an MoE target).
_DEPTH_LOSS_RATIO = 0.04
_ASYNC_LAYER_RATIO = 0.9
# Rounds of verify widths a verify decision's hysteresis looks back on.
_RECENT_VERIFY_ROUNDS = 5
# Rounds of verify widths a batch size's draft budget looks back on.
_PAST_VERIFY_ROUNDS = 16
# Tree batch tiers (_cost_tier), then the cost variant of a tiny round.
_SMALL, _MEDIUM, _LARGE, _HUGE, _TINY_VARIANT = range(5)
_VARIANTS = 5
# Per cost variant: a draft budget's least starting verify width; the stop threshold's batch ratio.
_VERIFY_FLOOR = (16, 8, 4, 2, 32)
_BATCH_SIZE_RATIO = (1.25, 1.50, 1.75, 2.00, 1.00)
# Least ranked node budget of a tree round.
_MIN_VERIFY_COUNT = 16
# Verify width a chain round starts its work lists from; chains verify every drafted node.
_CHAIN_VERIFY_NUM = 16
# Chain batch tiers by scale index: how fast the target's verify cost grows with its width.
_CHAIN_SCALE_TINY = 1.25
_CHAIN_TINY_MAX_BS = 2
_CHAIN_SCALE_SMALL = 1.45
_CHAIN_SCALE_MEDIUM = 2.00
_CHAIN_COEFS = (
    (2.60, 0.24, 0.00),
    (2.85, 0.24, 0.00),
    (2.54, 0.24, 0.70),
    (1.55, 0.24, 0.00),
)
# The mean round cost the thresholds were tuned at, in one-token verify units.
_CHAIN_REF_COST = 2.43
# Cliff: a cost step above the floor and ratio x the next; the stop test then looks 2 depths ahead.
_CHAIN_CLIFF_MIN_COST = 0.15
_CHAIN_CLIFF_RATIO = 1.5
# A chain's measured verify widths 1, 2, 4, ..., 16 as width - 1, which the stop test indexes by step.
_CHAIN_WIDTH_INDEX = [0, *range(1, 16, 2)]
# The kernels' limit of measured target widths per interval.
_MAX_WIDTHS = 32
# verify_host packs (round << _VERIFY_TAG_SHIFT) | verify_num; verify_num <= 64.
_VERIFY_TAG_SHIFT = 8


@triton.jit
def _publish_verify_num_kernel(
    state_ptr,
    device_rounds_ptr,
    verify_host_ptr,
    cap_ptr,
    cap_batch_size_ptr,
    w_table_ptr,
    w_table_intervals,
    hist_ptr,
    hist_len,
    BATCH_SIZE: tl.constexpr,
    VERIFY_NUM: tl.constexpr,
    INTERVAL: tl.constexpr,
    VERIFY_TAG_SHIFT: tl.constexpr,
):
    """Caps the round's ``verify_num`` at its cap batch size's ``cap``
    (``cap_batch_size``, 0: the round's own batch size) and, with a verify
    width table (``w_table_intervals`` > 0 columns per batch size), at its
    (cap batch size, context interval) entry (the batch's verify history
    books the capped width, which sizes its next draft budgets), then stores
    it tagged with its ``begin_round`` count into the pinned host word the
    host polls."""
    bs = tl.load(state_ptr + BATCH_SIZE)
    verify_num = tl.load(state_ptr + VERIFY_NUM)
    if bs > 0:
        cap_bs = tl.load(cap_batch_size_ptr)
        cap_bs = tl.where(cap_bs > 0, cap_bs, bs)
        cap = tl.load(cap_ptr + cap_bs)
        if w_table_intervals > 0:
            interval = tl.maximum(tl.load(state_ptr + INTERVAL), 0)
            column = tl.minimum(interval, w_table_intervals - 1)
            cap = tl.minimum(
                cap,
                tl.load(w_table_ptr + cap_bs.to(tl.int64) * w_table_intervals + column),
            )
        if verify_num > cap:
            verify_num = cap
            tl.store(state_ptr + VERIFY_NUM, verify_num)
            last = hist_ptr + (bs - 1).to(tl.int64) * hist_len + hist_len - 1
            tl.store(last, verify_num, mask=hist_len > 0)
    rounds = tl.load(device_rounds_ptr)
    # Write-through: the store reaches host memory, not only the device's caches.
    tl.store(
        verify_host_ptr,
        (rounds << VERIFY_TAG_SHIFT) | verify_num.to(tl.int64),
        cache_modifier=".wt",
    )


# The online policy's fp64 state (``DevicePolicy(online=True)``): the
# calibration's actual and predicted accepted length EMAs (minus the root),
# the last tree round's predicted accepted length and cost id and whether its
# verify is pending, the current round's id (``round_host``'s), then per cost
# id the accepted length EMA and its sample count.
(
    _ON_ACTUAL,
    _ON_PREDICTED,
    _ON_PRED,
    _ON_PRED_COST,
    _ON_PENDING,
    _ON_ROUND_ID,
    _ON_HEAD,
) = range(7)
_ON_PER_COST = 2
# The host's booking of the last round (``round_host``, pinned fp64): whether
# its verify is a sample (a tree round followed by one at the same batch size,
# no prefill) and its EMA weight; and the opening round's id.
_ROUND_VALID, _ROUND_ALPHA, _ROUND_ID, _ROUND_HOST = range(4)
# A tree round's cost data prediction (``cost_host``, pinned fp64, the row of
# its id modulo the rows): its last depth, the draft's widest step and the
# target's verify at its verify_num (ms), and its id (the row's tag).
_COST_DEPTH, _COST_DRAFT, _COST_VERIFY, _COST_ID_TAG, _COST_COLS = range(5)
_COST_ROWS = 128
# The calibration's EMA weight and range (actual over predicted accepted
# length past the root).
_KAPPA_ALPHA = 0.05
_KAPPA_MIN, _KAPPA_MAX = 0.3, 1.5
# Draft steps a compared decision (odd depths) commits to when it goes on.
_ONLINE_DECISION_STEPS = 2


@triton.jit
def _online_stash_kernel(
    state_ptr,
    ranked_ptr,
    online_ptr,
    cd_ptr,
    cv_ptr,
    cost_host_ptr,
    num_intervals,
    verify_limit,
    BATCH_SIZE: tl.constexpr,
    VERIFY_NUM: tl.constexpr,
    COST_ID: tl.constexpr,
    INTERVAL: tl.constexpr,
    LAST_DEPTH: tl.constexpr,
    ON_PRED: tl.constexpr,
    ON_PRED_COST: tl.constexpr,
    ON_PENDING: tl.constexpr,
    ON_ROUND_ID: tl.constexpr,
    COST_DEPTH: tl.constexpr,
    COST_DRAFT: tl.constexpr,
    COST_VERIFY: tl.constexpr,
    COST_ID_TAG: tl.constexpr,
    COST_COLS: tl.constexpr,
    COST_ROWS: tl.constexpr,
):
    """After a tree round's ``select_verify``: its predicted accepted length
    (the ranked prefix sum at its ``verify_num``, root included) and cost id,
    pending until the next round's start books its verify; and its cost data
    prediction, in ``cost_host``'s row of its round id (the host books it with
    the round's time)."""
    bs = tl.load(state_ptr + BATCH_SIZE)
    if bs > 0:
        verify_num = tl.maximum(tl.load(state_ptr + VERIFY_NUM), 1)
        pred = tl.load(ranked_ptr + verify_num - 1).to(tl.float64)
        tl.store(online_ptr + ON_PRED, pred)
        cost_id = tl.load(state_ptr + COST_ID)
        tl.store(online_ptr + ON_PRED_COST, cost_id.to(tl.float64))
        tl.store(online_ptr + ON_PENDING, 1.0)
        cell = cost_id.to(tl.int64) * num_intervals + tl.load(state_ptr + INTERVAL)
        width = tl.minimum(verify_num, verify_limit)
        verify_ms = tl.load(cv_ptr + cell * verify_limit + width - 1)
        round_id = tl.load(online_ptr + ON_ROUND_ID)
        row = cost_host_ptr + (round_id.to(tl.int64) % COST_ROWS) * COST_COLS
        depth = tl.load(state_ptr + LAST_DEPTH).to(tl.float64)
        # Write-through: the stores reach host memory, not only the device's caches.
        tl.store(row + COST_DEPTH, depth, cache_modifier=".wt")
        tl.store(row + COST_DRAFT, tl.load(cd_ptr + cell), cache_modifier=".wt")
        tl.store(row + COST_VERIFY, verify_ms, cache_modifier=".wt")
        tl.store(row + COST_ID_TAG, round_id, cache_modifier=".wt")


@triton.jit
def _online_begin_kernel(
    state_ptr,
    online_ptr,
    round_host_ptr,
    ms_host_ptr,
    al_host_ptr,
    accepts_ptr,
    cv1_ptr,
    cd_ptr,
    scale_host_ptr,
    round_f64_ptr,
    verify_f64_ptr,
    num_intervals,
    kappa_alpha,
    kappa_min,
    kappa_max,
    decision_steps,
    BATCH_SIZE: tl.constexpr,
    COST_ID: tl.constexpr,
    INTERVAL: tl.constexpr,
    RANKED_COUNT: tl.constexpr,
    ON_ACTUAL: tl.constexpr,
    ON_PREDICTED: tl.constexpr,
    ON_PRED: tl.constexpr,
    ON_PRED_COST: tl.constexpr,
    ON_PENDING: tl.constexpr,
    ON_ROUND_ID: tl.constexpr,
    ON_HEAD: tl.constexpr,
    ON_PER_COST: tl.constexpr,
    ROUND_VALID: tl.constexpr,
    ROUND_ALPHA: tl.constexpr,
    ROUND_ID: tl.constexpr,
    TREE_DEPTH: tl.constexpr,
    DEPTH_PAD: tl.constexpr,
    THRESHOLDS: tl.constexpr,
):
    """After ``begin_round``: book the last tree round (its verified mean
    accepted length ``accepts[:bs]`` against its prediction, when
    ``round_host`` marks it a sample) into the calibration and its cost id's
    accepted length EMA, mirrored to ``al_host``; then rewrite this round's
    thresholds with the rate ``R`` (that EMA over the host's EMA of the cost
    id's drafting round milliseconds, ``ms_host``: accepted tokens per request
    per ms) and the calibration ``kappa``:

    * depth: ``round_f64`` makes the decide kernel's gain
      ``kappa * (deltas[narrow] - deltas[0]) / (decision_steps * Cd * Sd)``
      (async ratio 1) and every depth's threshold ``R``;
    * verify: the round's ``verify_f64`` row ``R * Cv1 * Sv / kappa``,
      against which ``select_verify`` compares ranked score gains per verify
      cost ratio (``Cv / Cv1``), on this round's own scores (ranked count 0).

    ``Sd`` and ``Sv`` (the host's ``scale_host`` row of the cost id) scale
    the cost data's draft step and verify milliseconds to the ones the rounds
    measure, the unit of ``R``. The round's id (``round_host``) is kept for
    its stash. Without ``THRESHOLDS`` (the hybrid policy) it only books: the
    round keeps the offline thresholds ``begin_round`` copied.
    """
    bs = tl.load(state_ptr + BATCH_SIZE)
    live = bs > 0
    pending = tl.load(online_ptr + ON_PENDING) > 0.5
    valid = tl.load(round_host_ptr + ROUND_VALID, volatile=True) > 0.5
    update = pending & valid & live
    lengths = tl.zeros([1024], dtype=tl.float64)
    for start in range(0, bs, 1024):
        i = start + tl.arange(0, 1024)
        lengths += tl.load(accepts_ptr + i, mask=i < bs, other=0.0).to(tl.float64)
    actual = tl.sum(lengths) / tl.maximum(bs, 1).to(tl.float64)
    pred = tl.load(online_ptr + ON_PRED)
    cost = tl.load(online_ptr + ON_PRED_COST).to(tl.int32)
    alpha = tl.load(round_host_ptr + ROUND_ALPHA, volatile=True)
    # The calibration: EMAs of the accepted length past the root.
    old_actual = tl.load(online_ptr + ON_ACTUAL)
    old_pred = tl.load(online_ptr + ON_PREDICTED)
    first = old_pred <= 0.0
    new_actual = tl.where(
        first, actual - 1.0, old_actual + kappa_alpha * (actual - 1.0 - old_actual)
    )
    new_pred = tl.where(
        first, pred - 1.0, old_pred + kappa_alpha * (pred - 1.0 - old_pred)
    )
    tl.store(online_ptr + ON_ACTUAL, new_actual, mask=update)
    tl.store(online_ptr + ON_PREDICTED, new_pred, mask=update)
    calib_actual = tl.where(update, new_actual, old_actual)
    calib_pred = tl.where(update, new_pred, old_pred)
    # The booked round's cost id's accepted length.
    head = online_ptr + ON_HEAD + cost * ON_PER_COST
    old_al = tl.load(head)
    samples = tl.load(head + 1)
    new_al = tl.where(samples < 0.5, actual, old_al + alpha * (actual - old_al))
    tl.store(head, new_al, mask=update)
    tl.store(head + 1, samples + 1.0, mask=update)
    # Write-through: the store reaches host memory, not only the device's caches.
    tl.store(al_host_ptr + cost, new_al, mask=update, cache_modifier=".wt")
    tl.store(online_ptr + ON_PENDING, 0.0)
    round_id = tl.load(round_host_ptr + ROUND_ID, volatile=True)
    tl.store(online_ptr + ON_ROUND_ID, round_id, mask=live)

    if THRESHOLDS:
        # This round's thresholds, from its cost id's rate (0 before its first
        # accepted length and round time: the round drafts and verifies as far as
        # it can).
        cost_id = tl.load(state_ptr + COST_ID)
        interval = tl.load(state_ptr + INTERVAL)
        row = online_ptr + ON_HEAD + cost_id * ON_PER_COST
        booked = update & (cost_id == cost)
        row_al = tl.where(booked, new_al, tl.load(row))
        row_samples = tl.where(booked, samples + 1.0, tl.load(row + 1))
        row_ms = tl.load(ms_host_ptr + cost_id, volatile=True)
        rate = tl.where(
            (row_samples > 0.5) & (row_ms > 0.0), row_al / tl.maximum(row_ms, 1e-9), 0.0
        )
        kappa = tl.where(
            calib_pred > 0.02,
            tl.minimum(tl.maximum(calib_actual / calib_pred, kappa_min), kappa_max),
            1.0,
        )
        cell = cost_id.to(tl.int64) * num_intervals + interval
        draft_scale = tl.load(scale_host_ptr + cost_id * 2, volatile=True)
        verify_scale = tl.load(scale_host_ptr + cost_id * 2 + 1, volatile=True)
        cd = tl.load(cd_ptr + cell) * draft_scale
        cv1 = tl.load(cv1_ptr + cell) * verify_scale
        tl.store(round_f64_ptr, decision_steps * cd, mask=live)
        tl.store(round_f64_ptr + 1, kappa, mask=live)
        d = tl.arange(0, DEPTH_PAD)
        thresholds = tl.zeros([DEPTH_PAD], dtype=tl.float64) + rate
        tl.store(round_f64_ptr + 2 + d, thresholds, mask=live & (d < TREE_DEPTH))
        verify_row = (
            verify_f64_ptr + ((bs - 1).to(tl.int64) * num_intervals + interval) * 2
        )
        threshold = rate * cv1 / kappa
        tl.store(verify_row, threshold, mask=live)
        tl.store(verify_row + 1, threshold, mask=live)
        tl.store(state_ptr + RANKED_COUNT, 0, mask=live)


_INT32_MAX = 2**31 - 1


@dataclass(frozen=True)
class _Tables:
    """The cost data's device tables; the other policy kind's are empty."""

    # int64 [max_bs, 5]: cost id, tier row, intervals, step, chain width table width.
    batch_table: torch.Tensor
    interval_i32: torch.Tensor  # trees: int32 [costs, intervals, cols]: widths
    # Trees: float64 [costs, intervals, 2 + 5 * depth + widths**2].
    interval_f64: torch.Tensor
    # Trees: int32 [9], the verify floor per variant, then the width per tier.
    tier_table: torch.Tensor
    verify_i32: torch.Tensor  # trees: int32 [max_bs, intervals], tier
    verify_f64: torch.Tensor  # trees: float64 [max_bs, intervals, 2], thresholds
    chain_f64: torch.Tensor  # chains: float64 [costs, intervals, 2, depth, 5]


def _cost_state(target: IntervalCost) -> float:
    """The target's verify cost at the first measured width of 8 or more,
    relative to width 1."""
    for i, width in enumerate(target.index):
        if width >= 7:
            return target.ratio[i]
    return target.ratio[-1]


def _cost_tier(cost_state: float, batch_size: int) -> int:
    if cost_state <= 1.25 or batch_size == 1:
        return _SMALL
    if cost_state < 1.60:
        return _MEDIUM
    if cost_state < 2.20:
        return _LARGE
    return _HUGE


def _adjust_cost_ratio(model_cost_ratio: float) -> float:
    if model_cost_ratio < 8:
        return 1.30
    if model_cost_ratio < 12:
        return 1.10
    if model_cost_ratio < 17:
        return 1.30
    if model_cost_ratio < 23:
        return 1.50
    if model_cost_ratio < 32:
        return 1.80
    if model_cost_ratio < 64:
        return 2.20
    return 2.70


def _chain_tier(small_batch: bool, verify_ratio: list[float]) -> int:
    # Mean verify cost of widths 2, 6 and 14 over width one.
    scale = (verify_ratio[1] + verify_ratio[3] + verify_ratio[7]) / (
        3.0 * verify_ratio[0]
    )
    if scale <= _CHAIN_SCALE_TINY or small_batch:
        return 0
    if scale < _CHAIN_SCALE_SMALL:
        return 1
    if scale < _CHAIN_SCALE_MEDIUM:
        return 2
    return 3


def _tree_stop_threshold(
    depth: int,
    depth_loss_ratio: float,
    adjust_cost_ratio: float,
    batch_size_ratio: float,
) -> float:
    """The right side of a tree decision's stop test."""
    ratio = batch_size_ratio if depth > 1 else (batch_size_ratio + 1.00) / 2
    ratio = batch_size_ratio * 1.1 if depth > 5 and ratio > 1.3 else ratio
    return _THRESHOLD * (depth * depth_loss_ratio + 1.0) * adjust_cost_ratio * ratio


def _tree_interval_rows(
    cost: BatchCost,
    interval: int,
    max_widths: int,
    depth: int,
    depth_loss_ratio: float,
    where: str,
) -> tuple[list[int], list[float]]:
    """One (cost data, interval)'s int32 row (measured widths) and float64 row
    (draft_cost[-1], model cost ratio, stop thresholds per cost variant and
    depth, cost deltas); refuses a model cost ratio or draft cost
    EAGLE-4's decisions reject."""
    target, draft = cost.intervals[interval]
    model_cost_ratio = cost.model_ratio[interval]
    if model_cost_ratio < 5 or model_cost_ratio > 100:
        raise ValueError(
            f"{where}: model cost ratio {model_cost_ratio:.2f} outside [5, 100] "
            "(a draft too costly for speculation, or a broken measurement)"
        )
    if not draft.ratio or draft.ratio[-1] == 0:
        raise ValueError(f"{where}: no nonzero draft cost at the widest draft width")
    adjust_cost_ratio = _adjust_cost_ratio(model_cost_ratio)
    thresholds = [0.0] * _VARIANTS * depth
    for variant in range(_VARIANTS):
        batch_size_ratio = max(
            1.0, _BATCH_SIZE_RATIO[variant] / ((20 / model_cost_ratio + 1) / 2)
        )
        for d in range(depth):
            thresholds[variant * depth + d] = _tree_stop_threshold(
                d, depth_loss_ratio, adjust_cost_ratio, batch_size_ratio
            )
    # The verify width's cost deltas by position; 0.0 where cost_delta > 0.04 fails.
    cost_deltas = [0.0] * max_widths * max_widths
    for i in range(len(target.index)):
        for j in range(i + 1, len(target.index)):
            cost_delta = target.ratio[j] - target.ratio[i]
            if cost_delta > 0.04:
                cost_deltas[i * max_widths + j] = cost_delta
    i32_row = [0] * (_WIDTHS_COL + max_widths)
    i32_row[_NUM_WIDTHS_COL] = len(target.index)
    i32_row[_WIDTHS_COL : _WIDTHS_COL + len(target.index)] = target.index
    f64_row = [0.0] * _STOP_THRESHOLD_COL + thresholds + cost_deltas
    f64_row[_DRAFT_COST_COL] = draft.ratio[-1]
    f64_row[_MODEL_COST_RATIO_COL] = model_cost_ratio
    return i32_row, f64_row


def _verify_row(
    target: IntervalCost, batch_size: int, high: bool, moe: bool, where: str
) -> tuple[int, list[float]]:
    """The verify cost context at one batch size and interval: the tier and
    the gain-per-cost thresholds times 0.95 and 1.05, of a high (or low)
    intensity, MoE (or dense) target; refuses a cost state EAGLE-4
    rejects."""
    cost_state = _cost_state(target)
    tier = _cost_tier(cost_state, batch_size)
    if tier == _SMALL:
        threshold = 2.40 if high else 2.00
        if cost_state < 0.85 and (cost_state < 0.70 or not moe):
            raise ValueError(f"{where}: verify cost state {cost_state} too low")
    elif tier == _MEDIUM:
        threshold = 2.10 if high else 1.80
    elif tier == _LARGE:
        threshold = 1.80 if high else 1.60
    else:
        threshold = 1.50 if high else 1.40
        if cost_state > 4.0:
            raise ValueError(f"{where}: verify cost state {cost_state} too high")
    return tier, [threshold * 0.95, threshold * 1.05]


def _chain_terms(
    cost: BatchCost, interval: int, small_batch: bool, depth: int, where: str
) -> list[float]:
    """A chain's stop test at an even depth without the work deltas: gain
    denominator, step cost, threshold, and when a verify cost cliff makes it
    look two depths ahead, that gain denominator and cost (0.0 else); refuses
    terms EAGLE-4's stop test divides by zero on or turns into a complex
    threshold."""
    verify_ratio = cost.intervals[interval][0].ratio
    model_cost_ratio = cost.model_ratio[interval]
    cost_llm = verify_ratio[1:]
    terms = [0.0] * _CHAIN_F64
    zero_division = ValueError(
        f"{where}: the chain stop test at depth {depth} divides by zero"
    )
    if verify_ratio[0] == 0 or model_cost_ratio == 0:
        raise zero_division
    threshold, depth_loss, cost_power = _CHAIN_COEFS[
        _chain_tier(small_batch, verify_ratio)
    ]
    curr_step = depth // 2
    next_step = min(curr_step + 1, len(cost_llm) - 1)
    draft_step_cost = 1.0 / model_cost_ratio
    curr_cost = draft_step_cost * 2 + max(0, cost_llm[next_step] - cost_llm[curr_step])
    ref_iter_cost = 0.0
    for i, verify_cost in enumerate(cost_llm):
        ref_iter_cost += verify_cost + draft_step_cost * (2 * i + 1)
    ref_iter_cost /= len(cost_llm)
    if ref_iter_cost == 0 or curr_cost == 0:
        raise zero_division
    curr_threshold = threshold * (_CHAIN_REF_COST / ref_iter_cost) ** cost_power
    if isinstance(curr_threshold, complex):
        raise ValueError(f"{where}: complex chain stop threshold at depth {depth}")
    terms[_GAIN_DENOM] = 1.0 + depth * depth_loss
    terms[_STEP_COST] = curr_cost
    terms[_CHAIN_THRESHOLD] = curr_threshold
    if next_step + 1 < len(cost_llm):
        step_cost_next = cost_llm[next_step] - cost_llm[curr_step]
        step_cost_after = cost_llm[next_step + 1] - cost_llm[next_step]
        if step_cost_next > _CHAIN_CLIFF_MIN_COST and step_cost_next > (
            _CHAIN_CLIFF_RATIO * max(step_cost_after, 0.0)
        ):
            cost_two_steps = draft_step_cost * 4 + max(
                0, cost_llm[next_step + 1] - cost_llm[curr_step]
            )
            if cost_two_steps == 0:
                raise zero_division
            terms[_CLIFF_GAIN_DENOM] = 1.0 + (depth + 2) * depth_loss
            terms[_CLIFF_COST] = cost_two_steps
    return terms


def _check_cost_data(
    cost: BatchCost, where: str, chain: bool, exec_mode: int, verify_num: int
) -> None:
    """Refuse cost data the tables cannot hold or a round cannot use: no
    context interval, a cache_length_step that is not a nonzero integer, fewer
    ratios than measured widths, more than 32 widths, widths that are not
    strictly increasing integers in [0, 2**31 - 1); a chain's widths other
    than 1, 2, 4, ..., 16; a tree's widths without width 1, or (exec mode 1)
    without a second width within the verify budget ``verify_num``, the width
    its batch cut verifies."""
    if not cost.intervals:
        raise ValueError(f"{where}: no context interval")
    if not isinstance(cost.cache_length_step, int) or cost.cache_length_step == 0:
        raise ValueError(
            f"{where}: cache_length_step {cost.cache_length_step!r} is not a "
            "nonzero integer"
        )
    for interval, (target, _) in enumerate(cost.intervals):
        index = target.index
        if (
            len(target.ratio) < len(index)
            or len(index) > _MAX_WIDTHS
            or not all(isinstance(w, int) and 0 <= w < _INT32_MAX for w in index)
            or any(b <= a for a, b in zip(index, index[1:]))
        ):
            raise ValueError(
                f"{where} interval {interval}: the device policy needs a ratio per "
                f"measured width and at most {_MAX_WIDTHS} strictly increasing "
                f"widths in [0, 2**31 - 1), got {index}"
            )
        if chain and list(index) != _CHAIN_WIDTH_INDEX:
            raise ValueError(
                f"{where} interval {interval}: chain cost data needs widths 1, 2, "
                f"4, ..., 16 (index {_CHAIN_WIDTH_INDEX}), got {index}"
            )
        if not chain and (
            0 not in index
            or (exec_mode == 1 and (len(index) < 2 or index[1] >= verify_num))
        ):
            raise ValueError(
                f"{where} interval {interval}: the verify cost needs width 1 "
                f"(index 0), and exec mode 1 a second width within the verify "
                f"budget {verify_num}, got {index}"
            )


def _tree_tables(
    policy: DevicePolicy,
    costs: list[BatchCost],
    names: list[str],
    cost_ids: list[int],
) -> dict[str, torch.Tensor]:
    """A tree's interval, verify and tier tables (``cost_ids``: per batch size)."""
    depth, max_bs = policy.tree_depth, len(cost_ids)
    max_widths = max(len(t.index) for c in costs for t, _ in c.intervals)
    num_intervals = max(len(cost.intervals) for cost in costs)
    interval_i32 = torch.zeros(
        (len(costs), num_intervals, _WIDTHS_COL + max_widths), dtype=torch.int32
    )
    f64_cols = _STOP_THRESHOLD_COL + _VARIANTS * depth + max_widths**2
    interval_f64 = torch.zeros(
        (len(costs), num_intervals, f64_cols), dtype=torch.float64
    )
    for cost_id, cost in enumerate(costs):
        for interval in range(len(cost.intervals)):
            i32_row, f64_row = _tree_interval_rows(
                cost,
                interval,
                max_widths,
                depth,
                policy.depth_loss_ratio,
                f"{names[cost_id]} interval {interval}",
            )
            interval_i32[cost_id, interval] = torch.tensor(i32_row)
            interval_f64[cost_id, interval] = torch.tensor(f64_row, dtype=torch.float64)
    verify_i32 = torch.zeros((max_bs, num_intervals), dtype=torch.int32)
    verify_f64 = torch.zeros((max_bs, num_intervals, 2), dtype=torch.float64)
    for bs in range(1, max_bs + 1):
        cost_id = cost_ids[bs - 1]
        for interval, (target, _) in enumerate(costs[cost_id].intervals):
            tier, thresholds = _verify_row(
                target,
                bs,
                policy.high_intensity,
                policy.is_moe_target,
                f"{names[cost_id]} interval {interval} at batch size {bs}",
            )
            verify_i32[bs - 1, interval] = tier
            verify_f64[bs - 1, interval] = torch.tensor(thresholds, dtype=torch.float64)
    # A decision's width per tier.
    widths = [min(policy.node_top_k, 8 if tier < _LARGE else 4) for tier in range(4)]
    return {
        "interval_i32": interval_i32,
        "interval_f64": interval_f64,
        "tier_table": torch.tensor(list(_VERIFY_FLOOR) + widths, dtype=torch.int32),
        "verify_i32": verify_i32,
        "verify_f64": verify_f64,
    }


def _tree_cap_entry(policy: DevicePolicy, bs: int) -> int:
    """A tree's batch table entry of ``bs``: its verify cap, which bounds
    the round's verify floor (0: uncapped)."""
    cap = policy.verify_cap[bs]
    return cap if cap < policy.verify_num_limit else 0


def _chain_tables(
    costs: list[BatchCost], names: list[str], depth: int
) -> dict[str, torch.Tensor]:
    """A chain's stop terms per (cost data, interval, tier row, depth)."""
    num_intervals = max(len(cost.intervals) for cost in costs)
    chain_f64 = torch.zeros(
        (len(costs), num_intervals, 2, depth, _CHAIN_F64), dtype=torch.float64
    )
    for cost_id, cost in enumerate(costs):
        for interval in range(len(cost.intervals)):
            for small_batch in (0, 1):
                for d in range(2, depth - 1, 2):
                    terms = _chain_terms(
                        cost,
                        interval,
                        bool(small_batch),
                        d,
                        f"{names[cost_id]} interval {interval}",
                    )
                    chain_f64[cost_id, interval, small_batch, d] = torch.tensor(
                        terms, dtype=torch.float64
                    )
    return {"chain_f64": chain_f64}


def _check_chain_width_table(policy: DevicePolicy) -> None:
    """Refuse a width table a round cannot run: on a tree, or a width outside
    2 (one draft token) to the chain's full width."""
    table = policy.chain_width_table
    if table and not policy.chain:
        raise ValueError("EAGLE-Harness trees run no chain width table")
    full_width = min(policy.verify_num_limit, policy.tree_depth + 1)
    for entry in table:
        if not 2 <= entry.width <= full_width:
            raise ValueError(
                f"EAGLE-Harness chain width table width {entry.width} (from "
                f"{entry.min_bs} requests) outside 2..{full_width}"
            )


def _build_tables(
    policy: DevicePolicy, cost_data: dict[int, BatchCost], max_bs: int
) -> _Tables:
    """The cost data's tables on the policy's device. Each batch size reads
    its nearest measured batch's cost data (the larger on a tie; ``cost
    id``); tables per interval pad to the most intervals. A chain's batch
    sizes also hold the width table's width (0 where the confidence rule
    decides).

    Raises:
        ValueError: The cost data is missing, or one a batch size reads is
            one the tables cannot hold or a round cannot use; or the width
            table is one a round cannot run.
    """
    _check_chain_width_table(policy)
    if not cost_data:
        raise ValueError("EAGLE-Harness needs cost data")
    nearest = [
        min(cost_data, key=lambda m: (abs(m - bs), -m)) for bs in range(1, max_bs + 1)
    ]
    # Each measured batch size's cost id, in order of first use.
    ids = {bs: i for i, bs in enumerate(dict.fromkeys(nearest))}
    costs = [cost_data[bs] for bs in ids]
    names = [f"EAGLE-Harness cost data bs_{bs}" for bs in ids]
    for cost, name in zip(costs, names):
        _check_cost_data(
            cost, name, policy.chain, policy.exec_mode, policy.verify_num_limit
        )
    cost_ids = [ids[bs] for bs in nearest]
    batch_table = torch.zeros((max_bs, _BATCH_COLS), dtype=torch.int64)
    for bs in range(1, max_bs + 1):
        cost_id = cost_ids[bs - 1]
        cost = costs[cost_id]
        row = batch_table[bs - 1]
        row[_COST_ID_COL] = cost_id
        row[_CHAIN_TIER_ROW_COL] = int(bs <= _CHAIN_TINY_MAX_BS)
        row[_INTERVALS_COL] = len(cost.intervals)
        row[_CACHE_STEP_COL] = cost.cache_length_step
        if policy.chain:
            row[_TABLE_WIDTH_COL] = chain_table_width(policy.chain_width_table, bs) or 0
        else:
            row[_TABLE_WIDTH_COL] = _tree_cap_entry(policy, bs)
    tables = {
        "batch_table": batch_table,
        "interval_i32": torch.zeros(0, dtype=torch.int32),
        "interval_f64": torch.zeros(0, dtype=torch.float64),
        "tier_table": torch.zeros(0, dtype=torch.int32),
        "verify_i32": torch.zeros(0, dtype=torch.int32),
        "verify_f64": torch.zeros(0, dtype=torch.float64),
        "chain_f64": torch.zeros(0, dtype=torch.float64),
    }
    if policy.chain:
        tables.update(_chain_tables(costs, names, policy.tree_depth))
    else:
        tables.update(_tree_tables(policy, costs, names, cost_ids))
    return _Tables(**{name: t.to(policy.device) for name, t in tables.items()})


@dataclass(frozen=True)
class _OnlineTables:
    """The online policy's cost tables (``_online_tables``)."""

    # Each live batch size's cost id (index 0..max_bs, ``_build_tables``' ids).
    cost_ids: list[int]
    # Per (cost id, interval), in milliseconds (float64 ``[costs,
    # intervals]``; padded intervals repeat the last): the target's one-row
    # verify and the draft's widest step;
    cv1: torch.Tensor
    cd: torch.Tensor
    # and (``[costs, intervals, verify_num]``) the target's verify of each
    # width, the narrowest measured width holding it (the verify graph's).
    cv: torch.Tensor


def _online_tables(
    cost_data: dict[int, BatchCost],
    cost_batch_sizes: list[int],
    verify_num: int,
    device: torch.device,
) -> _OnlineTables:
    """The online policy's cost tables of the batch sizes' cost data."""
    ids = {bs: i for i, bs in enumerate(dict.fromkeys(cost_batch_sizes[1:]))}
    num_intervals = max(len(cost_data[bs].intervals) for bs in ids)
    cv1 = torch.zeros((len(ids), num_intervals), dtype=torch.float64)
    cd = torch.zeros((len(ids), num_intervals), dtype=torch.float64)
    cv = torch.zeros((len(ids), num_intervals, verify_num), dtype=torch.float64)
    for bs, cost_id in ids.items():
        intervals = cost_data[bs].intervals
        for interval in range(num_intervals):
            target, draft = intervals[min(interval, len(intervals) - 1)]
            cv1[cost_id, interval] = target.value[0] / 1000.0
            cd[cost_id, interval] = draft.value[-1] / 1000.0
            for width in range(1, verify_num + 1):
                k = next(
                    (k for k, w in enumerate(target.index) if w >= width - 1),
                    len(target.index) - 1,
                )
                cv[cost_id, interval, width - 1] = target.value[k] / 1000.0
    return _OnlineTables(
        cost_ids=[0] + [ids[bs] for bs in cost_batch_sizes[1:]],
        cv1=cv1.to(device),
        cd=cd.to(device),
        cv=cv.to(device),
    )


def write_round_slots(
    slots: torch.Tensor,
    node_top_k: int,
    widths: list[int],
    work_size: Callable[[int, int], int],
) -> int:
    """Write the ``[4, tree_depth + 1]`` device ``slots`` of a round drafting
    depth ``d >= 1`` at ``widths[d - 1]`` with ``work_size(d, cumu_start)``
    work deltas; returns its pool size."""
    host = torch.zeros(slots.shape, dtype=torch.int32)
    start = 1 + node_top_k
    for depth, width in enumerate(widths, start=1):
        host[:, depth] = torch.tensor([width, start, work_size(depth, start), 1])
        start += node_top_k * width
    slots.copy_(host)
    return start


class DevicePolicy:
    """The round decisions of one EAGLE-Harness drafter (exec mode 0 or 1).

    Args:
        cost_data: Measured cost per batch size (``load_cost_data``).
        verify_num: Most draft nodes a round verifies
            (``--speculative-num-draft-tokens``).
        node_top_k: Children per expanded node (``--speculative-eagle-topk``).
        tree_depth: Most draft depths a round runs
            (``--speculative-num-steps``).
        compute_intensity: ``high_intensity`` or ``low_intensity`` (trees),
            or ``chain_intensity`` (chains, one child per node).
        is_moe_target: The target has routed experts (doubles the per-depth
            growth of a tree's pass threshold and lowers the smallest
            accepted verify cost).
        exec_mode: 0 (serving) or 1 (benchmarking: a batch far below the
            benchmark's batch size, read from ``benchmark_config``, drafts
            only the root's children and verifies narrowly).
        benchmark_config: ``<data path>/config/benchmark_config.json``,
            ``{"batch_size": N}`` (read once, when exec mode 1 first needs it).
        file_group: The TP ranks' CPU group of their own, over which the
            first rank's read of ``benchmark_config`` reaches every rank
            (None: this rank reads it).
        chain_width_table: A chain's verify width per live batch size
            (``--speculative-chain-width-table``; empty: the confidence rule
            decides every round). A round it covers drafts depths 1 to
            ``width - 2`` and verifies ``width`` nodes, deciding nothing.
        device: The CUDA device the rounds run on.

    Raises:
        ValueError: No cost data, or cost data the tables cannot hold or that
            EAGLE-4's decisions reject in some round, or a width
            table a round cannot run (``_build_tables``).

    Per-round outputs (device int32, valid once the step writing them ran):
    ``past_verify_num``; per depth ``widths``, ``cumu_starts``,
    ``work_sizes``, ``go`` (``[tree_depth + 1]``); ``cumu_count`` (pool size
    after the round), ``verify_count``, ``verify_num``.
    """

    def __init__(
        self,
        cost_data: dict[int, BatchCost],
        *,
        verify_num: int,
        node_top_k: int,
        tree_depth: int,
        compute_intensity: str,
        is_moe_target: bool,
        exec_mode: int,
        benchmark_config: str,
        file_group: dist.ProcessGroup | None,
        chain_width_table: ChainWidthTable,
        device: torch.device,
        w_table: WTable | None = None,
        online: bool = False,
        hybrid: bool = False,
    ) -> None:
        self.chain = compute_intensity == "chain_intensity"
        if online and (
            self.chain or (w_table is not None and not hybrid) or exec_mode != 0
        ):
            raise ValueError(
                "the online EAGLE-Harness policy decides greedy tree rounds in exec "
                "mode 0, without a verify width table (but the hybrid policy's)"
            )
        if hybrid and not online:
            raise ValueError("the hybrid EAGLE-Harness policy is an online one")
        # Online: the measured rate decides the rounds (``_online_begin``);
        # hybrid: it books the rate (the host's W=0 decisions), and the cost
        # data and verify width table decide the drafting rounds as offline.
        self.online = online
        self.hybrid = hybrid
        self.node_top_k = node_top_k
        self.tree_depth = tree_depth
        self.verify_num_limit = verify_num
        self.high_intensity = compute_intensity == "high_intensity"
        self.is_moe_target = is_moe_target
        self.depth_loss_ratio = _DEPTH_LOSS_RATIO * (2.0 if is_moe_target else 1.0)
        self.exec_mode = exec_mode
        self.benchmark_config = benchmark_config
        self.file_group = file_group
        self.chain_width_table = chain_width_table
        self.device = device
        # Exec mode 1: next_round reads the benchmark's batch size until it loads.
        self._benchmark_pending = exec_mode == 1
        # Rounds begun (next_round), which tags the go mirror's flags.
        self._rounds = 0
        max_bs = max_batch_size(compute_intensity)
        self.max_bs = max_bs
        # Each live batch size's cost data batch size (the tables' nearest).
        self.cost_batch_size = [0] + [
            min(cost_data, key=lambda m: (abs(m - bs), -m))
            for bs in range(1, max_bs + 1)
        ]
        # The verify width table's (``w_table``, None: no cap) caps per (live
        # batch size, cost interval): each batch size's widest is its verify
        # cap (the tables hold a tree's), which bounds its verify floor and
        # history; the publish kernel reads the round's entry when some batch
        # size's caps vary with the context.
        verify_cap = [verify_num] * (max_bs + 1)
        w_caps = None
        if w_table is not None:
            batches = [cost_data[m] for m in self.cost_batch_size[1:]]
            w_caps = w_table_caps(
                w_table,
                max_bs,
                verify_num,
                [c.cache_length_step for c in batches],
                [len(c.intervals) for c in batches],
            )
            verify_cap = [max(row) for row in w_caps]
            if all(min(row) == max(row) for row in w_caps):
                w_caps = None
        self.w_table_intervals = len(w_caps[0]) if w_caps else 0
        # Each live batch size's verify width cap (index 0..max_bs).
        self.verify_cap = verify_cap
        self._tables = _build_tables(self, cost_data, max_bs)
        # Loaded here: the first launch may be inside a graph capture.
        eagle_harness_policy_load()

        state = [0] * _NUM_STATE
        state[_SAMPLED_SEEN] = -1
        # The first sampled round plans the deepest stop.
        state[_SAMPLED_NEXT] = self.tree_depth - 1
        if self.chain:
            # Chains keep no verify history.
            hist = torch.zeros((max_bs, 0), dtype=torch.int32)
            recent = torch.zeros((0,), dtype=torch.int32)
        else:
            # Trees start at tier small (zero) with a full-width verify history.
            hist = torch.full((max_bs, _PAST_VERIFY_ROUNDS), verify_num)
            recent = torch.arange(-_RECENT_VERIFY_ROUNDS, 0)
        self._state = torch.tensor(state, dtype=torch.int32, device=device)
        self._hist = hist.to(device=device, dtype=torch.int32)
        self._verify_cap = torch.tensor(verify_cap, dtype=torch.int32, device=device)
        # Its values as last written (on the host; set_verify_cap).
        self._verify_cap_host = list(verify_cap)
        # The batch size whose caps the round's verify takes (0: its own;
        # ``next_round``), and its value as last written (on the host).
        self._cap_batch_size = torch.zeros((1,), dtype=torch.int32, device=device)
        self._cap_batch_size_host = 0
        self._w_table = torch.tensor(
            w_caps or [[verify_num]], dtype=torch.int32, device=device
        )
        # Drafting sizes its work to the history's widest verify: a capped
        # batch size starts with its cap's.
        if self._hist.numel():
            torch.minimum(self._hist, self._verify_cap[1:, None], out=self._hist)
        self._recent = recent.to(device=device, dtype=torch.int32)
        # The ranked scores the next round sizes its verify on (none before the first).
        self._ranked = torch.zeros(
            (max_bs * verify_num,), dtype=torch.float32, device=device
        )
        self._slots = torch.zeros(
            (_NUM_SLOT_ROWS, self.tree_depth + 1), dtype=torch.int32, device=device
        )
        # The round's cost row, copied by begin_round for its decisions.
        depth = self.tree_depth
        self._round_f64 = torch.zeros(
            (_CHAIN_F64 * depth if self.chain else _ROUND_THRESHOLDS + depth,),
            dtype=torch.float64,
            device=device,
        )
        # begin_round's count on the device (_rounds on the host).
        self._device_rounds = torch.zeros((1,), dtype=torch.int64, device=device)
        self.go_host = torch.zeros(
            (self.tree_depth + 1,), dtype=torch.int64, pin_memory=True
        )
        self._go_host_view = self.go_host.numpy()
        # A tree round's verify_num, tagged as go_host (select_verify). Only
        # where the host launches each depth: device-chained rounds (CUDA)
        # never read it, so they skip its publish kernel.
        self.publishes_verify_num = (
            not self.chain and not eagle_harness_device_chain_available()
        )
        self.verify_host = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
        self._verify_host_view = self.verify_host.numpy()
        if online:
            self._init_online(cost_data)

        self.past_verify_num = self._state[_PAST_VERIFY_NUM : _PAST_VERIFY_NUM + 1]
        self.widths = self._slots[_WIDTH_ROW]
        self.cumu_starts = self._slots[_CUMU_START_ROW]
        self.work_sizes = self._slots[_WORK_SIZE_ROW]
        self.go = self._slots[_GO_ROW]
        self.cumu_count = self._state[_CUMU_COUNT : _CUMU_COUNT + 1]
        self.verify_count = self._state[_VERIFY_COUNT : _VERIFY_COUNT + 1]
        self.verify_num = self._state[_VERIFY_NUM : _VERIFY_NUM + 1]
        # The last tree round's ranked score prefix sums and flat flag (acceptance curves).
        self.ranked = self._ranked
        self.flat = self._state[_FLAT : _FLAT + 1]

    def _init_online(self, cost_data: dict[int, BatchCost]) -> None:
        """The online policy's tables and state (``_online_begin_kernel``)."""
        device = self.device
        tables = _online_tables(
            cost_data, self.cost_batch_size, self.verify_num_limit, device
        )
        self.cost_ids = tables.cost_ids
        self._cv1_ms, self._cd_ms, self._cv_ms = tables.cv1, tables.cd, tables.cv
        self.num_costs = self._cv1_ms.shape[0]
        self._online = torch.zeros(
            (_ON_HEAD + _ON_PER_COST * self.num_costs,),
            dtype=torch.float64,
            device=device,
        )
        # Each live request's accepted length in the last verify (draft).
        self.accepts = torch.zeros((self.max_bs,), dtype=torch.float32, device=device)
        # The host's booking of the round the next begin_round books
        # (``set_round_sample``), read by the device.
        self.round_host = torch.zeros(
            (_ROUND_HOST,), dtype=torch.float64, pin_memory=True
        )
        self._round_host_view = self.round_host.numpy()
        # Each cost id's EMA of the drafting round milliseconds (0: none
        # yet), the host's (``set_round_ms``), read by the device.
        self.ms_host = torch.zeros(
            (self.num_costs,), dtype=torch.float64, pin_memory=True
        )
        self._ms_host_view = self.ms_host.numpy()
        # Each cost id's accepted length EMA (0: none yet), written by the
        # device after each booked round.
        self.al_host = torch.zeros(
            (self.num_costs,), dtype=torch.float64, pin_memory=True
        )
        self._al_host_view = self.al_host.numpy()
        # Each cost id's draft step and verify cost scales (``set_cost_scale``),
        # read by the device.
        self.scale_host = torch.ones(
            (self.num_costs, 2), dtype=torch.float64, pin_memory=True
        )
        self._scale_host_view = self.scale_host.numpy()
        # The tree rounds' cost data predictions by round id (``predicted``),
        # written by the device.
        self.cost_host = torch.full(
            (_COST_ROWS, _COST_COLS), -1.0, dtype=torch.float64, pin_memory=True
        )
        self._cost_host_view = self.cost_host.numpy()

    def set_round_id(self, round_id: int) -> None:
        """On the host before a tree round's ``begin_round`` is enqueued: its
        id, under which its stash records its cost data prediction
        (``predicted``). The ids of the rounds whose prediction is not booked
        yet stay apart modulo ``_COST_ROWS``."""
        self._round_host_view[_ROUND_ID] = float(round_id)

    def predicted(self, round_id: int) -> tuple[int, float, float] | None:
        """Round ``round_id``'s last depth, the draft's widest step and the
        target's verify at its verify_num in milliseconds (the cost data's),
        from the pinned mirror without a synchronization; None unless its
        stash ran (and no later round took its row)."""
        row = self._cost_host_view[round_id % _COST_ROWS]
        if row[_COST_ID_TAG] != round_id:
            return None
        return int(row[_COST_DEPTH]), float(row[_COST_DRAFT]), float(row[_COST_VERIFY])

    def set_cost_scale(self, cost_id: int, draft: float, verify: float) -> None:
        """The factors from the cost data's draft step and verify milliseconds
        of the cost id to the measured ones, read by the rounds that begin
        after it."""
        self._scale_host_view[cost_id] = (draft, verify)

    def set_round_sample(self, valid: bool, alpha: float) -> None:
        """On the host before the round's ``begin_round`` is enqueued: whether
        the previous round's verify is a sample (the previous round drafted a
        tree, and this round's batch is that one's, decode-only), and its EMA
        weight. The device reads it when the round begins; the host writes
        the next only after waiting for this round's ``verify_num``, which
        follows."""
        view = self._round_host_view
        view[_ROUND_ALPHA] = alpha
        view[_ROUND_VALID] = 1.0 if valid else 0.0

    def set_round_ms(self, cost_id: int, ms: float) -> None:
        """The host's EMA of the cost id's drafting round milliseconds (GPU
        time from a round's start to the next's), read by the rounds that
        begin after it."""
        self._ms_host_view[cost_id] = ms

    def cancel_pending(self) -> None:
        """A W=0 round follows the last tree round: its verify is booked by
        no round (the next round's accepted lengths are the W=0 round's)."""
        self._online[_ON_PENDING].fill_(0.0)

    def rate(self, cost_id: int) -> float:
        """The cost id's rate (accepted tokens per request per ms; 0.0: none
        yet): its last published accepted length EMA, from the pinned mirror
        without a synchronization, over the host's round time EMA."""
        al = float(self._al_host_view[cost_id])
        ms = float(self._ms_host_view[cost_id])
        return al / ms if al > 0.0 and ms > 0.0 else 0.0

    def _online_begin(self) -> None:
        t = self._tables
        _online_begin_kernel[(1,)](
            self._state,
            self._online,
            self.round_host,
            self.ms_host,
            self.al_host,
            self.accepts,
            self._cv1_ms,
            self._cd_ms,
            self.scale_host,
            self._round_f64,
            t.verify_f64,
            t.verify_f64.shape[1],
            _KAPPA_ALPHA,
            _KAPPA_MIN,
            _KAPPA_MAX,
            float(_ONLINE_DECISION_STEPS),
            BATCH_SIZE=_BATCH_SIZE,
            COST_ID=_COST_ID,
            INTERVAL=_INTERVAL,
            RANKED_COUNT=_RANKED_COUNT,
            ON_ACTUAL=_ON_ACTUAL,
            ON_PREDICTED=_ON_PREDICTED,
            ON_PRED=_ON_PRED,
            ON_PRED_COST=_ON_PRED_COST,
            ON_PENDING=_ON_PENDING,
            ON_ROUND_ID=_ON_ROUND_ID,
            ON_HEAD=_ON_HEAD,
            ON_PER_COST=_ON_PER_COST,
            ROUND_VALID=_ROUND_VALID,
            ROUND_ALPHA=_ROUND_ALPHA,
            ROUND_ID=_ROUND_ID,
            TREE_DEPTH=self.tree_depth,
            DEPTH_PAD=triton.next_power_of_2(self.tree_depth),
            THRESHOLDS=not self.hybrid,
        )

    def _online_stash(self) -> None:
        _online_stash_kernel[(1,)](
            self._state,
            self._ranked,
            self._online,
            self._cd_ms,
            self._cv_ms,
            self.cost_host,
            self._cv_ms.shape[1],
            self._cv_ms.shape[2],
            BATCH_SIZE=_BATCH_SIZE,
            VERIFY_NUM=_VERIFY_NUM,
            COST_ID=_COST_ID,
            INTERVAL=_INTERVAL,
            LAST_DEPTH=_LAST_DEPTH,
            ON_PRED=_ON_PRED,
            ON_PRED_COST=_ON_PRED_COST,
            ON_PENDING=_ON_PENDING,
            ON_ROUND_ID=_ON_ROUND_ID,
            COST_DEPTH=_COST_DEPTH,
            COST_DRAFT=_COST_DRAFT,
            COST_VERIFY=_COST_VERIFY,
            COST_ID_TAG=_COST_ID_TAG,
            COST_COLS=_COST_COLS,
            COST_ROWS=_COST_ROWS,
        )

    def next_round(self, batch_size: int, cap_batch_size: int | None = None) -> None:
        """On the host before each round (its ``begin_round``) of
        ``batch_size`` requests (0: none): counts it, and in exec mode 1 reads
        the benchmark's batch size at its first round past one request, which
        a batch cut may read. Its verify takes the caps of ``cap_batch_size``
        requests (None: its own): a prefill-only round's requests join a
        decode batch, whose next verify reads their trees. A load or cap
        batch size write (on change) is enqueued on the current stream,
        which every later round's publish follows.

        Raises:
            FileNotFoundError: Exec mode 1's benchmark config is missing then.
        """
        cap_bs = 0
        if cap_batch_size is not None and cap_batch_size != batch_size:
            cap_bs = min(cap_batch_size, self.max_bs)
        if cap_bs != self._cap_batch_size_host:
            self._cap_batch_size.fill_(cap_bs)
            self._cap_batch_size_host = cap_bs
        if self._benchmark_pending and batch_size > 1:
            benchmark_batch_size = first_rank_value(
                self._benchmark_batch_size, self.file_group
            )
            self._state[_BENCH_BATCH_SIZE].fill_(benchmark_batch_size)
            self._benchmark_pending = False
        self._rounds += 1

    def set_verify_cap(self, batch_size: int, cap: int) -> None:
        """Cap the verify of the rounds whose cap batch size is ``batch_size``
        at ``cap`` (at most the verify window) from the next publish on: a
        write (on change) enqueued on the current stream, which every later
        round's publish follows (the e4p policy's per-round cap)."""
        cap = max(1, min(cap, self.verify_num_limit))
        if self._verify_cap_host[batch_size] != cap:
            self._verify_cap[batch_size : batch_size + 1].fill_(cap)
            self._verify_cap_host[batch_size] = cap

    def _benchmark_batch_size(self) -> int:
        if not os.path.exists(self.benchmark_config):
            raise FileNotFoundError(
                "EAGLE-Harness exec mode 1 reads the benchmark's batch size from "
                f'{self.benchmark_config} ({{"batch_size": N}}), which the '
                "benchmark client writes before its first request"
            )
        return int(load_run_config(self.benchmark_config)["batch_size"])

    def begin_round(
        self, live_rows: torch.Tensor, frontier: torch.Tensor, sampled: torch.Tensor
    ) -> None:
        """Start a round of ``live_rows`` (int32 ``[1]``) requests (0: no
        round) whose cached lengths are ``frontier``'s first entries (int64
        ``[rows]``) and which draw their children when ``sampled`` (bool
        ``[1]``); device work only, so a captured graph can hold it."""
        t = self._tables
        eagle_harness_policy_begin_round(
            self._state,
            self._device_rounds,
            self._hist,
            self._slots,
            self.go_host,
            t.batch_table,
            t.tier_table,
            t.chain_f64 if self.chain else t.interval_f64,
            self._round_f64,
            live_rows,
            frontier,
            sampled,
            self.chain,
            self.node_top_k,
            _CHAIN_VERIFY_NUM,
            self.verify_num_limit,
            _MIN_VERIFY_COUNT,
        )
        if self.online:
            self._online_begin()

    def deltas_depth(self, depth: int) -> bool:
        """Whether depth ``depth``'s slot can ask for work deltas: a tree's
        even depths and a chain's odd ones, never the last."""
        return depth < self.tree_depth - 1 and depth % 2 == int(self.chain)

    def write_full_round(self) -> None:
        """Slots of a round drafting every depth at full width, which the
        drafter warms its depths up on outside a round (rounds rewrite them).
        No round is live afterwards: decisions launched on these slots (a
        warm-up) write nothing."""
        past = _CHAIN_VERIFY_NUM if self.chain else self.verify_num_limit
        write_round_slots(
            self._slots,
            self.node_top_k,
            [self.node_top_k] * (self.tree_depth - 1),
            lambda depth, start: min(past, start) if self.deltas_depth(depth) else 0,
        )
        self.past_verify_num.fill_(past)
        self._state[_BATCH_SIZE].fill_(0)

    def decide(self, depth: int, work_deltas: torch.Tensor) -> None:
        """The decision after ``depth`` (``1 <= depth < tree_depth``), launched
        before depth ``depth`` drafts with depth ``depth - 1``'s work deltas
        (fp32 ``[node_top_k + 1]``) in ``work_deltas``: writes depth
        ``depth + 1``'s slots, or stops the round (``verify_count`` and
        ``flat``, a chain's ``verify_num``, and in a sampled round the next
        sampled round's planned stop depth)."""
        if self.chain:
            eagle_harness_policy_decide_chain(
                self._state,
                self._device_rounds,
                self._slots,
                self.go_host,
                work_deltas,
                self._round_f64,
                depth,
                self.verify_num_limit,
            )
        else:
            eagle_harness_policy_decide_tree(
                self._state,
                self._device_rounds,
                self._slots,
                self.go_host,
                work_deltas,
                self._round_f64,
                self._tables.tier_table,
                depth,
                self.node_top_k,
                self.exec_mode,
                1.0 if self.online and not self.hybrid else _ASYNC_LAYER_RATIO,
                self.verify_num_limit,
                _MIN_VERIFY_COUNT,
            )

    def select_verify(self, top_scores: torch.Tensor) -> None:
        """A tree round's cumulative ranked scores from ``top_scores`` (fp32
        ``[rows >= live rows, cols >= verify_count]``, each row's best pool
        scores in rank order), bit for bit as
        ``torch.cumsum(top_scores.mean(dim=0), dim=0)`` (of the flattened
        scores when ``flat``) with torch's default (non-deterministic-mode)
        cumsum computes them, published for the next round; then its
        ``verify_num`` from the previous round's (its own in the first round,
        none in a sampled first round), booked into the verify history.
        Chains: nothing (they verify every node; their stopping decision sets
        it).

        Raises:
            RuntimeError: torch's deterministic algorithms are enabled (its
                cumsum then sums in another order).
        """
        if self.chain:
            return
        if torch.are_deterministic_algorithms_enabled():
            raise RuntimeError(
                "the device ranked scores replicate torch's default cumsum, not its "
                "deterministic one"
            )
        t = self._tables
        eagle_harness_policy_select_verify(
            self._state,
            self._recent,
            self._hist,
            self._ranked,
            top_scores,
            t.interval_i32,
            t.interval_f64,
            t.verify_i32,
            t.verify_f64,
            self.tree_depth,
            self.exec_mode,
        )
        if self.publishes_verify_num:
            self._publish_verify_num()
        if self.online:
            self._online_stash()

    def _publish_verify_num(self) -> None:
        _publish_verify_num_kernel[(1,)](
            self._state,
            self._device_rounds,
            self.verify_host,
            self._verify_cap,
            self._cap_batch_size,
            self._w_table,
            self.w_table_intervals,
            self._hist,
            self._hist.shape[1],
            BATCH_SIZE=_BATCH_SIZE,
            VERIFY_NUM=_VERIFY_NUM,
            INTERVAL=_INTERVAL,
            VERIFY_TAG_SHIFT=_VERIFY_TAG_SHIFT,
        )

    def warm_up_verify_publish(self) -> None:
        """Compile and load ``select_verify``'s publish kernel (a Triton JIT
        kernel) on the current stream outside graph capture, whose first
        launch it cannot hold; then restore the mirror (no round's tag)."""
        if not self.publishes_verify_num:
            return
        self._publish_verify_num()
        torch.cuda.current_stream().synchronize()
        self._verify_host_view[0] = 0

    def warm_up_online(self) -> None:
        """Compile and load the online policy's kernels (Triton JIT kernels,
        which ``begin_round`` and ``select_verify`` launch inside graph
        captures) on the current stream with no round live
        (``write_full_round``: they write no decision, and drop no booking but
        a pending one)."""
        if not self.online:
            return
        self._online_begin()
        self._online_stash()
        torch.cuda.current_stream().synchronize()

    def verify_ready(self) -> int | None:
        """The current tree round's ``verify_num``, from the pinned mirror
        without a synchronization: None until its ``select_verify`` ran."""
        value = int(self._verify_host_view[0])
        if value >> _VERIFY_TAG_SHIFT != self._rounds:
            return None
        return value & ((1 << _VERIFY_TAG_SHIFT) - 1)

    def go_ready(self, depth: int) -> bool | None:
        """Whether depth ``depth`` drafts in the current round, from the
        pinned mirror without a synchronization: None until the decision
        wrote it."""
        value = int(self._go_host_view[depth])
        if value >> 1 != self._rounds:
            return None
        return bool(value & 1)
