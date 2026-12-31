# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Implementation of Sparse Flash Attention, a.k.a. "Splash" attention."""

from collections.abc import Callable
import dataclasses
import enum
import functools
import json
import math
from typing import Any, NamedTuple

import jax
from jax import ad_checkpoint
from jax import lax
from jax import tree_util
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.extend
import jax.interpreters.batching
import jax.interpreters.mlir
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.tpu.splash_attention import base
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask as mask_lib
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask_info as mask_info_lib


P = jax.P
MaskInfo = mask_info_lib.MaskInfo
partial = functools.partial
NUM_LANES = 128
NUM_SUBLANES = 8
SUPPORTS_GROUPED_SEGMENT_IDS = True
# We predefine some useful dimension numbers for dot_general
NN_DIM_NUMBERS = (((1,), (0,)), ((), ()))  # standard matmul
NT_DIM_NUMBERS = (((1,), (1,)), ((), ()))  # RHS transposed
TN_DIM_NUMBERS = (((0,), (0,)), ((), ()))  # LHS transposed

_MXU_ROWS = {
    "dual256": 256, "dual": 512, "dual1024": 1024, "reuse": 1024, "pair": 1024,
}
LOG2E = math.log2(math.e)
LOG2E_INV = 1 / LOG2E

# mypy: ignore-errors


def _not(x: jax.Array | bool) -> jax.Array | bool:
  if isinstance(x, jax.Array):
    return jnp.logical_not(x)
  return not x


def _make_unvmap_primitive(
    name: str, reduce_fn: Callable[..., jax.Array]
) -> jax.extend.core.Primitive:
  """Primitive that reduces `vmap` batch dims so `MaskInfo` stays unbatched."""
  prim = jax.extend.core.Primitive(name)
  prim.def_impl(lambda x: x)
  prim.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
  jax.interpreters.batching.primitive_batchers[prim] = lambda xs, bdims: (
      prim.bind(xs[0] if bdims[0] is None else reduce_fn(xs[0], axis=bdims[0])),
      None,
  )
  jax.interpreters.mlir.register_lowering(
      prim, jax.interpreters.mlir.lower_fun(lambda x: x, multiple_results=False)
  )
  return prim


_unvmap_any_p = _make_unvmap_primitive("splash_unvmap_any", jnp.any)
_unvmap_all_p = _make_unvmap_primitive("splash_unvmap_all", jnp.all)


class SegmentIds(NamedTuple):
  """SegmentIds for Q and KV sequences.

  SegmentIds are a mechanism to ensure that there is no cross-attention between
  segments (fraction of a sequence) that have been concatenated together into a
  sequence. Each array is a list of ids (integers). Only tokens with the same
  id are allowed to attend to each other.

  The static mask (e.g. causal) is "and-ed" with the segment id mask to form
  the actual attention mask. It is important that the latter does not have any
  all-zero rows (along dimension kv). Otherwise it would result in a invalid
  softmax (the denominator would be 0).
  This condition holds for causal self-attention because in this case segment
  ids form a block diagonal matrix so at least one element in each row is set.
  It is easy to break this condition with non-self-attention configurations.
  Attributes:
    q: segment ids along the Q sequence
    kv: segment ids along the KV sequence
  """

  q: jax.Array  # [q_seq_len]
  kv: jax.Array  # [kv_seq_len]


MaskFunctionType = Callable[..., jax.Array]


def get_kernel_name(
    is_mqa: bool, save_residuals: bool, is_segmented: bool, phase: str
) -> str:
  """Returns a unique name for all SplashAttention kernel variants."""
  assert phase in ["dq", "dkv", "fwd"]
  # Saving residuals is supported only for the fwd phase.
  assert not save_residuals or phase == "fwd"
  residuals = "_residuals" if save_residuals else "_no_residuals"
  attention_type = "mqa" if is_mqa else "mha"
  segments = "_segmented" if is_segmented else ""
  return f"splash_{attention_type}_{phase}{segments}{residuals}"


# Splash attention implementation


# We use an IntEnum to make it JSON serializable as regen metadata.
class QKVLayout(enum.IntEnum):
  HEAD_DIM_MINOR = enum.auto()  # [..., seq_len, head_dim]
  SEQ_MINOR = enum.auto()  # [..., head_dim, seq_len]


def from_head_minor(vals: tuple[Any, ...], layout: QKVLayout):
  if layout == QKVLayout.HEAD_DIM_MINOR:
    return vals
  return (*vals[:-2], vals[-1], vals[-2])


def _group_segment_spec(ids, num_heads, tile_size, seq_minor, width, sequence_axis, unravel):
  """Load one ID array for each contiguous group of attention heads."""
  groups, length = ids.shape
  block_shape = (width, tile_size) if seq_minor else (tile_size, width)
  array_shape = (groups, width, length) if seq_minor else (groups, length, width)
  expanded = ids[:, None, :] if seq_minor else ids[:, :, None]

  def index_map(h, i, j):
    tile = (i, j)[sequence_axis]
    group = _div(h, num_heads // groups)
    return (group, 0, tile) if seq_minor else (group, tile, 0)

  return (
      pl.BlockSpec((None, *block_shape), unravel(index_map)),
      jnp.broadcast_to(expanded, array_shape),
  )


def _block_mask_value(ref, grid_idx, head, num_heads):
  """Read a shared mask or a mask for a contiguous group of heads."""
  if ref.ndim == 2:
    group = head // (num_heads // ref.shape[0])
    return ref[group, grid_idx].astype(jnp.int32)
  return ref[grid_idx].astype(jnp.int32)


@dataclasses.dataclass(frozen=True, slots=True)
class SplashConfig:
  """Tile sizes parameterizing SplashAttention kernels.

  Tile sizes and physical layouts affect performance and floating-point
  reduction order, so different configurations need not be bitwise identical.

  Note that changing the layouts only influences the physical layout that the
  kernel will enforce. The logical interface to splash attention always takes
  the head dimension as the minormost one.
  """

  block_q: int
  block_kv: int
  block_kv_compute: int | None = None

  block_q_dkv: int | None = None
  block_kv_dkv: int | None = None
  block_kv_dkv_compute: int | None = None

  # TODO: Remove these 3 params, they're only kept for backwards compatibility.
  block_q_dq: int | None = None
  block_kv_dq: int | None = None
  use_fused_bwd_kernel: bool = True

  q_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR
  k_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR
  v_layout: QKVLayout = QKVLayout.HEAD_DIM_MINOR

  fwd_cost_estimate: pl.CostEstimate | None = None
  bwd_cost_estimate: pl.CostEstimate | None = None

  residual_checkpoint_name: str | None = None  # whether to checkpoint outputs
  attn_logits_soft_cap: float | None = None
  fuse_reciprocal: bool = True  # whether to compute o / lse inside the kernel
  use_base2_exp: bool = True
  max_logit_const: float | None = None
  interpret: bool = False
  # The fused bwd kernel accumulates dq at every grid step. To safely avoid
  # read/write conflicts we conservatively avoid *any* in-kernel reductions.
  # This parameter allows to override this behavior and specifies the number of
  # reduction steps. For now, only 3 or all the kv steps are supported.
  dq_reduction_steps: int | None = None
  # Arithmetic reordering may change floating-point rounding.
  combine_log2_scale: bool = False
  bwd_kv_unroll: bool = True
  bwd_dq_first: bool = False
  bwd_cast_before_transpose: bool = False
  bwd_scale_after_dot: bool = False
  omit_unused_max_logits: bool = False
  compact_stats_output: bool = False
  bwd_scheduler: bool | None = None
  # Caller contract: every full tile in MaskInfo must also be fully allowed
  # by the runtime segment IDs. Partial tiles retain exact segment checks.
  segment_mask_on_partial_only: bool = False
  # Skip disjoint forward KV compute subtiles encoded in the high 6 bits of
  # int8 block_mask (bit 2+t = 1 skips subtile t) on partial tiles without a
  # dynamic while_loop. Mirrors bwd_skip_disjoint_subtiles for 2..6 subtiles.
  fwd_skip_disjoint_subtiles: bool = False
  bwd_skip_disjoint_subtiles: bool = False
  fwd_vmem_limit_bytes: int | None = None
  bwd_vmem_limit_bytes: int | None = None
  # An experimental scheduler that sometimes produces better softmax overlap.
  use_experimental_scheduler: bool = False
  # If provided, scale FP32 QK logits inside the kernel. Keeping this optional
  # preserves the legacy path, where callers pre-scale Q before invoking Splash.
  softmax_scale: float | None = None
  # Keeping the forward KV loop rolled can reduce VMEM for large tiles.
  fwd_kv_unroll: bool = True
  # Prune disjoint KV blocks and skip empty/full compute subtiles for 1D
  # segment_ids in the forward pass. Defaults to off to preserve the legacy
  # forward schedule until validated on full-model training.
  fwd_segment_schedule: bool = False
  # Full-mask MHA with shared segment IDs. Uses three FP32 dQ slots.
  bwd_segment_schedule: bool = False
  # Drop idle KV rows from that schedule and alias zero-filled dK/dV.
  bwd_compact_rows: bool = False
  # Accumulate dK/dV as [KV, D] and transpose once at the final store.
  bwd_defer_transpose: bool = False
  # Group highly interleaved IDs before building the full-mask schedule.
  bwd_sort_segments: bool = False
  # Fuse empty-row masking on the packed native path. With scale_after_dot,
  # scale dK and dQ only after FP32 accumulation, before the output casts.
  bwd_fold_scale: bool = False
  # Combine adjacent live KV subtiles in the packed native backward loop.
  # Wider dots trade additional VMEM and different dQ rounding for fewer drains.
  bwd_coalesce_subtiles: bool = False
  # Use spare PV columns for the row sum. MXU input rounding affects LSE.
  fwd_pv_rowsum: bool = False
  # Group Q transfers, but retain the original per-Q skip masks and dot shapes.
  bwd_q_group_size: int = 1
  # v7x experiment. Keep the low-level path opt-in because it changes the
  # compiler's MXU scheduling and is currently slower than the default path.
  bwd_mxu: str = "auto"
  enable_explicit_mxu: bool = False
  # Keep online statistics and output live across consecutive KV subtiles.
  fwd_carry: bool = False
  # Override Q layout for the forward pass without changing dKV scheduling.
  fwd_q_layout: QKVLayout | None = None
  # For online BF16 PV with spare lanes, carry the denominator inside O.
  fwd_pack_rowsum: bool = False
  # Align full-mask KV windows with the first live compute subtile.
  # Requires fwd_segment_schedule=True and fwd_pack_rowsum=True.
  fwd_align_subtiles: bool = False
  # Unroll short live runs and peel masked boundaries of aligned windows.
  fwd_coalesce_subtiles: bool = False
  # Decouple softmax exp2 from online max(logits) using mean-centered K and a
  # per-head Cauchy-Schwarz upper bound, with runtime fallback to exact online
  # softmax when the bound exceeds cauchy_schwarz_max_bound.
  use_cauchy_schwarz_softmax: bool = False
  cauchy_schwarz_max_bound: float = 75.0

  def __post_init__(self):
    if self.bwd_mxu != "auto" and self.bwd_mxu not in _MXU_ROWS:
      raise ValueError(f"Unknown backward MXU schedule: {self.bwd_mxu}")
    if self.bwd_q_group_size not in (1, 2, 4):
      raise ValueError("bwd_q_group_size must be 1, 2 or 4")
    if self.block_kv_compute is None:
      object.__setattr__(self, "block_kv_compute", self.block_kv)
    if self.block_kv_dkv_compute is None:
      object.__setattr__(self, "block_kv_dkv_compute", self.block_kv_dkv)

    if self.dq_reduction_steps is not None and self.dq_reduction_steps != 3:
      raise ValueError(
          f"Invalid dq_reduction_steps: {self.dq_reduction_steps}, only 3 or"
          " None are supported."
      )
    if not self.use_fused_bwd_kernel:
      raise ValueError("Only the fused bwd kernel is supported.")
    if self.cauchy_schwarz_max_bound <= 0:
      raise ValueError(
          "cauchy_schwarz_max_bound must be > 0, got"
          f" {self.cauchy_schwarz_max_bound}."
      )
    if self.use_cauchy_schwarz_softmax and self.max_logit_const is not None:
      raise ValueError(
          "use_cauchy_schwarz_softmax cannot be combined with max_logit_const."
      )

  @property
  def explicit_mxu_mode(self) -> str | None:
    """Select the backward schedule only when explicitly enabled."""
    if not self.enable_explicit_mxu:
      return None
    return "reuse" if self.bwd_mxu == "auto" else self.bwd_mxu

  @property
  def has_backward_blocks(self) -> bool:
    backward_blocks = (
        self.block_q_dkv,
        self.block_kv_dkv,
        self.block_kv_dkv_compute,
    )
    return all(b is not None for b in backward_blocks)

  @classmethod
  def get_default(cls):
    # TODO: Select better parameters based on a heuristic.
    return SplashConfig(
        block_q=128,
        block_kv=128,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        block_q_dq=128,
        block_kv_dq=128,
        fuse_reciprocal=True,
    )


to_i32 = lambda x: x.astype(jnp.int32)


def _has_new_opt_flags(config: SplashConfig) -> bool:
  """Returns whether any opt-in packed-MHA optimization is enabled."""
  return bool(
      config.fwd_segment_schedule
      or config.fwd_skip_disjoint_subtiles
      or config.fwd_pack_rowsum
      or config.fwd_align_subtiles
      or config.fwd_coalesce_subtiles
      or config.fwd_carry
      or config.fwd_pv_rowsum
      or config.fwd_q_layout is not None
      or config.use_cauchy_schwarz_softmax
      or config.bwd_segment_schedule
      or config.bwd_compact_rows
      or config.bwd_defer_transpose
      or config.bwd_sort_segments
      or config.bwd_fold_scale
      or config.bwd_coalesce_subtiles
      or config.bwd_q_group_size != 1
      or config.enable_explicit_mxu
  )


def _use_neg_inf_mask(config: SplashConfig, mask_value: float) -> bool:
  """Uses -inf masking only on opt-in paths under the default mask sentinel."""
  return _has_new_opt_flags(config) and mask_value == base.DEFAULT_MASK_VALUE


def _use_native_layout(
    config,
    q,
    k,
    v,
    segment_ids,
    mask_info,
    mask_function,
    *,
    is_mqa,
    segmented_backward=False,
    allow_cauchy_schwarz=False,
):
  """Select the sequence-minor layout without changing attention semantics.

  This is a compile-time implementation choice, not a caller tuning flag.
  In particular, never turn online softmax into fixed-shift softmax here.
  Retain the caller's tile sizes: MaskInfo was constructed for those tiles.
  """
  return (
      not is_mqa
      and q.ndim == k.ndim == v.ndim == 3
      and q.shape[0] == k.shape[0] == v.shape[0]
      and q.dtype == k.dtype == v.dtype == jnp.bfloat16
      and config.q_layout == config.k_layout == config.v_layout
      == QKVLayout.SEQ_MINOR
      and (
          (
              (config.max_logit_const == 0.0 or segmented_backward)
              and config.combine_log2_scale
              and config.softmax_scale is not None
          )
          or (
              allow_cauchy_schwarz
              and config.use_cauchy_schwarz_softmax
              and config.max_logit_const is None
          )
      )
      and config.use_base2_exp
      and config.attn_logits_soft_cap is None
      and segment_ids is not None
      and mask_info.partial_mask_blocks is None
      and mask_function is None
  )


def _apply_mask_and_soft_cap(
    qk: jax.Array,
    mask_value: float,
    mask_ref,
    q_sequence_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    *,
    attn_logits_soft_cap: float | None,
    k_slice: pl.Slice,
    k_offset: int | jax.Array,
    bq: int,
    k_in_lanes=True,
    mask_function=None,
    has_partial_mask: bool = False,
    kv_segment_ids_seq_minor: bool = False,
    use_neg_inf_mask: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  assert mask_ref is None or q_sequence_ref is None
  assert (q_sequence_ref is None) == (mask_function is None)

  masks = []
  if has_partial_mask:
    if mask_ref is not None:
      mask = mask_ref[:, k_slice] if k_in_lanes else mask_ref[k_slice, :]
      masks.append(mask)
    elif mask_function is not None:
      # Compute the mask using the given q_sequence indices.
      # KV indices are computed on the fly. This works because we only support Q
      # sequence sharding. If we wanted to compute Q indices too, then we would
      # need to keep into account the current shard along Q sequence.

      if k_in_lanes:
        assert q_sequence_ref.shape == (bq, NUM_LANES)

        k_sequence = k_offset + jax.lax.broadcasted_iota(
            jnp.int32, (bq, k_slice.size), 1
        )

        repeats, rem = divmod(k_slice.size, NUM_LANES)
        assert rem == 0
        q_sequence = jnp.tile(
            q_sequence_ref[...], (1, repeats)
        )  # [bq, k_slice.size]
      else:
        assert q_sequence_ref.shape == (NUM_SUBLANES, bq)

        k_sequence = k_offset + jax.lax.broadcasted_iota(
            jnp.int32, (k_slice.size, bq), 0
        )
        q_sequence = q_sequence_ref[:1, :]  # [1, bq]
        q_sequence = jnp.broadcast_to(q_sequence, (k_slice.size, bq))

      assert q_sequence.shape == k_sequence.shape
      computed_mask = mask_function(q_sequence, k_sequence)  # pytype: disable=wrong-arg-count
      if computed_mask.dtype != jnp.dtype(jnp.bool_):
        raise ValueError(
            "Mask function must return a boolean-valued array, but got:"
            f" {computed_mask.dtype}"
        )
      masks.append(computed_mask)

  if q_segment_ids_ref is not None:
    if k_in_lanes:
      kv_ids = kv_segment_ids_ref[:1, k_slice]  # [1, k_slice]
      repeats, rem = divmod(kv_ids.shape[1], NUM_LANES)
      if rem:
        raise NotImplementedError(f"block_kv must be a multiple of {NUM_LANES}")
      q_ids = jnp.tile(q_segment_ids_ref[:], (1, repeats))  # [bq, bkv]
    else:
      assert bq == q_segment_ids_ref.shape[-1]
      if kv_segment_ids_seq_minor:
        kv_ids = jnp.broadcast_to(
            kv_segment_ids_ref[:1, k_slice].T,
            (k_slice.size, bq),
        )
      else:
        repeats, rem = divmod(bq, NUM_LANES)
        if rem:
          raise NotImplementedError(
              f"block_q must be a multiple of {NUM_LANES}"
          )
        kv_ids = jnp.tile(
            kv_segment_ids_ref[k_slice, :], (1, repeats)
        )  # [k_slice, bq]
      q_ids = q_segment_ids_ref[:1, :]  # [1, bq]
    masks.append(q_ids == kv_ids)

  def cap_logits(logits):
    if attn_logits_soft_cap is not None:
      logits = jnp.tanh(qk / attn_logits_soft_cap)
      return logits * attn_logits_soft_cap
    else:
      return logits

  if masks:
    mask = functools.reduce(jnp.logical_and, masks)
    qk = cap_logits(qk)
    # On opt-in paths under the default sentinel, use -inf so a fully masked
    # query inside a live tile keeps exact-zero probability (exp(m - m) != 1).
    # On legacy all-off paths or explicit finite mask_value, preserve mask_value.
    qk = jnp.where(mask, qk, -jnp.inf if use_neg_inf_mask else mask_value)
  else:
    qk = cap_logits(qk)
  return qk


def _next_subtile_group(bits):
  """Decode a nonempty 8-subtile word, preserving both bits of each state."""
  t = (31 - lax.clz(bits & -bits)) >> 1
  word = bits >> (2 * t)
  # Fold 01 (partial) and 10 (full) onto bit 0 of each two-bit field.
  live = word | (word >> 1)
  four = (live & 0x55) == 0x55
  two = ~four & ((live & 0x5) == 0x5)
  # Clear both bits of every consumed state, leaving holes intact.
  consumed = jnp.where(four, 0xFF, jnp.where(two, 0xF, 0x3))
  return t, four, two, (word & 0x3F) == 0x2A, bits & ~(consumed << (2 * t))


def flash_attention_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    subtile_mask_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    sinks_ref,
    mask_ref,
    q_sequence_ref,
    max_logit_value_ref,
    cs_bound_ref,
    cs_k_mean_ref,
    # Outputs
    o_ref,
    logsumexp_ref,
    l_linear_ref,
    max_logits_ref,
    # Scratch
    m_scratch_ref,
    l_scratch_ref,
    o_scratch_ref,
    *extra_scratch_refs,
    mask_value: float,
    kv_steps: int,
    bq: int,
    bkv: int,
    bkv_compute: int,
    head_dim_v: int,
    mask_function: MaskFunctionType | None,
    fuse_reciprocal: bool,  # config.fuse_reciprocal or not save_residuals
    config: SplashConfig,
    native_layout: bool = False,
    in_kernel_cs: bool = False,
    pack_rowsum: bool = False,
    align_subtiles: bool = False,
):
  del mask_next_ref, active_rows_ref
  cs_bound_scratch_ref = extra_scratch_refs[0] if in_kernel_cs else None
  float32 = jnp.float32
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  # If the head_dim_v is not a multiple of the number of lanes, it will be
  # padded to that multiple with zeros.
  head_dim_v_repeats = pl.cdiv(head_dim_v, NUM_LANES)

  grid_idx = pl.program_id(1)
  h = pl.program_id(0)

  use_neg_inf_mask = _use_neg_inf_mask(config, mask_value)
  groups_per_window = bkv // (8 * bkv_compute) if align_subtiles else 1
  should_run = True
  skip_subtiles = jnp.int32(0)
  if align_subtiles:
    entry = active_cols_ref[grid_idx]
    j = entry & 0xFFF
    should_initialize = (entry & (1 << 12)) != 0
    should_write = (entry & (1 << 13)) != 0
    states = (
        subtile_mask_ref[grid_idx] if groups_per_window > 1 else (entry >> 16) & 0xFFFF
    )
    if groups_per_window == 4:
      upper = block_mask_ref[grid_idx]
      should_run = (states | upper) != 0
    else:
      should_run = states != 0
    should_not_mask = True  # Only FullMask can shift its window.
  elif block_mask_ref is not None:
    kind = _block_mask_value(block_mask_ref, grid_idx, h, pl.num_programs(0))
    if config.fwd_skip_disjoint_subtiles:
      skip_subtiles = (kind.astype(jnp.int32) & 0xFF) >> 2
      kind &= 3
    should_not_mask = kind != 1
    should_run = kind != 0
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
    j = active_cols_ref[grid_idx].astype(jnp.int32)
  else:
    should_not_mask = False
    j = grid_idx % kv_steps
    should_initialize = j == 0
    should_write = j == kv_steps - 1

  max_logit_estimate = config.max_logit_const  # potentially None
  if max_logit_value_ref is not None:  # already ensures max_logit_const is None
    max_logit_estimate = max_logit_value_ref[0, h]

  if config.use_base2_exp and max_logit_estimate is not None:
    max_logit_estimate *= LOG2E

  if in_kernel_cs:
    cs_scale = 1.0 if config.softmax_scale is None else float(config.softmax_scale)
    cs_log_scale = LOG2E if config.use_base2_exp else 1.0
    k_max_norm_h = cs_bound_ref[0, h]
    cs_bound = None
    use_cs = None
  elif cs_bound_ref is not None:
    cs_bound = cs_bound_ref[0, h]
    use_cs = cs_bound >= 0.0
  else:
    cs_bound = None
    use_cs = None

  # A segment often starts inside the first subtile and spans the next
  # seven (01 followed by seven 10 states, low bits first). Seed O with
  # the first PV result instead of clearing and reading back two buffers.
  # Restrict the extra unrolled body to the wide grouped path.
  seed_first_group = groups_per_window > 1 and config.fwd_coalesce_subtiles
  if seed_first_group:
    seed = should_initialize & ((states & 0xFFFF) == 0xAAA9)
    should_initialize &= ~seed

  @pl.when(should_initialize)
  def init():
    o_scratch_ref[...] = jnp.zeros_like(o_scratch_ref)

    sink = None
    if sinks_ref is not None:
      sink = sinks_ref[0, h].astype(m_scratch_ref.dtype)
      if config.use_base2_exp:
        sink *= LOG2E

    if in_kernel_cs:
      # Algebraic identity: (K - 1*mu^T)^T Q - M(q) = K^T Q - (M(q) + Q^T mu).
      # Compute per-Q-token M_eff(q) once per Q block in init() so compute
      # steps never touch K, add zero extra ops, and get exact per-Q bounds.
      if native_layout:
        q_f32 = q_ref[...].astype(float32)
        q_norm = jnp.sqrt(jnp.sum(q_f32 * q_f32, axis=0, keepdims=True))
        m_q = (
            jnp.float32(cs_scale * 1.005) * q_norm * k_max_norm_h
            + jnp.float32(1e-3)
        )
        m_q_max = jnp.max(
            jnp.broadcast_to(m_q, (NUM_SUBLANES, bq)), axis=-1, keepdims=True
        )
        use_cs_vec = (
            jnp.broadcast_to(m_q_max, cs_bound_scratch_ref.shape)
            <= jnp.float32(config.cauchy_schwarz_max_bound)
        )
        q_dot_mu = jnp.float32(cs_scale) * jnp.sum(
            q_f32 * cs_k_mean_ref[:, :1], axis=0, keepdims=True
        )
        m_eff = jnp.broadcast_to(
            (m_q + q_dot_mu) * jnp.float32(cs_log_scale), m_scratch_ref.shape
        )
      else:
        q_f32 = (
            q_ref[...].astype(float32)
            if config.q_layout == HEAD_DIM_MINOR
            else q_ref[...].T.astype(float32)
        )
        k_mean_row = (
            cs_k_mean_ref[:1, :]
            if config.k_layout == HEAD_DIM_MINOR
            else cs_k_mean_ref[:, :1].T
        )
        q_norm = jnp.sqrt(jnp.sum(q_f32 * q_f32, axis=-1, keepdims=True))
        m_q = (
            jnp.float32(cs_scale * 1.005) * q_norm * k_max_norm_h
            + jnp.float32(1e-3)
        )
        m_q_max = jnp.max(
            jnp.broadcast_to(m_q, (bq, NUM_LANES)), axis=0, keepdims=True
        )
        use_cs_vec = (
            jnp.broadcast_to(m_q_max, cs_bound_scratch_ref.shape)
            <= jnp.float32(config.cauchy_schwarz_max_bound)
        )
        q_dot_mu = jnp.float32(cs_scale) * jnp.sum(
            q_f32 * k_mean_row, axis=-1, keepdims=True
        )
        m_eff = jnp.broadcast_to(
            (m_q + q_dot_mu) * jnp.float32(cs_log_scale), m_scratch_ref.shape
        )
      cs_flag_vec = jnp.where(use_cs_vec, jnp.float32(1.0), jnp.float32(-1.0))
      cs_bound_scratch_ref[...] = cs_flag_vec
      m_scratch_ref[...] = jnp.where(
          cs_flag_vec[0, 0] >= 0.0,
          m_eff,
          jnp.full_like(m_scratch_ref, -jnp.inf),
      )
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif cs_bound_ref is not None:
      m_init_val = jnp.where(use_cs, cs_bound, -jnp.inf)
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, m_init_val)
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif sinks_ref is None and max_logit_estimate is None:
      m_scratch_ref[...] = jnp.full_like(
          m_scratch_ref, -jnp.inf if use_neg_inf_mask else mask_value
      )
      if not pack_rowsum:
        l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif sinks_ref is None and max_logit_estimate is not None:
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, max_logit_estimate)
      l_scratch_ref[...] = jnp.zeros_like(l_scratch_ref)
    elif sinks_ref is not None and max_logit_estimate is None:
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, sink)
      l_scratch_ref[...] = jnp.ones_like(l_scratch_ref)
    else:  # sinks_ref is not None and max_logit_estimate is not None
      exp = jnp.exp2 if config.use_base2_exp else jnp.exp
      m_scratch_ref[...] = jnp.full_like(m_scratch_ref, max_logit_estimate)
      l_scratch_ref[...] = exp(
          sink - jnp.full_like(l_scratch_ref, max_logit_estimate)
      )

  if in_kernel_cs:
    cs_bound = cs_bound_scratch_ref[...][0, 0]
    use_cs = cs_bound >= 0.0

  def store_output_stat(ref, value):
    ref[...] = (
        jnp.broadcast_to(value[:, :1].T, (NUM_SUBLANES, bq))
        if config.compact_stats_output
        else value
    ).astype(ref.dtype)

  if native_layout and not (
      cs_bound_ref is not None and subtile_mask_ref is not None
  ):
    resident_q = q_ref[...]
    if config.use_base2_exp and config.softmax_scale is None:
      resident_q = resident_q * LOG2E
  else:
    resident_q = None

  def _load_resident_q():
    if resident_q is not None:
      return resident_q
    q_val = q_ref[...]
    if config.use_base2_exp and config.softmax_scale is None:
      q_val = q_val * LOG2E
    return q_val

  def kvmajor_body(
      kv_compute_index,
      has_partial_mask,
      apply_segment_mask: bool = True,
      fixed_max_bound=None,
      q_native=None,
      use_m_scratch_bound: bool = False,
  ):
    # Keep P as [KV, Q] so V @ P accumulates directly into [D, Q].
    # This avoids padding D in the minor axis of the output scratch buffer.
    window = pl.ds(kv_compute_index * bkv_compute, bkv_compute)
    q_mat = q_native if q_native is not None else _load_resident_q()
    logits = lax.dot_general(
        k_ref[:, window], q_mat, TN_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    if config.softmax_scale is not None:
      if config.use_base2_exp and config.combine_log2_scale:
        logits *= jnp.float32(config.softmax_scale * LOG2E)
      else:
        logits *= jnp.float32(config.softmax_scale)
        if config.use_base2_exp:
          logits *= jnp.float32(LOG2E)
    if apply_segment_mask and (
        subtile_mask_ref is not None
        or align_subtiles
        or not config.segment_mask_on_partial_only
        or has_partial_mask
    ):
      q_ids = (
          q_segment_ids_ref[:1, :]
          if q_segment_ids_ref.shape[0] <= NUM_SUBLANES
          else q_segment_ids_ref[:, :1].T
      )
      kv_ids = kv_segment_ids_ref[:1, window].T
      logits = jnp.where(
          kv_ids == q_ids, logits, -jnp.inf if use_neg_inf_mask else mask_value
      )
    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    bound = (
        m_scratch_ref[:1, :]
        if use_m_scratch_bound
        else (
            fixed_max_bound
            if fixed_max_bound is not None
            else max_logit_estimate
        )
    )
    v_dim = v_ref.shape[0]
    # Pad only the non-reducing PV dimension; keep stored values and gradients
    # at their original width while improving narrow-head MXU mapping.
    pv_width = 120 if v_dim == 72 else max(v_dim, NUM_LANES)
    fuse_pv_rowsum = (
        (config.use_cauchy_schwarz_softmax or config.fwd_pv_rowsum)
        and bound is not None
        and v_dim % NUM_SUBLANES == 0
        and pv_width - v_dim >= NUM_SUBLANES
    )
    if bound is None:
      m_prev = m_scratch_ref[...]
      l_prev = l_scratch_ref[...]
      m_curr = jnp.max(logits, axis=0, keepdims=True)
      m_next = jnp.maximum(m_prev, jnp.broadcast_to(m_curr, m_prev.shape))
      safe_m_next = jnp.where(m_next == -jnp.inf, 0.0, m_next)
      probabilities = exp(logits - safe_m_next[:1, :])
      alpha = exp(m_prev - safe_m_next)
      if not fuse_pv_rowsum:
        current_l = jnp.sum(probabilities, axis=0, keepdims=True)
        l_next = jnp.broadcast_to(current_l, l_prev.shape) + alpha * l_prev
        m_scratch_ref[...], l_scratch_ref[...] = m_next, l_next
      else:
        m_scratch_ref[...] = m_next
    else:
      probabilities = exp(logits - bound)
      if not fuse_pv_rowsum:
        current_l = jnp.sum(probabilities, axis=0, keepdims=True)
        l_scratch_ref[...] += jnp.broadcast_to(current_l, l_scratch_ref.shape)
      alpha = None
    # The reference PV consumes FP32 P; do not introduce a BF16 cast here.
    values = v_ref[:, window]
    if fuse_pv_rowsum:
      # Pack 8 all-1.0 rows into the spare PV padding sublanes so the PV MXU
      # computes 1 @ P = sum(P, axis=0) for free, removing the VPU rowsum.
      ones_rows = jnp.ones((NUM_SUBLANES, bkv_compute), dtype=values.dtype)
      values = jnp.concatenate([values, ones_rows], axis=0)
      rem_pad = pv_width - v_dim - NUM_SUBLANES
      if rem_pad > 0:
        values = jnp.pad(values, ((0, rem_pad), (0, 0)))
    elif pv_width > v_dim:
      values = jnp.pad(values, ((0, pv_width - v_dim), (0, 0)))
    output_t = lax.dot_general(
        values, probabilities, NN_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )
    o_curr = output_t[:v_dim, :]
    if alpha is None:
      o_scratch_ref[...] += o_curr
      if fuse_pv_rowsum:
        l_scratch_ref[...] += output_t[v_dim : v_dim + NUM_SUBLANES, :]
    else:
      o_scratch_ref[...] = alpha[:1, :] * o_scratch_ref[...] + o_curr
      if fuse_pv_rowsum:
        l_scratch_ref[...] = (
            output_t[v_dim : v_dim + NUM_SUBLANES, :] + alpha * l_prev
        )

  def body(
      kv_compute_index,
      carry,
      has_partial_mask=False,
      apply_segment_mask: bool = True,
      fixed_max_bound=None,
      q_native=None,
      use_m_scratch_bound: bool = False,
  ):
    if native_layout:
      kvmajor_body(
          kv_compute_index,
          has_partial_mask,
          apply_segment_mask=apply_segment_mask,
          fixed_max_bound=fixed_max_bound,
          q_native=q_native,
          use_m_scratch_bound=use_m_scratch_bound,
      )
      return
    slice_k = pl.ds(kv_compute_index * bkv_compute, bkv_compute)
    bound = (
        fixed_max_bound if fixed_max_bound is not None else max_logit_estimate
    )
    use_fixed = use_m_scratch_bound or (bound is not None)
    if carry is None:
      m_prev = (
          m_scratch_ref[...] if (not use_fixed or use_m_scratch_bound) else None
      )
      l_prev = None if pack_rowsum else l_scratch_ref[...]
    else:
      m_prev, l_prev, o_prev = carry
    if m_prev is not None:
      assert m_prev.shape == (bq, NUM_LANES)
    assert pack_rowsum or l_prev.shape == (bq, NUM_LANES)

    q = q_ref[...] if config.q_layout == HEAD_DIM_MINOR else q_ref[...].T
    if config.use_base2_exp and config.softmax_scale is None:
      q *= LOG2E

    qk_dims = (
        NT_DIM_NUMBERS if config.k_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    if config.k_layout == HEAD_DIM_MINOR:
      k = k_ref[slice_k, :]
    else:
      k = k_ref[:, slice_k]
    qk = lax.dot_general(q, k, qk_dims, preferred_element_type=float32)
    if config.softmax_scale is not None:
      if config.use_base2_exp and config.combine_log2_scale:
        qk *= jnp.float32(config.softmax_scale * LOG2E)
      else:
        qk *= jnp.float32(config.softmax_scale)
        if config.use_base2_exp:
          qk *= jnp.float32(LOG2E)

    assert qk.shape == (bq, bkv_compute)
    use_seg_mask = apply_segment_mask and (
        subtile_mask_ref is not None
        or align_subtiles
        or not config.segment_mask_on_partial_only
        or has_partial_mask
    )
    apply_mask_and_soft_cap = functools.partial(
        _apply_mask_and_soft_cap,
        qk,
        mask_value,
        mask_ref,
        q_sequence_ref,
        q_segment_ids_ref if use_seg_mask else None,
        kv_segment_ids_ref if use_seg_mask else None,
        attn_logits_soft_cap=attn_logits_soft_cap,
        k_slice=slice_k,
        k_offset=(
            j * (bkv_compute if align_subtiles else bkv)
            + kv_compute_index * bkv_compute
        ),
        bq=bq,
        mask_function=mask_function,
        has_partial_mask=has_partial_mask,
        use_neg_inf_mask=use_neg_inf_mask,
    )

    qk = apply_mask_and_soft_cap()

    if not use_fixed:
      if groups_per_window == 4 and bkv_compute == 4 * NUM_LANES:
        # Fold four lane groups into one before the cross-lane reduction.
        split = 2 * NUM_LANES
        half = jnp.maximum(qk[:, :split], qk[:, split:])
        quarter = jnp.maximum(half[:, :NUM_LANES], half[:, NUM_LANES:])
        m_curr = quarter.max(axis=-1, keepdims=True)
      else:
        m_curr = qk.max(axis=-1)[:, None]  # pytype: disable=attribute-error
      assert m_curr.shape == (bq, 1)
      m_next = jnp.maximum(m_prev, m_curr)
      assert m_next.shape == (bq, NUM_LANES)
    else:
      m_next = None

    bkv_repeats, rem = divmod(bkv_compute, NUM_LANES)
    if rem != 0:
      raise NotImplementedError(
          f"{bkv_compute=} should be a multiple of {NUM_LANES}"
      )

    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    if use_m_scratch_bound:
      safe_m_next = None
      s_curr = exp(qk - jnp.tile(m_prev, (1, bkv_repeats)))
    elif not use_fixed:
      # Keep m_next == -inf in state for empty rows on opt-in paths, using a
      # finite shift here so masked probabilities stay zero without NaN.
      safe_m_next = (
          jnp.where(m_next == -jnp.inf, 0.0, m_next)
          if use_neg_inf_mask
          else m_next
      )
      s_curr = exp(qk - jnp.tile(safe_m_next, (1, bkv_repeats)))
    else:
      safe_m_next = None
      s_curr = exp(qk - bound)
    assert s_curr.shape == (bq, bkv_compute)

    pv_rowsum = (
        config.fwd_pv_rowsum
        and not use_fixed
        and config.v_layout == QKVLayout.SEQ_MINOR
        and v_ref.dtype == jnp.bfloat16
        and head_dim_v <= NUM_LANES
    )
    if pack_rowsum:
      # The extra columns of P @ [V | 1] obey the same online recurrence
      # as O. Keep them in the accumulator until the last KV program.
      v = jnp.pad(
          v_ref[:, slice_k], ((0, NUM_LANES - head_dim_v), (0, 0)),
          constant_values=1,
      )
      pv = lax.dot_general(
          s_curr, v, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
      )
      if carry is not None and o_prev is None:
        # The packed denominator starts at zero along with the numerator.
        return m_next, None, pv
      alpha = exp(m_prev - safe_m_next)
      if carry is not None:
        return m_next, l_prev, alpha * o_prev + pv
      m_scratch_ref[...] = m_next
      o_scratch_ref[...] = alpha * o_scratch_ref[...] + pv
      return
    if pv_rowsum:
      # Use the upper half of the same 256-wide dot for P @ 1. Its 128
      # identical columns already match the replicated online denominator.
      v = v_ref[:, slice_k]
      padded = jnp.pad(v, ((0, NUM_LANES - head_dim_v), (0, 0)))
      augmented = jnp.concatenate((padded, jnp.ones_like(padded)), axis=0)
      pv = lax.dot_general(
          s_curr, augmented, NT_DIM_NUMBERS, preferred_element_type=jnp.float32
      )
      o_curr = pv[:, :head_dim_v]
      l_curr = pv[:, NUM_LANES:]
    else:
      l_curr = lax.broadcast_in_dim(s_curr.sum(axis=-1), l_prev.shape, (0,))
    if not use_fixed:
      alpha = exp(m_prev - safe_m_next)
      l_next = l_curr + alpha * l_prev
      if carry is None:
        m_scratch_ref[...], l_scratch_ref[...] = m_next, l_next
    else:
      alpha = None
      l_scratch_ref[...] = l_curr + l_prev

    if not pv_rowsum:
      if config.v_layout == HEAD_DIM_MINOR:
        o_curr = lax.dot_general(s_curr, v_ref[slice_k, :], NN_DIM_NUMBERS)
      else:
        o_curr = lax.dot_general(s_curr, v_ref[:, slice_k], NT_DIM_NUMBERS)

    if not use_fixed:
      alpha_o = jnp.tile(alpha, (1, head_dim_v_repeats))
      alpha_o = alpha_o[..., : o_scratch_ref.shape[-1]]
      if carry is not None:
        return m_next, l_next, alpha_o * o_prev + o_curr
      o_scratch_ref[...] = alpha_o * o_scratch_ref[...] + o_curr
    else:
      o_scratch_ref[...] = o_scratch_ref[...] + o_curr

  assert bkv % bkv_compute == 0
  num_iters = (
      k_ref.shape[0 if config.k_layout == HEAD_DIM_MINOR else 1] // bkv_compute
  )

  if cs_bound_ref is not None:
    if subtile_mask_ref is not None:
      subtile_word = subtile_mask_ref[grid_idx].astype(jnp.int32)
      all_full_code = sum(2 << (2 * s) for s in range(num_iters))
      all_full_i32 = jnp.int32(np.uint32(all_full_code).astype(np.int32))
      is_all_full = subtile_word == all_full_i32
      unroll_all_full = config.fwd_kv_unroll and num_iters <= 2

      def _subtile_kind(s):
        return lax.shift_right_logical(subtile_word, s * jnp.int32(2)) & jnp.int32(3)

      def _run_cs_subtiles(has_partial_mask: bool):
        def _online_subtile_step(s, _):
          sk = _subtile_kind(s)

          @pl.when(sk == 2)
          def _():
            body(
                s,
                None,
                has_partial_mask=has_partial_mask,
                apply_segment_mask=False,
            )

          @pl.when(sk == 1)
          def _():
            body(
                s,
                None,
                has_partial_mask=has_partial_mask,
                apply_segment_mask=True,
            )

        def _cs_subtile_step(s, _):
          sk = _subtile_kind(s)

          @pl.when(sk == 2)
          def _():
            body(
                s,
                None,
                has_partial_mask=has_partial_mask,
                apply_segment_mask=False,
                fixed_max_bound=None if in_kernel_cs else cs_bound,
                use_m_scratch_bound=in_kernel_cs,
            )

          @pl.when(sk == 1)
          def _():
            body(
                s,
                None,
                has_partial_mask=has_partial_mask,
                apply_segment_mask=True,
                fixed_max_bound=None if in_kernel_cs else cs_bound,
                use_m_scratch_bound=in_kernel_cs,
            )

        @pl.when(jnp.logical_and(is_all_full, use_cs))
        def _():
          q_nat = (
              _load_resident_q()
              if (native_layout and unroll_all_full)
              else None
          )
          lax.fori_loop(
              0,
              num_iters,
              partial(
                  body,
                  has_partial_mask=has_partial_mask,
                  apply_segment_mask=False,
                  fixed_max_bound=None if in_kernel_cs else cs_bound,
                  q_native=q_nat,
                  use_m_scratch_bound=in_kernel_cs,
              ),
              None,
              unroll=unroll_all_full,
          )

        @pl.when(jnp.logical_and(jnp.logical_not(is_all_full), use_cs))
        def _():
          lax.fori_loop(0, num_iters, _cs_subtile_step, None, unroll=False)

        @pl.when(jnp.logical_not(use_cs))
        def _():
          lax.fori_loop(0, num_iters, _online_subtile_step, None, unroll=False)

      if mask_ref is None and mask_function is None:
        @pl.when(should_run)
        def _():
          _run_cs_subtiles(has_partial_mask=False)
      else:
        @pl.when(jnp.logical_and(should_not_mask, should_run))
        def _():
          _run_cs_subtiles(has_partial_mask=False)

        @pl.when(jnp.logical_and(jnp.logical_not(should_not_mask), should_run))
        def _():
          _run_cs_subtiles(has_partial_mask=True)
    else:
      @pl.when(
          jnp.logical_and(jnp.logical_and(should_not_mask, should_run), use_cs)
      )
      def _():
        q_nat = _load_resident_q() if native_layout else None
        lax.fori_loop(
            0,
            num_iters,
            partial(
                body,
                fixed_max_bound=None if in_kernel_cs else cs_bound,
                q_native=q_nat,
                use_m_scratch_bound=in_kernel_cs,
            ),
            None,
            unroll=config.fwd_kv_unroll,
        )

      @pl.when(
          jnp.logical_and(
              jnp.logical_and(jnp.logical_not(should_not_mask), should_run),
              use_cs,
          )
      )
      def _():
        q_nat = _load_resident_q() if native_layout else None
        lax.fori_loop(
            0,
            num_iters,
            partial(
                body,
                has_partial_mask=True,
                fixed_max_bound=None if in_kernel_cs else cs_bound,
                q_native=q_nat,
                use_m_scratch_bound=in_kernel_cs,
            ),
            None,
            unroll=config.fwd_kv_unroll,
        )

      @pl.when(
          jnp.logical_and(
              jnp.logical_and(should_not_mask, should_run),
              jnp.logical_not(use_cs),
          )
      )
      def _():
        q_nat = _load_resident_q() if native_layout else None
        lax.fori_loop(
            0, num_iters, partial(body, q_native=q_nat), None, unroll=False
        )

      @pl.when(
          jnp.logical_and(
              jnp.logical_and(jnp.logical_not(should_not_mask), should_run),
              jnp.logical_not(use_cs),
          )
      )
      def _():
        q_nat = _load_resident_q() if native_layout else None
        lax.fori_loop(
            0,
            num_iters,
            partial(body, has_partial_mask=True, q_native=q_nat),
            None,
            unroll=False,
        )
  else:
    if groups_per_window > 1:
      num_iters = 8

    def run_window(has_partial_mask, start=0, packed_mask=None):
      if packed_mask is not None:

        def subtile_step(t, _):
          st = (packed_mask >> (2 * t)) & 3

          @pl.when(st == 2)
          def _():
            body(
                start + t,
                None,
                has_partial_mask=has_partial_mask,
                apply_segment_mask=False,
            )

          @pl.when(st == 1)
          def _():
            body(
                start + t,
                None,
                has_partial_mask=has_partial_mask,
                apply_segment_mask=True,
            )

        if num_iters == 1:
          subtile_step(0, None)
        else:
          all_full_val = sum(2 << (2 * t) for t in range(num_iters))
          if num_iters == 16:
            all_full_val -= 1 << 32  # Interpret 0xAAAAAAAA as signed int32.
          odd_mask = sum(1 << (2 * t) for t in range(num_iters))
          is_all_full = packed_mask == all_full_val
          is_all_active_partial = jnp.logical_and(
              jnp.logical_not(is_all_full),
              ((packed_mask | (packed_mask >> 1)) & odd_mask) == odd_mask,
          )
          has_empty = jnp.logical_not(
              jnp.logical_or(is_all_full, is_all_active_partial)
          )

          coalesce = align_subtiles and config.fwd_coalesce_subtiles

          def run_group(first, masked):
            # The aligned path packs L into O. Keep the original QK/PV and
            # online recurrence for each subtile, in ascending KV order.
            state = None
            if config.fwd_carry:
              state = m_scratch_ref[...], None, o_scratch_ref[...]
            for offset, apply_mask in enumerate(masked):
              state = body(
                  start + first + offset, state, has_partial_mask, apply_mask
              )
            if state is not None:
              m_scratch_ref[...], o_scratch_ref[...] = state[0], state[2]

          if coalesce:
            # A segment may start or end inside the first or last subtile.
            # Only skip comparisons if all six interior states are full.
            edges = is_all_active_partial & ((packed_mask & 0x3FFC) == 0x2AA8)
            is_all_active_partial &= ~edges

            @pl.when(edges)
            def _():
              run_group(0, (True,) + (False,) * 6 + (True,))

          def run_dense(apply_segment_mask):
            # A fully active program has no intervening writes from the sparse
            # loop. Expose its recurrence to the scheduler without reordering KV.
            state = None
            if config.fwd_carry and max_logit_estimate is None and not native_layout:
              state = (
                  m_scratch_ref[...],
                  None if pack_rowsum else l_scratch_ref[...],
                  o_scratch_ref[...],
              )

            def advance(t, carry):
              return body(start + t, carry, has_partial_mask, apply_segment_mask)

            state = lax.fori_loop(
                0,
                num_iters,
                advance,
                state,
                unroll=config.fwd_kv_unroll,
            )
            if state is not None:
              m_scratch_ref[...] = state[0]
              if not pack_rowsum:
                l_scratch_ref[...] = state[1]
              o_scratch_ref[...] = state[2]

          @pl.when(is_all_full)
          def _():
            run_dense(False)

          @pl.when(is_all_active_partial)
          def _():
            run_dense(True)

          @pl.when(has_empty)
          def _():
            def step(bits):
              if coalesce:
                t, four, two, first_three_full, remaining = _next_subtile_group(bits)
                # The fourth subtile can be a partial boundary. Mixed runs
                # retain exact ID checks across the entire group.
                @pl.when(four & first_three_full)
                def _():
                  run_group(t, (False, False, False, True))

                @pl.when(four & ~first_three_full)
                def _():
                  run_group(t, (True,) * 4)

                @pl.when(two)
                def _():
                  run_group(t, (True, True))

                @pl.when(~(four | two))
                def _():
                  subtile_step(t, None)

                return remaining

              # Each live state (01 partial, 10 full) has exactly one set bit.
              # Consume in KV order. The high bit can be set for 16 subtiles.
              lowest = bits & -bits
              t = (31 - lax.clz(lowest)) >> 1
              subtile_step(t, None)
              return bits ^ lowest

            lax.while_loop(lambda bits: bits != 0, step, packed_mask)
      else:
        if (
            config.fwd_skip_disjoint_subtiles
            and has_partial_mask
            and block_mask_ref is not None
            and 1 < num_iters <= 6
            and mask_ref is None
            and mask_function is None
        ):
          def _masked_subtile(t, _):
            @pl.when(((skip_subtiles >> t) & 1) == 0)
            def _():
              body(t, None, has_partial_mask=True)

          lax.fori_loop(
              0, num_iters, _masked_subtile, None, unroll=config.fwd_kv_unroll
          )
        else:
          lax.fori_loop(
              0,
              num_iters,
              partial(body, has_partial_mask=has_partial_mask),
              None,
              unroll=config.fwd_kv_unroll,
          )

    if seed_first_group:
      @pl.when(seed)
      def _():
        state = (jnp.full_like(m_scratch_ref, -jnp.inf), None, None)
        for t in range(8):
          state = body(t, state, apply_segment_mask=(t == 0))
        m_scratch_ref[...], o_scratch_ref[...] = state[0], state[2]

      # Keep the second half, including the sign bit of its last state.
      states = jnp.where(seed, states & -65536, states)

    def run_subtiles(has_partial_mask: bool):
      if groups_per_window > 1:
        # Reuse one eight-subtile body for every group in this DMA.
        # Keep the outer loop rolled to avoid duplicating the entire ISA.
        def run_eight(i, _):
          if groups_per_window == 4:
            bits = jnp.where(i < 2, states, upper)
            word = (bits >> (16 * (i & 1))) & 0xFFFF
          else:
            word = (states >> (16 * i)) & 0xFFFF

          @pl.when(word != 0)
          def _():
            run_window(has_partial_mask, 8 * i, word)

        if groups_per_window == 4:
          # Each word holds two groups. Trim only the empty suffix, keeping
          # holes and the sign bit of the last subtile in each word intact.
          group_count = jnp.where(
              upper != 0,
              jnp.where((upper >> 16) != 0, 4, 3),
              jnp.where((states >> 16) != 0, 2, 1),
          )
        else:
          group_count = groups_per_window
        lax.fori_loop(0, group_count, run_eight, None, unroll=False)
      elif align_subtiles:
        run_window(has_partial_mask, packed_mask=states)
      elif subtile_mask_ref is not None:
        word = subtile_mask_ref[grid_idx].astype(jnp.int32)
        run_window(has_partial_mask, packed_mask=word)
      else:
        run_window(has_partial_mask)

    @pl.when(jnp.logical_and(should_not_mask, should_run))
    def _():
      run_subtiles(has_partial_mask=False)

    @pl.when(jnp.logical_and(jnp.logical_not(should_not_mask), should_run))
    def _():
      run_subtiles(has_partial_mask=True)

  @pl.when(should_write)
  def end():
    if native_layout:
      # Keep the exact reciprocal -> multiply -> BF16 cast sequence. Avoid
      # transposing FP32 output or broadcasting statistics to [Q, 128].
      l_native = l_scratch_ref[...]
      m_native = m_scratch_ref[...]
      output_native = o_scratch_ref[...]
      if fuse_reciprocal:
        # Empty group rows retain their initialized zero output.
        denominator = jnp.where(l_native[:1, :] == 0, 1.0, l_native[:1, :])
        output_native *= 1.0 / denominator
      output_native = output_native.astype(o_ref.dtype)
      o_ref[...] = output_native
      if logsumexp_ref is not None:
        log = jnp.log2 if config.use_base2_exp else jnp.log
        logsumexp_ref[...] = (m_native + log(l_native)).astype(logsumexp_ref.dtype)
      if l_linear_ref is not None:
        l_linear_ref[...] = l_native.astype(l_linear_ref.dtype)
      if max_logits_ref is not None:
        max_logits_ref[...] = m_native.astype(max_logits_ref.dtype)
      return
    if pack_rowsum:
      l = jnp.broadcast_to(
          o_scratch_ref[:, head_dim_v:head_dim_v + 1], (bq, NUM_LANES)
      )
    else:
      l = l_scratch_ref[...]
    m = m_scratch_ref[...]
    if fuse_reciprocal:  # allows fusing reciprocal out of the kernel
      denominator = jnp.where(l == 0, 1.0, l)
      l_inv = jnp.tile(1.0 / denominator, (1, head_dim_v_repeats))
      l_inv = l_inv[..., : o_scratch_ref.shape[-1]]
      o_ref[...] = (o_scratch_ref[...] * l_inv)[:, :head_dim_v].astype(o_ref.dtype)
    else:
      o_ref[...] = o_scratch_ref[:, :head_dim_v].astype(o_ref.dtype)
    if logsumexp_ref is not None:
      assert logsumexp_ref.shape == (
          (NUM_SUBLANES, bq) if config.compact_stats_output else (bq, NUM_LANES)
      )
      log = jnp.log2 if config.use_base2_exp else jnp.log
      logsumexp = m + log(l)
      store_output_stat(logsumexp_ref, logsumexp)
    if l_linear_ref is not None:
      assert l_linear_ref.shape == (
          (NUM_SUBLANES, bq) if config.compact_stats_output else (bq, NUM_LANES)
      )
      store_output_stat(l_linear_ref, l)
    if max_logits_ref is not None:
      assert max_logits_ref.shape == (
          (NUM_SUBLANES, bq) if config.compact_stats_output else (bq, NUM_LANES)
      )
      store_output_stat(max_logits_ref, m)


def _div(dividend: int, divisor: int):
  if divisor == 1:
    return dividend

  return lax.div(dividend, divisor)


def _bytes(x: jax.Array | jax.ShapeDtypeStruct | None) -> int:
  if x is None:
    return 0

  if jnp.issubdtype(x.dtype, jnp.floating):
    info = jnp.finfo
  elif jnp.issubdtype(x.dtype, jnp.integer):
    info = jnp.iinfo
  else:
    raise ValueError(f"Unsupported dtype: {x.dtype}")
  return math.ceil(math.prod(x.shape) * info(x.dtype).bits / 8)


def _downcast_smem_array(arr: jax.Array, max_value: int) -> jax.Array:
  if max_value <= np.iinfo(np.int8).max:
    return arr.astype(jnp.int8)
  if max_value <= np.iinfo(np.int16).max:
    return arr.astype(jnp.int16)
  return arr.astype(jnp.int32)


def _compute_active_kv_cs_stats_pallas(
    k_arranged: jax.Array,
    mask_info: MaskInfo,
    kv_seq_len: int,
    head_dim_qk: int,
    num_kv_heads: int,
    bkv: int,
    k_layout: QKVLayout,
    is_mqa: bool,
    kernel_name: str,
    interpret: bool,
) -> tuple[jax.Array, jax.Array]:
  """Computes per-head active-KV mean and centered max L2 norm using large DMA bursts."""
  assert mask_info.active_cols is not None
  assert mask_info.block_mask is not None
  assert mask_info.num_active_blocks is not None

  kv_blocks = kv_seq_len // bkv
  p2_max = mask_info.active_cols.shape[0]
  n_p2 = mask_info.num_active_blocks[0].astype(jnp.int32)
  valid_p2 = (jnp.arange(p2_max, dtype=jnp.int32) < n_p2) & (
      mask_info.block_mask.astype(jnp.int32) != 0
  )
  active_kv_fine = (
      jnp.zeros((kv_blocks,), dtype=jnp.bool_)
      .at[mask_info.active_cols.astype(jnp.int32)]
      .max(valid_p2)
  )

  # Pick a large DMA window (up to 8192 tokens = ~1.18 MB/block) so strided
  # HBM DMA latency is amortized over long contiguous bursts.
  max_cand = max(bkv, kv_seq_len // 4)
  bkv_p1 = bkv
  for cand in (8192, 4096, 2048, 1024, 512, 256, 128):
    if (
        cand >= bkv
        and cand <= max_cand
        and kv_seq_len % cand == 0
        and cand % bkv == 0
    ):
      bkv_p1 = cand
      break

  ratio = bkv_p1 // bkv
  num_blocks_p1 = kv_seq_len // bkv_p1
  active_p1_mask = jnp.any(
      active_kv_fine.reshape(num_blocks_p1, ratio), axis=1
  )
  u = jnp.sum(active_p1_mask, dtype=jnp.int32)
  p1_cols = jnp.argwhere(active_p1_mask, size=num_blocks_p1, fill_value=0)[
      :, 0
  ].astype(jnp.int32)

  sched_len = 2 * num_blocks_p1
  cols_sched = jnp.zeros((sched_len,), dtype=jnp.int32)
  cols_sched = lax.dynamic_update_slice(cols_sched, p1_cols, (0,))
  cols_sched = lax.dynamic_update_slice(cols_sched, p1_cols, (u,))
  cols_sched = _downcast_smem_array(cols_sched, max(num_blocks_p1 - 1, 0))

  idx = jnp.arange(num_blocks_p1, dtype=jnp.int32)
  p1a_kind = jnp.where(idx == u - 1, jnp.int8(2), jnp.int8(1))
  p1b_kind = jnp.where(idx == u - 1, jnp.int8(4), jnp.int8(3))
  kind_sched = jnp.zeros((sched_len,), dtype=jnp.int8)
  kind_sched = lax.dynamic_update_slice(kind_sched, p1a_kind, (0,))
  kind_sched = lax.dynamic_update_slice(kind_sched, p1b_kind, (u,))
  kind_sched = jnp.where(u == 0, jnp.int8(0), kind_sched)

  num_steps = jnp.maximum(2 * u, 1)
  inv_tokens = jnp.where(
      u > 0, 1.0 / (u.astype(jnp.float32) * float(bkv_p1)), 0.0
  ).astype(jnp.float32)
  inv_tokens_smem = jnp.broadcast_to(inv_tokens[None, None], (NUM_SUBLANES, 1))

  is_hdm = k_layout == QKVLayout.HEAD_DIM_MINOR
  mean_tile_shape = (
      (NUM_SUBLANES, head_dim_qk) if is_hdm else (head_dim_qk, NUM_LANES)
  )
  mean_full_shape = (num_kv_heads, *mean_tile_shape)
  norm_full_shape = (num_kv_heads, NUM_SUBLANES, NUM_LANES)

  def stats_kernel(
      cols_ref,
      kind_ref,
      inv_ref,
      k_ref,
      k_mean_out_ref,
      k_max_norm_out_ref,
      k_mean_scratch_ref,
      k_max_norm_scratch_ref,
  ):
    del cols_ref
    step = pl.program_id(1)
    kind = kind_ref[step].astype(jnp.int32)
    is_empty = kind == 0
    is_p1a = jnp.logical_or(kind == 1, kind == 2)
    is_p1a_last = kind == 2
    is_p1b = jnp.logical_or(kind == 3, kind == 4)
    is_p1b_last = kind == 4
    inv_n = inv_ref[0, 0]

    @pl.when(is_empty)
    def _empty():
      k_mean_out_ref[...] = jnp.zeros_like(k_mean_out_ref)
      k_max_norm_out_ref[...] = jnp.zeros_like(k_max_norm_out_ref)

    @pl.when(is_p1a)
    def _p1a():
      k_f32 = k_ref[...].astype(jnp.float32)
      if is_hdm:
        blk_sum = jnp.broadcast_to(
            jnp.sum(k_f32, axis=0, keepdims=True), k_mean_scratch_ref.shape
        )
      else:
        blk_sum = jnp.broadcast_to(
            jnp.sum(k_f32, axis=1, keepdims=True), k_mean_scratch_ref.shape
        )
      prev = jnp.where(
          step == 0,
          jnp.zeros_like(k_mean_scratch_ref),
          k_mean_scratch_ref[...],
      )
      k_sum = prev + blk_sum
      k_mean_scratch_ref[...] = jnp.where(is_p1a_last, k_sum * inv_n, k_sum)

      @pl.when(step == 0)
      def _zero_norm():
        k_max_norm_scratch_ref[...] = jnp.zeros_like(k_max_norm_scratch_ref)

    @pl.when(is_p1b)
    def _p1b():
      k_f32 = k_ref[...].astype(jnp.float32)
      if is_hdm:
        k_c = k_f32 - k_mean_scratch_ref[:1, :]
        norm_sq = jnp.broadcast_to(
            jnp.sum(k_c * k_c, axis=-1, keepdims=True), (bkv_p1, NUM_LANES)
        )
        blk_max_sq = jnp.broadcast_to(
            jnp.max(norm_sq, axis=0, keepdims=True),
            k_max_norm_scratch_ref.shape,
        )
      else:
        k_c = k_f32 - k_mean_scratch_ref[:, :1]
        norm_sq = jnp.broadcast_to(
            jnp.sum(k_c * k_c, axis=0, keepdims=True), (NUM_SUBLANES, bkv_p1)
        )
        blk_max_sq = jnp.broadcast_to(
            jnp.max(norm_sq, axis=-1, keepdims=True),
            k_max_norm_scratch_ref.shape,
        )
      next_norm = jnp.maximum(
          k_max_norm_scratch_ref[...], jnp.sqrt(blk_max_sq)
      )
      k_max_norm_scratch_ref[...] = next_norm

      @pl.when(is_p1b_last)
      def _write():
        k_mean_out_ref[...] = k_mean_scratch_ref[...]
        k_max_norm_out_ref[...] = next_norm

  def k_p1_index_map(h, step, cols_ref, _kind_ref):
    col = cols_ref[step].astype(jnp.int32)
    prefix = () if is_mqa else (h,)
    return from_head_minor((*prefix, col, 0), k_layout)

  k_block = from_head_minor(
      (bkv_p1, head_dim_qk) if is_mqa else (None, bkv_p1, head_dim_qk),
      k_layout,
  )
  k_mean_out, k_max_norm_out = pl.pallas_call(
      stats_kernel,
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=2,
          in_specs=[
              pl.BlockSpec(
                  (NUM_SUBLANES, 1),
                  lambda *_: (0, 0),
                  memory_space=pltpu.SMEM,
              ),
              pl.BlockSpec(k_block, k_p1_index_map),
          ],
          out_specs=[
              pl.BlockSpec((None, *mean_tile_shape), lambda h, *_: (h, 0, 0)),
              pl.BlockSpec(
                  (None, NUM_SUBLANES, NUM_LANES), lambda h, *_: (h, 0, 0)
              ),
          ],
          grid=(num_kv_heads, num_steps),
          scratch_shapes=[
              pltpu.VMEM(mean_tile_shape, jnp.float32),
              pltpu.VMEM((NUM_SUBLANES, NUM_LANES), jnp.float32),
          ],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
      ),
      out_shape=[
          jax.ShapeDtypeStruct(mean_full_shape, jnp.float32),
          jax.ShapeDtypeStruct(norm_full_shape, jnp.float32),
      ],
      name=f"{kernel_name}_cs_stats",
      interpret=interpret,
  )(cols_sched, kind_sched, inv_tokens_smem, k_arranged)
  return k_mean_out, k_max_norm_out[:, 0, 0]


_SEGMENT_BITMASK_WORDS = 8
_SEGMENT_BITMASK_BUCKETS = _SEGMENT_BITMASK_WORDS * 32


def _segment_block_bitmask(
    segs: jax.Array, valid: jax.Array | None = None
) -> jax.Array:
  """Returns a `[..., num_blocks, 8]` uint32 modulo-256 bitmask per block."""
  buckets = segs.astype(jnp.int32) & (_SEGMENT_BITMASK_BUCKETS - 1)
  words = buckets >> 5
  bits = jnp.left_shift(jnp.uint32(1), (buckets & 31).astype(jnp.uint32))
  word_eq = words[..., None] == jnp.arange(
      _SEGMENT_BITMASK_WORDS, dtype=jnp.int32
  )
  if valid is not None:
    word_eq = word_eq & valid[..., None]
  return jnp.bitwise_or.reduce(
      jnp.where(word_eq, bits[..., None], jnp.uint32(0)), axis=-2
  )


def _segment_class_stats(
    segs: jax.Array, valid: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns `(min, max, bitmask)` per block restricted to `valid` entries."""
  info = jnp.iinfo(segs.dtype)
  hi_fill = jnp.asarray(info.max, dtype=segs.dtype)
  lo_fill = jnp.asarray(info.min, dtype=segs.dtype)
  lo = jnp.min(jnp.where(valid, segs, hi_fill), axis=-1)
  hi = jnp.max(jnp.where(valid, segs, lo_fill), axis=-1)
  return lo, hi, _segment_block_bitmask(segs, valid)


def _onehot_lookup(table: jax.Array, idx: jax.Array) -> jax.Array:
  """Returns `table[idx]` without emitting an XLA gather."""
  onehot = idx[..., None] == jnp.arange(table.shape[-1], dtype=idx.dtype)
  return jnp.sum(jnp.where(onehot, table, jnp.zeros_like(table)), axis=-1)


def _onehot_lookup_words(table: jax.Array, idx: jax.Array) -> jax.Array:
  """Indexes `table` along axis `-2` via bitwise-OR to avoid XLA gathers."""
  onehot = idx[..., None] == jnp.arange(table.shape[-2], dtype=idx.dtype)
  return jnp.bitwise_or.reduce(
      jnp.where(onehot[..., None], table, jnp.uint32(0)), axis=-2
  )


def _onehot_lookup_bool(table: jax.Array, idx: jax.Array) -> jax.Array:
  """Indexes a boolean `table` along axis `-1` without an XLA gather."""
  onehot = idx[..., None] == jnp.arange(table.shape[-1], dtype=idx.dtype)
  return jnp.any(onehot & table, axis=-1)


def _segment_block_overlap(
    segment_ids: base.SegmentIds,
    q_idx: jax.Array | None = None,
    kv_idx: jax.Array | None = None,
    *,
    q_blocks: int,
    kv_blocks: int,
    bq: int,
    bkv: int,
) -> jax.Array:
  """Returns whether each `(q_idx, kv_idx)` tile can share any segment id."""
  q_segs = segment_ids.q.reshape(q_blocks, bq)
  kv_segs = segment_ids.kv.reshape(kv_blocks, bkv)

  def _class_overlap(
      q_stats: tuple[jax.Array, jax.Array, jax.Array],
      kv_stats: tuple[jax.Array, jax.Array, jax.Array],
  ) -> jax.Array:
    q_lo, q_hi, q_masks = q_stats
    kv_lo, kv_hi, kv_masks = kv_stats
    if q_idx is None and kv_idx is None:
      interval_overlap = (q_hi[:, None] >= kv_lo[None, :]) & (
          kv_hi[None, :] >= q_lo[:, None]
      )
      bitmask_overlap = jnp.any(
          (q_masks[:, None, :] & kv_masks[None, :, :]) != 0, axis=-1
      )
    else:
      assert q_idx is not None and kv_idx is not None
      q_lo = _onehot_lookup(q_lo, q_idx)
      q_hi = _onehot_lookup(q_hi, q_idx)
      kv_lo = _onehot_lookup(kv_lo, kv_idx)
      kv_hi = _onehot_lookup(kv_hi, kv_idx)
      q_masks = _onehot_lookup_words(q_masks, q_idx)
      kv_masks = _onehot_lookup_words(kv_masks, kv_idx)
      interval_overlap = (q_hi >= kv_lo) & (kv_hi >= q_lo)
      bitmask_overlap = jnp.any((q_masks & kv_masks) != 0, axis=-1)
    return interval_overlap & bitmask_overlap

  pos_overlap = _class_overlap(
      _segment_class_stats(q_segs, q_segs > 0),
      _segment_class_stats(kv_segs, kv_segs > 0),
  )
  neg_overlap = _class_overlap(
      _segment_class_stats(q_segs, q_segs < 0),
      _segment_class_stats(kv_segs, kv_segs < 0),
  )
  q_has_zero = jnp.any(q_segs == 0, axis=-1)
  kv_has_zero = jnp.any(kv_segs == 0, axis=-1)
  if q_idx is None and kv_idx is None:
    zero_overlap = q_has_zero[:, None] & kv_has_zero[None, :]
  else:
    assert q_idx is not None and kv_idx is not None
    zero_overlap = _onehot_lookup_bool(
        q_has_zero, q_idx
    ) & _onehot_lookup_bool(kv_has_zero, kv_idx)
  return _unvmap_any_p.bind(pos_overlap | zero_overlap | neg_overlap)


def _segment_subtile_mask(
    segment_ids: base.SegmentIds,
    q_idx: jax.Array | None = None,
    kv_idx: jax.Array | None = None,
    *,
    q_blocks: int,
    kv_blocks: int,
    bq: int,
    bkv: int,
    bkv_compute: int,
) -> jax.Array:
  """Returns packed 2-bit per-sub-tile segment states (0=empty, 1=partial, 2=full)."""
  num_iters = bkv // bkv_compute
  q_segs = segment_ids.q.reshape(q_blocks, bq)
  kv_sub_segs = segment_ids.kv.reshape(kv_blocks, num_iters, bkv_compute)
  q_min = jnp.min(q_segs, axis=-1)
  q_max = jnp.max(q_segs, axis=-1)
  kv_min = jnp.min(kv_sub_segs, axis=-1)
  kv_max = jnp.max(kv_sub_segs, axis=-1)

  if q_idx is None and kv_idx is None:
    non_empty = _segment_block_overlap(
        segment_ids,
        q_blocks=q_blocks,
        kv_blocks=kv_blocks * num_iters,
        bq=bq,
        bkv=bkv_compute,
    ).reshape(q_blocks, kv_blocks, num_iters)
    is_full = _unvmap_all_p.bind(
        (q_min[:, None, None] == q_max[:, None, None])
        & (kv_min[None, :, :] == kv_max[None, :, :])
        & (q_min[:, None, None] == kv_min[None, :, :])
    )
    state = jnp.where(is_full, 2, jnp.where(non_empty, 1, 0)).astype(jnp.int32)
    shifts = 2 * jnp.arange(num_iters, dtype=jnp.int32)
    return jnp.bitwise_or.reduce(state << shifts, axis=-1)

  assert q_idx is not None and kv_idx is not None
  q_lo = _onehot_lookup(q_min, q_idx)
  q_hi = _onehot_lookup(q_max, q_idx)
  q_const = q_lo == q_hi
  packed = jnp.zeros(q_idx.shape, dtype=jnp.int32)
  for t in range(num_iters):
    seg_t = base.SegmentIds(
        segment_ids.q, kv_sub_segs[:, t, :].reshape(kv_blocks * bkv_compute)
    )
    non_empty_t = _segment_block_overlap(
        seg_t,
        q_idx,
        kv_idx,
        q_blocks=q_blocks,
        kv_blocks=kv_blocks,
        bq=bq,
        bkv=bkv_compute,
    )
    kv_lo_t = _onehot_lookup(kv_min[:, t], kv_idx)
    kv_hi_t = _onehot_lookup(kv_max[:, t], kv_idx)
    is_full_t = _unvmap_all_p.bind(
        q_const & (kv_lo_t == kv_hi_t) & (q_lo == kv_lo_t)
    )
    state_t = jnp.where(is_full_t, 2, jnp.where(non_empty_t, 1, 0)).astype(
        jnp.int32
    )
    packed = packed | (state_t << (2 * t))
  return packed


def _align_subtile_windows(
    words: jax.Array, width: int = 8
) -> tuple[jax.Array, jax.Array]:
  """Shift each row to its first live subtile, keeping KV order.

  Each 32-subtile DMA has two adjacent int32 words. Starts are per DMA,
  while shifted states retain the input's word shape.
  """
  words_per_window = 2 if width == 32 else 1
  word_width = width // words_per_window
  num_windows = words.shape[1] // words_per_window
  first = jnp.argmax(words != 0, axis=1, keepdims=True)
  word = jnp.take_along_axis(words, first, axis=1)
  # Each live state has one set bit. Only shift rows with empty outer
  # windows, so neither the dropped prefix nor the wrapped suffix is live.
  interior = (
      (words[:, :words_per_window] == 0).all(axis=1, keepdims=True)
      & (words[:, -words_per_window:] == 0).all(axis=1, keepdims=True)
      & (word != 0)
  )
  shift = jnp.where(interior, (31 - lax.clz(word & -word)) >> 1, 0)
  cols = jnp.arange(num_windows, dtype=jnp.int32) * width
  if words_per_window == 2:
    # Move a whole word before shifting the remaining 0..15 states.
    odd = interior & ((first & 1) != 0)
    words = jnp.where(odd, jnp.roll(words, -1, axis=1), words)
    cols = cols + jnp.where(odd, word_width, 0)
  # The last shifted window is empty. Clamp even its unused DMA address.
  starts = jnp.minimum(cols + shift, (num_windows - 1) * width)
  next_words = jnp.roll(words, -1, axis=1)
  # A full final subtile can set bit 31. Zero-fill the vacated bits and
  # avoid shifting by 32 when the original window is already aligned.
  right = lax.shift_right_logical(words, 2 * shift)
  left = next_words << ((2 * (word_width - shift)) & 31)
  states = right | jnp.where(shift == 0, 0, left)
  return starts, states if word_width == 16 else states & 0xFFFF


def _refine_mask_info_with_segments(
    mask_info: MaskInfo,
    segment_ids: base.SegmentIds,
    *,
    q_blocks: int,
    kv_blocks: int,
    bq: int,
    bkv: int,
    bkv_compute: int | None = None,
    keep_empty_rows: bool = False,
    align_subtiles: bool = False,
) -> tuple[
    MaskInfo,
    jax.Array | np.ndarray | None,
    jax.Array | np.ndarray | None,
    jax.Array | None,
]:
  """Prunes `mask_info` tiles whose q and kv `segment_ids` are disjoint."""
  split_words = align_subtiles and bkv_compute is not None and bkv == 32 * bkv_compute
  use_subtile_mask = (
      bkv_compute is not None
      and bkv % bkv_compute == 0
      and (bkv // bkv_compute <= 16 or split_words)
  )
  num_rows, num_cols = q_blocks, kv_blocks
  if mask_info.active_rows is None:
    m_size = num_rows * num_cols
    idx = jnp.arange(m_size, dtype=jnp.int32)
    rows_c, cols_c = jnp.unravel_index(idx, (num_rows, num_cols))
    block_mask = (
        jnp.full((m_size,), 2, dtype=jnp.int8)
        if mask_info.block_mask is None
        else jnp.asarray(mask_info.block_mask).reshape(m_size)
    )
    valid_static = block_mask > 0
    if use_subtile_mask:
      # A memory tile whose subtiles are all skipped performs no updates.
      # Derive its activity from the same union over vmap lanes. This avoids
      # a second pass over the IDs for coarse ranges and 256-bit bitmaps.
      words_per_window = 2 if split_words else 1
      states = _segment_subtile_mask(
          segment_ids,
          q_blocks=q_blocks,
          kv_blocks=kv_blocks * words_per_window,
          bq=bq,
          bkv=bkv // words_per_window,
          bkv_compute=bkv_compute,
      )
      if align_subtiles:
        width = bkv // bkv_compute
        assert width in (8, 16, 32) and num_cols * width <= 4096
        starts, states = _align_subtile_windows(states, width)
        cols_c = starts.ravel()
      if split_words:
        subtile_mask = states[:, ::2].ravel()
        # FullMask frees the block-kind slot. Sort the upper word alongside
        # the lower word so both follow the same stable grid compaction.
        block_mask = states[:, 1::2].ravel()
        seg_any = (subtile_mask | block_mask) != 0
      else:
        subtile_mask = states.ravel()
        seg_any = subtile_mask != 0
    else:
      subtile_mask = None
      seg_any = _segment_block_overlap(
          segment_ids,
          q_blocks=q_blocks,
          kv_blocks=kv_blocks,
          bq=bq,
          bkv=bkv,
      ).reshape(m_size)
    active = valid_static & seg_any
    row_has_active = jnp.any(active.reshape(num_rows, num_cols), axis=1)
    row_has_active_per_tile = jnp.broadcast_to(
        row_has_active[:, None], (num_rows, num_cols)
    ).reshape(m_size)
    is_first_in_row = (idx % num_cols) == 0
    keep_empty = jnp.asarray(keep_empty_rows)
  else:
    rows = jnp.asarray(mask_info.active_rows, dtype=jnp.int32)
    cols = jnp.asarray(mask_info.active_cols, dtype=jnp.int32)
    m_size = rows.size
    num_active = jnp.asarray(mask_info.num_active_blocks, dtype=jnp.int32)
    block_mask = (
        jnp.full((m_size,), 2, dtype=jnp.int8)
        if mask_info.block_mask is None
        else jnp.asarray(mask_info.block_mask).reshape(m_size)
    )
    idx = jnp.arange(m_size, dtype=jnp.int32)
    in_schedule = idx < num_active[0]
    valid_static = (block_mask > 0) & in_schedule
    rows_c = jnp.clip(rows, 0, num_rows - 1)
    cols_c = jnp.clip(cols, 0, num_cols - 1)
    seg_any = _segment_block_overlap(
        segment_ids,
        rows_c,
        cols_c,
        q_blocks=q_blocks,
        kv_blocks=kv_blocks,
        bq=bq,
        bkv=bkv,
    )
    subtile_mask = (
        _segment_subtile_mask(
            segment_ids,
            rows_c,
            cols_c,
            q_blocks=q_blocks,
            kv_blocks=kv_blocks,
            bq=bq,
            bkv=bkv,
            bkv_compute=bkv_compute,
        )
        if use_subtile_mask
        else None
    )
    active = valid_static & seg_any
    row_eq = in_schedule[:, None] & (
        rows_c[:, None] == jnp.arange(num_rows, dtype=jnp.int32)[None, :]
    )
    row_has_active = jnp.any(row_eq & active[:, None], axis=0)
    first_in_row = jnp.argmax(row_eq, axis=0).astype(jnp.int32)
    row_has_active_per_tile = jnp.any(row_eq & row_has_active[None, :], axis=1)
    is_first_in_row = in_schedule & (
        idx == jnp.sum(jnp.where(row_eq, first_in_row[None, :], 0), axis=1)
    )
    keep_empty = jnp.asarray(keep_empty_rows) & jnp.all(jnp.any(row_eq, axis=0))

  keep = active | (
      (keep_empty | jnp.any(active))
      & ~row_has_active_per_tile
      & is_first_in_row
  )
  block_mask = jnp.where(active, block_mask, 0).astype(block_mask.dtype)
  if subtile_mask is not None:
    subtile_mask = jnp.where(active, subtile_mask, 0).astype(jnp.int32)
  mask_next = (
      None
      if mask_info.mask_next is None
      else jnp.asarray(mask_info.mask_next).reshape(m_size)
  )

  new_num_active = jnp.sum(keep.astype(jnp.int32), keepdims=True)
  payload = (rows_c, cols_c, block_mask)
  if mask_next is not None:
    payload = (*payload, mask_next)
  if subtile_mask is not None:
    payload = (*payload, subtile_mask)
  _, *payload = lax.sort(
      ((~keep).astype(jnp.int32), *payload), num_keys=1, is_stable=True
  )
  is_active_slot = idx < new_num_active[0]
  sorted_payload = [
      jnp.where(is_active_slot, x, 0).astype(x.dtype) for x in payload
  ]
  rows_s, cols_s, block_mask = sorted_payload[:3]
  pos = 3
  if mask_next is not None:
    mask_next_s = sorted_payload[pos]
    pos += 1
  else:
    mask_next_s = None
  subtile_mask_s = sorted_payload[pos] if subtile_mask is not None else None
  bounds_start, bounds_end = mask_info_lib.find_bounds(
      jnp.where(is_active_slot, payload[0], -1)
  )
  row_dtype = (
      (jnp.int16 if num_rows <= np.iinfo(np.int16).max else jnp.int32)
      if mask_info.active_rows is None
      else mask_info.active_rows.dtype
  )
  col_dtype = (
      (jnp.int16 if num_cols <= np.iinfo(np.int16).max else jnp.int32)
      if mask_info.active_cols is None
      else mask_info.active_cols.dtype
  )
  return (
      mask_info._replace(
          active_rows=rows_s.astype(row_dtype),
          active_cols=cols_s.astype(col_dtype),
          block_mask=block_mask,
          mask_next=mask_next_s,
          num_active_blocks=new_num_active,
      ),
      bounds_start,
      bounds_end,
      subtile_mask_s,
  )


def _splash_attention_forward(
    mask_info: MaskInfo,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    save_residuals: bool,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    max_logit_value: jax.Array | None = None,
    save_max_logits: bool = True,
) -> base.SplashCustomReturnType:
  if config.fwd_q_layout is not None:
    config = dataclasses.replace(config, q_layout=config.fwd_q_layout)
  native_layout = (
      _use_native_layout(
          config,
          q,
          k,
          v,
          segment_ids,
          mask_info,
          mask_function,
          is_mqa=is_mqa,
          allow_cauchy_schwarz=True,
      )
      and sinks is None
      and max_logit_value is None
  )
  if native_layout:
    config = dataclasses.replace(config, compact_stats_output=True)
  num_q_heads, q_seq_len, head_dim_qk = q.shape
  head_dim_v = v.shape[-1]
  # Sinks initialize L independently of O. Keep their original path, as
  # well as fixed-shift attention and heads without a spare output lane.
  pack_rowsum = (
      config.fwd_pack_rowsum
      and not config.use_cauchy_schwarz_softmax
      and not native_layout
      and config.max_logit_const is None
      and max_logit_value is None
      and sinks is None
      and config.v_layout == QKVLayout.SEQ_MINOR
      and v.dtype == jnp.bfloat16
      and head_dim_v < NUM_LANES
  )
  bq, bkv = config.block_q, config.block_kv
  bkv_compute = config.block_kv_compute
  fuse_reciprocal = config.fuse_reciprocal or not save_residuals
  save_max_logits = save_max_logits or not fuse_reciprocal
  kv_seq_len = k.shape[-2]
  kv_steps = kv_seq_len // bkv
  use_neg_inf_mask = _use_neg_inf_mask(config, mask_value)
  can_refine = (
      config.fwd_segment_schedule
      and segment_ids is not None
      and segment_ids.q.ndim == 1
      and (mask_info.block_mask is None or mask_info.block_mask.ndim == 1)
      and mask_value == base.DEFAULT_MASK_VALUE
  )
  # Static masks address the original physical windows. Leave them and
  # nonstandard layouts on their existing paths. The packed start is 12 bits.
  align_subtiles = (
      config.fwd_align_subtiles
      and can_refine
      and mask_info.active_rows is None
      and mask_info.block_mask is None
      and mask_info.partial_mask_blocks is None
      and mask_function is None
      and pack_rowsum
      and not is_mqa
      and k.shape[0] == num_q_heads
      and config.k_layout == QKVLayout.SEQ_MINOR
      and bkv in (8 * bkv_compute, 16 * bkv_compute, 32 * bkv_compute)
      and kv_seq_len // bkv_compute <= 4096
  )
  if can_refine:
    mask_info, bounds_start, bounds_end, subtile_mask = (
        _refine_mask_info_with_segments(
            mask_info,
            segment_ids,
            q_blocks=q_seq_len // bq,
            kv_blocks=kv_steps,
            bq=bq,
            bkv=bkv,
            bkv_compute=bkv_compute,
            keep_empty_rows=sinks is not None or save_residuals,
            align_subtiles=align_subtiles,
        )
    )
  else:
    bounds_start, bounds_end = mask_info_lib.find_bounds(mask_info.active_rows)
    subtile_mask = None

  if align_subtiles:
    # Start in compute units [0:12], row boundaries [12:14]. Only the
    # eight-subtile states fit in [16:32]. Wider DMAs use 1 or 2 words.
    entry = (
        to_i32(mask_info.active_cols)
        | (to_i32(bounds_start) << 12)
        | (to_i32(bounds_end) << 13)
    )
    if bkv == 8 * bkv_compute:
      entry |= subtile_mask << 16
      subtile_mask = None
    mask_info = mask_info._replace(
        active_cols=entry,
        block_mask=mask_info.block_mask if bkv == 32 * bkv_compute else None,
    )
    bounds_start = bounds_end = None

  if is_mqa:
    expected_kv_rank = 2
    num_kv_heads = 1
  else:
    expected_kv_rank = 3
    num_kv_heads = k.shape[0]

  if len(k.shape) != expected_kv_rank:
    raise ValueError(
        f"Expected {expected_kv_rank}-dim 'key' tensor for MQA. Instead got a"
        f" {len(k.shape)}-dim one."
    )

  if k.shape[-1] != head_dim_qk:
    raise ValueError(
        f"Expected 'key' head dimension to be: {head_dim_qk}. Instead got:"
        f" {k.shape[-1]}."
    )

  if not is_mqa and num_q_heads % num_kv_heads != 0:
    raise ValueError(
        f"In MHA, expected number of 'key' heads ({num_kv_heads}) to be a"
        f" multiple of the number of 'query' heads ({num_q_heads})"
    )

  if k.shape[:-1] != v.shape[:-1]:
    raise ValueError(
        f"Expected 'key' {k.shape} and 'value' {v.shape} to have the same "
        "leading dimensions."
    )

  if bkv % bkv_compute:
    raise ValueError(f"{bkv=} must be a multiple of {bkv_compute=}.")
  if bkv_compute % NUM_LANES:
    raise ValueError(f"{bkv_compute=} must be a multiple of {NUM_LANES}.")

  kv_seq_len = k.shape[-2]
  kv_steps = kv_seq_len // bkv
  q_heads_per_kv_head = num_q_heads // num_kv_heads
  dynamic_grid = mask_info.active_rows is not None
  in_kernel_cs = (
      config.use_cauchy_schwarz_softmax
      and sinks is None
      and max_logit_value is None
      and dynamic_grid
      and mask_info.block_mask is not None
      and mask_info.block_mask.ndim == 1
      and mask_info.partial_mask_blocks is None
      and config.attn_logits_soft_cap is None
  )

  if segment_ids is not None:
    assert isinstance(segment_ids.q, jax.Array)  # for pytype
    assert isinstance(segment_ids.kv, jax.Array)  # for pytype
    for name, ids, length, heads in (
        ("q", segment_ids.q, q_seq_len, num_q_heads),
        ("kv", segment_ids.kv, kv_seq_len, num_kv_heads),
    ):
      if not (
          ids.shape == (length,)
          or (ids.ndim == 2 and ids.shape[1] == length
              and ids.shape[0] > 0 and heads % ids.shape[0] == 0)
      ):
        raise ValueError(
            f"Invalid shape for {name} segment_ids: {ids.shape}. Expected "
            f"({length},) or (groups, {length}) with groups dividing {heads}."
        )
    if segment_ids.q.ndim != segment_ids.kv.ndim or (
        segment_ids.q.ndim == 2
        and segment_ids.q.shape[0] != segment_ids.kv.shape[0]
    ):
      raise ValueError("Q and KV segment IDs must use the same head groups.")
  if mask_info.block_mask is not None and mask_info.block_mask.ndim == 2:
    groups = mask_info.block_mask.shape[0]
    if not groups or num_q_heads % groups:
      raise ValueError("Block-mask groups must divide the query head count.")
  if config.max_logit_const is not None and max_logit_value is not None:
    raise ValueError(
        f"Only one of {config.max_logit_const=} and"
        f" {max_logit_value=} can be set."
    )
  if max_logit_value is not None:
    if max_logit_value.shape not in ((), (1,), (num_q_heads,)):
      raise ValueError(
          "max_logit_value should be a 0,1-dim jax.Array of shape (), (1,) or"
          f" ({num_q_heads=},) but got {jax.typeof(max_logit_value)}"
      )
    max_logit_value = jnp.broadcast_to(
        jnp.atleast_1d(max_logit_value), (num_q_heads,)
    )

  q_layout = config.q_layout
  k_layout = config.k_layout
  v_layout = config.v_layout
  out_layout = (
      QKVLayout.SEQ_MINOR if native_layout else QKVLayout.HEAD_DIM_MINOR
  )

  def unravel(f):
    def index_map(h, grid_idx, rows_ref, cols_ref, *_):
      if dynamic_grid:
        i = to_i32(rows_ref[grid_idx])
        j = to_i32(cols_ref[grid_idx])
        if align_subtiles:
          j = (j & 0xFFF) * bkv_compute
      else:
        i = grid_idx // kv_steps
        j = grid_idx % kv_steps
      return f(h, i, j)

    return index_map

  def create_kv_index_map(layout):
    def index_map(h, i, j):
      del i  # Unused.
      prefix = () if is_mqa else (_div(h, q_heads_per_kv_head),)
      return from_head_minor((*prefix, j, 0), layout)

    return index_map

  q_index_map = unravel(lambda h, i, j: from_head_minor((h, i, 0), q_layout))
  out_index_map = unravel(lambda h, i, j: from_head_minor((h, i, 0), out_layout))
  k_index_map = unravel(create_kv_index_map(k_layout))
  v_index_map = unravel(create_kv_index_map(v_layout))

  def mask_index_map(h, grid_idx, rows_ref, cols_ref, mask_next_ref=None, *_):
    del h, rows_ref, cols_ref  # Unused.
    next_m = to_i32(mask_next_ref[grid_idx])
    return next_m, 0, 0

  q_segment_ids_index_map = unravel(lambda h, i, j: (i, 0))
  kv_segment_ids_index_map = unravel(lambda h, i, j: (0, j))

  def kv_window(size):
    # Both tiled dimensions must use element indexing for shifted DMA.
    return pl.Element(size) if align_subtiles else size

  # Convert the logical shape from head-minor to sequence-minor.
  in_specs = [
      pl.BlockSpec(
          from_head_minor((None, bq, head_dim_qk), q_layout), q_index_map
      ),
      pl.BlockSpec(
          from_head_minor(
              (bkv, head_dim_qk)
              if is_mqa
              else (None, kv_window(bkv), kv_window(head_dim_qk)),
              k_layout,
          ),
          k_index_map,
      ),
      pl.BlockSpec(
          from_head_minor(
              (bkv, head_dim_v)
              if is_mqa
              else (None, kv_window(bkv), kv_window(head_dim_v)),
              v_layout
          ),
          v_index_map,
      ),
  ]
  if segment_ids is not None and segment_ids.q.ndim == 2:
    q_spec, q_segment_ids = _group_segment_spec(
        segment_ids.q, num_q_heads, bq, native_layout,
        1 if native_layout else NUM_LANES, 0, unravel,
    )
    kv_spec, kv_segment_ids = _group_segment_spec(
        segment_ids.kv, num_q_heads, bkv, True,
        1 if native_layout else NUM_SUBLANES, 1, unravel,
    )
    in_specs += [q_spec, kv_spec]
  elif segment_ids is not None:
    if native_layout:
      in_specs += [
          pl.BlockSpec((NUM_SUBLANES, bq), unravel(lambda h, i, j: (0, i))),
          pl.BlockSpec((NUM_SUBLANES, bkv), kv_segment_ids_index_map),
      ]
      q_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.q, (NUM_SUBLANES, q_seq_len), (1,)
      )
      kv_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.kv, (NUM_SUBLANES, kv_seq_len), (1,)
      )
    else:
      in_specs += [
          pl.BlockSpec((bq, NUM_LANES), q_segment_ids_index_map),
          pl.BlockSpec(
              (kv_window(NUM_SUBLANES), kv_window(bkv)),
              kv_segment_ids_index_map,
          ),
      ]
      q_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.q, (q_seq_len, NUM_LANES), (0,)
      )
      kv_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.kv, (NUM_SUBLANES, kv_seq_len), (1,)
      )
  else:
    in_specs += [None, None]
    q_segment_ids = kv_segment_ids = None

  if sinks is not None:
    assert sinks.shape == (num_q_heads,), f"{sinks.shape=} != {num_q_heads=}"
    # align sinks to sublanes to allow vmap and shard_map over the kernel
    in_specs += [
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda h, i, j, *_: (0, 0),
            memory_space=pltpu.SMEM,
        )
    ]
    sinks = jnp.broadcast_to(
        sinks.astype(jnp.float32)[None, :], (NUM_SUBLANES, num_q_heads)
    )
  else:
    in_specs += [None]

  if mask_info.partial_mask_blocks is not None:
    in_specs.append(pl.BlockSpec((None, bq, bkv), mask_index_map))
  else:
    in_specs.append(None)

  assert mask_info.partial_mask_blocks is None or mask_info.q_sequence is None

  if mask_info.q_sequence is not None:
    q_sequence = jax.lax.broadcast_in_dim(
        mask_info.q_sequence, (q_seq_len, NUM_LANES), (0,)
    )
    in_specs.append(pl.BlockSpec((bq, NUM_LANES), q_segment_ids_index_map))
  else:
    q_sequence = None
    in_specs.append(None)

  if max_logit_value is not None:
    # reshape to allow sublane selection for vmap-ping and shard_map-ping
    max_logit_value = jnp.broadcast_to(
        max_logit_value.astype(jnp.float32)[None, :],
        (NUM_SUBLANES, num_q_heads),
    )
    in_specs.append(
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda *_: (0, 0),
            memory_space=pltpu.SMEM,
        )
    )
  else:
    in_specs.append(None)

  kernel_name = get_kernel_name(
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      is_segmented=segment_ids is not None,
      phase="fwd",
  )

  k_arranged = k if k_layout == QKVLayout.HEAD_DIM_MINOR else k.mT
  cs_bound = None
  cs_k_mean = None
  cs_lse_shift = None
  if in_kernel_cs:
    cs_k_mean, k_max_norm_kv = _compute_active_kv_cs_stats_pallas(
        k_arranged=k_arranged,
        mask_info=mask_info,
        kv_seq_len=kv_seq_len,
        head_dim_qk=head_dim_qk,
        num_kv_heads=num_kv_heads,
        bkv=bkv,
        k_layout=k_layout,
        is_mqa=is_mqa,
        kernel_name=kernel_name,
        interpret=config.interpret,
    )
    if is_mqa:
      k_max_norm_q = jnp.broadcast_to(k_max_norm_kv, (num_q_heads,))
    elif num_kv_heads != num_q_heads:
      k_max_norm_q = jnp.repeat(k_max_norm_kv, q_heads_per_kv_head, axis=0)
    else:
      k_max_norm_q = k_max_norm_kv
    cs_bound = jnp.broadcast_to(
        k_max_norm_q.astype(jnp.float32)[None, :], (NUM_SUBLANES, num_q_heads)
    )
    mean_tile = (
        (NUM_SUBLANES, head_dim_qk)
        if k_layout == QKVLayout.HEAD_DIM_MINOR
        else (head_dim_qk, NUM_LANES)
    )
    in_specs += [
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda *_: (0, 0),
            memory_space=pltpu.SMEM,
        ),
        pl.BlockSpec(
            (None, *mean_tile),
            lambda h, *_: (_div(h, q_heads_per_kv_head), 0, 0),
        ),
    ]
  elif (
      config.use_cauchy_schwarz_softmax
      and sinks is None
      and max_logit_value is None
  ):
    scale = 1.0 if config.softmax_scale is None else float(config.softmax_scale)
    q_f32 = q.astype(jnp.float32)
    k_f32 = k.astype(jnp.float32)
    do_mean_center = config.attn_logits_soft_cap is None
    if do_mean_center:
      k_mean = jnp.mean(k_f32, axis=-2, keepdims=True)
      k_centered = (k_f32 - k_mean).astype(k.dtype)
      k_norm_src = k_centered.astype(jnp.float32)
    else:
      k_mean = None
      k_centered = k
      k_norm_src = k_f32

    q_max_norm = jnp.max(jnp.linalg.norm(q_f32, axis=-1), axis=-1)
    k_max_norm = jnp.max(jnp.linalg.norm(k_norm_src, axis=-1), axis=-1)
    if is_mqa:
      k_max_norm = jnp.broadcast_to(k_max_norm, (num_q_heads,))
    elif num_kv_heads != num_q_heads:
      k_max_norm = jnp.repeat(k_max_norm, q_heads_per_kv_head, axis=0)

    safety_margin = 1.005
    head_max_bound = (scale * safety_margin) * q_max_norm * k_max_norm
    eligible = head_max_bound <= config.cauchy_schwarz_max_bound

    if do_mean_center:
      if is_mqa:
        kv_use_centered = jnp.all(eligible)
        k = jnp.where(kv_use_centered, k_centered, k)
        q_use_centered = jnp.broadcast_to(kv_use_centered, (num_q_heads,))
      elif num_kv_heads != num_q_heads:
        kv_use_centered = jnp.all(
            eligible.reshape(num_kv_heads, q_heads_per_kv_head), axis=-1
        )
        k = jnp.where(kv_use_centered[:, None, None], k_centered, k)
        q_use_centered = jnp.repeat(kv_use_centered, q_heads_per_kv_head)
      else:
        k = jnp.where(eligible[:, None, None], k_centered, k)
        q_use_centered = eligible
      eligible = eligible & q_use_centered

      if save_residuals:
        if is_mqa:
          k_mean_q = jnp.broadcast_to(k_mean, (num_q_heads, head_dim_qk))
        elif num_kv_heads != num_q_heads:
          k_mean_q = jnp.repeat(k_mean[:, 0, :], q_heads_per_kv_head, axis=0)
        else:
          k_mean_q = k_mean[:, 0, :]
        shift_scale = scale * (LOG2E if config.use_base2_exp else 1.0)
        raw_shift = (
            jnp.einsum("hqd,hd->hq", q_f32, k_mean_q) * shift_scale
        ).astype(jnp.float32)
        cs_lse_shift = jnp.where(q_use_centered[:, None], raw_shift, 0.0)

    log_scale = LOG2E if config.use_base2_exp else 1.0
    cs_bound_1d = jnp.where(
        eligible, head_max_bound * log_scale, -1.0
    ).astype(jnp.float32)
    cs_bound = jnp.broadcast_to(
        cs_bound_1d[None, :], (NUM_SUBLANES, num_q_heads)
    )
    in_specs += [
        pl.BlockSpec(
            (NUM_SUBLANES, num_q_heads),
            lambda *_: (0, 0),
            memory_space=pltpu.SMEM,
        ),
        None,
    ]
    k_arranged = k if k_layout == QKVLayout.HEAD_DIM_MINOR else k.mT
  else:
    in_specs += [None, None]

  out_shapes = [
      jax.ShapeDtypeStruct(
          from_head_minor((num_q_heads, q_seq_len, head_dim_v), out_layout), q.dtype
      ),
  ]
  out_specs = [
      pl.BlockSpec(from_head_minor((None, bq, head_dim_v), out_layout), out_index_map),
  ]
  if save_residuals:
    logsumexp_index_map = unravel(
        lambda h, i, j, *_: (h, 0, i)
        if config.compact_stats_output
        else (h, i, 0)
    )
    stat_shape = (
        (num_q_heads, NUM_SUBLANES, q_seq_len)
        if config.compact_stats_output
        else (num_q_heads, q_seq_len, NUM_LANES)
    )
    stat_block = (
        (None, NUM_SUBLANES, bq)
        if config.compact_stats_output
        else (None, bq, NUM_LANES)
    )

    out_shapes += [
        # logsumexp
        jax.ShapeDtypeStruct(stat_shape, jnp.float32)
        if fuse_reciprocal
        else None,
        # l_linear
        jax.ShapeDtypeStruct(stat_shape, jnp.float32)
        if not fuse_reciprocal
        else None,
        # max_logits
        jax.ShapeDtypeStruct(stat_shape, jnp.float32)
        if save_max_logits
        else None,
    ]
    out_specs += [
        pl.BlockSpec(stat_block, logsumexp_index_map)
        if fuse_reciprocal
        else None,
        pl.BlockSpec(stat_block, logsumexp_index_map)
        if not fuse_reciprocal
        else None,
        pl.BlockSpec(stat_block, logsumexp_index_map)
        if save_max_logits
        else None,
    ]
  else:
    out_shapes += [None, None, None]
    out_specs += [None, None, None]

  metadata = {"xprof_metadata": json.dumps(dataclasses.asdict(config))}

  def _fwd_cost_estimate(
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      q_segment_ids: jax.Array | None,
      kv_segment_ids: jax.Array | None,
      partial_mask_blocks: jax.Array | None,
      out_shapes: list[jax.ShapeDtypeStruct],
      mask_sparsity: float,
  ) -> pl.CostEstimate:
    num_q_heads, q_seq_len, head_dim_qk = q.shape
    kv_seq_len, head_dim_v = v.shape[-2:]

    matmul_flops = (
        2 * q_seq_len * kv_seq_len * head_dim_qk
        + 2 * q_seq_len * kv_seq_len * head_dim_v
    )

    # This is an upper bound because `mask_sparsity` is actually the mean
    # sparsity of the non-fully masked **blocks**.
    total_flops = num_q_heads * matmul_flops * mask_sparsity

    # Count expensive exp() calls
    transcendentals = num_q_heads * q_seq_len * kv_seq_len * mask_sparsity

    inputs_ = [q, k, v, q_segment_ids, kv_segment_ids, partial_mask_blocks]
    input_bytes = sum(map(_bytes, inputs_))
    output_bytes = sum(map(_bytes, out_shapes))
    return pl.CostEstimate(
        flops=int(total_flops),
        transcendentals=int(transcendentals),
        bytes_accessed=int(input_bytes + output_bytes),
    )

  vmem_inputs = [
      q,
      k,
      v,
      q_segment_ids,
      kv_segment_ids,
      mask_info.partial_mask_blocks,
  ]
  cost_estimate = config.fwd_cost_estimate or _fwd_cost_estimate(
      *vmem_inputs, out_shapes, fwd_mask_sparsity
  )

  if dynamic_grid:
    num_active_blocks = mask_info.num_active_blocks[0]
    grid = (num_q_heads, num_active_blocks)
    is_empty_attention_block = num_active_blocks == 0
  else:
    grid = (num_q_heads, kv_steps * (q_seq_len // bq))
    is_empty_attention_block = False

  scratch_shapes = [
      pltpu.VMEM(
          (NUM_SUBLANES, bq) if native_layout else (bq, NUM_LANES),
          jnp.float32,
      ),  # m_scratch
      (
          pltpu.VMEM(
              (NUM_SUBLANES, bq) if native_layout else (bq, NUM_LANES),
              jnp.float32,
          )
          if not pack_rowsum
          else None
      ),  # l_scratch
      pltpu.VMEM(
          (head_dim_v, bq)
          if native_layout
          else (bq, NUM_LANES if pack_rowsum else head_dim_v),
          jnp.float32,
      ),  # o_scratch
  ]
  if in_kernel_cs:
    scratch_shapes += [
        pltpu.VMEM((NUM_SUBLANES, NUM_LANES), jnp.float32),  # cs_bound_scratch
    ]

  with jax.named_scope(kernel_name):
    all_out = pl.pallas_call(
        partial(
            flash_attention_kernel,
            mask_value=mask_value,
            kv_steps=kv_steps,
            bq=bq,
            bkv=bkv,
            bkv_compute=bkv_compute,
            head_dim_v=head_dim_v,
            # note: fuse_reciprocal can only be False if save_residuals is True
            # fuse_reciprocal = (config.fuse_reciprocal or not save_residuals)
            fuse_reciprocal=fuse_reciprocal,
            config=config,
            mask_function=mask_function,
            native_layout=native_layout,
            in_kernel_cs=in_kernel_cs,
            pack_rowsum=pack_rowsum,
            align_subtiles=align_subtiles,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=config.fwd_vmem_limit_bytes,
            flags={
                "XLA_TPU_FORCE_LP_LLO_SCHEDULER": (
                    config.use_experimental_scheduler
                )
            },
        ),
        out_shape=out_shapes,
        name=kernel_name,
        cost_estimate=cost_estimate,
        interpret=config.interpret,
        metadata=metadata,
    )(
        mask_info.active_rows,
        mask_info.active_cols,
        mask_info.mask_next,
        bounds_start,
        bounds_end,
        mask_info.block_mask,
        subtile_mask,
        q if q_layout == QKVLayout.HEAD_DIM_MINOR else q.mT,
        k_arranged,
        v if v_layout == QKVLayout.HEAD_DIM_MINOR else v.mT,
        q_segment_ids,
        kv_segment_ids,
        sinks,
        mask_info.partial_mask_blocks,
        q_sequence,
        max_logit_value,
        cs_bound,
        cs_k_mean,
    )
  out, logsumexp, l_linear, max_logits = all_out
  if native_layout:
    out = out.mT

  # If there is no compute to do within an attention block, then we want to
  # initialize the output and residuals to default values. Otherwise, we will
  # read uninitialized memory. This is a common case in ring attention.
  def init_if_empty(x: jax.Array, value: float) -> jax.Array:
    if not dynamic_grid:
      return x

    return jnp.where(is_empty_attention_block, value, x)

  out = init_if_empty(out, 0.0)

  empty_stat_value = -jnp.inf if use_neg_inf_mask else mask_value
  if save_residuals:
    if max_logits is not None:
      max_logits = init_if_empty(
          max_logits[:, 0, :]
          if config.compact_stats_output
          else max_logits[..., 0],
          empty_stat_value,
      )

    if fuse_reciprocal:
      assert logsumexp is not None
      logsumexp = init_if_empty(
          logsumexp[:, 0, :]
          if config.compact_stats_output
          else logsumexp[..., 0],
          empty_stat_value,
      )
    else:
      assert l_linear is not None
      log = jnp.log2 if config.use_base2_exp else jnp.log

      l = l_linear[:, 0, :] if config.compact_stats_output else l_linear[..., 0]
      if use_neg_inf_mask:
        l = init_if_empty(l, 0.0)
      logsumexp = max_logits + log(l)
      denominator = jnp.where(l == 0, 1.0, l)
      out = (out / denominator[..., None]).astype(out.dtype)

    if cs_lse_shift is not None:
      if logsumexp is not None:
        logsumexp = logsumexp + cs_lse_shift
      if max_logits is not None:
        max_logits = max_logits + cs_lse_shift
  else:
    # If we're not saving residuals, then we can't fuse the reciprocal
    # out of the kernel.
    assert fuse_reciprocal

  if config.residual_checkpoint_name is not None:
    out = ad_checkpoint.checkpoint_name(
        out, name=config.residual_checkpoint_name
    )
    if logsumexp is not None:
      logsumexp = ad_checkpoint.checkpoint_name(
          logsumexp, name=config.residual_checkpoint_name
      )
  if save_residuals:
    stats = {"logsumexp": logsumexp, "max_logits": max_logits}
    stats = jax.tree.map(jax.lax.stop_gradient, stats)
    return out, stats
  return out


@partial(
    jax.custom_vjp,
    nondiff_argnames=(
        "save_residuals",
        "mask_value",
        "is_mqa",
        "config",
        "mask_function",
        "fwd_mask_sparsity",
        "dkv_mask_sparsity",
    ),
)
def _splash_attention_custom(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    max_logit_value: jax.Array | None = None,
) -> base.SplashCustomReturnType:
  # The forward function does not use the dq and dkv MaskInfos, it just forwards
  # them to the backward function as residuals. This is a way to communicate
  # arbitrary Arrays to the backward function. Since the three MaskInfos are
  # constants there is no overhead in passing them to the backward function as
  # residuals. When sharding computation MaskInfos are partitioned so both the
  # forward and the backward kernels need to work on the relevant slice. If we
  # recomputed the backward MaskInfos in the backward function from the numpy
  # mask then we would not work with the MaskInfo slice relevant to the current
  # device.
  del dkv_mask_info

  ret = _splash_attention_forward(  # pytype: disable=wrong-arg-types
      fwd_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      config=config,
      save_residuals=save_residuals,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      max_logit_value=max_logit_value,
  )
  if save_residuals:
    out, stats = ret
    if config.use_base2_exp:  # for user, output values in natural base
      stats["logsumexp"] = stats["logsumexp"] / LOG2E
      stats["max_logits"] = stats["max_logits"] / LOG2E
    return out, stats
  else:
    return ret


def _splash_attention_fwd(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None,
    sinks: jax.Array | None,
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    max_logit_value: jax.Array | None = None,
) -> tuple[tuple[jax.Array], base.SplashResidualsType]:

  # TODO: add some higher order AD check that isn't save_residuals based.
  # if save_residuals:
  #   raise NotImplementedError("Higher-order AD not supported.")

  out, stats = _splash_attention_forward(  # pytype: disable=wrong-arg-types
      fwd_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      config=config,
      save_residuals=True,
      save_max_logits=save_residuals or not config.omit_unused_max_logits,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      max_logit_value=max_logit_value,
  )
  logsumexp = stats["logsumexp"]  # save in the config base for the bwd pass
  if config.use_base2_exp:  # for user, output values in natural base
    stats["logsumexp"] = stats["logsumexp"] / LOG2E
    if stats["max_logits"] is not None:
      stats["max_logits"] = stats["max_logits"] / LOG2E
  residuals = q, k, v, segment_ids, sinks, out, logsumexp, dkv_mask_info
  if save_residuals:
    return (out, stats), residuals
  else:
    return out, residuals


def _flash_attention_dq_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    logsumexp_ref,
    do_ref,
    di_ref,
    mask_ref,
    q_sequence_ref,
    # Outputs
    dq_scratch_ref,
    dq_ref,
    *,
    mask_value: float,
    kv_steps: int,
    bq: int,
    bkv: int,
    mask_function: MaskFunctionType | None,
    config: SplashConfig,
):
  del mask_next_ref, active_rows_ref
  float32 = jnp.float32
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  grid_idx = pl.program_id(1)
  if block_mask_ref is not None:
    kv_index = active_cols_ref[grid_idx].astype(jnp.int32)
    should_not_mask = block_mask_ref[grid_idx].astype(jnp.int32) != 1
    should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
    should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
  else:
    kv_index = grid_idx % kv_steps
    should_not_mask = False
    should_initialize = kv_index == 0
    should_write = kv_index == kv_steps - 1

  @pl.when(should_initialize)
  def init():
    dq_scratch_ref[...] = jnp.zeros_like(dq_scratch_ref)

  def body(has_partial_mask: bool = False):
    q = q_ref[...] if config.q_layout == HEAD_DIM_MINOR else q_ref[...].T
    if config.use_base2_exp and config.softmax_scale is None:
      q *= LOG2E
    # We keep k and v possibly transposed, since they are RHS of dots.
    k = k_ref[...]
    v = v_ref[...]
    logsumexp = jnp.expand_dims(logsumexp_ref[0], -1)
    do = do_ref[...]
    di = jnp.expand_dims(di_ref[0], -1)

    qk_dims = (
        NT_DIM_NUMBERS if config.k_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    qk_uncapped = lax.dot_general(q, k, qk_dims, preferred_element_type=float32)
    if config.softmax_scale is not None:
      qk_uncapped *= jnp.float32(config.softmax_scale)
      if config.use_base2_exp:
        qk_uncapped *= jnp.float32(LOG2E)

    use_neg_inf_mask = _use_neg_inf_mask(config, mask_value)
    qk = _apply_mask_and_soft_cap(
        qk_uncapped,
        mask_value,
        mask_ref,
        q_sequence_ref,
        q_segment_ids_ref,
        kv_segment_ids_ref,
        attn_logits_soft_cap=attn_logits_soft_cap,
        k_slice=pl.ds(0, bkv),
        k_offset=kv_index * bkv,
        bq=bq,
        mask_function=mask_function,
        has_partial_mask=has_partial_mask,
        use_neg_inf_mask=use_neg_inf_mask,
    )
    exp = jnp.exp2 if config.use_base2_exp else jnp.exp
    if use_neg_inf_mask:
      p = exp(jnp.where(logsumexp == -jnp.inf, -jnp.inf, qk - logsumexp))
    else:
      p = exp(qk - logsumexp)
    dp_dims = (
        NT_DIM_NUMBERS if config.v_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    dp = lax.dot_general(
        do.astype(v.dtype),
        v,
        dp_dims,
        preferred_element_type=jnp.float32,
    )
    ds = (dp - di) * p
    if attn_logits_soft_cap is not None:
      normalized = qk_uncapped / attn_logits_soft_cap
      d = jnp.tanh(normalized)
      ds = ds * (1 - d * d)
    if config.softmax_scale is not None:
      ds *= jnp.float32(config.softmax_scale)

    dq_dims = (
        NN_DIM_NUMBERS if config.k_layout == HEAD_DIM_MINOR else NT_DIM_NUMBERS
    )
    dq_scratch_ref[...] += lax.dot_general(
        ds.astype(k.dtype),
        k,
        dq_dims,
        preferred_element_type=jnp.float32,
    )

  @pl.when(should_not_mask)
  def _():
    body()

  @pl.when(jnp.logical_not(should_not_mask))
  def _():
    body(has_partial_mask=True)

  @pl.when(should_write)
  def end():
    dq_ref[...] = dq_scratch_ref[...].astype(dq_ref.dtype)


def _mxu_pair(left, right, *, transpose=False):
  """Accumulate two BF16 products in independent FP32 MRBs until K is done."""
  rows, k = left[0].shape
  accs = [pltpu.ACC(u)((rows, 256), jnp.float32) for u in (0, 1)]

  def compute(*refs):
    for start in range(0, k, 256):
      stage = (start // 256) % 2
      for unit, rhs in enumerate(right):
        tile = rhs[:, start:start + 256] if transpose else rhs[start:start + 256]
        pltpu.matmul_push_rhs(
            tile, staging_register=stage, mxu_index=unit, transpose=transpose
        )
      for ref, lhs in zip(refs, left):
        pltpu.matmul_acc_lhs(
            ref, lhs[:, start:start + 256], load_staged_rhs=stage
        )
    return tuple(pltpu.matmul_pop(ref) for ref in refs)

  return pl.run_scoped(compute, *accs)


def _paired_dkv(p, ds, do, q):
  """Give dV to MXU0 and dK to MXU1, avoiding duplicate transposed pushes."""
  right = [jnp.pad(x, ((0, 256 - x.shape[0]), (0, 0))) for x in (do, q)]
  chunks = [
      _mxu_pair((p[i:i + 1024], ds[i:i + 1024]), right, transpose=True)
      for i in range(0, p.shape[0], 1024)
  ]
  dv, dk = zip(*chunks)
  return (
      jnp.concatenate(dv)[:, :do.shape[0]],
      jnp.concatenate(dk)[:, :q.shape[0]],
  )


def _explicit_dot(lhs, rhs, dims, mode):
  """v7x native-layout backward. Each reduction drains its MRBs only once."""
  if dims == TN_DIM_NUMBERS:
    lhs = lhs.T
  narrow = dims == NT_DIM_NUMBERS
  m, k = lhs.shape
  n = rhs.shape[0] if narrow else rhs.shape[1]
  rows = pl.cdiv(m, 16) * 16
  pad = -k % 256
  lhs = jnp.pad(lhs, ((0, rows - m), (0, pad)))
  block = _MXU_ROWS[mode]
  if narrow:
    rhs = jnp.pad(rhs, ((0, 256 - n), (0, pad)))
    # dK/dV have only D output columns. Share the RHS and split M.
    parts = []
    for i in range(0, rows, 2 * block):
      left = jnp.split(lhs[i:i + 2 * block], 2, axis=0)
      pair = _mxu_pair(left, (rhs, rhs), transpose=True)
      parts.append(jnp.concatenate(pair, axis=0)[:, :n])
  else:
    rhs = jnp.pad(rhs, ((0, pad), (0, 0)))
    if (
        mode in ("reuse", "pair") and dims == NN_DIM_NUMBERS
        and rows > block and rows % block == 0
    ):
      # K is the padded head dimension. Keep each Q/dO panel resident
      # across KV row blocks and drain each pair of ACCs before reuse.
      def project(col, *refs):
        for unit in (0, 1):
          start = col + 256 * unit
          pltpu.matmul_push_rhs(
              rhs[:, start:start + 256], staging_register=0, mxu_index=unit
          )
        panels = []
        for i in range(0, rows, block):
          for ref in refs:
            pltpu.matmul_acc_lhs(
                ref, lhs[i:i + block], load_staged_rhs=0 if i == 0 else None
            )
          panels.append(jnp.concatenate([pltpu.matmul_pop(r) for r in refs], 1))
        return jnp.concatenate(panels, axis=0)

      accs = [pltpu.ACC(u)((block, 256), jnp.float32) for u in (0, 1)]
      return jnp.concatenate([
          pl.run_scoped(partial(project, j), *accs) for j in range(0, n, 512)
      ], axis=1)
    parts = []
    for i in range(0, rows, block):
      # QK, dP and transposed dQ have Q output columns. Split N.
      x = lhs[i:i + block]
      panels = []
      for j in range(0, n, 512):
        right = (rhs[:, j:j + 256], rhs[:, j + 256:j + 512])
        panels.extend(_mxu_pair((x, x), right))
      parts.append(jnp.concatenate(panels, axis=1))
  return jnp.concatenate(parts, axis=0)[:m]


def _flash_attention_dkv_kernel(
    # Prefetched inputs
    active_rows_ref,
    active_cols_ref,
    mask_next_ref,
    bounds_start_ref,
    bounds_end_ref,
    block_mask_ref,
    # Inputs
    q_ref,
    k_ref,
    v_ref,
    q_segment_ids_ref,
    kv_segment_ids_ref,
    logsumexp_ref,
    do_ref,
    di_ref,
    mask_ref,
    q_sequence_ref,
    # aliases
    dq_alias,
    dk_alias,
    dv_alias,
    # Outputs
    dq_ref,
    dk_ref,
    dv_ref,
    # Scratch
    dq_scratch_ref,
    dk_scratch_ref,
    dv_scratch_ref,
    *,
    mask_value: float,
    q_steps: int,
    bq: int,
    bkv_compute: int,
    bkv: int,
    mask_function: MaskFunctionType | None,
    q_heads_per_kv_head: int,
    config: SplashConfig,
    native_layout: bool = False,
    packed_schedule: bool = False,
    final_scale: bool = False,
    q_group_size: int = 1,
):
  del mask_next_ref, active_cols_ref
  HEAD_DIM_MINOR = QKVLayout.HEAD_DIM_MINOR
  attn_logits_soft_cap = config.attn_logits_soft_cap
  if attn_logits_soft_cap is not None and config.use_base2_exp:
    attn_logits_soft_cap *= LOG2E

  if active_rows_ref is not None:
    grid_idx = pl.program_id(1)
    q_head = pl.program_id(0)
    if packed_schedule:
      entry = active_rows_ref[grid_idx]
      kv_index = entry & 0xfff
      should_initialize = (entry & (1 << 22)) != 0
      should_write = (entry & (1 << 23)) != 0
    else:
      kv_index = active_rows_ref[grid_idx].astype(jnp.int32)
      should_initialize = bounds_start_ref[grid_idx].astype(jnp.bool_)
      should_write = bounds_end_ref[grid_idx].astype(jnp.bool_)
  else:
    kv_index, q_head, q_index = (
        pl.program_id(0),
        pl.program_id(1),
        pl.program_id(2),
    )
    grid_idx = (kv_index * q_steps) + q_index
    should_initialize = q_index == 0
    should_write = True if q_steps <= 2 else q_index == q_steps - 1
    if q_heads_per_kv_head > 1:
      q_head_index_per_kv_head = lax.rem(q_head, q_heads_per_kv_head)
      should_initialize = jnp.logical_and(
          should_initialize, q_head_index_per_kv_head == 0
      )
      should_write = jnp.logical_and(
          should_write, q_head_index_per_kv_head == q_heads_per_kv_head - 1
      )

  grouped = q_group_size > 1
  skip_subtiles = jnp.int32(0)
  if grouped:
    # One byte of live KV bits per Q block, including zero for inactive Qs.
    group_bits = block_mask_ref[grid_idx]
    should_not_mask = False
    should_run = True
  elif packed_schedule or block_mask_ref is not None:
    if packed_schedule:
      kind = (entry >> 24) & 255
    else:
      head_axis = 0 if active_rows_ref is not None else 1
      kind = _block_mask_value(
          block_mask_ref, grid_idx, q_head, pl.num_programs(head_axis)
      )
    if packed_schedule:
      # Each bit of the high byte skips one subtile. All set means no-op.
      skip_subtiles = kind
      kind = jnp.where(kind == 255, 0, 1)
    elif config.bwd_skip_disjoint_subtiles:
      skip_subtiles = (kind & 0xFF) >> 2
      kind &= 3
    should_not_mask = kind != 1
    should_run = kind != 0
  else:
    should_not_mask = False
    should_run = True

  # TODO: Update docstring explaining the accumulation logic

  # Consider this situation:
  # Q_heads:   0, 1, 2, 3, 4, 5, 6, 7
  # KV_heads:  0,    1,    2,    3
  # The gradient scratch buffers should be initialized for Q_heads 0, 2, 4, 6
  # (first Q_heads to 'see' a new KV_head).
  # The gradient output buffers should be written for Q_heads 1, 3, 5, 7 (last
  # Q_heads to 'see' the current KV_head).

  @pl.when(should_initialize)
  def init():
    dk_scratch_ref[...] = jnp.zeros_like(dk_scratch_ref)
    dv_scratch_ref[...] = jnp.zeros_like(dv_scratch_ref)

  scale_each_dot = (
      config.softmax_scale is not None
      and config.bwd_scale_after_dot
      and not final_scale
  )
  mxu_mode = config.explicit_mxu_mode
  defer = native_layout and config.bwd_defer_transpose
  resident_logsumexp = resident_di = None
  if native_layout and not grouped:
    resident_logsumexp = logsumexp_ref[:1, :]
    resident_di = di_ref[:1, :]

  def body(i, _, has_partial_mask=False, *, width=1, q_part=0):
    slice_k = pl.ds(i * bkv_compute, width * bkv_compute)
    qs = pl.ds(q_part * bq, bq)
    q = q_ref[:, qs] if grouped else q_ref[...]
    if config.use_base2_exp and config.softmax_scale is None:
      scaled_q = q * LOG2E
    else:
      scaled_q = q

    def _load_kv(ref, layout):
      if layout == HEAD_DIM_MINOR:
        return ref[slice_k, :]
      return ref[:, slice_k].T

    k = _load_kv(k_ref, config.k_layout)
    v = _load_kv(v_ref, config.v_layout)
    if grouped:
      logsumexp = logsumexp_ref[:1, qs]
      do = do_ref[:, qs]
      di = di_ref[:1, qs]
    else:
      logsumexp = resident_logsumexp if native_layout else logsumexp_ref[:1, :]
      do = do_ref[...]
      di = resident_di if native_layout else di_ref[:1, :]
    if native_layout:
      dp_dims = NN_DIM_NUMBERS
    else:
      dp_dims = NT_DIM_NUMBERS

    # Mosaic rejects a mix of high-level and explicit MXU operations in
    # one program. Route all five backward products through the same path.
    def dot(lhs, rhs, dims):
      if mxu_mode is not None:
        return _explicit_dot(lhs, rhs, dims, mxu_mode)
      return lax.dot_general(lhs, rhs, dims, preferred_element_type=jnp.float32)

    qk_dims = (
        NT_DIM_NUMBERS if config.q_layout == HEAD_DIM_MINOR else NN_DIM_NUMBERS
    )
    qk_uncapped = dot(k, scaled_q, qk_dims)
    if packed_schedule and native_layout and config.bwd_fold_scale:
      q_ids = q_segment_ids_ref[:1, qs] if grouped else q_segment_ids_ref[:1, :]
      k_ids = kv_segment_ids_ref[:1, slice_k].T
      # Masked pairs and empty rows must always contribute zero probability,
      # even if an extreme finite LSE is supplied directly. Select before
      # subtracting LSE to avoid a second per-score predicate on the grouped
      # path.
      live = logsumexp != -jnp.inf
      scaled = qk_uncapped * jnp.float32(config.softmax_scale * LOG2E)
      if grouped:
        scores = jnp.where(q_ids == k_ids, scaled, -jnp.inf)
        p = jnp.exp2(scores - jnp.where(live, logsumexp, jnp.inf))
      else:
        shifted = scaled - logsumexp
        p = jnp.exp2(jnp.where((q_ids == k_ids) & live, shifted, -jnp.inf))
    else:
      if config.softmax_scale is not None:
        if config.use_base2_exp and config.combine_log2_scale:
          qk_uncapped *= jnp.float32(config.softmax_scale * LOG2E)
        else:
          qk_uncapped *= jnp.float32(config.softmax_scale)
          if config.use_base2_exp:
            qk_uncapped *= jnp.float32(LOG2E)
      qk = _apply_mask_and_soft_cap(
          qk_uncapped,
          mask_value,
          mask_ref,
          q_sequence_ref,
          q_segment_ids_ref
          if (not config.segment_mask_on_partial_only or has_partial_mask)
          else None,
          kv_segment_ids_ref
          if (not config.segment_mask_on_partial_only or has_partial_mask)
          else None,
          attn_logits_soft_cap=attn_logits_soft_cap,
          k_slice=slice_k,
          k_offset=kv_index * bkv + i * bkv_compute,
          bq=bq,
          k_in_lanes=False,
          mask_function=mask_function,
          has_partial_mask=has_partial_mask,
          kv_segment_ids_seq_minor=native_layout,
          use_neg_inf_mask=_use_neg_inf_mask(config, mask_value),
      )
      exp = jnp.exp2 if config.use_base2_exp else jnp.exp
      # A backward tile can mix empty and nonempty forward rows. Empty rows
      # have logsumexp=-inf and must contribute zero probability and gradients.
      p = exp(jnp.where(logsumexp == -jnp.inf, -jnp.inf, qk - logsumexp))
    p_bf16 = p.astype(do.dtype)

    def update_dv(dv):
      scratch_ref = dv_scratch_ref
      if native_layout and not defer:
        dv = dv.astype(dv_scratch_ref.dtype) + scratch_ref[:, slice_k].T
        scratch_ref[:, slice_k] = dv.T
      else:
        dv = dv.astype(dv_scratch_ref.dtype) + scratch_ref[slice_k, :]
        scratch_ref[slice_k, :] = dv

    if mxu_mode != "pair":
      dv_dims = NT_DIM_NUMBERS if native_layout else NN_DIM_NUMBERS
      update_dv(dot(p_bf16, do, dv_dims))

    dp = dot(v, do, dp_dims)
    ds = (dp - di) * p
    if attn_logits_soft_cap is not None:
      normalized = qk_uncapped / attn_logits_soft_cap
      d = jnp.tanh(normalized)
      ds = ds * (1 - d * d)
    if config.softmax_scale is not None and not config.bwd_scale_after_dot:
      ds *= jnp.float32(config.softmax_scale)

    def compute_dk():
      dk_dims = (
          NN_DIM_NUMBERS
          if config.q_layout == HEAD_DIM_MINOR
          else NT_DIM_NUMBERS
      )
      if mxu_mode == "pair":
        dv, dk = _paired_dkv(p_bf16, ds.astype(do.dtype), do, q)
        update_dv(dv)
      else:
        dk = dot(ds.astype(do.dtype), q, dk_dims)
      if scale_each_dot:
        dk *= jnp.float32(config.softmax_scale)
      scratch_ref = dk_scratch_ref
      if native_layout and not defer:
        dk = dk.astype(dk_scratch_ref.dtype) + scratch_ref[:, slice_k].T
        scratch_ref[:, slice_k] = dk.T
      else:
        dk = dk.astype(dk_scratch_ref.dtype) + scratch_ref[slice_k, :]
        scratch_ref[slice_k, :] = dk

    if not config.bwd_dq_first:
      compute_dk()
    if dq_scratch_ref is not None or dq_ref is not None:
      if native_layout:
        dq_transposed = dot(k, ds.astype(k.dtype), TN_DIM_NUMBERS)
        # Sequence-minor scratch cancels this logical-output transpose.
        dq = dq_transposed.T
      else:
        dq = lax.dot_general(
            ds.astype(k.dtype).T
            if config.bwd_cast_before_transpose
            else ds.T.astype(k.dtype),
            k,
            NN_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )
      if scale_each_dot:
        dq *= jnp.float32(config.softmax_scale)
      if grouped:
        # dQ is a sequence-minor FP32 output tile, seeded from the alias
        # below. Never overwrite a neighbour which belongs to the same DMA.
        dq_ref[:, qs] += dq.T
      elif dq_scratch_ref is not None:
        # Compute block size != memory block size
        scratch_update = dq.T if native_layout else dq
        dq_scratch_ref[...] += scratch_update
      else:
        if dq_alias is not None:
          dq_ref[...] = dq_alias[...] + dq.astype(dq_ref.dtype)
        else:
          dq_ref[...] = dq.astype(dq_ref.dtype)

    if config.bwd_dq_first:
      compute_dk()

  if dq_scratch_ref is not None:
    dq_scratch_ref[...] = jnp.zeros_like(dq_scratch_ref)
  elif dq_alias is not None:
    dq_ref[...] = dq_alias[...]
  else:
    dq_ref[...] = jnp.zeros_like(dq_ref)

  k_seq_axis = 0 if config.k_layout is HEAD_DIM_MINOR else 1
  num_iters = k_ref.shape[k_seq_axis] // bkv_compute

  def run_inner_loop(has_partial_mask):
    compute = partial(body, has_partial_mask=has_partial_mask)
    if (
        config.bwd_skip_disjoint_subtiles
        and has_partial_mask
        and 1 < num_iters <= (8 if packed_schedule else 6)
        and mask_ref is None
        and mask_function is None
        and mask_value == base.DEFAULT_MASK_VALUE
    ):
      if packed_schedule:
        # The schedule already checked LSE across every head and vmap lane.
        zero_probability = True
      else:
        lse = logsumexp_ref[:1, :]
        zero_probability = jnp.all((lse == -jnp.inf) | (lse >= mask_value / 2))

      if packed_schedule and native_layout and config.bwd_coalesce_subtiles:
        # Consume the same skip bits as masked_subtile. The rolled loop keeps
        # one copy of each dot shape in IMEM, regardless of the KV block size.
        def step(bits):
          # v7x has scalar CLZ. Find the lowest live bit so gaps cost no
          # loop iterations and dQ is still accumulated in ascending order.
          pos = 31 - lax.clz(bits & -bits)
          q_part, i = (pos >> 3, pos & 7) if grouped else (0, pos)
          flags = bits >> pos
          # Even contiguous set bits cannot form a dot across two queries.
          if num_iters >= 4:
            four = (flags & 15) == 15
            if grouped:
              four &= i <= 4

            @pl.when(four)
            def _():
              compute(i, None, width=4, q_part=q_part)
          else:
            four = jnp.bool_(False)
          two = ~four & ((flags & 3) == 3)
          if grouped:
            two &= i <= 6

          @pl.when(two)
          def _():
            compute(i, None, width=2, q_part=q_part)

          @pl.when(~(four | two))
          def _():
            compute(i, None, q_part=q_part)

          consumed = jnp.where(four, 15, jnp.where(two, 3, 1))
          return bits & ~(consumed << pos)

        live = group_bits if grouped else ~skip_subtiles & ((1 << num_iters) - 1)
        lax.while_loop(lambda bits: bits != 0, step, live)
        return

      def masked_subtile(i, unused):
        disjoint = ((skip_subtiles >> i) & 1) != 0

        @pl.when(_not(disjoint & zero_probability))
        def run():
          compute(i, unused)

      loop = masked_subtile
    else:
      loop = compute
    lax.fori_loop(0, num_iters, loop, None, unroll=config.bwd_kv_unroll)

  # Internally packed tiles are either partial or empty.
  if not packed_schedule:

    @pl.when(jnp.logical_and(should_not_mask, should_run))
    def _():
      run_inner_loop(False)

  @pl.when(jnp.logical_and(_not(should_not_mask), should_run))
  def _():
    run_inner_loop(True)

  if dq_scratch_ref is not None:
    if dq_alias is not None:
      dq_ref[...] = dq_alias[...] + dq_scratch_ref[...].astype(dq_ref.dtype)
    else:
      dq_ref[...] = dq_scratch_ref[...].astype(dq_ref.dtype)

  if dk_alias is None or q_heads_per_kv_head == 1:
    # With zero-filled MHA aliases only the visited rows need a store.

    @pl.when(should_write)
    def _():
      dk_out = dk_scratch_ref[...]
      if final_scale:
        dk_out *= jnp.float32(config.softmax_scale)
      dk_out = dk_out.astype(dk_ref.dtype)
      dv_out = dv_scratch_ref[...].astype(dv_ref.dtype)
      dk_ref[...] = dk_out.T if defer else dk_out
      dv_ref[...] = dv_out.T if defer else dv_out

  else:
    q_head = pl.program_id(0)
    first_q_head_in_kv_group = lax.rem(q_head, q_heads_per_kv_head) == 0

    @pl.when(jnp.logical_and(should_write, first_q_head_in_kv_group))
    def _():
      dk_ref[...] = dk_scratch_ref[...].astype(dk_ref.dtype)
      dv_ref[...] = dv_scratch_ref[...].astype(dv_ref.dtype)

    @pl.when(jnp.logical_and(should_write, _not(first_q_head_in_kv_group)))
    def _():
      dk_ref[...] = dk_alias[...] + dk_scratch_ref[...].astype(dk_ref.dtype)
      dv_ref[...] = dv_alias[...] + dv_scratch_ref[...].astype(dv_ref.dtype)


def _can_pack_dkv(nq, nk):
  # A compact dKV grid entry is one int32:
  #   bits [0:12]   KV block index (up to 4096 blocks)
  #   bits [12:14]  dQ slot within the retained-row rotation
  #   bits [14:22]  Q block index (up to 256 blocks)
  #   bits [22:24]  initialize/write flags for this KV row
  #   bits [24:32]  eight skip flags (grouped live bits use a separate word)
  # Counts are inclusive at the limit because indices start at zero.
  return nk <= 4096 and nq <= 256


def _segment_dkv_schedule(
    mask_info: MaskInfo,
    segment_ids: base.SegmentIds,
    logsumexp: jax.Array,
    *,
    bq: int,
    bkv: int,
    bkv_compute: int,
    skip_subtiles: bool,
    compact_rows: bool = False,
    q_group_size: int = 1,
) -> MaskInfo:
  """Build a KV-major schedule for full attention with shared segment IDs.

  By default a zero-kind program clears each empty KV row. With compact
  rows the caller aliases zero-filled dK/dV. Encode the dense rank of each
  retained row modulo three alongside its Q index, so two visits to a dQ
  slot are still separated by at least three programs after compression.
  The low two bits encode the block kind. The next six are disjoint flags.
  A temporary int16 holds up to eight flags for packable compact grids.
  Grouped programs instead store live bits in a separate int32, one byte
  per Q block. The column index then addresses a group of adjacent blocks.
  """
  nq = segment_ids.q.size // bq
  nk = segment_ids.kv.size // bkv
  n = bkv // bkv_compute
  encode = skip_subtiles and 1 < n <= (
      8 if compact_rows and _can_pack_dkv(nq, nk) else 6
  )
  steps = n if encode else 1
  if compact_rows:
    # Per-sign ranges avoid building a bitmap for every KV token. Holes in
    # the ranges can only add tiles. The kernel still checks IDs exactly.
    def ranges(ids, blocks):
      ids = ids.reshape(blocks, -1)
      limits = jnp.iinfo(ids.dtype)
      return (
          jnp.min(jnp.where(ids > 0, ids, limits.max), axis=1),
          jnp.max(ids, axis=1),
          jnp.min(ids, axis=1),
          jnp.max(jnp.where(ids < 0, ids, limits.min), axis=1),
          jnp.any(ids == 0, axis=1),
      )

    qlo, qhi, qneg_lo, qneg_hi, qzero = ranges(segment_ids.q, nq)
    klo, khi, kneg_lo, kneg_hi, kzero = ranges(segment_ids.kv, nk * steps)
    overlap = _unvmap_any_p.bind(
        ((qlo[:, None] <= khi) & (klo <= qhi[:, None]))
        | ((qneg_lo[:, None] <= kneg_hi) & (kneg_lo <= qneg_hi[:, None]))
        | (qzero[:, None] & kzero)
    )
  else:
    overlap = _segment_block_overlap(
        segment_ids,
        q_blocks=nq,
        kv_blocks=nk * steps,
        bq=bq,
        bkv=bkv // steps,
    )
  overlap = overlap.reshape(nq, nk, steps)
  # Apply the same probability guard as the in-kernel skip. An unsafe row
  # in any head or vmap lane must retain every KV tile and exact masking.
  safe = (logsumexp == -jnp.inf) | (logsumexp >= base.DEFAULT_MASK_VALUE / 2)
  safe = _unvmap_all_p.bind(jnp.all(safe.reshape(-1, nq, bq), axis=(0, 2)))
  overlap = overlap | ~safe[:, None, None]
  active = jnp.any(overlap, axis=2).T
  kind = active.astype(jnp.int32)
  if q_group_size > 1:
    assert encode and compact_rows and nq % q_group_size == 0
    nq //= q_group_size
    # The reduction never combines masks of different queries. In particular
    # bit 31 can be set, so test activity with != 0 rather than > 0.
    bits = 1 << jnp.arange(n, dtype=jnp.int32)
    live = jnp.sum(jnp.where(overlap, bits, 0), axis=2).T
    shifts = 8 * jnp.arange(q_group_size, dtype=jnp.int32)
    kind = jnp.sum(live.reshape(nk, nq, q_group_size) << shifts, axis=2)
    active = kind != 0
  elif encode:
    bits = 1 << (2 + jnp.arange(n, dtype=jnp.int32))
    skip = jnp.sum(jnp.where(overlap, 0, bits), axis=2).T
    kind = jnp.where(active, kind | skip, 0)

  # Keep the original KV-major order. Invalid slots sort after every tile
  # and carry a distinct row sentinel for find_bounds on the last live row.
  if compact_rows:
    keep = active
    # Keep a single noop for an entirely empty grid.
    keep = keep.at[0, 0].set(keep[0, 0] | ~jnp.any(keep))
  else:
    keep = active.at[:, 0].set(active[:, 0] | ~jnp.any(active, axis=1))
  idx = jnp.arange(nk * nq, dtype=jnp.int32)
  order, kind = lax.sort_key_val(
      jnp.where(keep.ravel(), idx, nk * nq), kind.ravel(), is_stable=False
  )
  rows, cols = jnp.divmod(order, nq)
  if compact_rows:
    first = (rows != jnp.roll(rows, 1)).at[0].set(True)
    slot = (jnp.cumsum(first, dtype=jnp.int32) - 1) % 3
    cols = cols * 4 + slot

  def indices(x, size):
    return x.astype(jnp.int16 if size <= np.iinfo(np.int16).max else jnp.int32)

  return mask_info._replace(
      active_rows=indices(jnp.where(rows < nk, rows, -1), nk),
      active_cols=indices(cols, 4 * nq if compact_rows else nq),
      block_mask=(
          kind if q_group_size > 1
          else kind.astype(jnp.int16 if encode and n > 6 else jnp.int8)
      ),
      num_active_blocks=jnp.sum(keep, dtype=jnp.int32).reshape(1),
  )


def _splash_attention_bwd_dkv(
    q,
    k,
    v,
    segment_ids,
    logsumexp,
    do,
    di,
    *,
    bq: int,
    bkv: int,
    bkv_compute: int,
    is_mqa: bool,
    mask_info: MaskInfo,
    mask_value: float,
    mask_function: MaskFunctionType | None,
    config: SplashConfig,
    dkv_mask_sparsity: float,
    fp32_partials: bool = False,
):
  num_q_heads, q_seq_len, head_dim_qk = q.shape
  kv_seq_len, head_dim_v = v.shape[-2:]
  num_kv_heads = 1 if is_mqa else k.shape[0]
  if bq > q_seq_len:
    raise ValueError(f"{bq=} should not be greater than {q_seq_len=}")
  if bkv > kv_seq_len:
    raise ValueError(f"{bkv=} should not be greater than {kv_seq_len=}")
  if bkv_compute > bkv:
    raise ValueError(f"{bkv_compute=} should not be greater than {bkv=}")
  if bkv % bkv_compute:
    raise ValueError(f"{bkv=} should be a multiple of {bkv_compute=}")

  if not is_mqa and num_q_heads % num_kv_heads != 0:
    raise ValueError(
        f"In MHA, expected number of 'key' heads ({num_kv_heads}) to be a"
        f" multiple of the number of 'query' heads ({num_q_heads})"
    )

  if k.shape[:-1] != v.shape[:-1]:
    raise ValueError(
        f"Expected 'key' {k.shape} and 'value' {v.shape} to have the same "
        "leading dimensions."
    )

  kv_steps = kv_seq_len // bkv
  q_steps = q_seq_len // bq
  q_heads_per_kv_head = num_q_heads // num_kv_heads
  segment_schedule = (
      config.bwd_segment_schedule
      and not is_mqa
      and num_q_heads == num_kv_heads
      and segment_ids is not None
      and segment_ids.q.ndim == segment_ids.kv.ndim == 1
      and mask_info.active_rows is None
      and mask_info.block_mask is None
      and mask_info.partial_mask_blocks is None
      and mask_function is None
      and mask_value == base.DEFAULT_MASK_VALUE
      and q_seq_len % bq == 0
      and kv_seq_len % bkv == 0
  )
  native_layout = (
      _use_native_layout(
          config,
          q,
          k,
          v,
          segment_ids,
          mask_info,
          mask_function,
          is_mqa=is_mqa,
          segmented_backward=segment_schedule,
      )
      and (bkv > bkv_compute or segment_schedule)
      and do.dtype == q.dtype
  )
  if config.enable_explicit_mxu and (
      not native_layout or config.interpret
      or bq % 512 or bkv_compute % 256 or max(head_dim_qk, head_dim_v) > 256
  ):
    raise ValueError(
        "Explicit MXU requires native BF16 on TPU, block_q_dkv % 512 == 0, "
        "block_kv_dkv_compute % 256 == 0 and head dimensions <= 256"
    )
  compact_rows = segment_schedule and config.bwd_compact_rows
  packed_schedule = compact_rows and _can_pack_dkv(q_steps, kv_steps)
  q_group_size = 1
  if (
      packed_schedule and native_layout and config.bwd_fold_scale
      and config.bwd_coalesce_subtiles and config.bwd_skip_disjoint_subtiles
      and 1 < bkv // bkv_compute <= 8
      and q_steps % config.bwd_q_group_size == 0
  ):
    q_group_size = config.bwd_q_group_size
  sort_segments = segment_schedule and config.bwd_sort_segments
  if sort_segments:
    # FullMask is invariant to separate Q/KV permutations. Di and LSE are
    # per query. Keep the saved residuals in their original order for sinks.
    qi = jnp.argsort(segment_ids.q)
    ki = jnp.argsort(segment_ids.kv)
    q, do = q[:, qi], do[:, qi]
    logsumexp, di = logsumexp[:, qi], di[:, qi]
    k, v = k[:, ki], v[:, ki]
    segment_ids = SegmentIds(segment_ids.q[qi], segment_ids.kv[ki])
  if segment_schedule:
    mask_info = _segment_dkv_schedule(
        mask_info,
        segment_ids,
        logsumexp,
        bq=bq,
        bkv=bkv,
        bkv_compute=bkv_compute,
        skip_subtiles=config.bwd_skip_disjoint_subtiles,
        compact_rows=compact_rows,
        q_group_size=q_group_size,
    )
  dynamic_grid = mask_info.active_rows is not None
  bounds_start, bounds_end = mask_info_lib.find_bounds(mask_info.active_rows)
  # One scalar load per grid entry for the common long-sequence geometries.
  # Pack KV[0:12], Q + slot[12:22], start/end[22:24], mask[24:32].
  if packed_schedule:
    if q_group_size > 1:
      mask_bits = 0  # The separate block_mask contains all live bits.
    else:
      kinds = to_i32(mask_info.block_mask)
      # Strip the two kind bits and undo sign extension before packing.
      bits = 0x3FF if mask_info.block_mask.dtype == jnp.int16 else 0xFF
      skip = (kinds & bits) >> 2
      mask_bits = jnp.where(kinds == 0, 255, skip)
    entry = (
        (to_i32(mask_info.active_rows) & 0xFFF)
        | (to_i32(mask_info.active_cols) << 12)
        | (bounds_start << 22)
        | (bounds_end << 23)
        | (mask_bits << 24)
    )
    mask_info = mask_info._replace(
        active_rows=entry, active_cols=None,
        block_mask=mask_info.block_mask if q_group_size > 1 else None,
    )
    bounds_start = bounds_end = None
  if dynamic_grid:

    def unravel(f):
      def index_map(h, grid_idx, rows_ref, cols_ref, *_):
        if packed_schedule:
          entry = rows_ref[grid_idx]
          return f(h, (entry >> 14) & 255, entry & 0xfff)
        j = to_i32(rows_ref[grid_idx])
        i = to_i32(cols_ref[grid_idx])
        return f(h, i >> 2 if compact_rows else i, j)

      return index_map

    grid_size = mask_info.num_active_blocks[0]
    grid = (num_q_heads, grid_size)

    def mask_index_map(h, grid_idx, rows_ref, cols_ref, mask_next_ref=None, *_):
      del h, rows_ref, cols_ref  # Unused.
      next_m = to_i32(mask_next_ref[grid_idx])
      return next_m, 0, 0

  else:
    unravel = lambda f: lambda j, h, i, *_: f(h, i, j)
    grid = (kv_steps, num_q_heads, q_steps)

    def mask_index_map(j, h, i, rows_ref, cols_ref, mask_next_ref=None, *_):
      del h, rows_ref, cols_ref  # Unused.
      grid_idx = j * q_steps + i
      next_m = to_i32(mask_next_ref[grid_idx])
      return next_m, 0, 0

  q_index_map = unravel(
      lambda h, i, j: from_head_minor((h, i, 0), config.q_layout)
  )
  o_index_map = unravel(lambda h, i, j: (h, i, 0))

  def create_kv_index_map(layout):
    def index_map(h, i, j, *_):
      del i  # Unused.
      prefix = () if is_mqa else (_div(h, q_heads_per_kv_head),)
      return from_head_minor((*prefix, j, 0), layout)

    return index_map

  k_index_map = unravel(create_kv_index_map(config.k_layout))
  v_index_map = unravel(create_kv_index_map(config.v_layout))

  # Group only the transfer window, not the dot or the pruning granularity.
  q_window = bq * q_group_size
  q_spec = pl.BlockSpec(
      from_head_minor((None, q_window, head_dim_qk), config.q_layout), q_index_map
  )

  o_spec = pl.BlockSpec((None, q_window, head_dim_v), o_index_map)
  k_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_qk) if is_mqa else (None, bkv, head_dim_qk),
          config.k_layout,
      ),
      k_index_map,
  )

  v_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_v) if is_mqa else (None, bkv, head_dim_v),
          config.v_layout,
      ),
      v_index_map,
  )

  def create_dkv_index_map(h, i, j, *_):
    del i  # Unused.
    prefix = () if is_mqa else (_div(h, q_heads_per_kv_head),)
    layout = (
        QKVLayout.SEQ_MINOR
        if native_layout
        else QKVLayout.HEAD_DIM_MINOR
    )
    return from_head_minor((*prefix, j, 0), layout)

  dkv_index_map = unravel(create_dkv_index_map)

  dk_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_qk)
          if is_mqa
          else (None, bkv, head_dim_qk),
          QKVLayout.SEQ_MINOR
          if native_layout
          else QKVLayout.HEAD_DIM_MINOR,
      ),
      dkv_index_map,
  )

  dv_spec = pl.BlockSpec(
      from_head_minor(
          (bkv, head_dim_v)
          if is_mqa
          else (None, bkv, head_dim_v),
          QKVLayout.SEQ_MINOR
          if native_layout
          else QKVLayout.HEAD_DIM_MINOR,
      ),
      dkv_index_map,
  )
  mask_spec = pl.BlockSpec((None, bkv, q_window), mask_index_map)

  q_segment_ids_index_map = unravel(lambda h, i, j: (0, i))
  if segment_ids is not None and segment_ids.q.ndim == 2:
    q_segment_spec, q_segment_ids = _group_segment_spec(
        segment_ids.q, num_q_heads, q_window, True,
        1 if native_layout else NUM_SUBLANES, 0, unravel,
    )
    kv_segment_spec, kv_segment_ids = _group_segment_spec(
        segment_ids.kv, num_q_heads, bkv, native_layout,
        1 if native_layout else NUM_LANES, 1, unravel,
    )
  elif segment_ids is not None:
    kv_segment_ids_index_map = unravel(lambda h, i, j: (j, 0))
    if native_layout:
      # MaskInfo already fixes the DMA tiles; only physical buffer layouts
      # change here, not the visited blocks or segment equality semantics.
      q_segment_spec = pl.BlockSpec((1, q_window), q_segment_ids_index_map)
      kv_segment_spec = pl.BlockSpec(
          (1, bkv), unravel(lambda h, i, j: (0, j))
      )
      q_segment_ids = segment_ids.q[None, :]
      kv_segment_ids = segment_ids.kv[None, :]
    else:
      q_segment_spec = pl.BlockSpec(
          (NUM_SUBLANES, q_window), q_segment_ids_index_map
      )
      kv_segment_spec = pl.BlockSpec(
          (bkv, NUM_LANES), kv_segment_ids_index_map
      )
      q_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.q, (NUM_SUBLANES, q_seq_len), (1,)
      )
      kv_segment_ids = jax.lax.broadcast_in_dim(
          segment_ids.kv, (kv_seq_len, NUM_LANES), (0,)
      )
  else:
    q_segment_spec = kv_segment_spec = None
    q_segment_ids = kv_segment_ids = None

  if native_layout:
    do_spec = pl.BlockSpec(
        (None, head_dim_v, q_window), unravel(lambda h, i, j: (h, 0, i))
    )
  else:
    do_spec = o_spec

  logsumexp_index_map = unravel(lambda h, i, j: (h, 0, i))

  assert logsumexp.shape == di.shape == (num_q_heads, q_seq_len)
  # TODO: Remove the sublane expansion once Mosaic has all retilings
  logsumexp_shape = (num_q_heads, NUM_SUBLANES, q_seq_len)
  logsumexp = jnp.broadcast_to(jnp.expand_dims(logsumexp, -2), logsumexp_shape)
  logsumexp_spec = pl.BlockSpec((None, NUM_SUBLANES, q_window), logsumexp_index_map)
  assert logsumexp.ndim == len(logsumexp_spec.block_shape)

  # TODO: Remove the sublane expansion once Mosaic has all retilings
  di = jnp.broadcast_to(jnp.expand_dims(di, -2), logsumexp_shape)
  di_spec = pl.BlockSpec((None, NUM_SUBLANES, q_window), logsumexp_index_map)
  assert di.ndim == len(di_spec.block_shape)

  in_specs = [
      q_spec,
      k_spec,
      v_spec,
      q_segment_spec,
      kv_segment_spec,
      logsumexp_spec,
      do_spec,
      di_spec,
  ]
  if mask_info.partial_mask_blocks is not None:
    in_specs.append(mask_spec)
  else:
    in_specs.append(None)

  if mask_info.q_sequence is not None:
    in_specs.append(pl.BlockSpec((NUM_SUBLANES, q_window), q_segment_ids_index_map))
    q_sequence = jax.lax.broadcast_in_dim(
        mask_info.q_sequence, (NUM_SUBLANES, q_seq_len), (1,)
    )
  else:
    q_sequence = None
    in_specs.append(None)

  dq_reduction_steps = 3 if segment_schedule else config.dq_reduction_steps
  if not dynamic_grid and kv_steps <= 3 and dq_reduction_steps == 3:
    dq_reduction_steps = None
  if (
      segment_schedule
      and config.interpret
      and dq_reduction_steps == 3
      and getattr(jax, "__version_info__", (0, 0, 0)) < (0, 12, 1)
  ):
    raise ValueError(
        "bwd_segment_schedule=True (dq_reduction_steps=3) with "
        "interpret=True requires JAX >= 0.12.1 due to an older Pallas "
        f"interpreter aliasing bug (found JAX {jax.__version__})."
    )

  dq = dq_alias_spec = None
  dq_layout = (
      QKVLayout.SEQ_MINOR if native_layout
      else QKVLayout.HEAD_DIM_MINOR
  )
  dq_block_shape = (None, None, *from_head_minor((q_window, head_dim_qk), dq_layout))
  dq_output_shape = from_head_minor(q.shape, dq_layout)
  if dq_reduction_steps == 3:
    dq_index_map = unravel(
        lambda h, i, j: from_head_minor((j % 3, h, i, 0), dq_layout)
    )
    if compact_rows:

      def dq_index_map(h, grid_idx, rows_ref, cols_ref, *_):
        col = (
            (rows_ref[grid_idx] >> 12) & 1023
            if packed_schedule
            else to_i32(cols_ref[grid_idx])
        )
        return from_head_minor((col & 3, h, col >> 2, 0), dq_layout)

    dq_spec = pl.BlockSpec(dq_block_shape, dq_index_map)
    dq_alias_spec = dq_spec
    dq_dtype = jnp.float32 if fp32_partials or segment_schedule else q.dtype
    dq_shape = jax.ShapeDtypeStruct((3, *dq_output_shape), dq_dtype)
    dq = jnp.zeros_like(dq_shape)
  else:
    dq_index_map = unravel(
        lambda h, i, j: from_head_minor((j, h, i, 0), dq_layout)
    )
    dq_spec = pl.BlockSpec(dq_block_shape, dq_index_map)
    # Only accumulate in fp32 if there's a small number of reduction steps.
    q_dtype = q.dtype if kv_steps <= 4 else jnp.float32
    dq_shape = jax.ShapeDtypeStruct((kv_steps, *dq_output_shape), q_dtype)

  in_specs += [dq_alias_spec]

  if q_group_size > 1 or (bkv == bkv_compute and not native_layout):
    dq_scratch = None
  else:
    dq_scratch = pltpu.VMEM(
        (
            (head_dim_qk, bq)
            if native_layout
            else (bq, head_dim_qk)
        ),
        jnp.float32,
    )

  if compact_rows:
    dk_type = jnp.float32 if fp32_partials else k.dtype
    dv_type = jnp.float32 if fp32_partials else v.dtype
    dk = jnp.zeros(k.mT.shape if native_layout else k.shape, dk_type)
    dv = jnp.zeros(v.mT.shape if native_layout else v.shape, dv_type)
    in_specs += [dk_spec, dv_spec]
  elif dynamic_grid and q_heads_per_kv_head != 1:
    # in/out aliasing to accumulate within kv groups.
    in_specs += [dk_spec, dv_spec]
    dk = lax.empty(k.shape, dtype=jnp.float32)
    dv = lax.empty(v.shape, dtype=jnp.float32)
    # Keep gradients in fp32 when accumulating over head groups.
    dk_type = dv_type = jnp.float32
  else:
    in_specs += [None, None]
    dk, dv = None, None
    dk_type = jnp.float32 if fp32_partials else k.dtype
    dv_type = jnp.float32 if fp32_partials else v.dtype

  dk_shape = k.mT.shape if native_layout else k.shape
  dv_shape = v.mT.shape if native_layout else v.shape
  out_shapes = [
      dq_shape,
      jax.ShapeDtypeStruct(dk_shape, dk_type),
      jax.ShapeDtypeStruct(dv_shape, dv_type),
  ]
  out_specs = [dq_spec, dk_spec, dv_spec]

  final_scale = (
      packed_schedule
      and native_layout
      and config.bwd_scale_after_dot
      and config.bwd_fold_scale
  )
  kernel = functools.partial(
      _flash_attention_dkv_kernel,
      mask_value=mask_value,
      q_steps=q_steps,
      bq=bq,
      bkv_compute=bkv_compute,
      config=config,
      bkv=bkv,
      mask_function=mask_function,
      q_heads_per_kv_head=q_heads_per_kv_head,
      native_layout=native_layout,
      packed_schedule=packed_schedule,
      final_scale=final_scale,
      q_group_size=q_group_size,
  )

  kernel_name = get_kernel_name(
      is_mqa=is_mqa,
      save_residuals=False,
      is_segmented=segment_ids is not None,
      phase="dkv",
  )
  metadata = {
      "xprof_metadata": json.dumps(
          dict(
              block_q_dkv=bq,
              bwd_q_group_size=q_group_size,
              block_kv_dkv=bkv,
              block_kv_dkv_compute=bkv_compute,
              q_layout=config.q_layout,
              k_layout=config.k_layout,
              v_layout=config.v_layout,
              use_experimental_scheduler=config.use_experimental_scheduler,
          ),
      )
  }
  args = [
      # scalar prefetch
      mask_info.active_rows,
      mask_info.active_cols,
      mask_info.mask_next,
      bounds_start,
      bounds_end,
      mask_info.block_mask,
      # inputs
      q if config.q_layout == QKVLayout.HEAD_DIM_MINOR else q.mT,
      k if config.k_layout == QKVLayout.HEAD_DIM_MINOR else k.mT,
      v if config.v_layout == QKVLayout.HEAD_DIM_MINOR else v.mT,
      q_segment_ids,
      kv_segment_ids,
      logsumexp,
      do.mT if native_layout else do,
      di,
      mask_info.partial_mask_blocks,
      q_sequence,
  ]
  input_fusion_candidates = [
      False,  # active_rows
      False,  # active_cols
      False,  # mask_next
      False,  # bounds_start
      False,  # bounds_end
      False,  # block_mask
      False,  # q
      False,  # k
      False,  # v
      # Group-indexed ID loads cannot always be dematerialized by input fusion.
      q_group_size == 1 and (segment_ids is None or segment_ids.q.ndim == 1),
      # The coalescing loop indexes KV IDs with a variable increment. LLO
      # cannot rematerialize this buffer for all block sizes (e.g. 5 x 128).
      (segment_ids is None or segment_ids.kv.ndim == 1)
      and not (packed_schedule and native_layout and config.bwd_coalesce_subtiles),
      False,  # logsumexp
      False,  # do
      False,  # di
      False,  # partial_mask_blocks
      False,  # q_sequence
  ]
  num_args = sum(1 for x in args if x is not None)
  input_output_aliases = {}
  if dq_reduction_steps == 3:
    if compact_rows or (dynamic_grid and q_heads_per_kv_head != 1):
      input_output_aliases = {num_args: 0, num_args + 1: 1, num_args + 2: 2}
    else:
      input_output_aliases = {num_args: 0}
  elif dynamic_grid and q_heads_per_kv_head != 1:
    input_output_aliases = {num_args: 1, num_args + 1: 2}

  scratch_shapes = [
      dq_scratch,
      pltpu.VMEM(
          (
              (head_dim_qk, bkv)
              if native_layout and not config.bwd_defer_transpose
              else (bkv, head_dim_qk)
          ),
          jnp.float32,
      ),
      pltpu.VMEM(
          (
              (head_dim_v, bkv)
              if native_layout and not config.bwd_defer_transpose
              else (bkv, head_dim_v)
          ),
          jnp.float32,
      ),
  ]

  def _bwd_cost_estimate(
      q: jax.Array,
      k: jax.Array,
      v: jax.Array,
      q_segment_ids: jax.Array | None,
      kv_segment_ids: jax.Array | None,
      logsumexp: jax.Array,
      do: jax.Array,
      di: jax.Array,
      partial_mask_blocks: jax.Array | None,
      q_sequence: jax.Array | None,
      out_shapes: list[jax.ShapeDtypeStruct],
      mask_sparsity_factor: float,
  ) -> pl.CostEstimate:
    num_q_heads, q_seq_len, head_dim_qk = q.shape
    kv_seq_len, head_dim_v = v.shape[-2:]

    total_matmul_flops_per_head = (
        2 * q_seq_len * kv_seq_len * head_dim_qk  # qk
        + 2 * q_seq_len * kv_seq_len * head_dim_v  # dv
        + 2 * q_seq_len * kv_seq_len * head_dim_v  # dp
        + 2 * q_seq_len * kv_seq_len * head_dim_qk  # dq
        + 2 * q_seq_len * kv_seq_len * head_dim_qk  # dk
    )

    estimated_flops = int(
        total_matmul_flops_per_head * num_q_heads * mask_sparsity_factor
    )

    exp_flops = num_q_heads * q_seq_len * kv_seq_len * mask_sparsity_factor
    if config.attn_logits_soft_cap is None:
      tanh_flops = 0
    else:
      tanh_flops = (
          2 * num_q_heads * q_seq_len * kv_seq_len * mask_sparsity_factor
      )
    estimated_transcendentals = int(exp_flops + tanh_flops)

    inputs_ = [
        q,
        k,
        v,
        q_segment_ids,
        kv_segment_ids,
        logsumexp,
        do,
        di,
        partial_mask_blocks,
        q_sequence,
    ]
    input_bytes = sum(map(_bytes, inputs_))
    output_bytes = sum(map(_bytes, out_shapes))

    estimated_bytes = input_bytes + output_bytes

    return pl.CostEstimate(
        flops=estimated_flops,
        transcendentals=estimated_transcendentals,
        bytes_accessed=estimated_bytes,
    )

  cost_estimate = config.bwd_cost_estimate or _bwd_cost_estimate(
      q,
      k,
      v,
      q_segment_ids,
      kv_segment_ids,
      logsumexp,
      do,
      di,
      mask_info.partial_mask_blocks,
      q_sequence,
      out_shapes,
      dkv_mask_sparsity,
  )

  allow_input_fusion = None
  if native_layout:
    # The dynamic grid bound is the first custom-call operand. Pallas then
    # removes None arguments while preserving the order of the remaining
    # scalar-prefetch and regular inputs, followed by aliased outputs.
    allow_input_fusion = (
        *((False,) if dynamic_grid else ()),
        *(
            can_fuse
            for arg, can_fuse in zip(args, input_fusion_candidates)
            if arg is not None
        ),
        *(False for value in (dq, dk, dv) if value is not None),
    )

  with jax.named_scope(kernel_name):
    dq_unreduced, dk, dv = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shapes,
        input_output_aliases=input_output_aliases,
        # We set all dimensions to arbitrary because:
        # 1) for heads, we are reducing over heads
        # 2) for kv_seq_len, the splash attention prefetch schedule assumes no
        #     megacore
        # 3) for q_seq_len, we are reducing over it to compute dkv
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",) * len(grid),
            flags={}
            if config.bwd_scheduler is None
            else {"XLA_TPU_FORCE_LP_LLO_SCHEDULER": config.bwd_scheduler},
            vmem_limit_bytes=config.bwd_vmem_limit_bytes,
            allow_input_fusion=allow_input_fusion,
        ),
        name=kernel_name,
        cost_estimate=cost_estimate,
        interpret=config.interpret,
        metadata=metadata,
    )(*args, dq, dk, dv)
  with jax.named_scope("splash_bwd_epilogue"):
    dq = dq_unreduced.sum(axis=0)
    if final_scale:
      dq *= jnp.float32(config.softmax_scale)
    dq = dq.astype(q.dtype)
    if native_layout:
      dq = dq.mT
      dk = dk.mT
      dv = dv.mT
    if not fp32_partials:
      dk = dk.astype(k.dtype)
      dv = dv.astype(v.dtype)
    if sort_segments:
      iq, ik = jnp.argsort(qi), jnp.argsort(ki)
      dq, dk, dv = dq[:, iq], dk[:, ik], dv[:, ik]
  return dq, dk, dv


def _splash_attention_bwd(
    save_residuals: bool,
    mask_value: float,
    is_mqa: bool,
    config: SplashConfig,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
    res: base.SplashResidualsType,
    grads: jax.Array | tuple[jax.Array, dict[str, jax.Array]],
    *,
    fp32_partials: bool = False,
) -> tuple[
    MaskInfo | None,  # fwd_mask_info
    MaskInfo | None,  # dvk_mask_info
    jax.Array,  # q
    jax.Array,  # k
    jax.Array,  # v
    base.SegmentIds | None,  # segment_ids
    jax.Array | None,  # segment_ids
    jax.Array | None,  # max_logit_estimate
]:
  # A caller that owns a cross-shard VJP can keep dK/dV in FP32 until
  # its reduction. The ordinary custom VJP returns the operand dtypes.
  # If `save_residuals` is True, `_splash_attention_fwd` returns `(out, stats)`,
  # so we unpack the gradients, otherwise it returns `out` and `grads` is just
  # `do`.
  if save_residuals:
    do, _ = grads
  else:
    do = grads
  del save_residuals, fwd_mask_sparsity
  if not config.has_backward_blocks:
    raise ValueError("Need to specify backward blocks.")
  bq_dkv, bkv_dkv_memory, bkv_dkv_compute = (
      config.block_q_dkv,
      config.block_kv_dkv,
      config.block_kv_dkv_compute,
  )
  q, k, v, segment_ids, sinks, o, logsumexp, dkv_mask_info = res

  # di: [num_heads, q_seq_len]
  with jax.named_scope("splash_bwd_di"):
    di = jnp.einsum(
        "hsd,hsd->hs", o.astype(jnp.float32), do.astype(jnp.float32)
    )  # pytype: disable=attribute-error
  with jax.named_scope("splash_bwd_fused_dq_dkv"):
    dq, dk, dv = _splash_attention_bwd_dkv(
        q,
        k,
        v,
        segment_ids,
        logsumexp,
        do,
        di,
        bq=bq_dkv,
        bkv=bkv_dkv_memory,
        bkv_compute=bkv_dkv_compute,
        is_mqa=is_mqa,
        mask_info=dkv_mask_info,
        mask_value=mask_value,
        mask_function=mask_function,
        config=config,
        dkv_mask_sparsity=dkv_mask_sparsity,
        fp32_partials=fp32_partials,
    )
  dsinks = None
  if sinks is not None:
    with jax.named_scope("splash_bwd_sinks"):
      logsumexp_ = (logsumexp / LOG2E) if config.use_base2_exp else logsumexp
      sinks_exp = -jnp.exp(
          sinks[..., None, None].astype(jnp.float32)
          - logsumexp_[..., None].astype(jnp.float32)
      )
      dsinks = jnp.sum(sinks_exp.astype(o.dtype) * o * do, axis=(-1, -2))
  # Match the signature of the fwd function.
  assert dq is not None
  return (
      None,  # fwd_mask_info
      None,  # dvk_mak_info
      dq,  # q
      dk,  # k
      dv,  # v
      None,  # segment_ids
      dsinks,  # sinks
      None,  # max_logit_estimate
  )


_splash_attention_custom.defvjp(_splash_attention_fwd, _splash_attention_bwd)


@partial(
    jax.jit,
    static_argnames=[
        "is_mqa",
        "config",
        "save_residuals",
        "mask_value",
        "mask_function",
        "fwd_mask_sparsity",
        "dkv_mask_sparsity",
    ],
)
def _splash_attention(
    fwd_mask_info: MaskInfo,
    dkv_mask_info: MaskInfo | None,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: base.SegmentIds | None = None,
    sinks: jax.Array | None = None,
    *,
    is_mqa: bool,
    config: SplashConfig | None,
    save_residuals: bool,
    mask_value: float,
    max_logit_value: jax.Array | None = None,
    mask_function: MaskFunctionType | None,
    fwd_mask_sparsity: float,
    dkv_mask_sparsity: float,
) -> base.SplashCustomReturnType:
  return _splash_attention_custom(
      fwd_mask_info,
      dkv_mask_info,
      q,
      k,
      v,
      segment_ids,
      sinks,
      mask_value=mask_value,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      config=config,
      max_logit_value=max_logit_value,
      mask_function=mask_function,
      fwd_mask_sparsity=fwd_mask_sparsity,
      dkv_mask_sparsity=dkv_mask_sparsity,
  )


@jax.tree_util.register_pytree_node_class
class SplashAttentionKernel:
  """Splash with shared or grouped runtime segment IDs.

  IDs shaped [groups, sequence] share one ID array across each contiguous
  group of heads. The group count must divide both Q and KV head counts.
  A [groups, grid] block mask can describe their union grid: zero skips work
  for that group while preserving grid-boundary initialization and stores.
  Grouped IDs and masks require the fused backward kernel.
  """

  def __init__(
      self,
      fwd_mask_info: MaskInfo,
      dkv_mask_info: MaskInfo | None,
      **kwargs,
  ):
    self.kwargs = kwargs
    self.fwd_mask_info = fwd_mask_info
    self.dkv_mask_info = dkv_mask_info

  def __call__(self, *args, **kwargs) -> base.SplashCustomReturnType:
    return _splash_attention(
        self.fwd_mask_info,
        self.dkv_mask_info,
        *args,
        **dict(self.kwargs, **kwargs),
    )

  def manual_sharding_spec(self, sharding: jax.sharding.NamedSharding):
    """Returns a value that can be used as a shard_map partition spec for the kernel."""
    if len(sharding.spec) != 1:
      raise ValueError("Only q sequence sharding is supported.")

    _resolve_spec = lambda x: sharding.spec if x is not None else None

    def mask_info_spec(mask_info):
      block_mask_spec = None
      if mask_info.block_mask is not None:
        block_mask_spec = sharding.spec
        if mask_info.block_mask.ndim == 2:
          # Grouped masks are [groups, grid]: replicate groups and partition
          # the grid just like the shared one-dimensional metadata arrays.
          block_mask_spec = jax.sharding.PartitionSpec(None, *sharding.spec)
        block_mask_sharding = jax.sharding.NamedSharding(
            sharding.mesh, block_mask_spec
        )
        try:
          block_mask_sharding.shard_shape(mask_info.block_mask.shape)
        except ValueError as exc:
          raise ValueError(
              "The sharding must divide the mask blocks evenly between devices"
          ) from exc

      return MaskInfo(  # pytype: disable=wrong-arg-types
          mask_next=_resolve_spec(mask_info.mask_next),
          active_rows=_resolve_spec(mask_info.active_rows),
          active_cols=_resolve_spec(mask_info.active_cols),
          num_active_blocks=_resolve_spec(mask_info.num_active_blocks),
          block_mask=block_mask_spec,
          partial_mask_blocks=jax.sharding.PartitionSpec()  # replicated
          if mask_info.partial_mask_blocks is not None
          else None,
          q_sequence=_resolve_spec(mask_info.q_sequence),
      )

    return SplashAttentionKernel(
        mask_info_spec(self.fwd_mask_info),
        mask_info_spec(self.dkv_mask_info)
        if self.dkv_mask_info is not None
        else None,
        **self.kwargs,
    )

  def tree_flatten(self):
    return ((self.fwd_mask_info, self.dkv_mask_info), self.kwargs)

  @classmethod
  def tree_unflatten(cls, kwargs, values):
    fwd_mask_info, dkv_mask_info = values
    # NamedTuples are not preserved during pytree serialization.
    dkv_mask_info = (
        MaskInfo(*dkv_mask_info) if dkv_mask_info is not None else None
    )
    return SplashAttentionKernel(
        MaskInfo(*fwd_mask_info), dkv_mask_info, **kwargs
    )


def _make_splash_attention(
    mask: np.ndarray | mask_lib.Mask,
    *,
    config: SplashConfig | None = None,
    is_mqa: bool,
    save_residuals: bool = False,
    mask_value: float = base.DEFAULT_MASK_VALUE,
    downcast_smem_data: bool = True,
    partial_mask_blocks_dtype: jax.typing.DTypeLike = np.int8,
    q_seq_shards: int,
):
  if len(mask.shape) != 2:
    raise ValueError(f"Unexpected mask shape: {mask.shape}")

  if isinstance(mask, np.ndarray):
    mask = mask_lib.NumpyMask(mask)

  if config is None:
    config = SplashConfig.get_default()

  process_fn = partial(
      mask_info_lib.process_mask,
      downcast_smem_data=downcast_smem_data,
      partial_mask_blocks_dtype=partial_mask_blocks_dtype,
      q_seq_shards=q_seq_shards,
  )

  fwd_mask_info, mask_function_fwd = process_fn(
      mask,
      (config.block_q, config.block_kv),
  )
  fwd_mask_sparsity = float(np.mean(fwd_mask_info.block_mask != 0))
  fwd_mask_info = tree_util.tree_map(jnp.array, fwd_mask_info)

  dkv_mask_info = None
  if config.has_backward_blocks:
    bq_dkv, bkv_dkv = config.block_q_dkv, config.block_kv_dkv
    dkv_mask_info, mask_function_dkv = process_fn(
        mask,
        (bq_dkv, bkv_dkv),
        is_dkv=True,
        return_dynamic_grid=config.dq_reduction_steps == 3,
    )

    assert (mask_function_fwd is None) == (mask_function_dkv is None)

    dkv_mask_sparsity = float(np.mean(dkv_mask_info.block_mask != 0))
    dkv_mask_info = tree_util.tree_map(jnp.array, dkv_mask_info)
  else:
    dkv_mask_sparsity = 1.0

  return SplashAttentionKernel(
      fwd_mask_info,
      dkv_mask_info,
      config=config,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      mask_value=mask_value,
      mask_function=mask_function_fwd,
      fwd_mask_sparsity=fwd_mask_sparsity,
      dkv_mask_sparsity=dkv_mask_sparsity,
  )


def _make_dynamic_splash_attention(
    mask: jax.Array,
    *,
    mesh: jax.sharding.Mesh | None = None,
    mask_spec: jax.sharding.PartitionSpec | None = None,
    config: SplashConfig | None = None,
    is_mqa: bool,
    save_residuals: bool = False,
    mask_value: float = base.DEFAULT_MASK_VALUE,
    downcast_smem_data: bool = True,
    partial_mask_blocks_dtype: jax.typing.DTypeLike = np.int8,
):
  if (mesh is not None) != (mask_spec is not None):
    raise ValueError(
        "Either both or neither of mesh and mask_spec must be specified."
    )

  if mask_spec is not None and len(mask_spec) != 1:
    raise ValueError("Only shard over the query sequence dimension.")

  if len(mask.shape) != 2:
    raise ValueError(f"Unexpected mask shape: {mask.shape}")

  if config is None:
    config = SplashConfig.get_default()

  # This is the only mode that supports the dynamic grid.
  config = dataclasses.replace(config, dq_reduction_steps=3)

  def process_mask_shard(mask):
    process_mask_fn = functools.partial(
        mask_info_lib._process_dynamic_mask,
        downcast_smem_data=downcast_smem_data,
        partial_mask_blocks_dtype=partial_mask_blocks_dtype,
    )

    fwd_mask_info = process_mask_fn(
        mask, (config.block_q, config.block_kv), is_dkv=False
    )

    dkv_mask_info = None
    if config.has_backward_blocks:
      dkv_mask_info = process_mask_fn(
          mask, (config.block_q_dkv, config.block_kv_dkv), is_dkv=True
      )

    return fwd_mask_info, dkv_mask_info

  kwargs = dict(
      config=config,
      is_mqa=is_mqa,
      save_residuals=save_residuals,
      mask_value=mask_value,
      mask_function=None,
      fwd_mask_sparsity=1.0,
      dkv_mask_sparsity=1.0,
  )

  # If the input mask is replicated we don't need to call shard_map.
  if mask_spec is None:
    fwd_mask_info, dkv_mask_info = process_mask_shard(mask)
    kernel = SplashAttentionKernel(fwd_mask_info, dkv_mask_info, **kwargs)
    return kernel

  mask_info_specs = MaskInfo(  # pytype: disable=wrong-arg-types
      mask_next=mask_spec,
      active_rows=None,
      active_cols=None,
      num_active_blocks=None,
      block_mask=mask_spec,
      partial_mask_blocks=mask_spec,
      q_sequence=None,
  )
  out_specs = (
      mask_info_specs,
      mask_info_specs if config.has_backward_blocks else None,
  )

  @partial(
      jax.shard_map,
      mesh=mesh,
      in_specs=mask_spec,
      out_specs=out_specs,
      check_vma=False,
  )
  def process_all_shards(mask):
    return process_mask_shard(mask)

  fwd_mask_info, dkv_mask_info = process_all_shards(mask)
  kernel = SplashAttentionKernel(fwd_mask_info, dkv_mask_info, **kwargs)
  kernel_spec = SplashAttentionKernel(*out_specs, **kwargs)

  return (kernel, kernel_spec)


make_splash_mha = partial(_make_splash_attention, is_mqa=False)
make_splash_mqa = partial(_make_splash_attention, is_mqa=True)

make_splash_mha_single_device = partial(make_splash_mha, q_seq_shards=1)

make_splash_mqa_single_device = partial(make_splash_mqa, q_seq_shards=1)

make_dynamic_splash_mqa = partial(_make_dynamic_splash_attention, is_mqa=True)
make_dynamic_splash_mha = partial(_make_dynamic_splash_attention, is_mqa=False)
