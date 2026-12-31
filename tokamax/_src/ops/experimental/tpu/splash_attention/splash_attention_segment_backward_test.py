# Copyright 2026 DeepMind Technologies Limited. All Rights Reserved.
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

"""Runtime KV-major scheduling and fused pullback against a dense FP64 oracle."""

import importlib.util
import math
import subprocess
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_kernel as sk
from tokamax._src.ops.experimental.tpu.splash_attention.splash_attention_layout_test import _config
from tokamax._src.ops.experimental.tpu.splash_attention.splash_attention_layout_test import _inputs
from tokamax._src.ops.experimental.tpu.splash_attention.splash_attention_layout_test import _oracle
from tokamax.experimental.utils.tuning.tpu import splash_segments


def _schedule(q, kv, lse, *, n=2):
  return sk._segment_dkv_schedule(
      sk.MaskInfo(*([None] * 7)),
      sk.SegmentIds(q, kv),
      lse,
      bq=128,
      bkv=128 * n,
      bkv_compute=128,
      skip_subtiles=True,
  )


@pytest.mark.parametrize("case", splash_segments.CASES)
@pytest.mark.parametrize("compact", [False, True])
def test_segment_backward(case, compact):
  nq, nk = 512, 4096
  qs, ks = splash_segments.make_segment_ids(1, nq, nk, case)
  ids = sk.SegmentIds(qs[0], ks[0])
  arrays, _ = _inputs(nq, nk, 72, 72)
  q, k, v, do = arrays
  config = _config(
      72,
      bwd_segment_schedule=True,
      bwd_defer_transpose=compact,
      bwd_fold_scale=compact,
      bwd_compact_rows=compact,
      bwd_skip_disjoint_subtiles=True,
  )
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask((nq, nk)), config=config
  )
  out, pb = jax.vjp(lambda q, k, v: kernel(q, k, v, ids), q, k, v)
  grads = pb(do)
  expected, _, *derivatives = _oracle(
      *arrays, ids, np.ones((nq, nk), bool), config
  )
  for actual, reference in zip((out, *grads), (expected, *derivatives)):
    error = np.linalg.norm(np.asarray(actual, np.float64) - reference)
    assert error < 0.01 * np.linalg.norm(reference)
  unused = ~np.isin(ids.kv, ids.q)
  for grad in grads[1:]:
    np.testing.assert_array_equal(np.asarray(grad)[:, unused], 0)


@pytest.mark.parametrize(
    ("nq", "nk", "expected"),
    [(256, 4096, True), (257, 4096, False), (256, 4097, False)],
)
def test_dkv_packing_capacity(nq, nk, expected):
  assert sk._can_pack_dkv(nq, nk) is expected


def test_next_subtile_group_all_nonempty_words():
  # All 3**8 - 1 legal nonempty windows, including runs after holes.
  offsets = np.arange(8, dtype=np.int32)
  states = (np.arange(1, 3**8, dtype=np.int32)[:, None] // 3**offsets) % 3
  words = np.sum(states << (2 * offsets), axis=1, dtype=np.int32)
  t, four, two, full, remaining = sk._next_subtile_group(jnp.asarray(words))
  start = np.argmax(states != 0, axis=1)
  suffix = np.pad(states, ((0, 0), (0, 1)))
  end = np.argmax((suffix == 0) & (np.arange(9) >= start[:, None]), axis=1)
  width = np.where(end - start >= 4, 4, np.where(end - start >= 2, 2, 1))
  np.testing.assert_array_equal(t, start)
  np.testing.assert_array_equal(four, width == 4)
  np.testing.assert_array_equal(two, width == 2)
  prefix = (offsets >= start[:, None]) & (offsets < start[:, None] + 3)
  np.testing.assert_array_equal(full, np.sum(prefix & (states == 2), axis=1) == 3)
  tail = np.where(offsets >= (start + width)[:, None], states, 0)
  np.testing.assert_array_equal(remaining, np.sum(tail << (2 * offsets), axis=1))


@pytest.mark.parametrize("width", [8, 16, 32])
def test_align_subtile_windows_preserves_states(width):
  # Exercise every shift across word boundaries, including bit 31, both
  # physical edges where shifting is unsafe, and a completely empty row.
  states = np.zeros((width + 3, 4 * width), np.int32)
  for offset in range(width):
    states[offset, width + offset] = 1
    states[offset, 2 * width - 1] = 2
    states[offset, 2 * width:3 * width] = [2, 1, 2, 0, 1, 0, 2, 2] * (width // 8)
  states[width, [3, width + 3]] = 2
  states[width + 1, [width + 5, -1]] = 1
  word_width = min(width, 16)
  shifts = 2 * np.arange(word_width, dtype=np.int32)
  words = np.bitwise_or.reduce(
      states.reshape(len(states), -1, word_width) << shifts, axis=-1
  )
  starts, shifted = sk._align_subtile_windows(jnp.asarray(words), width)
  starts = np.asarray(starts)
  np.testing.assert_array_equal(starts[:width, 1], width + np.arange(width))
  np.testing.assert_array_equal(starts[width:, 1], width)
  assert np.all((starts >= 0) & (starts + width <= states.shape[1]))
  values = (np.asarray(shifted)[..., None] >> shifts) & 3
  values = values.reshape(len(states), 4, width)
  indices = starts[..., None] + np.arange(width)
  for row, moved, positions in zip(states, values, indices):
    np.testing.assert_array_equal(positions[moved != 0], np.flatnonzero(row))
    np.testing.assert_array_equal(moved[moved != 0], row[row != 0])


@pytest.mark.parametrize(
    "mode", ["mha", "mqa", "gqa", "sinks", "sparse", "fixed", "four", "wide"]
)
def test_aligned_forward_and_fallbacks(mode):
  shape = (256, 4096)
  (q, k, v, _), _ = _inputs(*shape, 72, 72, mode)
  # A full last subtile sets bit 31 of the packed entry. The second Q row
  # has no matches and must still initialize and store its output and LSE.
  ids = sk.SegmentIds(
      jnp.arange(256, dtype=jnp.int32) // 128,
      jnp.full(4096, -1, jnp.int32).at[11 * 128 + 5:21 * 128].set(0),
  )
  mask = sk.mask_lib.FullMask(shape)
  if mode == "sparse":
    mask = np.ones(shape, bool)
    mask[:, 2048:3072] = False
  sinks = jnp.zeros(2, jnp.float32) if mode == "sinks" else None
  factory = (sk.make_splash_mqa_single_device if mode == "mqa"
             else sk.make_splash_mha_single_device)

  def run(align, coalesce=False):
    config = _config(
        72, block_kv=2048 if mode == "wide" else 1024,
        block_kv_compute=256 if mode == "four" else 128,
        max_logit_const=0.0 if mode == "fixed" else None,
        fwd_segment_schedule=True,
        fwd_pack_rowsum=True, fwd_align_subtiles=align,
        fwd_coalesce_subtiles=coalesce,
    )
    kernel = factory(mask, config=config, save_residuals=True)
    out, stats = kernel(q, k, v, ids, sinks)
    return out, stats["logsumexp"], stats["max_logits"]

  reference = run(False)
  for coalesce in (False, True):
    for actual, expected in zip(run(True, coalesce), reference):
      np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("carry", [False, True])
@pytest.mark.parametrize("width", [8, 16, 32])
def test_grouped_forward_mixed_runs(carry, width):
  shape = (128, 4096)
  (q, k, v, _), _ = _inputs(*shape, 72, 72)
  # Include a four-run ending in a partial, a pair after a hole, an isolated
  # high bit, two partial boundaries, and a partial inside a dense window.
  states = np.array([
      [2, 2, 2, 1, 0, 1, 2, 0],
      [0, 1, 2, 1, 2, 0, 0, 2],
      [1, 2, 2, 2, 2, 2, 2, 1],
      [2, 2, 2, 1, 2, 2, 2, 2],
  ])
  live = (states[..., None] == 2) | (
      (states[..., None] == 1) & (np.arange(128) >= 17)
  )
  ids = sk.SegmentIds(jnp.ones(128, jnp.int32), jnp.where(live.ravel(), 1, -1))

  def run(enabled):
    cfg = _config(
        72, max_logit_const=None, block_kv=width * 128,
        fwd_segment_schedule=True, fwd_pack_rowsum=True,
        fwd_align_subtiles=enabled, fwd_coalesce_subtiles=enabled,
        fwd_carry=carry, compact_stats_output=True,
        fwd_q_layout=sk.QKVLayout.HEAD_DIM_MINOR,
    )
    kernel = sk.make_splash_mha_single_device(
        sk.mask_lib.FullMask(shape), config=cfg, save_residuals=True
    )
    out, stats = kernel(q, k, v, ids)
    return out, stats["logsumexp"], stats["max_logits"]

  for actual, expected in zip(run(True), run(False)):
    np.testing.assert_array_equal(actual, expected)


def test_forward_wide_folded_max_and_short_tail():
  shape = (384, 32768)
  (q, k, v, _), _ = _inputs(*shape, 72, 72)
  # Seed a partial followed by 15 full subtiles. Resume at bit 31 of
  # the upper word across a DMA boundary. The second row has holes and
  # an empty suffix, and the third row has no matching KV tokens.
  kv = jnp.full(shape[1], -1, jnp.int32)
  kv = kv.at[1:8192].set(0).at[31 * 512:34 * 512 - 7].set(0)
  kv = kv.at[8192:9000].set(1).at[22000:24576].set(1)
  ids = sk.SegmentIds(jnp.arange(shape[0], dtype=jnp.int32) // 128, kv)

  def run(block_kv):
    cfg = _config(
        72, max_logit_const=None, block_kv=block_kv, block_kv_compute=512,
        fwd_segment_schedule=True,
        fwd_pack_rowsum=True, fwd_align_subtiles=True, fwd_coalesce_subtiles=True,
        fwd_q_layout=sk.QKVLayout.HEAD_DIM_MINOR, compact_stats_output=True,
    )
    kernel = sk.make_splash_mha_single_device(
        sk.mask_lib.FullMask(shape), config=cfg, save_residuals=True
    )
    out, stats = kernel(q, k, v, ids)
    return out, stats["logsumexp"], stats["max_logits"]

  for actual, expected in zip(run(16384), run(8192)):
    np.testing.assert_array_equal(actual, expected)


def test_forward_only_high_word_and_empty_row():
  shape = (256, 8192)
  (q, k, v, _), _ = _inputs(*shape, 72, 72)
  # The first DMA only has bit 31 of the upper word set. The second DMA
  # continues the same Q row from its lower word. Q row 1 is empty.
  ids = sk.SegmentIds(
      jnp.arange(256, dtype=jnp.int32) // 128,
      jnp.full(8192, -1, jnp.int32).at[31 * 128:34 * 128 - 7].set(0),
  )

  def run(width):
    cfg = _config(
        72, max_logit_const=None, block_kv=width * 128,
        fwd_segment_schedule=True, fwd_pack_rowsum=True,
        fwd_align_subtiles=True, fwd_coalesce_subtiles=True,
    )
    kernel = sk.make_splash_mha_single_device(
        sk.mask_lib.FullMask(shape), config=cfg, save_residuals=True
    )
    out, stats = kernel(q, k, v, ids)
    return out, stats["logsumexp"], stats["max_logits"]

  for actual, expected in zip(run(32), run(16)):
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("end", [8, 16, 24])
def test_seed_forward_once_and_keep_high_half(end):
  shape = (128, 4096)
  (q, k, v, _), _ = _inputs(*shape, 72, 72)
  # Repeat the same pattern at the next DMA. Only the first occurrence
  # can discard the previous accumulator. A full high half sets bit 31.
  pos = jnp.arange(shape[1])
  live = (pos < end * 128) & (pos % 2048 >= 17)
  ids = sk.SegmentIds(jnp.ones(128, jnp.int32), jnp.where(live, 1, -1))

  def run(grouped):
    cfg = _config(
        72, max_logit_const=None, block_kv=2048,
        fwd_segment_schedule=True, fwd_pack_rowsum=True,
        fwd_align_subtiles=True, fwd_coalesce_subtiles=grouped,
        fwd_q_layout=sk.QKVLayout.HEAD_DIM_MINOR,
    )
    kernel = sk.make_splash_mha_single_device(
        sk.mask_lib.FullMask(shape), config=cfg, save_residuals=True
    )
    out, stats = kernel(q, k, v, ids)
    return out, stats["logsumexp"], stats["max_logits"]

  for actual, expected in zip(run(True), run(False)):
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("n", [1, 2, 6, 8])
def test_schedule_preserves_matches_and_empty_rows(n):
  qs = jnp.repeat(jnp.array([-1, 0, 1, 257], jnp.int32), 128)
  ks = jnp.repeat(
      jnp.array([1000] * n + [1] + [300] * (n - 1) + [-1] * n + [257] * n), 128
  )
  info = _schedule(qs, ks, jnp.zeros((2, qs.size)), n=n)
  count = int(info.num_active_blocks[0])
  rows, cols, kinds = [
      np.asarray(a)[:count]
      for a in (info.active_rows, info.active_cols, info.block_mask)
  ]
  # With eight subtiles the compact six-bit skip encoding is disabled.
  # In [1, 300], 257 can collide with 1 at coarse block granularity.
  extra = [(1, 3)] if n == 8 else []
  assert list(zip(rows, cols)) == [(0, 0), (1, 2), *extra, (2, 0), (3, 3)]
  assert kinds[0] == 0
  assert (int(kinds[1]) & 255) == (1 | (((1 << n) - 2) << 2) if n <= 6 else 1)
  assert np.all(info.active_rows[count:] == -1)


def test_vmap_union_includes_unsafe_lse():
  qs = jnp.array([[1] * 128 + [3] * 128, [2] * 128 + [3] * 128])
  ks = jnp.tile(jnp.repeat(jnp.arange(1, 4), 256), (2, 1))
  lse = jnp.zeros((2, 2, 256)).at[0, 1, 255].set(sk.base.DEFAULT_MASK_VALUE)
  schedule = jax.jit(jax.vmap(_schedule, out_axes=None))(qs, ks, lse)
  count = int(schedule.num_active_blocks[0])
  np.testing.assert_array_equal(schedule.active_rows[:count], [0, 0, 1, 1, 2])
  np.testing.assert_array_equal(schedule.active_cols[:count], [0, 1, 0, 1, 1])
  np.testing.assert_array_equal(schedule.block_mask[:count], 1)


def test_compacted_slots_rotate_across_large_gaps():
  # Absolute j % 3 would use slot 0 for each of these consecutive visits.
  ids = sk.SegmentIds(
      jnp.ones(128, jnp.int32),
      jnp.repeat(jnp.array([1, 2, 2, 1, 3, 3, 1, 4, 4, 1]), 256),
  )
  info = sk._segment_dkv_schedule(
      sk.MaskInfo(*([None] * 7)),
      ids,
      jnp.zeros((1, 128)),
      bq=128,
      bkv=256,
      bkv_compute=128,
      skip_subtiles=True,
      compact_rows=True,
  )
  assert int(info.num_active_blocks[0]) == 4
  np.testing.assert_array_equal(info.active_rows[:4], [0, 3, 6, 9])
  np.testing.assert_array_equal(info.active_cols[:4] & 3, [0, 1, 2, 0])


@pytest.mark.parametrize("compute", [128, 256])
@pytest.mark.parametrize("pv_rowsum", [False, True])
@pytest.mark.parametrize("fwd_pipeline", [False, True])
@pytest.mark.parametrize("pack_rowsum", [False, True])
def test_online_forward_with_deferred_dkv_transpose(
    compute, pv_rowsum, fwd_pipeline, pack_rowsum
):
  shape = (256, 1024)
  arrays, ids = _inputs(*shape, 72, 96)
  q, k, v, do = arrays
  config = _config(
      72,
      max_logit_const=None,
      fwd_segment_schedule=True,
      fwd_pv_rowsum=pv_rowsum,
      fwd_carry=fwd_pipeline,
      fwd_pack_rowsum=pack_rowsum,
      compact_stats_output=fwd_pipeline,
      omit_unused_max_logits=fwd_pipeline,
      fwd_q_layout=(sk.QKVLayout.HEAD_DIM_MINOR if fwd_pipeline else None),
      use_experimental_scheduler=fwd_pipeline,
      block_kv_dkv_compute=compute,
      bwd_segment_schedule=True,
      bwd_compact_rows=True,
      bwd_skip_disjoint_subtiles=True,
      bwd_defer_transpose=True,
      bwd_fold_scale=True,
  )
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask(shape), config=config
  )
  out, pb = jax.vjp(lambda q, k, v: kernel(q, k, v, ids), q, k, v)
  expected, _, *derivatives = _oracle(
      *arrays, ids, np.ones(shape, bool), config
  )
  for actual, reference in zip((out, *pb(do)), (expected, *derivatives)):
    error = np.linalg.norm(np.asarray(actual, np.float64) - reference)
    assert error < 0.01 * np.linalg.norm(reference)


@pytest.mark.parametrize("n", [2, 8])
def test_no_matching_ids_zero_all_gradients(n):
  arrays, _ = _inputs(256, 1024, 72, 96)
  q, k, v, do = arrays
  ids = sk.SegmentIds(jnp.ones(256, jnp.int32), -jnp.ones(1024, jnp.int32))
  config = _config(
      72,
      block_kv_dkv=128 * n,
      bwd_segment_schedule=True,
      bwd_compact_rows=True,
      bwd_defer_transpose=True,
      bwd_fold_scale=True,
      bwd_skip_disjoint_subtiles=True,
  )
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask((256, 1024)), config=config
  )
  res = (
      q,
      k,
      v,
      ids,
      None,
      jnp.zeros_like(do),
      jnp.full(q.shape[:2], -jnp.inf),
      kernel.dkv_mask_info,
  )
  gradients = sk._splash_attention_bwd(res=res, grads=do, **kernel.kwargs)[2:5]
  for gradient in gradients:
    np.testing.assert_array_equal(np.asarray(gradient), 0)


@pytest.mark.parametrize(
    "variant",
    ["schedule_only", "schedule_unfused", "packed_aligned", "carry", "cs"],
)
def test_fully_masked_query_in_live_tile_zero_output_and_gradients(variant):
  shape = (128, 1024)
  h, q_len, kv_len, dim = 2, *shape, 72
  q = jnp.zeros((h, q_len, dim), jnp.bfloat16)
  k = jnp.zeros((h, kv_len, dim), jnp.bfloat16)
  v = jnp.ones((h, kv_len, dim), jnp.bfloat16)
  do = jnp.zeros((h, q_len, dim), jnp.bfloat16).at[:, 0, :].set(1.0)
  ids = sk.SegmentIds(
      jnp.ones(q_len, jnp.int32).at[0].set(2),
      jnp.ones(kv_len, jnp.int32),
  )
  if variant in ("schedule_only", "schedule_unfused"):
    config = sk.SplashConfig(
        block_q=128,
        block_kv=1024,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=1024,
        block_kv_dkv_compute=128,
        max_logit_const=None,
        fuse_reciprocal=variant == "schedule_only",
        fwd_segment_schedule=True,
        bwd_segment_schedule=True,
        interpret=jax.default_backend() == "cpu",
    )
  else:
    config = _config(
        dim,
        max_logit_const=None,
        block_kv=1024,
        block_kv_compute=128,
        block_kv_dkv=1024,
        block_kv_dkv_compute=128,
        fwd_segment_schedule=True,
        fwd_pack_rowsum=variant in ("packed_aligned", "carry"),
        fwd_align_subtiles=variant in ("packed_aligned", "carry"),
        fwd_coalesce_subtiles=variant == "carry",
        fwd_carry=variant == "carry",
        use_cauchy_schwarz_softmax=variant == "cs",
        bwd_segment_schedule=True,
        bwd_compact_rows=True,
        bwd_defer_transpose=True,
        bwd_fold_scale=True,
        bwd_skip_disjoint_subtiles=True,
    )
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask(shape), config=config, save_residuals=True
  )
  (out, stats), pb = jax.vjp(lambda q, k, v: kernel(q, k, v, ids), q, k, v)
  dq, dk, dv = pb((do, jax.tree.map(jnp.zeros_like, stats)))
  np.testing.assert_array_equal(np.asarray(out[:, 0]), 0)
  np.testing.assert_array_equal(np.asarray(out[:, 1:]), 1)
  assert np.all(np.isneginf(np.asarray(stats["logsumexp"])[:, 0]))
  for grad in (dq, dk, dv):
    np.testing.assert_array_equal(np.asarray(grad), 0)


def test_opt_in_gating_legacy_fallback_and_enabled_paths(monkeypatch):
  """Unset and disabled configs stay on legacy paths; opt-in runs both."""
  shape = (256, 1024)
  qs, ks = splash_segments.make_segment_ids(1, *shape, "mixed_256k")
  ids = sk.SegmentIds(qs[0], ks[0])
  arrays, _ = _inputs(*shape, 72, 72)
  q, k, v, do = arrays
  unused = ~np.isin(np.asarray(ids.kv), np.asarray(ids.q))

  calls = {"fwd_refine": 0, "fwd_align": 0, "bwd_schedule": 0}
  orig_refine = sk._refine_mask_info_with_segments
  orig_bwd_schedule = sk._segment_dkv_schedule

  def tracked_refine(*args, **kwargs):
    calls["fwd_refine"] += 1
    if kwargs.get("align_subtiles", False):
      calls["fwd_align"] += 1
    return orig_refine(*args, **kwargs)

  def tracked_bwd_schedule(*args, **kwargs):
    calls["bwd_schedule"] += 1
    return orig_bwd_schedule(*args, **kwargs)

  monkeypatch.setattr(sk, "_refine_mask_info_with_segments", tracked_refine)
  monkeypatch.setattr(sk, "_segment_dkv_schedule", tracked_bwd_schedule)

  base_cfg = _config(
      72,
      max_logit_const=None,
      block_kv=1024,
      block_kv_compute=128,
      block_kv_dkv=256,
      block_kv_dkv_compute=128,
  )
  assert base_cfg.fwd_segment_schedule is False
  assert base_cfg.bwd_segment_schedule is False
  expected, _, *derivatives = _oracle(
      *arrays, ids, np.ones(shape, bool), base_cfg
  )

  cases = [
      ("unset", base_cfg, False, False, False),
      (
          "explicit_disabled",
          _config(
              72,
              max_logit_const=None,
              block_kv=1024,
              block_kv_compute=128,
              block_kv_dkv=256,
              block_kv_dkv_compute=128,
              fwd_segment_schedule=False,
              fwd_pack_rowsum=False,
              fwd_align_subtiles=False,
              fwd_coalesce_subtiles=False,
              bwd_segment_schedule=False,
              bwd_compact_rows=False,
              bwd_defer_transpose=False,
              bwd_fold_scale=False,
              bwd_skip_disjoint_subtiles=False,
          ),
          False,
          False,
          False,
      ),
      (
          "disabled_with_subflags",
          _config(
              72,
              max_logit_const=None,
              block_kv=1024,
              block_kv_compute=128,
              block_kv_dkv=256,
              block_kv_dkv_compute=128,
              fwd_segment_schedule=False,
              fwd_pack_rowsum=True,
              fwd_align_subtiles=True,
              bwd_segment_schedule=False,
              bwd_compact_rows=True,
          ),
          False,
          False,
          False,
      ),
      (
          "enabled_schedule_only",
          _config(
              72,
              max_logit_const=None,
              block_kv=1024,
              block_kv_compute=128,
              block_kv_dkv=256,
              block_kv_dkv_compute=128,
              fwd_segment_schedule=True,
              bwd_segment_schedule=True,
          ),
          True,
          False,
          True,
      ),
      (
          "enabled_full_opt",
          _config(
              72,
              max_logit_const=None,
              block_kv=1024,
              block_kv_compute=128,
              block_kv_dkv=256,
              block_kv_dkv_compute=128,
              fwd_segment_schedule=True,
              fwd_pack_rowsum=True,
              fwd_align_subtiles=True,
              fwd_coalesce_subtiles=True,
              bwd_segment_schedule=True,
              bwd_compact_rows=True,
              bwd_defer_transpose=True,
              bwd_fold_scale=True,
              bwd_skip_disjoint_subtiles=True,
          ),
          True,
          True,
          True,
      ),
  ]

  for label, cfg, expect_fwd, expect_align, expect_bwd in cases:
    calls["fwd_refine"] = 0
    calls["fwd_align"] = 0
    calls["bwd_schedule"] = 0
    kernel = sk.make_splash_mha_single_device(
        sk.mask_lib.FullMask(shape), config=cfg
    )
    out, pb = jax.vjp(lambda q, k, v: kernel(q, k, v, ids), q, k, v)
    grads = pb(do)
    assert (calls["fwd_refine"] > 0) is expect_fwd, f"{label}: {calls}"
    assert (calls["fwd_align"] > 0) is expect_align, f"{label}: {calls}"
    assert (calls["bwd_schedule"] > 0) is expect_bwd, f"{label}: {calls}"
    for actual, reference in zip((out, *grads), (expected, *derivatives)):
      error = np.linalg.norm(np.asarray(actual, np.float64) - reference)
      assert error < 0.01 * np.linalg.norm(reference), label
    for grad in grads[1:]:
      np.testing.assert_array_equal(np.asarray(grad)[:, unused], 0)


def test_dq_reduction_steps_interpret_guard(monkeypatch):
  shape = (256, 1024)
  arrays, ids = _inputs(*shape, 72, 72)
  q, k, v, do = arrays
  cfg = _config(
      72,
      max_logit_const=None,
      bwd_segment_schedule=True,
      interpret=True,
  )
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask(shape), config=cfg
  )
  monkeypatch.setattr(jax, "__version_info__", (0, 11, 1))
  monkeypatch.setattr(jax, "__version__", "0.11.1")
  _, pb = jax.vjp(lambda q, k, v: kernel(q, k, v, ids), q, k, v)
  with pytest.raises(ValueError, match="JAX >= 0.12.1"):
    pb(do)

  # Existing callers with new schedules disabled must not raise even with
  # explicit dq_reduction_steps=3 and >= 4 KV tiles under interpret=True.
  for extra in ({}, _EXPLICIT_ALL_OFF_FLAGS):
    legacy_cfg = sk.SplashConfig(
        block_q=128,
        block_kv=1024,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        dq_reduction_steps=3,
        softmax_scale=72**-0.5,
        use_base2_exp=False,
        interpret=True,
        **extra,
    )
    legacy_kernel = sk.make_splash_mha_single_device(
        sk.mask_lib.FullMask(shape), config=legacy_cfg
    )
    _, legacy_pb = jax.vjp(
        lambda q, k, v: legacy_kernel(q, k, v, ids), q, k, v
    )
    dq, dk, dv = legacy_pb(do)
    assert np.all(np.isfinite(np.asarray(dq)))
    assert np.all(np.isfinite(np.asarray(dk)))
    assert np.all(np.isfinite(np.asarray(dv)))


def test_range_overlap_with_holes_and_unsafe_lse():
  # The range [-7, -1] admits -4 as a false positive. The unsafe second
  # query tile must be kept for all heads, even for disjoint ID ranges.
  ids = sk.SegmentIds(
      jnp.array([-7, -1] * 64 + [8] * 128),
      jnp.repeat(jnp.array([-4, -7, 0, 17]), 128),
  )
  info = sk._segment_dkv_schedule(
      sk.MaskInfo(*([None] * 7)),
      ids,
      jnp.zeros((2, 256)).at[1, 128].set(sk.base.DEFAULT_MASK_VALUE),
      bq=128,
      bkv=256,
      bkv_compute=128,
      skip_subtiles=True,
      compact_rows=True,
  )
  assert int(info.num_active_blocks[0]) == 3
  np.testing.assert_array_equal(info.active_rows[:3], [0, 0, 1])
  np.testing.assert_array_equal(info.active_cols[:3] >> 2, [0, 1, 1])
  np.testing.assert_array_equal(info.block_mask[:3], 1)


@pytest.mark.parametrize("case", ["repeated", "spread"])
def test_sorted_segments_restore_query_and_kv_order(case):
  shape = (512, 4096)
  ids = sk.SegmentIds(
      *(x[0] for x in splash_segments.make_segment_ids(1, *shape, case))
  )
  arrays, _ = _inputs(*shape, 72, 96)
  q, k, v, do = arrays
  config = _config(
      72,
      max_logit_const=None,
      bwd_segment_schedule=True,
      bwd_compact_rows=True,
      bwd_defer_transpose=True,
      bwd_fold_scale=True,
      bwd_skip_disjoint_subtiles=True,
      bwd_sort_segments=True,
  )
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask(shape), config=config
  )
  _, pb = jax.vjp(lambda q, k, v: kernel(q, k, v, ids), q, k, v)
  _, _, *derivatives = _oracle(*arrays, ids, np.ones(shape, bool), config)
  for actual, reference in zip(pb(do), derivatives):
    error = np.linalg.norm(np.asarray(actual, np.float64) - reference)
    assert error < 0.01 * np.linalg.norm(reference)


@pytest.mark.parametrize("mode", ["causal", "sparse", "mqa", "gqa", "no_ids"])
def test_ineligible_masks_and_heads_keep_original_schedule(mode, monkeypatch):
  def unexpected_schedule(*args, **kwargs):
    raise AssertionError("segment grid must be disabled for this workload")

  monkeypatch.setattr(sk, "_segment_dkv_schedule", unexpected_schedule)
  shape = (256, 512)
  arrays, ids = _inputs(*shape, 72, 72, mode)
  q, k, v, do = arrays
  mask = np.ones(shape, dtype=bool)
  if mode == "causal":
    mask = np.tril(mask)
    ids = sk.SegmentIds(ids.kv[:256], ids.kv)
  elif mode == "sparse":
    mask = np.arange(256)[:, None] // 128 == np.arange(512)[None, :] // 256
  elif mode == "no_ids":
    ids = None
  factory = (
      sk.make_splash_mqa_single_device
      if mode == "mqa"
      else sk.make_splash_mha_single_device
  )
  cfg = _config(
      72,
      bwd_segment_schedule=True,
      bwd_compact_rows=True,
      bwd_defer_transpose=True,
      bwd_fold_scale=True,
      bwd_skip_disjoint_subtiles=True,
      bwd_sort_segments=True,
  )
  kernel = factory(mask, config=cfg)
  _, pb = jax.vjp(lambda q, k, v: kernel(q, k, v, ids), q, k, v)
  _, _, *derivatives = _oracle(*arrays, ids, mask, cfg)
  for actual, reference in zip(pb(do), derivatives):
    error = np.linalg.norm(np.asarray(actual, np.float64) - reference)
    assert error < 0.01 * np.linalg.norm(reference)


@pytest.mark.parametrize("n", [6, 7, 8])
def test_compact_outer_subtiles_and_empty_queries(n):
  # Only the first and last subtiles have any matches. Empty queries
  # share a tile with live queries and must still give exactly zero dQ.
  shape = (256, 256 * n)
  arrays, _ = _inputs(*shape, 72, 96)
  q, k, v, do = arrays
  ids = sk.SegmentIds(
      jnp.repeat(jnp.array([7, 8, -3, 8]), 64),
      jnp.repeat(jnp.array([7] + [0] * (n - 2) + [-3] + [0] * n), 128),
  )
  cfg = _config(
      72,
      block_kv_dkv=128 * n,
      bwd_segment_schedule=True,
      bwd_compact_rows=True,
      bwd_defer_transpose=True,
      bwd_fold_scale=True,
      bwd_skip_disjoint_subtiles=True,
  )
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask(shape), config=cfg
  )
  clean = sk.SegmentIds(jnp.where(ids.q == 8, 7, ids.q), ids.kv)
  out, lse, *_ = _oracle(*arrays, clean, np.ones(shape, bool), cfg)
  live = ids.q != 8
  out = jnp.where(live[None, :, None], jnp.asarray(out, q.dtype), 0)
  lse = jnp.where(live, jnp.asarray(lse, jnp.float32) * sk.LOG2E, -jnp.inf)
  res = (q, k, v, ids, None, out, lse, kernel.dkv_mask_info)
  grads = sk._splash_attention_bwd(res=res, grads=do, **kernel.kwargs)[2:5]
  masked_do = jnp.where(live[None, :, None], do, 0)
  _, _, *expected = _oracle(
      q, k, v, masked_do, clean, np.ones(shape, bool), cfg
  )
  for actual, reference in zip(grads, expected):
    error = np.linalg.norm(np.asarray(actual, np.float64) - reference)
    assert error < 0.01 * np.linalg.norm(reference)
  np.testing.assert_array_equal(np.asarray(grads[0])[:, ~np.asarray(live)], 0)
  for grad in grads[1:]:
    np.testing.assert_array_equal(
        np.asarray(grad)[:, np.asarray(ids.kv == 0)], 0
    )


def test_wide_vmap_union_with_unsafe_lse():
  def schedule(q, kv, lse):
    return sk._segment_dkv_schedule(
        sk.MaskInfo(*([None] * 7)),
        sk.SegmentIds(q, kv),
        lse,
        bq=128,
        bkv=1024,
        bkv_compute=128,
        skip_subtiles=True,
        compact_rows=True,
    )

  qs = jnp.repeat(jnp.array([[1, 3], [8, 3]]), 128, axis=1)
  ks = jnp.tile(jnp.repeat(jnp.arange(1, 9), 128), (2, 1))
  lse = jnp.zeros((2, 2, 256)).at[0, 1, 255].set(sk.base.DEFAULT_MASK_VALUE)
  info = jax.jit(jax.vmap(schedule, out_axes=None))(qs, ks, lse)
  np.testing.assert_array_equal(info.block_mask, [(0b01111110 << 2) | 1, 1])


@pytest.mark.parametrize("n", [2, 16])
def test_forward_prunes_coarse_collision_and_preserves_high_bit(n):
  # ID 257 collides with 1 modulo 256. The coarse range [1, 513] also
  # contains 257, yet no individual subtile in the first block can match.
  # The only match in the second block is the last subtile (bit 31 for n=16).
  ids = sk.SegmentIds(
      jnp.full((128,), 257, jnp.int32),
      jnp.repeat(jnp.array([1] + [513] * (2 * n - 2) + [257]), 128),
  )
  info, first, last, states = sk._refine_mask_info_with_segments(
      sk.MaskInfo(*([None] * 7)),
      ids,
      q_blocks=1,
      kv_blocks=2,
      bq=128,
      bkv=128 * n,
      bkv_compute=128,
      keep_empty_rows=True,
  )
  assert int(info.num_active_blocks[0]) == 1
  assert int(info.active_cols[0]) == 1
  assert int(states[0]) & 0xFFFFFFFF == 2 << (2 * (n - 1))
  assert first[0] and last[0]


def test_forward_subtile_union_preserves_empty_rows():
  def schedule(q, kv):
    return sk._refine_mask_info_with_segments(
        sk.MaskInfo(*([None] * 7)),
        sk.SegmentIds(q, kv),
        q_blocks=2,
        kv_blocks=2,
        bq=128,
        bkv=256,
        bkv_compute=128,
        keep_empty_rows=True,
    )

  qs = jnp.repeat(jnp.array([[1, 5], [4, 5]]), 128, axis=1)
  ks = jnp.tile(jnp.repeat(jnp.arange(1, 5), 128), (2, 1))
  info, _, _, states = jax.jit(jax.vmap(schedule, out_axes=None))(qs, ks)
  assert int(info.num_active_blocks[0]) == 3
  np.testing.assert_array_equal(info.active_rows[:3], [0, 0, 1])
  np.testing.assert_array_equal(info.active_cols[:3], [0, 1, 0])
  np.testing.assert_array_equal(states[:3], [1, 4, 0])


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 8])
def test_coalesce_respects_skip_bits_and_tail(n):
  # Start runs at odd offsets and exercise 4, 2, 1 as well as a skipped tail.
  kv_len = math.lcm(256, 128 * n) * math.ceil(3 * n * 128 / math.lcm(256, 128 * n))
  shape = (256, kv_len)
  arrays, _ = _inputs(*shape, 72, 96)
  q, k, v, do = arrays
  runs = [[2, 1, 1, 1, 1, 1, 1, 1], [1, 1, 2, 1, 1, 2, 1, 2], [2] * 8]
  active_kv = np.asarray(runs, np.int32)[:, :n].ravel().repeat(128)
  kv = np.full(kv_len, -1, np.int32)
  kv[:active_kv.size] = active_kv
  # Keep some partial subtiles to verify that merging does not bypass masking.
  kv[:active_kv.size:31] = 2
  ids = sk.SegmentIds(jnp.ones(shape[0], jnp.int32), jnp.asarray(kv))
  cfg = _config(
      72, max_logit_const=None, block_kv=128, block_kv_dkv=128 * n,
      bwd_segment_schedule=True, bwd_compact_rows=True,
      bwd_skip_disjoint_subtiles=True, bwd_defer_transpose=True,
      bwd_fold_scale=True, bwd_coalesce_subtiles=True,
  )
  kernel = sk.make_splash_mha_single_device(sk.mask_lib.FullMask(shape), config=cfg)
  _, pullback = jax.vjp(lambda a, b, c: kernel(a, b, c, ids), q, k, v)
  grads = pullback(do)
  _, _, *expected = _oracle(*arrays, ids, np.ones(shape, bool), cfg)
  for actual, reference in zip(grads, expected):
    error = np.linalg.norm(np.asarray(actual, np.float64) - reference)
    assert error < 0.01 * np.linalg.norm(reference)
  for grad in grads[1:]:
    np.testing.assert_array_equal(np.asarray(grad)[:, kv == 2], 0)


def test_folded_mask_zeros_masked_pairs_even_with_extreme_finite_lse():
  # Masked pairs must retain zero probability even if an extreme finite LSE is
  # supplied directly, and empty-LSE rows must zero out matched pairs too.
  shape = (128, 1024)
  cfg = _config(
      72, max_logit_const=None, block_kv_dkv=1024,
      bwd_segment_schedule=True, bwd_compact_rows=True,
      bwd_skip_disjoint_subtiles=True, bwd_defer_transpose=True,
      bwd_fold_scale=True, bwd_coalesce_subtiles=True,
  )
  kernel = sk.make_splash_mha_single_device(sk.mask_lib.FullMask(shape), config=cfg)
  (q, k, v, do), _ = _inputs(*shape, 72, 72)
  ids = sk.SegmentIds(
      jnp.ones(128, jnp.int32).at[0].set(-1), jnp.ones(1024, jnp.int32)
  )
  lse = jnp.full(q.shape[:2], -jnp.inf).at[:, 0].set(sk.base.DEFAULT_MASK_VALUE)
  res = (q, k, v, ids, None, jnp.zeros_like(do), lse, kernel.dkv_mask_info)
  dq, dk, dv = sk._splash_attention_bwd(res=res, grads=do, **kernel.kwargs)[2:5]
  for grad in (dq, dk, dv):
    np.testing.assert_array_equal(np.asarray(grad), 0)


@pytest.mark.parametrize("rowsum", [False, True])
def test_forward_scans_partial_then_high_full_bit(rowsum):
  shape = (128, 2048)
  cfg = _config(
      72, max_logit_const=None, block_kv=2048,
      fwd_segment_schedule=True, fwd_pv_rowsum=rowsum,
      fwd_kv_unroll=False,
  )
  kernel = sk.make_splash_mha_single_device(sk.mask_lib.FullMask(shape), config=cfg)
  arrays, _ = _inputs(*shape, 72, 72)
  q, k, v, _ = arrays
  kv = jnp.full(2048, -1, jnp.int32).at[256:320].set(1).at[-128:].set(1)
  ids = sk.SegmentIds(jnp.ones(128, jnp.int32), kv)
  output = kernel(q, k, v, ids)
  expected, *_ = _oracle(*arrays, ids, np.ones(shape, bool), cfg)
  error = np.linalg.norm(np.asarray(output, np.float64) - expected)
  assert error < 0.01 * np.linalg.norm(expected)


@pytest.mark.parametrize("group,n", [(2, 2), (4, 5), (4, 8), (4, 3)])
def test_grouped_q_preserves_live_runs_and_dq_alias(group, n):
  # End of one byte and start of the next must never form a wider dot.
  # The first and fourth KV rows revisit dQ slot zero. Some neighbours in
  # the second visit have no live bits and must preserve the aliased value.
  shape = (1024, 5 * n * 128)
  arrays, _ = _inputs(*shape, 72, 96)
  q, k, v, do = arrays
  qs = jnp.repeat(jnp.array([0, 1, -1, 257, 4, 5, 6, 7]), 128)
  ks = np.full((5, n), 99, np.int32)
  ks[0, 0], ks[0, -1] = 1, 0
  ks[1, :2] = [-1, 4]
  ks[2, :2] = [5, 6]
  ks[3, -1] = 257
  ks[4, :] = 7
  ids = sk.SegmentIds(qs, jnp.asarray(ks.ravel().repeat(128)))
  cfg = _config(
      72, max_logit_const=None, block_kv=128, block_kv_dkv=128 * n,
      bwd_segment_schedule=True, bwd_compact_rows=True,
      bwd_skip_disjoint_subtiles=True, bwd_defer_transpose=True,
      bwd_fold_scale=True, bwd_coalesce_subtiles=True, bwd_q_group_size=group,
  )
  kernel = sk.make_splash_mha_single_device(sk.mask_lib.FullMask(shape), config=cfg)
  _, pb = jax.vjp(lambda a, b, c: kernel(a, b, c, ids), q, k, v)
  _, _, *expected = _oracle(*arrays, ids, np.ones(shape, bool), cfg)
  for actual, reference in zip(pb(do), expected):
    error = np.linalg.norm(np.asarray(actual, np.float64) - reference)
    assert error < 0.01 * np.linalg.norm(reference)


def test_grouped_q_high_bit_and_noop():
  def schedule(kv):
    ids = sk.SegmentIds(jnp.repeat(jnp.arange(4), 128), kv)
    return sk._segment_dkv_schedule(
        sk.MaskInfo(*([None] * 7)), ids, jnp.zeros((1, 512)),
        bq=128, bkv=1024, bkv_compute=128, skip_subtiles=True,
        compact_rows=True, q_group_size=4,
    )

  kv = jnp.full(2048, 9, jnp.int32)
  empty = schedule(kv)
  assert int(empty.num_active_blocks[0]) == 1
  assert int(empty.block_mask[0]) == 0
  high = schedule(kv.at[-1].set(3))
  assert int(high.num_active_blocks[0]) == 1
  assert int(high.active_rows[0]) == 1
  assert int(high.block_mask[0]) == -(1 << 31)


def test_explicit_mxu_requires_supported_schedule_and_tiles():
  assert _config(72).enable_explicit_mxu is False
  assert _config(72).bwd_mxu == "auto"
  assert _config(72).explicit_mxu_mode is None
  assert _config(72, bwd_mxu="pair").explicit_mxu_mode is None
  assert _config(72, enable_explicit_mxu=True).explicit_mxu_mode == "reuse"
  paired = _config(72, enable_explicit_mxu=True, bwd_mxu="pair")
  assert paired.explicit_mxu_mode == "pair"
  with pytest.raises(ValueError, match="Unknown backward MXU"):
    _config(72, bwd_mxu="unknown")
  arrays, ids = _inputs(128, 256, 72, 72)
  config = _config(72, enable_explicit_mxu=True, bwd_segment_schedule=True)
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask((128, 256)), config=config
  )

  def backward(q, k, v, do):
    _, pullback = jax.vjp(lambda a, b, c: kernel(a, b, c, ids), q, k, v)
    return pullback(do)

  with pytest.raises(ValueError, match="Explicit MXU requires"):
    jax.eval_shape(backward, *arrays)


def _mxu_mesh():
  if not hasattr(sk.pltpu, "matmul_push_rhs"):
    pytest.skip("JAX lacks the low-level TPU matmul API")
  return jax.sharding.AbstractMesh(
      (1,), ("x",),
      abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
  )


@pytest.mark.parametrize(
    "dims,mode,left,right,out,stages",
    [
        (sk.NN_DIM_NUMBERS, "reuse", (2048, 72), (72, 512), (2048, 512),
         [0, None]),
        (sk.NN_DIM_NUMBERS, "dual1024", (2048, 72), (72, 512), (2048, 512),
         [0, 0]),
        (sk.NT_DIM_NUMBERS, "dual", (1024, 1024), (72, 1024), (1024, 72),
         [0, 1, 0, 1]),
        (sk.TN_DIM_NUMBERS, "dual256", (512, 72), (512, 512), (72, 512),
         [0, 1]),
    ],
)
def test_explicit_mxu_schedule(dims, mode, left, right, out, stages):
  """Trace the BF16 pipeline without executing MXU primitives on the CPU."""
  with jax.sharding.use_abstract_mesh(_mxu_mesh()):
    graph = jax.make_jaxpr(lambda a, b: sk._explicit_dot(a, b, dims, mode))(
        jax.ShapeDtypeStruct(left, jnp.bfloat16),
        jax.ShapeDtypeStruct(right, jnp.bfloat16),
    )
  assert graph.out_avals[0].shape == out
  assert graph.out_avals[0].dtype == jnp.float32
  scopes = [
      e.params["jaxpr"] for e in graph.jaxpr.eqns
      if e.primitive.name == "run_scoped"
  ]
  ops = [e for scope in scopes for e in scope.eqns]
  pushes = [e.params for e in ops if e.primitive.name == "matmul_push_rhs"]
  assert [(p["mxu_index"], p["staging_register"]) for p in pushes] == [
      (unit, s) for s in stages if s is not None for unit in (0, 1)
  ]
  assert all(p["transpose"] == (dims == sk.NT_DIM_NUMBERS) for p in pushes)
  loads = [
      e.params["load_staged_rhs"] for e in ops
      if e.primitive.name == "matmul_acc_lhs"
  ]
  assert loads == [s for s in stages for _ in (0, 1)]
  pops = [e for e in ops if e.primitive.name == "matmul_pop"]
  assert len(pops) == (4 if dims == sk.NN_DIM_NUMBERS else 2)


def test_paired_mxu_dkv_preserves_widths_and_tail():
  with jax.sharding.use_abstract_mesh(_mxu_mesh()):
    scores = jax.ShapeDtypeStruct((1280, 512), jnp.bfloat16)
    dv, dk = jax.eval_shape(
        sk._paired_dkv, scores, scores,
        jax.ShapeDtypeStruct((128, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((72, 512), jnp.bfloat16),
    )
  assert dv.shape == (1280, 128)
  assert dk.shape == (1280, 72)
  assert dv.dtype == dk.dtype == jnp.float32


@pytest.mark.parametrize(
    "case",
    ["cs_full_mask", "cs_dynamic_grid_1d", "align_subtiles_online"],
)
def test_fwd_segment_schedule_respects_partial_subtiles_with_segment_mask_on_partial_only(
    case,
):
  shape = (256, 1024)
  nq, nk = shape
  arrays, ids = _inputs(nq, nk, 72, 72)
  q, k, v, do = arrays
  common = dict(
      max_logit_const=None,
      block_q=128,
      block_kv=1024,
      block_kv_compute=128,
      block_q_dkv=128,
      block_kv_dkv=256,
      block_kv_dkv_compute=128,
      q_layout=sk.QKVLayout.SEQ_MINOR,
      k_layout=sk.QKVLayout.SEQ_MINOR,
      v_layout=sk.QKVLayout.SEQ_MINOR,
      use_base2_exp=True,
      fwd_segment_schedule=True,
      segment_mask_on_partial_only=True,
      interpret=True,
  )
  if case == "align_subtiles_online":
    cfg = _config(
        72,
        **common,
        use_cauchy_schwarz_softmax=False,
        fwd_pack_rowsum=True,
        fwd_align_subtiles=True,
        fwd_coalesce_subtiles=True,
    )
  else:
    cfg = _config(
        72,
        **common,
        use_cauchy_schwarz_softmax=True,
        fwd_pv_rowsum=True,
    )

  expected, _, *derivatives = _oracle(
      *arrays, ids, np.ones(shape, bool), cfg
  )
  if case == "cs_dynamic_grid_1d":
    q_blocks = nq // cfg.block_q
    rows = jnp.arange(q_blocks, dtype=jnp.int32)
    cols = jnp.zeros((q_blocks,), dtype=jnp.int32)
    block_mask = jnp.full((q_blocks,), 2, dtype=jnp.int8)
    fwd_mask_info = sk.MaskInfo(
        mask_next=None,
        active_rows=rows,
        active_cols=cols,
        block_mask=block_mask,
        num_active_blocks=jnp.asarray([q_blocks], dtype=jnp.int32),
        partial_mask_blocks=None,
        q_sequence=None,
    )
    out = sk._splash_attention_fwd(
        fwd_mask_info=fwd_mask_info,
        dkv_mask_info=None,
        q=q,
        k=k,
        v=v,
        segment_ids=ids,
        sinks=None,
        save_residuals=False,
        mask_value=sk.base.DEFAULT_MASK_VALUE,
        is_mqa=False,
        config=cfg,
        mask_function=None,
        fwd_mask_sparsity=0.0,
        dkv_mask_sparsity=0.0,
    )[0]
    err = np.linalg.norm(np.asarray(out, np.float64) - expected)
    assert err < 0.01 * np.linalg.norm(expected), (
        f"{case}: rel_l2={err / np.linalg.norm(expected):.4f}"
    )
  else:
    kernel = sk.make_splash_mha_single_device(
        sk.mask_lib.FullMask(shape), config=cfg
    )
    out, pb = jax.vjp(lambda a, b, c: kernel(a, b, c, ids), q, k, v)
    grads = pb(do)
    for actual, reference in zip((out, *grads), (expected, *derivatives)):
      err = np.linalg.norm(np.asarray(actual, np.float64) - reference)
      assert err < 0.01 * np.linalg.norm(reference), (
          f"{case}: rel_l2={err / np.linalg.norm(reference):.4f}"
      )


_EXPLICIT_ALL_OFF_FLAGS = dict(
    fwd_segment_schedule=False,
    fwd_skip_disjoint_subtiles=False,
    bwd_segment_schedule=False,
    bwd_compact_rows=False,
    bwd_defer_transpose=False,
    bwd_sort_segments=False,
    bwd_fold_scale=False,
    bwd_coalesce_subtiles=False,
    fwd_pv_rowsum=False,
    bwd_q_group_size=1,
    bwd_mxu="auto",
    enable_explicit_mxu=False,
    fwd_carry=False,
    fwd_q_layout=None,
    fwd_pack_rowsum=False,
    fwd_align_subtiles=False,
    fwd_coalesce_subtiles=False,
    use_cauchy_schwarz_softmax=False,
)

_RELEASE_BASE_COMMIT = "2d3b6a34e06bb29c67afb86198c00a5a9899244e"
_RELEASE_KERNEL_RELPATH = (
    "tokamax/_src/ops/experimental/tpu/splash_attention/"
    "splash_attention_kernel.py"
)
_CACHED_RELEASE_BASE: dict[str, tuple[str, object]] = {}


def _load_release_base_kernel(commit: str = _RELEASE_BASE_COMMIT):
  """Loads the pinned release/v0.2 kernel and fails if it is unavailable."""
  cached = _CACHED_RELEASE_BASE.get(commit)
  if cached is not None:
    return cached
  try:
    resolved_sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"],
        stderr=subprocess.PIPE,
        text=True,
    ).strip()
    src = subprocess.check_output(
        ["git", "show", f"{resolved_sha}:{_RELEASE_KERNEL_RELPATH}"],
        stderr=subprocess.PIPE,
        text=True,
    )
  except (OSError, subprocess.CalledProcessError) as exc:
    stderr = getattr(exc, "stderr", "")
    raise RuntimeError(
        f"Failed to load mandatory release baseline {commit}:"
        f"{_RELEASE_KERNEL_RELPATH}. Ensure CI fetches the pinned base commit"
        f" before running legacy differential tests. Details: {stderr or exc}"
    ) from exc
  with tempfile.TemporaryDirectory() as tmpdir:
    path = f"{tmpdir}/release_base_splash_kernel.py"
    with open(path, "w") as f:
      f.write(src)
    spec = importlib.util.spec_from_file_location(
        f"_release_base_splash_kernel_{resolved_sha[:8]}", path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
  _CACHED_RELEASE_BASE[commit] = (resolved_sha, mod)
  print(
      f"[release-diff] loaded pinned base_sha={resolved_sha} "
      f"file={_RELEASE_KERNEL_RELPATH}",
      flush=True,
  )
  return resolved_sha, mod


def test_release_base_loader_fails_when_commit_missing():
  """Missing pinned release baseline must fail CI rather than silently skip."""
  with pytest.raises(RuntimeError, match="Failed to load mandatory release"):
    _load_release_base_kernel("0000000000000000000000000000000000000000")


def _finite_mask_oracle(q, k, v, do, ids, cfg, mask_value):
  """FP64 oracle honoring explicit finite mask_value semantics."""
  q64 = np.asarray(q, np.float64)
  k64 = np.asarray(k, np.float64)
  v64 = np.asarray(v, np.float64)
  do64 = np.asarray(do, np.float64)
  scale = 1.0 if cfg.softmax_scale is None else float(cfg.softmax_scale)
  logits = np.einsum("hqd,hkd->hqk", q64, k64) * scale
  if cfg.use_base2_exp:
    logits = logits * sk.LOG2E
  if ids is not None:
    mask = np.asarray(ids.q)[:, None] == np.asarray(ids.kv)[None, :]
    logits = np.where(mask[None, :, :], logits, float(mask_value))
  if cfg.max_logit_const is not None:
    m = np.full(
        logits.shape[:-1] + (1,),
        float(cfg.max_logit_const) * (sk.LOG2E if cfg.use_base2_exp else 1.0),
        dtype=np.float64,
    )
  else:
    m = np.max(logits, axis=-1, keepdims=True)
  shifted = logits - m
  p_unnorm = np.exp2(shifted) if cfg.use_base2_exp else np.exp(shifted)
  l = np.sum(p_unnorm, axis=-1, keepdims=True)
  p = p_unnorm / l
  lse = (m + (np.log2(l) if cfg.use_base2_exp else np.log(l)))[..., 0]
  max_out = m[..., 0]
  if cfg.use_base2_exp:
    lse = lse * sk.LOG2E_INV
    max_out = max_out * sk.LOG2E_INV
  out = np.einsum("hqk,hkd->hqd", p, v64)
  dv = np.einsum("hqk,hqd->hkd", p, do64)
  dp = np.einsum("hqd,hkd->hqk", do64, v64)
  di = np.sum(do64 * out, axis=-1, keepdims=True)
  ds = p * (dp - di) * scale
  dq = np.einsum("hqk,hkd->hqd", ds, k64)
  dk = np.einsum("hqk,hqd->hkd", ds, q64)
  return {
      "O": out,
      "LSE": lse,
      "MAX": max_out,
      "dQ": dq,
      "dK": dk,
      "dV": dv,
  }


def _run_mha_vjp(sk_mod, mask, cfg, q, k, v, do, ids, mask_value):
  kernel = sk_mod.make_splash_mha_single_device(
      mask, config=cfg, mask_value=mask_value, save_residuals=True
  )
  (out, stats), pb = jax.vjp(lambda a, b, c: kernel(a, b, c, ids), q, k, v)
  dq, dk, dv = pb((do, jax.tree.map(jnp.zeros_like, stats)))
  return {
      "O": np.asarray(out, np.float32),
      "LSE": np.asarray(stats["logsumexp"], np.float32),
      "MAX": np.asarray(stats["max_logits"], np.float32),
      "dQ": np.asarray(dq, np.float32),
      "dK": np.asarray(dk, np.float32),
      "dV": np.asarray(dv, np.float32),
  }


def test_legacy_all_off_preserves_finite_mask_value():
  """Preserves explicit finite mask_value on all-off and opt-in configs."""
  interpret = jax.default_backend() == "cpu"
  base_kw = dict(
      block_q=128,
      block_kv=1024,
      block_kv_compute=128,
      block_q_dkv=128,
      block_kv_dkv=128,
      block_kv_dkv_compute=128,
      softmax_scale=72**-0.5,
      use_base2_exp=False,
      interpret=interpret,
  )
  mask = sk.mask_lib.FullMask((128, 1024))
  ids = sk.SegmentIds(
      jnp.ones(128, jnp.int32),
      jnp.asarray(([2, 1] * 512), jnp.int32),
  )

  base_sha, base_sk = _load_release_base_kernel()

  # Deterministic mixed-row regression (mask_value = -1, -2, and default).
  q0 = jnp.zeros((2, 128, 72), jnp.bfloat16)
  k0 = jnp.zeros((2, 1024, 72), jnp.bfloat16)
  v0 = jnp.broadcast_to(
      jnp.asarray(([1.0, 0.0] * 512), jnp.bfloat16)[None, :, None],
      (2, 1024, 72),
  )
  do0 = jnp.ones((2, 128, 72), jnp.bfloat16)
  for mv, expected_val in (
      (-1.0, 0.26953125),
      (-2.0, 0.119140625),
      (sk.base.DEFAULT_MASK_VALUE, 0.0),
  ):
    omitted = _run_mha_vjp(
        sk, mask, sk.SplashConfig(**base_kw), q0, k0, v0, do0, ids, mv
    )
    explicit = _run_mha_vjp(
        sk,
        mask,
        sk.SplashConfig(**base_kw, **_EXPLICIT_ALL_OFF_FLAGS),
        q0,
        k0,
        v0,
        do0,
        ids,
        mv,
    )
    ref_base = _run_mha_vjp(
        base_sk, mask, base_sk.SplashConfig(**base_kw), q0, k0, v0, do0, ids, mv
    )
    for key in omitted:
      np.testing.assert_array_equal(omitted[key], explicit[key])
      np.testing.assert_array_equal(omitted[key], ref_base[key])
    # Exact bitwise parity vs release baseline is asserted above. Allow 1-2 BF16
    # ULPs for TPU hardware exp(-1)/exp(-2) rounding against the scalar value.
    tol = 0.0 if expected_val == 0.0 else 4e-3
    np.testing.assert_allclose(omitted["O"], expected_val, atol=tol, rtol=0)
    print(
        f"[release-diff] PASS base_sha={base_sha} case=deterministic_mixed_row"
        f" mask_value={mv} modes=(omitted,explicit_off)"
        f" tensors={tuple(ref_base.keys())}",
        flush=True,
    )

  # Random no-empty-rows regression comparing O, LSE, and dQ/dK/dV.
  rng = np.random.default_rng(37)
  q = jnp.asarray(0.2 * rng.standard_normal((2, 128, 72)), jnp.bfloat16)
  k = jnp.asarray(0.2 * rng.standard_normal((2, 1024, 72)), jnp.bfloat16)
  v = jnp.asarray(0.2 * rng.standard_normal((2, 1024, 72)), jnp.bfloat16)
  do = jnp.asarray(0.2 * rng.standard_normal((2, 128, 72)), jnp.bfloat16)

  for mv in (sk.base.DEFAULT_MASK_VALUE, -1.0):
    cfg_omitted = sk.SplashConfig(**base_kw)
    omitted = _run_mha_vjp(sk, mask, cfg_omitted, q, k, v, do, ids, mv)
    explicit = _run_mha_vjp(
        sk,
        mask,
        sk.SplashConfig(**base_kw, **_EXPLICIT_ALL_OFF_FLAGS),
        q,
        k,
        v,
        do,
        ids,
        mv,
    )
    oracle = _finite_mask_oracle(q, k, v, do, ids, cfg_omitted, mv)
    for key in omitted:
      np.testing.assert_array_equal(omitted[key], explicit[key])
      ref = oracle[key]
      err = np.linalg.norm(omitted[key].astype(np.float64) - ref)
      assert err < 0.01 * max(np.linalg.norm(ref), 1e-6), f"mv={mv} {key}"
    ref_base = _run_mha_vjp(
        base_sk, mask, base_sk.SplashConfig(**base_kw), q, k, v, do, ids, mv
    )
    for key in ref_base:
      np.testing.assert_array_equal(omitted[key], ref_base[key])
    print(
        f"[release-diff] PASS base_sha={base_sha} case=random_no_empty"
        f" mask_value={mv} modes=(omitted,explicit_off)"
        f" tensors={tuple(ref_base.keys())}",
        flush=True,
    )

  # Native layout (max_logit_const=0.0) with finite mask_value=-1.
  native_kw = dict(
      block_q=128,
      block_kv=1024,
      block_kv_compute=128,
      block_q_dkv=128,
      block_kv_dkv=256,
      block_kv_dkv_compute=128,
      q_layout=sk.QKVLayout.SEQ_MINOR,
      k_layout=sk.QKVLayout.SEQ_MINOR,
      v_layout=sk.QKVLayout.SEQ_MINOR,
      max_logit_const=0.0,
      use_base2_exp=True,
      combine_log2_scale=True,
      softmax_scale=72**-0.5,
      interpret=interpret,
  )
  nat_omitted = _run_mha_vjp(
      sk, mask, sk.SplashConfig(**native_kw), q, k, v, do, ids, -1.0
  )
  nat_explicit = _run_mha_vjp(
      sk,
      mask,
      sk.SplashConfig(**native_kw, **_EXPLICIT_ALL_OFF_FLAGS),
      q,
      k,
      v,
      do,
      ids,
      -1.0,
  )
  nat_oracle = _finite_mask_oracle(
      q, k, v, do, ids, sk.SplashConfig(**native_kw), -1.0
  )
  for key in nat_omitted:
    np.testing.assert_array_equal(nat_omitted[key], nat_explicit[key])
    ref = nat_oracle[key]
    err = np.linalg.norm(nat_omitted[key].astype(np.float64) - ref)
    assert err < 0.01 * max(np.linalg.norm(ref), 1e-6), f"native {key}"
  base_nat_kw = {
      **native_kw,
      "q_layout": base_sk.QKVLayout.SEQ_MINOR,
      "k_layout": base_sk.QKVLayout.SEQ_MINOR,
      "v_layout": base_sk.QKVLayout.SEQ_MINOR,
  }
  ref_nat = _run_mha_vjp(
      base_sk,
      mask,
      base_sk.SplashConfig(**base_nat_kw),
      q,
      k,
      v,
      do,
      ids,
      -1.0,
  )
  for key in ref_nat:
    np.testing.assert_array_equal(nat_omitted[key], ref_nat[key])
  print(
      f"[release-diff] PASS base_sha={base_sha} case=native_max_logit_0"
      f" mask_value=-1.0 modes=(omitted,explicit_off)"
      f" tensors={tuple(ref_nat.keys())}",
      flush=True,
  )

  # Enabling segment schedules with an explicit finite mask_value must not
  # prune blocks or discard mask_value.
  sched_cfg = sk.SplashConfig(
      **base_kw, fwd_segment_schedule=True, bwd_segment_schedule=True
  )
  sched_out = _run_mha_vjp(sk, mask, sched_cfg, q, k, v, do, ids, -1.0)
  ref_neg1 = _run_mha_vjp(
      sk, mask, sk.SplashConfig(**base_kw), q, k, v, do, ids, -1.0
  )
  for key in ref_neg1:
    np.testing.assert_array_equal(sched_out[key], ref_neg1[key])


@pytest.mark.parametrize(
    "case",
    [
        "dense",
        "packed_mixed",
        "empty_query_fused",
        "empty_query_unfused",
        "maxtext_512_bwd4096",
    ],
)
def test_legacy_all_off_matches_release_base_suite(case):
  """Differential check for omitted and explicitly disabled flags vs release."""
  interpret = jax.default_backend() == "cpu"
  base_sha, base_sk = _load_release_base_kernel()
  mv = sk.base.DEFAULT_MASK_VALUE

  if case in ("dense", "packed_mixed"):
    rng = np.random.default_rng(37)
    q = jnp.asarray(0.2 * rng.standard_normal((2, 128, 72)), jnp.bfloat16)
    k = jnp.asarray(0.2 * rng.standard_normal((2, 1024, 72)), jnp.bfloat16)
    v = jnp.asarray(0.2 * rng.standard_normal((2, 1024, 72)), jnp.bfloat16)
    do = jnp.asarray(0.2 * rng.standard_normal((2, 128, 72)), jnp.bfloat16)
    ids = (
        None
        if case == "dense"
        else sk.SegmentIds(
            jnp.ones(128, jnp.int32), jnp.asarray(([2, 1] * 512), jnp.int32)
        )
    )
    mask = sk.mask_lib.FullMask((128, 1024))
    cfg_kw = dict(
        block_q=128,
        block_kv=1024,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        softmax_scale=72**-0.5,
        use_base2_exp=False,
        interpret=interpret,
    )
  elif case in ("empty_query_fused", "empty_query_unfused"):
    q = jnp.zeros((2, 128, 72), jnp.bfloat16)
    k = jnp.zeros((2, 1024, 72), jnp.bfloat16)
    v = jnp.ones((2, 1024, 72), jnp.bfloat16)
    do = jnp.zeros((2, 128, 72), jnp.bfloat16).at[:, 0, :].set(1.0)
    ids = sk.SegmentIds(
        jnp.ones(128, jnp.int32).at[0].set(2),
        jnp.ones(1024, jnp.int32),
    )
    mask = sk.mask_lib.FullMask((128, 1024))
    cfg_kw = dict(
        block_q=128,
        block_kv=1024,
        block_kv_compute=128,
        block_q_dkv=128,
        block_kv_dkv=128,
        block_kv_dkv_compute=128,
        softmax_scale=72**-0.5,
        use_base2_exp=False,
        fuse_reciprocal=case == "empty_query_fused",
        interpret=interpret,
    )
  else:  # maxtext_512_bwd4096
    rng = np.random.default_rng(13)
    q = jnp.asarray(0.2 * rng.standard_normal((1, 1024, 72)), jnp.bfloat16)
    k = jnp.asarray(0.2 * rng.standard_normal((1, 4096, 72)), jnp.bfloat16)
    v = jnp.asarray(0.2 * rng.standard_normal((1, 4096, 72)), jnp.bfloat16)
    do = jnp.asarray(0.2 * rng.standard_normal((1, 1024, 72)), jnp.bfloat16)
    q_seg = jnp.concatenate(
        [jnp.full(256, 1), jnp.full(256, 2), jnp.full(512, 3)]
    ).astype(jnp.int32)
    kv_seg = jnp.concatenate([
        jnp.full(256, 1),
        jnp.full(256, 2),
        jnp.full(768, 3),
        jnp.full(512, 4),
        jnp.full(256, 1),
        jnp.full(768, 2),
        jnp.full(768, 5),
        jnp.full(512, 3),
    ]).astype(jnp.int32)
    ids = sk.SegmentIds(q_seg, kv_seg)
    mask = sk.mask_lib.FullMask((1024, 4096))
    cfg_kw = dict(
        block_q=512,
        block_kv=512,
        block_kv_compute=512,
        block_q_dkv=1024,
        block_kv_dkv=4096,
        block_kv_dkv_compute=512,
        q_layout=sk.QKVLayout.SEQ_MINOR,
        k_layout=sk.QKVLayout.SEQ_MINOR,
        v_layout=sk.QKVLayout.SEQ_MINOR,
        use_base2_exp=True,
        combine_log2_scale=True,
        softmax_scale=72**-0.5,
        segment_mask_on_partial_only=True,
        interpret=interpret,
    )

  cfg_omitted = sk.SplashConfig(**cfg_kw)
  cfg_explicit = sk.SplashConfig(**cfg_kw, **_EXPLICIT_ALL_OFF_FLAGS)
  omitted = _run_mha_vjp(sk, mask, cfg_omitted, q, k, v, do, ids, mv)
  explicit = _run_mha_vjp(sk, mask, cfg_explicit, q, k, v, do, ids, mv)
  for key in omitted:
    np.testing.assert_array_equal(omitted[key], explicit[key])

  if case in ("empty_query_fused", "empty_query_unfused"):
    # Legacy release behavior: finite mask_value yields O=1 and max|dV|=1 on
    # a single masked query in a live tile, with finite LSE.
    np.testing.assert_array_equal(omitted["O"][:, 0], 1.0)
    np.testing.assert_array_equal(omitted["O"][:, 1:], 1.0)
    assert np.all(np.isfinite(omitted["LSE"][:, 0]))
    np.testing.assert_allclose(np.max(np.abs(omitted["dV"])), 1.0, atol=1e-6)
  else:
    oracle = _finite_mask_oracle(q, k, v, do, ids, cfg_omitted, mv)
    for key in omitted:
      ref = oracle[key]
      err = np.linalg.norm(omitted[key].astype(np.float64) - ref)
      assert err < 0.01 * max(np.linalg.norm(ref), 1e-6), f"{case} {key}"

  base_cfg_kw = dict(cfg_kw)
  for layout_key in ("q_layout", "k_layout", "v_layout"):
    if layout_key in base_cfg_kw:
      base_cfg_kw[layout_key] = getattr(
          base_sk.QKVLayout, base_cfg_kw[layout_key].name
      )
  ref_base = _run_mha_vjp(
      base_sk, mask, base_sk.SplashConfig(**base_cfg_kw), q, k, v, do, ids, mv
  )
  for key in ref_base:
    np.testing.assert_array_equal(omitted[key], ref_base[key])
  print(
      f"[release-diff] PASS base_sha={base_sha} case={case}"
      f" modes=(omitted,explicit_off) tensors={tuple(ref_base.keys())}",
      flush=True,
  )


def test_fwd_skip_disjoint_subtiles_matches_baseline():
  h, s, d = 2, 1024, 72
  bq, bkv, bc = 256, 512, 128
  num_iters = bkv // bc
  rng = np.random.default_rng(42)
  q = jnp.asarray(0.2 * rng.standard_normal((h, s, d)), jnp.bfloat16)
  k = jnp.asarray(0.2 * rng.standard_normal((h, s, d)), jnp.bfloat16)
  v = jnp.asarray(0.2 * rng.standard_normal((h, s, d)), jnp.bfloat16)

  # Covers full tiles (kind=2), partial tiles with disjoint subtiles (kind=1 +
  # high skip bits), and partial tiles with all subtiles active (kind=1).
  seg = np.zeros((s,), dtype=np.int32)
  seg[0:640] = 1
  seg[640:700] = 2
  seg[768:832] = 3
  seg[832:900] = 4
  ids = sk.SegmentIds(
      q=jnp.asarray(np.where(seg != 0, seg, -1), dtype=jnp.int32),
      kv=jnp.asarray(seg, dtype=jnp.int32),
  )

  nq, nkv = s // bq, s // bkv
  size = nq * nkv
  q_raw = seg.reshape(nq, bq)
  kv_raw = seg.reshape(nkv, bkv)
  kv_sub = seg.reshape(nkv, num_iters, bc)
  active = np.zeros((nq, nkv), dtype=bool)
  full = np.zeros((nq, nkv), dtype=bool)
  for i in range(nq):
    qs = set(q_raw[i][q_raw[i] > 0].tolist())
    qh = len(qs) == 1 and bool(np.all(q_raw[i] > 0))
    for j in range(nkv):
      ks = set(kv_raw[j][kv_raw[j] > 0].tolist())
      kh = len(ks) == 1 and bool(np.all(kv_raw[j] > 0))
      if qs & ks:
        active[i, j] = True
      if qh and kh and qs == ks:
        full[i, j] = True
  coords = np.argwhere(active)
  count = int(coords.shape[0])
  indices = np.full((size, 2), -1, dtype=np.int32)
  indices[:count] = coords
  plain_u8 = np.zeros((size,), dtype=np.uint8)
  packed_u8 = np.zeros((size,), dtype=np.uint8)
  saw_skip_bit = False
  for idx in range(count):
    r, c = int(indices[idx, 0]), int(indices[idx, 1])
    if full[r, c]:
      plain_u8[idx] = 2
      packed_u8[idx] = 2
    else:
      plain_u8[idx] = 1
      val = 1
      qs = set(q_raw[r][q_raw[r] > 0].tolist())
      for t in range(num_iters):
        sub_pos = set(kv_sub[c, t][kv_sub[c, t] > 0].tolist())
        if not (qs & sub_pos):
          val |= 1 << (2 + t)
          saw_skip_bit = True
      packed_u8[idx] = val
  assert saw_skip_bit

  def make_mask(block_mask_u8):
    return sk.MaskInfo(
        mask_next=jnp.full((size,), -1, dtype=jnp.int8),
        active_rows=jnp.asarray(indices[:, 0], dtype=jnp.int32),
        active_cols=jnp.asarray(indices[:, 1], dtype=jnp.int32),
        block_mask=jnp.asarray(block_mask_u8.view(np.int8), dtype=jnp.int8),
        num_active_blocks=jnp.asarray([count], dtype=jnp.int32),
        partial_mask_blocks=None,
        q_sequence=None,
    )

  common = dict(
      block_q=bq,
      block_kv=bkv,
      block_kv_compute=bc,
      q_layout=sk.QKVLayout.SEQ_MINOR,
      k_layout=sk.QKVLayout.SEQ_MINOR,
      v_layout=sk.QKVLayout.SEQ_MINOR,
      use_experimental_scheduler=True,
      fwd_kv_unroll=True,
      segment_mask_on_partial_only=True,
      use_base2_exp=True,
      combine_log2_scale=True,
      fuse_reciprocal=True,
      softmax_scale=d**-0.5,
      interpret=True,
  )
  live_q = seg[None, :, None] > 0
  live_lse = seg[None, :] > 0

  for save_residuals in (False, True):
    cfg_base = sk.SplashConfig(**common, fwd_skip_disjoint_subtiles=False)
    cfg_skip = sk.SplashConfig(**common, fwd_skip_disjoint_subtiles=True)
    res_base = sk._splash_attention_forward(
        make_mask(plain_u8),
        q,
        k,
        v,
        ids,
        None,
        mask_value=sk.base.DEFAULT_MASK_VALUE,
        is_mqa=False,
        config=cfg_base,
        save_residuals=save_residuals,
        save_max_logits=False,
        mask_function=None,
        fwd_mask_sparsity=1.0,
    )
    res_skip = sk._splash_attention_forward(
        make_mask(packed_u8),
        q,
        k,
        v,
        ids,
        None,
        mask_value=sk.base.DEFAULT_MASK_VALUE,
        is_mqa=False,
        config=cfg_skip,
        save_residuals=save_residuals,
        save_max_logits=False,
        mask_function=None,
        fwd_mask_sparsity=1.0,
    )
    if save_residuals:
      out_base, stats_base = res_base
      out_skip, stats_skip = res_skip
      lse_base = stats_base["logsumexp"]
      lse_skip = stats_skip["logsumexp"]
      np.testing.assert_allclose(
          np.where(live_lse, np.asarray(lse_skip, np.float32), 0.0),
          np.where(live_lse, np.asarray(lse_base, np.float32), 0.0),
          atol=1e-6,
          rtol=0.0,
      )
    else:
      out_base, out_skip = res_base, res_skip
    np.testing.assert_allclose(
        np.where(live_q, np.asarray(out_skip, np.float32), 0.0),
        np.where(live_q, np.asarray(out_base, np.float32), 0.0),
        atol=1e-6,
        rtol=0.0,
    )

  # With plain 0/1/2 block_mask (no high bits set), enabling the flag must
  # match the legacy path cleanly.
  cfg_off = sk.SplashConfig(**common, fwd_skip_disjoint_subtiles=False)
  out_plain = sk._splash_attention_forward(
      make_mask(plain_u8),
      q,
      k,
      v,
      ids,
      None,
      mask_value=sk.base.DEFAULT_MASK_VALUE,
      is_mqa=False,
      config=cfg_off,
      save_residuals=False,
      save_max_logits=False,
      mask_function=None,
      fwd_mask_sparsity=1.0,
  )
  out_skip_plain = sk._splash_attention_forward(
      make_mask(plain_u8),
      q,
      k,
      v,
      ids,
      None,
      mask_value=sk.base.DEFAULT_MASK_VALUE,
      is_mqa=False,
      config=sk.SplashConfig(**common, fwd_skip_disjoint_subtiles=True),
      save_residuals=False,
      save_max_logits=False,
      mask_function=None,
      fwd_mask_sparsity=1.0,
  )
  np.testing.assert_allclose(
      np.where(live_q, np.asarray(out_skip_plain, np.float32), 0.0),
      np.where(live_q, np.asarray(out_plain, np.float32), 0.0),
      atol=1e-6,
      rtol=0.0,
  )
