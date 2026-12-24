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
"""Reproducible packed MHA workloads shared by timing and correctness tests."""

import jax
import jax.numpy as jnp
import numpy as np

CASES = ("mixed_256k", "short", "long", "spread", "repeated", "dense")


def make_segment_ids(
    batch_size: int,
    q_seq_len: int,
    kv_seq_len: int,
    segment_mode: str,
) -> tuple[jax.Array, jax.Array] | None:
  if segment_mode == "none":
    return None
  if not 0 < q_seq_len <= kv_seq_len:
    raise ValueError("Expected 0 < q_seq_len <= kv_seq_len for packed segments")
  if segment_mode not in CASES:
    raise ValueError(f"Unknown segment_mode: {segment_mode}")

  pos = np.arange(kv_seq_len, dtype=np.int32)
  if segment_mode == "dense":
    kv_seg = np.ones_like(pos)
  elif segment_mode == "short":
    kv_seg = pos // 96
  elif segment_mode == "long":
    kv_seg = (pos + 51) // 8191
  elif segment_mode == "repeated":
    # Non-contiguous runs and IDs which collide modulo 256.
    kv_seg = np.array([1, 257, 513, -1, 0, -257, 1025], np.int32)[
        (pos // 373) % 7
    ]
  elif segment_mode == "spread":
    kv_seg = pos // 1024
  else:
    kv_seg = _mixed_kv(kv_seq_len)

  start = min(q_seq_len, kv_seq_len - q_seq_len)
  q_seg = kv_seg[start : start + q_seq_len]
  if segment_mode == "spread":
    q_seg = kv_seg[
        np.arange(q_seq_len, dtype=np.int64) * kv_seq_len // q_seq_len
    ]
  q_seg_b = jnp.broadcast_to(
      jnp.asarray(q_seg)[None, :], (batch_size, q_seq_len)
  )
  kv_seg_b = jnp.broadcast_to(
      jnp.asarray(kv_seg)[None, :], (batch_size, kv_seq_len)
  )
  return q_seg_b, kv_seg_b


def _mixed_kv(kv_seq_len: int) -> np.ndarray:
  rng = np.random.default_rng(42)
  kv_seg = np.zeros(kv_seq_len, dtype=np.int32)
  pos, seg_id = 0, 1
  while pos < kv_seq_len:
    r = rng.random()
    if r < 0.72:
      raw = int(np.exp(rng.uniform(np.log(400), np.log(2560))))
    elif r < 0.89:
      raw = int(rng.uniform(3072, 10240))
    else:
      raw = int(rng.uniform(400, 1444))
    slen = int(np.clip((raw // 4) * 4, 400, 10240))
    if pos + slen > kv_seq_len:
      break
    kv_seg[pos : pos + slen] = seg_id
    pos += slen
    seg_id += 1

  return kv_seg
