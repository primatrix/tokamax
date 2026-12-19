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

"""Time a complete single-device BF16 MHA pullback on identical saved inputs."""

import argparse
import collections
import dataclasses
import gzip
import json
from pathlib import Path
import re
import tempfile
import time
import traceback

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_kernel as sk
from tokamax.experimental.utils.tuning.tpu import splash_segments

_FAST_SKIP = dict(bwd_scale_after_dot=True, bwd_skip_disjoint_subtiles=True)
_FOLD = dict(**_FAST_SKIP, bwd_defer_transpose=True, bwd_fold_scale=True)
_VARIANTS = {
    "baseline": {},
    "sparse": {},
    "skip": dict(bwd_skip_disjoint_subtiles=True),
    "compact": {},
    "compact_skip": dict(bwd_skip_disjoint_subtiles=True),
    "compact_fast_skip": _FAST_SKIP,
    "compact_defer": dict(**_FAST_SKIP, bwd_defer_transpose=True),
    "compact_sorted": dict(
        **_FAST_SKIP, bwd_defer_transpose=True, bwd_sort_segments=True
    ),
    "compact_fold": _FOLD,
    "compact_coalesce": dict(**_FOLD, bwd_coalesce_subtiles=True),
    "compact_q2": dict(**_FOLD, bwd_coalesce_subtiles=True, bwd_q_group_size=2),
    "compact_q4": dict(**_FOLD, bwd_coalesce_subtiles=True, bwd_q_group_size=4),
    **{
        f"compact_q4_{mode}": dict(
            **_FOLD, bwd_coalesce_subtiles=True, bwd_q_group_size=4,
            bwd_mxu=mode,
        ) for mode in ("dual", "dual256", "dual1024", "reuse", "pair")
    },
    "compact_fold_rolled": dict(**_FOLD, bwd_kv_unroll=False),
    "compact_fold_dq_first": dict(**_FOLD, bwd_dq_first=True),
    "compact_defer_plain": dict(bwd_defer_transpose=True),
}


# (active compute subtiles per program, Q blocks sharing a KV row).
_PROBES = {
    f"n{n}g{group}": (n, group) for n in (1, 2, 4, 8) for group in (1, 32)
}


_PROGRAM_PROBES = ("two_rows", "split_rows", "split_late", "split_holes")
_FWD_PROBES = (
    "fwd_full", "fwd_partial", "fwd_edge", "fwd_holes2",
    "fwd_full8", "fwd_partial8", "fwd_edge8",
)


def _segments(case, config, q, kv):
  if case == "empty":
    return sk.SegmentIds(jnp.ones(q, jnp.int32), -jnp.ones(kv, jnp.int32))
  if case in _PROGRAM_PROBES:
    # Two retained KV rows, eight live subtiles per query block. Only the
    # per-program occupancy changes; split_holes also shortens the live runs.
    bq, bk, bc = config.block_q_dkv, config.block_kv_dkv, config.block_kv_dkv_compute
    if q % (2 * bq) or kv % bk or kv < 2 * bk or bk != 8 * bc:
      raise ValueError("Program probes need even Q blocks and >=2 eight-part KV rows")
    qs = np.ones(q, np.int32)
    ks = np.full((kv // bk, 8), -1, np.int32)
    if case == "two_rows":
      qs[q // 2:] = 2
      ks[0], ks[1] = 1, 2
    elif case == "split_rows":
      ks[:2, :4] = 1
    elif case == "split_late":
      ks[:2, 4:] = 1
    else:
      ks[:2, [0, 1, 4, 5]] = 1
    return sk.SegmentIds(jnp.asarray(qs), jnp.asarray(ks.ravel().repeat(bc)))
  if case in _FWD_PROBES:
    # Compare 8 vs 16 live subtiles in one wide DMA, or vary mask work.
    bk, bc = config.block_kv, config.block_kv_compute
    if bk not in (8 * bc, 16 * bc, 32 * bc) or kv % bk or kv < 64 * bc or bc < 2:
      raise ValueError("Forward probes need >=64 subtiles in 8-, 16- or 32-part blocks")
    # Keep the IDs identical when two eight-subtile windows share a DMA.
    bk = 8 * bc
    ids = np.full((kv // bk, 8, bc), -1, dtype=np.int32)
    width = 2 if case == "fwd_holes2" else 8
    count = 8 if case.endswith("8") else 16
    active = ids[:count // width, :width]
    active[:] = 1
    if case.startswith("fwd_partial"):
      active[:, :, 0] = -1
    elif case.startswith("fwd_edge"):
      active[:, 0, 0] = -1
    return sk.SegmentIds(jnp.ones(q, jnp.int32), jnp.asarray(ids.ravel()))
  if case not in _PROBES:
    qs, ks = splash_segments.make_segment_ids(1, q, kv, case)
    return sk.SegmentIds(qs[0], ks[0])
  n, group = _PROBES[case]
  bq = config.block_q_dkv
  bk = config.block_kv_dkv
  bc = config.block_kv_dkv_compute
  if q % (bq * group) or kv % bk or bk != 8 * bc or q // (bq * group) > kv // bk:
    raise ValueError("Probe needs 8 subtiles and one KV row per full Q group")
  ids = np.arange(q // (bq * group), dtype=np.int32) + 1
  ks = np.full((kv // bk, 8), -1, dtype=np.int32)
  ks[:ids.size, :n] = ids[:, None]
  return sk.SegmentIds(
      jnp.asarray(ids.repeat(bq * group)), jnp.asarray(ks.ravel().repeat(bc))
  )


def workload(q_ids, kv_ids, heads, dim, *, forward=False):
  """Count useful matmul FLOPs and minimum traffic for one pass."""
  ids, freq = np.unique(np.asarray(q_ids), return_counts=True)
  kv, counts = np.unique(np.asarray(kv_ids), return_counts=True)
  _, qi, ki = np.intersect1d(ids, kv, return_indices=True)
  pairs = int(freq[qi] @ counts[ki])
  # Five BF16 matmuls. Q, O, dO, dQ, active K and V, all dK and dV,
  # one FP32 LSE and both shared int32 ID vectors. No temporary buffers.
  nq, nk = q_ids.size, kv_ids.size
  elements = 4 * nq + 2 * int(counts[ki].sum()) + 2 * nk
  if forward:
    # Q, O, active K/V, FP32 LSE and IDs. The forward saves no dense dK/dV.
    elements -= 2 * nq + 2 * nk
  traffic = heads * (2 * dim * elements + 4 * nq) + 4 * (nq + nk)
  return (4 if forward else 10) * heads * dim * pairs, traffic


def tile_work(config, seg, lse):
  """Count scheduled score positions, including false positives and padding."""
  bq = config.block_q_dkv
  bk = config.block_kv_dkv
  bc = config.block_kv_dkv_compute
  n = bk // bc
  if config.bwd_segment_schedule:
    schedule = sk._segment_dkv_schedule(
        sk.MaskInfo(*([None] * 7)),
        seg,
        lse,
        bq=bq,
        bkv=bk,
        bkv_compute=bc,
        skip_subtiles=config.bwd_skip_disjoint_subtiles,
        compact_rows=config.bwd_compact_rows,
    )
    kinds = np.asarray(schedule.block_mask)[
        : int(schedule.num_active_blocks[0])
    ]
    active = kinds[kinds != 0].view(np.dtype(f"u{kinds.itemsize}"))
    tiles = n * active.size - sum((int(x) >> 2).bit_count() for x in active)
  else:
    tiles = (seg.q.size // bq) * (seg.kv.size // bc)
  positions = int(tiles) * bq * bc
  work = dict(compute_tiles_per_head=int(tiles), score_positions_per_head=positions)
  if (
      config.bwd_coalesce_subtiles and config.bwd_segment_schedule
      and config.q_layout == config.k_layout == config.v_layout == sk.QKVLayout.SEQ_MINOR
      and config.use_base2_exp and config.combine_log2_scale
      and config.softmax_scale is not None and config.attn_logits_soft_cap is None
      and config.bwd_compact_rows and config.bwd_skip_disjoint_subtiles
      and 1 < n <= 8 and sk._can_pack_dkv(seg.q.size // bq, seg.kv.size // bk)
  ):
    groups = {1: 0, 2: 0, 4: 0}
    for kind in active:
      skip = int(kind) >> 2
      i = 0
      while i < n:
        if (skip >> i) & 1:
          i += 1
          continue
        width = next(
            w for w in (4, 2, 1)
            if i + w <= n and ((skip >> i) & ((1 << w) - 1)) == 0
        )
        groups[width] += 1
        i += width
    work["coalesced_groups_per_head"] = groups
    # Count the original Q blocks independently of the grouped bit packing.
    # A program is uniquely identified by its KV row and aligned Q window.
    rows = np.asarray(schedule.active_rows)[:kinds.size][kinds != 0]
    cols = np.asarray(schedule.active_cols)[:kinds.size][kinds != 0] >> 2
    size = config.bwd_q_group_size
    if not config.bwd_fold_scale or (seg.q.size // bq) % size:
      size = 1
    work["q_group_size"] = size
    work["programs_per_head"] = len(set(zip(rows, cols // size)))
    work["kv_rows_per_head"] = int(np.unique(rows).size)
  return work


def forward_tile_work(config, seg, *, dim=72):
  """Count actual forward subtile states for shared IDs and a full mask."""
  bq, bk, bc = config.block_q, config.block_kv, config.block_kv_compute
  width = bk // bc
  aligned = (
      config.fwd_align_subtiles and config.fwd_pack_rowsum
      and config.max_logit_const is None and dim < sk.NUM_LANES
      and config.k_layout == config.v_layout == sk.QKVLayout.SEQ_MINOR
      and width in (8, 16, 32) and seg.kv.size // bc <= 4096
  )
  if width > 16 and not (aligned and width == 32):
    return {}  # No packed forward subtile states in this configuration.
  word_width = min(width, 16)
  states = sk._segment_subtile_mask(
      seg,
      q_blocks=seg.q.size // bq,
      kv_blocks=seg.kv.size // (word_width * bc),
      bq=bq,
      bkv=word_width * bc,
      bkv_compute=bc,
  )
  if aligned:
    _, states = sk._align_subtile_windows(states, width)
  shifts = 2 * np.arange(word_width)
  states = ((np.asarray(states)[..., None] >> shifts) & 3).reshape(
      seg.q.size // bq, seg.kv.size // bk, width
  )
  live = np.any(states != 0, axis=-1)
  work = dict(
      forward_tiles_per_head=int(np.count_nonzero(states)),
      forward_full_tiles_per_head=int(np.count_nonzero(states == 2)),
      forward_live_windows_per_head=int(live.sum()),
      forward_empty_rows_per_head=int((~np.any(live, axis=1)).sum()),
  )
  if aligned and config.fwd_coalesce_subtiles:
    # Each nonempty half follows the same dense or 4/2/1 sparse path.
    groups = {1: 0, 2: 0, 4: 0, 8: 0}
    for window in states[live].reshape(-1, 8):
      i = 0
      while i < 8:
        if not window[i]:
          i += 1
          continue
        size = next(n for n in (8, 4, 2, 1)
                    if i + n <= 8 and window[i:i + n].all())
        groups[size] += 1
        i += size
    work["forward_groups_per_head"] = groups
  return work


def _isa_counts(lines):
  """Count static v7x instructions on addressed lines of final_bundles.txt."""
  ops = collections.Counter()
  units = [0, 0]
  bundles = 0
  opcode = re.compile(
      r"(?<![\w%])(vmatmul|vmatpush\d*|vpop|vxpose|vld|vst|vmax|vsub|vexp2|"
      r"vmul|vadd|vcmp|vsel|vrcp|vlog2|vmatprep|vbcast)\b"
  )
  # PF and LB labels can occur on branch bundles as well as ordinary ops.
  address = re.compile(r"\s*0x[\da-f]+(?:\s+(?:PF|LB))?\s*:", re.IGNORECASE)
  for line in lines:
    if not address.match(line):
      continue
    bundles += 1
    line = re.sub(r"/\*.*?\*/", "", line.lower())
    ops.update(opcode.findall(line))
    # A bundle may interleave SMEM, ordinary VMEM and spilled operands.
    # Only count a spill on the load/store that addresses its allocation.
    for op in re.findall(r"\b(vld|vst)\b[^;]*?vmem:[^;]*?_spill\b", line):
      ops[f"{op}_spill"] += 1
    for source in re.findall(r"\bvpop\.(?:f32\.)?(mrb|erf|xlane|trf|permute)\b", line):
      ops[f"vpop_{source}"] += 1
    for unit in re.findall(r"\bvmatmul\.[^;\s]*?\.mxu([01])\b", line):
      units[int(unit)] += 1
  if sum(units) != ops["vmatmul"]:
    raise ValueError("Expected one MXU assignment per vmatmul")
  return dict(bundles=bundles, vmatmul_per_mxu=units, **ops)


def _kernel_ms(events, phase, repeats):
  """Time just the device kernel. Reject incomplete or ambiguous profiles."""
  tracks = {
      (e["pid"], e["tid"]) for e in events
      if e.get("name") == "thread_name" and e["args"]["name"] == "XLA Ops"
  }
  devices = {
      e["pid"] for e in events if e.get("name") == "process_name"
      and e["args"]["name"].startswith("/device:TPU:")
  }
  op = "splash_mha_dkv" if phase == "backward" else "splash_mha_fwd"
  durations = [
      e["dur"] for e in events if e.get("pid") in devices
      and (e["pid"], e.get("tid")) in tracks and "dur" in e
      and op in e.get("name", "")
  ]
  if len(durations) != repeats or min(durations) <= 0:
    raise ValueError(f"Expected {repeats} {op} events, got {len(durations)}")
  return float(np.median(durations)) / 1000


def _step_counters(events, repeats):
  """v7x single-device trace totals, not counters scoped to the kernel."""
  prefix = "VF_CHIP_DIE0_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_"
  names = {
      "CYCLES", "SYNC_WAIT", "VECTOR_ISSUE", "EUP_INSTRUCTION",
      "SCALAR_ISSUE", "SMEM_INSTRUCTION_READS", "SMEM_INSTRUCTION_WRITES",
      "SYNC_NO_WAIT", "BUNDLES_INTO_VIF",
      "MATMUL_PATH_RESERVED", "IMEM_WRITES", "IMEM_DMA_ACTIVE",
      "SYNC_WAITED", "DMA_SIMPLE_INSTRUCTION", "SMEM_DMA_ACTIVE",
      "MATPUSH_CYCLES_MXU_0", "MATPUSH_CYCLES_MXU_1",
      "MRB_RESULT_WAIT", "TRF_RESULT_WAIT", "ERF_RESULT_WAIT",
      "PPM_SELF_THROTTLE", "VMEM_STORE_QUEUE_FULL", "VMEM_READ_TO_BUSY_BANK",
      "VMEM_READ_AFTER_WRITE_WAIT", "VMEM_LOAD_SLOT_CONFLICT",
      "DMA_REQUEST_DELAY", "DMA_STARVATION_LOAD_HOLD", "VST_INSTRUCTION",
      "VMISC_VST_INSTRUCTION", "VMISC_VLD_INSTRUCTION",
      "VLD_INSTRUCTION_0", "VLD_INSTRUCTION_1", "DMA_STRIDED_INSTRUCTION",
  }
  result = {}
  for event in events:
    name = event.get("name", "")
    if not name.startswith(prefix) or "counter_value" not in event.get("args", {}):
      continue
    key = name[len(prefix):]
    if key not in names and not key.startswith((
        "MATMUL_VREG_", "MXU_BUSY_", "VECTOR_ALU_INSTRUCTION_",
    )):
      continue
    if key in result:
      return {}  # Multiple samples/devices: no unique per-trace total.
    result[key] = int(event["args"]["counter_value"]) / repeats
  return result


def _profile(path, phase, fn, inputs, repeats):
  previous = set(Path(path).rglob("*.trace.json.gz"))
  with jax.profiler.trace(path):
    for step in range(repeats):
      with jax.profiler.StepTraceAnnotation(phase, step_num=step):
        jax.block_until_ready(fn(*inputs))
  if jax.default_backend() != "tpu":
    return None
  files = set(Path(path).rglob("*.trace.json.gz")) - previous
  if len(files) != 1:
    raise ValueError(f"Expected one new XProf trace in {path}, got {len(files)}")
  with gzip.open(files.pop(), "rt") as trace:
    events = json.load(trace)["traceEvents"]
  return _kernel_ms(events, phase, repeats), _step_counters(events, repeats)


def _add_issue_rates(record, *, clock_ghz=None, peak=None):
  # An issue rate alone cannot establish which resource limits execution.
  for prefix in ("", "forward_"):
    bound = record.get(prefix + "estimated_mxu_ms")
    if not bound:
      continue
    record[prefix + "mxu_target_90_ms"] = bound / 0.9
    kernel_ms = record.get(prefix + "kernel_ms")
    if kernel_ms:
      record[prefix + "mxu_issue_pct"] = 100 * bound / kernel_ms
      if clock_ghz is not None:
        # Sensitivity only: never overwrite the peak-based target or infer a
        # core clock from kernel duration or the trace-wide CYCLES counter.
        nominal_ghz = peak / (524_288 * 1e9)  # Dual MXU BF16 FLOPs/cycle.
        adjusted = bound * nominal_ghz / clock_ghz
        record["assumed_clock_ghz"] = clock_ghz
        record[prefix + "clock_adjusted_mxu_ms"] = adjusted
        record[prefix + "clock_adjusted_issue_pct"] = 100 * adjusted / kernel_ms


def _issue_budget(empty, record, *, forward, peak):
  """Compare issue demand with the 90% budget, not a kernel stall estimate."""
  prefix = "forward_" if forward else ""
  lo, hi = (r.get(prefix + "step_counters", {}) for r in (empty, record))
  bound = record.get(prefix + "estimated_mxu_ms")
  if not bound or empty.get(prefix + "estimated_mxu_ms") != 0:
    return None
  # Both traces include schedule creation, and backward includes the same
  # Di and epilogue. Remove those instructions, not the empty kernel's time.
  keys = ["MXU_BUSY_1", "MXU_BUSY_2", "VECTOR_ISSUE", "SCALAR_ISSUE"]
  keys.extend(
      f"MATMUL_VREG_{dtype}_MXU_{unit}"
      for dtype in ("BF16", "F32") for unit in (0, 1)
  )
  if any(key not in lo or key not in hi for key in keys):
    return None
  delta = {key: hi[key] - lo[key] for key in keys}
  if min(delta.values()) < 0:
    return None
  bf16 = [delta[f"MATMUL_VREG_BF16_MXU_{i}"] for i in (0, 1)]
  f32 = [delta[f"MATMUL_VREG_F32_MXU_{i}"] for i in (0, 1)]
  cycles = [8 * b + 4 * f for b, f in zip(bf16, f32)]
  floor = sum(cycles) / 2
  single, dual = delta["MXU_BUSY_1"], delta["MXU_BUSY_2"]
  if (
      floor <= 0
      or abs(floor - bound * peak / (524_288 * 1e3)) > 1
      or abs(sum(f32) - (2 * sum(bf16) if forward else 0)) > 1
      or abs(floor - dual - single / 2) > 1
      or dual > min(cycles) + 1
      or any(hi.get(f"MATMUL_VREG_F8_MXU_{i}", 0) for i in (0, 1))
  ):
    return None  # Unmatched traces, or a different lowering from the model.
  budget = floor / 0.9
  busy = single + dual
  # The slower physical MXU sets a second lower bound if the compiler's
  # per-unit assignment is fixed. Keep the stricter balanced target as well.
  assigned = max(cycles)
  # A scalar and a vector bundle may issue together, including during MXU
  # work. Compare each demand with the budget without summing them.
  issue = max(delta["VECTOR_ISSUE"], delta["SCALAR_ISSUE"])
  result = dict(
      cycles_per_mxu=cycles,
      single_busy_equivalent_loss_cycles=single / 2,
      assigned_remaining_after_issue_cycles=assigned / 0.9 - issue,
      remaining_after_issue_cycles=budget - issue,
      balanced_cycles=floor,
      assigned_cycles=assigned,
      assigned_target_90_cycles=assigned / 0.9,
      unpaired_beyond_assignment_cycles=max(0.0, busy - assigned),
      busy_only_ceiling_pct=100 * floor / busy,
      target_90_cycles=budget,
      remaining_after_busy_cycles=budget - busy,
      extra_vector_issue=delta["VECTOR_ISSUE"],
      extra_scalar_issue=delta["SCALAR_ISSUE"],
  )
  # The step counter delta and kernel median have different scopes. Use
  # the peak-derived nominal clock only, never the host-inclusive BUSY_0.
  ms = record.get(prefix + "kernel_ms")
  if ms is not None and np.isfinite(ms) and ms > 0:
    nominal = ms * peak / (524_288 * 1e3)
    result.update(
        nominal_kernel_cycles=nominal,
        gap_to_90_cycles=max(0.0, nominal - budget),
    )
    if nominal >= busy:
      result["estimated_both_idle_cycles"] = nominal - busy
  for key in ("mxu_issue_pct", "clock_adjusted_issue_pct"):
    if prefix + key in record:
      result["assigned_" + key] = record[prefix + key] * assigned / floor
  return result


def _forward_group_delta(eight, sixteen, heads, peak):
  """Isolate one extra group of eight compute subtiles per wide DMA."""
  if (
      eight["case"] != sixteen["case"] + "8"
      or sixteen["case"] not in ("fwd_full", "fwd_edge", "fwd_partial")
      or eight.get("forward_tile") not in ("1024x8192x512", "1024x16384x512")
      or eight["forward_tile"] != sixteen.get("forward_tile")
  ):
    return None
  windows = eight.get("forward_live_windows_per_head", 0)
  if not windows or any(
      r.get("forward_live_windows_per_head") != windows
      or r.get("forward_tiles_per_head") != n * windows
      or "forward_kernel_ms" not in r
      or "forward_estimated_mxu_ms" not in r
      for r, n in ((eight, 8), (sixteen, 16))
  ):
    return None
  lo, hi = (r.get("forward_step_counters", {}) for r in (eight, sixteen))
  for key in ("DMA_SIMPLE_INSTRUCTION", "DMA_STRIDED_INSTRUCTION"):
    if key not in lo or lo[key] != hi.get(key):
      return None
  ms = sixteen["forward_kernel_ms"] - eight["forward_kernel_ms"]
  floor = sixteen["forward_estimated_mxu_ms"] - eight["forward_estimated_mxu_ms"]
  # _issue_budget checks the dynamic matrix mix and both busy counters.
  budget = _issue_budget(
      dict(eight, forward_estimated_mxu_ms=0),
      dict(sixteen, forward_estimated_mxu_ms=floor, forward_kernel_ms=ms),
      forward=True, peak=peak,
  )
  if ms <= 0 or not budget:
    return None
  groups = windows * heads
  return dict(
      cases=[eight["case"], sixteen["case"]], extra_groups=groups,
      delta_kernel_ms=ms, delta_mxu_ms=floor, marginal_mxu_pct=100 * floor / ms,
      cycles_per_group=budget["balanced_cycles"] / groups,
      per_group={
          k: (hi[k] - lo[k]) / groups
          for k in ("VECTOR_ISSUE", "SCALAR_ISSUE", "MXU_BUSY_1", "MXU_BUSY_2")
      },
  )


def _four_tile_delta(four, eight, heads):
  """Isolate one more four-wide group per program, not a whole kernel."""
  lo, hi = (r.get("step_counters", {}) for r in (four, eight))
  # Both controls have the same KV rows, grid, operand shapes and outputs.
  # An n1 -> n8 comparison would also change the narrow tail path.
  if not lo or not hi or four["case"].replace("n4", "n8") != eight["case"]:
    return None
  n = heads * (eight["compute_tiles_per_head"] - four["compute_tiles_per_head"])
  if n <= 0:
    return None
  keys = (
      "CYCLES", "SYNC_WAIT", "VECTOR_ISSUE", "MXU_BUSY_1", "MXU_BUSY_2",
      "DMA_STRIDED_INSTRUCTION", "MATMUL_VREG_BF16_MXU_0",
      "MATMUL_VREG_BF16_MXU_1", "MATMUL_VREG_F32_MXU_0",
      "MATMUL_VREG_F32_MXU_1",
  )
  if any(key not in lo or key not in hi for key in keys):
    return None
  delta = {key: (hi[key] - lo[key]) / n for key in keys}
  if delta["DMA_STRIDED_INSTRUCTION"]:
    return None
  floor = sum(
      4 * delta[f"MATMUL_VREG_BF16_MXU_{unit}"]
      + 2 * delta[f"MATMUL_VREG_F32_MXU_{unit}"]
      for unit in (0, 1)
  )
  single, dual = delta["MXU_BUSY_1"], delta["MXU_BUSY_2"]
  if floor <= 0 or abs(dual + single / 2 - floor) > 1:
    return None  # Unsupported instruction mix or incomplete counter coverage.
  return dict(
      cases=[four["case"], eight["case"]],
      extra_subtiles=n,
      ns_per_subtile=1e6 * (eight["kernel_ms"] - four["kernel_ms"]) / n,
      balanced_cycles=floor,
      single_busy_cycles=single,
      dual_busy_cycles=dual,
      issued_bundles=delta["VECTOR_ISSUE"],
      non_sync_cycles=delta["CYCLES"] - delta["SYNC_WAIT"],
  )


def _program_delta(two, split, heads):
  """Measure program setup at constant rows, matrix work and run lengths."""
  for key in ("kv_rows_per_head", "coalesced_groups_per_head", "compute_tiles_per_head"):
    if key not in two or two[key] != split.get(key):
      return None
  lo, hi = (r.get("step_counters", {}) for r in (two, split))
  n = heads * (split["programs_per_head"] - two["programs_per_head"])
  if n <= 0 or not lo or not hi:
    return None
  same_work = ("MATMUL_VREG_BF16_MXU_0", "MATMUL_VREG_BF16_MXU_1", "EUP_INSTRUCTION")
  if any(key not in lo or lo[key] != hi.get(key) for key in same_work):
    return None
  keys = (
      "SCALAR_ISSUE", "VECTOR_ISSUE", "SMEM_INSTRUCTION_READS",
      "SMEM_INSTRUCTION_WRITES", "DMA_SIMPLE_INSTRUCTION",
      "DMA_STRIDED_INSTRUCTION", "SYNC_WAITED", "SYNC_NO_WAIT",
  )
  return dict(
      extra_programs=n,
      ns_per_program=1e6 * (split["kernel_ms"] - two["kernel_ms"]) / n,
      counters_per_program={
          key: (hi[key] - lo[key]) / n for key in keys if key in hi and key in lo
      },
  )


def measure(fn, args, repeats):
  for _ in range(3):
    jax.block_until_ready(fn(*args))
  times = []
  for _ in range(repeats):
    start = time.perf_counter_ns()
    jax.block_until_ready(fn(*args))
    times.append((time.perf_counter_ns() - start) / 1e6)
  return float(np.median(times))


def verify(config, dim):
  """Compare an actual fused device VJP with dense FP32 on a small input."""
  cfg = dataclasses.replace(
      config,
      block_q=128,
      block_kv=256,
      block_kv_compute=128,
      block_q_dkv=128,
      block_kv_dkv=256,
      block_kv_dkv_compute=256
      if config.block_kv_dkv_compute == config.block_kv_dkv
      else 128,
  )
  if config.enable_explicit_mxu:
    cfg = dataclasses.replace(
        cfg, block_q_dkv=512, block_kv_dkv=1024, block_kv_dkv_compute=256
    )
  shape = (512, 4096)
  kernel = sk.make_splash_mha_single_device(
      sk.mask_lib.FullMask(shape), config=cfg
  )
  q, k, v, do = [
      jax.random.normal(key, (1, n, dim), jnp.bfloat16)
      for key, n in zip(
          jax.random.split(jax.random.key(17), 4), (512, 4096, 4096, 512)
      )
  ]

  @jax.jit
  def check(q, k, v, do, ids):
    def ref(a, b, c):
      scores = (a @ b.mT) * cfg.softmax_scale
      mask = ids.q[:, None] == ids.kv[None, :]
      return jax.nn.softmax(jnp.where(mask, scores, -jnp.inf)) @ c

    _, oracle = jax.vjp(ref, *[x.astype(jnp.float32) for x in (q, k, v)])
    _, pb = jax.vjp(lambda a, b, c: kernel(a, b, c, ids), q, k, v)
    actual, expected = pb(do), oracle(do.astype(jnp.float32))
    return jnp.stack(
        [
            jnp.linalg.norm(a - b) / jnp.linalg.norm(b)
            for a, b in zip(actual, expected)
        ]
    )

  errors = []
  for case in splash_segments.CASES:
    qs, ks = splash_segments.make_segment_ids(1, *shape, case)
    errors.append(np.asarray(check(q, k, v, do, sk.SegmentIds(qs[0], ks[0]))))
  largest = np.max(errors, axis=0)
  print("VERIFY", largest, flush=True)
  if not np.all(largest < 0.01):
    raise ValueError(f"Excessive relative L2 gradient error: {errors}")


def check_full(cfg, mask, inputs, actual):
  """Compare all gradients with an unpruned pullback using FP32 partials."""
  reference = sk.make_splash_mha_single_device(mask, config=cfg)

  @jax.jit
  def relative_errors(q, k, v, seg, out, lse, do, actual):
    res = (q, k, v, seg, None, out, lse, reference.dkv_mask_info)
    expected = sk._splash_attention_bwd(
        res=res, grads=do, fp32_partials=True, **reference.kwargs
    )[2:5]

    def error(a, b):
      diff = jnp.linalg.norm(a.astype(jnp.float32) - b.astype(jnp.float32))
      norm = jnp.linalg.norm(b.astype(jnp.float32))
      # All gradients must be exactly zero for the empty control.
      return jnp.where(norm == 0, jnp.where(diff == 0, 0., jnp.inf), diff / norm)

    return jnp.stack([error(a, b) for a, b in zip(actual, expected)])

  errors = np.asarray(relative_errors(*inputs, actual))
  print("VERIFY_FULL", errors, flush=True)
  if not np.all(errors < 0.01):
    raise ValueError(f"Full-shape gradient mismatch: {errors}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--cases",
      nargs="+",
      choices=("empty", *splash_segments.CASES, *_PROBES, *_FWD_PROBES, *_PROGRAM_PROBES),
      default=["mixed_256k", "short", "long", "spread"],
  )
  parser.add_argument(
      "--summarize-isa", type=Path, metavar="DIR",
      help="Summarize existing forward and DKV final bundles and exit without timing.",
  )
  parser.add_argument("--q", type=int, default=32768)
  parser.add_argument("--kv", type=int, default=1048576)
  parser.add_argument("--heads", type=int, default=8)
  parser.add_argument("--dim", type=int, default=72)
  parser.add_argument("--repeats", type=int, default=9)
  parser.add_argument(
      "--check-full",
      action="store_true",
      help="Check the first tile and variant against the unpruned pullback on every case.",
  )
  parser.add_argument("--diagnostics", action="store_true")
  parser.add_argument(
      "--fwd-pv-rowsum", action="store_true",
      help="Use spare PV columns for the online denominator (changes rounding).",
  )
  parser.add_argument(
      "--fwd-pipeline", action="store_true",
      help="Carry online state, use head-minor Q, compact statistics and LP scheduling.",
  )
  parser.add_argument(
      "--fwd-pack-rowsum", action="store_true",
      help="Pack the denominator into O on narrow heads. With --fwd-pipeline "
      "use the default scheduler instead of LP.",
  )
  parser.add_argument(
      "--fwd-align-subtiles", action="store_true",
      help="Align full-mask KV windows with --fwd-pack-rowsum. Uses head-minor "
      "Q and compact statistics. Add --fwd-pipeline to also carry state.",
  )
  parser.add_argument(
      "--fwd-coalesce-subtiles", action="store_true",
      help="Group adjacent live forward subtiles. Requires "
      "--fwd-align-subtiles and changes sparse-window scheduling.",
  )
  parser.add_argument(
      "--fwd-interleave-vpu", action="store_true",
      help="Issue the forward O=PV MXU product before independent VPU reductions.",
  )
  parser.add_argument(
      "--bwd-interleave-vpu", action="store_true",
      help="Issue the independent backward dP MXU product before QK VPU work.",
  )
  parser.add_argument(
      "--enable-explicit-mxu", action="store_true",
      help="Use low-level backward MXU operations (default schedule: reuse).",
  )
  parser.add_argument(
      "--fwd-vmem-mib", type=int,
      help="Override the scoped forward VMEM limit in MiB for tile sweeps.",
  )
  parser.add_argument(
      "--bwd-vmem-mib", type=int,
      help="Override the scoped backward VMEM limit in MiB for tile sweeps.",
  )
  parser.add_argument(
      "--kernel-profile", action="store_true",
      help="Measure XProf kernel medians and report mapped MXU issue rates on TPU.",
  )
  parser.add_argument(
      "--assume-clock-ghz", type=float,
      help="Also report v7x issue rates at an assumed TC clock, not a measured clock.",
  )
  parser.add_argument(
      "--forward-tile",
      default="512x2048x512",
      help="Forward Q x KV x compute tile sizes, capped at sequence lengths.",
  )
  parser.add_argument(
      "--profile-dir", help="Save separate forward and backward XProf traces."
  )
  parser.add_argument(
      "--tiles", nargs="+", default=["1024x4096x1024", "512x2048x512"]
  )
  parser.add_argument(
      "--variants",
      nargs="+",
      choices=_VARIANTS,
      default=["compact_fold", "compact_defer"],
  )
  args = parser.parse_args()
  if args.summarize_isa is not None:
    paths = sorted(
        path for phase in ("fwd", "dkv")
        for path in args.summarize_isa.rglob(f"*splash_mha_{phase}*-final_bundles.txt")
        if "schedule-analysis" not in path.name
    )
    if not paths:
      parser.error("No Splash forward or DKV final bundles found")
    for path in paths:
      with path.open() as lines:
        print("ISA", json.dumps(dict(path=str(path), **_isa_counts(lines))))
    return
  if (
      min(args.repeats, args.q, args.kv, args.heads, args.dim) < 1
      or args.q > args.kv
  ):
    parser.error("Use positive dimensions and repeats, with q <= kv")
  if args.fwd_align_subtiles and not args.fwd_pack_rowsum:
    parser.error("--fwd-align-subtiles requires --fwd-pack-rowsum")
  if args.fwd_coalesce_subtiles and not args.fwd_align_subtiles:
    parser.error("--fwd-coalesce-subtiles requires --fwd-align-subtiles")
  if not args.enable_explicit_mxu and any(
      "bwd_mxu" in _VARIANTS[v] for v in args.variants
  ):
    parser.error("Explicit MXU variants require --enable-explicit-mxu")
  if args.bwd_vmem_mib is not None and args.bwd_vmem_mib < 1:
    parser.error("--bwd-vmem-mib must be positive")
  if args.fwd_vmem_mib is not None and args.fwd_vmem_mib < 1:
    parser.error("--fwd-vmem-mib must be positive")
  cpu = jax.default_backend() == "cpu"
  if args.assume_clock_ghz is not None:
    if not np.isfinite(args.assume_clock_ghz) or args.assume_clock_ghz <= 0:
      parser.error("--assume-clock-ghz must be finite and positive")
    args.kernel_profile = True
  if args.kernel_profile:
    if jax.default_backend() != "tpu":
      parser.error("--kernel-profile needs the TPU XLA Ops trace")
    args.diagnostics = True
  if cpu and args.kv > 8192:
    parser.error(
        "For a CPU smoke test pass --q 512 --kv 2048 --heads 1 --tiles 128x256x128"
    )
  info = None if cpu else pltpu.get_tpu_info()
  print(jax.__version__, jax.devices()[0], info, flush=True)
  layout = sk.QKVLayout.SEQ_MINOR
  fq, fk, fc = map(int, args.forward_tile.split("x"))
  compact_forward = args.fwd_pipeline or args.fwd_align_subtiles
  cfg = sk.SplashConfig(
      fwd_vmem_limit_bytes=args.fwd_vmem_mib * 1024**2 if args.fwd_vmem_mib else None,
      fwd_pv_rowsum=args.fwd_pv_rowsum,
      fwd_carry=args.fwd_pipeline,
      fwd_pack_rowsum=args.fwd_pack_rowsum,
      fwd_align_subtiles=args.fwd_align_subtiles,
      fwd_coalesce_subtiles=args.fwd_coalesce_subtiles,
      fwd_interleave_vpu=args.fwd_interleave_vpu,
      bwd_interleave_vpu=args.bwd_interleave_vpu,
      compact_stats_output=compact_forward,
      omit_unused_max_logits=compact_forward,
      fwd_q_layout=sk.QKVLayout.HEAD_DIM_MINOR if compact_forward else None,
      use_experimental_scheduler=args.fwd_pipeline and not args.fwd_pack_rowsum,
      block_q=min(fq, args.q),
      block_kv=min(fk, args.kv),
      block_kv_compute=min(fc, args.kv),
      q_layout=layout,
      k_layout=layout,
      v_layout=layout,
      softmax_scale=args.dim**-0.5,
      combine_log2_scale=True,
      dq_reduction_steps=3,
      interpret=cpu,
  )
  mask = sk.mask_lib.FullMask((args.q, args.kv))
  fwd = sk.make_splash_mha_single_device(mask, config=cfg)

  @jax.jit
  def saved_inputs(q, k, v, seg):
    # Keep the exact internal log base and rounding of the production VJP.
    out, res = sk._splash_attention_fwd(
        fwd.fwd_mask_info, fwd.dkv_mask_info, q, k, v, seg, None, **fwd.kwargs
    )
    return out, res[6]

  q, k, v, do = [
      jax.random.normal(key, (args.heads, size, args.dim), dtype=jnp.bfloat16)
      * 0.2
      for key, size in zip(
          jax.random.split(jax.random.key(38), 4),
          (args.q, args.kv, args.kv, args.q),
      )
  ]
  if args.diagnostics:

    @jax.jit
    def init():
      return (
          jnp.zeros((3, *q.shape), jnp.float32),
          jnp.zeros_like(k),
          jnp.zeros_like(v),
      )

    print("INIT_MS", measure(init, (), args.repeats), flush=True)
  failures = 0
  for tile in args.tiles:
    bq, bk, bc = map(int, tile.split("x"))
    if args.diagnostics:

      def schedule(seg, lse):
        return sk._segment_dkv_schedule(
            sk.MaskInfo(*([None] * 7)),
            seg,
            lse,
            bq=bq,
            bkv=bk,
            bkv_compute=bc,
            skip_subtiles=True,
            compact_rows=True,
        )

      qs, ks = splash_segments.make_segment_ids(
          1, args.q, args.kv, "mixed_256k"
      )
      schedule_args = (sk.SegmentIds(qs[0], ks[0]), jnp.zeros(q.shape[:2]))
      print(
          "SCHEDULE_MS",
          tile,
          measure(jax.jit(schedule), schedule_args, args.repeats),
          flush=True,
      )
    for variant in args.variants:
      config = dataclasses.replace(
          cfg,
          block_q_dkv=bq,
          block_kv_dkv=bk,
          block_kv_dkv_compute=bc,
          bwd_vmem_limit_bytes=(
              args.bwd_vmem_mib * 1024**2 if args.bwd_vmem_mib else None
          ),
          enable_explicit_mxu=args.enable_explicit_mxu,
          bwd_segment_schedule=variant != "baseline",
          bwd_compact_rows=variant.startswith("compact"),
          **_VARIANTS[variant],
      )
      if tile == args.tiles[0]:
        verify(config, args.dim)
      kernel = sk.make_splash_mha_single_device(mask, config=config)

      @jax.jit
      def backward(q, k, v, seg, out, lse, do):
        res = (q, k, v, seg, None, out, lse, kernel.dkv_mask_info)
        return sk._splash_attention_bwd(res=res, grads=do, **kernel.kwargs)[2:5]

      controls = {}
      # Collect the optional zero-work reference before its matched traces.
      for case in sorted(args.cases, key=lambda c: c != "empty"):
        seg = _segments(case, config, args.q, args.kv)
        record = dict(case=case, tile=tile, variant=variant)
        if config.enable_explicit_mxu:
          record["explicit_mxu_mode"] = config.explicit_mxu_mode
        if args.fwd_pipeline:
          record["fwd_pipeline"] = True
        if args.fwd_pack_rowsum:
          record["fwd_pack_rowsum"] = True
        if args.fwd_align_subtiles:
          record["fwd_align_subtiles"] = True
        if args.fwd_coalesce_subtiles:
          record["fwd_coalesce_subtiles"] = True
        if args.fwd_interleave_vpu:
          record["fwd_interleave_vpu"] = True
        if args.bwd_interleave_vpu:
          record["bwd_interleave_vpu"] = True
        if args.fwd_pv_rowsum:
          record["fwd_pv_rowsum"] = True
        if args.bwd_vmem_mib:
          record["bwd_vmem_mib"] = args.bwd_vmem_mib
        if args.fwd_vmem_mib:
          record["fwd_vmem_mib"] = args.fwd_vmem_mib
        try:
          out, lse = saved_inputs(q, k, v, seg)
          inputs = (q, k, v, seg, out, lse, do)
          jax.block_until_ready(inputs)
          elapsed = measure(backward, inputs, args.repeats)
          if args.diagnostics or args.profile_dir:
            record["forward_tile"] = (
                f"{cfg.block_q}x{cfg.block_kv}x{cfg.block_kv_compute}"
            )
            fwd_ms = measure(saved_inputs, inputs[:4], args.repeats)
            record["forward_ms"] = fwd_ms
            if info:
              fflops, ftraffic = workload(
                  *seg, args.heads, args.dim, forward=True
              )
              fcompute = fflops * 1e3 / info.bf16_ops_per_second
              fhbm = ftraffic * 1e3 / info.mem_bw_bytes_per_second
              record.update(
                  forward_compute_ms=fcompute,
                  forward_hbm_ms=fhbm,
                  forward_roofline_pct=100 * max(fcompute, fhbm) / fwd_ms,
              )
          if args.profile_dir or args.kernel_profile:
            for phase, fn, values in (
                ("backward", backward, inputs),
                ("forward", saved_inputs, inputs[:4]),
            ):
              with tempfile.TemporaryDirectory() as tmp:
                root = args.profile_dir or tmp
                path = f"{root}/{tile}/{variant}/{case}/{phase}"
                profile = _profile(path, phase, fn, values, args.repeats)
                if profile is not None:
                  duration, counters = profile
                  prefix = "" if phase == "backward" else "forward_"
                  record[prefix + "kernel_ms"] = duration
                  if counters:
                    record[prefix + "step_counters"] = counters
          if (
              args.check_full
              and tile == args.tiles[0]
              and variant == args.variants[0]
          ):
            # Keep the reference unpruned and cap its KV tile independently
            # of the optimized forward DMA window to fit its FP32 partials.
            reference = dataclasses.replace(
                cfg,
                block_q_dkv=cfg.block_q,
                block_kv_dkv=(
                    4096
                    if cfg.block_kv in (8192, 16384)
                    and cfg.block_kv_compute <= 4096
                    else cfg.block_kv
                ),
                block_kv_dkv_compute=cfg.block_kv_compute,
            )
            check_full(reference, mask, inputs, backward(*inputs))
          flops, traffic = workload(*seg, args.heads, args.dim)
          record.update(ms=elapsed, useful_flops=flops, min_bytes=traffic)
          if args.diagnostics:
            record.update(forward_tile_work(cfg, seg, dim=args.dim))
            if (
                info
                and info.generation == 7
                and args.dim == 72
                and "forward_tiles_per_head" in record
                and record["forward_tile"] in (
                    "512x2048x512",
                    "1024x4096x1024",
                    "1024x4096x512",
                    "1024x8192x512",
                    "1024x16384x512",
                )
            ):
              # QK contracts D and PV produces D. Both occupy width 256.
              # F32-input PV issues half as many rows twice as frequently.
              fpositions = (
                  record["forward_tiles_per_head"]
                  * cfg.block_q
                  * cfg.block_kv_compute
              )
              record["forward_estimated_mxu_ms"] = (
                  2e3
                  * fpositions
                  * args.heads
                  * (2 * 256)
                  / info.bf16_ops_per_second
              )
            if config.bwd_sort_segments:
              qi = jnp.argsort(seg.q)
              sorted_seg = sk.SegmentIds(seg.q[qi], jnp.sort(seg.kv))
              record.update(tile_work(config, sorted_seg, lse[:, qi]))
            else:
              record.update(tile_work(config, seg, lse))
            positions = record["score_positions_per_head"]
            record["useful_pair_fraction"] = (
                flops / (10 * args.heads * args.dim * positions)
                if positions
                else 0.0
            )
            # Static instruction-equivalent work for the v7x KV-major lowering
            # checked in final_bundles. Do not change the useful roofline.
            if (
                info
                and info.generation == 7
                and args.dim == 72
                and (
                    variant in ("compact_defer", "compact_fold")
                    or config.bwd_coalesce_subtiles
                )
                and bq == 1024
                and (
                    (bc == 1024 and bk in (4096, 8192))
                    or (config.bwd_coalesce_subtiles and bc == 512 and bk == 4096)
                )
            ):
              padded_width = 4 * 256 + 80
              record["estimated_mxu_ms"] = (
                  2e3
                  * positions
                  * args.heads
                  * padded_width
                  / info.bf16_ops_per_second
              )
          if info:
            compute = flops / info.bf16_ops_per_second
            hbm = traffic / info.mem_bw_bytes_per_second
            bound = max(compute, hbm)
            if args.diagnostics:
              record.update(
                  compute_ms=compute * 1e3,
                  hbm_ms=hbm * 1e3,
                  useful_target_90_ms=bound * 1e3 / 0.9,
              )
              if record.get("estimated_mxu_ms"):
                record["mapping_ceiling_pct"] = min(
                    100.0, 1e5 * bound / max(record["estimated_mxu_ms"], 1e-12)
                )
            record.update(
                bound_ms=bound * 1e3, roofline_pct=bound * 1e5 / elapsed
            )
          _add_issue_rates(
              record,
              clock_ghz=args.assume_clock_ghz,
              peak=info.bf16_ops_per_second if info else None,
          )
          if args.kernel_profile and info and info.generation == 7:
            if case == "empty":
              controls[case] = record
            elif "empty" in controls:
              for forward in (False, True):
                budget = _issue_budget(
                    controls["empty"], record, forward=forward,
                    peak=info.bf16_ops_per_second,
                )
                if budget is not None:
                  prefix = "forward_" if forward else ""
                  record[prefix + "issue_budget"] = budget
          print("RESULT", json.dumps(record), flush=True)
          if case in _FWD_PROBES and args.kernel_profile and info and info.generation == 7:
            controls[case] = record
            base_case = case.removesuffix("8")
            if base_case in controls and base_case + "8" in controls:
              delta = _forward_group_delta(
                  controls[base_case + "8"], controls[base_case], args.heads,
                  info.bf16_ops_per_second,
              )
              if delta is not None:
                delta.update(tile=tile, variant=variant)
                print("FORWARD_MARGINAL", json.dumps(delta), flush=True)
          if case in ("two_rows", "split_rows") and args.kernel_profile:
            controls[case] = record
            if "two_rows" in controls and "split_rows" in controls:
              delta = _program_delta(
                  controls["two_rows"], controls["split_rows"], args.heads
              )
              if delta is not None:
                delta.update(tile=tile, variant=variant)
                print("PROGRAM_DELTA", json.dumps(delta), flush=True)
          if (
              case in _PROBES and _PROBES[case][0] in (4, 8)
              and info and info.generation == 7 and args.kernel_profile
          ):
            count, group = _PROBES[case]
            controls[count, group] = record
            if (4, group) in controls and (8, group) in controls:
              delta = _four_tile_delta(
                  controls[4, group], controls[8, group], args.heads
              )
              if delta is not None:
                delta.update(tile=tile, variant=variant)
                print("MARGINAL", json.dumps(delta), flush=True)
        except Exception:
          traceback.print_exc(limit=4)
          print("FAILED", record, flush=True)
          failures += 1
          break
  if failures:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
