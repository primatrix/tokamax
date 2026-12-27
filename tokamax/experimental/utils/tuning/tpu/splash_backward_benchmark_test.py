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

"""Tests for the v7x issue-rate benchmark and controlled ID distributions."""

import json
import sys

import jax.numpy as jnp
import numpy as np
import pytest
from tokamax.experimental.utils.tuning.tpu import (
  splash_backward_benchmark as bench,
)


@pytest.mark.parametrize(
    "case,tiles,rows",
    [("n1g1", 32, 32), ("n4g1", 128, 32), ("n8g1", 256, 32),
     ("n4g32", 128, 1), ("n8g32", 256, 1)],
)
def test_probe_geometry(case, tiles, rows):
  config = bench.sk.SplashConfig(
    block_q=128,
    block_kv=1024,
    block_q_dkv=128,
    block_kv_dkv=1024,
    block_kv_dkv_compute=128,
    bwd_segment_schedule=True,
    bwd_compact_rows=True,
    bwd_skip_disjoint_subtiles=True,
  )
  seg = bench._segments(case, config, 4096, 32768)
  work = bench.tile_work(config, seg, jnp.zeros((1, 4096)))
  assert work["compute_tiles_per_head"] == tiles
  assert np.any(np.asarray(seg.kv).reshape(-1, 1024) > 0, axis=1).sum() == rows


@pytest.mark.parametrize(
    "q_steps,kv_steps,expected",
    [(256, 4096, True), (257, 4096, False), (256, 4097, False)],
)
def test_can_pack_dkv_matches_int32_entry_limits(q_steps, kv_steps, expected):
  assert bench.sk._can_pack_dkv(q_steps, kv_steps) is expected


def test_profile_uses_device_kernel_and_normalizes_step_totals():
  events = [
    dict(name="process_name", pid=1, args={"name": "/device:TPU:0"}),
    dict(name="thread_name", pid=1, tid=2, args={"name": "XLA Ops"}),
    dict(name="splash_mha_dkv", pid=1, tid=2, dur=5000),
    dict(name="splash_mha_dkv", pid=1, tid=2, dur=7000),
    dict(name="splash_mha_dkv", pid=2, tid=2, dur=20000),
    dict(name="splash_mha_fwd", pid=1, tid=2, dur=3000),
    dict(
      name="VF_CHIP_DIE0_TC_TCS_TC_MISC_TCS_STATS_TCS_STATS_COUNTERS_UNPRIVILEGED_COUNT_VECTOR_ISSUE",
      args={"counter_value": "1000"},
    ),
  ]
  assert bench._step_counters(events, 2) == {"VECTOR_ISSUE": 500}
  assert not bench._step_counters(events + events, 2)
  with pytest.raises(ValueError, match="Expected 3"):
    bench._kernel_ms(events, "backward", 3)
  record = dict(
    ms=8,
    kernel_ms=bench._kernel_ms(events, "backward", 2),
    estimated_mxu_ms=4.5,
  )
  bench._add_issue_rates(record, clock_ghz=1.8, peak=524_288 * 2e9)
  assert record["mxu_issue_pct"] == 75
  assert record["mxu_target_90_ms"] == 5
  assert record["clock_adjusted_mxu_ms"] == pytest.approx(5)
  assert record["clock_adjusted_issue_pct"] == pytest.approx(100 * 5 / 6)


@pytest.mark.parametrize(
    "case,programs,live,full",
    [
        ("fwd_full", 2, 16, 16), ("fwd_partial", 2, 16, 0),
        ("fwd_edge", 2, 16, 14), ("fwd_holes2", 8, 16, 16),
        ("fwd_full8", 1, 8, 8), ("fwd_partial8", 1, 8, 0),
        ("fwd_edge8", 1, 8, 7),
    ],
)
def test_forward_probe_work(case, programs, live, full):
  config = bench.sk.SplashConfig(
      block_q=128, block_kv=1024, block_kv_compute=128
  )
  seg = bench._segments(case, config, 128, 8192)
  work = bench.forward_tile_work(config, seg)
  assert work["forward_tiles_per_head"] == live
  assert work["forward_full_tiles_per_head"] == full
  assert np.any(np.asarray(seg.kv).reshape(-1, 1024) == 1, axis=1).sum() == programs


@pytest.mark.parametrize("case", bench._FWD_PROBES + ("empty",))
@pytest.mark.parametrize("width", [16, 32])
def test_double_window_keeps_forward_groups_and_segment_ids(case, width):
  def workload(width):
    cfg = bench.sk.SplashConfig(
        block_q=128, block_kv=width * 128, block_kv_compute=128,
        k_layout=bench.sk.QKVLayout.SEQ_MINOR,
        v_layout=bench.sk.QKVLayout.SEQ_MINOR,
        fwd_segment_schedule=True,
        fwd_pack_rowsum=True, fwd_align_subtiles=True, fwd_coalesce_subtiles=True,
    )
    ids = bench._segments(case, cfg, 128, 8192)
    return ids.kv, bench.forward_tile_work(cfg, ids)

  ids, narrow = workload(width // 2)
  wide_ids, wide = workload(width)
  np.testing.assert_array_equal(ids, wide_ids)
  assert wide["forward_live_windows_per_head"] == (
      narrow["forward_live_windows_per_head"] + 1
  ) // 2
  assert narrow["forward_groups_per_head"] == wide["forward_groups_per_head"]
  assert wide["forward_empty_rows_per_head"] == int(case == "empty")
  groups = wide["forward_groups_per_head"]
  assert sum(w * n for w, n in groups.items()) == wide["forward_tiles_per_head"]


def test_forward_marginal_requires_equal_dma_and_matching_mxu_work():
  peak = 524_288 * 2e9

  def record(n):
    return dict(
        case="fwd_full8" if n == 8 else "fwd_full", forward_tile="1024x8192x512",
        forward_live_windows_per_head=1, forward_tiles_per_head=n,
        forward_kernel_ms=0.1 + n * 0.001, forward_estimated_mxu_ms=n * 1024 / 2e6,
        forward_step_counters=dict(
            DMA_SIMPLE_INSTRUCTION=2, DMA_STRIDED_INSTRUCTION=4,
            VECTOR_ISSUE=512 + n * 1100, SCALAR_ISSUE=256 + n * 1110,
            MXU_BUSY_1=128 * n, MXU_BUSY_2=960 * n,
            MATMUL_VREG_BF16_MXU_0=64 * n, MATMUL_VREG_BF16_MXU_1=64 * n,
            MATMUL_VREG_F32_MXU_0=128 * n, MATMUL_VREG_F32_MXU_1=128 * n,
        ),
    )

  short, long = record(8), record(16)
  delta = bench._forward_group_delta(short, long, 1, peak)
  assert delta["cycles_per_group"] == 8192
  assert delta["marginal_mxu_pct"] == pytest.approx(51.2)
  assert delta["per_group"]["VECTOR_ISSUE"] == 8800
  for key in ("DMA_SIMPLE_INSTRUCTION", "DMA_STRIDED_INSTRUCTION", "MXU_BUSY_2"):
    bad = record(16)
    bad["forward_step_counters"][key] += 5
    assert bench._forward_group_delta(short, bad, 1, peak) is None
  assert bench._forward_group_delta(short, dict(long, case="fwd_edge"), 1, peak) is None


def test_marginal_issue_excludes_fixed_work_and_rejects_inconsistent_traces():
  def record(n):
    tiles = 2 * n
    return dict(
        case=f"n{n}g1", compute_tiles_per_head=n, kernel_ms=1 + tiles * 0.003,
        step_counters=dict(
            CYCLES=12345 + tiles * 6000, SYNC_WAIT=22 + tiles * 900,
            MXU_BUSY_1=tiles * 832, MXU_BUSY_2=tiles * 4000,
            VECTOR_ISSUE=987 + tiles * 4800, DMA_STRIDED_INSTRUCTION=45,
            MATMUL_VREG_BF16_MXU_0=tiles * 576,
            MATMUL_VREG_BF16_MXU_1=tiles * 528,
            MATMUL_VREG_F32_MXU_0=4, MATMUL_VREG_F32_MXU_1=4,
        ),
    )

  four, eight = record(4), record(8)
  delta = bench._four_tile_delta(four, eight, 2)
  assert delta["balanced_cycles"] == 4416
  assert delta["non_sync_cycles"] == 5100
  assert delta["issued_bundles"] == 4800
  assert delta["ns_per_subtile"] == pytest.approx(3000)
  assert bench._four_tile_delta(four, dict(eight, case="n8g32"), 2) is None
  for key in ("DMA_STRIDED_INSTRUCTION", "MXU_BUSY_2"):
    bad = record(8)
    bad["step_counters"][key] += 128
    assert bench._four_tile_delta(four, bad, 2) is None
  del eight["step_counters"]["CYCLES"]
  assert bench._four_tile_delta(four, eight, 2) is None


def test_coalesced_group_counts_preserve_masked_work():
  cfg = bench.sk.SplashConfig(
      block_q=128, block_kv=1024, block_kv_compute=128,
      block_q_dkv=128, block_kv_dkv=1024, block_kv_dkv_compute=128,
      bwd_segment_schedule=True, bwd_compact_rows=True,
      q_layout=bench.sk.QKVLayout.SEQ_MINOR,
      k_layout=bench.sk.QKVLayout.SEQ_MINOR,
      v_layout=bench.sk.QKVLayout.SEQ_MINOR,
      softmax_scale=72**-0.5, combine_log2_scale=True,
      **bench._VARIANTS["compact_coalesce"],
  )
  ids = bench.sk.SegmentIds(
      jnp.ones(128, jnp.int32), jnp.repeat(jnp.array([-1] + [1] * 7), 128)
  )
  work = bench.tile_work(cfg, ids, jnp.zeros((1, 128)))
  assert work["coalesced_groups_per_head"] == {1: 1, 2: 1, 4: 1}
  assert work["compute_tiles_per_head"] == 7
  assert work["score_positions_per_head"] == 7 * 128**2


@pytest.mark.parametrize("case", bench._PROGRAM_PROBES)
def test_program_probes_hold_kv_rows_and_work_fixed(case):
  cfg = bench.sk.SplashConfig(
      block_q=128, block_kv=1024, block_kv_compute=128,
      block_q_dkv=128, block_kv_dkv=1024, block_kv_dkv_compute=128,
      bwd_segment_schedule=True, bwd_compact_rows=True,
      q_layout=bench.sk.QKVLayout.SEQ_MINOR,
      k_layout=bench.sk.QKVLayout.SEQ_MINOR,
      v_layout=bench.sk.QKVLayout.SEQ_MINOR,
      softmax_scale=72**-0.5, combine_log2_scale=True,
      **bench._VARIANTS["compact_coalesce"],
  )
  seg = bench._segments(case, cfg, 512, 4096)
  work = bench.tile_work(cfg, seg, jnp.zeros((1, 512)))
  assert work["kv_rows_per_head"] == 2
  assert work["programs_per_head"] == (4 if case == "two_rows" else 8)
  assert work["compute_tiles_per_head"] == 32
  assert work["coalesced_groups_per_head"] == (
      {1: 0, 2: 16, 4: 0} if case == "split_holes" else {1: 0, 2: 0, 4: 8}
  )
  assert bench.workload(*seg, 1, 72)[0] == 10 * 72 * 512 * 1024


def test_program_delta_requires_equal_work():
  def record(n):
    return dict(
        kv_rows_per_head=2, coalesced_groups_per_head={4: 64},
        compute_tiles_per_head=256, programs_per_head=n,
        kernel_ms=5 + 8 * n * 0.0007,
        step_counters=dict(
            MATMUL_VREG_BF16_MXU_0=512, MATMUL_VREG_BF16_MXU_1=512,
            EUP_INSTRUCTION=100, SCALAR_ISSUE=200 + 8 * n * 939,
        ),
    )

  lo, hi = record(32), record(64)
  delta = bench._program_delta(lo, hi, 8)
  assert delta["extra_programs"] == 256
  assert delta["ns_per_program"] == pytest.approx(700)
  assert delta["counters_per_program"]["SCALAR_ISSUE"] == 939
  assert bench._program_delta(lo, dict(hi, kv_rows_per_head=3), 8) is None
  hi["step_counters"]["EUP_INSTRUCTION"] += 1
  assert bench._program_delta(lo, hi, 8) is None


def test_empty_control_issues_no_matrix_work():
  config = bench.sk.SplashConfig(
      block_q=128, block_kv=1024, block_kv_compute=128,
      block_q_dkv=128, block_kv_dkv=1024, block_kv_dkv_compute=128,
      bwd_segment_schedule=True, bwd_compact_rows=True,
      q_layout=bench.sk.QKVLayout.SEQ_MINOR,
      k_layout=bench.sk.QKVLayout.SEQ_MINOR,
      v_layout=bench.sk.QKVLayout.SEQ_MINOR,
      softmax_scale=72**-0.5, combine_log2_scale=True,
      **bench._VARIANTS["compact_coalesce"],
  )
  ids = bench._segments("empty", config, 256, 2048)
  assert bench.forward_tile_work(config, ids)["forward_tiles_per_head"] == 0
  work = bench.tile_work(config, ids, jnp.full((1, 256), -jnp.inf))
  assert work["compute_tiles_per_head"] == 0
  assert work["score_positions_per_head"] == 0


@pytest.mark.parametrize("forward", [True, False])
def test_issue_budget_checks_instruction_mix_and_is_independent_of_clock(forward):
  prefix = "forward_" if forward else ""
  peak = 524_288 * 2e9
  base = dict(
      MATMUL_VREG_BF16_MXU_0=0, MATMUL_VREG_BF16_MXU_1=0,
      MATMUL_VREG_F32_MXU_0=8, MATMUL_VREG_F32_MXU_1=8,
      MXU_BUSY_1=0, MXU_BUSY_2=32, VECTOR_ISSUE=123, SCALAR_ISSUE=456,
  )
  counters = dict(base, VECTOR_ISSUE=5123, SCALAR_ISSUE=6456)
  if forward:
    counters.update(
        MATMUL_VREG_BF16_MXU_0=8, MATMUL_VREG_BF16_MXU_1=120,
        MATMUL_VREG_F32_MXU_0=248, MATMUL_VREG_F32_MXU_1=24,
        MXU_BUSY_1=490, MXU_BUSY_2=32 + 779,
    )
    floor, assigned, busy = 1024, 1024, 1269
  else:
    counters.update(
        MATMUL_VREG_BF16_MXU_0=576, MATMUL_VREG_BF16_MXU_1=528,
        MXU_BUSY_1=660, MXU_BUSY_2=32 + 4086,
    )
    floor, assigned, busy = 4416, 4608, 4746
  empty = {prefix + "step_counters": base, prefix + "estimated_mxu_ms": 0}
  record = {
      prefix + "step_counters": counters,
      prefix + "estimated_mxu_ms": floor / 2e6,
      prefix + "mxu_issue_pct": 70,
      prefix + "clock_adjusted_issue_pct": 80,
  }
  budget = bench._issue_budget(empty, record, forward=forward, peak=peak)
  assert budget["balanced_cycles"] == floor
  assert "nominal_kernel_cycles" not in budget
  assert budget["single_busy_equivalent_loss_cycles"] == busy - floor
  record[prefix + "kernel_ms"] = 0.004
  budget = bench._issue_budget(empty, record, forward=forward, peak=peak)
  assert budget["nominal_kernel_cycles"] == pytest.approx(8000)
  assert budget["estimated_both_idle_cycles"] == pytest.approx(8000 - busy)
  assert budget["gap_to_90_cycles"] == pytest.approx(8000 - floor / 0.9)
  short = {**record, prefix + "kernel_ms": 0.0005}
  mismatch = bench._issue_budget(empty, short, forward=forward, peak=peak)
  assert "estimated_both_idle_cycles" not in mismatch
  assert budget["assigned_cycles"] == assigned
  assert budget["cycles_per_mxu"] == ([1024, 1024] if forward else [4608, 4224])
  assert budget["assigned_remaining_after_issue_cycles"] == pytest.approx(
      assigned / 0.9 - 6000
  )
  assert budget["remaining_after_issue_cycles"] == pytest.approx(floor / 0.9 - 6000)
  assert budget["assigned_target_90_cycles"] == pytest.approx(assigned / 0.9)
  assert budget["assigned_mxu_issue_pct"] == pytest.approx(70 * assigned / floor)
  assert budget["assigned_clock_adjusted_issue_pct"] == pytest.approx(
      80 * assigned / floor
  )
  assert budget["unpaired_beyond_assignment_cycles"] == busy - assigned
  assert budget["busy_only_ceiling_pct"] == pytest.approx(100 * floor / busy)
  assert budget["remaining_after_busy_cycles"] == pytest.approx(floor / .9 - busy)
  assert budget["extra_vector_issue"] == 5000
  assert budget["extra_scalar_issue"] == 6000
  for key in ("MXU_BUSY_1", "MATMUL_VREG_BF16_MXU_1", "MATMUL_VREG_F32_MXU_0"):
    counters[key] += 4
    assert bench._issue_budget(empty, record, forward=forward, peak=peak) is None
    counters[key] -= 4
  del counters["VECTOR_ISSUE"]
  assert bench._issue_budget(empty, record, forward=forward, peak=peak) is None


@pytest.mark.parametrize("q_blocks,programs", [(4, 1), (8, 2), (5, 5)])
def test_grouped_q_counts_dma_windows_not_compute_tiles(q_blocks, programs):
  layout = bench.sk.QKVLayout.SEQ_MINOR
  cfg = bench.sk.SplashConfig(
      block_q=128, block_kv=1024, block_kv_compute=128,
      block_q_dkv=128, block_kv_dkv=1024, block_kv_dkv_compute=128,
      q_layout=layout, k_layout=layout, v_layout=layout,
      softmax_scale=72**-0.5, combine_log2_scale=True,
      bwd_segment_schedule=True, bwd_compact_rows=True,
      **bench._VARIANTS["compact_q4"],
  )
  ids = bench.sk.SegmentIds(
      jnp.ones(q_blocks * 128, jnp.int32), jnp.ones(1024, jnp.int32)
  )
  work = bench.tile_work(cfg, ids, jnp.zeros((1, ids.q.size)))
  assert work["programs_per_head"] == programs
  assert work["compute_tiles_per_head"] == 8 * q_blocks
  assert work["coalesced_groups_per_head"] == {1: 0, 2: 0, 4: 2 * q_blocks}


def test_isa_counts_only_addressed_bundles_and_resolves_mxu_assignments():
  counts = bench._isa_counts([
      "header vpop vld",
      "  0xabc: vmatmul.mubr.bf16.mrb[0].mxu1 %v0; vmatmul.bf16.mxu0 %v1",
      "0x010 PF: vmatpush1.xpose %v0; vpop.8x128 %v2 /* vmatmul.mxu1 */",
      "0x040 LB: vld %v3; vst %v4; vxpose %v5",
  ])
  assert counts == dict(
      bundles=3, vmatmul=2, vmatmul_per_mxu=[1, 1], vmatpush1=1, vpop=1,
      vld=1, vst=1, vxpose=1,
  )
  with pytest.raises(ValueError, match="MXU assignment"):
    bench._isa_counts(["0x01: vmatmul.bf16 %v0"])


def test_isa_counts_spills_and_pop_sources_per_instruction():
  counts = bench._isa_counts([
      "0x01: sst [smem:[#allocation1_spill]] ;; vld [vmem:[#ordinary]]",
      "0x02: vst [vmem:[#allocation2_spill]] ;; vld [vmem:[#allocation2_spill]]",
      "0x03: vpop.f32.mrb[3].mxu1 ;; vpop.erf /* vpop.erf */",
      "0x04: vpop.xlane.xlu0 ;; vpop.trf.xlu1 ;; vbcast.lane ;; vmatprep.mubr",
  ])
  assert counts == dict(
      bundles=4, vmatmul_per_mxu=[0, 0], vld=2, vst=1, vld_spill=1, vst_spill=1,
      vpop=4, vpop_mrb=1, vpop_erf=1, vpop_xlane=1, vpop_trf=1,
      vbcast=1, vmatprep=1,
  )


def test_explicit_mxu_variant_requires_opt_in(monkeypatch, capsys):
  monkeypatch.setattr(sys, "argv", ["bench", "--variants", "compact_q4_pair"])
  with pytest.raises(SystemExit) as error:
    bench.main()
  assert error.value.code == 2
  assert "require --enable-explicit-mxu" in capsys.readouterr().err


def test_summarize_forward_bundles(tmp_path, monkeypatch, capsys):
  dump = tmp_path / "splash_mha_fwd_segmented-71-final_bundles.txt"
  dump.write_text(
      "0x001: vcmp.f32 %v1; vsel %v0; vmax.xlane.8x128.f32 %v2\n"
      "0x002: vmul %v4; vsub.f32 %v5; vexp2.f32 %v6 /* vexp2 */\n"
      "0x003: vmatmul.f32.mxu1 %v1; vmatmul.bf16.mxu0 %v0\n"
  )
  (tmp_path / "splash_mha_fwd-70-schedule-analysis-final_bundles.txt").touch()
  monkeypatch.setattr(sys, "argv", ["bench", "--summarize-isa", str(tmp_path)])
  bench.main()
  result = json.loads(capsys.readouterr().out.removeprefix("ISA "))
  assert result["path"] == str(dump)
  assert result["vmatmul_per_mxu"] == [1, 1]
  for op in ("vcmp", "vsel", "vmul", "vsub", "vmax", "vexp2"):
    assert result[op] == 1
