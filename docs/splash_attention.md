## Splash Attention

Splash Attention is an experimental TPU op in Tokamax. The forward schedule
reuses packed subtile states for shared one-dimensional segment IDs. The new
configuration options below control the forward and fused backward passes.

For the current v7x kernel, see the [matched issue budgets](#mixed-ids-what-prevents-90)
for forward and backward. The measurements below also include earlier
variants; compare only rows with the same mapping and clock convention.

### Packed MHA on TPU v7x

The following configuration was tested with Q `[8, 32768, 72]` and K/V
`[8, 1048576, 72]` in BF16 on one logical v7x device. It keeps the public
`kernel(q, k, v, segment_ids)` interface and the online softmax forward path.
The scheduling options, including `fwd_pv_rowsum`, default to `False`.

```python
from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_kernel as sk

layout = sk.QKVLayout.SEQ_MINOR
config = sk.SplashConfig(
    block_q=512, block_kv=2048, block_kv_compute=512,
    block_q_dkv=1024, block_kv_dkv=8192, block_kv_dkv_compute=1024,
    q_layout=layout, k_layout=layout, v_layout=layout,
    softmax_scale=72**-0.5, combine_log2_scale=True,
    bwd_segment_schedule=True, bwd_compact_rows=True,
    bwd_skip_disjoint_subtiles=True, bwd_scale_after_dot=True,
    bwd_defer_transpose=True, bwd_fold_scale=True,
)
kernel = sk.make_splash_mha_single_device(
    sk.mask_lib.FullMask((32768, 1048576)), config=config
)
```

* `bwd_segment_schedule` builds a KV-major grid on the device for full-mask
  MHA with the default mask value. Three FP32 dQ slots rotate across KV rows.
  Grouped IDs, MQA, GQA and existing sparse mask grids keep their original
  schedule. The forward pass retains its own layout and normalization rules.
* `bwd_compact_rows` requires the segment schedule. It omits empty KV rows,
  aliases zero-filled dK/dV, and rotates dQ slots by retained row rank. Per-sign
  ID ranges conservatively select candidates. A match on any batch lane keeps
  the tile. The kernel checks exact equality even when ranges have holes.
  Unsafe saved LSE values disable pruning for the affected Q block. A single
  no-op handles an empty grid. Up to 4096 KV blocks and 256 Q blocks, each
  entry fits in one int32. The full grid capacity must still fit in TPU SMEM.
* `bwd_defer_transpose` retains `[KV, D]` FP32 dK/dV accumulators in VMEM on
  the native sequence-minor path. Each KV row is cast and transposed once on
  writeback. The extra VMEM padding can hurt other geometries. The existing
  `bwd_scale_after_dot` changes BF16 rounding by moving the scale past the dot.
* `bwd_fold_scale` fuses empty-query handling into the segment mask for the
  packed sequence-minor path. With `bwd_scale_after_dot` it also moves the
  dQ and dK scale to FP32 writeback. This can change FP32 rounding. Packed
  schedules use all eight upper bits for skip flags (all set for a no-op).
  Other schedules support up to six skip flags alongside the block kind.
* `bwd_sort_segments` sorts Q and KV by ID independently before scheduling,
  then restores dQ, dK and dV to input order. Use this only with the segment
  schedule and highly interleaved IDs. It preserves the original forward
  tensors and can change accumulation order.
* `bwd_coalesce_subtiles` combines contiguous active subtiles in the packed
  backward path. `fwd_pv_rowsum` uses spare PV columns for the row sum.
  Both can change rounding; the latter also changes saved LSE. See the
  [coalescing measurements](#coalescing-active-kv-runs-and-using-spare-pv-columns).
* `fwd_interleave_vpu` starts the independent `P @ V` product before the
  forward row-sum and online-coefficient vector work. `bwd_interleave_vpu`
  starts the independent `V @ dO` product before backward QK scaling, masking
  and exponentiation. Both flags preserve the expression results and only
  change equation order. They are opt-in because the benefit depends on the
  TPU scheduler and tile shape.

### P7 VPU interleave trial

The matched P7 trial `exp-wwr0k9svqs` used `mixed_256k`, forward tile
`1024x16384x512`, backward tile `1024x4096x1024`, `compact_q4`, and seven
timing repeats per configuration. The flags stayed disabled in the default
path.

| 配置 | Forward kernel | Fused kernel | VECTOR issue | MRB result wait | VMEM store queue full |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 2.265907 ms | 4.836383 ms | 10.103M | 131.2K | 464 |
| `fwd_interleave_vpu` | 2.265648 ms | 4.836354 ms | 10.103M | 131.2K | 464 |
| `bwd_interleave_vpu` | 2.265421 ms | 5.377022 ms | 10.878M | 206.0K | 12,868 |
| both flags | 2.265761 ms | 5.377552 ms | 10.878M | 206.0K | 12,868 |

The forward flag is effectively covered by the existing packed `P @ [V|1]`
path for this geometry. The backward flag balances the BF16 MXU instruction
counts at `1.117M / 1.117M`, compared with `1.166M / 1.069M` in the baseline,
but increases matrix push work, result waits and store-queue pressure. It is
therefore retained as an opt-in experiment and should remain off for this P7
mapping.

### P7 summary for the current mapping

The following table records experiment `exp-cfmz1r6wni` with
`--xla_tpu_dvfs_p_state=7`, explicit MXU control disabled by default,
`mixed_256k` segment IDs, forward tile `1024x16384x512`, and backward tile
`1024x4096x1024`. The MXU bounds use the v7x nominal frequency of 2.203 GHz.

| 指标 | Forward | Backward |
| --- | ---: | ---: |
| 有效计算理论下界 | 0.412 ms | 1.030 ms |
| HBM 理论下界 | 0.043 ms | 0.717 ms |
| 当前映射的 MXU 指令下界 | 1.759 ms | 4.057 ms |
| 当前物理分配下界 | 1.759 ms | 4.234 ms |
| XProf 实测 kernel | 2.2649 ms | 4.8336 ms |
| MXU 指令下界效率 | 77.66% | 83.94% |
| 90% MXU 效率所需时间 | 1.954 ms | 4.508 ms |
| XProf 实测整个设备执行 | 未采集 | 未采集 |
| 端到端实测 | 2.979 ms | 6.061 ms |
| Useful roofline | 13.83% | 16.99% |
| 90% roofline 所需时间 | 0.458 ms | 1.144 ms |

`端到端实测` uses the benchmark's synchronized host-side median.
`Useful roofline` is `max(有效计算理论下界, HBM 理论下界) / 端到端实测`,
matching the calculation used in the supplied table. The P7 run used
`--check-full` and passed. A separate XProf device-lane trace was not saved
for this run, so the device-execution row is left unfilled instead of
reusing the previous experiment's values.

### Earlier matched P7 comparison

The previous baseline experiment `exp-dkaslioobh` did not set a DVFS
P-state. It was rerun with the same baseline code and arguments plus
`--xla_tpu_dvfs_p_state=7` as experiment `exp-u4jizfee0l`. Compared with the
earlier P7 result `exp-52rx8kiexy`, the matched comparison is below.

| 阶段 | P7 优化前 kernel | P7 当时 kernel | kernel 提升 | P7 优化前端到端 | P7 当时端到端 | 端到端提升 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward | 3.878 ms | 2.988 ms | 22.95% | 4.701 ms | 3.680 ms | 21.72% |
| Backward | 5.204 ms | 4.803 ms | 7.70% | 6.475 ms | 6.070 ms | 6.25% |

The backward geometry is the same `1024x8192x1024` in both P7 runs. The
baseline uses its default forward tile, while the earlier result uses
`1024x4096x512`, so the Forward comparison includes the tile change.
The earlier comparison against the non-P7 table overstated the optimization
gain because it mixed P-state and code changes.

### Reproduction and measurements

Run from the checkout with the TPU extra installed. The tile order is
`block_q_dkv x block_kv_dkv x block_kv_dkv_compute`.

```sh
python -m tokamax.experimental.utils.tuning.tpu.splash_backward_benchmark \
  --tiles 1024x8192x1024 --variants compact_fold --repeats 9 \
  --cases mixed_256k short long spread repeated dense --diagnostics --check-full
```

Use `--forward-tile` to select the forward geometry independently.
The benchmark warms up three times and takes the median synchronized wall
clock time. It saves the actual forward output and internal LSE outside the
measurement. The pullback includes Di, schedule construction, zero fills,
Pallas, layout conversions and the dQ reduction. `--diagnostics` times a
standalone initialization and a mixed-ID schedule separately. It also reports
forward time, active/full subtiles and forward compute and traffic bounds. Their costs
can overlap in the compiled pullback. Each variant checks a small public VJP
against dense FP32. `--check-full` additionally compares all gradients of the
first tile and variant on each selected case against an unpruned Splash
backward with FP32 partials. The relative L2 tolerance is 1% per gradient.

Results on 2026-12-15 with JAX 0.12.1, experiment `exp-dkaslioobh`.
All times are milliseconds. The compute and HBM columns are independent
useful-work lower bounds. The MXU column estimates the minimum time to issue
matrix instructions with the actual tiling, including nonmatching positions.
These bounds overlap and must not be added. Roofline uses only useful work.

| IDs | Useful pairs in tiles | Compute | HBM | MXU | Backward | Roofline | Max relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed_256k` | 77.83% | 1.030 | 0.717 | 4.057 | 7.251 | 14.20% | 0.3134% |
| `short` | 4.05% | 0.016 | 0.716 | 1.187 | 3.141 | 22.79% | 0.3135% |
| `long` | 79.99% | 1.339 | 0.721 | 5.132 | 8.826 | 15.17% | 0.3133% |
| `spread` | 3.13% | 0.167 | 1.348 | 16.421 | 27.468 | 4.91% | 0.3132% |
| `repeated` | 14.71% | 24.478 | 1.348 | 510.487 | 734.653 | 3.33% | 0.3136% |
| `dense` | 100% | 171.352 | 1.348 | 525.481 | 756.390 | 22.65% | 0.3133% |

Device medians from nine further XProf steps in the same experiment are
shown below. Forward saves O and raw LSE with online normalization and
`512x2048x512` tiles. Both device columns include the corresponding kernel.
Wall times were measured separately, outside tracing. Add `--profile-dir
/tmp/splash-traces` to the benchmark to save traces by tile, variant, case
and phase. Read the TPU `XLA Modules` and `XLA Ops` lanes in XProf.

| IDs | Forward wall | Forward device | Forward kernel | Backward device | Backward kernel |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mixed_256k` | 5.276 | 4.968 | 4.379 | 6.979 | 6.003 |
| `short` | 1.958 | 1.684 | 1.095 | 2.860 | 1.884 |
| `spread` | 10.788 | 9.889 | 9.302 | 26.169 | 25.193 |

Forward useful work counts QK and PV (`4 * heads * D * matching_pairs`).
Minimum bytes count Q, the active K/V tokens, O, LSE and IDs. For mixed IDs
these give 0.412 ms compute and 0.043 ms HBM, or 7.81% of useful roofline.
The forward schedule visits 899 subtiles per head, 665 of them fully matching.
The three largest `select_reduce_fusion` operations take a combined 0.445 ms
outside the kernel. The schedule sort takes 0.029 ms.

The forward bundle (`exp-4vj3ih8eon`) has 1,280 BF16 and 2,560 F32-input
`vmatmul` instructions across 20 static copies of the `512x512` body. Each
body issues 64 BF16 QK instructions and 128 F32-input PV instructions. The
latter stream eight rows every four cycles versus sixteen every eight for
BF16. At peak issue rate the two MXUs take `(64*8 + 128*4)/2 = 512` cycles
per active subtile. For 899 subtiles per head this is 1.672 ms, or 38.2% of
the 4.379 ms kernel. The online dependency chain is QK, row max, exp2,
row sum and PV, with a rescale of the previous accumulator. Cross-lane max
and sum each require 141 cycles from issue to a no-wait `vpop`.
Independent work can overlap
these latencies, so they cannot be added directly to the matrix floor.

Increasing forward tiles to `1024x4096x1024` raised the mixed matrix floor
to 1.882 ms, but reduced the number of online updates per head to 253 and
wall time from 5.288 to 4.507 ms. Relative L2 versus the original tile was
0.1134% for O and 2.24e-8 for LSE. `spread` slowed from 10.776 to 16.699 ms.
This is consistent with better amortization of per-tile work for mixed IDs.
It does not isolate a specific stall. Use `--forward-tile 1024x4096x1024`
to compare these configurations while keeping the backward geometry fixed.
Forward `1024x8192x1024` failed compilation with a scoped VMEM allocation
of 33.59M against the 32.00M limit. This is the compiler's scoped allocation
limit, distinct from total device VMEM. The backward kernel fits that tile.

A subsequent forward comparison (`exp-8k5j6hz7vc`, 13 synchronized repeats)
removed the duplicate coarse overlap test for grids without explicit row
indices. A nonzero packed subtile word already proves at least one subtile
will run. The test uses `!= 0` because the last full subtile can set bit 31.
The first two rows compare the same geometry before and after this change.
O and saved LSE had zero relative L2 difference on all three ID distributions.
The last two rows change geometry and use the new schedule only.

| Forward tile | Mixed (ms) | Short (ms) | Spread (ms) |
| --- | ---: | ---: | ---: |
| `512x2048x512` | 5.253 → 5.203 | 1.972 → 1.902 | 11.150 → 10.708 |
| `1024x4096x1024` | 4.534 → 4.477 | 2.002 → 1.935 | 17.137 → 16.908 |
| `1024x4096x512` | 4.342 | 1.822 | 16.116 |
| `512x4096x1024` | 4.840 | 1.804 | 8.925 |

Changing the compute tile to 512 in the third row changes online softmax
rounding. Relative L2 was at most 0.148% for O and 2.84e-8 for LSE versus
`1024x4096x1024`. Mixed useful forward roofline was 9.49% at 4.342 ms.
A separate KV-major online experiment (`exp-6kkiqdgqow`, `512x2048x512`)
reduced static `vmatmul` count from 3,840 to 1,680 while `vmatpush1` rose
from 400 to 1,480. Mixed time increased from 5.253 to 5.739 ms. This
experimental layout is omitted. Earlier profile numbers above describe the
original forward schedule.

On mixed IDs, the backward kernel accounts for 86.0% of device time.
The two dK/dV zero fills took 0.356 and 0.362 ms. Together they write
2.416 GB at about 3.37 TB/s (91% of peak). dQ initialization and reduction
took 0.068 and 0.094 ms. The schedule sort took 0.005 ms, excluding range
construction and packing. The 0.272 ms wall/device difference is a
cross-run residual, not a direct measurement of dispatch. The 1.946 ms gap
between 6.003 ms and the MXU floor includes pipeline inefficiency and other
work. Static bundles cannot distinguish VMEM stalls from vector, DMA or
instruction dependencies. Treat 4.057 / 6.003 = 67.6% as a modeled issue
rate, not a hardware utilization counter.

### Diagnosing the issue limit on v7x

Reproduce the controlled profiles (`exp-seai9kgn58`, seven steps; independent
repeat `exp-kk52yfrrze`):

```sh
python -m tokamax.experimental.utils.tuning.tpu.splash_backward_benchmark \
  --tiles 1024x8192x1024 --variants compact_fold --forward-tile 1024x4096x512 \
  --cases mixed_256k n1g1 n8g1 n8g32 --kernel-profile --repeats 7
```

`--kernel-profile` extracts the median duration from the TPU `XLA Ops` lane.
`mxu_issue_pct` divides the balanced, nominal-clock matrix instruction floor
by **kernel** time, not pullback wall time or useful FLOPs. `step_counters`
are single-device TCS trace totals divided by repeats, including work outside
Splash. In particular, `MXU_BUSY_0`, `CYCLES` and `SYNC_WAIT` include time
between calls; they cannot measure kernel idle time or DMA stalls. Use matched
case differences. The benchmark reports no counter dictionary if the expected
v7x trace counters are absent or ambiguous.

| IDs | KV rows / programs / subtiles per head (backward) | Backward kernel (ms) | Forward kernel (ms) |
| --- | ---: | ---: | ---: |
| `mixed_256k` | 6 / 62 / 253 | 6.006 | 3.621 |
| `n1g1` | 32 / 32 / 32 | 1.266 | 0.676 |
| `n8g1` | 32 / 32 / 256 | 6.319 | 3.291 |
| `n8g32` | 1 / 32 / 256 | 5.902 | 3.291 |

`nNgG` assigns G consecutive Q blocks to the same KV row and makes N of
its eight subtiles match. Unused KV positions have ID -1. From `n1g1` to
`n8g1` the number of strided DMA instructions is unchanged in backward. Divide
step differences by `8 * (256 - 32)` to isolate an extra `1024x1024` subtile.
Forward instead adds `8 * (512 - 64)` fully matching `1024x512` subtiles.
These are marginal costs, not per-kernel counter samples.

| Per extra subtile | Backward | Forward |
| --- | ---: | ---: |
| BF16 `vmatmul` on MXU0 / MXU1 | 576 / 528 | 64 / 64 |
| F32-input `vmatmul` on MXU0 / MXU1 | 0 / 0 | 128 / 128 |
| Balanced MXU floor (cycles) | 4416 | 1024 |
| Both / one MXU busy (cycles) | 4001 / 829 | 892 / 265 |
| `VECTOR_ISSUE` (bundles) | 4756 | 1339 |
| VALU instructions / 4 slots | 2192 | 852 |
| EUP instructions | 1024 | 640 |
| `PPM_SELF_THROTTLE` / `MATMUL_PATH_RESERVED` / `MRB_RESULT_WAIT` | 176 / 99 / 97 | 6 / <1 / 3 |
| Elapsed time at nominal frequency (cycle equivalents) | 6212 | 1608 |

* **Backward:** the MXUs have the largest individual arithmetic demand, but
  the pipeline does not keep both busy. `2 * MXU_BUSY_2 + MXU_BUSY_1` matches
  `8 * BF16 + 4 * F32` before rounding. Retaining the physical assignment
  requires at least `576 * 8 = 4608` cycles, versus 4416 with ideal balance.
  About 4831 cycles have at least one MXU busy. The 90% budget is 4907 cycles,
  leaving only 76 cycles at the observed pairing. Just rebalancing the two
  units cannot close the gap. The remaining nominal time includes gaps,
  synchronization and possible clock gating; it is **not** a measured stall
  count. The wait counters are not additive. See `units/mxu/isa/vmatmul.md`
  for 8/4-cycle issue intervals, 211-cycle BF16 result latency, and the
  PPM ramp after interruptions. On mixed IDs the BF16 counts are exactly
  `2024 * (576, 528)`. The balanced floor is 4.057 ms (67.6%); 90% needs
  **4.508 ms** or less. With the assignment fixed the floor is 4.234 ms.
* **Forward:** the 1339 issued bundles alone exceed the 1138-cycle budget
  for 90% of the 1024-cycle floor. Even the busiest VALU slot has 1234
  instructions. These are observed scheduling costs, not proof that every
  VALU slot is saturated. The online reduction, normalization and PV schedule
  needs fewer bundles or better overlap; adding MXU throughput alone will not
  fix it. Mixed has 473 active subtiles per head, 302 fully matching. Its
  matrix floor is 1.759 ms (48.6% of measured kernel time).
* **VMEM and DMA:** backward has 4392 loads and 3598 stores per extra
  subtile, including 905 stores on `misc`. The full mixed step records zero
  store-queue-full and DMA-request-delay events, one VMEM load-slot conflict,
  about 930 busy-bank reads and zero ERF waits. A representative static span
  between the first and last `vmatmul` of one subtile has 3912 of 4275 plain `vld` and 3204
  of 3258 plain `vst` marked `_spill`. These consume issue slots even without
  bank stalls. There is no evidence of a dominant bank, EUP or DMA-request
  stall in the marginal work. This does not exclude waits at row boundaries.
* **KV row transitions:** `n8g1` to `n8g32` saves 0.416 ms at unchanged
  matrix count. Each extra row per head costs about 3014 issued bundles,
  2624 stores, 2048 loads and six strided DMA instructions, including scratch
  initialization and writeback. Mixed already has only six rows. The separate
  dense dK/dV zero fills are bandwidth-limited, not part of the 6.006 ms.

A diagnostic-only ablation (`exp-dbey99q1h9`) used the two `n8` cases, where
all eight executed subtiles match in full and no query is empty. Both cases
execute exactly 1104 BF16 matrix instructions per subtile in each variant.

| Backward kernel (ms) | `n8g1` | `n8g32` |
| --- | ---: | ---: |
| Skip checks and exact mask | 6.317 | 5.898 |
| No subtile skip checks | 6.248 | 5.835 |
| No per-element segment/empty-row mask | 6.052 | 5.637 |
| Neither | 6.085 | 5.660 |

Removing only the mask saves about 4% and reduces single-MXU busy cycles
from 830 to 384 per subtile on `n8g32`. Removing skip checks alone saves
about 1%. The effects are not additive: removing both worsens pairing and
increases `MATMUL_PATH_RESERVED`. The unmasked experiment is invalid for
mixed IDs and is not a production option. Neither change explains most of
the missing throughput. A 15-step repeat (`exp-alpsogj700`) recorded zero
PWRMGR core `CLOCKS_SKIPPED` events on mixed IDs; the nonzero TCS
`PPM_SELF_THROTTLE` count should not be read as a thermal clock drop.

#### Clock calibration and the 90% target

The BF16 device peak implies `1155e12 / 524288 = 2.203 GHz`. Three long
backward traces (`exp-yxarld6hgy`) measured an effective TCS counter rate
of **1.887, 1.878 and 1.887 GHz**. Each profile ran 225 synchronized
pullbacks between two three-step profiles. Subtract the mean of the two
short runs from the long run for both `CYCLES` and elapsed host time from
entering the trace context manager through the final device synchronization.
Divide the two differences. There were zero PWRMGR `CLOCKS_SKIPPED` events.
The measurement includes profiler startup and host gaps. It estimates a
counter rate across calls and cannot replace a kernel-local LCC/GTC reading
(see `units/scalar/isa/srdreg_sdiag.md`).

As a cross-check, `exp-pp6ijqdi6i` measured 2816 ns of marginal backward
time and 5274 incremental `CYCLES - SYNC_WAIT` per subtile, or 1.873 GHz
assuming no incremental sync cost. Forward gave 729 ns and 1376 cycles
(1.887 GHz). Across the two backward cases the issue count grew by 4756
bundles per subtile. The gap between 5274 and 4756 is about 518 cycles.
At the observed issue count, even an ideal run without those 518 cycles
would have just 151 cycles left for overhead under the 4907-cycle budget.
Forward issued 1339 bundles in the corresponding 1376 cycles. This points
to the compiled bundle schedule as the first place to optimize forward.

An independent BF16 `12288³` GEMM (`exp-x4buohro06`) issued 887040
`vmatmul` per MXU in 4.047 ms, with 7096320 dual-busy cycles and zero
single-busy cycles. That gives 93.3% at 1.88 GHz and 79.6% at 2.203 GHz.
The shared device can sustain a high degree of pairing on a dense workload.

Use `--assume-clock-ghz 1.88` to report an additional sensitivity estimate.
The benchmark keeps the original denominator. For mixed backward, the
balanced 8937984 cycles cost 4.754 ms at 1.88 GHz, giving about 79.2%
issue efficiency and a 5.282 ms budget at 90%. The original 4.508 ms budget
requires at least 1.983 GHz with perfect balance, or 2.069 GHz with the
observed 576/528 split. If the measured counter rate also holds inside the
kernel, scheduling alone cannot achieve that absolute time with the same
instruction count. Changing the mapping requires recomputing its floor.

#### What accounts for the missing cycles?

For `mixed_256k` in `exp-pp6ijqdi6i`, the matrix counts match the kernel
model exactly in forward and to within eight extra F32 instructions in
backward. This makes `MXU_BUSY_1` and `MXU_BUSY_2` useful even though the
trace also includes host gaps. At an **assumed** 1.88 GHz, decompose the
median kernel time as follows (ms, rounded):

| Phase | Ideal balanced work | Lost to one busy MXU | Residual | Measured | 90% budget |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward | 2.061 | 0.312 | 1.234 | 3.606 | 2.290 |
| Backward | 4.754 | 0.445 | 0.798 | 5.997 | 5.282 |

In cycles, balanced work is `BUSY_2 + BUSY_1 / 2`, and the pairing penalty
is `BUSY_1 / 2`. The residual is elapsed time minus the union of busy
intervals, **not** a DMA or stall counter. This mixes step means with a
kernel median, so it is an estimate. The ratio of balanced work to that
union is independent of clock: 86.9% forward and 91.4% backward. Even if
all gaps disappeared, forward would still need better pairing. Conversely,
perfect pairing alone would leave backward at about 5.55 ms. Neither the
residual nor the pairing loss can be added to individual wait counters.

**Forward: separate masking from fragmented KV programs.** In
`exp-45989mp5w0` every control executes 16 active `1024x512` subtiles per
Q block (512 per head), with identical matrix and EUP counts. The other KV
positions have ID -1. `fwd_partial` changes just one ID per active subtile.
`fwd_holes2` keeps the full matching subtiles but spreads them over more
memory blocks. These are 13-step medians. Counters below are per step.

| IDs | Active KV programs per Q block | Kernel ms | `VECTOR_ISSUE` | `MATMUL_PATH_RESERVED` | `TRF_RESULT_WAIT` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fwd_full` | 2 | 3.288 | 6,224,709 | 56,337 | 21,943 |
| `fwd_partial` | 2 | 3.748 | 6,949,189 | 59,150 | 21,943 |
| `fwd_holes2` | 8 | 4.716 | 6,443,845 | 454,945 | 134,583 |

The exact-mask path adds 724,480 bundles with no increase in strided DMA
instructions. At 1.88 GHz these extra bundles alone occupy 0.385 ms of
issue capacity, compared with a 0.460 ms slowdown. Just one partial subtile
in each otherwise full block also took 3.748 ms: the all-active path masks
the whole memory block. Fragmentation costs more (+1.428 ms), but includes
both extra memory programs and a switch to the rolled skip loop. Forcing
`fwd_kv_unroll=False` on the full input alone raised 3.288 to 4.027 ms.
Do not attribute the fragmentation penalty entirely to HBM. In the mixed
case, 56 of 91 active programs per head contain holes, covering 193 of 473
active subtiles. Another 13 programs contain no holes but mask all eight
subtiles, including 28 full ones. The remaining 22 programs are all full.
See `run_subtiles` and `units/xlu/isa/vxlane_reduce.md`: FP32 cross-lane
max/sum have a four-cycle issue interval per XLU and 141 cycles from issue
to a no-wait `vpop`. The evidence points to vector issue and dependency
scheduling, not exponential throughput or a measured 282-cycle stall.

**Backward: distinguish MXU scheduling from instruction DMA.** The same-job
A/B/B/A test (`exp-8r7inwikos`, 13 steps per profile) compared mixed IDs.
The first three rows use a 54 MiB scoped VMEM limit and execute exactly the
same number of matrix instructions (2,288 equivalent `1024²` tiles across
all heads). The last three use the default limit and 2,024 equivalent tiles.

| Q x KV x compute | Loop / order | Kernel ms | `VECTOR_ISSUE` | `IMEM_DMA_ACTIVE` | `MXU_BUSY_1` |
| --- | --- | ---: | ---: | ---: | ---: |
| `2048x4096x1024` | unrolled | 6.363 | 11,177,331 | 208 | 1,343,457 |
| `2048x8192x1024` | unrolled | 11.592 | 11,172,394 | 11,005,583 | 1,332,055 |
| `2048x8192x1024` | rolled | 6.300 | 11,169,604 | 208 | 1,255,498 |
| `1024x8192x1024` | unrolled | 6.000 | 10,265,996 | 208 | 1,672,817 |
| `1024x8192x1024` | rolled | 6.008 | 10,295,563 | 208 | 1,627,755 |
| `1024x8192x1024` | unrolled, dQ first | 7.457 | 11,280,716 | 208 | 6,634,054 |

The repeated B/A timings were 11.587/6.363 ms. Rolling B leaves 1,584
strided DMA instructions per step unchanged, but `IMEM_WRITES` falls from
10,290,836 to 208 and `SYNC_WAITED` from about 2,473 to 1,479. This strongly
implicates instruction reloads and their synchronization, not Q/K/V data
bandwidth. IMEM activity can overlap execution; it is not a direct wait
measurement. The v7x `units/dma/isa/dma.md` describes the separate `imem`
destination and `units/sync/isa/vwait_fence_delay.md` describes blocking
vector issue. Forward `2048x4096x512` showed the same failure mode: rolling
cut 17.498 to 3.585 ms and `IMEM_DMA_ACTIVE` from 21.27M to 57.5K.

A separate benchmark run (nine repeats,
`exp-1yeby7ceyy`) reproduced 11.594 vs 6.300 ms, with `IMEM_DMA_ACTIVE`
11,006,580 vs 1,871. The small background count varies across executables.
The retained mixed kernels took 3.613 ms forward and 6.001 ms backward;
forward controls took 3.288, 3.748 and 4.717 ms respectively. The maximum
relative L2 error in the small-shape gradient checks was 0.291%.

At the **retained** backward geometry there is no such IMEM cliff. Changing
only dQ order increases `MATMUL_PATH_RESERVED` from 200,289 to 1,681,649
and nearly quadruples single-busy cycles. The opposite experiment, larger
Q blocks at fixed active work (`n8g32` IDs held fixed, `exp-0i3k4q5vsu`),
reduced single-busy cycles per equivalent tile from 816 to 586 and time
from 5.928 to 5.580 ms. But on mixed IDs the extra 13% matrix work more
than cancels the scheduling gain. Smaller `1024x2048x256` tiles reduced
work to 1,848 equivalents but raised single-busy cycles to 2,248 per tile
and took 8.008 ms (`exp-oopa3ek9dx`). Optimize the gaps between matrix
operations and keep the original skip granularity; do not select a larger
tile just because it increases the mapped efficiency percentage.

```sh
bench=tokamax.experimental.utils.tuning.tpu.splash_backward_benchmark
python -m "$bench" --forward-tile 1024x4096x512 --tiles 1024x8192x1024 \
  --variants compact_fold --cases mixed_256k fwd_full fwd_partial fwd_holes2 \
  --kernel-profile --assume-clock-ghz 1.88 --repeats 13
python -m "$bench" --forward-tile 1024x4096x512 --tiles 2048x4096x1024 2048x8192x1024 \
  --variants compact_fold compact_fold_rolled --bwd-vmem-mib 54 \
  --cases mixed_256k --kernel-profile --repeats 13
```

### Coalescing active KV runs and using spare PV columns

The two optional optimizations below leave the signed ID equality check,
public call signature and online max update intact. Enable them separately
when comparing numerical error. Neither changes the number of BF16-equivalent
matrix cycles at a fixed tested geometry.

* `bwd_coalesce_subtiles=True` uses the existing packed skip bits. A rolled
  loop jumps to the next live bit and consumes four, two or one contiguous
  subtiles. It never widens across a hole or a KV block boundary. Each
  live run uses one set of five wider dots, not a sequence of independently
  guarded narrow dots. This changes dQ reduction order and raises peak VMEM
  use. `compact_coalesce` enables this on top of `compact_fold`. It requires
  the packed, native sequence-minor path and subtile skipping. Other paths
  retain the existing loop. The coalesced loop ignores `bwd_kv_unroll`.
* `fwd_pv_rowsum=True` (benchmark `--fwd-pv-rowsum`) concatenates 128 columns
  of ones after V padded to 128 columns. The single `P @ [V | 1]` supplies
  both PV and the replicated row sum. This follows the idea in `tpu-samples`
  `archs/google_v7x/best_practices/flash_attention/README.md`, but retains
  the original F32-input PV instruction. The MXU rounds inputs internally,
  so the denominator, output and LSE can differ from the original FP32
  vector sum. This applies only to online softmax, sequence-minor BF16 V
  and value width at most 128. Do not assume wider compute tiles benefit:
  `1024x4096x1024` with unrolling hit the IMEM cliff in `exp-9du5lukzh7`.

**Fixed geometry.** In `exp-0u9a2kmnqd` (nine-step XProf medians), forward
`1024x4096x512` took **3.450 ms** and backward `1024x8192x1024` with 54 MiB
scoped VMEM took **5.791 ms** on `mixed_256k`. The public small VJP checks
had at most 0.290% relative L2 error. The unpruned full-shape pullback using
the same saved inputs differed by 0.3133%, 0.2852% and 0.1647% for dQ/dK/dV.
The separate forward A/B (`exp-9du5lukzh7`) measured relative L2 differences
of 0.0361% for O and 0.000268% for LSE. All 51 TPU regression tests in the
combined-option job passed. The coalesced KV ID buffer is excluded from
input fusion: allowing its rematerialization caused LLO allocation failures
on the two- and five-subtile test shapes in `exp-r0va0hitg8`.

Per mixed backward head, 41 four-wide, 29 two-wide and 31 one-wide groups
cover the same 253 subtiles. BF16 counts are still 1,165,824 and 1,068,672
per step. Per `1024²` subtile, `MATMUL_PATH_RESERVED` fell from 99 to 9,
`MRB_RESULT_WAIT` from 96 to 63 and single-busy cycles from 826 to 695 vs
`exp-pp6ijqdi6i`. The MXU issue rate is 70.1% nominal or 82.1% at an assumed
1.88 GHz. At that rate the 5.791 ms contains 4.754 ms of balanced work,
0.374 ms of pairing loss and a 0.663 ms residual. Perfect pairing alone
would not reach the 5.282 ms target.

Forward `VECTOR_ISSUE` fell from 6.157M to 5.907M and VALU slot 0 from
5.449M to 4.817M per step. Matrix demand stayed at 3,874,816 balanced
cycles, but single-busy cycles **increased** from 1.172M to 1.644M. The
speedup came despite worse pairing. Its nominal issue rate is 51.0%, or
59.7% at the assumed clock. This is not a saturated MXU workload.

**Isolating the wide loop.** Compare `n4g1` with `n8g1` and `n4g32` with
`n8g32`. Each pair adds a second four-wide group per program with identical
strided DMA issue counts. `MARGINAL` reports step differences per extra
subtile, rejecting missing counters or mismatches between matrix instruction
counts and the busy-cycle identity. On the 54 MiB run these two pairs gave
4,907 and 4,918 incremental `CYCLES - SYNC_WAIT`, with 4,694.5 bundles each
and a balanced floor of 4,416. This is near 90% **only for the marginal
four-wide work**, excluding incremental sync. The whole `n8g32` kernel took
5.531 ms (87.0% at 1.88 GHz). The control is not a replacement for the
mixed kernel. `n1g1` to `n8g1` does not isolate the same loop body because
it also replaces a narrow group with wide ones.

An ordering sweep (`exp-q0s6xxbz9e`, 13 orders, rolled and unrolled) found
no gain from moving dP ahead of dV. Moving dP immediately after QK took
6.470 vs 6.001 ms: the smaller single-busy count came with twice as many
MRB waits and more issued bundles. Simply grouping two separate bodies
behind one branch also regressed (7.388 vs 6.069 ms, `exp-hk2ne0oy70`).
Widening the dots, not just eliminating conditional checks, was important.

#### Isolating scalar program overhead from row and dot work

`exp-070lx4jgye` ran the combined options with 11-step medians. Reducing the
backward compute width to 512 retains the ability to combine four adjacent
subtiles and fits the default scoped VMEM limit. The 1024-wide version
needs at least 48 MiB among tested limits (46 MiB failed). Do not compare
them using a shared instruction denominator.

| Backward tile | KV rows / programs / subtiles per head | `mixed_256k` kernel / wall ms | Balanced floor ms (nominal) | Nominal / 1.88 GHz | 90% budget at 1.88 GHz |
| --- | --- | ---: | ---: | ---: | ---: |
| `1024x8192x1024`, 48 MiB | 6 / 62 / 253 | 5.769 / 7.049 | 4.057 | 70.3% / 82.4% | 5.282 ms |
| `1024x4096x512`, default | 10 / 91 / 473 | 5.605 / 6.861 | 3.793 | 67.7% / 79.3% | 4.938 ms |

The second run is faster, but **less efficient**: 1,892 vs 2,024 equivalent
`1024²` tiles across heads. The smaller tile took 1.500 ms on `short` and
24.478 ms on `spread`. Full-shape dQ/dK/dV relative L2 errors were below
0.314% for all three distributions against unpruned FP32 partials with the
same forward residuals. The TPU mask, grouped-segment, segment-backward
and benchmark test run passed 221 tests and 337 subtests.

A simple empirical timing model can be fit **without mixed timings**. Use
`T(n,g)` for the `nNgG` kernel duration, `H=32` Q blocks, and include all
eight heads in the fitted costs. Estimate the per-row cost `R` from the
mean of `T(n,1) - T(n,32)` for `n=4,8`, divided by 31. Since `n8` executes
two groups of four and `n4` executes one, the fixed cost per program is
`B = (2*T(4,32) - T(8,32) - R) / H`. The group costs for widths 1, 2 and 4
are `G(n) = (T(n,32) - R) / H - B`. Multiply by the independently counted
rows, programs and groups in `mixed_256k`. The model absorbs fixed kernel
startup and assumes additive costs, not a literal partition of the trace.

| KV compute width | Groups (1/2/4) | Fitted group work | Program cost | Row cost | Sum | Measured |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1024 | 31 / 29 / 41 | 5.333 | 0.360 | 0.079 | 5.772 | 5.769 |
| 512 | 27 / 37 / 93 | 5.069 | 0.476 | 0.068 | 5.613 | 5.605 |

Even with **zero** estimated program and row overhead the group work alone
is above the 90% budget on both geometries. Conversely, improving only the
four-wide group at the expense of more programs can slow the kernel down.

To check the fitted program cost, `exp-zkky8dv5dp` kept two KV rows, 64
four-wide groups per head and the same number of matched pairs. `two_rows`
assigns half the queries to each full KV row. `split_rows` assigns all
queries to the first half of both rows. This doubles the programs from 32
to 64 per head while preserving all five matrix counts and EUP work.

| KV width | `two_rows` → `split_rows` ms | ns per extra program per head | Δ `SCALAR_ISSUE` | Δ `VECTOR_ISSUE` | Δ `CYCLES - SYNC_WAIT` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8192 | 5.528 → 5.707 | 701 | 939 | 115 | 1,290 |
| 4096 | 2.864 → 3.025 | 630 | 858 | 109 | 1,165 |

For KV 8192, each extra program adds 72 SMEM reads, 100 SMEM writes, two
simple and four strided DMA commands. The six extra sync checks are counted
as `SYNC_NO_WAIT`, with no material increase in `SYNC_WAITED`. The direct
increment (701 ns × 8 heads) agrees with the 5.81 µs fitted program cost.
This points to scalar address/control and DMA setup at program boundaries,
not predominantly transfer completion waits or vector arithmetic. Scalar
and vector issue can overlap (see `units/scalar/README.md`, SISSUE and the
20-entry VIF). These are not independent stall costs. Moving the live half
to the end (`split_late`) took 5.703 ms. Breaking it into two runs of two
(`split_holes`) took 5.826 ms with unchanged program and DMA counts.
`PROGRAM_DELTA` reports `split_rows` minus `two_rows` per added program
only when the row count, group counts, score work, BF16 and EUP counts
match. This is an incremental measurement, not a kernel-only counter.

In `exp-p8nby9l4wa`, combining LSE and Di into one operand reduced simple
DMA instructions from 2,156 to 1,668 and scalar issue from 10.598M to
10.572M at KV 8192. Kernel time only improved from 5.768 to 5.745 ms,
and at KV 4096 the difference was 0.003 ms. Combining Q and dO reduced
the 4096 kernel from 5.606 to 5.575 ms but increased wall time. A separate
attempt to pack IDs into the stats operand failed gradient checks. None of
these operand-packing experiments are enabled in the kernel.

```sh
bench=tokamax.experimental.utils.tuning.tpu.splash_backward_benchmark
python -m "$bench" --forward-tile 1024x4096x512 --fwd-pv-rowsum \
  --tiles 1024x8192x1024 --bwd-vmem-mib 48 --variants compact_coalesce \
  --cases mixed_256k n1g32 n2g32 n4g32 n8g32 n4g1 n8g1 \
          two_rows split_rows split_late split_holes \
  --assume-clock-ghz 1.88 --repeats 11
python -m "$bench" --forward-tile 1024x4096x512 --fwd-pv-rowsum \
  --tiles 1024x4096x512 --variants compact_coalesce \
  --cases mixed_256k short spread --check-full --assume-clock-ghz 1.88 \
  --repeats 11
```

### Checking the issue budget with a zero-work control

Include `empty` in `--cases` with `--kernel-profile` to collect matched
`issue_budget` and `forward_issue_budget` in each `RESULT`. Q has ID +1 and
KV has ID -1. This exercises the same executable, schedule and epilogue
without any live tiles. The forward still initializes and writes rows, and
the compact backward retains a no-op. `--check-full` requires **exact** zero
for a zero reference gradient. The control is run first regardless of CLI
order. Subtract its step **counters**, not its time: keep the entire device
kernel median as the denominator. The differences undercount common kernel
work and can include data-dependent work outside the kernel. They are not
per-kernel stall measurements.

For each unit `i`, use `Ci = 8 * ΔBF16_i + 4 * ΔF32_i` per v7x
`units/mxu/isa/vmatmul.md`. The benchmark checks the mapped work and input
mix, and requires `C0 + C1 = 2 * ΔBUSY_2 + ΔBUSY_1` within rounding. If
these checks fail it omits the budget rather than attributing other matrix
instructions to Splash. The two relevant floors and the observed overlap are:

* `F = (C0 + C1) / 2` for the same instructions with perfect balance;
  `A = max(C0, C1)` with the physical assignment fixed. Report both rates.
  `A - F` is the penalty from unequal matrix work. Neither is useful FLOPs.
* `U = ΔBUSY_2 + ΔBUSY_1` is time with at least one busy unit. `U - A` is
  additional non-overlap, **not** another unavoidable floor. `F / U` gives
  the best possible balanced rate at the observed pairing with no gaps.
* Compare `ΔSCALAR_ISSUE` and `ΔVECTOR_ISSUE` separately with the cycle
  budgets `F / 0.9` and `A / 0.9`. They count issued bundles, not scalar
  arithmetic operations or wait cycles. The scalar front end feeds a
  20-entry vector FIFO, so **do not sum** the two demands or add them to U.
  See `units/scalar/README.md`. This comparison does not need a clock.

#### Mixed IDs: what prevents 90%?

`exp-wkzrxq50lm`, 11-step XProf medians, same heads, shapes and online
softmax as above. The rates below divide **instruction time by whole kernel
time**. The first rate in each pair uses JAX nominal peak, the second the
1.88 GHz estimate, not a kernel-local clock reading. The target times use
1.88 GHz. Do not mix denominators across tile shapes.

| Phase and tile | Kernel / wall ms | Balanced rate | Fixed-assignment rate | 90% time limit, balanced / assigned ms |
| --- | ---: | ---: | ---: | ---: |
| Forward `1024x4096x512` | 3.430 / 4.167 | 51.3% / 60.1% | 51.3% / 60.1% | 2.290 / 2.290 |
| Backward `1024x8192x1024` | 5.700 / 6.974 | 71.2% / 83.4% | 74.3% / 87.0% | 5.282 / 5.512 |
| Backward `1024x4096x512` | 5.529 / 6.784 | 68.6% / 80.4% | 71.6% / 83.9% | 4.938 / 5.153 |

The following demands are in millions of cycles or bundles versus `empty`.

| Phase | F | A | U | Δ vector issue | Δ scalar issue | 90% budget F / A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward | 3.875 | 3.875 | 4.697 | 5.199 | 5.448 | 4.305 / 4.305 |
| Backward KV 8192 | 8.938 | 9.327 | 9.585 | 9.695 | 10.037 | 9.931 / 10.363 |
| Backward KV 4096 | 8.355 | 8.718 | 8.965 | 9.172 | 9.620 | 9.283 / 9.687 |

**Forward is not purely MXU bound.** With the current pairing, even removing
all idle time would give only 82.5%. Even perfect pairing would leave vector
issue 20.8% over budget. The busiest VALU slot has 4.291M instructions; EUP
has 2.422M and ERF wait is below 1K. The evidence points to issuing the
online max, masking, scaling and PV pipeline together, not a saturated
exponential unit. At equal matrix work, `fwd_full` → `fwd_partial` adds
665K vector bundles and takes 3.256 → 3.750 ms. `fwd_holes2` improves
pairing to a 92.6% busy-only ceiling but takes 4.133 ms: shorter runs add
control and pipeline drains.

**Backward is sensitive to program and row boundaries.** At KV 8192 the
extra scalar bundles already exceed the balanced budget. They fit the
fixed-assignment budget, but leave only 326K cycles before common work and
stalls. `Δ(CYCLES - SYNC_WAIT)` is 10.711M, about 674K above scalar issue.
`ΔPPM_SELF_THROTTLE` is 331K and `ΔMRB_RESULT_WAIT` 129K. These are signals
of stop/start and result dependencies, not additive causes. The busiest
VALU slot uses 7.202M, EUP 2.073M; store-queue-full and DMA request delay
are zero. At KV 4096 the fixed-assignment budget leaves only 67K cycles
after extra scalar issue. The fastest kernel is not the most efficient one.

The **entire backward kernel** on `fwd_full` (one KV row, 32 programs per
head at KV 8192) reaches 5.497 ms, 91.3% fixed-assignment at 1.88 GHz but
87.5% balanced. `fwd_holes2` has identical matrix counts yet takes 6.390 ms,
78.6% fixed-assignment. On the latter, scalar issue alone rises to 10.667M
against a 10.486M fixed-assignment budget. This control does **not** mean
`mixed_256k` has reached 90%. Nor does it establish a nominal-clock 90% rate.

```sh
bench=tokamax.experimental.utils.tuning.tpu.splash_backward_benchmark
python -m "$bench" --forward-tile 1024x4096x512 --fwd-pv-rowsum \
  --tiles 1024x8192x1024 --bwd-vmem-mib 48 --variants compact_coalesce \
  --cases empty mixed_256k fwd_full fwd_partial fwd_holes2 \
  --assume-clock-ghz 1.88 --repeats 11 --check-full
python -m "$bench" --forward-tile 1024x4096x512 --fwd-pv-rowsum \
  --tiles 1024x4096x512 --variants compact_coalesce \
  --cases empty mixed_256k short spread \
  --assume-clock-ghz 1.88 --repeats 11 --check-full
```

#### Interventions at constant matrix work

* `exp-jf0a1r6cfo`: the coalesced loop now isolates the lowest live bit and
  computes `31 - clz(lowest)`; v7x supports `sclz.u32` on both scalar slots
  (`units/scalar/isa/sbit_sshift.md`). Empty stretches take no iterations.
  On `mixed_256k` this alone reduced the 8192 kernel from 5.769 to 5.712 ms
  and the 4096 kernel from 5.605 to 5.545 ms. Vector and matrix counts stayed
  fixed. A full row without holes took 5.515 ms both ways at 8192. Computing
  the masked exponent input per query before selecting between it and
  `scaled - LSE` further reduced these times to 5.697 and 5.530 ms. The
  measured relative gradient deltas were zero. A reverse scan changed dQ
  order with no speed advantage; it was not retained.
* `exp-t346ycjpi7`: with both changes, `two_rows` → `split_rows` costs
  474 ns (781 scalar, 115 vector bundles) per extra program at KV 8192 and
  380 ns (696 scalar, 109 vector) at 4096. The extra six sync checks still
  show essentially no waiting. The same 8192 run took 5.632 ms for
  `split_rows` vs 5.750 ms for `split_holes` although the latter **reduced**
  `U - A` from 256K to 179K cycles. More short groups cost more front-end
  bundles and drains even when matrix pairing improves.
* `exp-emchnblmuu`: at 54 MiB scoped VMEM, a diagnostic window covering all
  32 Q tiles of Q, dO, LSE, Di and Q IDs decreased simple/strided DMA counts
  from 3,418/3,632 to 1,275/2,208 compared with the one-tile control at KV
  4096. `DMA_REQUEST_DELAY` remained zero and `SYNC_WAITED` rose slightly
  (1,477 → 1,551). The kernel only improved from 5.634 to 5.581 ms, slower
  than the retained default-limit variant. The full window at 8192 exceeded
  VMEM. This argues against a dominant Q-side transfer bottleneck; it does
  not rule out individual synchronization costs or dense output bandwidth.
* `exp-r9xh9jgp81`: splitting the 1024-query forward into two independent
  halves raised vector issue from 5.907M to 7.094M and time from 3.462 to
  4.180 ms with PV rowsum enabled. Coalescing pairs of live KV tiles took
  4.332 ms. Rolling the entire loop cut single-busy cycles from 1.644M to
  0.902M but raised time to 3.631 ms. None of these were retained.
* `exp-eov4w5m67o`: scanning only set bits of the two-bit forward mask on
  the path with holes reduced the mixed forward from 3.458 to 3.427 ms with
  PV rowsum and 3.613 to 3.582 ms without. Output and LSE matched each
  respective control for mixed, fully active, partially masked and fragmented
  inputs. The all-active paths are unchanged. A 16-subtile test also caught
  the signed int32 overflow of the all-full constant `0xAAAAAAAA`.

### Other variants

The unpruned `baseline` at `512x2048x512` took 948.454 ms on `mixed_256k`
(`exp-fcv3qnp7rh`, three BF16 dQ slots). This comparison includes changes to
layout, tiles, accumulation precision and schedule. In a same-tile comparison
at `1024x4096x1024`, `compact_fast_skip` took 7.803 ms and `compact_defer`
took 7.505 ms (`exp-tcem6h27xz`). For `short`, `compact_defer` at
`1024x2048x512` took 2.821 ms. For `spread`, `compact` at `128x2048x512`
took 14.158 ms (`exp-453wczx0e2`). Tune against the actual ID distribution.

The `compact_sorted` variant enables `bwd_sort_segments` on top of
`compact_defer`. With the same `1024x4096x1024` tiles, `repeated` went from
31,833 to 5,586 compute tiles per head and from 774.291 to 174.866 ms including
both permutations. The largest relative gradient error was 0.314%. On
`mixed_256k` it saved only five tiles and increased time from 7.517 to
44.184 ms (`exp-h7ausg9cn5`, nine repeats). Use `--variants compact_sorted
compact_defer --cases repeated mixed_256k --diagnostics --check-full` to
reproduce. Diagnostics report the scheduled compute tiles, the fraction of
matching pairs inside them and, for D=72 `compact_defer` and `compact_fold`
with 1024-square subtiles, the matrix-only time estimate.

### Interpreting the roofline and ISA

Useful work is `10 * heads * D * sum_id(count_q * count_kv)` for five BF16
matmuls. Minimum traffic counts Q, O, dO, dQ, active K/V, full dK/dV, FP32 LSE
and both ID vectors. The benchmark divides the greater of the compute and HBM
time bounds by measured time. It reads the device peaks from `get_tpu_info()`
(1155 TFLOP/s and 3.7 TB/s). For `mixed_256k` this gives 1.030 ms and a 90%
time budget of 1.144 ms. Padded operations do not count toward useful work.

The following static counts come from libtpu `*-splash_mha_dkv*-final_bundles.txt`
for four unrolled `1024x1024` subtiles. Dynamic skips can omit whole subtiles.

| Layout | `vmatmul` | `vmatpush1` | `vxpose` | Mixed (ms) |
| --- | ---: | ---: | ---: | ---: |
| KV-major scores, transpose on every update | 4416 | 1344 | 2752 | 7.803 |
| KV-major scores, transpose at writeback | 4416 | 1344 | 1664 | 7.505 |
| Q-major scores, experimental | 3008 | 3232 | 416 | 8.796 |

The eight-subtile `compact_fold` build has 8,832 `vmatmul`, 2,688
`vmatpush1`, 1,728 `vxpose` and 8,192 `vexp2` in its final bundle listing.
Only 253 subtiles per head execute on mixed IDs. At 1,024 FP32 exponentials
per cycle and a nominal 2.203 GHz inferred from BF16 peak, their EUP issue
floor is 0.94 ms. The eight-subtile listing contains 31,555
stores. Ordinary stores can issue on both `vst` and `misc` (see
`units/memory/isa/vst.md`); store counts alone do not imply a VMEM bottleneck.
The Q-major experiment (`exp-1mkj2rdy5d`) has 21,217 static stores for four
subtiles, an optimistic 10,609 dual-issue cycles versus 12,032 ideal matrix
cycles. It increased pushes and slowed down. Streaming both dK and dV in a
separate eight-subtile experiment (`exp-6w1jbi2k9o`) also reduced matrix
instructions (8832 to 6016) but increased pushes (2688 to 6464), transposes
(1728 to 4032) and mixed wall time (7.278 to 7.630 ms). Neither change was
retained.

For the retained layout the narrow
D=72 occupies a 256-wide spatial dimension in four of the five dots. dQ
streams D in 16-row BF16 groups. The resulting equivalent width per pair is
`4 * 256 + ceil(72 / 16) * 16 = 1104`, compared with `5 * 72 = 360` useful.
This predicts 1104 matrix instructions per `1024x1024` subtile, matching the
compiler output. `mixed_256k` visits 253 such subtiles per head, with 206,480,704
matching pairs. At full matrix throughput this mapping alone requires roughly
`253 * 1024**2 * 8 * 2 * 1104 / 1.155e15 = 4.057 ms`. Its estimated useful
ceiling is 25.38% before scheduling, memory and vector operations. This estimate
is specific to this mapping. It cannot establish a bound for other algorithms.

A second check isolates the two score-shaped dots, QK and dP. With separate
BF16 `vmatmul` operations, both contract over 72 elements in a 256-wide MXU.
Even with perfectly packed pairs and free dQ, dK and dV, they alone take at
least `206480704 * 8 * 2 * 2 * 256 / 1.155e15 = 1.464 ms` in this model.
This already exceeds 1.144 ms. Even if all forward probabilities were
available for free, dP still needs width 256 and the other three gradient dots
need at least 72 each. With independent BF16 matrix instructions this gives
`206480704 * 8 * 2 * (256 + 3 * 72) / 1.155e15 = 1.350 ms`. Saving every
matching BF16 probability in HBM would also add 3.304 GB of reads. Combined
with the minimum 2.652 GB, that alternative would take at least 1.610 ms at
peak bandwidth. These estimates assume the same dense gradient outputs and
keep the original five-dot useful work fixed to compare elapsed times. The
**useful-work** 90% target requires a different computation or changed
assumptions. It is distinct from the mapped issue target above.

To inspect the same compiler stage, set the flags before initializing JAX in a
fresh process. The v7x MXU and XLU scheduling model is described in
`tpu-samples` revision `c19bcf3`, under `archs/google_v7x/units/`.

```sh
dump_dir=$(mktemp -d)
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:-} --xla_mosaic_dump_to=$dump_dir --xla_jf_dump_to=$dump_dir --xla_sc_dump_bundles_to=$dump_dir --xla_jf_emit_annotations=true --xla_mosaic_enable_llo_source_annotations=true --xla_xprof_register_llo_debug_info=true"
python -m tokamax.experimental.utils.tuning.tpu.splash_backward_benchmark \
  --tiles 1024x4096x1024 --variants compact_fast_skip compact_defer --cases mixed_256k
find "$dump_dir" -name '*splash_mha_dkv*-final_bundles.txt'
```


For `mixed_256k`, the loss from the current matrix mapping alone is
`1104 / 360 = 3.067x`. Tile overcompute adds `1 / 0.7783 = 1.285x`.
Even perfect pruning with this mapping needs 3.158 ms. For `spread`, tile
overcompute alone is 32x; target tile granularity first. For `short`, the
minimum traffic is dominated by writing the dense gradients. At the measured
zero-fill rate this already consumes about 90% of the 0.795 ms time budget.

### Current mapped-MXU bound versus observed execution

Do not divide useful FLOPs by elapsed time to diagnose the current kernel. For
`compact_q4` on `1024x8192x1024`, the matched `empty`-segment control and the
compiled mapping give a 8.938-million-cycle balanced MXU issue floor and a
9.327-million-cycle fixed-assignment floor. The measured backward kernel is
5.548 ms. The benchmark's nominal-peak estimate is 4.057 ms (73.1% of wall
time); rescaling only as a sensitivity check to an assumed 1.88 GHz gives
4.754 ms and 85.7%. The assumed clock is not a measured kernel clock. Under
that assumption, 90% of the balanced mapping floor is about 5.283 ms, so the
observed kernel is close but does not meet 90%. The higher fixed-assignment floor
allows a slightly longer time at the same 90% threshold.

The empty-control counter delta puts an optimistic ceiling of 93.2% on MXU
busy time relative to the balanced floor. Thus the mapping is not inherently
incapable of 90%, but there is little headroom: the measured issue trace leaves
about 341k balanced-floor cycles before the 90% budget. The paired run also
adds roughly 9.64M vector issues and 9.77M scalar issues relative to `empty`.
Those are issue counts, not cycles and not additive stall estimates. The
available TCS counter snapshot is not kernel-scoped, so `SYNC_WAIT`,
`SCALAR_FENCE_WAIT`, `HOLD_VECTOR_ISSUE`, DMA-starvation and VMEM queue counters
must not be used to claim that VPU, scalar, DMA, or synchronization is the
specific bottleneck. Current evidence therefore says **near the mapped-MXU
90% target under the assumed clock, but not proven compute-bound and not yet
at 90%**. A kernel-scoped trace/counter attribution or isolated resource
microbenchmarks are needed to identify the remaining bound.

The `compact_q4` mapping groups four adjacent Q blocks into one transfer and
program while preserving per-Q-block skip bits and dot boundaries; it does not
add MXU tiles. In the same Falcon run (`exp-18v60rouzt`), BWD was 5.548 ms for
`1024x8192x1024` and 5.371 ms for `1024x4096x512`. A matched `two_rows` case
with 256 tiles ran in 5.426 ms and reached 92.5% of its fixed-assignment
mapping floor under the same 1.88 GHz assumption. Splitting those rows into 64
additional programs cost 545 ns/program at `1024x8192x1024`, and 429 ns/program
at `1024x4096x512`; the former added 929 scalar and 166 vector issues per
program, the latter 756 scalar and 157 vector issues. `SYNC_WAITED` was nearly
unchanged, while `SYNC_NO_WAIT` grew by about 7 and 4 counts per extra program,
respectively. The dense `two_rows` result is consistent with a compute-bound
case clearing 90%; mixed segment layouts remain below 90%, which points to
fragmentation/scheduling as a candidate loss, not a proven exclusive
bottleneck. The TCS deltas remain step-wide. Other orderings did not improve
the matched runtime; several exceeded the VMEM allocation limit. Keep the MXU
instruction denominator fixed when comparing such experiments.

### P7 test of explicit dual-MXU scheduling

`compact_q4` remains the fastest of these schedules. On v7x with
`--xla_tpu_dvfs_p_state=7`, the compiler already uses both units. On mixed
IDs it issues 576 and 528 BF16 matrix instructions per `1024x1024` subtile.
Equal counts (552 and 552) reduce the fixed-assignment floor from 4608 to
4416 cycles, a potential saving of 192 cycles per subtile. All five explicit
schedules cost more in issue demand alone than they save in assignment.

`SplashConfig.enable_explicit_mxu` is the opt-in flag and defaults to `False`.
With the default configuration, the kernel always keeps the existing
`dot_general` path. Setting `enable_explicit_mxu=True` alone enables the
`reuse` schedule. The `bwd_mxu` override takes effect only when the flag
is enabled. All explicit modes use
`pltpu.matmul_push_rhs`, `pltpu.matmul_acc_lhs` with `pltpu.ACC(0/1)` and
`pltpu.matmul_pop`. They alternate staging registers 0 and 1 across 256-wide
reduction panels, keep FP32 partials in the MRB and pop after the last panel.
The compiler rejected replacing dQ alone because it disallows mixing high-
and low-level MXU operations in one program (`exp-jkh6kswrhw`). The explicit
path covers all five backward dots and leaves forward unchanged. It requires
native BF16 layouts, Q blocks divisible by 512, KV compute blocks divisible
by 256, and head dimensions at most 256. CPU interpretation is unsupported.

* `dual256`, `dual` and `dual1024` cap the rows per MXU at 256, 512 and
  1024. QK, dP and transposed dQ split the Q dimension across the two MXUs.
  dQ pads 72 streamed rows to 80. Narrow dV and dK split the KV rows, so each
  MXU receives the same transposed RHS.
* `reuse` keeps the Q and dO panels in GMR across 1024-row KV chunks of
  each coalesced QK and dP product (`load_staged_rhs=None` after the first).
* `pair` adds a different dV/dK schedule. It delays dV until dS is available
  and gives dV to MXU0 and dK to MXU1. Both the lifetime of P and the scoped
  VMEM requirement increase. At 54 MiB the first compilation requested
  57.06 MiB (`exp-3d4fjg2cdh`). Both `pair` and its control were rerun at 58 MiB.

The table uses XProf **device kernel medians** over 13 repetitions, BF16,
8 heads, Q=32768, KV=1048576 and D=72. Rates use the nominal peak from
`get_tpu_info()` (1155 TFLOP/s). The worker logged P7. The actual core
clock was unavailable. Treat the percentages as nominal estimates.

| Backward schedule | VMEM MiB | mixed ms | mixed F / A rate | n4g32 ms | n8g32 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| auto | 54 | 4.806 | 84.4% / 88.1% | 2.366 | 4.683 |
| dual256 | 54 | 7.371 | 55.0% / 55.0% | 3.720 | 7.394 |
| dual | 54 | 5.977 | 67.9% / 67.9% | 3.013 | 5.978 |
| dual1024 | 54 | 5.975 | 67.9% / 67.9% | 3.012 | 5.975 |
| reuse | 54 | 5.940 | 68.3% / 68.3% | 2.966 | 5.884 |
| auto | 58 | 4.804 | 84.5% / 88.1% | 2.365 | 4.681 |
| pair | 58 | 7.044 | 57.6% / 57.6% | 3.671 | 7.291 |

`exp-kn10xc70gx` ran reuse, dual1024 and auto. `exp-w7c4a9lvwe` finished
both smaller panels and measured auto at 4.802 ms on mixed IDs before its
720 s timeout. `exp-ytwe2r1z2v` measured pair and auto. The full mixed
shape had relative dQ/dK/dV L2 errors of about 0.313%, 0.285% and 0.165%
versus the unpruned FP32-partial pullback. The empty gradients were zero.
After consolidating the explicit helpers, `exp-73d75gq98d` reproduced the
same static counts for dual256, dual, dual1024 and reuse. Their respective
mixed kernel medians were 7.362, 5.976, 5.950 and 5.919 ms.

#### What the compiler and counters show

The final ISA listing contains the width-1, width-2 and width-4 branches.
Together they contain `7 * 1104 = 7728` matrix instructions. This identifies
the target kernel among the small verification and full reference kernels.
Static counts include every branch. The segment IDs select the executed ones.
See `tpu-samples` at `c19bcf3`, `archs/google_v7x/units/mxu/isa/` for
`vmatpush`, `vlgmr` and `vmatmul`, and `units/sync/isa/vpop_vpush.md` for
MRB readout. A Pallas push or pop lowers to multiple ISA instructions.

| Schedule | Bundles | vmatmul 0 / 1 | vmatpush1 | vpop | vld / vst |
| --- | ---: | ---: | ---: | ---: | ---: |
| auto | 36894 | 4032 / 3696 | 2032 | 35904 | 38697 / 32470 |
| dual256 | 46012 | 3864 / 3864 | 8960 | 28656 | 39285 / 30144 |
| dual | 43395 | 3864 / 3864 | 5376 | 28656 | 39082 / 29768 |
| dual1024 | 43384 | 3864 / 3864 | 3712 | 28656 | 38109 / 29818 |
| reuse | 42962 | 3864 / 3864 | 3200 | 28656 | 38478 / 29883 |
| pair | 47120 | 3864 / 3864 | 3072 | 28656 | 41723 / 34465 |

The following are `mixed_256k` minus `empty` TCS counter deltas divided by
2024 executed subtiles. The last column is the signed issue headroom
`A / 0.9 - max(ΔVECTOR_ISSUE, ΔSCALAR_ISSUE)` per subtile. A negative value
means issuing the measured bundles already exceeds the target budget.

| Schedule | Single / dual busy cycles | MATPUSH cycles 0 / 1 | Vector / scalar bundles | MRB wait | Issue headroom |
| --- | ---: | ---: | ---: | ---: | ---: |
| auto | 645 / 4094 | 136 / 1080 | 4763 / 4828 | 65 | +292 |
| dual256 | 1750 / 3541 | 3584 / 3584 | 6102 / 6165 | 522 | -1258 |
| dual | 989 / 3922 | 2048 / 2048 | 5710 / 5773 | 98 | -867 |
| dual1024 | 938 / 3947 | 1343 / 1343 | 5720 / 5783 | 98 | -877 |
| reuse | 638 / 4097 | 1189 / 1189 | 5648 / 5711 | 102 | -805 |
| pair | 407 / 4212 | 1126 / 1126 | 6272 / 6335 | 100 | -1429 |

`n4g32` and `n8g32` retain one KV row and eight programs per head.
Activating the other four subtiles adds 1024 subtiles across eight heads,
with zero change in strided DMA instructions. Per additional subtile, auto
and reuse show essentially the same double-busy time (4097 vs 4103 cycles)
and EUP work (1024 instructions). Vector issue rises from 4665 to 5628
bundles, `CYCLES - SYNC_WAIT` from 4949 to 6128 cycles, and elapsed time
from 2262 to 2850 ns. The `pair` schedule gets 4243 double-busy cycles yet
issues 6396 vector bundles. These controls point to bundle issue pressure
in the explicit schedules. Short panels also increase MRB result waits.
Neither push cycles nor wait counters can be added to the busy counts.

For **auto**, mixed IDs use 19 programs per head with 31, 29 and 41 runs
of widths 1, 2 and 4. `n8g32` uses eight programs and 64 width-4 runs.
The latter reaches 91.5% assigned and 87.7% balanced at nominal peak.
Mixed needs at most 4.704 ms assigned or 4.508 ms balanced to reach 90%.
Its 4828 scalar bundles and 4738 cycles with at least one MXU busy leave
little room for gaps. Per-subtile `CYCLES - SYNC_WAIT` increases from 4949
in the marginal control to 5148 for mixed versus a 5120-cycle assigned
budget. These step-wide deltas suggest sensitivity to program boundaries,
issue and pipeline drains. They cannot establish a purely MXU-bound mixed
kernel or identify every idle cycle. The earlier 4096-window P7 control took 2.988 ms (58.9% nominal). The latest
8192-window path is reported in the dated section below. The earlier control
had 5.199M extra vector bundles, already above the 4.305M 90% budget, consistent
with the online softmax issue analysis above.

Run one variant per process to apply `--check-full` to every variant.
Pass `--enable-explicit-mxu` for the explicit variants only.

```sh
bench=tokamax.experimental.utils.tuning.tpu.splash_backward_benchmark
for variant in compact_q4 compact_q4_dual256 compact_q4_dual compact_q4_dual1024 compact_q4_reuse compact_q4_pair; do
  vmem=54
  mxu_flag=
  if [ "$variant" != compact_q4 ]; then mxu_flag=--enable-explicit-mxu; fi
  if [ "$variant" = compact_q4_pair ]; then vmem=58; fi
  dir=$(mktemp -d)
  LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7 --xla_mosaic_dump_to=$dir --xla_jf_dump_to=$dir --xla_sc_dump_bundles_to=$dir --xla_jf_emit_annotations=true --xla_mosaic_enable_llo_source_annotations=true" \
    python -m "$bench" $mxu_flag --variants "$variant" --kernel-profile --repeats 13 \
      --forward-tile 1024x4096x512 --fwd-pv-rowsum --tiles 1024x8192x1024 \
      --bwd-vmem-mib "$vmem" --cases empty mixed_256k n4g32 n8g32 --check-full
  python -m "$bench" --summarize-isa "$dir"
done
```

### Regression tests

On v7x, the following subset passed 237 tests and 337 subtests
(`exp-wkzrxq50lm`). It includes dynamic-grid GQA cases skipped by the CPU
interpreter, the signed high bit, unsafe finite LSE vs empty rows and an
independent FP64 gradient oracle. All full-size gradient checks in the
matched issue run had relative L2 error below 0.314%, with exact zeros for
`empty`. The benchmark-only fixed-assignment percentages were subsequently
checked by replaying both matched profiles and running the CPU unit tests.

```sh
d=tokamax/_src/ops/experimental/tpu/splash_attention
python -m pytest -q "$d/splash_attention_mask_test.py" \
  "$d/splash_attention_grouped_segments_test.py" \
  "$d/splash_attention_segment_backward_test.py" \
  tokamax/experimental/utils/tuning/tpu/splash_backward_benchmark_test.py
```

## 2026-12-17 前向流水试验与 MXU bound

本轮使用 `LIBTPU_INIT_ARGS=--xla_tpu_dvfs_p_state=7`，v7x 单逻辑设备，
`Q=[8,32768,72]`、`K/V=[8,1048576,72]`、`mixed_256k` segment IDs，
`1024x4096x512` 前向 tile。MXU 标称峰值使用 `1155e12 / 524288`，得到
2.203 GHz。动态 segment schedule 每头有 473 个有效 compute subtile，
其中 302 个是 full subtile。

| 配置 | kernel 中位数 | MXU 指令下界 | 下界效率 | ΔVECTOR_ISSUE | ΔSCALAR_ISSUE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 online path | 2.978 ms | 1.759 ms | 59.07% | 5.199M | 5.448M |
| `fwd_carry` + Q head-minor + LP scheduler | 2.713 ms* | 1.759 ms | 64.83% | 4.804M | 5.051M |

*2.713 ms 是一轮 13 次采样的最好中位数。独立 P7 复测为 2.754 ms，均未达到 90% 目标。

90% 目标是 `1.759 / 0.9 = 1.954 ms`。本轮优化仍未达到这个目标。优化后的
MXU 工作量没有变化，收益来自把 full 或 all-active KV loop 的 `m/l/o` 累加值
作为 loop carry，减少每个 subtile 对 scratch 的重复读写，同时前向独立使用
`HEAD_DIM_MINOR` 的 Q 布局和 LP LLO scheduler。`fwd_carry` 默认关闭，
`fwd_q_layout` 默认保持调用方布局。

同一作业的 ISA 和 counter 诊断如下。

* `MATMUL_VREG` 仍然在两个 MXU 间均衡，两个 MXU 各有 3,874,816 个等价周期。
* 优化后 `ΔVECTOR_ISSUE=4.804M`，仍高于 90% 预算 `4.305M`。
* 优化后 `ΔSCALAR_ISSUE=5.051M`，也高于该预算。标量发射是更严格的前端约束。
* `EUP_INSTRUCTION=2.422M`，`ERF_RESULT_WAIT=352`，所以指数单元等待不是主 bound。
* `MRB_RESULT_WAIT` 从约 35K 降到约 5.9K，`VMEM_LOAD_SLOT_CONFLICT` 从约 75K
  降到约 8.2K。这说明 carry 路径确实消除了部分 scratch 依赖，但剩余时间仍由
  softmax 的 `vmax`、`vsub`、`vexp2`、`vmul`、mask 和地址发射共同决定。
* 显式 `matmul_push_rhs`、`ACC`、`pop` 的前向试验最慢约 3.066 ms。它增加了
  `vld/vpop` 和标量控制，未作为默认路径保留。
* 两个 KV subtile 合并后约 2.798 ms。虽然 ISA 中 `vmax` 和 `vexp2` 数量下降，
  更长依赖链和更差的矩阵流水抵消了收益。

`fwd_full`、`fwd_partial`、`fwd_holes2` 以及 `empty` segment case 均完成了
O 和 LSE 对照校验。启用 `fwd_carry` 的前反向 CPU 回归测试通过。

### Opt-in packed forward rowsum

`SplashConfig.fwd_pack_rowsum` is an opt-in v7x path for BF16 `D_v < 128`
with online softmax and sequence-minor V. It computes `P @ [V | 1]` with a
128-column result and carries the denominator in the tail columns of the O
scratch buffer. The default remains `False`. It is exposed by the benchmark as
`--fwd-pack-rowsum`, which also leaves the LP scheduler disabled for this path.
The path is disabled when sinks, fixed logit shifts, a per-head max-logit input,
or `D_v == 128` is present.

A formal P7 run with the same `mixed_256k` workload and `1024x4096x512` tile
measured 2.594 ms. The MXU floor stayed at 1.759 ms, so mapped-MXU efficiency was 67.8%. The deltas were 4.545M vector issues and 4.773M scalar issues.
The output and LSE matched the reference on `empty`, `mixed_256k`, `fwd_full`,
`fwd_partial`, and `fwd_holes2`. The lower vector count comes from removing the
separate denominator update. Scalar address and loop control, softmax
`vmax/vsub/vexp2/vmul`, and MRB readout remain above the 90% budget. This path
therefore remains opt-in and does not claim the 90% target.

### 前向 KV 窗口对齐与连续子块分组

`fwd_align_subtiles` 将 KV DMA 起点移到首个有效计算子块的位置。只在外侧两个
窗口均为空时移动，防止跨界丢失或重复计算。`fwd_coalesce_subtiles` 将连续
子块按 8、4、2、1 分组，按 KV 原顺序更新在线 softmax。两个选项默认关闭。
这条路径要求 FullMask、共享一维 segment ID、MHA、sequence-minor K/V 和
`fwd_pack_rowsum`。不满足条件时沿用原调度。

每个子块用两位表示空、部分命中或完全命中。8 个子块时，状态位放在窗口
索引的高 16 位。16 个子块时，状态单独占一个 int32，外层循环复用两次
8 子块调度，避免整段 ISA 展开两遍。如果首组由一个 partial 接七个 full
组成，最低 16 位为 `0xAAA9`。此时直接用第一块的 PV 初始化分子和分母，
不再读写清零的累加器。只有 Q 行的第一个 program 可以走这个分支。

#### P7 实测

作业 `exp-s5zpbhpbsb` 使用 v7x、`Q=[8,32768,72]`、`K/V=[8,1048576,72]`、
BF16 输入和 FP32 缩放。下表采用 13 次 XProf XLA Ops 的 kernel 时间中位数。
标称频率按 `1155e12 / 524288` 换算为约 2.203 GHz。`--assume-clock-ghz 2.2`
另行输出假设时钟下的结果，未测量实际主频。动态计数取整个 step 与 `empty`
的差值，包含动态调度差异。时间列不减 `empty`。

| segment case | kernel ms | MXU 下界 ms | 下界效率 | Δvector issue M | Δscalar issue M | 单忙 / 双忙 M 周期 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| empty | 0.2291 | 0 | — | — | — | — |
| mixed_256k | 2.2858 | 1.7589 | 76.95% | 4.363 | 4.425 | 0.789 / 3.480 |
| fwd_full | 2.3135 | 1.9039 | 82.30% | 4.517 | 4.530 | 0.606 / 3.891 |
| fwd_edge | 2.3299 | 1.9039 | 81.72% | 4.577 | 4.590 | 0.680 / 3.854 |
| fwd_partial | 2.5824 | 1.9039 | 73.73% | 5.112 | 5.125 | 1.391 / 3.499 |
| fwd_holes2 | 3.0773 | 1.9039 | 61.87% | 5.250 | 5.701 | 1.409 / 3.490 |

`mixed_256k` 的 wrapper 为 3.0313 ms。4096 到 8192 的窗口变更将每头有效
窗口从 72 减至 43，计算子块保持 473 个，其中 302 个 full。首组直接初始化
在 `exp-cn3u83bgbj` 同作业中将 kernel 从 2.3234 ms 降到 2.2857 ms，6 种输入
的 O、LSE 均逐位一致。正式作业的 `--check-full` 对照的是 dQ、dK、dV，
9 种输入最大相对 L2 误差小于 0.315%。

#### 内循环与固定开销

`fwd_full8` 和 `fwd_full` 分别启用 8 和 16 个子块。`edge` 每 8 个子块的
首个 token 设为不匹配，`partial` 每个子块的首个 token 设为不匹配。
每个 Q 块都只需一次 8192 窗口。`FORWARD_MARGINAL` 对比同一作业的两次
测量，校验 DMA 指令数不变、矩阵指令和 busy 周期相符。增量对应 256 组，
共 0.9520 ms 的 MXU 下界，每组 8192 周期，90% 预算约 9102 周期。

| 条件 | 8 子块 ms | 16 子块 ms | 增量 ms | 增量效率 | 每组 vector / scalar issue |
| --- | ---: | ---: | ---: | ---: | ---: |
| full | 1.2255 | 2.3103 | 1.0848 | 87.75% | 8,823 / 8,823 |
| edge | 1.2066 | 2.3285 | 1.1219 | 84.85% | 9,105 / 9,132 |
| partial | 1.3681 | 2.5932 | 1.2251 | 77.70% | 9,970 / 9,996 |

#### ISA 和动态计数器

* 两个 MXU 的动态工作量分别为 `230912 × 8 + 506880 × 4` 和
  `253440 × 8 + 461824 × 4`，均为 3,874,816 周期。按 90% 计算的预算为
  4,305,351 周期或 1.9543 ms。标量和向量发射需求分别超约 120K 和 58K，
  两者可重叠，不能相加。单忙加双忙约 4.269M，按目前重叠程度只剩约 36K
  周期可容纳双 MXU 都空闲的时间。当前 kernel 距目标还需缩短 0.3315 ms。
* 本作业前向 `final_bundles` 有 52,547 个静态 bundle，含互斥分支。16,896 条
  `vmatmul` 分配为 8,512 / 8,384。78,856 条 `vpop` 中有 44,800 条 MRB 和
  28,288 条 ERF 读出。59,069 条 `vld` 和 49,008 条 `vst` 中，分别有 40,831 和
  39,144 条访问 spill 区。静态次数不能当作某一输入的执行次数。
* v7x 的 `vpop` 共用 `vr0/vr1`，`vexp2` 使用 `va3`。在线 softmax 需要在
  最大值规约之后再次读取 logits。一个 `1024 × 512` FP32 tile 对应 512 个
  `8 × 128` 向量，超过 64 个 VREG。PV 将 512 归约维分成两个 256 的部分积，
  再读出并相加。读出、向量运算和溢出访存占用发射槽。`MATMUL_PATH_RESERVED`
  约 84K，`MRB_RESULT_WAIT` 约 22K，`ERF_RESULT_WAIT` 704，VMEM load conflict
  约 11K。单靠消除指数等待或 VMEM 冲突无法补足差距。
* `exp-fxc5fcbd7k` 将 QK 提前两个子块后，单忙从 789K 降到 324K，
  `VLD_INSTRUCTION_0` 从 3.016M 升至 3.275M，`VST_INSTRUCTION` 从 2.684M 升至
  2.872M，耗时从 2.2887 ms 变为 2.2879 ms。该试验未合入。当前主要限制来自
  向量与标量指令发射、结果读出和累加器的调度，分段 mask 和短运行段会加重压力。

复现命令如下。额外保存 `final_bundles.txt` 后，可用同一模块的
`--summarize-isa <目录>` 统计静态指令。

```sh
LIBTPU_INIT_ARGS=--xla_tpu_dvfs_p_state=7 python -m \
  tokamax.experimental.utils.tuning.tpu.splash_backward_benchmark \
  --variants compact_q4 --forward-tile 1024x8192x512 --tiles 1024x4096x1024 \
  --fwd-vmem-mib 54 --bwd-vmem-mib 54 --repeats 13 --assume-clock-ghz 2.2 \
  --kernel-profile --fwd-pack-rowsum --fwd-align-subtiles --fwd-coalesce-subtiles \
  --cases empty mixed_256k fwd_full fwd_partial fwd_holes2 fwd_full8 fwd_partial8 \
  fwd_edge fwd_edge8 --check-full
```

### 32 子块窗口的 P7 验证

`exp-cfmz1r6wni` 沿用上面的复现命令，将 `--forward-tile` 改为
`1024x16384x512`。每个 DMA 窗口用两个 int32 分别保存低、高 16 个子块的
状态。外层循环复用四次 8 子块的计算逻辑。`--check-full` 的 9 组 dQ、dK、dV
相对 L2 误差均小于 0.315%。同机原型对照 `exp-vvdga8omn5` 中 9 组 O、LSE
与 16 子块版本逐位一致。

| mixed_256k | 窗口数/头 | kernel ms | wrapper ms | MXU 下界 ms | 下界效率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 子块 | 43 | 2.2858 | 3.0313 | 1.7589 | 76.95% |
| 32 子块 | 32 | 2.2649 | 2.9787 | 1.7589 | 77.66% |

窗口加宽和归约树优化后 kernel 为 2.2649 ms，较原 16 子块版本缩短 0.92%，wrapper 基本持平。每头仍有 473 个计算子块，
其中 302 个 full。两个 MXU 各分配 3,874,816 周期。达到 90% 需将 kernel
缩短到 1.9543 ms，还差 0.3105 ms。反向两个 MXU 各分配 9,326,592 和
8,549,376 周期，表中的物理分配下界按较大值计算。

以下计数均为 `mixed_256k` 的 forward step 减去 `empty`。`MXU_BUSY_1/2`
分别统计恰好一个、两个 MXU 在忙的周期。`MXU_BUSY_0` 包含主机等待时间。

* 向量、标量发射分别为 4.352M、4.377M，分别超出 4.305M 目标预算约
  46K、71K。单忙和双忙分别为 0.770M、3.490M，合计 4.260M。按当前配对
  程度，目标只允许约 45.4K 双空闲周期。发射与矩阵工作会重叠。
* `MATMUL_PATH_RESERVED` 为 82.3K，`MRB_RESULT_WAIT` 为 21.4K，
  `ERF_RESULT_WAIT` 为 1.3K，`VMEM_LOAD_SLOT_CONFLICT` 为 11.2K。
  正式作业的前向 ISA 有 52,547 个静态 bundle，`vmatmul` 仍为 8,512 / 8,384，
  `vpop_mrb` 44,800，`vpop_erf` 28,288，spill 读写分别为 40,831 / 39,144。
  窗口变更基本只减少标量调度，在线 softmax 和 PV 的发射压力仍在。
* 同一 DMA 内从 8 增到 16 个活跃子块，full、edge、partial 的增量效率
  分别为 87.75%、84.85%、77.70%。对应每组标量发射为 8,823、9,132、9,996，
  90% 的预算约为 9,102 周期。即使省下窗口的固定开销，partial 的发射量
  仍超预算约 9.8%。
