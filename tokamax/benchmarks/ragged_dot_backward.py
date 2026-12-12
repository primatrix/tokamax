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
"""Backward ragged-dot benchmark cases used by the MaxText MoE integration."""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import tokamax
from tokamax._src.ops.ragged_dot import pallas_mosaic_tpu as ragged_dot_impl
from tokamax._src.ops.ragged_dot import pallas_mosaic_tpu_kernel as tokamax_backend


_DTYPE = jnp.bfloat16
_PRECISION = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
_NUM_GROUPS = 64
_NUM_ROWS = 65536

# Expert-major group sizes. Every case has the same M buffer size while
# exercising partial tiles, skewed routing, and empty experts.
GROUP_CASES = {
    "uniform": (1024,) * _NUM_GROUPS,
    "one_empty": (0, 1056) + (1040,) * 62,
    "eight_empty": (0,) * 8 + (1186,) + (1170,) * 55,
    "skewed": (16384, 16384) + (512,) * 60 + (1024,) * 2,
    "half_empty": (0,) * 32 + (2048,) * 32,
}


def _validate_cases():
  for name, sizes in GROUP_CASES.items():
    if len(sizes) != _NUM_GROUPS or sum(sizes) != _NUM_ROWS:
      raise ValueError(f"Invalid group case {name}: {len(sizes)=}, {sum(sizes)=}")


def _make_inputs(k, n):
  arrays = []
  for seed, shape in enumerate(((_NUM_ROWS, k), (_NUM_GROUPS, k, n), (_NUM_ROWS, n))):
    values = jax.random.bits(jax.random.key(seed), shape, dtype=jnp.uint8)
    arrays.append(((values.astype(jnp.int16) % 5 - 2).astype(_DTYPE) / 8).block_until_ready())
  return arrays


def _build(k, n, direction, mode):
  if mode == "vjp":
    def function(x, weights, grad, group_sizes):
      def forward(lhs, rhs):
        return tokamax.ragged_dot(
            lhs,
            rhs,
            group_sizes,
            implementation="mosaic",
            precision=_PRECISION,
        )

      _, backward = jax.vjp(forward, x, weights)
      return backward(grad)[int(direction == "dW")]
  elif mode in ("maxtext", "maxtext_skip_empty"):
    skip_empty_groups = mode == "maxtext_skip_empty"

    def function(x, weights, grad, group_sizes):
      if direction == "dX":
        return tokamax_backend.gmm(
            grad,
            weights,
            group_sizes,
            precision=_PRECISION,
            out_dtype=_DTYPE,
            tiling=(512, 1024, 1024),
            transpose_rhs=True,
            input_buffer_count=2,
        )
      return tokamax_backend.tgmm(
          x.T,
          grad,
          group_sizes,
          precision=_PRECISION,
          out_dtype=_DTYPE,
          tiling=(512, 1024, 1024),
          input_buffer_count=2,
          combine_scopes=False,
          skip_empty_groups=skip_empty_groups,
      )
  elif mode == "tuned":
    def function(x, weights, grad, group_sizes):
      if direction == "dX":
        return tokamax_backend.gmm(
            grad,
            weights,
            group_sizes,
            precision=_PRECISION,
            out_dtype=_DTYPE,
            tiling=(512, n, k // 2),
            transpose_rhs=True,
            input_buffer_count=2,
        )
      return tokamax_backend.tgmm(
          x.T,
          grad,
          group_sizes,
          precision=_PRECISION,
          out_dtype=_DTYPE,
          tiling=(512, k // 2, n // 2),
          input_buffer_count=2,
          combine_scopes=True,
      )
  else:
    raise ValueError(f"Unknown benchmark mode: {mode}")
  return jax.jit(function)


def _reference(x, weights, grad, group_sizes, direction):
  if direction == "dW":
    lhs, rhs = x, grad
    dims = ragged_dot_impl.DRHS_RAGGED_DOT_DIM_NUMS
  else:
    lhs, rhs = grad, weights
    dims = ragged_dot_impl.DLHS_RAGGED_DOT_DIM_NUMS
  return jax.lax.ragged_dot_general(
      lhs,
      rhs,
      group_sizes,
      dims,
      precision=_PRECISION,
      preferred_element_type=jnp.float32,
  ).astype(_DTYPE)


def _time(executable, args, iterations):
  for _ in range(4):
    executable(*args).block_until_ready()
  samples = []
  for _ in range(iterations):
    start = time.perf_counter_ns()
    executable(*args).block_until_ready()
    samples.append((time.perf_counter_ns() - start) / 1e6)
  return float(np.median(samples)), float(np.percentile(samples, 90))


def main(iterations):
  _validate_cases()
  if jax.default_backend() != "tpu":
    raise RuntimeError("This benchmark requires a TPU backend.")

  for label, k, n in (("wi", 3584, 2560), ("wo", 2560, 3584)):
    x, weights, grad = _make_inputs(k, n)
    for direction in ("dW", "dX"):
      uniform_sizes = jnp.asarray(GROUP_CASES["uniform"], jnp.int32)
      functions = {
          mode: _build(k, n, direction, mode)
          for mode in ("vjp", "maxtext", "maxtext_skip_empty", "tuned")
      }
      executables = {
          mode: function.lower(x, weights, grad, uniform_sizes).compile()
          for mode, function in functions.items()
      }
      for case_name, sizes in GROUP_CASES.items():
        group_sizes = jnp.asarray(sizes, jnp.int32)
        args = (x, weights, grad, group_sizes)
        expected = _reference(x, weights, grad, group_sizes, direction)
        timings = {}
        for mode, executable in executables.items():
          actual = executable(*args)
          error = jnp.max(jnp.abs(actual.astype(jnp.float32) - expected.astype(jnp.float32)))
          if actual.shape != expected.shape or actual.dtype != expected.dtype or float(error) != 0:
            raise AssertionError(f"{label=} {direction=} {case_name=} {mode=} {error=}")
          p50, p90 = _time(executable, args, iterations)
          timings[mode] = (p50, p90)
          print(
              f"TIME {label} {direction} {case_name} {mode} "
              f"p50_ms={p50:.4f} p90_ms={p90:.4f}",
              flush=True,
          )
        baseline = timings["maxtext"][0]
        optimized = timings["maxtext_skip_empty"][0]
        print(
            f"SPEEDUP {label} {direction} {case_name} maxtext_skip_empty "
            f"p50_ratio={baseline / optimized:.4f}",
            flush=True,
        )


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--iterations", type=int, default=20)
  main(parser.parse_args().iterations)
