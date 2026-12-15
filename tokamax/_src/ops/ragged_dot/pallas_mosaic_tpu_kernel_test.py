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
"""Regression tests for the tile schedule shared by GMM and TGMM."""

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.ragged_dot import pallas_mosaic_tpu_kernel as backend


class GroupMetadataTest(parameterized.TestCase):

  @parameterized.parameters(512, 6000, 7000, 10000)
  def test_group_starting_inside_penultimate_tile(self, tiles_m):
    tm = 1024
    m = tiles_m * tm
    # Float32 histogram edges can round the shared tile ID into the last bin.
    split = (tiles_m - 2) * tm + tm // 2
    (_, group_ids, tile_ids), num_tiles = backend.make_group_metadata(
        group_sizes=jnp.array([split, m - split], dtype=jnp.int32),
        m=m,
        tm=tm,
        start_group=jnp.int32(0),
        num_nonzero_groups=2,
        visit_empty_groups=False,
    )

    # Each group must visit the shared tile once, including the second group
    # whose first half-tile would otherwise be skipped.
    self.assertEqual(int(num_tiles), tiles_m + 1)
    np.testing.assert_array_equal(group_ids[-3:], [0, 1, 1])
    np.testing.assert_array_equal(tile_ids[:-2], np.arange(tiles_m - 1))
    np.testing.assert_array_equal(tile_ids[-2:], [tiles_m - 2, tiles_m - 1])


if __name__ == "__main__":
  absltest.main()
