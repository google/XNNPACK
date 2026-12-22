# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for fp32 arm dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.arm import arm_neon
from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels


class arm_neon_fp32(arm_neon):

  def __init__(self, arch="neon", tile_shape=(1, 4, 1)):
    super().__init__(arch, "fp32", "float", tile_shape)
    self.a_type = "float"
    self.b_type = "float"
    self.flags += ["dot_flag::consistent_arithmetic"]
    self.flags += ["dot_flag::unaligned_b"]

  def b_alignment_bytes(self):
    return 4

  def load_a_tile(self, i, k):
    _, _, block_k = self.block_shape
    if block_k == 1:
      return f"float32x4_t a_{i}_{k} = vdupq_n_f32(*{self.a_ptr(i, k)});\n"
    elif block_k == 2:
      if k % 2 != 0:
        return ""
      return f"float32x2_t a_{i}_{k} = vld1_f32({self.a_ptr(i, k)});\n"
    else:
      assert block_k % 4 == 0
      if k % 4 != 0:
        return ""
      return f"float32x4_t a_{i}_{k} = vld1q_f32({self.a_ptr(i, k)});\n"

  def load_b_tile(self, k, j):
    return f"float32x4_t b_{k}_{j} = vld1q_f32({self.b_ptr(k, j)});\n"

  def load_b_tile_tail(self, k, j):
    ptr = self.b_ptr(k, j)
    size = f"min(sizeof(float32x4_t), sub_sat(N, {j}) * sizeof(float))"
    return f"""\
float32x4_t b_{k}_{j} = vdupq_n_f32(0.0f);
std::memcpy(&b_{k}_{j}, {ptr}, {size});
"""


class arm64_neon_fp32(arm_neon_fp32):
  def product(self, i, j, k):
    c_ij = f"c_{i}_{j}"
    b_kj = f"b_{k}_{j}"
    a_ik = f"a_{i}_{(k//4)*4}"
    _, _, block_k = self.block_shape
    if block_k == 1:
      return f"{c_ij} = vfmaq_f32({c_ij}, {b_kj}, {a_ik});\n"
    elif block_k == 2:
      return f"{c_ij} = vfmaq_lane_f32({c_ij}, {b_kj}, {a_ik}, {k%2});\n"
    else:
      assert block_k % 4 == 0
      return f"{c_ij} = vfmaq_laneq_f32({c_ij}, {b_kj}, {a_ik}, {k%4});\n"


def main():
  generate_dot_kernels(
      arm64_neon_fp32(),
      [
          (1, 64, 4),
          (1, 32, 4),
          (2, 32, 4),
          (3, 32, 4),
          (1, 16, 4),
          (2, 16, 4),
          (3, 16, 4),
          (4, 16, 4),
          (5, 16, 4),
          (1, 8, 4),
          (4, 8, 4),
          (6, 8, 4),
          (8, 8, 4),
          (8, 4, 4),
      ],
  )


if __name__ == "__main__":
  main()
