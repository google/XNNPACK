# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for fp32 arm dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.arm import arm_neon
from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels


class arm_neon_bf16_bf16_fp32(arm_neon):
  def __init__(self, arch="neon", tile_shape=(1, 4, 2)):
    super().__init__(arch, "bf16_bf16_fp32", "float", tile_shape)
    self.a_type = "bfloat16"
    self.a_load_type = "__bf16"
    self.b_type = "bfloat16"
    self.b_load_type = "__bf16"


class arm_neonbf16_bf16_bf16_fp32_k2(arm_neon_bf16_bf16_fp32):
  def __init__(self, arch="neonbf16", tile_shape=(1, 4, 2)):
    super().__init__(arch, tile_shape)

  def header(self):
    return super().header() + """

namespace {

YNN_INTRINSIC bfloat16x4_t unaligned_load_broadcast_bf16x2(const __bf16* ptr) {
    float value;
    memcpy(&value, ptr, sizeof(float));
    return vreinterpret_bf16_f32(vdup_n_f32(value));
}

}  // namespace
"""

  def load_a_tile(self, i, k):
    _, _, block_k = self.block_shape
    a_ptr = self.a_ptr(i, k)
    a = f"a_{i}_{k}"
    if block_k == 2:
      return f"bfloat16x4_t {a} = unaligned_load_broadcast_bf16x2({a_ptr});\n"
    elif block_k == 4:
      if k % 4 != 0:
        return ""
      return f"bfloat16x4_t {a} = vld1_bf16({a_ptr});\n"
    else:
      assert block_k % 8 == 0
      if k % 8 != 0:
        return ""
      return f"bfloat16x8_t {a} = vld1q_bf16({a_ptr});\n"

  def load_b_tile(self, k, j):
    return f"bfloat16x8_t b_{k}_{j} = vld1q_bf16({self.b_ptr(k, j)});\n"

  def product(self, i, j, k):
    c = f"c_{i}_{j}"
    b = f"b_{k}_{j}"
    _, _, block_k = self.block_shape
    if block_k == 2:
      return f"{c} = vbfdotq_lane_f32({c}, {b}, a_{i}_{k}, 0);\n"
    elif block_k == 4:
      return f"{c} = vbfdotq_lane_f32({c}, {b}, a_{i}_{0}, {k//2});\n"
    else:
      assert block_k % 8 == 0
      return (
          f"{c} = vbfdotq_laneq_f32({c}, {b}, a_{i}_{(k//8)*8}, {(k//2)%4});\n"
      )


def main():
  generate_dot_kernels(
      arm_neonbf16_bf16_bf16_fp32_k2(),
      [
          (1, 64, 4),
          (1, 32, 4),
          (2, 32, 4),
          (1, 16, 4),
          (2, 16, 4),
          (3, 16, 4),
          (4, 16, 4),
          (1, 8, 4),
          (4, 8, 4),
          (6, 8, 4),
          (8, 4, 4),
      ],
  )


if __name__ == "__main__":
  main()
