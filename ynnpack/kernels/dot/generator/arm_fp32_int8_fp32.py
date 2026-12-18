# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for fp32 x int8 -> fp32 arm dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.arm import arm_neon
from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels


class arm64_fp32_int8_fp32(arm_neon):

  def __init__(self, arch, tile_shape=(1, 4, 1)):
    super().__init__(arch, "fp32_int8_fp32", "float", tile_shape)
    self.a_type = "float"
    self.b_type = "int8_t"
    self.flags += ["dot_flag::consistent_arithmetic"]
    self.flags += ["dot_flag::unaligned_b"]

  def b_alignment_bytes(self):
    return 1

  def load_a_tile(self, i, k):
    if k % 4 == 0:
      return f"float32x4_t a_{i}_{k} = vld1q_f32({self.a_ptr(i, k)});\n"
    return ""

  def load_a_tile_tail(self, i, k):
    return f"float32x4_t a_{i}_{k} = vdupq_n_f32(*{self.a_ptr(i, k)});\n"

  def product(self, i, j, k):
    c_ij = f"c_{i}_{j}"
    b_kj = f"b_{k}_{j}"
    a_ik = f"a_{i}_{(k // 4) * 4}"
    _, _, block_k = self.block_shape
    if block_k == 1:
      return f"{c_ij} = vfmaq_f32({c_ij}, {b_kj}, {a_ik});\n"
    elif block_k == 2:
      return f"{c_ij} = vfmaq_lane_f32({c_ij}, {b_kj}, {a_ik}, {k % 2});\n"
    else:
      assert block_k % 4 == 0
      return f"{c_ij} = vfmaq_laneq_f32({c_ij}, {b_kj}, {a_ik}, {k % 4});\n"


class arm64_neon_fp32_int8_fp32(arm64_fp32_int8_fp32):

  def __init__(self):
    super().__init__("neon")

  def header(self):
    return super().header() + """

namespace {

YNN_INTRINSIC float32x4_t load_int8x4_as_f32(const int8_t* ptr) {
  int32_t value;
  std::memcpy(&value, ptr, sizeof(int32_t));
  int8x8_t s8 = vreinterpret_s8_s32(vdup_n_s32(value));
  int16x4_t s16 = vget_low_s16(vmovl_s8(s8));
  return vcvtq_f32_s32(vmovl_s16(s16));
}

}  // namespace
"""

  def load_b_tile(self, k, j):
    return f"float32x4_t b_{k}_{j} = load_int8x4_as_f32({self.b_ptr(k, j)});\n"

  def load_b_tile_tail(self, k, j):
    ptr = self.b_ptr(k, j)
    size = f"min(sizeof(int32_t), sub_sat(N, {j}) * sizeof(int8_t))"
    return f"""\
int8_t b_raw_{k}_{j}[4] = {{0, 0, 0, 0}};
std::memcpy(b_raw_{k}_{j}, {ptr}, {size});
float32x4_t b_{k}_{j} = load_int8x4_as_f32(b_raw_{k}_{j});
"""


class arm64_sve_fp32_int8_fp32(arm64_fp32_int8_fp32):

  def __init__(self):
    super().__init__("sve")

  def header(self):
    return (
        """
#include <arm_sve.h>
#include <arm_neon_sve_bridge.h>

"""
        + super().header()
    )

  def begin_func(self, func_name):
    result = super().begin_func(func_name)
    result += "  const svbool_t pg = svptrue_pat_b32(SV_VL4);\n"
    return result

  def load_b_tile(self, k, j):
    ptr = self.b_ptr(k, j)
    return (
        f"float32x4_t b_{k}_{j} ="
        f" svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, {ptr})));\n"
    )

  def load_b_tile_tail(self, k, j):
    ptr = self.b_ptr(k, j)
    return (
        f"svbool_t p_{k}_{j} = svwhilelt_b32(static_cast<uint64_t>(0),"
        f" static_cast<uint64_t>(min(4, sub_sat(N, {j}))));\n"
        f"float32x4_t b_{k}_{j} = svget_neonq_f32("
        f"svcvt_f32_s32_x(pg, svld1sb_s32(p_{k}_{j}, {ptr})));\n"
    )


BLOCK_SHAPES = [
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
]

generate_dot_kernels(arm64_neon_fp32_int8_fp32(), BLOCK_SHAPES)
generate_dot_kernels(arm64_sve_fp32_int8_fp32(), BLOCK_SHAPES)
