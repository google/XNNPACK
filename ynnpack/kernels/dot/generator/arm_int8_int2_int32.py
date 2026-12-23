# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for int8 x int2 arm dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.arm import arm_neon
from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels


class arm_int8_int2_int32(arm_neon):

  def __init__(self, arch, tile_shape):
    super().__init__(arch, "int8_int2_int32", "int32_t", tile_shape)
    self.a_type = "int8_t"
    self.b_type = "int2x4"
    self.flags += ["dot_flag::consistent_arithmetic"]

  def b_tile_size_bytes(self):
    return f"{self.tile_shape[1] * self.tile_shape[2] // 4}"


class arm_neondot_int8_int2_int32(arm_int8_int2_int32):

  def __init__(self):
    super().__init__("neondot", (1, 4, 16))

  def header(self):
    return super().header() + """
namespace {

#ifdef YNN_ARCH_ARM32
YNN_INTRINSIC int8x16_t vqtbl1q_s8(int8x16_t a, uint8x16_t b) {
  int8x8x2_t a64 = {vget_low_s8(a), vget_high_s8(a)};
  int8x8_t result0 = vtbl2_s8(a64, vreinterpret_s8_u8(vget_low_u8(b)));
  int8x8_t result1 = vtbl2_s8(a64, vreinterpret_s8_u8(vget_high_u8(b)));
  return vcombine_s8(result0, result1);
}
#endif  // YNN_ARCH_ARM32

}
"""

  def begin_func(self, func_name):
    result = super().begin_func(func_name)
    result += """
  const uint8_t shuf_a_data[] = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
  const uint8x16_t shuf_a = vld1q_u8(shuf_a_data);
#ifdef YNN_ARCH_ARM64
  const int8_t sign_lut_x0_data[] = {0, 1, -2, -1, 0, 1, -2, -1, 0, 1, -2, -1, 0, 1, -2, -1};
  const int8_t sign_lut_x4_data[] = {0, 0, 0, 0, 1, 1, 1, 1, -2, -2, -2, -2, -1, -1, -1, -1};
  const int8x16_t sign_lut_x0 = vld1q_s8(sign_lut_x0_data);
  const int8x16_t sign_lut_x4 = vld1q_s8(sign_lut_x4_data);
  const uint8x16_t mask = vdupq_n_u8(0x0f);
#endif
"""
    return result

  def load_a_tile(self, i, k):
    return f"""
int8x16_t a_raw_{i}_{k} = vld1q_s8({self.a_ptr(i, k, "int8_t")});
int8x16_t a_{i}_{k} = vqtbl1q_s8(a_raw_{i}_{k}, shuf_a);
"""

  def load_b_tile(self, k, j):
    return f"""
#ifdef YNN_ARCH_ARM64
uint8x16_t ub_{k+0}_{j} = vld1q_u8({self.b_ptr(k, j, "uint8_t")});
uint8x16_t ub_{k+2}_{j} = vshrq_n_u8(ub_{k+0}_{j}, 4);
ub_{k+0}_{j} = vandq_u8(ub_{k+0}_{j}, mask);
int8x16_t b_{k+0}_{j} = vqtbl1q_s8(sign_lut_x0, ub_{k+0}_{j});
int8x16_t b_{k+1}_{j} = vqtbl1q_s8(sign_lut_x4, ub_{k+0}_{j});
int8x16_t b_{k+2}_{j} = vqtbl1q_s8(sign_lut_x0, ub_{k+2}_{j});
int8x16_t b_{k+3}_{j} = vqtbl1q_s8(sign_lut_x4, ub_{k+2}_{j});
#else
int8x16_t b_{k}_{j} = vld1q_s8({self.b_ptr(k, j, "int8_t")});
int8x16_t b_{k+3}_{j} = vshrq_n_s8(b_{k}_{j}, 6);
int8x16_t b_{k+2}_{j} = vshrq_n_s8(vshlq_n_s8(b_{k}_{j}, 2), 6);
int8x16_t b_{k+1}_{j} = vshrq_n_s8(vshlq_n_s8(b_{k}_{j}, 4), 6);
b_{k}_{j} = vshrq_n_s8(vshlq_n_s8(b_{k}_{j}, 6), 6);
#endif
"""

  def product(self, i, j, k):
    return f"""
c_{i}_{j} = vdotq_lane_s32(c_{i}_{j}, b_{k}_{j}, vget_low_s8(a_{i}_{k}), 0);
c_{i}_{j} = vdotq_lane_s32(c_{i}_{j}, b_{k+1}_{j}, vget_low_s8(a_{i}_{k}), 1);
c_{i}_{j} = vdotq_lane_s32(c_{i}_{j}, b_{k+2}_{j}, vget_high_s8(a_{i}_{k}), 0);
c_{i}_{j} = vdotq_lane_s32(c_{i}_{j}, b_{k+3}_{j}, vget_high_s8(a_{i}_{k}), 1);
"""


class arm64_neoni8mm_int8_int2_int32(arm_int8_int2_int32):

  def __init__(self):
    super().__init__("neoni8mm", (2, 4, 16))

  def a_row_ptr(self, i, k):
    i_clamped = f"min({i}, M - 1)" if i != 0 else "0"
    return (
        "reinterpret_cast<const int8_t*>(offset_bytes(A_k1,"
        f" ({i_clamped} * A_stride_m) + ({k} * sizeof(int8_t))))"
    )

  def begin_func(self, func_name):
    result = super().begin_func(func_name)
    result += """
  const int8_t sign_lut_x0_data[] = {0, 1, -2, -1, 0, 1, -2, -1, 0, 1, -2, -1, 0, 1, -2, -1};
  const int8_t sign_lut_x4_data[] = {0, 0, 0, 0, 1, 1, 1, 1, -2, -2, -2, -2, -1, -1, -1, -1};
  const int8x16_t sign_lut_x0 = vld1q_s8(sign_lut_x0_data);
  const int8x16_t sign_lut_x4 = vld1q_s8(sign_lut_x4_data);
  const uint8x16_t b_mask = vdupq_n_u8(0x0f);
"""
    return result

  def load_a_tile(self, i, k):
    return f"""
int8x16_t a0_{i}_{k} = vld1q_s8({self.a_row_ptr(i, k)});
int8x16_t a1_{i}_{k} = vld1q_s8({self.a_row_ptr(i + 1, k)});
int8x16_t a_p_{i}_{k} = vuzp1q_s8(a0_{i}_{k}, a1_{i}_{k});
int8x16_t a_q_{i}_{k} = vuzp2q_s8(a0_{i}_{k}, a1_{i}_{k});
"""

  def unpack_b_p(self, k, j):
    return f"""
uint8x16_t b_raw_{k}_{j} = vld1q_u8({self.b_ptr(k, j, "uint8_t")});
uint8x16_t b_hi_{k}_{j} = vshrq_n_u8(b_raw_{k}_{j}, 4);
uint8x16_t b_lo_{k}_{j} = vandq_u8(b_raw_{k}_{j}, b_mask);
uint8x16_t u_{k}_{j+0} = vzip1q_u8(b_lo_{k}_{j}, b_hi_{k}_{j});
uint8x16_t u_{k}_{j+2} = vzip2q_u8(b_lo_{k}_{j}, b_hi_{k}_{j});
int8x16_t b_p_{k}_{j+0} = vqtbl1q_s8(sign_lut_x0, u_{k}_{j+0});
int8x16_t b_p_{k}_{j+2} = vqtbl1q_s8(sign_lut_x0, u_{k}_{j+2});
"""

  def unpack_b_q(self, k, j):
    return f"""
int8x16_t b_q_{k}_{j+0} = vqtbl1q_s8(sign_lut_x4, u_{k}_{j+0});
int8x16_t b_q_{k}_{j+2} = vqtbl1q_s8(sign_lut_x4, u_{k}_{j+2});
"""

  def product_p(self, i, j, k):
    return f"""
c_{i}_{j+0} = vmmlaq_s32(c_{i}_{j+0}, a_p_{i}_{k}, b_p_{k}_{j+0});
c_{i}_{j+2} = vmmlaq_s32(c_{i}_{j+2}, a_p_{i}_{k}, b_p_{k}_{j+2});
"""

  def product_q(self, i, j, k):
    return f"""
c_{i}_{j+0} = vmmlaq_s32(c_{i}_{j+0}, a_q_{i}_{k}, b_q_{k}_{j+0});
c_{i}_{j+2} = vmmlaq_s32(c_{i}_{j+2}, a_q_{i}_{k}, b_q_{k}_{j+2});
"""

  def _asm_barrier(self, regs):
    operands = ", ".join(f'"+w"({r})' for r in regs)
    return f'#if defined(__GNUC__)\n__asm volatile("" : {operands});\n#endif\n'

  def generate_block(self, a_tail=False, b_tail=False):
    result = ""
    # For tall blocks with small N, unpack B first and stream A one 2-row tile
    # at a time to avoid spilling accumulators.
    if self.block_shape[1] <= 8 and self.block_shape[0] >= 8:
      for k in range(0, self.block_shape[2], self.tile_shape[2]):
        for j in range(0, self.block_shape[1], self.tile_shape[1]):
          result += self.unpack_b_p(k, j)
          result += self.unpack_b_q(k, j)
          if self.block_shape[0] * self.block_shape[1] >= 80:
            result += self._asm_barrier([
                f"b_p_{k}_{j+0}",
                f"b_p_{k}_{j+2}",
                f"b_q_{k}_{j+0}",
                f"b_q_{k}_{j+2}",
            ])
        for i in range(0, self.block_shape[0], self.tile_shape[0]):
          result += self.load_a_tile(i, k)
          for j in range(0, self.block_shape[1], self.tile_shape[1]):
            result += self.product_p(i, j, k)
            result += self.product_q(i, j, k)
          c_regs = []
          for j in range(0, self.block_shape[1], self.tile_shape[1]):
            c_regs.extend([f"c_{i}_{j+0}", f"c_{i}_{j+2}"])
          result += self._asm_barrier(c_regs)
      return result

    for i in range(0, self.block_shape[0], self.tile_shape[0]):
      for k in range(0, self.block_shape[2], self.tile_shape[2]):
        result += self.load_a_tile(i, k)
    result += "\n"
    for j in range(0, self.block_shape[1], self.tile_shape[1]):
      for k in range(0, self.block_shape[2], self.tile_shape[2]):
        result += self.unpack_b_p(k, j)
        for i in range(0, self.block_shape[0], self.tile_shape[0]):
          result += self.product_p(i, j, k)
        result += self.unpack_b_q(k, j)
        for i in range(0, self.block_shape[0], self.tile_shape[0]):
          result += self.product_q(i, j, k)
        c_regs = []
        for i in range(0, self.block_shape[0], self.tile_shape[0]):
          c_regs.extend([f"c_{i}_{j+0}", f"c_{i}_{j+2}"])
        result += self._asm_barrier(c_regs)
    return result

  def init_c_tile(self, i, j):
    return f"""
int32x4_t c_{i}_{j+0} = vdupq_n_s32(0);
int32x4_t c_{i}_{j+2} = vdupq_n_s32(0);
"""

  def add_c_tile(self, i, j):
    return f"""
c_{i+0}_{j} = vaddq_s32(c_{i+0}_{j}, vld1q_s32({self.c_in_ptr(i+0, j)}));
c_{i+1}_{j} = vaddq_s32(c_{i+1}_{j}, vld1q_s32({self.c_in_ptr(i+1, j)}));
"""

  def store_c_tile(self, i, j):
    return f"""
vst1q_s32({self.c_out_ptr(i+1, j)}, c_{i+1}_{j});
vst1q_s32({self.c_out_ptr(i+0, j)}, c_{i+0}_{j});
"""

  def finalize_c_tile(self, i, j):
    c0 = f"c_{i}_{j+0}"
    c2 = f"c_{i}_{j+2}"
    return f"""
int32x4_t c_{i+1}_{j} = vcombine_s32(vget_high_s32({c0}), vget_high_s32({c2}));
c_{i+0}_{j} = vcombine_s32(vget_low_s32({c0}), vget_low_s32({c2}));
"""


def main():
  generate_dot_kernels(
      arm_neondot_int8_int2_int32(),
      [
          (1, 32, 16),
          (1, 16, 16),
          (2, 16, 16),
          (1, 8, 16),
          (2, 8, 16),
          (3, 8, 16),
          (4, 8, 16),
          (8, 8, 16),
          (8, 4, 16),
      ],
  )
  generate_dot_kernels(
      arm64_neoni8mm_int8_int2_int32(),
      [
          (2, 32, 16),
          (4, 16, 16),
          (4, 8, 16),
          (6, 8, 16),
          (8, 8, 16),
          (10, 8, 16),
          (12, 4, 16),
          (16, 4, 16),
      ],
  )


if __name__ == "__main__":
  main()
