# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for uint8 x int2 x86 dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels
from ynnpack.kernels.dot.generator.x86 import x86
from ynnpack.kernels.dot.generator.x86 import x86_avx
from ynnpack.kernels.dot.generator.x86 import x86_avx512


class x86_uint8_int2_int32(x86):

  def __init__(self, arch, vector_bits, tile_shape):
    super().__init__(
        arch, "uint8_int2_int32", "int32_t", vector_bits, tile_shape
    )
    self.a_type = "uint8_t"
    self.b_type = "int2x4"
    self.flags += ["dot_flag::consistent_arithmetic"]

  def b_tile_size_bytes(self):
    return f"{self.tile_shape[1] * self.tile_shape[2] // 4}"

  def broadcast_128(self):
    if self.bits == 256:
      return "_mm256_broadcastsi128_si256"
    elif self.bits == 512:
      return "_mm512_broadcast_i32x4"
    else:
      raise ValueError(f"Unsupported bits: {self.bits}")

  def use_shift_unpack(self):
    return False

  def use_gfni_unpack(self):
    return False

  def begin_func(self, func_name):
    mm = self._mm()
    bits = self.bits
    broadcast_128 = self.broadcast_128()
    if self.use_shift_unpack():
      if self.use_gfni_unpack():
        set1_epi64 = f"{mm}_set1_epi64" if bits == 512 else f"{mm}_set1_epi64x"
        mask_and_luts = f"""
const __m{bits}i mask = {mm}_set1_epi8(static_cast<char>(0xC0));
const __m{bits}i vshl6 = {set1_epi64}(0x0000000000000102ULL);
const __m{bits}i vshl4 = {set1_epi64}(0x0000000000000408ULL);
const __m{bits}i vshl2 = {set1_epi64}(0x0000000000001020ULL);
"""
      else:
        mask_and_luts = f"""
const __m{bits}i mask = {mm}_set1_epi8(static_cast<char>(0xC0));
"""
      force_luts = ""
    else:
      mask_and_luts = f"""
const __m{bits}i mask = {mm}_set1_epi8(0x0F);
const __m{bits}i sign_lut = {broadcast_128}(_mm_setr_epi8(0, 1, -2, -1, 0, 1, -2, -1, 0, 1, -2, -1, 0, 1, -2, -1));
const __m{bits}i sign_lut_x4 = {broadcast_128}(_mm_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, -2, -2, -2, -2, -1, -1, -1, -1));
"""
      force_luts = """
YNN_FORCE_REALIZATION(mask);
YNN_FORCE_REALIZATION(sign_lut);
YNN_FORCE_REALIZATION(sign_lut_x4);
"""
    return super().begin_func(func_name) + mask_and_luts + f"""
const __m{bits}i shuf_a0 = {broadcast_128}(_mm_setr_epi8(0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12, 0, 4, 8, 12));
const __m{bits}i shuf_a1 = {broadcast_128}(_mm_setr_epi8(1, 5, 9, 13, 1, 5, 9, 13, 1, 5, 9, 13, 1, 5, 9, 13));
const __m{bits}i shuf_a2 = {broadcast_128}(_mm_setr_epi8(2, 6, 10, 14, 2, 6, 10, 14, 2, 6, 10, 14, 2, 6, 10, 14));
const __m{bits}i shuf_a3 = {broadcast_128}(_mm_setr_epi8(3, 7, 11, 15, 3, 7, 11, 15, 3, 7, 11, 15, 3, 7, 11, 15));{force_luts}
YNN_FORCE_REALIZATION(shuf_a0);
YNN_FORCE_REALIZATION(shuf_a1);
YNN_FORCE_REALIZATION(shuf_a2);
YNN_FORCE_REALIZATION(shuf_a3);
"""

  def load_b_tile(self, k, j):
    bits = self.bits
    mm = self._mm()
    if self.use_shift_unpack():
      if self.use_gfni_unpack():
        return f"""
__m{bits}i b_{k+3}_{j} = {mm}_load_si{bits}({self.b_ptr(k, j, f"__m{bits}i")});
__m{bits}i b_{k+0}_{j} = {mm}_gf2p8affine_epi64_epi8(b_{k+3}_{j}, vshl6, 0);
__m{bits}i b_{k+1}_{j} = {mm}_gf2p8affine_epi64_epi8(b_{k+3}_{j}, vshl4, 0);
__m{bits}i b_{k+2}_{j} = {mm}_gf2p8affine_epi64_epi8(b_{k+3}_{j}, vshl2, 0);
b_{k+3}_{j} = {mm}_and_si{bits}(b_{k+3}_{j}, mask);
"""
      return f"""
__m{bits}i b_{k+3}_{j} = {mm}_load_si{bits}({self.b_ptr(k, j, f"__m{bits}i")});
__m{bits}i b_{k+0}_{j} = {mm}_and_si{bits}({mm}_slli_epi32(b_{k+3}_{j}, 6), mask);
__m{bits}i b_{k+1}_{j} = {mm}_and_si{bits}({mm}_slli_epi32(b_{k+3}_{j}, 4), mask);
__m{bits}i b_{k+2}_{j} = {mm}_and_si{bits}({mm}_slli_epi32(b_{k+3}_{j}, 2), mask);
b_{k+3}_{j} = {mm}_and_si{bits}(b_{k+3}_{j}, mask);
"""
    # Unpack 2-bit data to 8-bit, leaving every 4th value of K in 4 registers.
    # sign_lut computes sign_lut[x % 4], so it ignores the upper bits (except
    # the most significant bit). sign_lut_x4 computes sign_lut[(x / 4) % 4], it
    # ignores the lower 2 bits. Because of this, we only need to shift once, and
    # mask twice (instead of shift 3 times, mask 4 times)
    return f"""
__m{bits}i b_{k+0}_{j} = {mm}_load_si{bits}({self.b_ptr(k, j, f"__m{bits}i")});
__m{bits}i b_{k+2}_{j} = {mm}_srli_epi32(b_{k+0}_{j}, 4);
b_{k+2}_{j} = {mm}_and_si{bits}(mask, b_{k+2}_{j});
b_{k+0}_{j} = {mm}_and_si{bits}(mask, b_{k+0}_{j});

__m{bits}i b_{k+1}_{j} = {mm}_shuffle_epi8(sign_lut_x4, b_{k+0}_{j});
__m{bits}i b_{k+3}_{j} = {mm}_shuffle_epi8(sign_lut_x4, b_{k+2}_{j});
b_{k+0}_{j} = {mm}_shuffle_epi8(sign_lut, b_{k+0}_{j});
b_{k+2}_{j} = {mm}_shuffle_epi8(sign_lut, b_{k+2}_{j});
"""

  def finalize_c_tile(self, i, j):
    if self.use_shift_unpack():
      return f"c_{i}_{j} = {self._mm()}_srai_epi32(c_{i}_{j}, 6);\n"
    return ""

  def load_a_tile(self, i, k):
    # shuffle A to match this ordering, enabling 4-way dot products using either
    # dpbusd or pmaddubsw + pmaddwd.
    mm = self._mm()
    a_ptr = self.a_ptr(i, k)
    a_128 = f"_mm_loadu_si128(reinterpret_cast<const __m128i*>({a_ptr}))"
    return f"""
__m{self.bits}i a_{i}_{k+0} = {self.broadcast_128()}({a_128});
YNN_OPTIMIZATION_BARRIER(a_{i}_{k+0});
__m{self.bits}i a_{i}_{k+3} = {mm}_shuffle_epi8(a_{i}_{k+0}, shuf_a3);
__m{self.bits}i a_{i}_{k+2} = {mm}_shuffle_epi8(a_{i}_{k+0}, shuf_a2);
__m{self.bits}i a_{i}_{k+1} = {mm}_shuffle_epi8(a_{i}_{k+0}, shuf_a1);
a_{i}_{k+0} = {mm}_shuffle_epi8(a_{i}_{k+0}, shuf_a0);
"""

  def product(self, i, j, k):
    mm = self._mm()
    a_ik0 = f"a_{i}_{k+0}"
    a_ik1 = f"a_{i}_{k+1}"
    a_ik2 = f"a_{i}_{k+2}"
    a_ik3 = f"a_{i}_{k+3}"
    b_k0j = f"b_{k+0}_{j}"
    b_k1j = f"b_{k+1}_{j}"
    b_k2j = f"b_{k+2}_{j}"
    b_k3j = f"b_{k+3}_{j}"
    c_ij = f"c_{i}_{j}"
    if k == 0:
      # The first tile initializes the local accumulator of int16 values.
      result = f"""
__m{self.bits}i {c_ij}_block = {mm}_maddubs_epi16({a_ik0}, {b_k0j});
"""
    else:
      # Subsequent tiles add to the local accumulator. We can add 64 values of k
      # without overflow (32768 / (2*256) = 64).
      assert k <= 64
      result = f"""
{c_ij}_block = {mm}_add_epi16({c_ij}_block, {mm}_maddubs_epi16({a_ik0}, {b_k0j}));
"""
    result += f"""
{c_ij}_block = {mm}_add_epi16({c_ij}_block, {mm}_maddubs_epi16({a_ik1}, {b_k1j}));
{c_ij}_block = {mm}_add_epi16({c_ij}_block, {mm}_maddubs_epi16({a_ik2}, {b_k2j}));
{c_ij}_block = {mm}_add_epi16({c_ij}_block, {mm}_maddubs_epi16({a_ik3}, {b_k3j}));
"""
    if k + self.tile_shape[2] == self.block_shape[2]:
      # On the last tile, widen to int32, and add to the global accumulator.
      result += f"""
{c_ij} = {mm}_sub_epi32({c_ij}, {mm}_madd_epi16({c_ij}_block, {mm}_set1_epi16(-1)));
"""
    return result


class x86_avx2_uint8_int2_int32(x86_uint8_int2_int32, x86_avx):

  def __init__(self, arch="avx2", vector_bits=256):
    super().__init__(arch, vector_bits, tile_shape=(1, 8, 16))


class x86_avx512_uint8_int2_int32(x86_uint8_int2_int32, x86_avx512):

  def __init__(self, arch="avx512", vector_bits=512):
    super().__init__(arch, vector_bits, tile_shape=(1, 16, 16))


class x86_avx512vnni_uint8_int2_int32(x86_avx512_uint8_int2_int32):

  def __init__(self, arch="avx512vnni"):
    super().__init__(arch)

  def use_shift_unpack(self):
    return True

  def product(self, i, j, k):
    mm = self._mm()
    return f"""
c_{i}_{j} = {mm}_dpbusd_epi32(c_{i}_{j}, a_{i}_{k+0}, b_{k+0}_{j});
c_{i}_{j} = {mm}_dpbusd_epi32(c_{i}_{j}, a_{i}_{k+1}, b_{k+1}_{j});
c_{i}_{j} = {mm}_dpbusd_epi32(c_{i}_{j}, a_{i}_{k+2}, b_{k+2}_{j});
c_{i}_{j} = {mm}_dpbusd_epi32(c_{i}_{j}, a_{i}_{k+3}, b_{k+3}_{j});
"""


class x86_avx512vnnigfni_uint8_int2_int32(x86_avx512vnni_uint8_int2_int32):

  def __init__(self, arch="avx512vnnigfni"):
    super().__init__(arch)

  def use_gfni_unpack(self):
    return True


class x86_avxvnni_uint8_int2_int32(x86_avx2_uint8_int2_int32):

  def __init__(self, arch="avxvnni"):
    super().__init__(arch)
    self._use_shift_unpack = False

  def begin_func(self, func_name):
    # With 8 accumulators (4x16x16) on 16-register AVX-VNNI, shift-and-mask
    # spills an accumulator inside the K loop. Latch per-function before loop_j
    # narrows self.block_shape for the N tail loop.
    self._use_shift_unpack = (
        self.block_shape[0] * (self.block_shape[1] // self.tile_shape[1]) < 8
    )
    return super().begin_func(func_name)

  def use_shift_unpack(self):
    return self._use_shift_unpack

  def product(self, i, j, k):
    mm = self._mm()
    return f"""
c_{i}_{j} = {mm}_dpbusd_avx_epi32(c_{i}_{j}, a_{i}_{k+0}, b_{k+0}_{j});
c_{i}_{j} = {mm}_dpbusd_avx_epi32(c_{i}_{j}, a_{i}_{k+1}, b_{k+1}_{j});
c_{i}_{j} = {mm}_dpbusd_avx_epi32(c_{i}_{j}, a_{i}_{k+2}, b_{k+2}_{j});
c_{i}_{j} = {mm}_dpbusd_avx_epi32(c_{i}_{j}, a_{i}_{k+3}, b_{k+3}_{j});
"""


def main():
  generate_dot_kernels(
      x86_avx2_uint8_int2_int32(),
      [
          # Register pressure is high here. For m = 1, it's better to reduce
          # block_k unrolling, despite widening earlier. For m > 1, the widening
          # optimization is more helpful.
          (1, 32, 16),
          (2, 16, 32),
          (3, 16, 32),
          (4, 16, 32),
      ],
  )

  generate_dot_kernels(
      x86_avx512_uint8_int2_int32(),
      [
          (1, 64, 32),
          (2, 64, 32),
          (3, 64, 32),
          (4, 64, 32),
          # These kernels have marginal value, but help the cost model fit.
          (4, 32, 32),
          (5, 32, 32),
          (8, 32, 32),
      ],
  )

  generate_dot_kernels(
      x86_avx512vnni_uint8_int2_int32(),
      [
          (1, 64, 16),
          (2, 64, 16),
          (3, 64, 16),
          (4, 64, 16),
          # These kernels have marginal value, but help the cost model fit.
          (4, 32, 16),
          (5, 32, 16),
          (8, 32, 16),
      ],
  )

  generate_dot_kernels(
      x86_avx512vnnigfni_uint8_int2_int32(),
      [
          (1, 64, 16),
          (2, 64, 16),
          (3, 64, 16),
          (4, 64, 16),
          # These kernels have marginal value, but help the cost model fit.
          (4, 32, 16),
          (5, 32, 16),
          (8, 32, 16),
      ],
  )

  generate_dot_kernels(
      x86_avxvnni_uint8_int2_int32(),
      [
          (1, 32, 16),
          (2, 16, 16),
          (3, 16, 16),
          (4, 16, 16),
          # These kernels have marginal value, but help the cost model fit.
          (2, 8, 16),
          (3, 8, 16),
          (4, 8, 16),
      ],
  )


if __name__ == "__main__":
  main()
