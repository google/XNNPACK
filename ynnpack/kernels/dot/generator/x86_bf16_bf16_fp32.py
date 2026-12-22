# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for bf16 x86 dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels
from ynnpack.kernels.dot.generator.x86 import x86
from ynnpack.kernels.dot.generator.x86 import x86_avx
from ynnpack.kernels.dot.generator.x86 import x86_avx512


class x86_bf16_bf16_fp32(x86):
  def __init__(self, arch, bits, tile_shape):
    super().__init__(arch, "bf16_bf16_fp32", "float", bits, tile_shape)
    self.a_type = "bfloat16"
    self.a_load_type = "std::uint16_t"
    self.b_type = "bfloat16"
    self.b_load_type = "std::uint16_t"
    # Very interestingly, fma doesn't seem to matter for bf16!
    self.flags += ["dot_flag::consistent_arithmetic"]

  def header(self):
    return super().header() + f"""

namespace {{

YNN_INTRINSIC __m{self.bits}i unaligned_load_broadcast_bf16x2(const std::uint16_t* ptr) {{
    int32_t value;
    memcpy(&value, ptr, sizeof(int32_t));
    return {self._mm()}_set1_epi32(value);
}}

}}  // namespace
"""

  # These load tile functions produce a value for both k = 0, and k = 1,
  # assuming that the `product` implementation will add these two partial tile
  # results together.
  def load_a_tile(self, i, k):
    bits = self.bits
    ptr = self.a_ptr(i, k)
    mask = f"{self._mm()}_set1_epi32(0xffff0000)"
    cast = f"{self._mm()}_castsi{bits}_ps"
    a_ik = f"a_{i}_{k}_k2"
    return f"""
__m{bits}i {a_ik} = unaligned_load_broadcast_bf16x2({ptr});
__m{bits} a_{i}_{k+0} = {cast}({self._mm()}_slli_epi32({a_ik}, 16));
__m{bits} a_{i}_{k+1} = {cast}({self._mm()}_and_si{bits}({a_ik}, {mask}));
"""

  def load_b_tile(self, k, j):
    bits = self.bits
    ptr = self.b_ptr(k, j, f"__m{bits}i")
    mask = f"{self._mm()}_set1_epi32(0xffff0000)"
    cast = f"{self._mm()}_castsi{bits}_ps"
    b_kj = f"b_{k}_{j}_k2"
    return f"""
__m{bits}i {b_kj} = {self._mm(bits)}_load_si{bits}({ptr});
__m{bits} b_{k+0}_{j} = {cast}({self._mm()}_slli_epi32({b_kj}, 16));
__m{bits} b_{k+1}_{j} = {cast}({self._mm()}_and_si{bits}({b_kj}, {mask}));
"""


class x86_avx2_bf16_bf16_fp32(x86_bf16_bf16_fp32, x86_avx):
  def __init__(self, arch="avx2", bits=256, tile_shape=(1, 8, 2)):
    super().__init__(arch, bits, tile_shape)

  def header(self):
    return super().header() + """

namespace {

#if defined(__GNUC__)
YNN_INTRINSIC void compiler_memory_barrier() {
  __asm__ volatile("" ::: "memory");
}
// Non-volatile so the compiler can schedule it adjacent to the shift while
// blocking slli_epi32(set1_epi32(x), 16) folding into scalar shll + vmovd.
YNN_INTRINSIC __m256i prevent_vec_fold(__m256i v) {
  __asm__("" : "+v"(v));
  return v;
}
#else
YNN_INTRINSIC void compiler_memory_barrier() {}
YNN_INTRINSIC __m256i prevent_vec_fold(__m256i v) { return v; }
#endif

}  // namespace
"""

  def _uses_two_pass(self):
    m_tiles = self.block_shape[0] // self.tile_shape[0]
    n_tiles = self.block_shape[1] // self.tile_shape[1]
    return m_tiles * n_tiles >= 8 and n_tiles >= 2

  def begin_func(self, func_name):
    result = super().begin_func(func_name)
    if self._uses_two_pass():
      # Keep the mask opaque so compilers emit vandps instead of vpblendw,
      # which is restricted to port 5 on Intel Haswell/Skylake.
      result += (
          "\n  __m256 bf16_mask = "
          "_mm256_castsi256_ps(_mm256_set1_epi32(0xffff0000));\n"
          "  YNN_OPTIMIZATION_BARRIER(bf16_mask);\n"
      )
    return result

  def _load_a_half(self, i, k, sub_k):
    bits = self.bits
    mm = self._mm()
    ptr = self.a_ptr(i, k)
    if sub_k == 1:
      raw = f"unaligned_load_broadcast_bf16x2({ptr})"
      val = f"{mm}_and_ps({mm}_castsi{bits}_ps({raw}), bf16_mask)"
      return f"__m{bits} a_{i}_{k + sub_k} = {val};\n"
    raw = f"prevent_vec_fold(unaligned_load_broadcast_bf16x2({ptr}))"
    return (
        f"__m{bits} a_{i}_{k + sub_k} ="
        f" {mm}_castsi{bits}_ps({mm}_slli_epi32({raw}, 16));\n"
    )

  def _load_b_half(self, k, j, sub_k):
    bits = self.bits
    mm = self._mm()
    ptr = self.b_ptr(k, j, f"__m{bits}i")
    raw = f"{self._mm(bits)}_load_si{bits}({ptr})"
    if sub_k == 1:
      val = f"{mm}_and_ps({mm}_castsi{bits}_ps({raw}), bf16_mask)"
    else:
      val = f"{mm}_castsi{bits}_ps({mm}_slli_epi32({raw}, 16))"
    return f"__m{bits} b_{k + sub_k}_{j} = {val};\n"

  def _product_half(self, i, j, k):
    mm = self._mm()
    return (
        f"c_{i}_{j} = {mm}_add_ps(c_{i}_{j}, {mm}_mul_ps(a_{i}_{k},"
        f" b_{k}_{j}));\n"
    )

  def generate_block(self, a_tail=False, b_tail=False):
    if not self._uses_two_pass():
      return super().generate_block(a_tail=a_tail, b_tail=b_tail)
    # Run odd (k+1) then even (k+0) to match dpbf16ps reduction order, using a
    # compiler barrier so compilers reload packed 32-bit inputs instead of
    # spilling unpacked vectors across passes (avoiding 16-bit vpbroadcastw,
    # which is slower on Zen 2 and Haswell/Skylake).
    result = ""
    for k in range(0, self.block_shape[2], self.tile_shape[2]):
      for sub_k in (1, 0):
        kk = k + sub_k
        if sub_k == 0:
          result += "compiler_memory_barrier();\n"
        for j in range(0, self.block_shape[1], self.tile_shape[1]):
          result += self._load_b_half(k, j, sub_k)
        for i in range(0, self.block_shape[0], self.tile_shape[0]):
          result += self._load_a_half(i, k, sub_k)
          for j in range(0, self.block_shape[1], self.tile_shape[1]):
            result += self._product_half(i, j, kk)
    return result

  def product(self, i, j, k):
    return self._product_half(i, j, k + 1) + self._product_half(i, j, k)


class x86_avx2_fma3_bf16_bf16_fp32(x86_avx2_bf16_bf16_fp32):
  def __init__(self, arch="avx2_fma3", bits=256, tile_shape=(1, 8, 2)):
    super().__init__(arch, bits, tile_shape)

  def _product_half(self, i, j, k):
    return (
        f"c_{i}_{j} = {self._mm()}_fmadd_ps(a_{i}_{k}, b_{k}_{j}, c_{i}_{j});\n"
    )


class x86_avx512_bf16_bf16_fp32(x86_bf16_bf16_fp32, x86_avx512):

  def __init__(self, arch="avx512", bits=512, tile_shape=(1, 16, 2)):
    super().__init__(arch, bits, tile_shape)

  def product(self, i, j, k):
    return f"""
c_{i}_{j} = {self._mm()}_fmadd_ps(a_{i}_{k+1}, b_{k+1}_{j}, c_{i}_{j});
c_{i}_{j} = {self._mm()}_fmadd_ps(a_{i}_{k+0}, b_{k+0}_{j}, c_{i}_{j});
"""


class x86_avx512bf16_bf16_bf16_fp32(x86_bf16_bf16_fp32, x86_avx512):
  def __init__(self, arch="avx512bf16", bits=512, tile_shape=(1, 16, 2)):
    super().__init__(arch, bits, tile_shape)

  def header(self):
    return super().header() + f"""

namespace {{

YNN_INTRINSIC __m{self.bits} unaligned_load_broadcast_2xbf16(const std::uint16_t* ptr) {{
    float value;
    memcpy(&value, ptr, sizeof(float));
    return {self._mm()}_set1_ps(value);
}}

}}  // namespace
"""

  def load_a_tile(self, i, k):
    assert self.block_shape[2] % 2 == 0
    a = f"unaligned_load_broadcast_2xbf16({self.a_ptr(i, k)})"
    return f"""\
__m{self.bits}bh a_{i}_{k} = reinterpret_cast<__m{self.bits}bh>({a});
"""

  def load_b_tile(self, k, j):
    return (
        f"__m{self.bits}bh b_{k}_{j} ="
        f" reinterpret_cast<__m{self.bits}bh>({self._mm()}_load_ps({self.b_ptr(k, j)}));\n"
    )

  def product(self, i, j, k):
    return (
        f"c_{i}_{j} = {self._mm()}_dpbf16_ps(c_{i}_{j}, a_{i}_{k},"
        f" b_{k}_{j});\n"
    )


def main():
  generate_dot_kernels(
      x86_avx2_fma3_bf16_bf16_fp32(),
      [
          (1, 32, 2),
          (2, 32, 2),
          (1, 16, 2),
          (2, 16, 2),
          (3, 16, 2),
          (4, 16, 2),
          (5, 16, 2),
          (8, 8, 2),
          (10, 8, 2),
          (12, 8, 2),
      ],
  )

  generate_dot_kernels(
      x86_avx512_bf16_bf16_fp32(),
      [
          (1, 64, 2),
          (2, 64, 2),
          (3, 64, 2),
          (4, 64, 2),
          (1, 32, 2),
          (2, 32, 2),
          (3, 32, 2),
          (4, 32, 2),
          (5, 32, 2),
          (6, 32, 2),
          (8, 32, 2),
          (16, 16, 2),
      ],
  )

  generate_dot_kernels(
      x86_avx512bf16_bf16_bf16_fp32(),
      [
          (1, 64, 2),
          (2, 64, 2),
          (3, 64, 2),
          (4, 64, 2),
          (5, 64, 2),
          (2, 32, 2),
          (3, 32, 2),
          (4, 32, 2),
          (5, 32, 2),
          (6, 32, 2),
          (8, 32, 2),
          (10, 32, 2),
          (12, 32, 2),
          (16, 16, 2),
      ],
  )


if __name__ == "__main__":
  main()
