# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for bf16 x86 dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels
from ynnpack.kernels.dot.generator.dot_base import indent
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

  def product(self, i, j, k):
    add = f"{self._mm()}_add_ps"
    mul = f"{self._mm()}_mul_ps"
    # This "backwards" reduction order (1 first, then 0) is used to match the
    # behavior of dpbf16ps, which is documented to do the reduction in this
    # order, enabling all of these kernels to be numerically consistent.
    return f"""
c_{i}_{j} = {add}(c_{i}_{j}, {mul}(a_{i}_{k+1}, b_{k+1}_{j}));
c_{i}_{j} = {add}(c_{i}_{j}, {mul}(a_{i}_{k+0}, b_{k+0}_{j}));
"""


class x86_avx2_fma3_bf16_bf16_fp32(x86_avx2_bf16_bf16_fp32):
  def __init__(self, arch="avx2_fma3", bits=256, tile_shape=(1, 8, 2)):
    super().__init__(arch, bits, tile_shape)

  def product(self, i, j, k):
    return f"""
c_{i}_{j} = {self._mm()}_fmadd_ps(a_{i}_{k+1}, b_{k+1}_{j}, c_{i}_{j});
c_{i}_{j} = {self._mm()}_fmadd_ps(a_{i}_{k+0}, b_{k+0}_{j}, c_{i}_{j});
"""


class x86_avx512_bf16_bf16_fp32(x86_bf16_bf16_fp32, x86_avx512):

  def __init__(self, arch="avx512", bits=512, tile_shape=(1, 16, 2)):
    super().__init__(arch, bits, tile_shape)

  def product(self, i, j, k):
    return f"""
c_{i}_{j} = {self._mm()}_fmadd_ps(a_{i}_{k+1}, b_{k+1}_{j}, c_{i}_{j});
c_{i}_{j} = {self._mm()}_fmadd_ps(a_{i}_{k+0}, b_{k+0}_{j}, c_{i}_{j});
"""

  def _stage_a(self):
    block_m, _, _ = self.block_shape
    result = f"alignas(64) float a_buf[{block_m}][16];\n"
    for i in range(block_m):
      a_ptr = self.a_ptr(i, 0, "__m256i")
      result += (
          f"_mm512_store_ps(a_buf[{i}],"
          " _mm512_castsi512_ps(_mm512_slli_epi32("
          f"_mm512_cvtepu16_epi32(_mm256_loadu_si256({a_ptr})), 16)));\n"
      )
    return result + "YNN_FORCE_REALIZATION(a_buf);\n"

  def _staged_fmadds(self, buffer, b, k):
    block_m, block_n, _ = self.block_shape
    result = ""
    for i in range(block_m):
      for j in range(0, block_n, 16):
        result += (
            f"c_{i}_{j} = _mm512_fmadd_ps(_mm512_set1_ps({buffer}[{i}][{k}]),"
            f" {b}_{j}, c_{i}_{j});\n"
        )
    return result

  def _staged_pair(self):
    _, block_n, _ = self.block_shape
    result = ""
    for j in range(0, block_n, 16):
      b_ptr = self.b_ptr("s", j, "__m512i")
      result += (
          f"const __m512i b_raw_{j} = _mm512_load_si512({b_ptr});\n"
          f"const __m512 b_hi_{j} ="
          f" _mm512_castsi512_ps(_mm512_and_si512(b_raw_{j}, b_mask));\n"
          f"const __m512 b_lo_{j} ="
          f" _mm512_castsi512_ps(_mm512_slli_epi32(b_raw_{j}, 16));\n"
      )
    # Match dpbf16ps reduction order: odd before even.
    return (
        result
        + self._staged_fmadds("a_buf", "b_hi", "s + 1")
        + self._staged_fmadds("a_buf", "b_lo", "s")
    )

  def _advance_staged_k(self, step):
    return (
        f"k1 -= {step};\n"
        f"B_k1_0 = offset_bytes(B_k1_0, {step} * B_stride_k1);\n"
        f"A_k1 = offset_bytes(A_k1, {step} * sizeof(bfloat16));\n"
    )

  def loop_k1(self):
    block_m, block_n, _ = self.block_shape
    if self.handle_tail or block_n not in (32, 64) or block_m < 4:
      return super().loop_k1()

    # Unrolling can keep too many A broadcasts live across pairs.
    block = (
        self._stage_a()
        + "const __m512i b_mask = _mm512_set1_epi32(0xffff0000);\n"
        "#if defined(__clang__)\n"
        "#pragma clang loop unroll(disable)\n"
        "#endif\n"
        "for (std::size_t s = 0; s < 16; s += 2) {\n"
        + indent(self._staged_pair(), "  ")
        + "\n}\n"
        + self._advance_staged_k(16)
    )
    tail = self.generate_block() + self._advance_staged_k(2)
    return (
        "const void* B_k1_0 = B_k2_0;\n"
        "const void* A_k1 = A_k2;\n"
        "std::ptrdiff_t k1 = K1;\n"
        "while (k1 >= 16) {\n"
        + indent(block, "  ")
        + "\n}\nwhile (k1 > 0) {\n"
        + indent(tail, "  ")
        + "\n}\n"
    )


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
