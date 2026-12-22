# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for uint8 x86 dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels
from ynnpack.kernels.dot.generator.x86 import x86_avx512


# In this generator, we tell the base class that we are generating 128-bit
# tiles, but we accumulate in 512-bit vectors.
class x86_avx512vnni_uint8_int8_int32_k16(x86_avx512):
  """Generates tile_k=16 avx512vnni dot kernels."""

  def __init__(self):
    super().__init__(
        "avx512vnni", "uint8_int8_int32", "int32_t", 128, (1, 4, 16)
    )
    self.a_type = "uint8_t"
    self.b_type = "int8_t"
    self.flags += ["dot_flag::consistent_arithmetic"]
    # This kernel already has 2 accumulators per tile.
    self.min_tiles = max(1, self.min_tiles // 4)

  def header(self):
    return super().header() + """

namespace {

YNN_INTRINSIC __m512i _mm512_hadd_epi32(__m512i a, __m512i b) {
    a = _mm512_add_epi32(a, _mm512_shuffle_epi32(a, _MM_PERM_CDAB));
    b = _mm512_add_epi32(b, _mm512_shuffle_epi32(b, _MM_PERM_CDAB));
    return _mm512_permutex2var_epi32(a,
        _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
        b
    );
}

}  // namespace
"""

  def init_c_tile(self, i, j):
    if i % 4 != 0:
      return ""
    result = f"""
__m512i c16_{i+0}_{j+0} = _mm512_setzero_si512();
__m512i c16_{i+1}_{j+0} = _mm512_setzero_si512();
__m512i c16_{i+2}_{j+0} = _mm512_setzero_si512();
__m512i c16_{i+3}_{j+0} = _mm512_setzero_si512();
"""
    return result

  # Here, we process 4 rows of 512-bit accumulators, and turn them into 4 rows
  # of 128-bit outputs.
  def finalize_c_tile(self, i, j):
    if i % 4 != 0:
      return ""
    return f"""
c16_{i+0}_{j} = _mm512_hadd_epi32(c16_{i+0}_{j}, c16_{i+1}_{j});
c16_{i+2}_{j} = _mm512_hadd_epi32(c16_{i+2}_{j}, c16_{i+3}_{j});
c16_{i+0}_{j} = _mm512_hadd_epi32(c16_{i+0}_{j}, c16_{i+2}_{j});
__m128i c_{i+0}_{j} = _mm512_extracti32x4_epi32(c16_{i}_{j}, 0);
__m128i c_{i+1}_{j} = _mm512_extracti32x4_epi32(c16_{i}_{j}, 1);
__m128i c_{i+2}_{j} = _mm512_extracti32x4_epi32(c16_{i}_{j}, 2);
__m128i c_{i+3}_{j} = _mm512_extracti32x4_epi32(c16_{i}_{j}, 3);
"""

  def load_a_tile(self, i, k):
    a_x16 = f"_mm_loadu_si128({self.a_ptr(i, k, '__m128i')})"
    return f"__m512i a_{i}_{k} = _mm512_broadcast_i32x4({a_x16});\n"

  def load_b_tile(self, k, j):
    b_ptr = self.b_ptr(k, j, "__m512i")
    return f"__m512i b_{k}_{j} = _mm512_load_si512({b_ptr});\n"

  def product(self, i, j, k):
    c_ij = f"c16_{i}_{j}"
    return f"{c_ij} = _mm512_dpbusd_epi32({c_ij}, a_{i}_{k}, b_{k}_{j});\n"


def main():
  generate_dot_kernels(
      x86_avx512vnni_uint8_int8_int32_k16(),
      [
          (4, 8, 16),
          (8, 8, 16),
          (4, 4, 16),
          (8, 4, 16),
      ],
  )


if __name__ == "__main__":
  main()
