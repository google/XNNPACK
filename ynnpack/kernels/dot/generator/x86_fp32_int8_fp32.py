# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Specializations for fp32 x int8 -> fp32 x86 dot kernel generators."""

# pylint: disable=missing-class-docstring
# pylint: disable=invalid-name

from ynnpack.kernels.dot.generator.dot_base import generate_dot_kernels
from ynnpack.kernels.dot.generator.x86 import x86
from ynnpack.kernels.dot.generator.x86 import x86_avx
from ynnpack.kernels.dot.generator.x86 import x86_avx512


class x86_fp32_int8_fp32(x86):

  def __init__(self, arch, bits, tile_shape):
    super().__init__(arch, "fp32_int8_fp32", "float", bits, tile_shape)
    self.a_type = "float"
    self.b_type = "int8_t"
    self.flags += ["dot_flag::consistent_arithmetic"]
    self.flags += ["dot_flag::unaligned_b"]

  def b_alignment_bytes(self):
    return 1

  def load_a_tile(self, i, k):
    a_ptr = self.a_ptr(i, k)
    return f"__m{self.bits} a_{i}_{k} = {self._mm()}_set1_ps(*{a_ptr});\n"

  def product(self, i, j, k):
    c_ij = f"c_{i}_{j}"
    return f"{c_ij} = {self._mm()}_fmadd_ps(a_{i}_{k}, b_{k}_{j}, {c_ij});\n"


class x86_avx2_fma3_fp32_int8_fp32(x86_fp32_int8_fp32, x86_avx):

  def __init__(self):
    super().__init__(arch="avx2_fma3", bits=256, tile_shape=(1, 8, 1))

  def load_b_tile(self, k, j):
    ptr = self.b_ptr(k, j, "__m128i")
    return (
        f"__m128i b_raw_{k}_{j} = _mm_loadl_epi64({ptr});\n"
        f"__m256 b_{k}_{j} ="
        f" _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b_raw_{k}_{j}));\n"
    )

  def load_b_tile_tail(self, k, j):
    ptr = self.b_ptr(k, j)
    size = f"min(sizeof(b_raw_{k}_{j}), sub_sat(N, {j}) * sizeof(int8_t))"
    return f"""\
int8_t b_raw_{k}_{j}[8] = {{0}};
std::memcpy(b_raw_{k}_{j}, {ptr}, {size});
__m256 b_{k}_{j} = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b_raw_{k}_{j}))));
"""


class x86_avx512_fp32_int8_fp32(x86_fp32_int8_fp32, x86_avx512):

  def __init__(self):
    super().__init__(arch="avx512", bits=512, tile_shape=(1, 16, 1))

  def load_b_tile(self, k, j):
    ptr = self.b_ptr(k, j, "__m128i")
    return (
        f"__m128i b_raw_{k}_{j} = _mm_loadu_si128({ptr});\n"
        f"__m512 b_{k}_{j} ="
        f" _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b_raw_{k}_{j}));\n"
    )

  def load_b_tile_tail(self, k, j):
    ptr = self.b_ptr(k, j)
    mask = f"(uint32_t)((1 << min(16, sub_sat(N, {j}))) - 1)"
    mask = f"_cvtu32_mask16({mask})"
    return f"""\
__m128i b_raw_{k}_{j} = _mm_maskz_loadu_epi8({mask}, {ptr});
__m512 b_{k}_{j} = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b_raw_{k}_{j}));
"""


generate_dot_kernels(
    x86_avx2_fma3_fp32_int8_fp32(),
    [
        (1, 32, 1),
        (2, 32, 1),
        (1, 16, 1),
        (2, 16, 1),
        (3, 16, 1),
        (4, 16, 1),
        (5, 16, 1),
        (8, 8, 1),
    ],
)

generate_dot_kernels(
    x86_avx512_fp32_int8_fp32(),
    [
        (1, 64, 1),
        (2, 64, 1),
        (3, 64, 1),
        (4, 64, 1),
        (5, 64, 1),
        (1, 32, 1),
        (2, 32, 1),
        (3, 32, 1),
        (4, 32, 1),
        (5, 32, 1),
        (6, 32, 1),
        (8, 32, 1),
        (10, 32, 1),
        (12, 32, 1),
        (16, 16, 1),
    ],
)
