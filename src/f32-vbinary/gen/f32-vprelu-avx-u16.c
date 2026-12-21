// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-vbinary/vop-avx.c.in
//   Generator: tools/xngen
//
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <immintrin.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/vbinary.h"


void xnn_f32_vprelu_ukernel__avx_u16(
    size_t batch,
    const void* input_a_ptr,
    const void* input_b_ptr,
    void* output_ptr,
    const void* restrict params)
{
  const float* input_a = (const float*) input_a_ptr;
  const float* input_b = (const float*) input_b_ptr;
  float* output = (float*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(float) == 0);
  assert(input_a != NULL);
  assert(input_b != NULL);
  assert(output != NULL);

  static const int32_t mask_table[14] = {-1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0};

  for (; batch >= 16 * sizeof(float); batch -= 16 * sizeof(float)) {
    const __m256 va0 = _mm256_loadu_ps(input_a + 0);
    const __m256 va1 = _mm256_loadu_ps(input_a + 8);
    input_a += 16;

    __m256 vacc0 = _mm256_mul_ps(va0, _mm256_loadu_ps(input_b + 0));
    __m256 vacc1 = _mm256_mul_ps(va1, _mm256_loadu_ps(input_b + 8));
    input_b += 16;

    vacc0 = _mm256_blendv_ps(va0, vacc0, va0);
    vacc1 = _mm256_blendv_ps(va1, vacc1, va1);

    _mm256_storeu_ps(output + 0, vacc0);
    _mm256_storeu_ps(output + 8, vacc1);
    output += 16;
  }
  for (; batch >= 8 * sizeof(float); batch -= 8 * sizeof(float)) {
    const __m256 va = _mm256_loadu_ps(input_a);
    input_a += 8;

    __m256 vacc = _mm256_mul_ps(va, _mm256_loadu_ps(input_b));
    input_b += 8;
    vacc = _mm256_blendv_ps(va, vacc, va);
    _mm256_storeu_ps(output, vacc);
    output += 8;
  }
  if XNN_UNLIKELY(batch != 0) {
    assert(batch >= 1 * sizeof(float));
    assert(batch <= 7 * sizeof(float));
    const __m256i vmask = _mm256_loadu_si256((const __m256i*) ((uintptr_t) &mask_table[7] - batch));

    const __m256 va = _mm256_maskload_ps(input_a, vmask);
    const __m256 vb = _mm256_maskload_ps(input_b, vmask);

    __m256 vacc = _mm256_mul_ps(va, vb);
    vacc = _mm256_blendv_ps(va, vacc, va);

    __m128 vacc_lo = _mm256_castps256_ps128(vacc);
    if (batch & (4 * sizeof(float))) {
      _mm_storeu_ps(output, vacc_lo);
      vacc_lo = _mm256_extractf128_ps(vacc, 1);
      output += 4;
    }
    if (batch & (2 * sizeof(float))) {
      _mm_storel_pi((__m64*) output, vacc_lo);
      vacc_lo = _mm_movehl_ps(vacc_lo, vacc_lo);
      output += 2;
    }
    if (batch & (1 * sizeof(float))) {
      _mm_store_ss(output, vacc_lo);
    }
  }
}
