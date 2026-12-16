// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-vsqrt/f16c-rsqrt.c.in
//   Generator: tools/xngen
//
// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include <immintrin.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/vunary.h"


// In the following, instead of computing `sqrt(x)` on the converted `float`
// values, we compute `x * rsqrt(x)` where `rsqrt(x)` is the 12-bit
// approximation of the reciprocal square root.
//
// Since the result will be converted back to an `f16` value with a 10-bit
// mantissa, the 12-bit `rsqrt` approximation is more than sufficiently
// accurate.

void xnn_f16_vsqrt_ukernel__f16c_rsqrt_u16(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* restrict params) XNN_OOB_READS
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  uint16_t* o = (uint16_t*) output;
  const __m256 vzero = _mm256_setzero_ps();
  const __m256 vinf = _mm256_set1_ps(INFINITY);
  for (; batch >= 16 * sizeof(uint16_t); batch -= 16 * sizeof(uint16_t)) {
    __m256 vacc0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) i));
    __m256 vacc1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (i + 8)));
    i += 16;

    const __m256 vt0_0 = _mm256_rsqrt_ps(vacc0);
    const __m256 vinf_mask_0 = _mm256_cmp_ps(vacc0, vinf, _CMP_EQ_OQ);
    const __m256 vzero_mask_0 = _mm256_cmp_ps(vacc0, vzero, _CMP_NEQ_OQ);
    const __m256 vt0_1 = _mm256_rsqrt_ps(vacc1);
    const __m256 vinf_mask_1 = _mm256_cmp_ps(vacc1, vinf, _CMP_EQ_OQ);
    const __m256 vzero_mask_1 = _mm256_cmp_ps(vacc1, vzero, _CMP_NEQ_OQ);
    const __m256 vt1_0 = _mm256_and_ps(vt0_0, vzero_mask_0);
    const __m256 vt1_1 = _mm256_and_ps(vt0_1, vzero_mask_1);
    vacc0 = _mm256_mul_ps(vacc0, vt1_0);
    vacc1 = _mm256_mul_ps(vacc1, vt1_1);
    vacc0 = _mm256_blendv_ps(vacc0, vinf, vinf_mask_0);
    vacc1 = _mm256_blendv_ps(vacc1, vinf, vinf_mask_1);

    _mm_storeu_si128((__m128i*) o, _mm256_cvtps_ph(vacc0, _MM_FROUND_TO_NEAREST_INT));
    _mm_storeu_si128((__m128i*) (o + 8), _mm256_cvtps_ph(vacc1, _MM_FROUND_TO_NEAREST_INT));
    o += 16;
  }
  for (; batch >= 8 * sizeof(uint16_t); batch -= 8 * sizeof(uint16_t)) {
    __m256 vacc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) i));
    i += 8;
    const __m256 vt0 = _mm256_rsqrt_ps(vacc);
    const __m256 vinf_mask = _mm256_cmp_ps(vacc, vinf, _CMP_EQ_OQ);
    const __m256 vzero_mask = _mm256_cmp_ps(vacc, vzero, _CMP_NEQ_OQ);
    const __m256 vt1 = _mm256_and_ps(vt0, vzero_mask);
    vacc = _mm256_mul_ps(vacc, vt1);
    vacc = _mm256_blendv_ps(vacc, vinf, vinf_mask);
    _mm_storeu_si128((__m128i*) o, _mm256_cvtps_ph(vacc, _MM_FROUND_TO_NEAREST_INT));
    o += 8;
  }
  if XNN_UNLIKELY(batch != 0) {
    __m256 vacc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) i));
    const __m256 vt0 = _mm256_rsqrt_ps(vacc);
    const __m256 vinf_mask = _mm256_cmp_ps(vacc, vinf, _CMP_EQ_OQ);
    const __m256 vzero_mask = _mm256_cmp_ps(vacc, vzero, _CMP_NEQ_OQ);
    const __m256 vt1 = _mm256_and_ps(vt0, vzero_mask);
    vacc = _mm256_mul_ps(vacc, vt1);
    vacc = _mm256_blendv_ps(vacc, vinf, vinf_mask);
    __m128i vh = _mm256_cvtps_ph(vacc, _MM_FROUND_TO_NEAREST_INT);
    if (batch & (4 * sizeof(uint16_t))) {
      _mm_storel_epi64((__m128i*) o, vh);
      o += 4;
      vh = _mm_unpackhi_epi64(vh, vh);
    }
    if (batch & (2 * sizeof(uint16_t))) {
      _mm_storeu_si32(o, vh);
      o += 2;
      vh = _mm_srli_epi64(vh, 32);
    }
    if (batch & (1 * sizeof(uint16_t))) {
      *o = (uint16_t) _mm_extract_epi16(vh, 0);
    }
  }
}
