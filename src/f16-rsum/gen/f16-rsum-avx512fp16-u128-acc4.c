// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-rsum/avx512fp16.c.in
//   Generator: tools/xngen
//
// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <immintrin.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"


void xnn_f16_rsum_ukernel__avx512fp16_u128_acc4(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;
  const struct xnn_f16_scale_params* params = (const struct xnn_f16_scale_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  uint16_t* o = (uint16_t*) output;
  __m512h vacc0 = _mm512_setzero_ph();
  __m512h vacc1 = _mm512_setzero_ph();
  __m512h vacc2 = _mm512_setzero_ph();
  __m512h vacc3 = _mm512_setzero_ph();
  for (; batch >= 128 * sizeof(uint16_t); batch -= 128 * sizeof(uint16_t)) {
    const __m512h vt0 = _mm512_loadu_ph(i);
    const __m512h vt1 = _mm512_loadu_ph(i + 32);
    const __m512h vt2 = _mm512_loadu_ph(i + 64);
    const __m512h vt3 = _mm512_loadu_ph(i + 96);
    i += 128;

    vacc0 = _mm512_add_ph(vacc0, vt0);
    vacc1 = _mm512_add_ph(vacc1, vt1);
    vacc2 = _mm512_add_ph(vacc2, vt2);
    vacc3 = _mm512_add_ph(vacc3, vt3);
  }
  vacc0 = _mm512_add_ph(vacc0, vacc1);
  vacc2 = _mm512_add_ph(vacc2, vacc3);
  vacc0 = _mm512_add_ph(vacc0, vacc2);
  for (; batch >= 32 * sizeof(uint16_t); batch -= 32 * sizeof(uint16_t)) {
    const __m512h vt = _mm512_loadu_ph(i);
    i += 32;

    vacc0 = _mm512_add_ph(vacc0, vt);
  }
  if XNN_UNLIKELY(batch != 0) {
    assert(batch >= 1 * sizeof(uint16_t));
    assert(batch <= 31 * sizeof(uint16_t));

    // Prepare mask for valid elements (depends on batch).
    batch >>= XNN_LOG2_SIZEOF_FLOAT16;
    const __mmask32 vmask = _cvtu32_mask32((uint32_t) ((UINT32_C(1) << batch) - UINT32_C(1)));

    const __m512h vt = _mm512_castsi512_ph(_mm512_maskz_loadu_epi16(vmask, i));

    vacc0 = _mm512_add_ph(vacc0, vt);
  }

  const __m256h vacc256 = _mm256_add_ph(_mm512_castph512_ph256(vacc0), _mm256_castpd_ph(_mm512_extractf64x4_pd(_mm512_castph_pd(vacc0), 1)));
  __m128h vacc = _mm_add_ph(_mm256_castph256_ph128(vacc256), _mm_castps_ph(_mm256_extractf128_ps(_mm256_castph_ps(vacc256), 1)));
  vacc = _mm_add_ph(vacc, _mm_castps_ph(_mm_movehl_ps(_mm_castph_ps(vacc), _mm_castph_ps(vacc))));
  vacc = _mm_add_ph(vacc, _mm_castps_ph(_mm_movehdup_ps(_mm_castph_ps(vacc))));
  vacc = _mm_add_sh(vacc, _mm_castsi128_ph(_mm_srli_epi32(_mm_castph_si128(vacc), 16)));

  const __m128h vscale = _mm_castsi128_ph(_mm_set1_epi16(*(const uint16_t*) &params->scalar.scale));

  vacc = _mm_mul_sh(vacc, vscale);
  vacc = _mm_add_sh(vacc, _mm_castsi128_ph(_mm_set1_epi16(*(const uint16_t*) o)));
  *((uint16_t*) o) = (uint16_t) _mm_extract_epi16(_mm_castph_si128(vacc), 0);
}
