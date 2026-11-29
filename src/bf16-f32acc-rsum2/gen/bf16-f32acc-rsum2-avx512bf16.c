// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/avx512bf16.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

static XNN_INLINE __m512bh cast_si512_to_bh(__m512i v) {
  __m512bh result;
  memcpy(&result, &v, sizeof(result));
  return result;
}

static XNN_INLINE float reduce_add_f32x16(__m512 v) {
  const __m256 v256 = _mm256_add_ps(
      _mm512_castps512_ps256(v),
      _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1)));
  __m128 v128 = _mm_add_ps(_mm256_castps256_ps128(v256),
                           _mm256_extractf128_ps(v256, 1));
  v128 = _mm_add_ps(v128, _mm_movehl_ps(v128, v128));
  v128 = _mm_add_ss(v128, _mm_movehdup_ps(v128));
  return _mm_cvtss_f32(v128);
}


void xnn_bf16_f32acc_rsum2_ukernel__avx512bf16_u32(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  double total = 0.0;
  const size_t chunk_bytes = 16384;
  while (batch >= 32 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (32 * sizeof(uint16_t));
    batch -= chunk;

    __m512 vacc0 = _mm512_setzero_ps();
    for (; chunk != 0; chunk -= 32 * sizeof(uint16_t)) {
      const __m512bh vb0 =
          cast_si512_to_bh(_mm512_loadu_si512(i + 0));
      i += 32;

      vacc0 = _mm512_dpbf16_ps(vacc0, vb0, vb0);
    }
    total += (double) reduce_add_f32x16(vacc0);
  }

  if (batch != 0) {
    __m512 vacc = _mm512_setzero_ps();
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 31 * sizeof(uint16_t));
      const size_t n = batch >> 1;
      const __mmask32 vmask =
          _cvtu32_mask32((uint32_t) ((UINT32_C(1) << n) - UINT32_C(1)));
      const __m512bh vb =
          cast_si512_to_bh(_mm512_maskz_loadu_epi16(vmask, i));
      vacc = _mm512_dpbf16_ps(vacc, vb, vb);
    }
    total += (double) reduce_add_f32x16(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__avx512bf16_u64_acc2(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  double total = 0.0;
  const size_t chunk_bytes = 32768;
  while (batch >= 64 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (64 * sizeof(uint16_t));
    batch -= chunk;

    __m512 vacc0 = _mm512_setzero_ps();
    __m512 vacc1 = _mm512_setzero_ps();
    for (; chunk != 0; chunk -= 64 * sizeof(uint16_t)) {
      const __m512bh vb0 =
          cast_si512_to_bh(_mm512_loadu_si512(i + 0));
      const __m512bh vb1 =
          cast_si512_to_bh(_mm512_loadu_si512(i + 32));
      i += 64;

      vacc0 = _mm512_dpbf16_ps(vacc0, vb0, vb0);
      vacc1 = _mm512_dpbf16_ps(vacc1, vb1, vb1);
    }
    vacc0 = _mm512_add_ps(vacc0, vacc1);
    total += (double) reduce_add_f32x16(vacc0);
  }

  if (batch != 0) {
    __m512 vacc = _mm512_setzero_ps();
    if (batch >= 32 * sizeof(uint16_t)) {
      const __m512bh vb = cast_si512_to_bh(_mm512_loadu_si512(i));
      i += 32;
      batch -= 32 * sizeof(uint16_t);
      vacc = _mm512_dpbf16_ps(vacc, vb, vb);
    }
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 31 * sizeof(uint16_t));
      const size_t n = batch >> 1;
      const __mmask32 vmask =
          _cvtu32_mask32((uint32_t) ((UINT32_C(1) << n) - UINT32_C(1)));
      const __m512bh vb =
          cast_si512_to_bh(_mm512_maskz_loadu_epi16(vmask, i));
      vacc = _mm512_dpbf16_ps(vacc, vb, vb);
    }
    total += (double) reduce_add_f32x16(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__avx512bf16_u128_acc4(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  double total = 0.0;
  const size_t chunk_bytes = 65536;
  while (batch >= 128 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (128 * sizeof(uint16_t));
    batch -= chunk;

    __m512 vacc0 = _mm512_setzero_ps();
    __m512 vacc1 = _mm512_setzero_ps();
    __m512 vacc2 = _mm512_setzero_ps();
    __m512 vacc3 = _mm512_setzero_ps();
    for (; chunk != 0; chunk -= 128 * sizeof(uint16_t)) {
      const __m512bh vb0 =
          cast_si512_to_bh(_mm512_loadu_si512(i + 0));
      const __m512bh vb1 =
          cast_si512_to_bh(_mm512_loadu_si512(i + 32));
      const __m512bh vb2 =
          cast_si512_to_bh(_mm512_loadu_si512(i + 64));
      const __m512bh vb3 =
          cast_si512_to_bh(_mm512_loadu_si512(i + 96));
      i += 128;

      vacc0 = _mm512_dpbf16_ps(vacc0, vb0, vb0);
      vacc1 = _mm512_dpbf16_ps(vacc1, vb1, vb1);
      vacc2 = _mm512_dpbf16_ps(vacc2, vb2, vb2);
      vacc3 = _mm512_dpbf16_ps(vacc3, vb3, vb3);
    }
    vacc0 = _mm512_add_ps(vacc0, vacc2);
    vacc1 = _mm512_add_ps(vacc1, vacc3);
    vacc0 = _mm512_add_ps(vacc0, vacc1);
    total += (double) reduce_add_f32x16(vacc0);
  }

  if (batch != 0) {
    __m512 vacc = _mm512_setzero_ps();
    if (batch >= 32 * sizeof(uint16_t)) {
      const __m512bh vb = cast_si512_to_bh(_mm512_loadu_si512(i));
      i += 32;
      batch -= 32 * sizeof(uint16_t);
      vacc = _mm512_dpbf16_ps(vacc, vb, vb);
    }
    if (batch >= 32 * sizeof(uint16_t)) {
      const __m512bh vb = cast_si512_to_bh(_mm512_loadu_si512(i));
      i += 32;
      batch -= 32 * sizeof(uint16_t);
      vacc = _mm512_dpbf16_ps(vacc, vb, vb);
    }
    if (batch >= 32 * sizeof(uint16_t)) {
      const __m512bh vb = cast_si512_to_bh(_mm512_loadu_si512(i));
      i += 32;
      batch -= 32 * sizeof(uint16_t);
      vacc = _mm512_dpbf16_ps(vacc, vb, vb);
    }
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 31 * sizeof(uint16_t));
      const size_t n = batch >> 1;
      const __mmask32 vmask =
          _cvtu32_mask32((uint32_t) ((UINT32_C(1) << n) - UINT32_C(1)));
      const __m512bh vb =
          cast_si512_to_bh(_mm512_maskz_loadu_epi16(vmask, i));
      vacc = _mm512_dpbf16_ps(vacc, vb, vb);
    }
    total += (double) reduce_add_f32x16(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}
