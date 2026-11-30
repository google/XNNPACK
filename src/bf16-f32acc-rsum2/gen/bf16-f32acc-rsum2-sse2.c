// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/sse2.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <emmintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

static XNN_INLINE float reduce_add_f32x4(__m128 v) {
  v = _mm_add_ps(v, _mm_movehl_ps(v, v));
  v = _mm_add_ss(v, _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 1, 1, 1)));
  return _mm_cvtss_f32(v);
}


void xnn_bf16_f32acc_rsum2_ukernel__sse2_u8(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  const __m128i vzero = _mm_setzero_si128();
  double total = 0.0;
  const size_t chunk_bytes = 4096;
  while (batch >= 8 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (8 * sizeof(uint16_t));
    batch -= chunk;

    __m128 vacc0 = _mm_setzero_ps();
    for (; chunk != 0; chunk -= 8 * sizeof(uint16_t)) {
      const __m128i vb0 = _mm_loadu_si128((const __m128i*) (i + 0));
      i += 8;

      const __m128 vlo0 = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb0));
      const __m128 vhi0 = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb0));
      vacc0 = _mm_add_ps(vacc0, _mm_mul_ps(vlo0, vlo0));
      vacc0 = _mm_add_ps(vacc0, _mm_mul_ps(vhi0, vhi0));
    }
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    __m128 vacc = _mm_setzero_ps();
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const __m128i vb = _mm_loadu_si128((const __m128i*) tail);
      const __m128 vlo = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb));
      const __m128 vhi = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vlo, vlo));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vhi, vhi));
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__sse2_u16_acc2(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  const __m128i vzero = _mm_setzero_si128();
  double total = 0.0;
  const size_t chunk_bytes = 8192;
  while (batch >= 16 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (16 * sizeof(uint16_t));
    batch -= chunk;

    __m128 vacc0 = _mm_setzero_ps();
    __m128 vacc1 = _mm_setzero_ps();
    for (; chunk != 0; chunk -= 16 * sizeof(uint16_t)) {
      const __m128i vb0 = _mm_loadu_si128((const __m128i*) (i + 0));
      const __m128i vb1 = _mm_loadu_si128((const __m128i*) (i + 8));
      i += 16;

      const __m128 vlo0 = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb0));
      const __m128 vhi0 = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb0));
      vacc0 = _mm_add_ps(vacc0, _mm_mul_ps(vlo0, vlo0));
      vacc0 = _mm_add_ps(vacc0, _mm_mul_ps(vhi0, vhi0));
      const __m128 vlo1 = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb1));
      const __m128 vhi1 = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb1));
      vacc1 = _mm_add_ps(vacc1, _mm_mul_ps(vlo1, vlo1));
      vacc1 = _mm_add_ps(vacc1, _mm_mul_ps(vhi1, vhi1));
    }
    vacc0 = _mm_add_ps(vacc0, vacc1);
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    __m128 vacc = _mm_setzero_ps();
    if (batch >= 8 * sizeof(uint16_t)) {
      const __m128i vb = _mm_loadu_si128((const __m128i*) i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const __m128 vlo = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb));
      const __m128 vhi = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vlo, vlo));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vhi, vhi));
    }
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const __m128i vb = _mm_loadu_si128((const __m128i*) tail);
      const __m128 vlo = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb));
      const __m128 vhi = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vlo, vlo));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vhi, vhi));
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__sse2_u32_acc4(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  const __m128i vzero = _mm_setzero_si128();
  double total = 0.0;
  const size_t chunk_bytes = 16384;
  while (batch >= 32 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (32 * sizeof(uint16_t));
    batch -= chunk;

    __m128 vacc0 = _mm_setzero_ps();
    __m128 vacc1 = _mm_setzero_ps();
    __m128 vacc2 = _mm_setzero_ps();
    __m128 vacc3 = _mm_setzero_ps();
    for (; chunk != 0; chunk -= 32 * sizeof(uint16_t)) {
      const __m128i vb0 = _mm_loadu_si128((const __m128i*) (i + 0));
      const __m128i vb1 = _mm_loadu_si128((const __m128i*) (i + 8));
      const __m128i vb2 = _mm_loadu_si128((const __m128i*) (i + 16));
      const __m128i vb3 = _mm_loadu_si128((const __m128i*) (i + 24));
      i += 32;

      const __m128 vlo0 = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb0));
      const __m128 vhi0 = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb0));
      vacc0 = _mm_add_ps(vacc0, _mm_mul_ps(vlo0, vlo0));
      vacc0 = _mm_add_ps(vacc0, _mm_mul_ps(vhi0, vhi0));
      const __m128 vlo1 = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb1));
      const __m128 vhi1 = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb1));
      vacc1 = _mm_add_ps(vacc1, _mm_mul_ps(vlo1, vlo1));
      vacc1 = _mm_add_ps(vacc1, _mm_mul_ps(vhi1, vhi1));
      const __m128 vlo2 = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb2));
      const __m128 vhi2 = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb2));
      vacc2 = _mm_add_ps(vacc2, _mm_mul_ps(vlo2, vlo2));
      vacc2 = _mm_add_ps(vacc2, _mm_mul_ps(vhi2, vhi2));
      const __m128 vlo3 = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb3));
      const __m128 vhi3 = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb3));
      vacc3 = _mm_add_ps(vacc3, _mm_mul_ps(vlo3, vlo3));
      vacc3 = _mm_add_ps(vacc3, _mm_mul_ps(vhi3, vhi3));
    }
    vacc0 = _mm_add_ps(vacc0, vacc2);
    vacc1 = _mm_add_ps(vacc1, vacc3);
    vacc0 = _mm_add_ps(vacc0, vacc1);
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    __m128 vacc = _mm_setzero_ps();
    if (batch >= 8 * sizeof(uint16_t)) {
      const __m128i vb = _mm_loadu_si128((const __m128i*) i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const __m128 vlo = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb));
      const __m128 vhi = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vlo, vlo));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vhi, vhi));
    }
    if (batch >= 8 * sizeof(uint16_t)) {
      const __m128i vb = _mm_loadu_si128((const __m128i*) i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const __m128 vlo = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb));
      const __m128 vhi = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vlo, vlo));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vhi, vhi));
    }
    if (batch >= 8 * sizeof(uint16_t)) {
      const __m128i vb = _mm_loadu_si128((const __m128i*) i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const __m128 vlo = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb));
      const __m128 vhi = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vlo, vlo));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vhi, vhi));
    }
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const __m128i vb = _mm_loadu_si128((const __m128i*) tail);
      const __m128 vlo = _mm_castsi128_ps(_mm_unpacklo_epi16(vzero, vb));
      const __m128 vhi = _mm_castsi128_ps(_mm_unpackhi_epi16(vzero, vb));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vlo, vlo));
      vacc = _mm_add_ps(vacc, _mm_mul_ps(vhi, vhi));
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}
