// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/avx512f.c.in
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

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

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


void xnn_bf16_f32acc_rsum2_ukernel__avx512f_u16(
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
  const size_t chunk_bytes = 8192;
  while (batch >= 16 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (16 * sizeof(uint16_t));
    batch -= chunk;

    __m512 vacc0 = _mm512_setzero_ps();
    for (; chunk != 0; chunk -= 16 * sizeof(uint16_t)) {
      const __m512i vu0 = _mm512_cvtepu16_epi32(
          _mm256_loadu_si256((const __m256i*) (i + 0)));
      i += 16;

      const __m512 vf0 = _mm512_castsi512_ps(_mm512_slli_epi32(vu0, 16));
      vacc0 = _mm512_fmadd_ps(vf0, vf0, vacc0);
    }
    total += (double) reduce_add_f32x16(vacc0);
  }

  if XNN_UNLIKELY(batch != 0) {
    assert(batch >= 1 * sizeof(uint16_t));
    assert(batch <= 15 * sizeof(uint16_t));
    float tail_acc = 0.0f;
    do {
      const float x = uint32_as_float((uint32_t) (*i++) << 16);
      tail_acc += x * x;
      batch -= sizeof(uint16_t);
    } while (batch != 0);
    total += (double) tail_acc;
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__avx512f_u32_acc2(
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
    __m512 vacc1 = _mm512_setzero_ps();
    for (; chunk != 0; chunk -= 32 * sizeof(uint16_t)) {
      const __m512i vu0 = _mm512_cvtepu16_epi32(
          _mm256_loadu_si256((const __m256i*) (i + 0)));
      const __m512i vu1 = _mm512_cvtepu16_epi32(
          _mm256_loadu_si256((const __m256i*) (i + 16)));
      i += 32;

      const __m512 vf0 = _mm512_castsi512_ps(_mm512_slli_epi32(vu0, 16));
      vacc0 = _mm512_fmadd_ps(vf0, vf0, vacc0);
      const __m512 vf1 = _mm512_castsi512_ps(_mm512_slli_epi32(vu1, 16));
      vacc1 = _mm512_fmadd_ps(vf1, vf1, vacc1);
    }
    vacc0 = _mm512_add_ps(vacc0, vacc1);
    total += (double) reduce_add_f32x16(vacc0);
  }

  if (batch >= 16 * sizeof(uint16_t)) {
    __m512 vacc = _mm512_setzero_ps();
    if (batch >= 16 * sizeof(uint16_t)) {
      const __m512i vu =
          _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) i));
      i += 16;
      batch -= 16 * sizeof(uint16_t);
      const __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(vu, 16));
      vacc = _mm512_fmadd_ps(vf, vf, vacc);
    }
    total += (double) reduce_add_f32x16(vacc);
  }
  if XNN_UNLIKELY(batch != 0) {
    assert(batch >= 1 * sizeof(uint16_t));
    assert(batch <= 15 * sizeof(uint16_t));
    float tail_acc = 0.0f;
    do {
      const float x = uint32_as_float((uint32_t) (*i++) << 16);
      tail_acc += x * x;
      batch -= sizeof(uint16_t);
    } while (batch != 0);
    total += (double) tail_acc;
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__avx512f_u64_acc4(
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
    __m512 vacc2 = _mm512_setzero_ps();
    __m512 vacc3 = _mm512_setzero_ps();
    for (; chunk != 0; chunk -= 64 * sizeof(uint16_t)) {
      const __m512i vu0 = _mm512_cvtepu16_epi32(
          _mm256_loadu_si256((const __m256i*) (i + 0)));
      const __m512i vu1 = _mm512_cvtepu16_epi32(
          _mm256_loadu_si256((const __m256i*) (i + 16)));
      const __m512i vu2 = _mm512_cvtepu16_epi32(
          _mm256_loadu_si256((const __m256i*) (i + 32)));
      const __m512i vu3 = _mm512_cvtepu16_epi32(
          _mm256_loadu_si256((const __m256i*) (i + 48)));
      i += 64;

      const __m512 vf0 = _mm512_castsi512_ps(_mm512_slli_epi32(vu0, 16));
      vacc0 = _mm512_fmadd_ps(vf0, vf0, vacc0);
      const __m512 vf1 = _mm512_castsi512_ps(_mm512_slli_epi32(vu1, 16));
      vacc1 = _mm512_fmadd_ps(vf1, vf1, vacc1);
      const __m512 vf2 = _mm512_castsi512_ps(_mm512_slli_epi32(vu2, 16));
      vacc2 = _mm512_fmadd_ps(vf2, vf2, vacc2);
      const __m512 vf3 = _mm512_castsi512_ps(_mm512_slli_epi32(vu3, 16));
      vacc3 = _mm512_fmadd_ps(vf3, vf3, vacc3);
    }
    vacc0 = _mm512_add_ps(vacc0, vacc2);
    vacc1 = _mm512_add_ps(vacc1, vacc3);
    vacc0 = _mm512_add_ps(vacc0, vacc1);
    total += (double) reduce_add_f32x16(vacc0);
  }

  if (batch >= 16 * sizeof(uint16_t)) {
    __m512 vacc = _mm512_setzero_ps();
    if (batch >= 16 * sizeof(uint16_t)) {
      const __m512i vu =
          _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) i));
      i += 16;
      batch -= 16 * sizeof(uint16_t);
      const __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(vu, 16));
      vacc = _mm512_fmadd_ps(vf, vf, vacc);
    }
    if (batch >= 16 * sizeof(uint16_t)) {
      const __m512i vu =
          _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) i));
      i += 16;
      batch -= 16 * sizeof(uint16_t);
      const __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(vu, 16));
      vacc = _mm512_fmadd_ps(vf, vf, vacc);
    }
    if (batch >= 16 * sizeof(uint16_t)) {
      const __m512i vu =
          _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) i));
      i += 16;
      batch -= 16 * sizeof(uint16_t);
      const __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(vu, 16));
      vacc = _mm512_fmadd_ps(vf, vf, vacc);
    }
    total += (double) reduce_add_f32x16(vacc);
  }
  if XNN_UNLIKELY(batch != 0) {
    assert(batch >= 1 * sizeof(uint16_t));
    assert(batch <= 15 * sizeof(uint16_t));
    float tail_acc = 0.0f;
    do {
      const float x = uint32_as_float((uint32_t) (*i++) << 16);
      tail_acc += x * x;
      batch -= sizeof(uint16_t);
    } while (batch != 0);
    total += (double) tail_acc;
  }

  *output += (float) (total * (double) params->scalar.scale);
}
