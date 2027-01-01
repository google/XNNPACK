// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-igemm/c2-avx10_2-broadcast.c.in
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
#include "src/xnnpack/igemm.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"


void xnn_f16_igemm_minmax_ukernel_1x64c2__avx10_2_broadcast_acc2(
    size_t mr,
    size_t nc,
    size_t kc,
    size_t ks,
    const void** restrict a_ptr,
    const void* restrict w_ptr,
    void* restrict c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    size_t a_offset,
    const void* zero_ptr,
    const void* restrict params_ptr)
{
  assert(mr != 0);
  assert(mr <= 1);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(uint16_t) == 0);
  assert(ks != 0);
  assert(ks % (1 * sizeof(void*)) == 0);
  assert(a_offset % sizeof(xnn_float16) == 0);
  assert(a_ptr != NULL);
  assert(w_ptr != NULL);
  assert(c_ptr != NULL);

  const xnn_float16** a = (const xnn_float16**) a_ptr;
  const uint16_t* w = (const uint16_t*) w_ptr;
  uint16_t* c0 = (uint16_t*) c_ptr;
  const uint16_t* zero = (const uint16_t*) zero_ptr;
  const struct xnn_f16_minmax_params* params =
      (const struct xnn_f16_minmax_params*) params_ptr;
  (void) mr;
  (void) cm_stride;

  do {
    __m512 vacc0x0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (w + 0)));
    __m512 vacc0x1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (w + 16)));
    __m512 vacc0x2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (w + 32)));
    __m512 vacc0x3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (w + 48)));
    __m512 vacc1x0 = _mm512_setzero_ps();
    __m512 vacc1x1 = _mm512_setzero_ps();
    __m512 vacc1x2 = _mm512_setzero_ps();
    __m512 vacc1x3 = _mm512_setzero_ps();
    w += 64;

    size_t p = ks;
    do {
      const uint16_t* restrict a0 = (const uint16_t*) a[0];
      assert(a0 != NULL);
      if XNN_UNPREDICTABLE(a0 != zero) {
        a0 = (const uint16_t*) ((uintptr_t) a0 + a_offset);
      }
      a += 1;

      size_t k = kc;
      for (; k >= 4 * sizeof(uint16_t); k -= 4 * sizeof(uint16_t)) {
        const __m512h va0 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a0)));
        const __m512h va1 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a0 + 2)));
        a0 += 4;
        const __m512h vb0x0 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 0));
        vacc0x0 = _mm512_dpph_ps(vacc0x0, va0, vb0x0);
        const __m512h vb0x1 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 32));
        vacc0x1 = _mm512_dpph_ps(vacc0x1, va0, vb0x1);
        const __m512h vb0x2 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 64));
        vacc0x2 = _mm512_dpph_ps(vacc0x2, va0, vb0x2);
        const __m512h vb0x3 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 96));
        vacc0x3 = _mm512_dpph_ps(vacc0x3, va0, vb0x3);
        const __m512h vb1x0 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 128));
        vacc1x0 = _mm512_dpph_ps(vacc1x0, va1, vb1x0);
        const __m512h vb1x1 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 160));
        vacc1x1 = _mm512_dpph_ps(vacc1x1, va1, vb1x1);
        const __m512h vb1x2 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 192));
        vacc1x2 = _mm512_dpph_ps(vacc1x2, va1, vb1x2);
        const __m512h vb1x3 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 224));
        vacc1x3 = _mm512_dpph_ps(vacc1x3, va1, vb1x3);
        w += 256;
      }
      for (; k >= 2 * sizeof(uint16_t); k -= 2 * sizeof(uint16_t)) {
        const __m512h va0 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a0)));
        a0 += 2;
        const __m512h vb0 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 0));
        vacc0x0 = _mm512_dpph_ps(vacc0x0, va0, vb0);
        const __m512h vb1 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 32));
        vacc0x1 = _mm512_dpph_ps(vacc0x1, va0, vb1);
        const __m512h vb2 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 64));
        vacc0x2 = _mm512_dpph_ps(vacc0x2, va0, vb2);
        const __m512h vb3 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 96));
        vacc0x3 = _mm512_dpph_ps(vacc0x3, va0, vb3);
        w += 128;
      }
      if XNN_UNLIKELY(k != 0) {
        const __m512h va0 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a0)));
        const __m512h vb0 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 0));
        vacc0x0 = _mm512_dpph_ps(vacc0x0, va0, vb0);
        const __m512h vb1 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 32));
        vacc0x1 = _mm512_dpph_ps(vacc0x1, va0, vb1);
        const __m512h vb2 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 64));
        vacc0x2 = _mm512_dpph_ps(vacc0x2, va0, vb2);
        const __m512h vb3 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 96));
        vacc0x3 = _mm512_dpph_ps(vacc0x3, va0, vb3);
        w += 128;
      }

      p -= 1 * sizeof(void*);
    } while (p != 0);

    vacc0x0 = _mm512_add_ps(vacc0x0, vacc1x0);
    vacc0x1 = _mm512_add_ps(vacc0x1, vacc1x1);
    vacc0x2 = _mm512_add_ps(vacc0x2, vacc1x2);
    vacc0x3 = _mm512_add_ps(vacc0x3, vacc1x3);

    const __m512 vmin = _mm512_cvtph_ps(_mm256_set1_epi16(*(const uint16_t*) &params->scalar.min));
    vacc0x0 = _mm512_max_ps(vmin, vacc0x0);
    vacc0x1 = _mm512_max_ps(vmin, vacc0x1);
    vacc0x2 = _mm512_max_ps(vmin, vacc0x2);
    vacc0x3 = _mm512_max_ps(vmin, vacc0x3);

    const __m512 vmax = _mm512_cvtph_ps(_mm256_set1_epi16(*(const uint16_t*) &params->scalar.max));
    vacc0x0 = _mm512_min_ps(vmax, vacc0x0);
    vacc0x1 = _mm512_min_ps(vmax, vacc0x1);
    vacc0x2 = _mm512_min_ps(vmax, vacc0x2);
    vacc0x3 = _mm512_min_ps(vmax, vacc0x3);

    if XNN_LIKELY(nc >= 64) {
      _mm256_storeu_si256((__m256i*) (c0 + 0), _mm512_cvtps_ph(vacc0x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c0 + 16), _mm512_cvtps_ph(vacc0x1, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c0 + 32), _mm512_cvtps_ph(vacc0x2, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c0 + 48), _mm512_cvtps_ph(vacc0x3, _MM_FROUND_TO_NEAREST_INT));
      c0 = (uint16_t*) ((uintptr_t) c0 + cn_stride);

      a = (const xnn_float16** restrict) ((uintptr_t) a - ks);
      nc -= 64;
    } else {
      if (nc & 32) {
        _mm256_storeu_si256((__m256i*) c0, _mm512_cvtps_ph(vacc0x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_storeu_si256((__m256i*) (c0 + 16), _mm512_cvtps_ph(vacc0x1, _MM_FROUND_TO_NEAREST_INT));
        vacc0x0 = vacc0x2;
        vacc0x1 = vacc0x3;
        c0 += 32;
      }
      if (nc & 16) {
        _mm256_storeu_si256((__m256i*) c0, _mm512_cvtps_ph(vacc0x0, _MM_FROUND_TO_NEAREST_INT));
        vacc0x0 = vacc0x1;
        c0 += 16;
      }
      if (nc & 15) {
        const __mmask16 vmask = _cvtu32_mask16((uint32_t) ((UINT32_C(1) << (nc & 15)) - UINT32_C(1)));
        _mm256_mask_storeu_epi16(c0, vmask, _mm512_cvtps_ph(vacc0x0, _MM_FROUND_TO_NEAREST_INT));
      }
      nc = 0;
    }
  } while (nc != 0);
}
