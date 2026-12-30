// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-gemm/c2-avx10_2-broadcast.c.in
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
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"


void xnn_f16_gemm_minmax_ukernel_10x32c2__avx10_2_broadcast(
    size_t mr,
    size_t nc,
    size_t kc,
    const void* restrict a_ptr,
    size_t a_stride,
    const void* restrict w_ptr,
    void* restrict c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    const void* restrict params_ptr)
{
  assert(mr != 0);
  assert(mr <= 10);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(uint16_t) == 0);
  assert(a_ptr != NULL);
  assert(w_ptr != NULL);
  assert(c_ptr != NULL);

  const uint16_t* a0 = (const uint16_t*) a_ptr;
  const uint16_t* w = (const uint16_t*) w_ptr;
  uint16_t* c0 = (uint16_t*) c_ptr;
  const struct xnn_f16_minmax_params* params =
      (const struct xnn_f16_minmax_params*) params_ptr;
  const uint16_t* a1 = (const uint16_t*) ((uintptr_t) a0 + a_stride);
  uint16_t* c1 = (uint16_t*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    a1 = a0;
    c1 = c0;
  }
  const uint16_t* a2 = (const uint16_t*) ((uintptr_t) a1 + a_stride);
  uint16_t* c2 = (uint16_t*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    a2 = a1;
    c2 = c1;
  }
  const uint16_t* a3 = (const uint16_t*) ((uintptr_t) a2 + a_stride);
  uint16_t* c3 = (uint16_t*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 4) {
    a3 = a2;
    c3 = c2;
  }
  const uint16_t* a4 = (const uint16_t*) ((uintptr_t) a3 + a_stride);
  uint16_t* c4 = (uint16_t*) ((uintptr_t) c3 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 4) {
    a4 = a3;
    c4 = c3;
  }
  const uint16_t* a5 = (const uint16_t*) ((uintptr_t) a4 + a_stride);
  uint16_t* c5 = (uint16_t*) ((uintptr_t) c4 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 6) {
    a5 = a4;
    c5 = c4;
  }
  const uint16_t* a6 = (const uint16_t*) ((uintptr_t) a5 + a_stride);
  uint16_t* c6 = (uint16_t*) ((uintptr_t) c5 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 6) {
    a6 = a5;
    c6 = c5;
  }
  const uint16_t* a7 = (const uint16_t*) ((uintptr_t) a6 + a_stride);
  uint16_t* c7 = (uint16_t*) ((uintptr_t) c6 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 8) {
    a7 = a6;
    c7 = c6;
  }
  const uint16_t* a8 = (const uint16_t*) ((uintptr_t) a7 + a_stride);
  uint16_t* c8 = (uint16_t*) ((uintptr_t) c7 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 8) {
    a8 = a7;
    c8 = c7;
  }
  const uint16_t* a9 = (const uint16_t*) ((uintptr_t) a8 + a_stride);
  uint16_t* c9 = (uint16_t*) ((uintptr_t) c8 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 10) {
    a9 = a8;
    c9 = c8;
  }

  do {
    __m512 vacc0x0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (w + 0)));
    __m512 vacc0x1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (w + 16)));
    __m512 vacc1x0 = vacc0x0;
    __m512 vacc1x1 = vacc0x1;
    __m512 vacc2x0 = vacc0x0;
    __m512 vacc2x1 = vacc0x1;
    __m512 vacc3x0 = vacc0x0;
    __m512 vacc3x1 = vacc0x1;
    __m512 vacc4x0 = vacc0x0;
    __m512 vacc4x1 = vacc0x1;
    __m512 vacc5x0 = vacc0x0;
    __m512 vacc5x1 = vacc0x1;
    __m512 vacc6x0 = vacc0x0;
    __m512 vacc6x1 = vacc0x1;
    __m512 vacc7x0 = vacc0x0;
    __m512 vacc7x1 = vacc0x1;
    __m512 vacc8x0 = vacc0x0;
    __m512 vacc8x1 = vacc0x1;
    __m512 vacc9x0 = vacc0x0;
    __m512 vacc9x1 = vacc0x1;
    w += 32;

    size_t k = kc;
    for (; k >= 2 * sizeof(uint16_t); k -= 2 * sizeof(uint16_t)) {
      const __m512h vb0 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 0));
      const __m512h vb1 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 32));
      w += 64;

      const __m512h va0 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a0)));
      a0 += 2;
      vacc0x0 = _mm512_dpph_ps(vacc0x0, vb0, va0);
      vacc0x1 = _mm512_dpph_ps(vacc0x1, vb1, va0);
      const __m512h va1 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a1)));
      a1 += 2;
      vacc1x0 = _mm512_dpph_ps(vacc1x0, vb0, va1);
      vacc1x1 = _mm512_dpph_ps(vacc1x1, vb1, va1);
      const __m512h va2 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a2)));
      a2 += 2;
      vacc2x0 = _mm512_dpph_ps(vacc2x0, vb0, va2);
      vacc2x1 = _mm512_dpph_ps(vacc2x1, vb1, va2);
      const __m512h va3 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a3)));
      a3 += 2;
      vacc3x0 = _mm512_dpph_ps(vacc3x0, vb0, va3);
      vacc3x1 = _mm512_dpph_ps(vacc3x1, vb1, va3);
      const __m512h va4 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a4)));
      a4 += 2;
      vacc4x0 = _mm512_dpph_ps(vacc4x0, vb0, va4);
      vacc4x1 = _mm512_dpph_ps(vacc4x1, vb1, va4);
      const __m512h va5 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a5)));
      a5 += 2;
      vacc5x0 = _mm512_dpph_ps(vacc5x0, vb0, va5);
      vacc5x1 = _mm512_dpph_ps(vacc5x1, vb1, va5);
      const __m512h va6 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a6)));
      a6 += 2;
      vacc6x0 = _mm512_dpph_ps(vacc6x0, vb0, va6);
      vacc6x1 = _mm512_dpph_ps(vacc6x1, vb1, va6);
      const __m512h va7 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a7)));
      a7 += 2;
      vacc7x0 = _mm512_dpph_ps(vacc7x0, vb0, va7);
      vacc7x1 = _mm512_dpph_ps(vacc7x1, vb1, va7);
      const __m512h va8 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a8)));
      a8 += 2;
      vacc8x0 = _mm512_dpph_ps(vacc8x0, vb0, va8);
      vacc8x1 = _mm512_dpph_ps(vacc8x1, vb1, va8);
      const __m512h va9 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si32(a9)));
      a9 += 2;
      vacc9x0 = _mm512_dpph_ps(vacc9x0, vb0, va9);
      vacc9x1 = _mm512_dpph_ps(vacc9x1, vb1, va9);
    }
    if XNN_UNLIKELY(k != 0) {
      const __m512h vb0 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 0));
      const __m512h vb1 = _mm512_castsi512_ph(_mm512_loadu_si512(w + 32));
      w += 64;

      const __m512h va0 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a0)));
      a0 += 1;
      vacc0x0 = _mm512_dpph_ps(vacc0x0, vb0, va0);
      vacc0x1 = _mm512_dpph_ps(vacc0x1, vb1, va0);
      const __m512h va1 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a1)));
      a1 += 1;
      vacc1x0 = _mm512_dpph_ps(vacc1x0, vb0, va1);
      vacc1x1 = _mm512_dpph_ps(vacc1x1, vb1, va1);
      const __m512h va2 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a2)));
      a2 += 1;
      vacc2x0 = _mm512_dpph_ps(vacc2x0, vb0, va2);
      vacc2x1 = _mm512_dpph_ps(vacc2x1, vb1, va2);
      const __m512h va3 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a3)));
      a3 += 1;
      vacc3x0 = _mm512_dpph_ps(vacc3x0, vb0, va3);
      vacc3x1 = _mm512_dpph_ps(vacc3x1, vb1, va3);
      const __m512h va4 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a4)));
      a4 += 1;
      vacc4x0 = _mm512_dpph_ps(vacc4x0, vb0, va4);
      vacc4x1 = _mm512_dpph_ps(vacc4x1, vb1, va4);
      const __m512h va5 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a5)));
      a5 += 1;
      vacc5x0 = _mm512_dpph_ps(vacc5x0, vb0, va5);
      vacc5x1 = _mm512_dpph_ps(vacc5x1, vb1, va5);
      const __m512h va6 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a6)));
      a6 += 1;
      vacc6x0 = _mm512_dpph_ps(vacc6x0, vb0, va6);
      vacc6x1 = _mm512_dpph_ps(vacc6x1, vb1, va6);
      const __m512h va7 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a7)));
      a7 += 1;
      vacc7x0 = _mm512_dpph_ps(vacc7x0, vb0, va7);
      vacc7x1 = _mm512_dpph_ps(vacc7x1, vb1, va7);
      const __m512h va8 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a8)));
      a8 += 1;
      vacc8x0 = _mm512_dpph_ps(vacc8x0, vb0, va8);
      vacc8x1 = _mm512_dpph_ps(vacc8x1, vb1, va8);
      const __m512h va9 = _mm512_castsi512_ph(_mm512_broadcastd_epi32(_mm_loadu_si16(a9)));
      a9 += 1;
      vacc9x0 = _mm512_dpph_ps(vacc9x0, vb0, va9);
      vacc9x1 = _mm512_dpph_ps(vacc9x1, vb1, va9);
    }

    const __m512 vmin = _mm512_cvtph_ps(_mm256_set1_epi16(*(const uint16_t*) &params->scalar.min));
    vacc0x0 = _mm512_max_ps(vmin, vacc0x0);
    vacc1x0 = _mm512_max_ps(vmin, vacc1x0);
    vacc2x0 = _mm512_max_ps(vmin, vacc2x0);
    vacc3x0 = _mm512_max_ps(vmin, vacc3x0);
    vacc4x0 = _mm512_max_ps(vmin, vacc4x0);
    vacc5x0 = _mm512_max_ps(vmin, vacc5x0);
    vacc6x0 = _mm512_max_ps(vmin, vacc6x0);
    vacc7x0 = _mm512_max_ps(vmin, vacc7x0);
    vacc8x0 = _mm512_max_ps(vmin, vacc8x0);
    vacc9x0 = _mm512_max_ps(vmin, vacc9x0);
    vacc0x1 = _mm512_max_ps(vmin, vacc0x1);
    vacc1x1 = _mm512_max_ps(vmin, vacc1x1);
    vacc2x1 = _mm512_max_ps(vmin, vacc2x1);
    vacc3x1 = _mm512_max_ps(vmin, vacc3x1);
    vacc4x1 = _mm512_max_ps(vmin, vacc4x1);
    vacc5x1 = _mm512_max_ps(vmin, vacc5x1);
    vacc6x1 = _mm512_max_ps(vmin, vacc6x1);
    vacc7x1 = _mm512_max_ps(vmin, vacc7x1);
    vacc8x1 = _mm512_max_ps(vmin, vacc8x1);
    vacc9x1 = _mm512_max_ps(vmin, vacc9x1);

    const __m512 vmax = _mm512_cvtph_ps(_mm256_set1_epi16(*(const uint16_t*) &params->scalar.max));
    vacc0x0 = _mm512_min_ps(vmax, vacc0x0);
    vacc1x0 = _mm512_min_ps(vmax, vacc1x0);
    vacc2x0 = _mm512_min_ps(vmax, vacc2x0);
    vacc3x0 = _mm512_min_ps(vmax, vacc3x0);
    vacc4x0 = _mm512_min_ps(vmax, vacc4x0);
    vacc5x0 = _mm512_min_ps(vmax, vacc5x0);
    vacc6x0 = _mm512_min_ps(vmax, vacc6x0);
    vacc7x0 = _mm512_min_ps(vmax, vacc7x0);
    vacc8x0 = _mm512_min_ps(vmax, vacc8x0);
    vacc9x0 = _mm512_min_ps(vmax, vacc9x0);
    vacc0x1 = _mm512_min_ps(vmax, vacc0x1);
    vacc1x1 = _mm512_min_ps(vmax, vacc1x1);
    vacc2x1 = _mm512_min_ps(vmax, vacc2x1);
    vacc3x1 = _mm512_min_ps(vmax, vacc3x1);
    vacc4x1 = _mm512_min_ps(vmax, vacc4x1);
    vacc5x1 = _mm512_min_ps(vmax, vacc5x1);
    vacc6x1 = _mm512_min_ps(vmax, vacc6x1);
    vacc7x1 = _mm512_min_ps(vmax, vacc7x1);
    vacc8x1 = _mm512_min_ps(vmax, vacc8x1);
    vacc9x1 = _mm512_min_ps(vmax, vacc9x1);

    if XNN_LIKELY(nc >= 32) {
      _mm256_storeu_si256((__m256i*) (c0 + 0), _mm512_cvtps_ph(vacc0x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c0 + 16), _mm512_cvtps_ph(vacc0x1, _MM_FROUND_TO_NEAREST_INT));
      a0 = (const uint16_t*) ((uintptr_t) a0 - kc);
      c0 = (uint16_t*) ((uintptr_t) c0 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c1 + 0), _mm512_cvtps_ph(vacc1x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c1 + 16), _mm512_cvtps_ph(vacc1x1, _MM_FROUND_TO_NEAREST_INT));
      a1 = (const uint16_t*) ((uintptr_t) a1 - kc);
      c1 = (uint16_t*) ((uintptr_t) c1 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c2 + 0), _mm512_cvtps_ph(vacc2x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c2 + 16), _mm512_cvtps_ph(vacc2x1, _MM_FROUND_TO_NEAREST_INT));
      a2 = (const uint16_t*) ((uintptr_t) a2 - kc);
      c2 = (uint16_t*) ((uintptr_t) c2 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c3 + 0), _mm512_cvtps_ph(vacc3x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c3 + 16), _mm512_cvtps_ph(vacc3x1, _MM_FROUND_TO_NEAREST_INT));
      a3 = (const uint16_t*) ((uintptr_t) a3 - kc);
      c3 = (uint16_t*) ((uintptr_t) c3 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c4 + 0), _mm512_cvtps_ph(vacc4x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c4 + 16), _mm512_cvtps_ph(vacc4x1, _MM_FROUND_TO_NEAREST_INT));
      a4 = (const uint16_t*) ((uintptr_t) a4 - kc);
      c4 = (uint16_t*) ((uintptr_t) c4 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c5 + 0), _mm512_cvtps_ph(vacc5x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c5 + 16), _mm512_cvtps_ph(vacc5x1, _MM_FROUND_TO_NEAREST_INT));
      a5 = (const uint16_t*) ((uintptr_t) a5 - kc);
      c5 = (uint16_t*) ((uintptr_t) c5 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c6 + 0), _mm512_cvtps_ph(vacc6x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c6 + 16), _mm512_cvtps_ph(vacc6x1, _MM_FROUND_TO_NEAREST_INT));
      a6 = (const uint16_t*) ((uintptr_t) a6 - kc);
      c6 = (uint16_t*) ((uintptr_t) c6 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c7 + 0), _mm512_cvtps_ph(vacc7x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c7 + 16), _mm512_cvtps_ph(vacc7x1, _MM_FROUND_TO_NEAREST_INT));
      a7 = (const uint16_t*) ((uintptr_t) a7 - kc);
      c7 = (uint16_t*) ((uintptr_t) c7 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c8 + 0), _mm512_cvtps_ph(vacc8x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c8 + 16), _mm512_cvtps_ph(vacc8x1, _MM_FROUND_TO_NEAREST_INT));
      a8 = (const uint16_t*) ((uintptr_t) a8 - kc);
      c8 = (uint16_t*) ((uintptr_t) c8 + cn_stride);
      _mm256_storeu_si256((__m256i*) (c9 + 0), _mm512_cvtps_ph(vacc9x0, _MM_FROUND_TO_NEAREST_INT));
      _mm256_storeu_si256((__m256i*) (c9 + 16), _mm512_cvtps_ph(vacc9x1, _MM_FROUND_TO_NEAREST_INT));
      a9 = (const uint16_t*) ((uintptr_t) a9 - kc);
      c9 = (uint16_t*) ((uintptr_t) c9 + cn_stride);

      nc -= 32;
    } else {
      if (nc & 16) {
        _mm256_storeu_si256((__m256i*) c0, _mm512_cvtps_ph(vacc0x0, _MM_FROUND_TO_NEAREST_INT));
        vacc0x0 = vacc0x1;
        c0 += 16;
        _mm256_storeu_si256((__m256i*) c1, _mm512_cvtps_ph(vacc1x0, _MM_FROUND_TO_NEAREST_INT));
        vacc1x0 = vacc1x1;
        c1 += 16;
        _mm256_storeu_si256((__m256i*) c2, _mm512_cvtps_ph(vacc2x0, _MM_FROUND_TO_NEAREST_INT));
        vacc2x0 = vacc2x1;
        c2 += 16;
        _mm256_storeu_si256((__m256i*) c3, _mm512_cvtps_ph(vacc3x0, _MM_FROUND_TO_NEAREST_INT));
        vacc3x0 = vacc3x1;
        c3 += 16;
        _mm256_storeu_si256((__m256i*) c4, _mm512_cvtps_ph(vacc4x0, _MM_FROUND_TO_NEAREST_INT));
        vacc4x0 = vacc4x1;
        c4 += 16;
        _mm256_storeu_si256((__m256i*) c5, _mm512_cvtps_ph(vacc5x0, _MM_FROUND_TO_NEAREST_INT));
        vacc5x0 = vacc5x1;
        c5 += 16;
        _mm256_storeu_si256((__m256i*) c6, _mm512_cvtps_ph(vacc6x0, _MM_FROUND_TO_NEAREST_INT));
        vacc6x0 = vacc6x1;
        c6 += 16;
        _mm256_storeu_si256((__m256i*) c7, _mm512_cvtps_ph(vacc7x0, _MM_FROUND_TO_NEAREST_INT));
        vacc7x0 = vacc7x1;
        c7 += 16;
        _mm256_storeu_si256((__m256i*) c8, _mm512_cvtps_ph(vacc8x0, _MM_FROUND_TO_NEAREST_INT));
        vacc8x0 = vacc8x1;
        c8 += 16;
        _mm256_storeu_si256((__m256i*) c9, _mm512_cvtps_ph(vacc9x0, _MM_FROUND_TO_NEAREST_INT));
        vacc9x0 = vacc9x1;
        c9 += 16;
      }
      if (nc & 15) {
        const __mmask16 vmask = _cvtu32_mask16((uint32_t) ((UINT32_C(1) << (nc & 15)) - UINT32_C(1)));
        _mm256_mask_storeu_epi16(c0, vmask, _mm512_cvtps_ph(vacc0x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c1, vmask, _mm512_cvtps_ph(vacc1x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c2, vmask, _mm512_cvtps_ph(vacc2x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c3, vmask, _mm512_cvtps_ph(vacc3x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c4, vmask, _mm512_cvtps_ph(vacc4x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c5, vmask, _mm512_cvtps_ph(vacc5x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c6, vmask, _mm512_cvtps_ph(vacc6x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c7, vmask, _mm512_cvtps_ph(vacc7x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c8, vmask, _mm512_cvtps_ph(vacc8x0, _MM_FROUND_TO_NEAREST_INT));
        _mm256_mask_storeu_epi16(c9, vmask, _mm512_cvtps_ph(vacc9x0, _MM_FROUND_TO_NEAREST_INT));
      }
      nc = 0;
    }
  } while (nc != 0);
}
