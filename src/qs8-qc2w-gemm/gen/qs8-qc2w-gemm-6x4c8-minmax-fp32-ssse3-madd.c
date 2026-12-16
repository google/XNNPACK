// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-gemm/MRx4c8-ssevnni.c.in
//   Generator: tools/xngen
//
// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <tmmintrin.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/unaligned.h"


void xnn_qs8_qc2w_gemm_minmax_fp32_ukernel_6x4c8__ssse3_madd(
    size_t mr,
    size_t nc,
    size_t kc,
    const void* restrict a_ptr,
    size_t a_stride,
    const void* restrict w,
    void* restrict c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    const void* restrict params_ptr) XNN_OOB_READS
{
  const int8_t* a = (const int8_t*) a_ptr;
  int8_t* c = (int8_t*) c_ptr;
  const union xnn_qs8_qc8w_conv_minmax_params* params = (const union xnn_qs8_qc8w_conv_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 6);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(int8_t) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  kc = round_up_po2(kc, 8 * sizeof(int8_t));
  const int8_t* a0 = a;
  int8_t* c0 = c;
  const int8_t* a1 = (const int8_t*) ((uintptr_t) a0 + a_stride);
  int8_t* c1 = (int8_t*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    a1 = a0;
    c1 = c0;
  }
  const int8_t* a2 = (const int8_t*) ((uintptr_t) a1 + a_stride);
  int8_t* c2 = (int8_t*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    a2 = a1;
    c2 = c1;
  }
  const int8_t* a3 = (const int8_t*) ((uintptr_t) a2 + a_stride);
  int8_t* c3 = (int8_t*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 4) {
    a3 = a2;
    c3 = c2;
  }
  const int8_t* a4 = (const int8_t*) ((uintptr_t) a3 + a_stride);
  int8_t* c4 = (int8_t*) ((uintptr_t) c3 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 4) {
    a4 = a3;
    c4 = c3;
  }
  const int8_t* a5 = (const int8_t*) ((uintptr_t) a4 + a_stride);
  int8_t* c5 = (int8_t*) ((uintptr_t) c4 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 6) {
    a5 = a4;
    c5 = c4;
  }

  const __m128i vsign_mask = _mm_set1_epi8(0x80);
  XNN_FORCE_REALIZATION(vsign_mask);
  const __m128 voutput_max_less_zero_point = _mm_set1_ps((int32_t) params->fp32_scalar.output_max - (int32_t) params->fp32_scalar.output_zero_point);
  const __m128i voutput_zero_point = _mm_set1_epi32(params->fp32_scalar.output_zero_point);
  const __m128i voutput_min = _mm_set1_epi16(params->fp32_scalar.output_min);
  const __m128i vmask = _mm_set1_epi8(0x03);
  do {
    const __m128i vksum0123 = _mm_load_si128(w);
    __m128i vacc0x01 = _mm_unpacklo_epi32(vksum0123, _mm_setzero_si128());
    __m128i vacc0x23 = _mm_unpackhi_epi32(vksum0123, _mm_setzero_si128());
    __m128i vacc1x01 = vacc0x01;
    __m128i vacc1x23 = vacc0x23;
    __m128i vacc2x01 = vacc0x01;
    __m128i vacc2x23 = vacc0x23;
    __m128i vacc3x01 = vacc0x01;
    __m128i vacc3x23 = vacc0x23;
    __m128i vacc4x01 = vacc0x01;
    __m128i vacc4x23 = vacc0x23;
    __m128i vacc5x01 = vacc0x01;
    __m128i vacc5x23 = vacc0x23;
    w = (const int32_t*) w + 4;

    size_t k = kc;
    while (k >= 32 * sizeof(int8_t)) {
      const __m128i va0x0 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a0)), vsign_mask);
      const __m128i va0x1 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a0 + 8)), vsign_mask);
      const __m128i va0x2 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a0 + 16)), vsign_mask);
      const __m128i va0x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a0 + 24)), vsign_mask);
      a0 += 32;
      const __m128i va1x0 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a1)), vsign_mask);
      const __m128i va1x1 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a1 + 8)), vsign_mask);
      const __m128i va1x2 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a1 + 16)), vsign_mask);
      const __m128i va1x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a1 + 24)), vsign_mask);
      a1 += 32;
      const __m128i va2x0 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a2)), vsign_mask);
      const __m128i va2x1 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a2 + 8)), vsign_mask);
      const __m128i va2x2 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a2 + 16)), vsign_mask);
      const __m128i va2x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a2 + 24)), vsign_mask);
      a2 += 32;
      const __m128i va3x0 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a3)), vsign_mask);
      const __m128i va3x1 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a3 + 8)), vsign_mask);
      const __m128i va3x2 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a3 + 16)), vsign_mask);
      const __m128i va3x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a3 + 24)), vsign_mask);
      a3 += 32;
      const __m128i va4x0 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a4)), vsign_mask);
      const __m128i va4x1 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a4 + 8)), vsign_mask);
      const __m128i va4x2 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a4 + 16)), vsign_mask);
      const __m128i va4x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a4 + 24)), vsign_mask);
      a4 += 32;
      const __m128i va5x0 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a5)), vsign_mask);
      const __m128i va5x1 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a5 + 8)), vsign_mask);
      const __m128i va5x2 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a5 + 16)), vsign_mask);
      const __m128i va5x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a5 + 24)), vsign_mask);
      a5 += 32;

      const __m128i vbb01234567x01234567 = _mm_load_si128(w);
      const __m128i vbb89ABCDEFx01234567 = _mm_load_si128((const __m128i*) ((const int8_t*) w + 16));
      __m128i vb01234567x01 = _mm_and_si128(vbb01234567x01234567, vmask);
      __m128i vb89ABCDEFx01 = _mm_and_si128(vbb89ABCDEFx01234567, vmask);
      __m128i vbs01234567x23 = _mm_srli_epi32(vbb01234567x01234567, 2);
      __m128i vbs89ABCDEFx23 = _mm_srli_epi32(vbb89ABCDEFx01234567, 2);
      __m128i vb01234567x23 = _mm_and_si128(vbs01234567x23, vmask);
      __m128i vb89ABCDEFx23 = _mm_and_si128(vbs89ABCDEFx23, vmask);
      __m128i vbs01234567x45 = _mm_srli_epi32(vbb01234567x01234567, 4);
      __m128i vbs89ABCDEFx45 = _mm_srli_epi32(vbb89ABCDEFx01234567, 4);
      __m128i vb01234567x45 = _mm_and_si128(vbs01234567x45, vmask);
      __m128i vb89ABCDEFx45 = _mm_and_si128(vbs89ABCDEFx45, vmask);
      __m128i vbs01234567x67 = _mm_srli_epi32(vbb01234567x01234567, 6);
      __m128i vbs89ABCDEFx67 = _mm_srli_epi32(vbb89ABCDEFx01234567, 6);
      __m128i vb01234567x67 = _mm_and_si128(vbs01234567x67, vmask);
      __m128i vb89ABCDEFx67 = _mm_and_si128(vbs89ABCDEFx67, vmask);

      vacc0x01 = _mm_dpbusd_epi32_madd_kzp2(vacc0x01, va0x0, vb01234567x01);
      vacc0x23 = _mm_dpbusd_epi32_madd_kzp2(vacc0x23, va0x0, vb89ABCDEFx01);
      vacc1x01 = _mm_dpbusd_epi32_madd_kzp2(vacc1x01, va1x0, vb01234567x01);
      vacc1x23 = _mm_dpbusd_epi32_madd_kzp2(vacc1x23, va1x0, vb89ABCDEFx01);
      vacc2x01 = _mm_dpbusd_epi32_madd_kzp2(vacc2x01, va2x0, vb01234567x01);
      vacc2x23 = _mm_dpbusd_epi32_madd_kzp2(vacc2x23, va2x0, vb89ABCDEFx01);
      vacc3x01 = _mm_dpbusd_epi32_madd_kzp2(vacc3x01, va3x0, vb01234567x01);
      vacc3x23 = _mm_dpbusd_epi32_madd_kzp2(vacc3x23, va3x0, vb89ABCDEFx01);
      vacc4x01 = _mm_dpbusd_epi32_madd_kzp2(vacc4x01, va4x0, vb01234567x01);
      vacc4x23 = _mm_dpbusd_epi32_madd_kzp2(vacc4x23, va4x0, vb89ABCDEFx01);
      vacc5x01 = _mm_dpbusd_epi32_madd_kzp2(vacc5x01, va5x0, vb01234567x01);
      vacc5x23 = _mm_dpbusd_epi32_madd_kzp2(vacc5x23, va5x0, vb89ABCDEFx01);
      vacc0x01 = _mm_dpbusd_epi32_madd_kzp2(vacc0x01, va0x1, vb01234567x23);
      vacc0x23 = _mm_dpbusd_epi32_madd_kzp2(vacc0x23, va0x1, vb89ABCDEFx23);
      vacc0x01 = _mm_dpbusd_epi32_madd_kzp2(vacc0x01, va0x2, vb01234567x45);
      vacc0x23 = _mm_dpbusd_epi32_madd_kzp2(vacc0x23, va0x2, vb89ABCDEFx45);
      vacc1x01 = _mm_dpbusd_epi32_madd_kzp2(vacc1x01, va1x1, vb01234567x23);
      vacc1x23 = _mm_dpbusd_epi32_madd_kzp2(vacc1x23, va1x1, vb89ABCDEFx23);
      vacc1x01 = _mm_dpbusd_epi32_madd_kzp2(vacc1x01, va1x2, vb01234567x45);
      vacc1x23 = _mm_dpbusd_epi32_madd_kzp2(vacc1x23, va1x2, vb89ABCDEFx45);
      vacc2x01 = _mm_dpbusd_epi32_madd_kzp2(vacc2x01, va2x1, vb01234567x23);
      vacc2x23 = _mm_dpbusd_epi32_madd_kzp2(vacc2x23, va2x1, vb89ABCDEFx23);
      vacc2x01 = _mm_dpbusd_epi32_madd_kzp2(vacc2x01, va2x2, vb01234567x45);
      vacc2x23 = _mm_dpbusd_epi32_madd_kzp2(vacc2x23, va2x2, vb89ABCDEFx45);
      vacc3x01 = _mm_dpbusd_epi32_madd_kzp2(vacc3x01, va3x1, vb01234567x23);
      vacc3x23 = _mm_dpbusd_epi32_madd_kzp2(vacc3x23, va3x1, vb89ABCDEFx23);
      vacc3x01 = _mm_dpbusd_epi32_madd_kzp2(vacc3x01, va3x2, vb01234567x45);
      vacc3x23 = _mm_dpbusd_epi32_madd_kzp2(vacc3x23, va3x2, vb89ABCDEFx45);
      vacc4x01 = _mm_dpbusd_epi32_madd_kzp2(vacc4x01, va4x1, vb01234567x23);
      vacc4x23 = _mm_dpbusd_epi32_madd_kzp2(vacc4x23, va4x1, vb89ABCDEFx23);
      vacc4x01 = _mm_dpbusd_epi32_madd_kzp2(vacc4x01, va4x2, vb01234567x45);
      vacc4x23 = _mm_dpbusd_epi32_madd_kzp2(vacc4x23, va4x2, vb89ABCDEFx45);
      vacc5x01 = _mm_dpbusd_epi32_madd_kzp2(vacc5x01, va5x1, vb01234567x23);
      vacc5x23 = _mm_dpbusd_epi32_madd_kzp2(vacc5x23, va5x1, vb89ABCDEFx23);
      vacc5x01 = _mm_dpbusd_epi32_madd_kzp2(vacc5x01, va5x2, vb01234567x45);
      vacc5x23 = _mm_dpbusd_epi32_madd_kzp2(vacc5x23, va5x2, vb89ABCDEFx45);
      vacc0x01 = _mm_dpbusd_epi32_madd_kzp2(vacc0x01, va0x3, vb01234567x67);
      vacc0x23 = _mm_dpbusd_epi32_madd_kzp2(vacc0x23, va0x3, vb89ABCDEFx67);
      vacc1x01 = _mm_dpbusd_epi32_madd_kzp2(vacc1x01, va1x3, vb01234567x67);
      vacc1x23 = _mm_dpbusd_epi32_madd_kzp2(vacc1x23, va1x3, vb89ABCDEFx67);
      vacc2x01 = _mm_dpbusd_epi32_madd_kzp2(vacc2x01, va2x3, vb01234567x67);
      vacc2x23 = _mm_dpbusd_epi32_madd_kzp2(vacc2x23, va2x3, vb89ABCDEFx67);
      vacc3x01 = _mm_dpbusd_epi32_madd_kzp2(vacc3x01, va3x3, vb01234567x67);
      vacc3x23 = _mm_dpbusd_epi32_madd_kzp2(vacc3x23, va3x3, vb89ABCDEFx67);
      vacc4x01 = _mm_dpbusd_epi32_madd_kzp2(vacc4x01, va4x3, vb01234567x67);
      vacc4x23 = _mm_dpbusd_epi32_madd_kzp2(vacc4x23, va4x3, vb89ABCDEFx67);
      vacc5x01 = _mm_dpbusd_epi32_madd_kzp2(vacc5x01, va5x3, vb01234567x67);
      vacc5x23 = _mm_dpbusd_epi32_madd_kzp2(vacc5x23, va5x3, vb89ABCDEFx67);
      w = (const int8_t*) w + 32;
      k -= 32 * sizeof(int8_t);
    }
    while (k >= 16 * sizeof(int8_t)) {
      const __m128i va0x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a0)), vsign_mask);
      const __m128i va0x89ABCDEF = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a0 + 8)), vsign_mask);
      a0 += 16;
      const __m128i va1x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a1)), vsign_mask);
      const __m128i va1x89ABCDEF = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a1 + 8)), vsign_mask);
      a1 += 16;
      const __m128i va2x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a2)), vsign_mask);
      const __m128i va2x89ABCDEF = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a2 + 8)), vsign_mask);
      a2 += 16;
      const __m128i va3x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a3)), vsign_mask);
      const __m128i va3x89ABCDEF = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a3 + 8)), vsign_mask);
      a3 += 16;
      const __m128i va4x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a4)), vsign_mask);
      const __m128i va4x89ABCDEF = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a4 + 8)), vsign_mask);
      a4 += 16;
      const __m128i va5x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a5)), vsign_mask);
      const __m128i va5x89ABCDEF = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a5 + 8)), vsign_mask);
      a5 += 16;

      // 2 planes of 2 bit.  potentially 3rd plane handled later
      __m128i vbb01234567x01234567 = _mm_load_si128(w);
      __m128i vbb89ABCDEFx01234567 = _mm_load_si128((const __m128i*) ((const int8_t*) w + 16));
      __m128i vbs01234567x23 = _mm_srli_epi32(vbb01234567x01234567, 2);
      __m128i vbs89ABCDEFx23 = _mm_srli_epi32(vbb89ABCDEFx01234567, 2);
      __m128i vb01234567x01 = _mm_and_si128(vbb01234567x01234567, vmask);
      __m128i vb89ABCDEFx01 = _mm_and_si128(vbb89ABCDEFx01234567, vmask);
      __m128i vb01234567x23 = _mm_and_si128(vbs01234567x23, vmask);
      __m128i vb89ABCDEFx23 = _mm_and_si128(vbs89ABCDEFx23, vmask);

      vacc0x01 = _mm_dpbusd_epi32_madd_kzp2(vacc0x01, va0x01234567, vb01234567x01);
      vacc0x23 = _mm_dpbusd_epi32_madd_kzp2(vacc0x23, va0x01234567, vb89ABCDEFx01);
      vacc1x01 = _mm_dpbusd_epi32_madd_kzp2(vacc1x01, va1x01234567, vb01234567x01);
      vacc1x23 = _mm_dpbusd_epi32_madd_kzp2(vacc1x23, va1x01234567, vb89ABCDEFx01);
      vacc2x01 = _mm_dpbusd_epi32_madd_kzp2(vacc2x01, va2x01234567, vb01234567x01);
      vacc2x23 = _mm_dpbusd_epi32_madd_kzp2(vacc2x23, va2x01234567, vb89ABCDEFx01);
      vacc3x01 = _mm_dpbusd_epi32_madd_kzp2(vacc3x01, va3x01234567, vb01234567x01);
      vacc3x23 = _mm_dpbusd_epi32_madd_kzp2(vacc3x23, va3x01234567, vb89ABCDEFx01);
      vacc4x01 = _mm_dpbusd_epi32_madd_kzp2(vacc4x01, va4x01234567, vb01234567x01);
      vacc4x23 = _mm_dpbusd_epi32_madd_kzp2(vacc4x23, va4x01234567, vb89ABCDEFx01);
      vacc5x01 = _mm_dpbusd_epi32_madd_kzp2(vacc5x01, va5x01234567, vb01234567x01);
      vacc5x23 = _mm_dpbusd_epi32_madd_kzp2(vacc5x23, va5x01234567, vb89ABCDEFx01);
      vacc0x01 = _mm_dpbusd_epi32_madd_kzp2(vacc0x01, va0x89ABCDEF, vb01234567x23);
      vacc0x23 = _mm_dpbusd_epi32_madd_kzp2(vacc0x23, va0x89ABCDEF, vb89ABCDEFx23);
      vacc1x01 = _mm_dpbusd_epi32_madd_kzp2(vacc1x01, va1x89ABCDEF, vb01234567x23);
      vacc1x23 = _mm_dpbusd_epi32_madd_kzp2(vacc1x23, va1x89ABCDEF, vb89ABCDEFx23);
      vacc2x01 = _mm_dpbusd_epi32_madd_kzp2(vacc2x01, va2x89ABCDEF, vb01234567x23);
      vacc2x23 = _mm_dpbusd_epi32_madd_kzp2(vacc2x23, va2x89ABCDEF, vb89ABCDEFx23);
      vacc3x01 = _mm_dpbusd_epi32_madd_kzp2(vacc3x01, va3x89ABCDEF, vb01234567x23);
      vacc3x23 = _mm_dpbusd_epi32_madd_kzp2(vacc3x23, va3x89ABCDEF, vb89ABCDEFx23);
      vacc4x01 = _mm_dpbusd_epi32_madd_kzp2(vacc4x01, va4x89ABCDEF, vb01234567x23);
      vacc4x23 = _mm_dpbusd_epi32_madd_kzp2(vacc4x23, va4x89ABCDEF, vb89ABCDEFx23);
      vacc5x01 = _mm_dpbusd_epi32_madd_kzp2(vacc5x01, va5x89ABCDEF, vb01234567x23);
      vacc5x23 = _mm_dpbusd_epi32_madd_kzp2(vacc5x23, va5x89ABCDEF, vb89ABCDEFx23);

      w = (const int8_t*) w + 32;
      k -= 16 * sizeof(int8_t);
      // 3rd plane for 2 bit
      if (k != 0) {
        const __m128i va0x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a0)), vsign_mask);
        a0 += 8;
        const __m128i va1x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a1)), vsign_mask);
        a1 += 8;
        const __m128i va2x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a2)), vsign_mask);
        a2 += 8;
        const __m128i va3x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a3)), vsign_mask);
        a3 += 8;
        const __m128i va4x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a4)), vsign_mask);
        a4 += 8;
        const __m128i va5x3 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a5)), vsign_mask);
        a5 += 8;

        // mask 3rd plane of 2 bit.
        __m128i vbs01234567x45 = _mm_srli_epi32(vbb01234567x01234567, 4);
        __m128i vbs89ABCDEFx45 = _mm_srli_epi32(vbb89ABCDEFx01234567, 4);
        __m128i vb01234567x45 = _mm_and_si128(vbs01234567x45, vmask);
        __m128i vb89ABCDEFx45 = _mm_and_si128(vbs89ABCDEFx45, vmask);
        vacc0x01 = _mm_dpbusd_epi32_madd_kzp2(vacc0x01, va0x3, vb01234567x45);
        vacc0x23 = _mm_dpbusd_epi32_madd_kzp2(vacc0x23, va0x3, vb89ABCDEFx45);
        vacc1x01 = _mm_dpbusd_epi32_madd_kzp2(vacc1x01, va1x3, vb01234567x45);
        vacc1x23 = _mm_dpbusd_epi32_madd_kzp2(vacc1x23, va1x3, vb89ABCDEFx45);
        vacc2x01 = _mm_dpbusd_epi32_madd_kzp2(vacc2x01, va2x3, vb01234567x45);
        vacc2x23 = _mm_dpbusd_epi32_madd_kzp2(vacc2x23, va2x3, vb89ABCDEFx45);
        vacc3x01 = _mm_dpbusd_epi32_madd_kzp2(vacc3x01, va3x3, vb01234567x45);
        vacc3x23 = _mm_dpbusd_epi32_madd_kzp2(vacc3x23, va3x3, vb89ABCDEFx45);
        vacc4x01 = _mm_dpbusd_epi32_madd_kzp2(vacc4x01, va4x3, vb01234567x45);
        vacc4x23 = _mm_dpbusd_epi32_madd_kzp2(vacc4x23, va4x3, vb89ABCDEFx45);
        vacc5x01 = _mm_dpbusd_epi32_madd_kzp2(vacc5x01, va5x3, vb01234567x45);
        vacc5x23 = _mm_dpbusd_epi32_madd_kzp2(vacc5x23, va5x3, vb89ABCDEFx45);
        k -= 8 * sizeof(int8_t);
      }
    }

    if (k != 0) {
      const __m128i va0x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a0)), vsign_mask);
      a0 += 8;
      const __m128i va1x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a1)), vsign_mask);
      a1 += 8;
      const __m128i va2x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a2)), vsign_mask);
      a2 += 8;
      const __m128i va3x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a3)), vsign_mask);
      a3 += 8;
      const __m128i va4x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a4)), vsign_mask);
      a4 += 8;
      const __m128i va5x01234567 = _mm_xor_si128(_mm_set1_epi64x((int64_t) unaligned_load_u64(a5)), vsign_mask);
      a5 += 8;

      // 1 plane of 2 bit.
      const __m128i vbb01234567x01234567 = _mm_load_si128(w);
      const __m128i vbb89ABCDEFx01234567 = _mm_load_si128((const __m128i*) ((const int8_t*) w + 16));
      __m128i vb01234567x01 = _mm_and_si128(vbb01234567x01234567, vmask);
      __m128i vb89ABCDEFx01 = _mm_and_si128(vbb89ABCDEFx01234567, vmask);

      vacc0x01 = _mm_dpbusd_epi32_madd_kzp2(vacc0x01, va0x01234567, vb01234567x01);
      vacc0x23 = _mm_dpbusd_epi32_madd_kzp2(vacc0x23, va0x01234567, vb89ABCDEFx01);
      vacc1x01 = _mm_dpbusd_epi32_madd_kzp2(vacc1x01, va1x01234567, vb01234567x01);
      vacc1x23 = _mm_dpbusd_epi32_madd_kzp2(vacc1x23, va1x01234567, vb89ABCDEFx01);
      vacc2x01 = _mm_dpbusd_epi32_madd_kzp2(vacc2x01, va2x01234567, vb01234567x01);
      vacc2x23 = _mm_dpbusd_epi32_madd_kzp2(vacc2x23, va2x01234567, vb89ABCDEFx01);
      vacc3x01 = _mm_dpbusd_epi32_madd_kzp2(vacc3x01, va3x01234567, vb01234567x01);
      vacc3x23 = _mm_dpbusd_epi32_madd_kzp2(vacc3x23, va3x01234567, vb89ABCDEFx01);
      vacc4x01 = _mm_dpbusd_epi32_madd_kzp2(vacc4x01, va4x01234567, vb01234567x01);
      vacc4x23 = _mm_dpbusd_epi32_madd_kzp2(vacc4x23, va4x01234567, vb89ABCDEFx01);
      vacc5x01 = _mm_dpbusd_epi32_madd_kzp2(vacc5x01, va5x01234567, vb01234567x01);
      vacc5x23 = _mm_dpbusd_epi32_madd_kzp2(vacc5x23, va5x01234567, vb89ABCDEFx01);

      w = (const int8_t*) w + 32;
      k -= 8 * sizeof(int8_t);
    }

    // Add adjacent pairs
    __m128i vacc0x0123 = _mm_hadd_epi32(vacc0x01, vacc0x23);
    __m128i vacc1x0123 = _mm_hadd_epi32(vacc1x01, vacc1x23);
    __m128i vacc2x0123 = _mm_hadd_epi32(vacc2x01, vacc2x23);
    __m128i vacc3x0123 = _mm_hadd_epi32(vacc3x01, vacc3x23);
    __m128i vacc4x0123 = _mm_hadd_epi32(vacc4x01, vacc4x23);
    __m128i vacc5x0123 = _mm_hadd_epi32(vacc5x01, vacc5x23);

    __m128 vout0x0123 = _mm_cvtepi32_ps(vacc0x0123);
    __m128 vout1x0123 = _mm_cvtepi32_ps(vacc1x0123);
    __m128 vout2x0123 = _mm_cvtepi32_ps(vacc2x0123);
    __m128 vout3x0123 = _mm_cvtepi32_ps(vacc3x0123);
    __m128 vout4x0123 = _mm_cvtepi32_ps(vacc4x0123);
    __m128 vout5x0123 = _mm_cvtepi32_ps(vacc5x0123);

    const __m128 vscale0123 = _mm_load_ps(w);
    w = (const float*) w + 4;
    vout0x0123 = _mm_mul_ps(vout0x0123, vscale0123);
    vout1x0123 = _mm_mul_ps(vout1x0123, vscale0123);
    vout2x0123 = _mm_mul_ps(vout2x0123, vscale0123);
    vout3x0123 = _mm_mul_ps(vout3x0123, vscale0123);
    vout4x0123 = _mm_mul_ps(vout4x0123, vscale0123);
    vout5x0123 = _mm_mul_ps(vout5x0123, vscale0123);

    vout0x0123 = _mm_min_ps(vout0x0123, voutput_max_less_zero_point);
    vout1x0123 = _mm_min_ps(vout1x0123, voutput_max_less_zero_point);
    vout2x0123 = _mm_min_ps(vout2x0123, voutput_max_less_zero_point);
    vout3x0123 = _mm_min_ps(vout3x0123, voutput_max_less_zero_point);
    vout4x0123 = _mm_min_ps(vout4x0123, voutput_max_less_zero_point);
    vout5x0123 = _mm_min_ps(vout5x0123, voutput_max_less_zero_point);

    vacc0x0123 = _mm_cvtps_epi32(vout0x0123);
    vacc1x0123 = _mm_cvtps_epi32(vout1x0123);
    vacc2x0123 = _mm_cvtps_epi32(vout2x0123);
    vacc3x0123 = _mm_cvtps_epi32(vout3x0123);
    vacc4x0123 = _mm_cvtps_epi32(vout4x0123);
    vacc5x0123 = _mm_cvtps_epi32(vout5x0123);

    vacc0x0123 = _mm_add_epi32(vacc0x0123, voutput_zero_point);
    vacc1x0123 = _mm_add_epi32(vacc1x0123, voutput_zero_point);
    vacc2x0123 = _mm_add_epi32(vacc2x0123, voutput_zero_point);
    vacc3x0123 = _mm_add_epi32(vacc3x0123, voutput_zero_point);
    vacc4x0123 = _mm_add_epi32(vacc4x0123, voutput_zero_point);
    vacc5x0123 = _mm_add_epi32(vacc5x0123, voutput_zero_point);

    vacc0x0123 = _mm_packs_epi32(vacc0x0123, vacc0x0123);
    vacc1x0123 = _mm_packs_epi32(vacc1x0123, vacc1x0123);
    vacc2x0123 = _mm_packs_epi32(vacc2x0123, vacc2x0123);
    vacc3x0123 = _mm_packs_epi32(vacc3x0123, vacc3x0123);
    vacc4x0123 = _mm_packs_epi32(vacc4x0123, vacc4x0123);
    vacc5x0123 = _mm_packs_epi32(vacc5x0123, vacc5x0123);
    vacc0x0123 = _mm_max_epi16(vacc0x0123, voutput_min);
    vacc1x0123 = _mm_max_epi16(vacc1x0123, voutput_min);
    vacc2x0123 = _mm_max_epi16(vacc2x0123, voutput_min);
    vacc3x0123 = _mm_max_epi16(vacc3x0123, voutput_min);
    vacc4x0123 = _mm_max_epi16(vacc4x0123, voutput_min);
    vacc5x0123 = _mm_max_epi16(vacc5x0123, voutput_min);
    __m128i voutb0x0123 = _mm_packs_epi16(vacc0x0123, vacc0x0123);
    __m128i voutb1x0123 = _mm_packs_epi16(vacc1x0123, vacc1x0123);
    __m128i voutb2x0123 = _mm_packs_epi16(vacc2x0123, vacc2x0123);
    __m128i voutb3x0123 = _mm_packs_epi16(vacc3x0123, vacc3x0123);
    __m128i voutb4x0123 = _mm_packs_epi16(vacc4x0123, vacc4x0123);
    __m128i voutb5x0123 = _mm_packs_epi16(vacc5x0123, vacc5x0123);

    if (nc >= 4) {
      _mm_storeu_si32(c0, voutb0x0123);
      c0 = (int8_t*) ((uintptr_t) c0 + cn_stride);
      a0 = (const int8_t*) ((uintptr_t) a0 - kc);
      _mm_storeu_si32(c1, voutb1x0123);
      c1 = (int8_t*) ((uintptr_t) c1 + cn_stride);
      a1 = (const int8_t*) ((uintptr_t) a1 - kc);
      _mm_storeu_si32(c2, voutb2x0123);
      c2 = (int8_t*) ((uintptr_t) c2 + cn_stride);
      a2 = (const int8_t*) ((uintptr_t) a2 - kc);
      _mm_storeu_si32(c3, voutb3x0123);
      c3 = (int8_t*) ((uintptr_t) c3 + cn_stride);
      a3 = (const int8_t*) ((uintptr_t) a3 - kc);
      _mm_storeu_si32(c4, voutb4x0123);
      c4 = (int8_t*) ((uintptr_t) c4 + cn_stride);
      a4 = (const int8_t*) ((uintptr_t) a4 - kc);
      _mm_storeu_si32(c5, voutb5x0123);
      c5 = (int8_t*) ((uintptr_t) c5 + cn_stride);
      a5 = (const int8_t*) ((uintptr_t) a5 - kc);

      nc -= 4;
    } else {
      if (nc & 2) {
        unaligned_store_u16(c0, (uint16_t) _mm_extract_epi16(voutb0x0123, 0));
        c0 += 2;
        unaligned_store_u16(c1, (uint16_t) _mm_extract_epi16(voutb1x0123, 0));
        c1 += 2;
        unaligned_store_u16(c2, (uint16_t) _mm_extract_epi16(voutb2x0123, 0));
        c2 += 2;
        unaligned_store_u16(c3, (uint16_t) _mm_extract_epi16(voutb3x0123, 0));
        c3 += 2;
        unaligned_store_u16(c4, (uint16_t) _mm_extract_epi16(voutb4x0123, 0));
        c4 += 2;
        unaligned_store_u16(c5, (uint16_t) _mm_extract_epi16(voutb5x0123, 0));
        c5 += 2;
        voutb0x0123 = _mm_srli_epi32(voutb0x0123, 16);
        voutb1x0123 = _mm_srli_epi32(voutb1x0123, 16);
        voutb2x0123 = _mm_srli_epi32(voutb2x0123, 16);
        voutb3x0123 = _mm_srli_epi32(voutb3x0123, 16);
        voutb4x0123 = _mm_srli_epi32(voutb4x0123, 16);
        voutb5x0123 = _mm_srli_epi32(voutb5x0123, 16);
      }
      if (nc & 1) {
        *c0 = (int8_t) _mm_extract_epi16(voutb0x0123, 0);
        *c1 = (int8_t) _mm_extract_epi16(voutb1x0123, 0);
        *c2 = (int8_t) _mm_extract_epi16(voutb2x0123, 0);
        *c3 = (int8_t) _mm_extract_epi16(voutb3x0123, 0);
        *c4 = (int8_t) _mm_extract_epi16(voutb4x0123, 0);
        *c5 = (int8_t) _mm_extract_epi16(voutb5x0123, 0);
      }
      nc = 0;
    }
  } while (nc != 0);
}
