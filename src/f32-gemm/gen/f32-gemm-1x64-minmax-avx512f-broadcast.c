// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-gemm/avx512-broadcast.c.in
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
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/microparams.h"


void xnn_f32_gemm_minmax_ukernel_1x64__avx512f_broadcast(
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
  const float* a = (const float*) a_ptr;
  const float* w = (const float*) w_ptr;
  float* c = (float*) c_ptr;
  const struct xnn_f32_minmax_params* params = (const struct xnn_f32_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 1);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(float) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  const float* a0 = a;
  float* c0 = c;
  do {
    __m512 vacc0x0 = _mm512_load_ps(w);
    __m512 vacc0x1 = _mm512_load_ps(w + 16);
    __m512 vacc0x2 = _mm512_load_ps(w + 32);
    __m512 vacc0x3 = _mm512_load_ps(w + 48);
    w += 64;

    size_t k = kc;
    do {
      const __m512 va0 = _mm512_set1_ps(*a0);

      const __m512 vb0 = _mm512_load_ps(w + 0);
      const __m512 vb1 = _mm512_load_ps(w + 16);
      const __m512 vb2 = _mm512_load_ps(w + 32);
      const __m512 vb3 = _mm512_load_ps(w + 48);
      w += 64;

      vacc0x0 = _mm512_fmadd_ps(va0, vb0, vacc0x0);
      vacc0x1 = _mm512_fmadd_ps(va0, vb1, vacc0x1);
      vacc0x2 = _mm512_fmadd_ps(va0, vb2, vacc0x2);
      vacc0x3 = _mm512_fmadd_ps(va0, vb3, vacc0x3);

      a0 += 1;

      k -= sizeof(float);
    } while (k != 0);


    const __m512 vmin = _mm512_set1_ps(params->scalar.min);
    const __m512 vmax = _mm512_set1_ps(params->scalar.max);

    vacc0x0 = _mm512_max_ps(vmin, vacc0x0);
    vacc0x1 = _mm512_max_ps(vmin, vacc0x1);
    vacc0x2 = _mm512_max_ps(vmin, vacc0x2);
    vacc0x3 = _mm512_max_ps(vmin, vacc0x3);

    vacc0x0 = _mm512_min_ps(vmax, vacc0x0);
    vacc0x1 = _mm512_min_ps(vmax, vacc0x1);
    vacc0x2 = _mm512_min_ps(vmax, vacc0x2);
    vacc0x3 = _mm512_min_ps(vmax, vacc0x3);

    if XNN_LIKELY(nc >= 64) {
      _mm512_storeu_ps(c0, vacc0x0);
      _mm512_storeu_ps(c0 + 16, vacc0x1);
      _mm512_storeu_ps(c0 + 32, vacc0x2);
      _mm512_storeu_ps(c0 + 48, vacc0x3);
      c0 = (float*) ((uintptr_t) c0 + cn_stride);

      a0 = (const float*) ((uintptr_t) a0 - kc);

      nc -= 64;
    } else {
      // NC remainder (1..63)
      assert(nc >= 1);
      assert(nc <= 63);
      // Prepare mask for valid 32-bit elements (depends on nc).
      const __mmask16 vmask0 = _cvtu32_mask16((uint32_t) (((UINT64_C(1) << nc) - 1) >> 0));
      const __mmask16 vmask1 = _cvtu32_mask16((uint32_t) (((UINT64_C(1) << nc) - 1) >> 16));
      const __mmask16 vmask2 = _cvtu32_mask16((uint32_t) (((UINT64_C(1) << nc) - 1) >> 32));
      const __mmask16 vmask3 = _cvtu32_mask16((uint32_t) (((UINT64_C(1) << nc) - 1) >> 48));

      _mm512_mask_storeu_ps(c0 + 0, vmask0, vacc0x0);
      _mm512_mask_storeu_ps(c0 + 16, vmask1, vacc0x1);
      _mm512_mask_storeu_ps(c0 + 32, vmask2, vacc0x2);
      _mm512_mask_storeu_ps(c0 + 48, vmask3, vacc0x3);
      nc = 0;
    }
  } while (nc != 0);
}
