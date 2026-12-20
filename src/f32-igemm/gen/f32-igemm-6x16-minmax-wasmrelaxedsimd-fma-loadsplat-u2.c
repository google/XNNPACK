// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-igemm/wasmsimd-loadsplat.c.in
//   Generator: tools/xngen
//
// Copyright 2020 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>

#include <wasm_simd128.h>

#include "src/xnnpack/igemm.h"


void xnn_f32_igemm_minmax_ukernel_6x16__wasmrelaxedsimd_fma_loadsplat_u2(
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
  const float** a = (const float**) a_ptr;
  const float* w = (const float*) w_ptr;
  float* c = (float*) c_ptr;
  const float* zero = (const float*) zero_ptr;
  const struct xnn_f32_minmax_params* params = (const struct xnn_f32_minmax_params*) params_ptr;
  (void) params;
  assert(mr != 0);
  assert(mr <= 6);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(float) == 0);
  assert(ks != 0);
  assert(ks % (6 * sizeof(void*)) == 0);
  assert(a_offset % sizeof(float) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  float* c0 = c;
  float* c1 = (float*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    c1 = c0;
  }
  float* c2 = (float*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    c2 = c1;
  }
  float* c3 = (float*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 4) {
    c3 = c2;
  }
  float* c4 = (float*) ((uintptr_t) c3 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 4) {
    c4 = c3;
  }
  float* c5 = (float*) ((uintptr_t) c4 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 6) {
    c5 = c4;
  }

  const v128_t vmin = wasm_v128_load32_splat(&params->scalar.min);
  const v128_t vmax = wasm_v128_load32_splat(&params->scalar.max);
  XNN_FORCE_REALIZATION(vmin);
  XNN_FORCE_REALIZATION(vmax);
  do {
    v128_t vacc0x0123 = wasm_v128_load(w);
    v128_t vacc0x4567 = wasm_v128_load(w + 4);
    v128_t vacc0x89AB = wasm_v128_load(w + 8);
    v128_t vacc0xCDEF = wasm_v128_load(w + 12);
    v128_t vacc1x0123 = vacc0x0123;
    v128_t vacc1x4567 = vacc0x4567;
    v128_t vacc1x89AB = vacc0x89AB;
    v128_t vacc1xCDEF = vacc0xCDEF;
    v128_t vacc2x0123 = vacc0x0123;
    v128_t vacc2x4567 = vacc0x4567;
    v128_t vacc2x89AB = vacc0x89AB;
    v128_t vacc2xCDEF = vacc0xCDEF;
    v128_t vacc3x0123 = vacc0x0123;
    v128_t vacc3x4567 = vacc0x4567;
    v128_t vacc3x89AB = vacc0x89AB;
    v128_t vacc3xCDEF = vacc0xCDEF;
    v128_t vacc4x0123 = vacc0x0123;
    v128_t vacc4x4567 = vacc0x4567;
    v128_t vacc4x89AB = vacc0x89AB;
    v128_t vacc4xCDEF = vacc0xCDEF;
    v128_t vacc5x0123 = vacc0x0123;
    v128_t vacc5x4567 = vacc0x4567;
    v128_t vacc5x89AB = vacc0x89AB;
    v128_t vacc5xCDEF = vacc0xCDEF;
    w += 16;

    size_t p = ks;
    do {
      const float* restrict a0 = a[0];
      assert(a0 != NULL);
      if XNN_UNPREDICTABLE(a0 != zero) {
        a0 = (const float*) ((uintptr_t) a0 + a_offset);
      }
      const float* restrict a1 = a[1];
      assert(a1 != NULL);
      if XNN_UNPREDICTABLE(a1 != zero) {
        a1 = (const float*) ((uintptr_t) a1 + a_offset);
      }
      const float* restrict a2 = a[2];
      assert(a2 != NULL);
      if XNN_UNPREDICTABLE(a2 != zero) {
        a2 = (const float*) ((uintptr_t) a2 + a_offset);
      }
      const float* restrict a3 = a[3];
      assert(a3 != NULL);
      if XNN_UNPREDICTABLE(a3 != zero) {
        a3 = (const float*) ((uintptr_t) a3 + a_offset);
      }
      const float* restrict a4 = a[4];
      assert(a4 != NULL);
      if XNN_UNPREDICTABLE(a4 != zero) {
        a4 = (const float*) ((uintptr_t) a4 + a_offset);
      }
      const float* restrict a5 = a[5];
      assert(a5 != NULL);
      if XNN_UNPREDICTABLE(a5 != zero) {
        a5 = (const float*) ((uintptr_t) a5 + a_offset);
      }
      a += 6;

      size_t k = kc;
      while (k >= 2 * sizeof(float)) {
        const v128_t vb0x0123 = wasm_v128_load(w);
        const v128_t vb0x4567 = wasm_v128_load(w + 4);
        const v128_t vb0x89AB = wasm_v128_load(w + 8);
        const v128_t vb0xCDEF = wasm_v128_load(w + 12);
        const v128_t vb1x0123 = wasm_v128_load(w + 16);
        const v128_t vb1x4567 = wasm_v128_load(w + 20);
        const v128_t vb1x89AB = wasm_v128_load(w + 24);
        const v128_t vb1xCDEF = wasm_v128_load(w + 28);
        w += 32;

        const v128_t va0x0 = wasm_v128_load32_splat(a0);
        const v128_t va0x1 = wasm_v128_load32_splat(a0 + 1);
        a0 += 2;
        const v128_t va1x0 = wasm_v128_load32_splat(a1);
        const v128_t va1x1 = wasm_v128_load32_splat(a1 + 1);
        a1 += 2;
        const v128_t va2x0 = wasm_v128_load32_splat(a2);
        const v128_t va2x1 = wasm_v128_load32_splat(a2 + 1);
        a2 += 2;
        const v128_t va3x0 = wasm_v128_load32_splat(a3);
        const v128_t va3x1 = wasm_v128_load32_splat(a3 + 1);
        a3 += 2;
        const v128_t va4x0 = wasm_v128_load32_splat(a4);
        const v128_t va4x1 = wasm_v128_load32_splat(a4 + 1);
        a4 += 2;
        const v128_t va5x0 = wasm_v128_load32_splat(a5);
        const v128_t va5x1 = wasm_v128_load32_splat(a5 + 1);
        a5 += 2;

        vacc0x0123 = wasm_f32x4_relaxed_madd(va0x0, vb0x0123, vacc0x0123);
        vacc0x4567 = wasm_f32x4_relaxed_madd(va0x0, vb0x4567, vacc0x4567);
        vacc0x89AB = wasm_f32x4_relaxed_madd(va0x0, vb0x89AB, vacc0x89AB);
        vacc0xCDEF = wasm_f32x4_relaxed_madd(va0x0, vb0xCDEF, vacc0xCDEF);
        vacc1x0123 = wasm_f32x4_relaxed_madd(va1x0, vb0x0123, vacc1x0123);
        vacc1x4567 = wasm_f32x4_relaxed_madd(va1x0, vb0x4567, vacc1x4567);
        vacc1x89AB = wasm_f32x4_relaxed_madd(va1x0, vb0x89AB, vacc1x89AB);
        vacc1xCDEF = wasm_f32x4_relaxed_madd(va1x0, vb0xCDEF, vacc1xCDEF);
        vacc2x0123 = wasm_f32x4_relaxed_madd(va2x0, vb0x0123, vacc2x0123);
        vacc2x4567 = wasm_f32x4_relaxed_madd(va2x0, vb0x4567, vacc2x4567);
        vacc2x89AB = wasm_f32x4_relaxed_madd(va2x0, vb0x89AB, vacc2x89AB);
        vacc2xCDEF = wasm_f32x4_relaxed_madd(va2x0, vb0xCDEF, vacc2xCDEF);
        vacc3x0123 = wasm_f32x4_relaxed_madd(va3x0, vb0x0123, vacc3x0123);
        vacc3x4567 = wasm_f32x4_relaxed_madd(va3x0, vb0x4567, vacc3x4567);
        vacc3x89AB = wasm_f32x4_relaxed_madd(va3x0, vb0x89AB, vacc3x89AB);
        vacc3xCDEF = wasm_f32x4_relaxed_madd(va3x0, vb0xCDEF, vacc3xCDEF);
        vacc4x0123 = wasm_f32x4_relaxed_madd(va4x0, vb0x0123, vacc4x0123);
        vacc4x4567 = wasm_f32x4_relaxed_madd(va4x0, vb0x4567, vacc4x4567);
        vacc4x89AB = wasm_f32x4_relaxed_madd(va4x0, vb0x89AB, vacc4x89AB);
        vacc4xCDEF = wasm_f32x4_relaxed_madd(va4x0, vb0xCDEF, vacc4xCDEF);
        vacc5x0123 = wasm_f32x4_relaxed_madd(va5x0, vb0x0123, vacc5x0123);
        vacc5x4567 = wasm_f32x4_relaxed_madd(va5x0, vb0x4567, vacc5x4567);
        vacc5x89AB = wasm_f32x4_relaxed_madd(va5x0, vb0x89AB, vacc5x89AB);
        vacc5xCDEF = wasm_f32x4_relaxed_madd(va5x0, vb0xCDEF, vacc5xCDEF);
        vacc0x0123 = wasm_f32x4_relaxed_madd(va0x1, vb1x0123, vacc0x0123);
        vacc0x4567 = wasm_f32x4_relaxed_madd(va0x1, vb1x4567, vacc0x4567);
        vacc0x89AB = wasm_f32x4_relaxed_madd(va0x1, vb1x89AB, vacc0x89AB);
        vacc0xCDEF = wasm_f32x4_relaxed_madd(va0x1, vb1xCDEF, vacc0xCDEF);
        vacc1x0123 = wasm_f32x4_relaxed_madd(va1x1, vb1x0123, vacc1x0123);
        vacc1x4567 = wasm_f32x4_relaxed_madd(va1x1, vb1x4567, vacc1x4567);
        vacc1x89AB = wasm_f32x4_relaxed_madd(va1x1, vb1x89AB, vacc1x89AB);
        vacc1xCDEF = wasm_f32x4_relaxed_madd(va1x1, vb1xCDEF, vacc1xCDEF);
        vacc2x0123 = wasm_f32x4_relaxed_madd(va2x1, vb1x0123, vacc2x0123);
        vacc2x4567 = wasm_f32x4_relaxed_madd(va2x1, vb1x4567, vacc2x4567);
        vacc2x89AB = wasm_f32x4_relaxed_madd(va2x1, vb1x89AB, vacc2x89AB);
        vacc2xCDEF = wasm_f32x4_relaxed_madd(va2x1, vb1xCDEF, vacc2xCDEF);
        vacc3x0123 = wasm_f32x4_relaxed_madd(va3x1, vb1x0123, vacc3x0123);
        vacc3x4567 = wasm_f32x4_relaxed_madd(va3x1, vb1x4567, vacc3x4567);
        vacc3x89AB = wasm_f32x4_relaxed_madd(va3x1, vb1x89AB, vacc3x89AB);
        vacc3xCDEF = wasm_f32x4_relaxed_madd(va3x1, vb1xCDEF, vacc3xCDEF);
        vacc4x0123 = wasm_f32x4_relaxed_madd(va4x1, vb1x0123, vacc4x0123);
        vacc4x4567 = wasm_f32x4_relaxed_madd(va4x1, vb1x4567, vacc4x4567);
        vacc4x89AB = wasm_f32x4_relaxed_madd(va4x1, vb1x89AB, vacc4x89AB);
        vacc4xCDEF = wasm_f32x4_relaxed_madd(va4x1, vb1xCDEF, vacc4xCDEF);
        vacc5x0123 = wasm_f32x4_relaxed_madd(va5x1, vb1x0123, vacc5x0123);
        vacc5x4567 = wasm_f32x4_relaxed_madd(va5x1, vb1x4567, vacc5x4567);
        vacc5x89AB = wasm_f32x4_relaxed_madd(va5x1, vb1x89AB, vacc5x89AB);
        vacc5xCDEF = wasm_f32x4_relaxed_madd(va5x1, vb1xCDEF, vacc5xCDEF);
        k -= 2 * sizeof(float);
      }

      while (k != 0) {
        const v128_t vb0123 = wasm_v128_load(w);
        const v128_t vb4567 = wasm_v128_load(w + 4);
        const v128_t vb89AB = wasm_v128_load(w + 8);
        const v128_t vbCDEF = wasm_v128_load(w + 12);
        w += 16;

        const v128_t va0 = wasm_v128_load32_splat(a0);
        a0 += 1;
        const v128_t va1 = wasm_v128_load32_splat(a1);
        a1 += 1;
        const v128_t va2 = wasm_v128_load32_splat(a2);
        a2 += 1;
        const v128_t va3 = wasm_v128_load32_splat(a3);
        a3 += 1;
        const v128_t va4 = wasm_v128_load32_splat(a4);
        a4 += 1;
        const v128_t va5 = wasm_v128_load32_splat(a5);
        a5 += 1;

        vacc0x0123 = wasm_f32x4_relaxed_madd(va0, vb0123, vacc0x0123);
        vacc0x4567 = wasm_f32x4_relaxed_madd(va0, vb4567, vacc0x4567);
        vacc0x89AB = wasm_f32x4_relaxed_madd(va0, vb89AB, vacc0x89AB);
        vacc0xCDEF = wasm_f32x4_relaxed_madd(va0, vbCDEF, vacc0xCDEF);
        vacc1x0123 = wasm_f32x4_relaxed_madd(va1, vb0123, vacc1x0123);
        vacc1x4567 = wasm_f32x4_relaxed_madd(va1, vb4567, vacc1x4567);
        vacc1x89AB = wasm_f32x4_relaxed_madd(va1, vb89AB, vacc1x89AB);
        vacc1xCDEF = wasm_f32x4_relaxed_madd(va1, vbCDEF, vacc1xCDEF);
        vacc2x0123 = wasm_f32x4_relaxed_madd(va2, vb0123, vacc2x0123);
        vacc2x4567 = wasm_f32x4_relaxed_madd(va2, vb4567, vacc2x4567);
        vacc2x89AB = wasm_f32x4_relaxed_madd(va2, vb89AB, vacc2x89AB);
        vacc2xCDEF = wasm_f32x4_relaxed_madd(va2, vbCDEF, vacc2xCDEF);
        vacc3x0123 = wasm_f32x4_relaxed_madd(va3, vb0123, vacc3x0123);
        vacc3x4567 = wasm_f32x4_relaxed_madd(va3, vb4567, vacc3x4567);
        vacc3x89AB = wasm_f32x4_relaxed_madd(va3, vb89AB, vacc3x89AB);
        vacc3xCDEF = wasm_f32x4_relaxed_madd(va3, vbCDEF, vacc3xCDEF);
        vacc4x0123 = wasm_f32x4_relaxed_madd(va4, vb0123, vacc4x0123);
        vacc4x4567 = wasm_f32x4_relaxed_madd(va4, vb4567, vacc4x4567);
        vacc4x89AB = wasm_f32x4_relaxed_madd(va4, vb89AB, vacc4x89AB);
        vacc4xCDEF = wasm_f32x4_relaxed_madd(va4, vbCDEF, vacc4xCDEF);
        vacc5x0123 = wasm_f32x4_relaxed_madd(va5, vb0123, vacc5x0123);
        vacc5x4567 = wasm_f32x4_relaxed_madd(va5, vb4567, vacc5x4567);
        vacc5x89AB = wasm_f32x4_relaxed_madd(va5, vb89AB, vacc5x89AB);
        vacc5xCDEF = wasm_f32x4_relaxed_madd(va5, vbCDEF, vacc5xCDEF);
        k -= sizeof(float);
      }
      p -= 6 * sizeof(void*);
    } while (p != 0);

    vacc0x0123 = wasm_f32x4_relaxed_max(vmin, vacc0x0123);
    vacc1x0123 = wasm_f32x4_relaxed_max(vmin, vacc1x0123);
    vacc2x0123 = wasm_f32x4_relaxed_max(vmin, vacc2x0123);
    vacc3x0123 = wasm_f32x4_relaxed_max(vmin, vacc3x0123);
    vacc4x0123 = wasm_f32x4_relaxed_max(vmin, vacc4x0123);
    vacc5x0123 = wasm_f32x4_relaxed_max(vmin, vacc5x0123);
    vacc0x4567 = wasm_f32x4_relaxed_max(vmin, vacc0x4567);
    vacc1x4567 = wasm_f32x4_relaxed_max(vmin, vacc1x4567);
    vacc2x4567 = wasm_f32x4_relaxed_max(vmin, vacc2x4567);
    vacc3x4567 = wasm_f32x4_relaxed_max(vmin, vacc3x4567);
    vacc4x4567 = wasm_f32x4_relaxed_max(vmin, vacc4x4567);
    vacc5x4567 = wasm_f32x4_relaxed_max(vmin, vacc5x4567);
    vacc0x89AB = wasm_f32x4_relaxed_max(vmin, vacc0x89AB);
    vacc1x89AB = wasm_f32x4_relaxed_max(vmin, vacc1x89AB);
    vacc2x89AB = wasm_f32x4_relaxed_max(vmin, vacc2x89AB);
    vacc3x89AB = wasm_f32x4_relaxed_max(vmin, vacc3x89AB);
    vacc4x89AB = wasm_f32x4_relaxed_max(vmin, vacc4x89AB);
    vacc5x89AB = wasm_f32x4_relaxed_max(vmin, vacc5x89AB);
    vacc0xCDEF = wasm_f32x4_relaxed_max(vmin, vacc0xCDEF);
    vacc1xCDEF = wasm_f32x4_relaxed_max(vmin, vacc1xCDEF);
    vacc2xCDEF = wasm_f32x4_relaxed_max(vmin, vacc2xCDEF);
    vacc3xCDEF = wasm_f32x4_relaxed_max(vmin, vacc3xCDEF);
    vacc4xCDEF = wasm_f32x4_relaxed_max(vmin, vacc4xCDEF);
    vacc5xCDEF = wasm_f32x4_relaxed_max(vmin, vacc5xCDEF);

    vacc0x0123 = wasm_f32x4_relaxed_min(vmax, vacc0x0123);
    vacc1x0123 = wasm_f32x4_relaxed_min(vmax, vacc1x0123);
    vacc2x0123 = wasm_f32x4_relaxed_min(vmax, vacc2x0123);
    vacc3x0123 = wasm_f32x4_relaxed_min(vmax, vacc3x0123);
    vacc4x0123 = wasm_f32x4_relaxed_min(vmax, vacc4x0123);
    vacc5x0123 = wasm_f32x4_relaxed_min(vmax, vacc5x0123);
    vacc0x4567 = wasm_f32x4_relaxed_min(vmax, vacc0x4567);
    vacc1x4567 = wasm_f32x4_relaxed_min(vmax, vacc1x4567);
    vacc2x4567 = wasm_f32x4_relaxed_min(vmax, vacc2x4567);
    vacc3x4567 = wasm_f32x4_relaxed_min(vmax, vacc3x4567);
    vacc4x4567 = wasm_f32x4_relaxed_min(vmax, vacc4x4567);
    vacc5x4567 = wasm_f32x4_relaxed_min(vmax, vacc5x4567);
    vacc0x89AB = wasm_f32x4_relaxed_min(vmax, vacc0x89AB);
    vacc1x89AB = wasm_f32x4_relaxed_min(vmax, vacc1x89AB);
    vacc2x89AB = wasm_f32x4_relaxed_min(vmax, vacc2x89AB);
    vacc3x89AB = wasm_f32x4_relaxed_min(vmax, vacc3x89AB);
    vacc4x89AB = wasm_f32x4_relaxed_min(vmax, vacc4x89AB);
    vacc5x89AB = wasm_f32x4_relaxed_min(vmax, vacc5x89AB);
    vacc0xCDEF = wasm_f32x4_relaxed_min(vmax, vacc0xCDEF);
    vacc1xCDEF = wasm_f32x4_relaxed_min(vmax, vacc1xCDEF);
    vacc2xCDEF = wasm_f32x4_relaxed_min(vmax, vacc2xCDEF);
    vacc3xCDEF = wasm_f32x4_relaxed_min(vmax, vacc3xCDEF);
    vacc4xCDEF = wasm_f32x4_relaxed_min(vmax, vacc4xCDEF);
    vacc5xCDEF = wasm_f32x4_relaxed_min(vmax, vacc5xCDEF);
    if XNN_LIKELY(nc >= 16) {
      wasm_v128_store(c5, vacc5x0123);
      wasm_v128_store(c5 + 4, vacc5x4567);
      wasm_v128_store(c5 + 8, vacc5x89AB);
      wasm_v128_store(c5 + 12, vacc5xCDEF);
      c5 = (float*) ((uintptr_t) c5 + cn_stride);
      wasm_v128_store(c4, vacc4x0123);
      wasm_v128_store(c4 + 4, vacc4x4567);
      wasm_v128_store(c4 + 8, vacc4x89AB);
      wasm_v128_store(c4 + 12, vacc4xCDEF);
      c4 = (float*) ((uintptr_t) c4 + cn_stride);
      wasm_v128_store(c3, vacc3x0123);
      wasm_v128_store(c3 + 4, vacc3x4567);
      wasm_v128_store(c3 + 8, vacc3x89AB);
      wasm_v128_store(c3 + 12, vacc3xCDEF);
      c3 = (float*) ((uintptr_t) c3 + cn_stride);
      wasm_v128_store(c2, vacc2x0123);
      wasm_v128_store(c2 + 4, vacc2x4567);
      wasm_v128_store(c2 + 8, vacc2x89AB);
      wasm_v128_store(c2 + 12, vacc2xCDEF);
      c2 = (float*) ((uintptr_t) c2 + cn_stride);
      wasm_v128_store(c1, vacc1x0123);
      wasm_v128_store(c1 + 4, vacc1x4567);
      wasm_v128_store(c1 + 8, vacc1x89AB);
      wasm_v128_store(c1 + 12, vacc1xCDEF);
      c1 = (float*) ((uintptr_t) c1 + cn_stride);
      wasm_v128_store(c0, vacc0x0123);
      wasm_v128_store(c0 + 4, vacc0x4567);
      wasm_v128_store(c0 + 8, vacc0x89AB);
      wasm_v128_store(c0 + 12, vacc0xCDEF);
      c0 = (float*) ((uintptr_t) c0 + cn_stride);

      a = (const float**restrict) ((uintptr_t) a - ks);
      nc -= 16;
    } else {
      if (nc & 8) {
        wasm_v128_store(c5, vacc5x0123);
        wasm_v128_store(c5 + 4, vacc5x4567);
        wasm_v128_store(c4, vacc4x0123);
        wasm_v128_store(c4 + 4, vacc4x4567);
        wasm_v128_store(c3, vacc3x0123);
        wasm_v128_store(c3 + 4, vacc3x4567);
        wasm_v128_store(c2, vacc2x0123);
        wasm_v128_store(c2 + 4, vacc2x4567);
        wasm_v128_store(c1, vacc1x0123);
        wasm_v128_store(c1 + 4, vacc1x4567);
        wasm_v128_store(c0, vacc0x0123);
        wasm_v128_store(c0 + 4, vacc0x4567);

        vacc5x0123 = vacc5x89AB;
        vacc5x4567 = vacc5xCDEF;
        vacc4x0123 = vacc4x89AB;
        vacc4x4567 = vacc4xCDEF;
        vacc3x0123 = vacc3x89AB;
        vacc3x4567 = vacc3xCDEF;
        vacc2x0123 = vacc2x89AB;
        vacc2x4567 = vacc2xCDEF;
        vacc1x0123 = vacc1x89AB;
        vacc1x4567 = vacc1xCDEF;
        vacc0x0123 = vacc0x89AB;
        vacc0x4567 = vacc0xCDEF;

        c5 += 8;
        c4 += 8;
        c3 += 8;
        c2 += 8;
        c1 += 8;
        c0 += 8;
      }
      if (nc & 4) {
        wasm_v128_store(c5, vacc5x0123);
        wasm_v128_store(c4, vacc4x0123);
        wasm_v128_store(c3, vacc3x0123);
        wasm_v128_store(c2, vacc2x0123);
        wasm_v128_store(c1, vacc1x0123);
        wasm_v128_store(c0, vacc0x0123);

        vacc5x0123 = vacc5x4567;
        vacc5x4567 = vacc5x89AB;
        vacc5x89AB = vacc5xCDEF;
        vacc4x0123 = vacc4x4567;
        vacc4x4567 = vacc4x89AB;
        vacc4x89AB = vacc4xCDEF;
        vacc3x0123 = vacc3x4567;
        vacc3x4567 = vacc3x89AB;
        vacc3x89AB = vacc3xCDEF;
        vacc2x0123 = vacc2x4567;
        vacc2x4567 = vacc2x89AB;
        vacc2x89AB = vacc2xCDEF;
        vacc1x0123 = vacc1x4567;
        vacc1x4567 = vacc1x89AB;
        vacc1x89AB = vacc1xCDEF;
        vacc0x0123 = vacc0x4567;
        vacc0x4567 = vacc0x89AB;
        vacc0x89AB = vacc0xCDEF;

        c5 += 4;
        c4 += 4;
        c3 += 4;
        c2 += 4;
        c1 += 4;
        c0 += 4;
      }
      if (nc & 2) {
        wasm_v128_store64_lane(c5, vacc5x0123, 0);
        wasm_v128_store64_lane(c4, vacc4x0123, 0);
        wasm_v128_store64_lane(c3, vacc3x0123, 0);
        wasm_v128_store64_lane(c2, vacc2x0123, 0);
        wasm_v128_store64_lane(c1, vacc1x0123, 0);
        wasm_v128_store64_lane(c0, vacc0x0123, 0);

        vacc5x0123 = wasm_v64x2_shuffle(vacc5x0123, vacc5x0123, 1, 1);
        vacc4x0123 = wasm_v64x2_shuffle(vacc4x0123, vacc4x0123, 1, 1);
        vacc3x0123 = wasm_v64x2_shuffle(vacc3x0123, vacc3x0123, 1, 1);
        vacc2x0123 = wasm_v64x2_shuffle(vacc2x0123, vacc2x0123, 1, 1);
        vacc1x0123 = wasm_v64x2_shuffle(vacc1x0123, vacc1x0123, 1, 1);
        vacc0x0123 = wasm_v64x2_shuffle(vacc0x0123, vacc0x0123, 1, 1);

        c5 += 2;
        c4 += 2;
        c3 += 2;
        c2 += 2;
        c1 += 2;
        c0 += 2;
      }
      if (nc & 1) {
        wasm_v128_store32_lane(c5, vacc5x0123, 0);
        wasm_v128_store32_lane(c4, vacc4x0123, 0);
        wasm_v128_store32_lane(c3, vacc3x0123, 0);
        wasm_v128_store32_lane(c2, vacc2x0123, 0);
        wasm_v128_store32_lane(c1, vacc1x0123, 0);
        wasm_v128_store32_lane(c0, vacc0x0123, 0);
      }

      nc = 0;
    }
  } while (nc != 0);
}
