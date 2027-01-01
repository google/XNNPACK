// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-igemm/wasmrelaxedsimdfp16-splat.c.in
//   Generator: tools/xngen
//
// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>

#include <wasm_simd128.h>

#include "src/xnnpack/igemm.h"

void xnn_f16_igemm_minmax_ukernel_8x16__wasmrelaxedsimdfp16_splat(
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
  const xnn_float16** a = (const xnn_float16**) a_ptr;
  const xnn_float16* w = (const xnn_float16*) w_ptr;
  xnn_float16* c = (xnn_float16*) c_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  const struct xnn_f16_minmax_params* params = (const struct xnn_f16_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 8);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(uint16_t) == 0);
  assert(ks != 0);
  assert(ks % (8 * sizeof(void*)) == 0);
  assert(a_offset % sizeof(uint16_t) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  uint16_t* c0 = (uint16_t*) c;

  const v128_t vmin = wasm_v128_load16_splat(&params->scalar.min);
  const v128_t vmax = wasm_v128_load16_splat(&params->scalar.max);

  uint16_t* c1 = (uint16_t*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    c1 = c0;
  }
  uint16_t* c2 = (uint16_t*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    c2 = c1;
  }
  uint16_t* c3 = (uint16_t*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 4) {
    c3 = c2;
  }
  uint16_t* c4 = (uint16_t*) ((uintptr_t) c3 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 4) {
    c4 = c3;
  }
  uint16_t* c5 = (uint16_t*) ((uintptr_t) c4 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 6) {
    c5 = c4;
  }
  uint16_t* c6 = (uint16_t*) ((uintptr_t) c5 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 6) {
    c6 = c5;
  }
  uint16_t* c7 = (uint16_t*) ((uintptr_t) c6 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 8) {
    c7 = c6;
  }

  do {
    v128_t vacc0x0 = wasm_v128_load(w);
    v128_t vacc0x1 = wasm_v128_load((const uint16_t*) w + 8);
    v128_t vacc1x0 = vacc0x0;
    v128_t vacc1x1 = vacc0x1;
    v128_t vacc2x0 = vacc0x0;
    v128_t vacc2x1 = vacc0x1;
    v128_t vacc3x0 = vacc0x0;
    v128_t vacc3x1 = vacc0x1;
    v128_t vacc4x0 = vacc0x0;
    v128_t vacc4x1 = vacc0x1;
    v128_t vacc5x0 = vacc0x0;
    v128_t vacc5x1 = vacc0x1;
    v128_t vacc6x0 = vacc0x0;
    v128_t vacc6x1 = vacc0x1;
    v128_t vacc7x0 = vacc0x0;
    v128_t vacc7x1 = vacc0x1;
    w = (const xnn_float16*) w + 16;

    size_t p = ks;
    do {
      const uint16_t* restrict a0 = (const uint16_t*) a[0];
      assert(a0 != NULL);
      if XNN_UNPREDICTABLE(a0 != (const uint16_t*) zero) {
        a0 = (const uint16_t*) ((uintptr_t) a0 + a_offset);
      }
      const uint16_t* restrict a1 = (const uint16_t*) a[1];
      assert(a1 != NULL);
      if XNN_UNPREDICTABLE(a1 != (const uint16_t*) zero) {
        a1 = (const uint16_t*) ((uintptr_t) a1 + a_offset);
      }
      const uint16_t* restrict a2 = (const uint16_t*) a[2];
      assert(a2 != NULL);
      if XNN_UNPREDICTABLE(a2 != (const uint16_t*) zero) {
        a2 = (const uint16_t*) ((uintptr_t) a2 + a_offset);
      }
      const uint16_t* restrict a3 = (const uint16_t*) a[3];
      assert(a3 != NULL);
      if XNN_UNPREDICTABLE(a3 != (const uint16_t*) zero) {
        a3 = (const uint16_t*) ((uintptr_t) a3 + a_offset);
      }
      const uint16_t* restrict a4 = (const uint16_t*) a[4];
      assert(a4 != NULL);
      if XNN_UNPREDICTABLE(a4 != (const uint16_t*) zero) {
        a4 = (const uint16_t*) ((uintptr_t) a4 + a_offset);
      }
      const uint16_t* restrict a5 = (const uint16_t*) a[5];
      assert(a5 != NULL);
      if XNN_UNPREDICTABLE(a5 != (const uint16_t*) zero) {
        a5 = (const uint16_t*) ((uintptr_t) a5 + a_offset);
      }
      const uint16_t* restrict a6 = (const uint16_t*) a[6];
      assert(a6 != NULL);
      if XNN_UNPREDICTABLE(a6 != (const uint16_t*) zero) {
        a6 = (const uint16_t*) ((uintptr_t) a6 + a_offset);
      }
      const uint16_t* restrict a7 = (const uint16_t*) a[7];
      assert(a7 != NULL);
      if XNN_UNPREDICTABLE(a7 != (const uint16_t*) zero) {
        a7 = (const uint16_t*) ((uintptr_t) a7 + a_offset);
      }
      a += 8;

      size_t k = kc;
      do {
        const v128_t va0 = wasm_i16x8_splat(*a0);
        a0 += 1;
        const v128_t va1 = wasm_i16x8_splat(*a1);
        a1 += 1;
        const v128_t va2 = wasm_i16x8_splat(*a2);
        a2 += 1;
        const v128_t va3 = wasm_i16x8_splat(*a3);
        a3 += 1;
        const v128_t va4 = wasm_i16x8_splat(*a4);
        a4 += 1;
        const v128_t va5 = wasm_i16x8_splat(*a5);
        a5 += 1;
        const v128_t va6 = wasm_i16x8_splat(*a6);
        a6 += 1;
        const v128_t va7 = wasm_i16x8_splat(*a7);
        a7 += 1;

        const v128_t vb0 = wasm_v128_load(w);
        const v128_t vb1 = wasm_v128_load((const uint16_t*) w + 8);
        w = (const xnn_float16*) w + 16;

        vacc0x0 = wasm_f16x8_relaxed_madd(va0, vb0, vacc0x0);
        vacc1x0 = wasm_f16x8_relaxed_madd(va1, vb0, vacc1x0);
        vacc2x0 = wasm_f16x8_relaxed_madd(va2, vb0, vacc2x0);
        vacc3x0 = wasm_f16x8_relaxed_madd(va3, vb0, vacc3x0);
        vacc4x0 = wasm_f16x8_relaxed_madd(va4, vb0, vacc4x0);
        vacc5x0 = wasm_f16x8_relaxed_madd(va5, vb0, vacc5x0);
        vacc6x0 = wasm_f16x8_relaxed_madd(va6, vb0, vacc6x0);
        vacc7x0 = wasm_f16x8_relaxed_madd(va7, vb0, vacc7x0);
        vacc0x1 = wasm_f16x8_relaxed_madd(va0, vb1, vacc0x1);
        vacc1x1 = wasm_f16x8_relaxed_madd(va1, vb1, vacc1x1);
        vacc2x1 = wasm_f16x8_relaxed_madd(va2, vb1, vacc2x1);
        vacc3x1 = wasm_f16x8_relaxed_madd(va3, vb1, vacc3x1);
        vacc4x1 = wasm_f16x8_relaxed_madd(va4, vb1, vacc4x1);
        vacc5x1 = wasm_f16x8_relaxed_madd(va5, vb1, vacc5x1);
        vacc6x1 = wasm_f16x8_relaxed_madd(va6, vb1, vacc6x1);
        vacc7x1 = wasm_f16x8_relaxed_madd(va7, vb1, vacc7x1);

        k -= sizeof(uint16_t);
      } while (k != 0);
      p -= 8 * sizeof(void*);
    } while (p != 0);

    vacc0x0 = wasm_f16x8_pmax(vacc0x0, vmin);
    vacc1x0 = wasm_f16x8_pmax(vacc1x0, vmin);
    vacc2x0 = wasm_f16x8_pmax(vacc2x0, vmin);
    vacc3x0 = wasm_f16x8_pmax(vacc3x0, vmin);
    vacc4x0 = wasm_f16x8_pmax(vacc4x0, vmin);
    vacc5x0 = wasm_f16x8_pmax(vacc5x0, vmin);
    vacc6x0 = wasm_f16x8_pmax(vacc6x0, vmin);
    vacc7x0 = wasm_f16x8_pmax(vacc7x0, vmin);
    vacc0x1 = wasm_f16x8_pmax(vacc0x1, vmin);
    vacc1x1 = wasm_f16x8_pmax(vacc1x1, vmin);
    vacc2x1 = wasm_f16x8_pmax(vacc2x1, vmin);
    vacc3x1 = wasm_f16x8_pmax(vacc3x1, vmin);
    vacc4x1 = wasm_f16x8_pmax(vacc4x1, vmin);
    vacc5x1 = wasm_f16x8_pmax(vacc5x1, vmin);
    vacc6x1 = wasm_f16x8_pmax(vacc6x1, vmin);
    vacc7x1 = wasm_f16x8_pmax(vacc7x1, vmin);

    vacc0x0 = wasm_f16x8_pmin(vacc0x0, vmax);
    vacc1x0 = wasm_f16x8_pmin(vacc1x0, vmax);
    vacc2x0 = wasm_f16x8_pmin(vacc2x0, vmax);
    vacc3x0 = wasm_f16x8_pmin(vacc3x0, vmax);
    vacc4x0 = wasm_f16x8_pmin(vacc4x0, vmax);
    vacc5x0 = wasm_f16x8_pmin(vacc5x0, vmax);
    vacc6x0 = wasm_f16x8_pmin(vacc6x0, vmax);
    vacc7x0 = wasm_f16x8_pmin(vacc7x0, vmax);
    vacc0x1 = wasm_f16x8_pmin(vacc0x1, vmax);
    vacc1x1 = wasm_f16x8_pmin(vacc1x1, vmax);
    vacc2x1 = wasm_f16x8_pmin(vacc2x1, vmax);
    vacc3x1 = wasm_f16x8_pmin(vacc3x1, vmax);
    vacc4x1 = wasm_f16x8_pmin(vacc4x1, vmax);
    vacc5x1 = wasm_f16x8_pmin(vacc5x1, vmax);
    vacc6x1 = wasm_f16x8_pmin(vacc6x1, vmax);
    vacc7x1 = wasm_f16x8_pmin(vacc7x1, vmax);

    if XNN_LIKELY(nc >= 16) {
      wasm_v128_store(c7, vacc7x0);
      wasm_v128_store(c7 + 8, vacc7x1);
      c7 = (uint16_t*) ((uintptr_t) c7 + cn_stride);
      wasm_v128_store(c6, vacc6x0);
      wasm_v128_store(c6 + 8, vacc6x1);
      c6 = (uint16_t*) ((uintptr_t) c6 + cn_stride);
      wasm_v128_store(c5, vacc5x0);
      wasm_v128_store(c5 + 8, vacc5x1);
      c5 = (uint16_t*) ((uintptr_t) c5 + cn_stride);
      wasm_v128_store(c4, vacc4x0);
      wasm_v128_store(c4 + 8, vacc4x1);
      c4 = (uint16_t*) ((uintptr_t) c4 + cn_stride);
      wasm_v128_store(c3, vacc3x0);
      wasm_v128_store(c3 + 8, vacc3x1);
      c3 = (uint16_t*) ((uintptr_t) c3 + cn_stride);
      wasm_v128_store(c2, vacc2x0);
      wasm_v128_store(c2 + 8, vacc2x1);
      c2 = (uint16_t*) ((uintptr_t) c2 + cn_stride);
      wasm_v128_store(c1, vacc1x0);
      wasm_v128_store(c1 + 8, vacc1x1);
      c1 = (uint16_t*) ((uintptr_t) c1 + cn_stride);
      wasm_v128_store(c0, vacc0x0);
      wasm_v128_store(c0 + 8, vacc0x1);
      c0 = (uint16_t*) ((uintptr_t) c0 + cn_stride);

      a = (const xnn_float16**restrict) ((uintptr_t) a - ks);

      nc -= 16;
    } else {
      v128_t vh7x0 = vacc7x0;
      v128_t vh6x0 = vacc6x0;
      v128_t vh5x0 = vacc5x0;
      v128_t vh4x0 = vacc4x0;
      v128_t vh3x0 = vacc3x0;
      v128_t vh2x0 = vacc2x0;
      v128_t vh1x0 = vacc1x0;
      v128_t vh0x0 = vacc0x0;
      if (nc & 8) {
        wasm_v128_store(c7, vh7x0);
        wasm_v128_store(c6, vh6x0);
        wasm_v128_store(c5, vh5x0);
        wasm_v128_store(c4, vh4x0);
        wasm_v128_store(c3, vh3x0);
        wasm_v128_store(c2, vh2x0);
        wasm_v128_store(c1, vh1x0);
        wasm_v128_store(c0, vh0x0);

        vh7x0 = vacc7x1;
        vh6x0 = vacc6x1;
        vh5x0 = vacc5x1;
        vh4x0 = vacc4x1;
        vh3x0 = vacc3x1;
        vh2x0 = vacc2x1;
        vh1x0 = vacc1x1;
        vh0x0 = vacc0x1;

        c7 += 8;
        c6 += 8;
        c5 += 8;
        c4 += 8;
        c3 += 8;
        c2 += 8;
        c1 += 8;
        c0 += 8;
      }
      if (nc & 4) {
        wasm_v128_store64_lane(c7, vh7x0, 0);
        wasm_v128_store64_lane(c6, vh6x0, 0);
        wasm_v128_store64_lane(c5, vh5x0, 0);
        wasm_v128_store64_lane(c4, vh4x0, 0);
        wasm_v128_store64_lane(c3, vh3x0, 0);
        wasm_v128_store64_lane(c2, vh2x0, 0);
        wasm_v128_store64_lane(c1, vh1x0, 0);
        wasm_v128_store64_lane(c0, vh0x0, 0);

        vh7x0 = wasm_i64x2_shuffle(vh7x0, vh7x0, 1, 1);
        vh6x0 = wasm_i64x2_shuffle(vh6x0, vh6x0, 1, 1);
        vh5x0 = wasm_i64x2_shuffle(vh5x0, vh5x0, 1, 1);
        vh4x0 = wasm_i64x2_shuffle(vh4x0, vh4x0, 1, 1);
        vh3x0 = wasm_i64x2_shuffle(vh3x0, vh3x0, 1, 1);
        vh2x0 = wasm_i64x2_shuffle(vh2x0, vh2x0, 1, 1);
        vh1x0 = wasm_i64x2_shuffle(vh1x0, vh1x0, 1, 1);
        vh0x0 = wasm_i64x2_shuffle(vh0x0, vh0x0, 1, 1);

        c7 += 4;
        c6 += 4;
        c5 += 4;
        c4 += 4;
        c3 += 4;
        c2 += 4;
        c1 += 4;
        c0 += 4;
      }
      if (nc & 2) {
        wasm_v128_store32_lane(c7, vh7x0, 0);
        wasm_v128_store32_lane(c6, vh6x0, 0);
        wasm_v128_store32_lane(c5, vh5x0, 0);
        wasm_v128_store32_lane(c4, vh4x0, 0);
        wasm_v128_store32_lane(c3, vh3x0, 0);
        wasm_v128_store32_lane(c2, vh2x0, 0);
        wasm_v128_store32_lane(c1, vh1x0, 0);
        wasm_v128_store32_lane(c0, vh0x0, 0);

        vh7x0 = wasm_i32x4_shuffle(vh7x0, vh7x0, 1, 2, 3, 1);
        vh6x0 = wasm_i32x4_shuffle(vh6x0, vh6x0, 1, 2, 3, 1);
        vh5x0 = wasm_i32x4_shuffle(vh5x0, vh5x0, 1, 2, 3, 1);
        vh4x0 = wasm_i32x4_shuffle(vh4x0, vh4x0, 1, 2, 3, 1);
        vh3x0 = wasm_i32x4_shuffle(vh3x0, vh3x0, 1, 2, 3, 1);
        vh2x0 = wasm_i32x4_shuffle(vh2x0, vh2x0, 1, 2, 3, 1);
        vh1x0 = wasm_i32x4_shuffle(vh1x0, vh1x0, 1, 2, 3, 1);
        vh0x0 = wasm_i32x4_shuffle(vh0x0, vh0x0, 1, 2, 3, 1);

        c7 += 2;
        c6 += 2;
        c5 += 2;
        c4 += 2;
        c3 += 2;
        c2 += 2;
        c1 += 2;
        c0 += 2;
      }
      if (nc & 1) {
        wasm_v128_store16_lane(c7, vh7x0, 0);
        wasm_v128_store16_lane(c6, vh6x0, 0);
        wasm_v128_store16_lane(c5, vh5x0, 0);
        wasm_v128_store16_lane(c4, vh4x0, 0);
        wasm_v128_store16_lane(c3, vh3x0, 0);
        wasm_v128_store16_lane(c2, vh2x0, 0);
        wasm_v128_store16_lane(c1, vh1x0, 0);
        wasm_v128_store16_lane(c0, vh0x0, 0);
      }

      nc = 0;
    }
  } while (nc != 0);
}
