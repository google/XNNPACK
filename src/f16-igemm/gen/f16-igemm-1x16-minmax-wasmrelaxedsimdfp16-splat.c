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

void xnn_f16_igemm_minmax_ukernel_1x16__wasmrelaxedsimdfp16_splat(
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
  assert(mr <= 1);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(uint16_t) == 0);
  assert(ks != 0);
  assert(ks % (1 * sizeof(void*)) == 0);
  assert(a_offset % sizeof(uint16_t) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  uint16_t* c0 = (uint16_t*) c;

  const v128_t vmin = wasm_v128_load16_splat(&params->scalar.min);
  const v128_t vmax = wasm_v128_load16_splat(&params->scalar.max);


  do {
    v128_t vacc0x0 = wasm_v128_load(w);
    v128_t vacc0x1 = wasm_v128_load((const uint16_t*) w + 8);
    w = (const xnn_float16*) w + 16;

    size_t p = ks;
    do {
      const uint16_t* restrict a0 = (const uint16_t*) a[0];
      assert(a0 != NULL);
      if XNN_UNPREDICTABLE(a0 != (const uint16_t*) zero) {
        a0 = (const uint16_t*) ((uintptr_t) a0 + a_offset);
      }
      a += 1;

      size_t k = kc;
      do {
        const v128_t va0 = wasm_i16x8_splat(*a0);
        a0 += 1;

        const v128_t vb0 = wasm_v128_load(w);
        const v128_t vb1 = wasm_v128_load((const uint16_t*) w + 8);
        w = (const xnn_float16*) w + 16;

        vacc0x0 = wasm_f16x8_relaxed_madd(va0, vb0, vacc0x0);
        vacc0x1 = wasm_f16x8_relaxed_madd(va0, vb1, vacc0x1);

        k -= sizeof(uint16_t);
      } while (k != 0);
      p -= 1 * sizeof(void*);
    } while (p != 0);

    vacc0x0 = wasm_f16x8_pmax(vacc0x0, vmin);
    vacc0x1 = wasm_f16x8_pmax(vacc0x1, vmin);

    vacc0x0 = wasm_f16x8_pmin(vacc0x0, vmax);
    vacc0x1 = wasm_f16x8_pmin(vacc0x1, vmax);

    if XNN_LIKELY(nc >= 16) {
      wasm_v128_store(c0, vacc0x0);
      wasm_v128_store(c0 + 8, vacc0x1);
      c0 = (uint16_t*) ((uintptr_t) c0 + cn_stride);

      a = (const xnn_float16**restrict) ((uintptr_t) a - ks);

      nc -= 16;
    } else {
      v128_t vh0x0 = vacc0x0;
      if (nc & 8) {
        wasm_v128_store(c0, vh0x0);

        vh0x0 = vacc0x1;

        c0 += 8;
      }
      if (nc & 4) {
        wasm_v128_store64_lane(c0, vh0x0, 0);

        vh0x0 = wasm_i64x2_shuffle(vh0x0, vh0x0, 1, 1);

        c0 += 4;
      }
      if (nc & 2) {
        wasm_v128_store32_lane(c0, vh0x0, 0);

        vh0x0 = wasm_i32x4_shuffle(vh0x0, vh0x0, 1, 2, 3, 1);

        c0 += 2;
      }
      if (nc & 1) {
        wasm_v128_store16_lane(c0, vh0x0, 0);
      }

      nc = 0;
    }
  } while (nc != 0);
}
