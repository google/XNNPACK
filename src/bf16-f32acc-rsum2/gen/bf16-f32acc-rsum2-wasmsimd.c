// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/wasmsimd.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

static XNN_INLINE float reduce_add_f32x4(v128_t v) {
  v = wasm_f32x4_add(v, wasm_v64x2_shuffle(v, v, 1, 1));
  v = wasm_f32x4_add(v, wasm_v32x4_shuffle(v, v, 1, 1, 1, 1));
  return wasm_f32x4_extract_lane(v, 0);
}


void xnn_bf16_f32acc_rsum2_ukernel__wasmsimd_u8(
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
  const size_t chunk_bytes = 4096;
  while (batch >= 8 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (8 * sizeof(uint16_t));
    batch -= chunk;

    v128_t vacc0 = wasm_f32x4_const_splat(0.0f);
    for (; chunk != 0; chunk -= 8 * sizeof(uint16_t)) {
      const v128_t vb0 = wasm_v128_load(i + 0);
      i += 8;

      const v128_t vlo0 = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb0), 16);
      const v128_t vhi0 = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb0), 16);
      vacc0 = wasm_f32x4_add(vacc0, wasm_f32x4_mul(vlo0, vlo0));
      vacc0 = wasm_f32x4_add(vacc0, wasm_f32x4_mul(vhi0, vhi0));
    }
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    v128_t vacc = wasm_f32x4_const_splat(0.0f);
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const v128_t vb = wasm_v128_load(tail);
      const v128_t vlo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb), 16);
      const v128_t vhi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb), 16);
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vlo, vlo));
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vhi, vhi));
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__wasmsimd_u16_acc2(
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

    v128_t vacc0 = wasm_f32x4_const_splat(0.0f);
    v128_t vacc1 = wasm_f32x4_const_splat(0.0f);
    for (; chunk != 0; chunk -= 16 * sizeof(uint16_t)) {
      const v128_t vb0 = wasm_v128_load(i + 0);
      const v128_t vb1 = wasm_v128_load(i + 8);
      i += 16;

      const v128_t vlo0 = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb0), 16);
      const v128_t vhi0 = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb0), 16);
      vacc0 = wasm_f32x4_add(vacc0, wasm_f32x4_mul(vlo0, vlo0));
      vacc0 = wasm_f32x4_add(vacc0, wasm_f32x4_mul(vhi0, vhi0));
      const v128_t vlo1 = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb1), 16);
      const v128_t vhi1 = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb1), 16);
      vacc1 = wasm_f32x4_add(vacc1, wasm_f32x4_mul(vlo1, vlo1));
      vacc1 = wasm_f32x4_add(vacc1, wasm_f32x4_mul(vhi1, vhi1));
    }
    vacc0 = wasm_f32x4_add(vacc0, vacc1);
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    v128_t vacc = wasm_f32x4_const_splat(0.0f);
    if (batch >= 8 * sizeof(uint16_t)) {
      const v128_t vb = wasm_v128_load(i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const v128_t vlo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb), 16);
      const v128_t vhi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb), 16);
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vlo, vlo));
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vhi, vhi));
    }
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const v128_t vb = wasm_v128_load(tail);
      const v128_t vlo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb), 16);
      const v128_t vhi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb), 16);
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vlo, vlo));
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vhi, vhi));
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__wasmsimd_u32_acc4(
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

    v128_t vacc0 = wasm_f32x4_const_splat(0.0f);
    v128_t vacc1 = wasm_f32x4_const_splat(0.0f);
    v128_t vacc2 = wasm_f32x4_const_splat(0.0f);
    v128_t vacc3 = wasm_f32x4_const_splat(0.0f);
    for (; chunk != 0; chunk -= 32 * sizeof(uint16_t)) {
      const v128_t vb0 = wasm_v128_load(i + 0);
      const v128_t vb1 = wasm_v128_load(i + 8);
      const v128_t vb2 = wasm_v128_load(i + 16);
      const v128_t vb3 = wasm_v128_load(i + 24);
      i += 32;

      const v128_t vlo0 = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb0), 16);
      const v128_t vhi0 = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb0), 16);
      vacc0 = wasm_f32x4_add(vacc0, wasm_f32x4_mul(vlo0, vlo0));
      vacc0 = wasm_f32x4_add(vacc0, wasm_f32x4_mul(vhi0, vhi0));
      const v128_t vlo1 = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb1), 16);
      const v128_t vhi1 = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb1), 16);
      vacc1 = wasm_f32x4_add(vacc1, wasm_f32x4_mul(vlo1, vlo1));
      vacc1 = wasm_f32x4_add(vacc1, wasm_f32x4_mul(vhi1, vhi1));
      const v128_t vlo2 = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb2), 16);
      const v128_t vhi2 = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb2), 16);
      vacc2 = wasm_f32x4_add(vacc2, wasm_f32x4_mul(vlo2, vlo2));
      vacc2 = wasm_f32x4_add(vacc2, wasm_f32x4_mul(vhi2, vhi2));
      const v128_t vlo3 = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb3), 16);
      const v128_t vhi3 = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb3), 16);
      vacc3 = wasm_f32x4_add(vacc3, wasm_f32x4_mul(vlo3, vlo3));
      vacc3 = wasm_f32x4_add(vacc3, wasm_f32x4_mul(vhi3, vhi3));
    }
    vacc0 = wasm_f32x4_add(vacc0, vacc2);
    vacc1 = wasm_f32x4_add(vacc1, vacc3);
    vacc0 = wasm_f32x4_add(vacc0, vacc1);
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    v128_t vacc = wasm_f32x4_const_splat(0.0f);
    if (batch >= 8 * sizeof(uint16_t)) {
      const v128_t vb = wasm_v128_load(i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const v128_t vlo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb), 16);
      const v128_t vhi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb), 16);
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vlo, vlo));
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vhi, vhi));
    }
    if (batch >= 8 * sizeof(uint16_t)) {
      const v128_t vb = wasm_v128_load(i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const v128_t vlo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb), 16);
      const v128_t vhi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb), 16);
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vlo, vlo));
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vhi, vhi));
    }
    if (batch >= 8 * sizeof(uint16_t)) {
      const v128_t vb = wasm_v128_load(i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const v128_t vlo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb), 16);
      const v128_t vhi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb), 16);
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vlo, vlo));
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vhi, vhi));
    }
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const v128_t vb = wasm_v128_load(tail);
      const v128_t vlo = wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(vb), 16);
      const v128_t vhi = wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(vb), 16);
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vlo, vlo));
      vacc = wasm_f32x4_add(vacc, wasm_f32x4_mul(vhi, vhi));
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}
