// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-rsum2/wasmsimd.c.in
//   Generator: tools/xngen
//
// Copyright 2027 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"
#include "src/xnnpack/simd/f32-wasmsimd.h"

static XNN_INLINE xnn_simd_f32_t accumulate_f16x8(
    xnn_simd_f32_t acc, const xnn_float16* input) {
  // As in f16-f32-vcvt, but squaring lets us discard the sign bits.
  const v128_t vh = wasm_v128_and(wasm_v128_load(input), wasm_u16x8_const_splat(0x7FFF));
  const v128_t vlo = wasm_i16x8_shl(vh, 13);
  const v128_t vhi = wasm_i16x8_add(wasm_u16x8_shr(vh, 3), wasm_u16x8_const_splat(0x7000));
  const v128_t vmagic = wasm_u16x8_const_splat(0x3F00);
  const v128_t vmask = wasm_i16x8_gt(vh, wasm_u16x8_const_splat(0x03FF));
  const v128_t vnorm_lo = wasm_f32x4_mul(
      wasm_i16x8_shuffle(vlo, vhi, 0, 8, 1, 9, 2, 10, 3, 11), wasm_f32x4_const_splat(0x1.0p-112f));
  const v128_t vdenorm_lo = wasm_f32x4_sub(
      wasm_i16x8_shuffle(vh, vmagic, 0, 8, 1, 9, 2, 10, 3, 11), wasm_f32x4_const_splat(0.5f));
  const v128_t vmask_lo = wasm_i16x8_shuffle(vmask, vmask, 0, 8, 1, 9, 2, 10, 3, 11);
  const v128_t vf_lo = wasm_v128_bitselect(vnorm_lo, vdenorm_lo, vmask_lo);
  const v128_t vnorm_hi = wasm_f32x4_mul(
      wasm_i16x8_shuffle(vlo, vhi, 4, 12, 5, 13, 6, 14, 7, 15), wasm_f32x4_const_splat(0x1.0p-112f));
  const v128_t vdenorm_hi = wasm_f32x4_sub(
      wasm_i16x8_shuffle(vh, vmagic, 4, 12, 5, 13, 6, 14, 7, 15), wasm_f32x4_const_splat(0.5f));
  const v128_t vmask_hi = wasm_i16x8_shuffle(vmask, vmask, 4, 12, 5, 13, 6, 14, 7, 15);
  const v128_t vf_hi = wasm_v128_bitselect(vnorm_hi, vdenorm_hi, vmask_hi);
  acc = xnn_fmadd_f32(vf_lo, vf_lo, acc);
  return xnn_fmadd_f32(vf_hi, vf_hi, acc);
}

void xnn_f16_f32acc_rsum2_ukernel__wasmsimd_u32_acc4(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* restrict params_ptr) {
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params =
      (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  xnn_simd_f32_t vacc0 = xnn_zero_f32();
  xnn_simd_f32_t vacc1 = xnn_zero_f32();
  xnn_simd_f32_t vacc2 = xnn_zero_f32();
  xnn_simd_f32_t vacc3 = xnn_zero_f32();
  for (; batch >= 32 * sizeof(xnn_float16);
       batch -= 32 * sizeof(xnn_float16)) {
    vacc0 = accumulate_f16x8(vacc0, input + 0);
    vacc1 = accumulate_f16x8(vacc1, input + 8);
    vacc2 = accumulate_f16x8(vacc2, input + 16);
    vacc3 = accumulate_f16x8(vacc3, input + 24);
    input += 32;
  }
  vacc0 = xnn_add_f32(vacc0, vacc2);
  vacc1 = xnn_add_f32(vacc1, vacc3);
  vacc0 = xnn_add_f32(vacc0, vacc1);
  for (; batch >= 8 * sizeof(xnn_float16); batch -= 8 * sizeof(xnn_float16)) {
    vacc0 = accumulate_f16x8(vacc0, input);
    input += 8;
  }
  float total = xnn_reduce_add_f32(vacc0);
  for (; batch != 0; batch -= sizeof(xnn_float16)) {
    const float x = xnn_float16_to_float(*input++);
    total += x * x;
  }
  *output += total * params->scalar.scale;
}
