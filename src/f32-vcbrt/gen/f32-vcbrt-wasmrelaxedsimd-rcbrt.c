// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-vcbrt/wasmsimd-rcbrt.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/simd/f32-wasmrelaxedsimd.h"
#include "src/xnnpack/vunary.h"


void xnn_f32_vcbrt_ukernel__wasmrelaxedsimd_rcbrt_u4(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* unused_params)
{
  const float* input = (const float*) input_ptr;
  float* output = (float*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(float) == 0);
  assert(input != NULL);
  assert(output != NULL);

  // Kahan reciprocal cube root seed + 2 Newton-Raphson iterations + residual
  // finalizer (max error <= 1 ULP across all finite FP32 values, FTZ/DAZ-safe).
  // XNN_FORCE_REALIZATION prevents Clang/V8 from re-materializing v128.const
  // inside the inner loop.
  const v128_t vsign_mask = wasm_f32x4_const_splat(-0.0f);
  const v128_t vexp_mask = wasm_i32x4_const_splat(0x7F800000);
  const v128_t vone = wasm_f32x4_const_splat(1.0f);
  const v128_t vzero = wasm_f32x4_const_splat(0.0f);
  const v128_t vkahan_magic = wasm_i32x4_const_splat(0x54a21d2a);
  const v128_t vkahan_mul = wasm_i32x4_const_splat(0x2AAB);
  const v128_t vthird = wasm_f32x4_const_splat(1.0f / 3.0f);
  const v128_t vfour_thirds = wasm_f32x4_const_splat(4.0f / 3.0f);
  const v128_t vtwo_thirds = wasm_f32x4_const_splat(2.0f / 3.0f);
  const v128_t vsub_unscale = wasm_i32x4_const_splat(0x2A800000);  // 2^-42.
  XNN_FORCE_REALIZATION(vsign_mask);
  XNN_FORCE_REALIZATION(vexp_mask);
  XNN_FORCE_REALIZATION(vone);
  XNN_FORCE_REALIZATION(vzero);
  XNN_FORCE_REALIZATION(vkahan_magic);
  XNN_FORCE_REALIZATION(vkahan_mul);
  XNN_FORCE_REALIZATION(vthird);
  XNN_FORCE_REALIZATION(vfour_thirds);
  XNN_FORCE_REALIZATION(vtwo_thirds);
  XNN_FORCE_REALIZATION(vsub_unscale);

  for (; batch >= 4 * sizeof(float); batch -= 4 * sizeof(float)) {
    const v128_t vx = wasm_v128_load(input);
    input += 4;

    const v128_t vax = wasm_f32x4_abs(vx);
    const v128_t vexp_bits = wasm_v128_and(vax, vexp_mask);
    const v128_t vis_sub = wasm_i32x4_eq(vexp_bits, vzero);
    const v128_t vxs_sub = wasm_f32x4_sub(wasm_v128_or(vax, vone), vone);
    const v128_t vxs = wasm_v128_bitselect(vxs_sub, vax, vis_sub);
    const v128_t vxs3 = wasm_f32x4_mul(vxs, vthird);
    v128_t vr = wasm_i32x4_sub(vkahan_magic, wasm_i32x4_mul(wasm_u32x4_shr(vxs, 15), vkahan_mul));
    vr = wasm_f32x4_mul(vr, xnn_fnmadd_f32(wasm_f32x4_mul(vxs3, vr), wasm_f32x4_mul(vr, vr), vfour_thirds));
    vr = wasm_f32x4_mul(vr, xnn_fnmadd_f32(wasm_f32x4_mul(vxs3, vr), wasm_f32x4_mul(vr, vr), vfour_thirds));
    const v128_t vy0 = wasm_f32x4_mul(wasm_f32x4_mul(vr, vr), vxs);
    const v128_t verr = xnn_fmsub_f32(vy0, vr, vone);
    v128_t vy = xnn_fnmadd_f32(wasm_f32x4_mul(vy0, vtwo_thirds), verr, vy0);
    vy = wasm_f32x4_mul(vy, wasm_v128_bitselect(vsub_unscale, vone, vis_sub));
    const v128_t vis_special = wasm_v128_or(wasm_i32x4_eq(vxs, vzero), wasm_i32x4_eq(vexp_bits, vexp_mask));
    vy = wasm_v128_bitselect(vx, wasm_v128_bitselect(vax, vy, vis_special), vsign_mask);

    wasm_v128_store(output, vy);
    output += 4;
  }
  if XNN_UNLIKELY(batch != 0) {
    const v128_t vx = xnn_load_tail_f32(input, batch >> XNN_LOG2_SIZEOF_FLOAT);

    const v128_t vax = wasm_f32x4_abs(vx);
    const v128_t vexp_bits = wasm_v128_and(vax, vexp_mask);
    const v128_t vis_sub = wasm_i32x4_eq(vexp_bits, vzero);
    const v128_t vxs_sub = wasm_f32x4_sub(wasm_v128_or(vax, vone), vone);
    const v128_t vxs = wasm_v128_bitselect(vxs_sub, vax, vis_sub);
    const v128_t vxs3 = wasm_f32x4_mul(vxs, vthird);
    v128_t vr = wasm_i32x4_sub(vkahan_magic, wasm_i32x4_mul(wasm_u32x4_shr(vxs, 15), vkahan_mul));
    vr = wasm_f32x4_mul(vr, xnn_fnmadd_f32(wasm_f32x4_mul(vxs3, vr), wasm_f32x4_mul(vr, vr), vfour_thirds));
    vr = wasm_f32x4_mul(vr, xnn_fnmadd_f32(wasm_f32x4_mul(vxs3, vr), wasm_f32x4_mul(vr, vr), vfour_thirds));
    const v128_t vy0 = wasm_f32x4_mul(wasm_f32x4_mul(vr, vr), vxs);
    const v128_t verr = xnn_fmsub_f32(vy0, vr, vone);
    v128_t vy = xnn_fnmadd_f32(wasm_f32x4_mul(vy0, vtwo_thirds), verr, vy0);
    vy = wasm_f32x4_mul(vy, wasm_v128_bitselect(vsub_unscale, vone, vis_sub));
    const v128_t vis_special = wasm_v128_or(wasm_i32x4_eq(vxs, vzero), wasm_i32x4_eq(vexp_bits, vexp_mask));
    vy = wasm_v128_bitselect(vx, wasm_v128_bitselect(vax, vy, vis_special), vsign_mask);

    xnn_store_tail_f32(output, vy, batch >> XNN_LOG2_SIZEOF_FLOAT);
  }
}
