// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-rminmax/wasmsimd.c.in
//   Generator: tools/xngen
//
// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>

#include <wasm_simd128.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/reduce.h"


void xnn_f32_rminmax_ukernel__wasmrelaxedsimd_minmax_u32_acc4(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* restrict params)
{
  const float* input = (const float*) input_ptr;
  float* output = (float*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(float) == 0);
  assert(input != NULL);
  assert(output != NULL);

  v128_t vmin0 = wasm_v128_load32_splat(output);
  v128_t vmax0 = wasm_v128_load32_splat(output + 1);
  v128_t vmin1 = vmin0;
  v128_t vmax1 = vmax0;
  v128_t vmin2 = vmin0;
  v128_t vmax2 = vmax0;
  v128_t vmin3 = vmin0;
  v128_t vmax3 = vmax0;
  for (; batch >= 32 * sizeof(float); batch -= 32 * sizeof(float)) {
    const v128_t vt0 = wasm_v128_load(input);
    const v128_t vt1 = wasm_v128_load(input + 4);
    const v128_t vt2 = wasm_v128_load(input + 8);
    const v128_t vt3 = wasm_v128_load(input + 12);
    const v128_t vt4 = wasm_v128_load(input + 16);
    const v128_t vt5 = wasm_v128_load(input + 20);
    const v128_t vt6 = wasm_v128_load(input + 24);
    const v128_t vt7 = wasm_v128_load(input + 28);
    input += 32;

    vmin0 = wasm_f32x4_relaxed_min(vmin0, vt0);
    vmin1 = wasm_f32x4_relaxed_min(vmin1, vt1);
    vmin2 = wasm_f32x4_relaxed_min(vmin2, vt2);
    vmin3 = wasm_f32x4_relaxed_min(vmin3, vt3);
    vmin0 = wasm_f32x4_relaxed_min(vmin0, vt4);
    vmin1 = wasm_f32x4_relaxed_min(vmin1, vt5);
    vmin2 = wasm_f32x4_relaxed_min(vmin2, vt6);
    vmin3 = wasm_f32x4_relaxed_min(vmin3, vt7);
    vmax0 = wasm_f32x4_relaxed_max(vmax0, vt0);
    vmax1 = wasm_f32x4_relaxed_max(vmax1, vt1);
    vmax2 = wasm_f32x4_relaxed_max(vmax2, vt2);
    vmax3 = wasm_f32x4_relaxed_max(vmax3, vt3);
    vmax0 = wasm_f32x4_relaxed_max(vmax0, vt4);
    vmax1 = wasm_f32x4_relaxed_max(vmax1, vt5);
    vmax2 = wasm_f32x4_relaxed_max(vmax2, vt6);
    vmax3 = wasm_f32x4_relaxed_max(vmax3, vt7);
  }
  vmin0 = wasm_f32x4_relaxed_min(vmin0, vmin1);
  vmax0 = wasm_f32x4_relaxed_max(vmax0, vmax1);
  vmin2 = wasm_f32x4_relaxed_min(vmin2, vmin3);
  vmax2 = wasm_f32x4_relaxed_max(vmax2, vmax3);
  vmin0 = wasm_f32x4_relaxed_min(vmin0, vmin2);
  vmax0 = wasm_f32x4_relaxed_max(vmax0, vmax2);
  for (; batch >= 4 * sizeof(float); batch -= 4 * sizeof(float)) {
    const v128_t vt = wasm_v128_load(input);
    input += 4;

    vmin0 = wasm_f32x4_relaxed_min(vmin0, vt);
    vmax0 = wasm_f32x4_relaxed_max(vmax0, vt);
  }
  vmin0 = wasm_f32x4_relaxed_min(vmin0, wasm_v64x2_shuffle(vmin0, vmin0, 1, 1));
  vmax0 = wasm_f32x4_relaxed_max(vmax0, wasm_v64x2_shuffle(vmax0, vmax0, 1, 1));
  if XNN_UNLIKELY(batch & (2 * sizeof(float))) {
    const v128_t vt = wasm_v128_load64_zero(input);
    input += 2;
    vmin0 = wasm_f32x4_relaxed_min(vmin0, vt);
    vmax0 = wasm_f32x4_relaxed_max(vmax0, vt);
  }
  vmin0 = wasm_f32x4_relaxed_min(vmin0, wasm_v32x4_shuffle(vmin0, vmin0, 1, 1, 1, 1));
  vmax0 = wasm_f32x4_relaxed_max(vmax0, wasm_v32x4_shuffle(vmax0, vmax0, 1, 1, 1, 1));
  if XNN_UNLIKELY(batch & (1 * sizeof(float))) {
    const v128_t vt = wasm_v128_load32_zero(input);
    vmin0 = wasm_f32x4_relaxed_min(vmin0, vt);
    vmax0 = wasm_f32x4_relaxed_max(vmax0, vt);
  }
  wasm_v128_store32_lane(output, vmin0, 0);
  wasm_v128_store32_lane(output + 1, vmax0, 0);
}
