// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-vhswish/simd.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/simd/f16-wasmrelaxedsimd.h"
#include "src/xnnpack/vunary.h"


void xnn_f16_vhswish_ukernel__wasmrelaxedsimdfp16_u8(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const struct xnn_f16_default_params* restrict params)
{
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input_ptr != NULL);
  assert(output_ptr != NULL);

  const xnn_float16* input = (const xnn_float16*) input_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;

  XNN_SIMD_CONST_F16_FROM_INT16(vsixth, 0x3155);
  XNN_SIMD_CONST_F16_FROM_INT16(vthree, 0x4200);
  XNN_SIMD_CONST_F16_FROM_INT16(vsix, 0x4600);
  XNN_SIMD_CONST_F16_FROM_INT16(vzero, 0x0000);

  for (; batch >= xnn_simd_bytes_f16; batch -= xnn_simd_bytes_f16) {
    const xnn_simd_f16_t vx = xnn_loadu_f16(input);
    input += xnn_simd_size_f16;
    xnn_simd_f16_t vacc = xnn_add_f16(vx, vthree);
    const xnn_simd_f16_t vx_scaled = xnn_mul_f16(vx, vsixth);
    vacc = xnn_max_f16(vacc, vzero);
    vacc = xnn_min_f16(vacc, vsix);
    vacc = xnn_mul_f16(vacc, vx_scaled);
    xnn_storeu_f16(output, vacc);
    output += xnn_simd_size_f16;
  }

  if XNN_UNLIKELY(batch != 0) {
    const size_t num_elements = batch / sizeof(xnn_float16);
    const xnn_simd_f16_t vx = xnn_load_tail_f16(input, num_elements);
    xnn_simd_f16_t vacc = xnn_add_f16(vx, vthree);
    const xnn_simd_f16_t vx_scaled = xnn_mul_f16(vx, vsixth);
    vacc = xnn_max_f16(vacc, vzero);
    vacc = xnn_min_f16(vacc, vsix);
    vacc = xnn_mul_f16(vacc, vx_scaled);
    xnn_store_tail_f16(output, vacc, num_elements);
  }
}
