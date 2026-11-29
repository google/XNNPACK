// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.


#include <assert.h>
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

void xnn_bf16_f32acc_rsum2_ukernel__rvv_u2v(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  size_t n = batch >> 1;
  const vfloat32m1_t vzero =
      __riscv_vfmv_v_f_f32m1(0.0f, __riscv_vsetvlmax_e32m1());
  const size_t vlmax_full = __riscv_vsetvlmax_e16m2();
  const size_t chunk_elems = 256 * vlmax_full;
  double total = 0.0;

  while (n != 0) {
    size_t chunk = n < chunk_elems ? n : chunk_elems;
    n -= chunk;
    const size_t vlmax = __riscv_vsetvl_e32m4(chunk);
    vfloat32m4_t vsum2 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    do {
      const size_t vl = __riscv_vsetvl_e16m2(chunk);
      chunk -= vl;
      const vuint16m2_t vraw = __riscv_vle16_v_u16m2(i, vl);
      i += vl;
      const vuint32m4_t vu32 = __riscv_vsll_vx_u32m4(
          __riscv_vwcvtu_x_x_v_u32m4(vraw, vl), 16, vl);
      const vfloat32m4_t vf32 =
          __riscv_vreinterpret_v_u32m4_f32m4(vu32);
      vsum2 = __riscv_vfmacc_vv_f32m4_tu(vsum2, vf32, vf32, vl);
    } while (chunk != 0);
    const vfloat32m1_t vred = __riscv_vfredosum_vs_f32m4_f32m1(vsum2, vzero, vlmax);
    total += (double) __riscv_vfmv_f_s_f32m1_f32(vred);
  }

  *output += (float) (total * (double) params->scalar.scale);
}
