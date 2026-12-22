// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-rsum2/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.


#include <assert.h>
#include <riscv_vector.h>
#include "src/xnnpack/common.h"
#include "src/xnnpack/reduce.h"


void xnn_f16_f32acc_rsum2_ukernel__rvvfp16arith_u2v(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  batch >>= XNN_LOG2_SIZEOF_FLOAT16;
  vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.f, __riscv_vsetvlmax_e32m1());
  size_t vlmax = __riscv_vsetvl_e32m4(batch);
  vfloat32m4_t vsum2 = __riscv_vfmv_v_f_f32m4(0.f, vlmax);

  do {
    size_t vl = __riscv_vsetvl_e16m2(batch); batch -= vl;

    vfloat16m2_t vinput = __riscv_vle16_v_f16m2(input, vl); input += vl;

    vsum2 = __riscv_vfwmacc_vv_f32m4_tu(vsum2, vinput, vinput, vl);

  } while (batch > 0);

  vfloat32m1_t vred = __riscv_vfredosum(vsum2, vzero, vlmax);
  const float vscale = params->scalar.scale;
  *output += __riscv_vfmv_f_s_f32m1_f32(vred) * vscale;
}
