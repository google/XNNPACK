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


void xnn_f16_f32acc_rsum2_ukernel__rvvfp16arith_unordered_u4v(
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
  const size_t vlmax = __riscv_vsetvlmax_e16m4();
  vfloat32m1_t vred;
  if (XNN_LIKELY(batch >= vlmax)) {
    const vfloat16m4_t vinput0 = __riscv_vle16_v_f16m4(input, vlmax);
    input += vlmax;
    vfloat32m8_t vacc0 = __riscv_vfwmul_vv_f32m8(vinput0, vinput0, vlmax);
    batch -= vlmax;
    for (; batch >= vlmax; batch -= vlmax) {
      const vfloat16m4_t vinput = __riscv_vle16_v_f16m4(input, vlmax);
      input += vlmax;
      vacc0 = __riscv_vfwmacc_vv_f32m8(vacc0, vinput, vinput, vlmax);
    }
    if (XNN_UNLIKELY(batch > 0)) {
      const size_t vl = __riscv_vsetvl_e16m4(batch);
      const vfloat16m4_t vinput = __riscv_vle16_v_f16m4(input, vl);
      vacc0 = __riscv_vfwmacc_vv_f32m8_tu(vacc0, vinput, vinput, vl);
    }
    const size_t vl_m4 = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t vsum_m4 = __riscv_vfadd_vv_f32m4(
        __riscv_vget_v_f32m8_f32m4(vacc0, 0),
        __riscv_vget_v_f32m8_f32m4(vacc0, 1), vl_m4);
    const size_t vl_m2 = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t vsum_m2 = __riscv_vfadd_vv_f32m2(
        __riscv_vget_v_f32m4_f32m2(vsum_m4, 0),
        __riscv_vget_v_f32m4_f32m2(vsum_m4, 1), vl_m2);
    const size_t vl_m1 = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vsum_m1 = __riscv_vfadd_vv_f32m1(
        __riscv_vget_v_f32m2_f32m1(vsum_m2, 0),
        __riscv_vget_v_f32m2_f32m1(vsum_m2, 1), vl_m1);
    const vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, vl_m1);
    vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum_m1, vzero, vl_m1);
  } else {
    const size_t vl = __riscv_vsetvl_e16m4(batch);
    const vfloat16m4_t vinput = __riscv_vle16_v_f16m4(input, vl);
    const vfloat32m8_t vsum2 = __riscv_vfwmul_vv_f32m8(vinput, vinput, vl);
    const vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    vred = __riscv_vfredusum_vs_f32m8_f32m1(vsum2, vzero, vl);
  }
  const float vscale = params->scalar.scale;
  *output += __riscv_vfmv_f_s_f32m1_f32(vred) * vscale;
}
