// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-vrpreluc/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Léandre Le Duc
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.



#include <assert.h>
#include <riscv_vector.h>

#include "src/xnnpack/vbinary.h"

void xnn_qu8_vrpreluc_ukernel__rvv_u1v(
    size_t batch,
    const void* input_a_ptr,
    const void* input_b_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const uint8_t* input_a = (const uint8_t*) input_a_ptr;
  const uint8_t* input_b = (const uint8_t*) input_b_ptr;
  uint8_t* output = (uint8_t*) output_ptr;
  const union xnn_qs8_vprelu_scalar_params* params = (const union xnn_qs8_vprelu_scalar_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(uint8_t) == 0);
  assert(input_a != NULL);
  assert(input_b != NULL);
  assert(output != NULL);

  const int32_t slope = (int32_t) *input_b - params->scalar.slope_zero_point;

  const int32_t output_zero_point = params->scalar.output_zero_point;
  const float output_min_less_zero_point =
      (int32_t) params->scalar.output_min - output_zero_point;
  const float output_max_less_zero_point =
      (int32_t) params->scalar.output_max - output_zero_point;

  // The branch is loop invariant: it depends on the broadcast slope only.
  if (slope >= 0) {
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vfpacc = __riscv_vfmul_vf_f32m1(
        __riscv_vfcvt_f_x_v_f32m1(
            __riscv_vmv_v_x_i32m1(slope, vlmax), vlmax),
        params->scalar.rprelu_positive_multiplier, vlmax);
    vfpacc =
        __riscv_vfmax_vf_f32m1(vfpacc, output_min_less_zero_point, vlmax);
    vfpacc =
        __riscv_vfmin_vf_f32m1(vfpacc, output_max_less_zero_point, vlmax);

    const vint32m1_t vacc = __riscv_vadd_vx_i32m1(
        __riscv_vfcvt_x_f_v_i32m1(vfpacc, vlmax), output_zero_point,
        vlmax);
    const vuint32m1_t vout32 =
        __riscv_vreinterpret_v_i32m1_u32m1(vacc);
    const vuint8mf4_t vout8 =
        __riscv_vncvt_x(__riscv_vncvt_x(vout32, vlmax), vlmax);

    for (size_t vl; batch > 0; batch -= vl, output += vl) {
      vl = __riscv_vsetvl_e8mf4(batch);
      __riscv_vse8_v_u8mf4(output, vout8, vl);
    }
    return;
  }

  const int32_t input_zero_point = params->scalar.input_zero_point;
  const float negative_multiplier = params->scalar.negative_multiplier;

  for (size_t vl; batch > 0; batch -= vl, input_a += vl, output += vl) {
    vl = __riscv_vsetvl_e32m1(batch);

    const vuint8mf4_t va8 = __riscv_vle8_v_u8mf4(input_a, vl);
    vint32m1_t va32 = __riscv_vreinterpret_v_u32m1_i32m1(
        __riscv_vzext_vf4_u32m1(va8, vl));
    va32 = __riscv_vsub_vx_i32m1(va32, input_zero_point, vl);

    vint32m1_t vacc = __riscv_vmul_vx_i32m1(va32, slope, vl);

    vfloat32m1_t vfpacc = __riscv_vfmul_vf_f32m1(
        __riscv_vfcvt_f_x_v_f32m1(vacc, vl), negative_multiplier, vl);

    vfpacc = __riscv_vfmax_vf_f32m1(vfpacc, output_min_less_zero_point, vl);
    vfpacc = __riscv_vfmin_vf_f32m1(vfpacc, output_max_less_zero_point, vl);

    vacc = __riscv_vfcvt_x_f_v_i32m1(vfpacc, vl);
    const vuint32m1_t vout32 = __riscv_vreinterpret_v_i32m1_u32m1(
        __riscv_vadd_vx_i32m1(vacc, output_zero_point, vl));

    // Clamped to [output_min, output_max] above, so the narrowing cannot overflow.
    const vuint8mf4_t vout8 =
        __riscv_vncvt_x(__riscv_vncvt_x(vout32, vl), vl);
    __riscv_vse8_v_u8mf4(output, vout8, vl);
  }
}
