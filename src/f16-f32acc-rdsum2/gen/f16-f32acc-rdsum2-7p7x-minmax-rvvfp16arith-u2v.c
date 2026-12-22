// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-rdsum2/rvv.c.in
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


void xnn_f16_f32acc_rdsum2_ukernel_7p7x__rvvfp16arith_u2v(
    size_t channels,
    size_t k1,
    size_t k2,
    size_t k3,
    const void* input_ptr,
    size_t input_stride1,
    size_t input_stride2,
    size_t input_stride3,
    const void* zero_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(k1 != 0);
  assert(channels != 0);
  assert(input != NULL);
  assert(output != NULL);

  const float scale = params->scalar.scale;
  float* original_output = output;
  size_t original_channels = channels;

  size_t input_increment = 7 * input_stride1;
  for (size_t k = 0; k < k3; ++k) {
    for (size_t j = 0; j < k2; ++j) {
      const xnn_float16* input_row = (const xnn_float16*)((uintptr_t)input + j * input_stride2 + k * input_stride3);
      output = original_output;
      channels = original_channels;

      for (; channels > 0; ) {
        size_t n = __riscv_vsetvl_e16m2(channels); channels -= n;
        const xnn_float16* i0 = input_row;
        const xnn_float16* i1 = (const xnn_float16*) ((uintptr_t) i0 + input_stride1);
        const xnn_float16* i2 = (const xnn_float16*) ((uintptr_t) i1 + input_stride1);
        const xnn_float16* i3 = (const xnn_float16*) ((uintptr_t) i2 + input_stride1);
        const xnn_float16* i4 = (const xnn_float16*) ((uintptr_t) i3 + input_stride1);
        const xnn_float16* i5 = (const xnn_float16*) ((uintptr_t) i4 + input_stride1);
        const xnn_float16* i6 = (const xnn_float16*) ((uintptr_t) i5 + input_stride1);
        vfloat32m4_t acc_f32v = __riscv_vfmv_v_f_f32m4(0.f, n);

        for (intptr_t r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = zero;
          }

          vfloat16m2_t in0_f16v = __riscv_vle16_v_f16m2(i0, n);
          acc_f32v = __riscv_vfwmacc(acc_f32v, in0_f16v, in0_f16v, n);
          vfloat16m2_t in1_f16v = __riscv_vle16_v_f16m2(i1, n);
          acc_f32v = __riscv_vfwmacc(acc_f32v, in1_f16v, in1_f16v, n);
          vfloat16m2_t in2_f16v = __riscv_vle16_v_f16m2(i2, n);
          acc_f32v = __riscv_vfwmacc(acc_f32v, in2_f16v, in2_f16v, n);
          vfloat16m2_t in3_f16v = __riscv_vle16_v_f16m2(i3, n);
          acc_f32v = __riscv_vfwmacc(acc_f32v, in3_f16v, in3_f16v, n);
          vfloat16m2_t in4_f16v = __riscv_vle16_v_f16m2(i4, n);
          acc_f32v = __riscv_vfwmacc(acc_f32v, in4_f16v, in4_f16v, n);
          vfloat16m2_t in5_f16v = __riscv_vle16_v_f16m2(i5, n);
          acc_f32v = __riscv_vfwmacc(acc_f32v, in5_f16v, in5_f16v, n);
          vfloat16m2_t in6_f16v = __riscv_vle16_v_f16m2(i6, n);
          acc_f32v = __riscv_vfwmacc(acc_f32v, in6_f16v, in6_f16v, n);

          i0 = (const xnn_float16*) ((uintptr_t) i0 + input_increment);
          i1 = (const xnn_float16*) ((uintptr_t) i1 + input_increment);
          i2 = (const xnn_float16*) ((uintptr_t) i2 + input_increment);
          i3 = (const xnn_float16*) ((uintptr_t) i3 + input_increment);
          i4 = (const xnn_float16*) ((uintptr_t) i4 + input_increment);
          i5 = (const xnn_float16*) ((uintptr_t) i5 + input_increment);
          i6 = (const xnn_float16*) ((uintptr_t) i6 + input_increment);
        }
        acc_f32v = __riscv_vfmul(acc_f32v, scale, n);
        vfloat32m4_t out_f32v = __riscv_vle32_v_f32m4(output, n);
        out_f32v = __riscv_vfadd(out_f32v, acc_f32v, n);
        __riscv_vse32(output, out_f32v, n); output += n;

        input_row = (const xnn_float16*) ((uintptr_t) input_row + n * sizeof(xnn_float16));
      }
    }
  }
}
