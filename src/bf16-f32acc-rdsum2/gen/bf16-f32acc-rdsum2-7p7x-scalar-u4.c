// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rdsum2/scalar.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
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

void xnn_bf16_f32acc_rdsum2_ukernel_7p7x__scalar_u4(
    size_t channels,
    size_t k1,
    size_t k2,
    size_t k3,
    const xnn_bfloat16* input,
    size_t input_stride1,
    size_t input_stride2,
    size_t input_stride3,
    const xnn_bfloat16* zero,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(k1 != 0);
  assert(channels != 0);
  assert(input != NULL);
  assert(output != NULL);

  const double vscale = (double) params->scalar.scale;
  float* const original_output = output;
  const size_t original_channels = channels;
  const size_t input_increment = 7 * input_stride1;

  for (size_t k = 0; k < k3; ++k) {
    for (size_t j = 0; j < k2; ++j) {
      const xnn_bfloat16* input_row =
          (const xnn_bfloat16*) ((uintptr_t) input + j * input_stride2 +
                                 k * input_stride3);
      output = original_output;
      channels = original_channels;

      for (; channels >= 4; channels -= 4) {
        const xnn_bfloat16* i0 = input_row;
        const xnn_bfloat16* i1 =
            (const xnn_bfloat16*) ((uintptr_t) input_row + 1 * input_stride1);
        const xnn_bfloat16* i2 =
            (const xnn_bfloat16*) ((uintptr_t) input_row + 2 * input_stride1);
        const xnn_bfloat16* i3 =
            (const xnn_bfloat16*) ((uintptr_t) input_row + 3 * input_stride1);
        const xnn_bfloat16* i4 =
            (const xnn_bfloat16*) ((uintptr_t) input_row + 4 * input_stride1);
        const xnn_bfloat16* i5 =
            (const xnn_bfloat16*) ((uintptr_t) input_row + 5 * input_stride1);
        const xnn_bfloat16* i6 =
            (const xnn_bfloat16*) ((uintptr_t) input_row + 6 * input_stride1);

        double vacc0 = 0.0;
        double vacc1 = 0.0;
        double vacc2 = 0.0;
        double vacc3 = 0.0;

        for (size_t r = k1; r > 0;) {
          if XNN_UNPREDICTABLE(r <= 1) {
            i1 = zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = zero;
          }
          if XNN_UNPREDICTABLE(r <= 3) {
            i3 = zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = zero;
          }
          if XNN_UNPREDICTABLE(r <= 5) {
            i5 = zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = zero;
          }
          const float vt0_0 = xnn_bfloat16_to_float(i0[0]);
          vacc0 += (double) (vt0_0 * vt0_0);
          const float vt0_1 = xnn_bfloat16_to_float(i0[1]);
          vacc1 += (double) (vt0_1 * vt0_1);
          const float vt0_2 = xnn_bfloat16_to_float(i0[2]);
          vacc2 += (double) (vt0_2 * vt0_2);
          const float vt0_3 = xnn_bfloat16_to_float(i0[3]);
          vacc3 += (double) (vt0_3 * vt0_3);
          const float vt1_0 = xnn_bfloat16_to_float(i1[0]);
          vacc0 += (double) (vt1_0 * vt1_0);
          const float vt1_1 = xnn_bfloat16_to_float(i1[1]);
          vacc1 += (double) (vt1_1 * vt1_1);
          const float vt1_2 = xnn_bfloat16_to_float(i1[2]);
          vacc2 += (double) (vt1_2 * vt1_2);
          const float vt1_3 = xnn_bfloat16_to_float(i1[3]);
          vacc3 += (double) (vt1_3 * vt1_3);
          const float vt2_0 = xnn_bfloat16_to_float(i2[0]);
          vacc0 += (double) (vt2_0 * vt2_0);
          const float vt2_1 = xnn_bfloat16_to_float(i2[1]);
          vacc1 += (double) (vt2_1 * vt2_1);
          const float vt2_2 = xnn_bfloat16_to_float(i2[2]);
          vacc2 += (double) (vt2_2 * vt2_2);
          const float vt2_3 = xnn_bfloat16_to_float(i2[3]);
          vacc3 += (double) (vt2_3 * vt2_3);
          const float vt3_0 = xnn_bfloat16_to_float(i3[0]);
          vacc0 += (double) (vt3_0 * vt3_0);
          const float vt3_1 = xnn_bfloat16_to_float(i3[1]);
          vacc1 += (double) (vt3_1 * vt3_1);
          const float vt3_2 = xnn_bfloat16_to_float(i3[2]);
          vacc2 += (double) (vt3_2 * vt3_2);
          const float vt3_3 = xnn_bfloat16_to_float(i3[3]);
          vacc3 += (double) (vt3_3 * vt3_3);
          const float vt4_0 = xnn_bfloat16_to_float(i4[0]);
          vacc0 += (double) (vt4_0 * vt4_0);
          const float vt4_1 = xnn_bfloat16_to_float(i4[1]);
          vacc1 += (double) (vt4_1 * vt4_1);
          const float vt4_2 = xnn_bfloat16_to_float(i4[2]);
          vacc2 += (double) (vt4_2 * vt4_2);
          const float vt4_3 = xnn_bfloat16_to_float(i4[3]);
          vacc3 += (double) (vt4_3 * vt4_3);
          const float vt5_0 = xnn_bfloat16_to_float(i5[0]);
          vacc0 += (double) (vt5_0 * vt5_0);
          const float vt5_1 = xnn_bfloat16_to_float(i5[1]);
          vacc1 += (double) (vt5_1 * vt5_1);
          const float vt5_2 = xnn_bfloat16_to_float(i5[2]);
          vacc2 += (double) (vt5_2 * vt5_2);
          const float vt5_3 = xnn_bfloat16_to_float(i5[3]);
          vacc3 += (double) (vt5_3 * vt5_3);
          const float vt6_0 = xnn_bfloat16_to_float(i6[0]);
          vacc0 += (double) (vt6_0 * vt6_0);
          const float vt6_1 = xnn_bfloat16_to_float(i6[1]);
          vacc1 += (double) (vt6_1 * vt6_1);
          const float vt6_2 = xnn_bfloat16_to_float(i6[2]);
          vacc2 += (double) (vt6_2 * vt6_2);
          const float vt6_3 = xnn_bfloat16_to_float(i6[3]);
          vacc3 += (double) (vt6_3 * vt6_3);
          i0 = (const xnn_bfloat16*) ((uintptr_t) i0 + input_increment);
          i1 = (const xnn_bfloat16*) ((uintptr_t) i1 + input_increment);
          i2 = (const xnn_bfloat16*) ((uintptr_t) i2 + input_increment);
          i3 = (const xnn_bfloat16*) ((uintptr_t) i3 + input_increment);
          i4 = (const xnn_bfloat16*) ((uintptr_t) i4 + input_increment);
          i5 = (const xnn_bfloat16*) ((uintptr_t) i5 + input_increment);
          i6 = (const xnn_bfloat16*) ((uintptr_t) i6 + input_increment);
          r = r > 7 ? r - 7 : 0;
        }
        output[0] += (float) (vacc0 * vscale);
        output[1] += (float) (vacc1 * vscale);
        output[2] += (float) (vacc2 * vscale);
        output[3] += (float) (vacc3 * vscale);
        output += 4;
        input_row += 4;
      }
      for (; channels != 0; --channels) {
        const xnn_bfloat16* i0 = input_row;
        double vacc = 0.0;
        for (size_t r = k1; r != 0; --r) {
          const float vt = xnn_bfloat16_to_float(*i0);
          vacc += (double) (vt * vt);
          i0 = (const xnn_bfloat16*) ((uintptr_t) i0 + input_stride1);
        }
        *output++ += (float) (vacc * vscale);
        input_row += 1;
      }
    }
  }
}
