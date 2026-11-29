// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-rsum2/scalar.c.in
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


void xnn_f16_f32acc_rsum2_ukernel__scalar_u1(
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

  float vacc0 = 0.0f;
  for (; batch >= 1 * sizeof(xnn_float16);
       batch -= 1 * sizeof(xnn_float16)) {
    const float vt0 = xnn_float16_to_float(input[0]);
    input += 1;
    vacc0 += vt0 * vt0;
  }
  if XNN_UNLIKELY(batch != 0) {
    do {
      const float vt = xnn_float16_to_float(*input++);
      vacc0 += vt * vt;
      batch -= sizeof(xnn_float16);
    } while (batch != 0);
  }
  *output += vacc0 * params->scalar.scale;
}

void xnn_f16_f32acc_rsum2_ukernel__scalar_u2_acc2(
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

  float vacc0 = 0.0f;
  float vacc1 = 0.0f;
  for (; batch >= 2 * sizeof(xnn_float16);
       batch -= 2 * sizeof(xnn_float16)) {
    const float vt0 = xnn_float16_to_float(input[0]);
    const float vt1 = xnn_float16_to_float(input[1]);
    input += 2;
    vacc0 += vt0 * vt0;
    vacc1 += vt1 * vt1;
  }
  vacc0 += vacc1;
  if XNN_UNLIKELY(batch != 0) {
    do {
      const float vt = xnn_float16_to_float(*input++);
      vacc0 += vt * vt;
      batch -= sizeof(xnn_float16);
    } while (batch != 0);
  }
  *output += vacc0 * params->scalar.scale;
}

void xnn_f16_f32acc_rsum2_ukernel__scalar_u4_acc4(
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

  float vacc0 = 0.0f;
  float vacc1 = 0.0f;
  float vacc2 = 0.0f;
  float vacc3 = 0.0f;
  for (; batch >= 4 * sizeof(xnn_float16);
       batch -= 4 * sizeof(xnn_float16)) {
    const float vt0 = xnn_float16_to_float(input[0]);
    const float vt1 = xnn_float16_to_float(input[1]);
    const float vt2 = xnn_float16_to_float(input[2]);
    const float vt3 = xnn_float16_to_float(input[3]);
    input += 4;
    vacc0 += vt0 * vt0;
    vacc1 += vt1 * vt1;
    vacc2 += vt2 * vt2;
    vacc3 += vt3 * vt3;
  }
  vacc0 += vacc2;
  vacc1 += vacc3;
  vacc0 += vacc1;
  if XNN_UNLIKELY(batch != 0) {
    do {
      const float vt = xnn_float16_to_float(*input++);
      vacc0 += vt * vt;
      batch -= sizeof(xnn_float16);
    } while (batch != 0);
  }
  *output += vacc0 * params->scalar.scale;
}
