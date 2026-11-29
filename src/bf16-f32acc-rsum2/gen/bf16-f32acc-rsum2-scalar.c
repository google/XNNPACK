// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/scalar.c.in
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


void xnn_bf16_f32acc_rsum2_ukernel__scalar_u1(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  double total = 0.0;
  const size_t chunk_bytes = 1024 * sizeof(xnn_bfloat16);
  while (batch >= 1 * sizeof(xnn_bfloat16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (1 * sizeof(xnn_bfloat16));
    batch -= chunk;

    float vacc0 = 0.0f;
    for (; chunk != 0; chunk -= 1 * sizeof(xnn_bfloat16)) {
      const float vt0 = xnn_bfloat16_to_float(input[0]);
      input += 1;
      vacc0 += vt0 * vt0;
    }
    total += (double) vacc0;
  }
  if XNN_UNLIKELY(batch != 0) {
    float vacc = 0.0f;
    do {
      const float vt = xnn_bfloat16_to_float(*input++);
      vacc += vt * vt;
      batch -= sizeof(xnn_bfloat16);
    } while (batch != 0);
    total += (double) vacc;
  }
  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__scalar_u2_acc2(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  double total = 0.0;
  const size_t chunk_bytes = 2048 * sizeof(xnn_bfloat16);
  while (batch >= 2 * sizeof(xnn_bfloat16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (2 * sizeof(xnn_bfloat16));
    batch -= chunk;

    float vacc0 = 0.0f;
    float vacc1 = 0.0f;
    for (; chunk != 0; chunk -= 2 * sizeof(xnn_bfloat16)) {
      const float vt0 = xnn_bfloat16_to_float(input[0]);
      const float vt1 = xnn_bfloat16_to_float(input[1]);
      input += 2;
      vacc0 += vt0 * vt0;
      vacc1 += vt1 * vt1;
    }
    vacc0 += vacc1;
    total += (double) vacc0;
  }
  if XNN_UNLIKELY(batch != 0) {
    float vacc = 0.0f;
    do {
      const float vt = xnn_bfloat16_to_float(*input++);
      vacc += vt * vt;
      batch -= sizeof(xnn_bfloat16);
    } while (batch != 0);
    total += (double) vacc;
  }
  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__scalar_u4_acc4(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  double total = 0.0;
  const size_t chunk_bytes = 4096 * sizeof(xnn_bfloat16);
  while (batch >= 4 * sizeof(xnn_bfloat16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (4 * sizeof(xnn_bfloat16));
    batch -= chunk;

    float vacc0 = 0.0f;
    float vacc1 = 0.0f;
    float vacc2 = 0.0f;
    float vacc3 = 0.0f;
    for (; chunk != 0; chunk -= 4 * sizeof(xnn_bfloat16)) {
      const float vt0 = xnn_bfloat16_to_float(input[0]);
      const float vt1 = xnn_bfloat16_to_float(input[1]);
      const float vt2 = xnn_bfloat16_to_float(input[2]);
      const float vt3 = xnn_bfloat16_to_float(input[3]);
      input += 4;
      vacc0 += vt0 * vt0;
      vacc1 += vt1 * vt1;
      vacc2 += vt2 * vt2;
      vacc3 += vt3 * vt3;
    }
    vacc0 += vacc2;
    vacc1 += vacc3;
    vacc0 += vacc1;
    total += (double) vacc0;
  }
  if XNN_UNLIKELY(batch != 0) {
    float vacc = 0.0f;
    do {
      const float vt = xnn_bfloat16_to_float(*input++);
      vacc += vt * vt;
      batch -= sizeof(xnn_bfloat16);
    } while (batch != 0);
    total += (double) vacc;
  }
  *output += (float) (total * (double) params->scalar.scale);
}
