// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-vbinary/vopc-scalar.c.in
//   Generator: tools/xngen
//
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/vbinary.h"


void xnn_f32_vpreluc_ukernel__scalar_u2(
    size_t batch,
    const void* input_a_ptr,
    const void* input_b_ptr,
    void* output_ptr,
    const void* restrict params)
{
  const float* input_a = (const float*) input_a_ptr;
  const float* input_b = (const float*) input_b_ptr;
  float* output = (float*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(float) == 0);
  assert(input_a != NULL);
  assert(input_b != NULL);
  assert(output != NULL);

  const float vb = *input_b;

  for (; batch >= 2 * sizeof(float); batch -= 2 * sizeof(float)) {
    const float va0 = input_a[0];
    const float va1 = input_a[1];
    input_a += 2;

    float vacc0 = va0 * vb;
    float vacc1 = va1 * vb;

    vacc0 = XNN_UNPREDICTABLE(va0 < 0.0f) ? vacc0 : va0;
    vacc1 = XNN_UNPREDICTABLE(va1 < 0.0f) ? vacc1 : va1;

    output[0] = vacc0;
    output[1] = vacc1;
    output += 2;
  }
  if XNN_UNLIKELY(batch != 0) {
    assert(batch == sizeof(float));
    const float va = *input_a;
    float vacc = va * vb;
    vacc = XNN_UNPREDICTABLE(va < 0.0f) ? vacc : va;
    *output = vacc;
  }
}
