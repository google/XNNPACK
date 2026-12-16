// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-vclamp/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>

#include <riscv_vector.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/vunary.h"


void xnn_f32_vclamp_ukernel__rvv_u2v(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const float* input = (const float*) input_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f32_minmax_params* params = (const struct xnn_f32_minmax_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(float) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const float vmin = params->scalar.min;
  const float vmax = params->scalar.max;

  batch >>= XNN_LOG2_SIZEOF_FLOAT;
  do {
    const size_t n = __riscv_vsetvl_e32m2(batch);
    vfloat32m2_t vacc = __riscv_vle32_v_f32m2(input, n);
    input += n;
    vacc = __riscv_vfmax_vf_f32m2(vacc, vmin, n);
    vacc = __riscv_vfmin_vf_f32m2(vacc, vmax, n);
    __riscv_vse32_v_f32m2(output, vacc, n);
    output += n;

    batch -= n;
  } while (batch != 0);
}
