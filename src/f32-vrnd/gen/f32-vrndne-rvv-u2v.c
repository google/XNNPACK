// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-vrnd/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2024 Imagination Technologies inc.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <math.h>

#include <riscv_vector.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/vunary.h"


void xnn_f32_vrndne_ukernel__rvv_u2v(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* restrict params)
{
  const float* input = (const float*) input_ptr;
  float* output = (float*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(float) == 0);
  assert(input != NULL);
  assert(output != NULL);

  batch >>= XNN_LOG2_SIZEOF_FLOAT;
  do {
    const size_t n = __riscv_vsetvl_e32m2(batch);
    vfloat32m2_t x_f32v = __riscv_vle32_v_f32m2(input, n); input += n;

    // preserve NaN
    vbool16_t nan_bv = __riscv_vmfeq_vv_f32m2_b16(x_f32v, x_f32v, n);
    // magnitude < (1 << FLT_MANT_DIG)
    vfloat32m2_t mag = __riscv_vfabs_v_f32m2(x_f32v, n);
    vbool16_t mag_bv = __riscv_vmflt_vf_f32m2_b16(mag, (1 << __FLT_MANT_DIG__), n);
    vbool16_t mask_bv = __riscv_vmnand_mm_b16(nan_bv, mag_bv, n);

    vint32m2_t x_rnd_i32v = __riscv_vfcvt_x_f_v_i32m2_rm(x_f32v, __RISCV_FRM_RNE, n);
    vfloat32m2_t out_f32v = __riscv_vfcvt_f_x_v_f32m2(x_rnd_i32v, n);
    out_f32v = __riscv_vfsgnj_vv_f32m2(out_f32v, x_f32v, n);
    out_f32v = __riscv_vmerge_vvm_f32m2(out_f32v, x_f32v, mask_bv, n);
    __riscv_vse32_v_f32m2(output, out_f32v, n); output += n;
    batch -= n;
  } while (batch != 0);
}
