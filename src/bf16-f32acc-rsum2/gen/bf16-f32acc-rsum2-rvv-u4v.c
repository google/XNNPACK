// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.


#include <assert.h>
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

void xnn_bf16_f32acc_rsum2_ukernel__rvv_u4v(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* restrict params_ptr) {
  const xnn_bfloat16* input = (const xnn_bfloat16*) input_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f32_scale_params* params =
      (const struct xnn_f32_scale_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  size_t n = batch >> 1;
  float scalar_sum = 0.0f;
  if (XNN_UNLIKELY(((uintptr_t) i & 2) != 0)) {
    const uint32_t bits = (uint32_t) (*i++) << 16;
    float x;
    memcpy(&x, &bits, sizeof(x));
    scalar_sum = x * x;
    n -= 1;
  }
  if (XNN_UNLIKELY((n & 1) != 0)) {
    const uint32_t bits = (uint32_t) i[n - 1] << 16;
    float x;
    memcpy(&x, &bits, sizeof(x));
    scalar_sum += x * x;
    n -= 1;
  }
  if (XNN_UNLIKELY(n == 0)) {
    *output += scalar_sum * params->scalar.scale;
    return;
  }

  const uint32_t* p = (const uint32_t*) i;
  size_t n_pairs = n >> 1;
  const uint32_t mask_hi = UINT32_C(0xFFFF0000);
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m1_t vred;
  if (XNN_LIKELY(n_pairs >= vlmax)) {
    const vuint32m4_t vraw0 = __riscv_vle32_v_u32m4(p, vlmax);
    p += vlmax;
    const vfloat32m4_t vlo0 =
        __riscv_vreinterpret_v_u32m4_f32m4(
            __riscv_vsll_vx_u32m4(vraw0, 16, vlmax));
    const vfloat32m4_t vhi0 =
        __riscv_vreinterpret_v_u32m4_f32m4(
            __riscv_vand_vx_u32m4(vraw0, mask_hi, vlmax));
    vfloat32m4_t vacc0 = __riscv_vfmul_vv_f32m4(vlo0, vlo0, vlmax);
    vfloat32m4_t vacc1 = __riscv_vfmul_vv_f32m4(vhi0, vhi0, vlmax);
    n_pairs -= vlmax;
    for (; n_pairs >= vlmax; n_pairs -= vlmax) {
      const vuint32m4_t vraw = __riscv_vle32_v_u32m4(p, vlmax);
      p += vlmax;
      const vfloat32m4_t vlo =
          __riscv_vreinterpret_v_u32m4_f32m4(
              __riscv_vsll_vx_u32m4(vraw, 16, vlmax));
      const vfloat32m4_t vhi =
          __riscv_vreinterpret_v_u32m4_f32m4(
              __riscv_vand_vx_u32m4(vraw, mask_hi, vlmax));
      vacc0 = __riscv_vfmacc_vv_f32m4(vacc0, vlo, vlo, vlmax);
      vacc1 = __riscv_vfmacc_vv_f32m4(vacc1, vhi, vhi, vlmax);
    }
    vacc0 = __riscv_vfadd_vv_f32m4(vacc0, vacc1, vlmax);
    if (XNN_UNLIKELY(n_pairs > 0)) {
      const size_t vl = __riscv_vsetvl_e32m4(n_pairs);
      const vuint32m4_t vraw = __riscv_vle32_v_u32m4(p, vl);
      const vfloat32m4_t vlo =
          __riscv_vreinterpret_v_u32m4_f32m4(
              __riscv_vsll_vx_u32m4(vraw, 16, vl));
      const vfloat32m4_t vhi =
          __riscv_vreinterpret_v_u32m4_f32m4(
              __riscv_vand_vx_u32m4(vraw, mask_hi, vl));
      vacc0 = __riscv_vfmacc_vv_f32m4_tu(vacc0, vlo, vlo, vl);
      vacc0 = __riscv_vfmacc_vv_f32m4_tu(vacc0, vhi, vhi, vl);
    }
    const size_t vl_m2 = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t vsum_m2 = __riscv_vfadd_vv_f32m2(
        __riscv_vget_v_f32m4_f32m2(vacc0, 0),
        __riscv_vget_v_f32m4_f32m2(vacc0, 1), vl_m2);
    const size_t vl_m1 = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vsum_m1 = __riscv_vfadd_vv_f32m1(
        __riscv_vget_v_f32m2_f32m1(vsum_m2, 0),
        __riscv_vget_v_f32m2_f32m1(vsum_m2, 1), vl_m1);
    const vfloat32m1_t vinit = __riscv_vfmv_s_f_f32m1(scalar_sum, vl_m1);
    vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum_m1, vinit, vl_m1);
  } else {
    const size_t vl = __riscv_vsetvl_e32m4(n_pairs);
    const vuint32m4_t vraw = __riscv_vle32_v_u32m4(p, vl);
    const vfloat32m4_t vlo =
        __riscv_vreinterpret_v_u32m4_f32m4(
            __riscv_vsll_vx_u32m4(vraw, 16, vl));
    const vfloat32m4_t vhi =
        __riscv_vreinterpret_v_u32m4_f32m4(
            __riscv_vand_vx_u32m4(vraw, mask_hi, vl));
    vfloat32m4_t vsum = __riscv_vfmul_vv_f32m4(vlo, vlo, vl);
    vsum = __riscv_vfmacc_vv_f32m4(vsum, vhi, vhi, vl);
    const vfloat32m1_t vinit = __riscv_vfmv_s_f_f32m1(scalar_sum, 1);
    vred = __riscv_vfredusum_vs_f32m4_f32m1(vsum, vinit, vl);
  }
  *output += __riscv_vfmv_f_s_f32m1_f32(vred) * params->scalar.scale;
}
