// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-gemm/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2024 SiFive, Inc.
// Copyright 2024 Microchip
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>

#include <riscv_vector.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"

void xnn_qd8_f16_qc4w_gemm_minmax_ukernel_1x2v__rvvfp16arith(
    size_t mr,
    size_t nc,
    size_t kc,
    const int8_t* restrict a,
    size_t a_stride,
    const void* restrict w,
    xnn_float16* restrict c,
    size_t cm_stride,
    size_t cn_stride,
    const struct xnn_f16_qc4w_minmax_params* restrict params,
    const struct xnn_qd8_quantization_params* restrict quantization_params)
{
  assert(mr != 0);
  assert(mr <= 1);
  assert(nc != 0);
  assert(kc != 0);

  const int8_t* a0 = a;
  xnn_float16* c0 = c;

  const size_t nr = __riscv_vsetvlmax_e32m4();
  size_t vl = nr;

  do {
    if XNN_UNLIKELY(nc < nr) {
      vl = __riscv_vsetvl_e32m4(nc);
    }
    nc = nc - vl;

    const vint32m4_t vksum = __riscv_vsra(__riscv_vle32_v_i32m4((const int32_t*) w, vl), 4, vl);
    const int32_t vinput_zero_point0 = quantization_params[0].zero_point;
    vint32m4_t vacc0 = __riscv_vmul(vksum, vinput_zero_point0, vl);

    w = (const int32_t*) w + nr;

    size_t k = kc;
    for (; k >= 16 * sizeof(uint8_t); k -= 16 * sizeof(uint8_t)) {
      vint16m2_t vprod_0 = __riscv_vmv_v_x_i16m2(0, vl);
      for (size_t i = 0; i < 8; ++i) {
        const int8_t va0c0 = a0[0];
        const int8_t va0c1 = a0[1];
        a0 += 2;
        const vint8m1_t vbi = __riscv_vle8_v_i8m1((const int8_t*) w, vl);
        w = (const uint8_t*) w + nr;
        const vint8m1_t vbc0 = __riscv_vsra(__riscv_vsll(vbi, 4, vl), 4, vl);
        const vint8m1_t vbc1 = __riscv_vsra(vbi, 4, vl);
        vprod_0 = __riscv_vwmacc(vprod_0, va0c0, vbc0, vl);
        vprod_0 = __riscv_vwmacc(vprod_0, va0c1, vbc1, vl);
      }
      vacc0 = __riscv_vwadd_wv(vacc0, vprod_0, vl);
    }
    if XNN_UNLIKELY(k >= 2 * sizeof(uint8_t)) {
      vint16m2_t vprod_0 = __riscv_vmv_v_x_i16m2(0, vl);
      for (; k >= 2 * sizeof(uint8_t); k -= 2 * sizeof(uint8_t)) {
        const int8_t va0c0 = a0[0];
        const int8_t va0c1 = a0[1];
        a0 += 2;
        const vint8m1_t vbi = __riscv_vle8_v_i8m1((const int8_t*) w, vl);
        w = (const uint8_t*) w + nr;
        const vint8m1_t vbc0 = __riscv_vsra(__riscv_vsll(vbi, 4, vl), 4, vl);
        const vint8m1_t vbc1 = __riscv_vsra(vbi, 4, vl);
        vprod_0 = __riscv_vwmacc(vprod_0, va0c0, vbc0, vl);
        vprod_0 = __riscv_vwmacc(vprod_0, va0c1, vbc1, vl);
      }
      vacc0 = __riscv_vwadd_wv(vacc0, vprod_0, vl);
    }
    if XNN_UNLIKELY(k != 0) {
      const int8_t va0c0 = a0[0];
      a0 += 1;
      const vint8m1_t vbi = __riscv_vle8_v_i8m1((const int8_t*) w, vl);
      w = (const uint8_t*) w + nr;
      const vint8m1_t vbc0 = __riscv_vsra(__riscv_vsll(vbi, 4, vl), 4, vl);

      vint16m2_t va0bc0 = __riscv_vwmul(vbc0, va0c0, vl);
      vacc0 = __riscv_vwadd_wv(vacc0, va0bc0, vl);
    }

    // i32 -> f32
    vfloat32m4_t vout0 = __riscv_vfcvt_f(vacc0, vl);

    // vout * input_scale
    const float vinput_scale0 = quantization_params[0].inv_scale;
    vout0 = __riscv_vfmul(vout0, vinput_scale0, vl);

    const vfloat32m4_t vfilter_output_scale = __riscv_vle32_v_f32m4((const float*) w, vl);
    w = (const float*) w + nr;
    vout0 = __riscv_vfmul(vout0, vfilter_output_scale, vl);

    const vfloat32m4_t vbias = __riscv_vle32_v_f32m4((const float*) w, vl);
    w = (const float*) w + nr;
    vout0 = __riscv_vfadd(vout0, vbias, vl);

    vfloat16m2_t vfp16out0 = __riscv_vfncvt_f(vout0, vl);

    const xnn_float16 vmin = params->scalar.min;
    vfp16out0 = __riscv_vfmax(vfp16out0, vmin, vl);
    const xnn_float16 vmax = params->scalar.max;
    vfp16out0 = __riscv_vfmin(vfp16out0, vmax, vl);

    // store 1 x vl results to c
    __riscv_vse16(c0, vfp16out0, vl);
    c0 = (xnn_float16*) ((uintptr_t) c0 + cn_stride);

    a0 = (const int8_t*) ((uintptr_t) a0 - kc);

  } while (nc != 0);
}
