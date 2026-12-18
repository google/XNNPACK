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

void xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x2v__rvvfp16arith(
    size_t mr,
    size_t nc,
    size_t kc,
    const int8_t* restrict a,
    size_t a_stride,
    const void* restrict w,
    xnn_float16* restrict c,
    size_t cm_stride,
    size_t cn_stride,
    const struct xnn_f16_minmax_params* restrict params,
    const float* row_sum,
    const struct xnn_qd8_quantization_params* restrict quantization_params)
{
  assert(mr != 0);
  assert(mr <= 4);
  assert(nc != 0);
  assert(kc != 0);
  assert(row_sum != NULL);

  const int8_t* a0 = a;
  xnn_float16* c0 = c;
  const int8_t* a1 = (const int8_t*) ((uintptr_t) a0 + a_stride);
  xnn_float16* c1 = (xnn_float16*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    a1 = a0;
    c1 = c0;
  }
  const int8_t* a2 = (const int8_t*) ((uintptr_t) a1 + a_stride);
  xnn_float16* c2 = (xnn_float16*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    a2 = a1;
    c2 = c1;
  }
  const int8_t* a3 = (const int8_t*) ((uintptr_t) a2 + a_stride);
  xnn_float16* c3 = (xnn_float16*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 4) {
    a3 = a2;
    c3 = c2;
  }

  const size_t nr = __riscv_vsetvlmax_e32m4();
  size_t vl = nr;

  do {
    if XNN_UNLIKELY(nc < nr) {
      vl = __riscv_vsetvl_e32m4(nc);
    }
    nc = nc - vl;

    vint32m4_t vksum = __riscv_vle32_v_i32m4((const int32_t*)w, vl);
    const int32_t vinput_zero_point0 = quantization_params[0].zero_point;
    const int32_t vinput_zero_point1 = quantization_params[1].zero_point;
    const int32_t vinput_zero_point2 = quantization_params[2].zero_point;
    const int32_t vinput_zero_point3 = quantization_params[3].zero_point;
    vint32m4_t vacc0 = __riscv_vmul(vksum, vinput_zero_point0, vl);
    vint32m4_t vacc1 = __riscv_vmul(vksum, vinput_zero_point1, vl);
    vint32m4_t vacc2 = __riscv_vmul(vksum, vinput_zero_point2, vl);
    vint32m4_t vacc3 = __riscv_vmul(vksum, vinput_zero_point3, vl);

    w = (const int32_t*) w + nr;
    const float* kzp = (const float*) w;
    w = (const float*) w + nr;

    size_t k = kc;
    while (k >= 4 * sizeof(uint8_t)) {
      size_t nbytes = k >> 2;
      if (nbytes > 16) {
        nbytes = 16;
      }
      k -= nbytes * 4;
      vint16m2_t vprod_0 = __riscv_vmv_v_x_i16m2(0, vl);
      vint16m2_t vprod_1 = __riscv_vmv_v_x_i16m2(0, vl);
      vint16m2_t vprod_2 = __riscv_vmv_v_x_i16m2(0, vl);
      vint16m2_t vprod_3 = __riscv_vmv_v_x_i16m2(0, vl);
      do {
        const int8_t va0c0 = a0[0];
        const int8_t va0c1 = a0[1];
        const int8_t va0c2 = a0[2];
        const int8_t va0c3 = a0[3];
        a0 += 4;
        const int8_t va1c0 = a1[0];
        const int8_t va1c1 = a1[1];
        const int8_t va1c2 = a1[2];
        const int8_t va1c3 = a1[3];
        a1 += 4;
        const int8_t va2c0 = a2[0];
        const int8_t va2c1 = a2[1];
        const int8_t va2c2 = a2[2];
        const int8_t va2c3 = a2[3];
        a2 += 4;
        const int8_t va3c0 = a3[0];
        const int8_t va3c1 = a3[1];
        const int8_t va3c2 = a3[2];
        const int8_t va3c3 = a3[3];
        a3 += 4;
        const vuint8m1_t vbi = __riscv_vle8_v_u8m1((const uint8_t*) w, vl);
        w = (const uint8_t*) w + nr;
        const vuint8m1_t vbc0 = __riscv_vand(vbi, 0x03, vl);
        vprod_0 = __riscv_vwmaccsu(vprod_0, va0c0, vbc0, vl);
        vprod_1 = __riscv_vwmaccsu(vprod_1, va1c0, vbc0, vl);
        vprod_2 = __riscv_vwmaccsu(vprod_2, va2c0, vbc0, vl);
        vprod_3 = __riscv_vwmaccsu(vprod_3, va3c0, vbc0, vl);
        const vuint8m1_t vbc1 = __riscv_vand(__riscv_vsrl(vbi, 2, vl), 0x03, vl);
        vprod_0 = __riscv_vwmaccsu(vprod_0, va0c1, vbc1, vl);
        vprod_1 = __riscv_vwmaccsu(vprod_1, va1c1, vbc1, vl);
        vprod_2 = __riscv_vwmaccsu(vprod_2, va2c1, vbc1, vl);
        vprod_3 = __riscv_vwmaccsu(vprod_3, va3c1, vbc1, vl);
        const vuint8m1_t vbc2 = __riscv_vand(__riscv_vsrl(vbi, 4, vl), 0x03, vl);
        vprod_0 = __riscv_vwmaccsu(vprod_0, va0c2, vbc2, vl);
        vprod_1 = __riscv_vwmaccsu(vprod_1, va1c2, vbc2, vl);
        vprod_2 = __riscv_vwmaccsu(vprod_2, va2c2, vbc2, vl);
        vprod_3 = __riscv_vwmaccsu(vprod_3, va3c2, vbc2, vl);
        const vuint8m1_t vbc3 = __riscv_vsrl(vbi, 6, vl);
        vprod_0 = __riscv_vwmaccsu(vprod_0, va0c3, vbc3, vl);
        vprod_1 = __riscv_vwmaccsu(vprod_1, va1c3, vbc3, vl);
        vprod_2 = __riscv_vwmaccsu(vprod_2, va2c3, vbc3, vl);
        vprod_3 = __riscv_vwmaccsu(vprod_3, va3c3, vbc3, vl);
      } while (--nbytes != 0);
      vacc0 = __riscv_vwadd_wv(vacc0, vprod_0, vl);
      vacc1 = __riscv_vwadd_wv(vacc1, vprod_1, vl);
      vacc2 = __riscv_vwadd_wv(vacc2, vprod_2, vl);
      vacc3 = __riscv_vwadd_wv(vacc3, vprod_3, vl);
    }
    if XNN_UNLIKELY(k != 0) {
      const vuint8m1_t vbi = __riscv_vle8_v_u8m1((const uint8_t*) w, vl);
      w = (const uint8_t*) w + nr;
      vint16m2_t vprod_0 = __riscv_vmv_v_x_i16m2(0, vl);
      vint16m2_t vprod_1 = __riscv_vmv_v_x_i16m2(0, vl);
      vint16m2_t vprod_2 = __riscv_vmv_v_x_i16m2(0, vl);
      vint16m2_t vprod_3 = __riscv_vmv_v_x_i16m2(0, vl);
      vuint8m1_t vbc = __riscv_vand(vbi, 0x03, vl);
      vprod_0 = __riscv_vwmaccsu(vprod_0, a0[0], vbc, vl);
      vprod_1 = __riscv_vwmaccsu(vprod_1, a1[0], vbc, vl);
      vprod_2 = __riscv_vwmaccsu(vprod_2, a2[0], vbc, vl);
      vprod_3 = __riscv_vwmaccsu(vprod_3, a3[0], vbc, vl);
      if (k >= 2) {
        vbc = __riscv_vand(__riscv_vsrl(vbi, 2, vl), 0x03, vl);
        vprod_0 = __riscv_vwmaccsu(vprod_0, a0[1], vbc, vl);
        vprod_1 = __riscv_vwmaccsu(vprod_1, a1[1], vbc, vl);
        vprod_2 = __riscv_vwmaccsu(vprod_2, a2[1], vbc, vl);
        vprod_3 = __riscv_vwmaccsu(vprod_3, a3[1], vbc, vl);
      }
      if (k >= 3) {
        vbc = __riscv_vand(__riscv_vsrl(vbi, 4, vl), 0x03, vl);
        vprod_0 = __riscv_vwmaccsu(vprod_0, a0[2], vbc, vl);
        vprod_1 = __riscv_vwmaccsu(vprod_1, a1[2], vbc, vl);
        vprod_2 = __riscv_vwmaccsu(vprod_2, a2[2], vbc, vl);
        vprod_3 = __riscv_vwmaccsu(vprod_3, a3[2], vbc, vl);
      }
      a0 += k;
      vacc0 = __riscv_vwadd_wv(vacc0, vprod_0, vl);
      a1 += k;
      vacc1 = __riscv_vwadd_wv(vacc1, vprod_1, vl);
      a2 += k;
      vacc2 = __riscv_vwadd_wv(vacc2, vprod_2, vl);
      a3 += k;
      vacc3 = __riscv_vwadd_wv(vacc3, vprod_3, vl);
    }

    // i32 -> f32
    vfloat32m4_t vout0 = __riscv_vfcvt_f(vacc0, vl);
    vfloat32m4_t vout1 = __riscv_vfcvt_f(vacc1, vl);
    vfloat32m4_t vout2 = __riscv_vfcvt_f(vacc2, vl);
    vfloat32m4_t vout3 = __riscv_vfcvt_f(vacc3, vl);

    const vfloat32m4_t vkzp = __riscv_vle32_v_f32m4(kzp, vl);
    const vfloat32m4_t vbiased_kzp = __riscv_vfadd(vkzp, 2.0f, vl);
    vout0 = __riscv_vfnmsac(vout0, row_sum[0], vbiased_kzp, vl);
    vout0 = __riscv_vfmacc(vout0, (float) kc * (float) vinput_zero_point0, vkzp, vl);
    vout1 = __riscv_vfnmsac(vout1, row_sum[1], vbiased_kzp, vl);
    vout1 = __riscv_vfmacc(vout1, (float) kc * (float) vinput_zero_point1, vkzp, vl);
    vout2 = __riscv_vfnmsac(vout2, row_sum[2], vbiased_kzp, vl);
    vout2 = __riscv_vfmacc(vout2, (float) kc * (float) vinput_zero_point2, vkzp, vl);
    vout3 = __riscv_vfnmsac(vout3, row_sum[3], vbiased_kzp, vl);
    vout3 = __riscv_vfmacc(vout3, (float) kc * (float) vinput_zero_point3, vkzp, vl);

    // vout * input_scale
    const float vinput_scale0 = quantization_params[0].inv_scale;
    const float vinput_scale1 = quantization_params[1].inv_scale;
    const float vinput_scale2 = quantization_params[2].inv_scale;
    const float vinput_scale3 = quantization_params[3].inv_scale;
    vout0 = __riscv_vfmul(vout0, vinput_scale0, vl);
    vout1 = __riscv_vfmul(vout1, vinput_scale1, vl);
    vout2 = __riscv_vfmul(vout2, vinput_scale2, vl);
    vout3 = __riscv_vfmul(vout3, vinput_scale3, vl);

    const vfloat32m4_t vfilter_output_scale = __riscv_vle32_v_f32m4((const float*) w, vl);
    w = (const float*) w + nr;
    vout0 = __riscv_vfmul(vout0, vfilter_output_scale, vl);
    vout1 = __riscv_vfmul(vout1, vfilter_output_scale, vl);
    vout2 = __riscv_vfmul(vout2, vfilter_output_scale, vl);
    vout3 = __riscv_vfmul(vout3, vfilter_output_scale, vl);

    const vfloat32m4_t vbias = __riscv_vle32_v_f32m4((const float*) w, vl);
    w = (const float*) w + nr;
    vout0 = __riscv_vfadd(vout0, vbias, vl);
    vout1 = __riscv_vfadd(vout1, vbias, vl);
    vout2 = __riscv_vfadd(vout2, vbias, vl);
    vout3 = __riscv_vfadd(vout3, vbias, vl);

    vfloat16m2_t vfp16out0 = __riscv_vfncvt_f(vout0, vl);
    vfloat16m2_t vfp16out1 = __riscv_vfncvt_f(vout1, vl);
    vfloat16m2_t vfp16out2 = __riscv_vfncvt_f(vout2, vl);
    vfloat16m2_t vfp16out3 = __riscv_vfncvt_f(vout3, vl);

    const xnn_float16 vmin = params->scalar.min;
    vfp16out0 = __riscv_vfmax(vfp16out0, vmin, vl);
    vfp16out1 = __riscv_vfmax(vfp16out1, vmin, vl);
    vfp16out2 = __riscv_vfmax(vfp16out2, vmin, vl);
    vfp16out3 = __riscv_vfmax(vfp16out3, vmin, vl);
    const xnn_float16 vmax = params->scalar.max;
    vfp16out0 = __riscv_vfmin(vfp16out0, vmax, vl);
    vfp16out1 = __riscv_vfmin(vfp16out1, vmax, vl);
    vfp16out2 = __riscv_vfmin(vfp16out2, vmax, vl);
    vfp16out3 = __riscv_vfmin(vfp16out3, vmax, vl);

    // store 4 x vl results to c
    __riscv_vse16(c0, vfp16out0, vl);
    c0 = (xnn_float16*) ((uintptr_t) c0 + cn_stride);
    __riscv_vse16(c1, vfp16out1, vl);
    c1 = (xnn_float16*) ((uintptr_t) c1 + cn_stride);
    __riscv_vse16(c2, vfp16out2, vl);
    c2 = (xnn_float16*) ((uintptr_t) c2 + cn_stride);
    __riscv_vse16(c3, vfp16out3, vl);
    c3 = (xnn_float16*) ((uintptr_t) c3 + cn_stride);

    a0 = (const int8_t*) ((uintptr_t) a0 - kc);
    a1 = (const int8_t*) ((uintptr_t) a1 - kc);
    a2 = (const int8_t*) ((uintptr_t) a2 - kc);
    a3 = (const int8_t*) ((uintptr_t) a3 - kc);

  } while (nc != 0);
}
