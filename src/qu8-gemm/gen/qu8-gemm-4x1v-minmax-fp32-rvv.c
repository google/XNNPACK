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

void xnn_qu8_gemm_minmax_fp32_ukernel_4x1v__rvv(
    size_t mr,
    size_t nc,
    size_t kc,
    const void* restrict a_ptr,
    size_t a_stride,
    const void* restrict w,
    void* restrict c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    const void* restrict params_ptr)
{
  const uint8_t* a = (const uint8_t*) a_ptr;
  uint8_t* c = (uint8_t*) c_ptr;
  const union xnn_qu8_conv_minmax_params* params = (const union xnn_qu8_conv_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 4);
  assert(nc != 0);
  assert(kc != 0);

  const uint8_t* a0 = a;
  uint8_t* c0 = c;
  const uint8_t* a1 = (const uint8_t*) ((uintptr_t) a0 + a_stride);
  uint8_t* c1 = (uint8_t*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    a1 = a0;
    c1 = c0;
  }
  const uint8_t* a2 = (const uint8_t*) ((uintptr_t) a1 + a_stride);
  uint8_t* c2 = (uint8_t*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    a2 = a1;
    c2 = c1;
  }
  const uint8_t* a3 = (const uint8_t*) ((uintptr_t) a2 + a_stride);
  uint8_t* c3 = (uint8_t*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 4) {
    a3 = a2;
    c3 = c2;
  }

  const size_t nr = __riscv_vsetvlmax_e32m4();
  size_t vl = nr;

  const float vscale = params->fp32_scalar.scale;
  const int32_t output_min_less_zero_point = (int32_t) params->fp32_scalar.output_min - (int32_t) params->fp32_scalar.output_zero_point;
  const int32_t output_max_less_zero_point = (int32_t) params->fp32_scalar.output_max - (int32_t) params->fp32_scalar.output_zero_point;
  const int32_t output_zero_point = params->fp32_scalar.output_zero_point;
  const int32_t vb_zero_point = params->fp32_scalar.kernel_zero_point;
  do {
    if XNN_UNLIKELY(nc < nr) {
      vl = __riscv_vsetvl_e32m4(nc);
    }
    nc = nc - vl;

    vint32m4_t vacc0 = __riscv_vle32_v_i32m4((const int32_t*)w, vl);
    vint32m4_t vacc1 = vacc0;
    vint32m4_t vacc2 = vacc0;
    vint32m4_t vacc3 = vacc0;

    w = (const int32_t*) w + nr;

    size_t k = kc;
    do {
      const int32_t va0 = (int32_t)(uint32_t) *a0++;
      const int32_t va1 = (int32_t)(uint32_t) *a1++;
      const int32_t va2 = (int32_t)(uint32_t) *a2++;
      const int32_t va3 = (int32_t)(uint32_t) *a3++;

      const vuint8m1_t vb = __riscv_vle8_v_u8m1((const uint8_t*) w, vl);
      const vint16m2_t vb0 = __riscv_vsub(__riscv_vreinterpret_i16m2(__riscv_vzext_vf2(vb, vl)), vb_zero_point, vl);

      w = (const uint8_t*) w + nr;

      vacc0 = __riscv_vwmacc(vacc0, va0, vb0, vl);
      vacc1 = __riscv_vwmacc(vacc1, va1, vb0, vl);
      vacc2 = __riscv_vwmacc(vacc2, va2, vb0, vl);
      vacc3 = __riscv_vwmacc(vacc3, va3, vb0, vl);

      k -= sizeof(uint8_t);
    } while (k != 0);

    vfloat32m4_t vfacc0 = __riscv_vfcvt_f(vacc0, vl);
    vfloat32m4_t vfacc1 = __riscv_vfcvt_f(vacc1, vl);
    vfloat32m4_t vfacc2 = __riscv_vfcvt_f(vacc2, vl);
    vfloat32m4_t vfacc3 = __riscv_vfcvt_f(vacc3, vl);

    vfacc0 = __riscv_vfmul(vfacc0, vscale, vl);
    vfacc1 = __riscv_vfmul(vfacc1, vscale, vl);
    vfacc2 = __riscv_vfmul(vfacc2, vscale, vl);
    vfacc3 = __riscv_vfmul(vfacc3, vscale, vl);

    vfacc0 = __riscv_vfmax(vfacc0, output_min_less_zero_point, vl);
    vfacc1 = __riscv_vfmax(vfacc1, output_min_less_zero_point, vl);
    vfacc2 = __riscv_vfmax(vfacc2, output_min_less_zero_point, vl);
    vfacc3 = __riscv_vfmax(vfacc3, output_min_less_zero_point, vl);
    vfacc0 = __riscv_vfmin(vfacc0, output_max_less_zero_point, vl);
    vfacc1 = __riscv_vfmin(vfacc1, output_max_less_zero_point, vl);
    vfacc2 = __riscv_vfmin(vfacc2, output_max_less_zero_point, vl);
    vfacc3 = __riscv_vfmin(vfacc3, output_max_less_zero_point, vl);

    vint16m2_t vout0 = __riscv_vfncvt_x(vfacc0, vl);
    vint16m2_t vout1 = __riscv_vfncvt_x(vfacc1, vl);
    vint16m2_t vout2 = __riscv_vfncvt_x(vfacc2, vl);
    vint16m2_t vout3 = __riscv_vfncvt_x(vfacc3, vl);

    vout0 = __riscv_vadd(vout0, (int16_t) output_zero_point, vl);
    vout1 = __riscv_vadd(vout1, (int16_t) output_zero_point, vl);
    vout2 = __riscv_vadd(vout2, (int16_t) output_zero_point, vl);
    vout3 = __riscv_vadd(vout3, (int16_t) output_zero_point, vl);

    vuint8m1_t vout80 = __riscv_vncvt_x(__riscv_vreinterpret_u16m2(vout0), vl);
    vuint8m1_t vout81 = __riscv_vncvt_x(__riscv_vreinterpret_u16m2(vout1), vl);
    vuint8m1_t vout82 = __riscv_vncvt_x(__riscv_vreinterpret_u16m2(vout2), vl);
    vuint8m1_t vout83 = __riscv_vncvt_x(__riscv_vreinterpret_u16m2(vout3), vl);

    __riscv_vse8(c0, vout80, vl);
    c0 = (uint8_t*) ((uintptr_t) c0 + cn_stride);
    __riscv_vse8(c1, vout81, vl);
    c1 = (uint8_t*) ((uintptr_t) c1 + cn_stride);
    __riscv_vse8(c2, vout82, vl);
    c2 = (uint8_t*) ((uintptr_t) c2 + cn_stride);
    __riscv_vse8(c3, vout83, vl);
    c3 = (uint8_t*) ((uintptr_t) c3 + cn_stride);

    a0 = (const uint8_t*) ((uintptr_t) a0 - kc);
    a1 = (const uint8_t*) ((uintptr_t) a1 - kc);
    a2 = (const uint8_t*) ((uintptr_t) a2 - kc);
    a3 = (const uint8_t*) ((uintptr_t) a3 - kc);

  } while (nc != 0);
}
