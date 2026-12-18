// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-gemm/c4-hvx.c.in
//   Generator: tools/xngen
//
// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/intrinsics-polyfill.h"  // for Q6_V_vstu_variable
#include "src/xnnpack/math.h"
#include "src/xnnpack/simd/f32-hvx.h"
#include "src/xnnpack/simd/s32-hvx.h"
#include "src/xnnpack/unaligned.h"



void xnn_qd8_f32_qb4w_gemm_minmax_ukernel_2x128c4__hvx(
    size_t mr,
    size_t nc,
    size_t kc,
    const int8_t* restrict a,
    size_t a_stride,
    const void* restrict w,
    float* restrict c,
    size_t cm_stride,
    size_t cn_stride,
    const struct xnn_f32_qb4w_minmax_params* restrict params,
    const struct xnn_qd8_quantization_params* restrict quantization_params) XNN_OOB_READS
{
  assert(mr != 0);
  assert(mr <= 2);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(int8_t) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  kc = round_up_po2(kc, 4 * sizeof(int8_t));
  const int8_t* a0 = a;
  float* c0 = c;
  const int8_t* a1 = (const int8_t*) ((uintptr_t) a0 + a_stride);
  float* c1 = (float*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 2) {
    a1 = a0;
    c1 = c0;
  }


  const size_t bl = params->scalar.blocksize;
  assert(bl <= kc);
  assert(bl != 0);
  assert(bl % 32 == 0);
  const HVX_Vector vmask = Q6_Vb_vsplat_R(0xF0);
  do {
    const float* ksum_ptr = (const float*) w;
    w = (const float*) w + 128;
    HVX_Vector vout0x0 = Q6_V_vzero();
    HVX_Vector vout0x1 = Q6_V_vzero();
    HVX_Vector vout0x2 = Q6_V_vzero();
    HVX_Vector vout0x3 = Q6_V_vzero();
    HVX_Vector vout1x0 = Q6_V_vzero();
    HVX_Vector vout1x1 = Q6_V_vzero();
    HVX_Vector vout1x2 = Q6_V_vzero();
    HVX_Vector vout1x3 = Q6_V_vzero();

    const HVX_VectorPair vzero_pair = Q6_W_vzero();
    for (size_t kb = 0; kb < kc; kb += bl) {
      HVX_Vector vacc0x0 = Q6_V_vzero();
      HVX_Vector vacc0x1 = Q6_V_vzero();
      HVX_Vector vacc0x2 = Q6_V_vzero();
      HVX_Vector vacc0x3 = Q6_V_vzero();
      HVX_Vector vacc1x0 = Q6_V_vzero();
      HVX_Vector vacc1x1 = Q6_V_vzero();
      HVX_Vector vacc1x2 = Q6_V_vzero();
      HVX_Vector vacc1x3 = Q6_V_vzero();
      size_t k = bl;
      // Use unaligned loads if activation pointer or row stride is not 4-byte aligned.
      if (((((uintptr_t) a) | a_stride) & (sizeof(int32_t) - 1)) != 0) {
        for (; k >= 8 * sizeof(int8_t); k -= 8 * sizeof(int8_t)) {
          const HVX_Vector va0x0123 = Q6_V_vsplat_R(unaligned_load_s32(a0));
          const HVX_Vector va0x4567 = Q6_V_vsplat_R(unaligned_load_s32(a0 + 4)); a0 += 8;
          const HVX_Vector va1x0123 = Q6_V_vsplat_R(unaligned_load_s32(a1));
          const HVX_Vector va1x4567 = Q6_V_vsplat_R(unaligned_load_s32(a1 + 4)); a1 += 8;

          const HVX_Vector vw0 = *((const HVX_UVector*) w); w = (const int8_t*) w + 128;
          const HVX_Vector vb0x0123 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vw0, 4), vmask);
          const HVX_Vector vb0x4567 = Q6_V_vand_VV(vw0, vmask);
          const HVX_Vector vw1 = *((const HVX_UVector*) w); w = (const int8_t*) w + 128;
          const HVX_Vector vb1x0123 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vw1, 4), vmask);
          const HVX_Vector vb1x4567 = Q6_V_vand_VV(vw1, vmask);
          const HVX_Vector vw2 = *((const HVX_UVector*) w); w = (const int8_t*) w + 128;
          const HVX_Vector vb2x0123 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vw2, 4), vmask);
          const HVX_Vector vb2x4567 = Q6_V_vand_VV(vw2, vmask);
          const HVX_Vector vw3 = *((const HVX_UVector*) w); w = (const int8_t*) w + 128;
          const HVX_Vector vb3x0123 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vw3, 4), vmask);
          const HVX_Vector vb3x4567 = Q6_V_vand_VV(vw3, vmask);

          vacc0x0 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x0, va0x0123, vb0x0123);
          vacc0x1 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x1, va0x0123, vb1x0123);
          vacc0x2 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x2, va0x0123, vb2x0123);
          vacc0x3 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x3, va0x0123, vb3x0123);
          vacc1x0 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x0, va1x0123, vb0x0123);
          vacc1x1 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x1, va1x0123, vb1x0123);
          vacc1x2 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x2, va1x0123, vb2x0123);
          vacc1x3 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x3, va1x0123, vb3x0123);
          vacc0x0 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x0, va0x4567, vb0x4567);
          vacc0x1 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x1, va0x4567, vb1x4567);
          vacc0x2 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x2, va0x4567, vb2x4567);
          vacc0x3 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x3, va0x4567, vb3x4567);
          vacc1x0 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x0, va1x4567, vb0x4567);
          vacc1x1 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x1, va1x4567, vb1x4567);
          vacc1x2 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x2, va1x4567, vb2x4567);
          vacc1x3 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x3, va1x4567, vb3x4567);
        }
      } else {
        for (; k >= 8 * sizeof(int8_t); k -= 8 * sizeof(int8_t)) {
          const HVX_Vector va0x0123 = Q6_V_vsplat_R(*((const int32_t*) a0));
          const HVX_Vector va0x4567 = Q6_V_vsplat_R(*((const int32_t*) (a0 + 4))); a0 += 8;
          const HVX_Vector va1x0123 = Q6_V_vsplat_R(*((const int32_t*) a1));
          const HVX_Vector va1x4567 = Q6_V_vsplat_R(*((const int32_t*) (a1 + 4))); a1 += 8;

          const HVX_Vector vw0 = *((const HVX_UVector*) w); w = (const int8_t*) w + 128;
          const HVX_Vector vb0x0123 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vw0, 4), vmask);
          const HVX_Vector vb0x4567 = Q6_V_vand_VV(vw0, vmask);
          const HVX_Vector vw1 = *((const HVX_UVector*) w); w = (const int8_t*) w + 128;
          const HVX_Vector vb1x0123 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vw1, 4), vmask);
          const HVX_Vector vb1x4567 = Q6_V_vand_VV(vw1, vmask);
          const HVX_Vector vw2 = *((const HVX_UVector*) w); w = (const int8_t*) w + 128;
          const HVX_Vector vb2x0123 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vw2, 4), vmask);
          const HVX_Vector vb2x4567 = Q6_V_vand_VV(vw2, vmask);
          const HVX_Vector vw3 = *((const HVX_UVector*) w); w = (const int8_t*) w + 128;
          const HVX_Vector vb3x0123 = Q6_V_vand_VV(Q6_Vw_vasl_VwR(vw3, 4), vmask);
          const HVX_Vector vb3x4567 = Q6_V_vand_VV(vw3, vmask);

          vacc0x0 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x0, va0x0123, vb0x0123);
          vacc0x1 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x1, va0x0123, vb1x0123);
          vacc0x2 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x2, va0x0123, vb2x0123);
          vacc0x3 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x3, va0x0123, vb3x0123);
          vacc1x0 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x0, va1x0123, vb0x0123);
          vacc1x1 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x1, va1x0123, vb1x0123);
          vacc1x2 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x2, va1x0123, vb2x0123);
          vacc1x3 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x3, va1x0123, vb3x0123);
          vacc0x0 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x0, va0x4567, vb0x4567);
          vacc0x1 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x1, va0x4567, vb1x4567);
          vacc0x2 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x2, va0x4567, vb2x4567);
          vacc0x3 = Q6_Vw_vrmpyacc_VwVbVb(vacc0x3, va0x4567, vb3x4567);
          vacc1x0 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x0, va1x4567, vb0x4567);
          vacc1x1 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x1, va1x4567, vb1x4567);
          vacc1x2 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x2, va1x4567, vb2x4567);
          vacc1x3 = Q6_Vw_vrmpyacc_VwVbVb(vacc1x3, va1x4567, vb3x4567);
        }
      }

      const HVX_Vector vbf16_0 = *((const HVX_UVector*) w); w = (const uint16_t*) w + 64;
      const HVX_VectorPair vscale_pair_0 = Q6_Ww_vunpackoor_WwVh(vzero_pair, vbf16_0);
      const HVX_Vector vfilter_output_scale0 = Q6_V_lo_W(vscale_pair_0);
      const HVX_Vector vfilter_output_scale1 = Q6_V_hi_W(vscale_pair_0);
      const HVX_Vector vbf16_1 = *((const HVX_UVector*) w); w = (const uint16_t*) w + 64;
      const HVX_VectorPair vscale_pair_1 = Q6_Ww_vunpackoor_WwVh(vzero_pair, vbf16_1);
      const HVX_Vector vfilter_output_scale2 = Q6_V_lo_W(vscale_pair_1);
      const HVX_Vector vfilter_output_scale3 = Q6_V_hi_W(vscale_pair_1);

      vout0x0 = xnn_fmadd_f32(xnn_cvt_f32_s32(vacc0x0), vfilter_output_scale0, vout0x0);
      vout0x1 = xnn_fmadd_f32(xnn_cvt_f32_s32(vacc0x1), vfilter_output_scale1, vout0x1);
      vout0x2 = xnn_fmadd_f32(xnn_cvt_f32_s32(vacc0x2), vfilter_output_scale2, vout0x2);
      vout0x3 = xnn_fmadd_f32(xnn_cvt_f32_s32(vacc0x3), vfilter_output_scale3, vout0x3);
      vout1x0 = xnn_fmadd_f32(xnn_cvt_f32_s32(vacc1x0), vfilter_output_scale0, vout1x0);
      vout1x1 = xnn_fmadd_f32(xnn_cvt_f32_s32(vacc1x1), vfilter_output_scale1, vout1x1);
      vout1x2 = xnn_fmadd_f32(xnn_cvt_f32_s32(vacc1x2), vfilter_output_scale2, vout1x2);
      vout1x3 = xnn_fmadd_f32(xnn_cvt_f32_s32(vacc1x3), vfilter_output_scale3, vout1x3);
    }


    const HVX_Vector vksum0 = *((const HVX_UVector*) (ksum_ptr + 0));
    const HVX_Vector vksum1 = *((const HVX_UVector*) (ksum_ptr + 32));
    const HVX_Vector vksum2 = *((const HVX_UVector*) (ksum_ptr + 64));
    const HVX_Vector vksum3 = *((const HVX_UVector*) (ksum_ptr + 96));
    const HVX_Vector vinput_zero_point0 = Q6_V_vsplat_R(float_as_uint32((float) quantization_params[0].zero_point));
    const HVX_Vector vinput_scale0 = Q6_V_vsplat_R(float_as_uint32(quantization_params[0].inv_scale));
    vout0x0 = xnn_fmadd_f32(vksum0, vinput_zero_point0, vout0x0);
    vout0x0 = xnn_mul_f32(vout0x0, vinput_scale0);
    vout0x1 = xnn_fmadd_f32(vksum1, vinput_zero_point0, vout0x1);
    vout0x1 = xnn_mul_f32(vout0x1, vinput_scale0);
    vout0x2 = xnn_fmadd_f32(vksum2, vinput_zero_point0, vout0x2);
    vout0x2 = xnn_mul_f32(vout0x2, vinput_scale0);
    vout0x3 = xnn_fmadd_f32(vksum3, vinput_zero_point0, vout0x3);
    vout0x3 = xnn_mul_f32(vout0x3, vinput_scale0);
    const HVX_Vector vinput_zero_point1 = Q6_V_vsplat_R(float_as_uint32((float) quantization_params[1].zero_point));
    const HVX_Vector vinput_scale1 = Q6_V_vsplat_R(float_as_uint32(quantization_params[1].inv_scale));
    vout1x0 = xnn_fmadd_f32(vksum0, vinput_zero_point1, vout1x0);
    vout1x0 = xnn_mul_f32(vout1x0, vinput_scale1);
    vout1x1 = xnn_fmadd_f32(vksum1, vinput_zero_point1, vout1x1);
    vout1x1 = xnn_mul_f32(vout1x1, vinput_scale1);
    vout1x2 = xnn_fmadd_f32(vksum2, vinput_zero_point1, vout1x2);
    vout1x2 = xnn_mul_f32(vout1x2, vinput_scale1);
    vout1x3 = xnn_fmadd_f32(vksum3, vinput_zero_point1, vout1x3);
    vout1x3 = xnn_mul_f32(vout1x3, vinput_scale1);

    const HVX_Vector vbias0 = *((const HVX_UVector*) w); w = (const float*) w + 32;
    vout0x0 = xnn_add_f32(vout0x0, vbias0);
    vout1x0 = xnn_add_f32(vout1x0, vbias0);
    const HVX_Vector vbias1 = *((const HVX_UVector*) w); w = (const float*) w + 32;
    vout0x1 = xnn_add_f32(vout0x1, vbias1);
    vout1x1 = xnn_add_f32(vout1x1, vbias1);
    const HVX_Vector vbias2 = *((const HVX_UVector*) w); w = (const float*) w + 32;
    vout0x2 = xnn_add_f32(vout0x2, vbias2);
    vout1x2 = xnn_add_f32(vout1x2, vbias2);
    const HVX_Vector vbias3 = *((const HVX_UVector*) w); w = (const float*) w + 32;
    vout0x3 = xnn_add_f32(vout0x3, vbias3);
    vout1x3 = xnn_add_f32(vout1x3, vbias3);
    const HVX_Vector vmin = Q6_V_vsplat_R(float_as_uint32(params->scalar.min));
    const HVX_Vector vmax = Q6_V_vsplat_R(float_as_uint32(params->scalar.max));
    vout0x0 = xnn_max_f32(vout0x0, vmin);
    vout0x0 = xnn_min_f32(vout0x0, vmax);
    vout0x1 = xnn_max_f32(vout0x1, vmin);
    vout0x1 = xnn_min_f32(vout0x1, vmax);
    vout0x2 = xnn_max_f32(vout0x2, vmin);
    vout0x2 = xnn_min_f32(vout0x2, vmax);
    vout0x3 = xnn_max_f32(vout0x3, vmin);
    vout0x3 = xnn_min_f32(vout0x3, vmax);
    vout1x0 = xnn_max_f32(vout1x0, vmin);
    vout1x0 = xnn_min_f32(vout1x0, vmax);
    vout1x1 = xnn_max_f32(vout1x1, vmin);
    vout1x1 = xnn_min_f32(vout1x1, vmax);
    vout1x2 = xnn_max_f32(vout1x2, vmin);
    vout1x2 = xnn_min_f32(vout1x2, vmax);
    vout1x3 = xnn_max_f32(vout1x3, vmin);
    vout1x3 = xnn_min_f32(vout1x3, vmax);

    if XNN_LIKELY(nc >= 128) {
      *((HVX_UVector*)(c0 + 0)) = vout0x0;
      *((HVX_UVector*)(c0 + 32)) = vout0x1;
      *((HVX_UVector*)(c0 + 64)) = vout0x2;
      *((HVX_UVector*)(c0 + 96)) = vout0x3;
      c0 = (float*) ((uintptr_t) c0 + cn_stride);
      a0 = (const int8_t*) ((uintptr_t) a0 - kc);
      *((HVX_UVector*)(c1 + 0)) = vout1x0;
      *((HVX_UVector*)(c1 + 32)) = vout1x1;
      *((HVX_UVector*)(c1 + 64)) = vout1x2;
      *((HVX_UVector*)(c1 + 96)) = vout1x3;
      c1 = (float*) ((uintptr_t) c1 + cn_stride);
      a1 = (const int8_t*) ((uintptr_t) a1 - kc);

      nc -= 128;
    } else {
      const size_t nc_tail = min(nc, 32);
      Q6_V_vstu_variable(c0, nc_tail * sizeof(float), vout0x0);
      Q6_V_vstu_variable(c1, nc_tail * sizeof(float), vout1x0);
      if (nc > 32) {
        const size_t nc_tail = min(nc - 32, 32);
        Q6_V_vstu_variable(c0 + 32, nc_tail * sizeof(float), vout0x1);
        Q6_V_vstu_variable(c1 + 32, nc_tail * sizeof(float), vout1x1);
      }
      if (nc > 64) {
        const size_t nc_tail = min(nc - 64, 32);
        Q6_V_vstu_variable(c0 + 64, nc_tail * sizeof(float), vout0x2);
        Q6_V_vstu_variable(c1 + 64, nc_tail * sizeof(float), vout1x2);
      }
      if (nc > 96) {
        const size_t nc_tail = min(nc - 96, 32);
        Q6_V_vstu_variable(c0 + 96, nc_tail * sizeof(float), vout0x3);
        Q6_V_vstu_variable(c1 + 96, nc_tail * sizeof(float), vout1x3);
      }
      nc = 0;
    }
  } while (nc != 0);
}
