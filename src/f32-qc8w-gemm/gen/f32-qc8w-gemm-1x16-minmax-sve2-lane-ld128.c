// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-gemm/neon-ld128.c.in
//   Generator: tools/xngen
//
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <arm_neon.h>
#include <arm_sve.h>
#if __has_include(<arm_neon_sve_bridge.h>)
#include <arm_neon_sve_bridge.h>
#else
static inline float32x4_t svget_neonq_f32(svfloat32_t z) {
  float32x4_t q;
  __asm__("" : "=w"(q) : "0"(z));
  return q;
}
#endif
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/microparams.h"


void xnn_f32_qc8w_gemm_minmax_ukernel_1x16__sve2_lane_ld128(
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
  const float* a = (const float*) a_ptr;
  float* c = (float*) c_ptr;
  const struct xnn_f32_minmax_params* params = (const struct xnn_f32_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 1);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(float) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  const float* a0 = a;
  float* c0 = c;
  // 4 lanes of the SVE vector, valid for any vector length >= 128 bits.
  const svbool_t pg = svptrue_pat_b32(SV_VL4);

  do {
    float32x4_t vacc0x0 = vld1q_f32(w); w = (const float*) w + 4;
    float32x4_t vacc0x1 = vld1q_f32(w); w = (const float*) w + 4;
    float32x4_t vacc0x2 = vld1q_f32(w); w = (const float*) w + 4;
    float32x4_t vacc0x3 = vld1q_f32(w); w = (const float*) w + 4;

    size_t k = kc;
    if XNN_LIKELY(k >= 4 * sizeof(float)) {
      do {
        const float32x4_t va0 = vld1q_f32(a0); a0 += 4;


        const float32x4_t vb0123c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        const float32x4_t vb89ABc0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 8)));
        const float32x4_t vbCDEFc0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 12)));
        w = (const int8_t*) w + 16;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c0, vget_low_f32(va0), 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c0, vget_low_f32(va0), 0);
        vacc0x2 = vfmaq_lane_f32(vacc0x2, vb89ABc0, vget_low_f32(va0), 0);
        vacc0x3 = vfmaq_lane_f32(vacc0x3, vbCDEFc0, vget_low_f32(va0), 0);

        const float32x4_t vb0123c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        const float32x4_t vb89ABc1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 8)));
        const float32x4_t vbCDEFc1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 12)));
        w = (const int8_t*) w + 16;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c1, vget_low_f32(va0), 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c1, vget_low_f32(va0), 1);
        vacc0x2 = vfmaq_lane_f32(vacc0x2, vb89ABc1, vget_low_f32(va0), 1);
        vacc0x3 = vfmaq_lane_f32(vacc0x3, vbCDEFc1, vget_low_f32(va0), 1);

        const float32x4_t vb0123c2 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c2 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        const float32x4_t vb89ABc2 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 8)));
        const float32x4_t vbCDEFc2 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 12)));
        w = (const int8_t*) w + 16;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c2, vget_high_f32(va0), 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c2, vget_high_f32(va0), 0);
        vacc0x2 = vfmaq_lane_f32(vacc0x2, vb89ABc2, vget_high_f32(va0), 0);
        vacc0x3 = vfmaq_lane_f32(vacc0x3, vbCDEFc2, vget_high_f32(va0), 0);

        const float32x4_t vb0123c3 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c3 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        const float32x4_t vb89ABc3 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 8)));
        const float32x4_t vbCDEFc3 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 12)));
        w = (const int8_t*) w + 16;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c3, vget_high_f32(va0), 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c3, vget_high_f32(va0), 1);
        vacc0x2 = vfmaq_lane_f32(vacc0x2, vb89ABc3, vget_high_f32(va0), 1);
        vacc0x3 = vfmaq_lane_f32(vacc0x3, vbCDEFc3, vget_high_f32(va0), 1);
        k -= 4 * sizeof(float);
      } while (k >= 4 * sizeof(float));
    }

    if XNN_UNLIKELY(k != 0) {
      if XNN_UNLIKELY(k & (2 * sizeof(float))) {
        const float32x2_t va0 = vld1_f32(a0); a0 += 2;


        const float32x4_t vb0123c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        const float32x4_t vb89ABc0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 8)));
        const float32x4_t vbCDEFc0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 12)));
        w = (const int8_t*) w + 16;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c0, va0, 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c0, va0, 0);
        vacc0x2 = vfmaq_lane_f32(vacc0x2, vb89ABc0, va0, 0);
        vacc0x3 = vfmaq_lane_f32(vacc0x3, vbCDEFc0, va0, 0);

        const float32x4_t vb0123c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        const float32x4_t vb89ABc1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 8)));
        const float32x4_t vbCDEFc1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 12)));
        w = (const int8_t*) w + 16;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c1, va0, 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c1, va0, 1);
        vacc0x2 = vfmaq_lane_f32(vacc0x2, vb89ABc1, va0, 1);
        vacc0x3 = vfmaq_lane_f32(vacc0x3, vbCDEFc1, va0, 1);
      }
      if XNN_UNLIKELY(k & (1 * sizeof(float))) {
        const float32x4_t va0 = vld1q_dup_f32(a0); a0 += 1;

        const float32x4_t vb0123 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        const float32x4_t vb89AB = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 8)));
        const float32x4_t vbCDEF = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 12)));
        w = (const int8_t*) w + 16;

        vacc0x0 = vfmaq_f32(vacc0x0, va0, vb0123);
        vacc0x1 = vfmaq_f32(vacc0x1, va0, vb4567);
        vacc0x2 = vfmaq_f32(vacc0x2, va0, vb89AB);
        vacc0x3 = vfmaq_f32(vacc0x3, va0, vbCDEF);
      }
    }
    const float32x4_t vscale0123 = vld1q_f32(w); w = ((const float*) w + 4);
    const float32x4_t vscale4567 = vld1q_f32(w); w = ((const float*) w + 4);
    const float32x4_t vscale89AB = vld1q_f32(w); w = ((const float*) w + 4);
    const float32x4_t vscaleCDEF = vld1q_f32(w); w = ((const float*) w + 4);
    vacc0x0 = vmulq_f32(vacc0x0, vscale0123);
    vacc0x1 = vmulq_f32(vacc0x1, vscale4567);
    vacc0x2 = vmulq_f32(vacc0x2, vscale89AB);
    vacc0x3 = vmulq_f32(vacc0x3, vscaleCDEF);
    const float32x4_t vmax = vdupq_n_f32(params->scalar.max);
    vacc0x0 = vminq_f32(vacc0x0, vmax);
    vacc0x1 = vminq_f32(vacc0x1, vmax);
    vacc0x2 = vminq_f32(vacc0x2, vmax);
    vacc0x3 = vminq_f32(vacc0x3, vmax);

    const float32x4_t vmin = vdupq_n_f32(params->scalar.min);
    vacc0x0 = vmaxq_f32(vacc0x0, vmin);
    vacc0x1 = vmaxq_f32(vacc0x1, vmin);
    vacc0x2 = vmaxq_f32(vacc0x2, vmin);
    vacc0x3 = vmaxq_f32(vacc0x3, vmin);

    if XNN_LIKELY(nc >= 16) {
      vst1q_f32(c0, vacc0x0);
      vst1q_f32(c0 + 4, vacc0x1);
      vst1q_f32(c0 + 8, vacc0x2);
      vst1q_f32(c0 + 12, vacc0x3);
      c0 = (float*) ((uintptr_t) c0 + cn_stride);

      a0 = (const float*) ((uintptr_t) a0 - kc);

      nc -= 16;

    } else {
      if (nc & 8) {
        vst1q_f32(c0, vacc0x0); c0 += 4;
        vst1q_f32(c0, vacc0x1); c0 += 4;

        vacc0x0 = vacc0x2;
        vacc0x1 = vacc0x3;
      }
      if (nc & 4) {
        vst1q_f32(c0, vacc0x0); c0 += 4;

        vacc0x0 = vacc0x1;
        vacc0x1 = vacc0x2;
        vacc0x2 = vacc0x3;
      }
      float32x2_t vacc0 = vget_low_f32(vacc0x0);
      if (nc & 2) {
        vst1_f32(c0, vacc0); c0 += 2;

        vacc0 = vget_high_f32(vacc0x0);
      }
      if (nc & 1) {
        vst1_lane_f32(c0, vacc0, 0);
      }

      nc = 0;
    }
  } while (nc != 0);
}
