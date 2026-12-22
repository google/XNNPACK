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
#include "src/xnnpack/prefetch.h"


void xnn_f32_qc8w_gemm_minmax_ukernel_8x8__sve2_lane_ld128_prfm(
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
  assert(mr <= 8);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(float) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  const float* a0 = a;
  float* c0 = c;
  const float* a1 = (const float*) ((uintptr_t) a0 + a_stride);
  float* c1 = (float*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    a1 = a0;
    c1 = c0;
  }
  const float* a2 = (const float*) ((uintptr_t) a1 + a_stride);
  float* c2 = (float*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    a2 = a1;
    c2 = c1;
  }
  const float* a3 = (const float*) ((uintptr_t) a2 + a_stride);
  float* c3 = (float*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 4) {
    a3 = a2;
    c3 = c2;
  }
  const float* a4 = (const float*) ((uintptr_t) a3 + a_stride);
  float* c4 = (float*) ((uintptr_t) c3 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 4) {
    a4 = a3;
    c4 = c3;
  }
  const float* a5 = (const float*) ((uintptr_t) a4 + a_stride);
  float* c5 = (float*) ((uintptr_t) c4 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 6) {
    a5 = a4;
    c5 = c4;
  }
  const float* a6 = (const float*) ((uintptr_t) a5 + a_stride);
  float* c6 = (float*) ((uintptr_t) c5 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 6) {
    a6 = a5;
    c6 = c5;
  }
  const float* a7 = (const float*) ((uintptr_t) a6 + a_stride);
  float* c7 = (float*) ((uintptr_t) c6 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 8) {
    a7 = a6;
    c7 = c6;
  }
  // 4 lanes of the SVE vector, valid for any vector length >= 128 bits.
  const svbool_t pg = svptrue_pat_b32(SV_VL4);

  do {
    float32x4_t vacc0x0 = vld1q_f32(w); w = (const float*) w + 4;
    float32x4_t vacc0x1 = vld1q_f32(w); w = (const float*) w + 4;
    float32x4_t vacc1x0 = vacc0x0;
    float32x4_t vacc1x1 = vacc0x1;
    float32x4_t vacc2x0 = vacc0x0;
    float32x4_t vacc2x1 = vacc0x1;
    float32x4_t vacc3x0 = vacc0x0;
    float32x4_t vacc3x1 = vacc0x1;
    float32x4_t vacc4x0 = vacc0x0;
    float32x4_t vacc4x1 = vacc0x1;
    float32x4_t vacc5x0 = vacc0x0;
    float32x4_t vacc5x1 = vacc0x1;
    float32x4_t vacc6x0 = vacc0x0;
    float32x4_t vacc6x1 = vacc0x1;
    float32x4_t vacc7x0 = vacc0x0;
    float32x4_t vacc7x1 = vacc0x1;

    size_t k = kc;
    if XNN_LIKELY(k >= 8 * sizeof(float)) {
      xnn_prefetch_to_l1((const int8_t*) w + 0);
      xnn_prefetch_to_l1((const int8_t*) w + 64);
      xnn_prefetch_to_l1((const int8_t*) w + 128);
      xnn_prefetch_to_l1((const int8_t*) w + 192);
      do {
        const float32x4_t va0 = vld1q_f32(a0); a0 += 4;
        const float32x4_t va1 = vld1q_f32(a1); a1 += 4;
        const float32x4_t va2 = vld1q_f32(a2); a2 += 4;
        const float32x4_t va3 = vld1q_f32(a3); a3 += 4;
        const float32x4_t va4 = vld1q_f32(a4); a4 += 4;
        const float32x4_t va5 = vld1q_f32(a5); a5 += 4;
        const float32x4_t va6 = vld1q_f32(a6); a6 += 4;
        const float32x4_t va7 = vld1q_f32(a7); a7 += 4;
        xnn_prefetch_to_l1((const int8_t*) w + 256);


        const float32x4_t vb0123c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c0, vget_low_f32(va0), 0);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c0, vget_low_f32(va1), 0);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c0, vget_low_f32(va2), 0);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c0, vget_low_f32(va3), 0);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c0, vget_low_f32(va4), 0);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c0, vget_low_f32(va5), 0);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c0, vget_low_f32(va6), 0);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c0, vget_low_f32(va7), 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c0, vget_low_f32(va0), 0);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c0, vget_low_f32(va1), 0);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c0, vget_low_f32(va2), 0);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c0, vget_low_f32(va3), 0);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c0, vget_low_f32(va4), 0);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c0, vget_low_f32(va5), 0);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c0, vget_low_f32(va6), 0);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c0, vget_low_f32(va7), 0);

        const float32x4_t vb0123c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c1, vget_low_f32(va0), 1);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c1, vget_low_f32(va1), 1);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c1, vget_low_f32(va2), 1);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c1, vget_low_f32(va3), 1);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c1, vget_low_f32(va4), 1);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c1, vget_low_f32(va5), 1);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c1, vget_low_f32(va6), 1);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c1, vget_low_f32(va7), 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c1, vget_low_f32(va0), 1);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c1, vget_low_f32(va1), 1);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c1, vget_low_f32(va2), 1);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c1, vget_low_f32(va3), 1);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c1, vget_low_f32(va4), 1);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c1, vget_low_f32(va5), 1);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c1, vget_low_f32(va6), 1);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c1, vget_low_f32(va7), 1);

        const float32x4_t vb0123c2 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c2 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c2, vget_high_f32(va0), 0);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c2, vget_high_f32(va1), 0);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c2, vget_high_f32(va2), 0);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c2, vget_high_f32(va3), 0);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c2, vget_high_f32(va4), 0);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c2, vget_high_f32(va5), 0);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c2, vget_high_f32(va6), 0);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c2, vget_high_f32(va7), 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c2, vget_high_f32(va0), 0);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c2, vget_high_f32(va1), 0);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c2, vget_high_f32(va2), 0);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c2, vget_high_f32(va3), 0);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c2, vget_high_f32(va4), 0);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c2, vget_high_f32(va5), 0);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c2, vget_high_f32(va6), 0);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c2, vget_high_f32(va7), 0);

        const float32x4_t vb0123c3 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c3 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c3, vget_high_f32(va0), 1);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c3, vget_high_f32(va1), 1);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c3, vget_high_f32(va2), 1);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c3, vget_high_f32(va3), 1);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c3, vget_high_f32(va4), 1);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c3, vget_high_f32(va5), 1);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c3, vget_high_f32(va6), 1);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c3, vget_high_f32(va7), 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c3, vget_high_f32(va0), 1);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c3, vget_high_f32(va1), 1);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c3, vget_high_f32(va2), 1);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c3, vget_high_f32(va3), 1);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c3, vget_high_f32(va4), 1);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c3, vget_high_f32(va5), 1);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c3, vget_high_f32(va6), 1);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c3, vget_high_f32(va7), 1);
        const float32x4_t va0_u1 = vld1q_f32(a0); a0 += 4;
        const float32x4_t va1_u1 = vld1q_f32(a1); a1 += 4;
        const float32x4_t va2_u1 = vld1q_f32(a2); a2 += 4;
        const float32x4_t va3_u1 = vld1q_f32(a3); a3 += 4;
        const float32x4_t va4_u1 = vld1q_f32(a4); a4 += 4;
        const float32x4_t va5_u1 = vld1q_f32(a5); a5 += 4;
        const float32x4_t va6_u1 = vld1q_f32(a6); a6 += 4;
        const float32x4_t va7_u1 = vld1q_f32(a7); a7 += 4;


        const float32x4_t vb0123c0_u1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c0_u1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c0_u1, vget_low_f32(va0_u1), 0);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c0_u1, vget_low_f32(va1_u1), 0);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c0_u1, vget_low_f32(va2_u1), 0);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c0_u1, vget_low_f32(va3_u1), 0);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c0_u1, vget_low_f32(va4_u1), 0);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c0_u1, vget_low_f32(va5_u1), 0);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c0_u1, vget_low_f32(va6_u1), 0);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c0_u1, vget_low_f32(va7_u1), 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c0_u1, vget_low_f32(va0_u1), 0);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c0_u1, vget_low_f32(va1_u1), 0);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c0_u1, vget_low_f32(va2_u1), 0);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c0_u1, vget_low_f32(va3_u1), 0);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c0_u1, vget_low_f32(va4_u1), 0);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c0_u1, vget_low_f32(va5_u1), 0);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c0_u1, vget_low_f32(va6_u1), 0);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c0_u1, vget_low_f32(va7_u1), 0);

        const float32x4_t vb0123c1_u1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c1_u1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c1_u1, vget_low_f32(va0_u1), 1);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c1_u1, vget_low_f32(va1_u1), 1);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c1_u1, vget_low_f32(va2_u1), 1);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c1_u1, vget_low_f32(va3_u1), 1);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c1_u1, vget_low_f32(va4_u1), 1);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c1_u1, vget_low_f32(va5_u1), 1);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c1_u1, vget_low_f32(va6_u1), 1);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c1_u1, vget_low_f32(va7_u1), 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c1_u1, vget_low_f32(va0_u1), 1);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c1_u1, vget_low_f32(va1_u1), 1);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c1_u1, vget_low_f32(va2_u1), 1);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c1_u1, vget_low_f32(va3_u1), 1);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c1_u1, vget_low_f32(va4_u1), 1);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c1_u1, vget_low_f32(va5_u1), 1);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c1_u1, vget_low_f32(va6_u1), 1);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c1_u1, vget_low_f32(va7_u1), 1);

        const float32x4_t vb0123c2_u1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c2_u1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c2_u1, vget_high_f32(va0_u1), 0);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c2_u1, vget_high_f32(va1_u1), 0);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c2_u1, vget_high_f32(va2_u1), 0);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c2_u1, vget_high_f32(va3_u1), 0);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c2_u1, vget_high_f32(va4_u1), 0);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c2_u1, vget_high_f32(va5_u1), 0);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c2_u1, vget_high_f32(va6_u1), 0);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c2_u1, vget_high_f32(va7_u1), 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c2_u1, vget_high_f32(va0_u1), 0);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c2_u1, vget_high_f32(va1_u1), 0);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c2_u1, vget_high_f32(va2_u1), 0);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c2_u1, vget_high_f32(va3_u1), 0);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c2_u1, vget_high_f32(va4_u1), 0);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c2_u1, vget_high_f32(va5_u1), 0);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c2_u1, vget_high_f32(va6_u1), 0);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c2_u1, vget_high_f32(va7_u1), 0);

        const float32x4_t vb0123c3_u1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c3_u1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c3_u1, vget_high_f32(va0_u1), 1);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c3_u1, vget_high_f32(va1_u1), 1);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c3_u1, vget_high_f32(va2_u1), 1);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c3_u1, vget_high_f32(va3_u1), 1);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c3_u1, vget_high_f32(va4_u1), 1);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c3_u1, vget_high_f32(va5_u1), 1);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c3_u1, vget_high_f32(va6_u1), 1);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c3_u1, vget_high_f32(va7_u1), 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c3_u1, vget_high_f32(va0_u1), 1);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c3_u1, vget_high_f32(va1_u1), 1);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c3_u1, vget_high_f32(va2_u1), 1);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c3_u1, vget_high_f32(va3_u1), 1);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c3_u1, vget_high_f32(va4_u1), 1);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c3_u1, vget_high_f32(va5_u1), 1);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c3_u1, vget_high_f32(va6_u1), 1);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c3_u1, vget_high_f32(va7_u1), 1);
        k -= 8 * sizeof(float);
      } while (k >= 8 * sizeof(float));
    }

    if XNN_UNLIKELY(k != 0) {
      if XNN_UNLIKELY(k & (4 * sizeof(float))) {
        const float32x4_t va0 = vld1q_f32(a0); a0 += 4;
        const float32x4_t va1 = vld1q_f32(a1); a1 += 4;
        const float32x4_t va2 = vld1q_f32(a2); a2 += 4;
        const float32x4_t va3 = vld1q_f32(a3); a3 += 4;
        const float32x4_t va4 = vld1q_f32(a4); a4 += 4;
        const float32x4_t va5 = vld1q_f32(a5); a5 += 4;
        const float32x4_t va6 = vld1q_f32(a6); a6 += 4;
        const float32x4_t va7 = vld1q_f32(a7); a7 += 4;

        const float32x4_t vb0123c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c0, vget_low_f32(va0), 0);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c0, vget_low_f32(va1), 0);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c0, vget_low_f32(va2), 0);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c0, vget_low_f32(va3), 0);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c0, vget_low_f32(va4), 0);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c0, vget_low_f32(va5), 0);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c0, vget_low_f32(va6), 0);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c0, vget_low_f32(va7), 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c0, vget_low_f32(va0), 0);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c0, vget_low_f32(va1), 0);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c0, vget_low_f32(va2), 0);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c0, vget_low_f32(va3), 0);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c0, vget_low_f32(va4), 0);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c0, vget_low_f32(va5), 0);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c0, vget_low_f32(va6), 0);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c0, vget_low_f32(va7), 0);
        const float32x4_t vb0123c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c1, vget_low_f32(va0), 1);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c1, vget_low_f32(va1), 1);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c1, vget_low_f32(va2), 1);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c1, vget_low_f32(va3), 1);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c1, vget_low_f32(va4), 1);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c1, vget_low_f32(va5), 1);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c1, vget_low_f32(va6), 1);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c1, vget_low_f32(va7), 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c1, vget_low_f32(va0), 1);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c1, vget_low_f32(va1), 1);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c1, vget_low_f32(va2), 1);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c1, vget_low_f32(va3), 1);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c1, vget_low_f32(va4), 1);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c1, vget_low_f32(va5), 1);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c1, vget_low_f32(va6), 1);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c1, vget_low_f32(va7), 1);
        const float32x4_t vb0123c2 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c2 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c2, vget_high_f32(va0), 0);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c2, vget_high_f32(va1), 0);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c2, vget_high_f32(va2), 0);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c2, vget_high_f32(va3), 0);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c2, vget_high_f32(va4), 0);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c2, vget_high_f32(va5), 0);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c2, vget_high_f32(va6), 0);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c2, vget_high_f32(va7), 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c2, vget_high_f32(va0), 0);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c2, vget_high_f32(va1), 0);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c2, vget_high_f32(va2), 0);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c2, vget_high_f32(va3), 0);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c2, vget_high_f32(va4), 0);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c2, vget_high_f32(va5), 0);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c2, vget_high_f32(va6), 0);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c2, vget_high_f32(va7), 0);
        const float32x4_t vb0123c3 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c3 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c3, vget_high_f32(va0), 1);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c3, vget_high_f32(va1), 1);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c3, vget_high_f32(va2), 1);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c3, vget_high_f32(va3), 1);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c3, vget_high_f32(va4), 1);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c3, vget_high_f32(va5), 1);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c3, vget_high_f32(va6), 1);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c3, vget_high_f32(va7), 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c3, vget_high_f32(va0), 1);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c3, vget_high_f32(va1), 1);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c3, vget_high_f32(va2), 1);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c3, vget_high_f32(va3), 1);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c3, vget_high_f32(va4), 1);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c3, vget_high_f32(va5), 1);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c3, vget_high_f32(va6), 1);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c3, vget_high_f32(va7), 1);
      }
      if XNN_UNLIKELY(k & (2 * sizeof(float))) {
        const float32x2_t va0 = vld1_f32(a0); a0 += 2;
        const float32x2_t va1 = vld1_f32(a1); a1 += 2;
        const float32x2_t va2 = vld1_f32(a2); a2 += 2;
        const float32x2_t va3 = vld1_f32(a3); a3 += 2;
        const float32x2_t va4 = vld1_f32(a4); a4 += 2;
        const float32x2_t va5 = vld1_f32(a5); a5 += 2;
        const float32x2_t va6 = vld1_f32(a6); a6 += 2;
        const float32x2_t va7 = vld1_f32(a7); a7 += 2;


        const float32x4_t vb0123c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c0 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c0, va0, 0);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c0, va1, 0);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c0, va2, 0);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c0, va3, 0);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c0, va4, 0);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c0, va5, 0);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c0, va6, 0);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c0, va7, 0);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c0, va0, 0);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c0, va1, 0);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c0, va2, 0);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c0, va3, 0);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c0, va4, 0);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c0, va5, 0);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c0, va6, 0);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c0, va7, 0);

        const float32x4_t vb0123c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567c1 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_lane_f32(vacc0x0, vb0123c1, va0, 1);
        vacc1x0 = vfmaq_lane_f32(vacc1x0, vb0123c1, va1, 1);
        vacc2x0 = vfmaq_lane_f32(vacc2x0, vb0123c1, va2, 1);
        vacc3x0 = vfmaq_lane_f32(vacc3x0, vb0123c1, va3, 1);
        vacc4x0 = vfmaq_lane_f32(vacc4x0, vb0123c1, va4, 1);
        vacc5x0 = vfmaq_lane_f32(vacc5x0, vb0123c1, va5, 1);
        vacc6x0 = vfmaq_lane_f32(vacc6x0, vb0123c1, va6, 1);
        vacc7x0 = vfmaq_lane_f32(vacc7x0, vb0123c1, va7, 1);
        vacc0x1 = vfmaq_lane_f32(vacc0x1, vb4567c1, va0, 1);
        vacc1x1 = vfmaq_lane_f32(vacc1x1, vb4567c1, va1, 1);
        vacc2x1 = vfmaq_lane_f32(vacc2x1, vb4567c1, va2, 1);
        vacc3x1 = vfmaq_lane_f32(vacc3x1, vb4567c1, va3, 1);
        vacc4x1 = vfmaq_lane_f32(vacc4x1, vb4567c1, va4, 1);
        vacc5x1 = vfmaq_lane_f32(vacc5x1, vb4567c1, va5, 1);
        vacc6x1 = vfmaq_lane_f32(vacc6x1, vb4567c1, va6, 1);
        vacc7x1 = vfmaq_lane_f32(vacc7x1, vb4567c1, va7, 1);
      }
      if XNN_UNLIKELY(k & (1 * sizeof(float))) {
        const float32x4_t va0 = vld1q_dup_f32(a0); a0 += 1;
        const float32x4_t va1 = vld1q_dup_f32(a1); a1 += 1;
        const float32x4_t va2 = vld1q_dup_f32(a2); a2 += 1;
        const float32x4_t va3 = vld1q_dup_f32(a3); a3 += 1;
        const float32x4_t va4 = vld1q_dup_f32(a4); a4 += 1;
        const float32x4_t va5 = vld1q_dup_f32(a5); a5 += 1;
        const float32x4_t va6 = vld1q_dup_f32(a6); a6 += 1;
        const float32x4_t va7 = vld1q_dup_f32(a7); a7 += 1;

        const float32x4_t vb0123 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 0)));
        const float32x4_t vb4567 = svget_neonq_f32(svcvt_f32_s32_x(pg, svld1sb_s32(pg, (const int8_t*) w + 4)));
        w = (const int8_t*) w + 8;

        vacc0x0 = vfmaq_f32(vacc0x0, va0, vb0123);
        vacc1x0 = vfmaq_f32(vacc1x0, va1, vb0123);
        vacc2x0 = vfmaq_f32(vacc2x0, va2, vb0123);
        vacc3x0 = vfmaq_f32(vacc3x0, va3, vb0123);
        vacc4x0 = vfmaq_f32(vacc4x0, va4, vb0123);
        vacc5x0 = vfmaq_f32(vacc5x0, va5, vb0123);
        vacc6x0 = vfmaq_f32(vacc6x0, va6, vb0123);
        vacc7x0 = vfmaq_f32(vacc7x0, va7, vb0123);
        vacc0x1 = vfmaq_f32(vacc0x1, va0, vb4567);
        vacc1x1 = vfmaq_f32(vacc1x1, va1, vb4567);
        vacc2x1 = vfmaq_f32(vacc2x1, va2, vb4567);
        vacc3x1 = vfmaq_f32(vacc3x1, va3, vb4567);
        vacc4x1 = vfmaq_f32(vacc4x1, va4, vb4567);
        vacc5x1 = vfmaq_f32(vacc5x1, va5, vb4567);
        vacc6x1 = vfmaq_f32(vacc6x1, va6, vb4567);
        vacc7x1 = vfmaq_f32(vacc7x1, va7, vb4567);
      }
    }
    const float32x4_t vscale0123 = vld1q_f32(w); w = ((const float*) w + 4);
    const float32x4_t vscale4567 = vld1q_f32(w); w = ((const float*) w + 4);
    vacc0x0 = vmulq_f32(vacc0x0, vscale0123);
    vacc1x0 = vmulq_f32(vacc1x0, vscale0123);
    vacc2x0 = vmulq_f32(vacc2x0, vscale0123);
    vacc3x0 = vmulq_f32(vacc3x0, vscale0123);
    vacc4x0 = vmulq_f32(vacc4x0, vscale0123);
    vacc5x0 = vmulq_f32(vacc5x0, vscale0123);
    vacc6x0 = vmulq_f32(vacc6x0, vscale0123);
    vacc7x0 = vmulq_f32(vacc7x0, vscale0123);
    vacc0x1 = vmulq_f32(vacc0x1, vscale4567);
    vacc1x1 = vmulq_f32(vacc1x1, vscale4567);
    vacc2x1 = vmulq_f32(vacc2x1, vscale4567);
    vacc3x1 = vmulq_f32(vacc3x1, vscale4567);
    vacc4x1 = vmulq_f32(vacc4x1, vscale4567);
    vacc5x1 = vmulq_f32(vacc5x1, vscale4567);
    vacc6x1 = vmulq_f32(vacc6x1, vscale4567);
    vacc7x1 = vmulq_f32(vacc7x1, vscale4567);
    const float32x4_t vmax = vdupq_n_f32(params->scalar.max);
    vacc0x0 = vminq_f32(vacc0x0, vmax);
    vacc1x0 = vminq_f32(vacc1x0, vmax);
    vacc2x0 = vminq_f32(vacc2x0, vmax);
    vacc3x0 = vminq_f32(vacc3x0, vmax);
    vacc4x0 = vminq_f32(vacc4x0, vmax);
    vacc5x0 = vminq_f32(vacc5x0, vmax);
    vacc6x0 = vminq_f32(vacc6x0, vmax);
    vacc7x0 = vminq_f32(vacc7x0, vmax);
    vacc0x1 = vminq_f32(vacc0x1, vmax);
    vacc1x1 = vminq_f32(vacc1x1, vmax);
    vacc2x1 = vminq_f32(vacc2x1, vmax);
    vacc3x1 = vminq_f32(vacc3x1, vmax);
    vacc4x1 = vminq_f32(vacc4x1, vmax);
    vacc5x1 = vminq_f32(vacc5x1, vmax);
    vacc6x1 = vminq_f32(vacc6x1, vmax);
    vacc7x1 = vminq_f32(vacc7x1, vmax);

    const float32x4_t vmin = vdupq_n_f32(params->scalar.min);
    vacc0x0 = vmaxq_f32(vacc0x0, vmin);
    vacc1x0 = vmaxq_f32(vacc1x0, vmin);
    vacc2x0 = vmaxq_f32(vacc2x0, vmin);
    vacc3x0 = vmaxq_f32(vacc3x0, vmin);
    vacc4x0 = vmaxq_f32(vacc4x0, vmin);
    vacc5x0 = vmaxq_f32(vacc5x0, vmin);
    vacc6x0 = vmaxq_f32(vacc6x0, vmin);
    vacc7x0 = vmaxq_f32(vacc7x0, vmin);
    vacc0x1 = vmaxq_f32(vacc0x1, vmin);
    vacc1x1 = vmaxq_f32(vacc1x1, vmin);
    vacc2x1 = vmaxq_f32(vacc2x1, vmin);
    vacc3x1 = vmaxq_f32(vacc3x1, vmin);
    vacc4x1 = vmaxq_f32(vacc4x1, vmin);
    vacc5x1 = vmaxq_f32(vacc5x1, vmin);
    vacc6x1 = vmaxq_f32(vacc6x1, vmin);
    vacc7x1 = vmaxq_f32(vacc7x1, vmin);

    if XNN_LIKELY(nc >= 8) {
      vst1q_f32(c0, vacc0x0);
      vst1q_f32(c0 + 4, vacc0x1);
      c0 = (float*) ((uintptr_t) c0 + cn_stride);
      vst1q_f32(c1, vacc1x0);
      vst1q_f32(c1 + 4, vacc1x1);
      c1 = (float*) ((uintptr_t) c1 + cn_stride);
      vst1q_f32(c2, vacc2x0);
      vst1q_f32(c2 + 4, vacc2x1);
      c2 = (float*) ((uintptr_t) c2 + cn_stride);
      vst1q_f32(c3, vacc3x0);
      vst1q_f32(c3 + 4, vacc3x1);
      c3 = (float*) ((uintptr_t) c3 + cn_stride);
      vst1q_f32(c4, vacc4x0);
      vst1q_f32(c4 + 4, vacc4x1);
      c4 = (float*) ((uintptr_t) c4 + cn_stride);
      vst1q_f32(c5, vacc5x0);
      vst1q_f32(c5 + 4, vacc5x1);
      c5 = (float*) ((uintptr_t) c5 + cn_stride);
      vst1q_f32(c6, vacc6x0);
      vst1q_f32(c6 + 4, vacc6x1);
      c6 = (float*) ((uintptr_t) c6 + cn_stride);
      vst1q_f32(c7, vacc7x0);
      vst1q_f32(c7 + 4, vacc7x1);
      c7 = (float*) ((uintptr_t) c7 + cn_stride);

      a0 = (const float*) ((uintptr_t) a0 - kc);
      a1 = (const float*) ((uintptr_t) a1 - kc);
      a2 = (const float*) ((uintptr_t) a2 - kc);
      a3 = (const float*) ((uintptr_t) a3 - kc);
      a4 = (const float*) ((uintptr_t) a4 - kc);
      a5 = (const float*) ((uintptr_t) a5 - kc);
      a6 = (const float*) ((uintptr_t) a6 - kc);
      a7 = (const float*) ((uintptr_t) a7 - kc);

      nc -= 8;

    } else {
      if (nc & 4) {
        vst1q_f32(c0, vacc0x0); c0 += 4;
        vst1q_f32(c1, vacc1x0); c1 += 4;
        vst1q_f32(c2, vacc2x0); c2 += 4;
        vst1q_f32(c3, vacc3x0); c3 += 4;
        vst1q_f32(c4, vacc4x0); c4 += 4;
        vst1q_f32(c5, vacc5x0); c5 += 4;
        vst1q_f32(c6, vacc6x0); c6 += 4;
        vst1q_f32(c7, vacc7x0); c7 += 4;

        vacc0x0 = vacc0x1;
        vacc1x0 = vacc1x1;
        vacc2x0 = vacc2x1;
        vacc3x0 = vacc3x1;
        vacc4x0 = vacc4x1;
        vacc5x0 = vacc5x1;
        vacc6x0 = vacc6x1;
        vacc7x0 = vacc7x1;
      }
      float32x2_t vacc0 = vget_low_f32(vacc0x0);
      float32x2_t vacc1 = vget_low_f32(vacc1x0);
      float32x2_t vacc2 = vget_low_f32(vacc2x0);
      float32x2_t vacc3 = vget_low_f32(vacc3x0);
      float32x2_t vacc4 = vget_low_f32(vacc4x0);
      float32x2_t vacc5 = vget_low_f32(vacc5x0);
      float32x2_t vacc6 = vget_low_f32(vacc6x0);
      float32x2_t vacc7 = vget_low_f32(vacc7x0);
      if (nc & 2) {
        vst1_f32(c0, vacc0); c0 += 2;
        vst1_f32(c1, vacc1); c1 += 2;
        vst1_f32(c2, vacc2); c2 += 2;
        vst1_f32(c3, vacc3); c3 += 2;
        vst1_f32(c4, vacc4); c4 += 2;
        vst1_f32(c5, vacc5); c5 += 2;
        vst1_f32(c6, vacc6); c6 += 2;
        vst1_f32(c7, vacc7); c7 += 2;

        vacc0 = vget_high_f32(vacc0x0);
        vacc1 = vget_high_f32(vacc1x0);
        vacc2 = vget_high_f32(vacc2x0);
        vacc3 = vget_high_f32(vacc3x0);
        vacc4 = vget_high_f32(vacc4x0);
        vacc5 = vget_high_f32(vacc5x0);
        vacc6 = vget_high_f32(vacc6x0);
        vacc7 = vget_high_f32(vacc7x0);
      }
      if (nc & 1) {
        vst1_lane_f32(c0, vacc0, 0);
        vst1_lane_f32(c1, vacc1, 0);
        vst1_lane_f32(c2, vacc2, 0);
        vst1_lane_f32(c3, vacc3, 0);
        vst1_lane_f32(c4, vacc4, 0);
        vst1_lane_f32(c5, vacc5, 0);
        vst1_lane_f32(c6, vacc6, 0);
        vst1_lane_f32(c7, vacc7, 0);
      }

      nc = 0;
    }
  } while (nc != 0);
}
