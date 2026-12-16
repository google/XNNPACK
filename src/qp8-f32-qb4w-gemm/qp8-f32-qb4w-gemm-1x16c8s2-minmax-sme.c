// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
#include <arm_neon.h>
#include <arm_sme.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"

size_t xnn_qp8_f32_qb4w_gemm_minmax_ukernel_1x16c8s2__sme_get_mr(void) {
  return 1;
}

size_t xnn_qp8_f32_qb4w_gemm_minmax_ukernel_1x16c8s2__sme_get_nr(void) {
  return svcntsw();
}

#if defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__)
#if !defined(__ARM_FEATURE_DOTPROD)
__attribute__((target("+dotprod")))
#endif
static void qp8_f32_qb4w_gemm_1x16c8s2_neon_impl(
    size_t mr,
    size_t nc,
    size_t kc,
    size_t bl,
    const void* a,
    const void* w,
    float* c,
    size_t cm_stride,
    float min,
    float max)
{
  const size_t k_rup_32 = ((kc + 31) / 32) * 32;
  const size_t num_blocks = kc / bl;
  const size_t a_row_stride =
      k_rup_32 * sizeof(int8_t) + sizeof(int32_t) + sizeof(float);
  const size_t w_bl_stride = 16 * (bl / 2) + 16 * sizeof(uint16_t);
  const size_t w_panel_stride = num_blocks * w_bl_stride + 32 * sizeof(float);
  const uint8_t* w_end =
      (const uint8_t*) w + ((nc + 15) / 16) * w_panel_stride;

  const int8x16_t vmask_f0 = vdupq_n_s8((int8_t) 0xF0);
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const float32x4_t vmin = vdupq_n_f32(min);
  const float32x4_t vmax = vdupq_n_f32(max);

  for (size_t m_start = 0; m_start < mr; ++m_start) {
    const int8_t* a0 = (const int8_t*) ((uintptr_t) a + m_start * a_row_stride);
    int32_t a_zp_val;
    float a_scale_val;
    __builtin_memcpy(&a_zp_val, a0 + k_rup_32, sizeof(int32_t));
    __builtin_memcpy(
        &a_scale_val, a0 + k_rup_32 + sizeof(int32_t), sizeof(float));
    const float32x4_t va_zp = vdupq_n_f32((float) a_zp_val);
    const float32x4_t va_scale = vdupq_n_f32(a_scale_val);
    float* c0 = (float*) ((uintptr_t) c + m_start * cm_stride);

    for (size_t n_start = 0; n_start < nc; n_start += 16) {
      const uint8_t* w0 =
          (const uint8_t*) w + (n_start / 16) * w_panel_stride;
      const float* w_trailer = (const float*) (w0 + num_blocks * w_bl_stride);
      float32x4_t vf0 = vfmaq_f32(vzero, vld1q_f32(w_trailer + 0), va_zp);
      float32x4_t vf1 = vfmaq_f32(vzero, vld1q_f32(w_trailer + 4), va_zp);
      float32x4_t vf2 = vfmaq_f32(vzero, vld1q_f32(w_trailer + 8), va_zp);
      float32x4_t vf3 = vfmaq_f32(vzero, vld1q_f32(w_trailer + 12), va_zp);

      const int8_t* a_inc = a0;
      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t b = 0; b < num_blocks; ++b) {
        int32x4_t vacc0 = vdupq_n_s32(0);
        int32x4_t vacc1 = vdupq_n_s32(0);
        int32x4_t vacc2 = vdupq_n_s32(0);
        int32x4_t vacc3 = vdupq_n_s32(0);

        for (size_t k_in = 0; k_in < bl; k_in += 32) {
          if ((size_t) (w_end - w0) > 512) {
            __builtin_prefetch(w0 + 512, 0, 3);
          }
          const int8x16_t va0 = vld1q_s8(a_inc);
          const int8x16_t va1 = vld1q_s8(a_inc + 16);
          a_inc += 32;

          {
            const int8x16_t vw0 = vld1q_s8((const int8_t*) (w0 + 0));
            const int8x16_t vw1 = vld1q_s8((const int8_t*) (w0 + 16));
            const int8x16_t vw2 = vld1q_s8((const int8_t*) (w0 + 32));
            const int8x16_t vw3 = vld1q_s8((const int8_t*) (w0 + 48));
            w0 += 64;
            vacc0 = vdotq_laneq_s32(vacc0, vshlq_n_s8(vw0, 4), va0, 0);
            vacc1 = vdotq_laneq_s32(vacc1, vshlq_n_s8(vw1, 4), va0, 0);
            vacc2 = vdotq_laneq_s32(vacc2, vshlq_n_s8(vw2, 4), va0, 0);
            vacc3 = vdotq_laneq_s32(vacc3, vshlq_n_s8(vw3, 4), va0, 0);
            vacc0 = vdotq_laneq_s32(vacc0, vandq_s8(vw0, vmask_f0), va0, 1);
            vacc1 = vdotq_laneq_s32(vacc1, vandq_s8(vw1, vmask_f0), va0, 1);
            vacc2 = vdotq_laneq_s32(vacc2, vandq_s8(vw2, vmask_f0), va0, 1);
            vacc3 = vdotq_laneq_s32(vacc3, vandq_s8(vw3, vmask_f0), va0, 1);
          }
          {
            const int8x16_t vw0 = vld1q_s8((const int8_t*) (w0 + 0));
            const int8x16_t vw1 = vld1q_s8((const int8_t*) (w0 + 16));
            const int8x16_t vw2 = vld1q_s8((const int8_t*) (w0 + 32));
            const int8x16_t vw3 = vld1q_s8((const int8_t*) (w0 + 48));
            w0 += 64;
            vacc0 = vdotq_laneq_s32(vacc0, vshlq_n_s8(vw0, 4), va0, 2);
            vacc1 = vdotq_laneq_s32(vacc1, vshlq_n_s8(vw1, 4), va0, 2);
            vacc2 = vdotq_laneq_s32(vacc2, vshlq_n_s8(vw2, 4), va0, 2);
            vacc3 = vdotq_laneq_s32(vacc3, vshlq_n_s8(vw3, 4), va0, 2);
            vacc0 = vdotq_laneq_s32(vacc0, vandq_s8(vw0, vmask_f0), va0, 3);
            vacc1 = vdotq_laneq_s32(vacc1, vandq_s8(vw1, vmask_f0), va0, 3);
            vacc2 = vdotq_laneq_s32(vacc2, vandq_s8(vw2, vmask_f0), va0, 3);
            vacc3 = vdotq_laneq_s32(vacc3, vandq_s8(vw3, vmask_f0), va0, 3);
          }
          {
            const int8x16_t vw0 = vld1q_s8((const int8_t*) (w0 + 0));
            const int8x16_t vw1 = vld1q_s8((const int8_t*) (w0 + 16));
            const int8x16_t vw2 = vld1q_s8((const int8_t*) (w0 + 32));
            const int8x16_t vw3 = vld1q_s8((const int8_t*) (w0 + 48));
            w0 += 64;
            vacc0 = vdotq_laneq_s32(vacc0, vshlq_n_s8(vw0, 4), va1, 0);
            vacc1 = vdotq_laneq_s32(vacc1, vshlq_n_s8(vw1, 4), va1, 0);
            vacc2 = vdotq_laneq_s32(vacc2, vshlq_n_s8(vw2, 4), va1, 0);
            vacc3 = vdotq_laneq_s32(vacc3, vshlq_n_s8(vw3, 4), va1, 0);
            vacc0 = vdotq_laneq_s32(vacc0, vandq_s8(vw0, vmask_f0), va1, 1);
            vacc1 = vdotq_laneq_s32(vacc1, vandq_s8(vw1, vmask_f0), va1, 1);
            vacc2 = vdotq_laneq_s32(vacc2, vandq_s8(vw2, vmask_f0), va1, 1);
            vacc3 = vdotq_laneq_s32(vacc3, vandq_s8(vw3, vmask_f0), va1, 1);
          }
          {
            const int8x16_t vw0 = vld1q_s8((const int8_t*) (w0 + 0));
            const int8x16_t vw1 = vld1q_s8((const int8_t*) (w0 + 16));
            const int8x16_t vw2 = vld1q_s8((const int8_t*) (w0 + 32));
            const int8x16_t vw3 = vld1q_s8((const int8_t*) (w0 + 48));
            w0 += 64;
            vacc0 = vdotq_laneq_s32(vacc0, vshlq_n_s8(vw0, 4), va1, 2);
            vacc1 = vdotq_laneq_s32(vacc1, vshlq_n_s8(vw1, 4), va1, 2);
            vacc2 = vdotq_laneq_s32(vacc2, vshlq_n_s8(vw2, 4), va1, 2);
            vacc3 = vdotq_laneq_s32(vacc3, vshlq_n_s8(vw3, 4), va1, 2);
            vacc0 = vdotq_laneq_s32(vacc0, vandq_s8(vw0, vmask_f0), va1, 3);
            vacc1 = vdotq_laneq_s32(vacc1, vandq_s8(vw1, vmask_f0), va1, 3);
            vacc2 = vdotq_laneq_s32(vacc2, vandq_s8(vw2, vmask_f0), va1, 3);
            vacc3 = vdotq_laneq_s32(vacc3, vandq_s8(vw3, vmask_f0), va1, 3);
          }
        }

        const uint16x8_t vscale_lo = vld1q_u16((const uint16_t*) w0);
        const uint16x8_t vscale_hi = vld1q_u16((const uint16_t*) w0 + 8);
        w0 += 32;
        vf0 = vfmaq_f32(
            vf0, vcvtq_n_f32_s32(vacc0, 4),
            vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vscale_lo), 16)));
        vf1 = vfmaq_f32(
            vf1, vcvtq_n_f32_s32(vacc1, 4),
            vreinterpretq_f32_u32(vshll_high_n_u16(vscale_lo, 16)));
        vf2 = vfmaq_f32(
            vf2, vcvtq_n_f32_s32(vacc2, 4),
            vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vscale_hi), 16)));
        vf3 = vfmaq_f32(
            vf3, vcvtq_n_f32_s32(vacc3, 4),
            vreinterpretq_f32_u32(vshll_high_n_u16(vscale_hi, 16)));
      }

      vf0 = vfmaq_f32(vld1q_f32(w_trailer + 16), vf0, va_scale);
      vf1 = vfmaq_f32(vld1q_f32(w_trailer + 20), vf1, va_scale);
      vf2 = vfmaq_f32(vld1q_f32(w_trailer + 24), vf2, va_scale);
      vf3 = vfmaq_f32(vld1q_f32(w_trailer + 28), vf3, va_scale);
      vf0 = vminq_f32(vmaxq_f32(vf0, vmin), vmax);
      vf1 = vminq_f32(vmaxq_f32(vf1, vmin), vmax);
      vf2 = vminq_f32(vmaxq_f32(vf2, vmin), vmax);
      vf3 = vminq_f32(vmaxq_f32(vf3, vmin), vmax);

      const size_t nc_rem = nc - n_start;
      float* c_inc = c0 + n_start;
      if (XNN_LIKELY(nc_rem >= 16)) {
        vst1q_f32(c_inc + 0, vf0);
        vst1q_f32(c_inc + 4, vf1);
        vst1q_f32(c_inc + 8, vf2);
        vst1q_f32(c_inc + 12, vf3);
      } else {
        if (nc_rem & 8) {
          vst1q_f32(c_inc, vf0);
          vst1q_f32(c_inc + 4, vf1);
          vf0 = vf2;
          vf1 = vf3;
          c_inc += 8;
        }
        if (nc_rem & 4) {
          vst1q_f32(c_inc, vf0);
          vf0 = vf1;
          c_inc += 4;
        }
        float32x2_t vf_lo = vget_low_f32(vf0);
        if (nc_rem & 2) {
          vst1_f32(c_inc, vf_lo);
          vf_lo = vget_high_f32(vf0);
          c_inc += 2;
        }
        if (nc_rem & 1) {
          vst1_lane_f32(c_inc, vf_lo, 0);
        }
      }
    }
  }
}
#endif

__arm_locally_streaming
static void qp8_f32_qb4w_gemm_1x16c8s2_sme_impl(
    size_t mr,
    size_t nc,
    size_t kc,
    size_t bl,
    const void* a,
    const void* w,
    float* c,
    size_t cm_stride,
    float min,
    float max)
{
  const size_t vl = svcntw();
  const size_t svl_b = svcntb();
  const size_t nr = vl;
  const size_t k_rup_32 = ((kc + 31) / 32) * 32;
  const size_t num_blocks = kc / bl;
  const size_t a_row_stride =
      k_rup_32 * sizeof(int8_t) + sizeof(int32_t) + sizeof(float);
  const size_t w_bl_bytes = nr * (bl / 2);
  const size_t w_scale_bytes = nr * sizeof(uint16_t);
  const size_t w_bl_stride = w_bl_bytes + w_scale_bytes;
  const size_t w_panel_stride =
      num_blocks * w_bl_stride + 2 * nr * sizeof(float);

  const svbool_t pg_8_all = svptrue_b8();
  const svbool_t pg_32_all = svptrue_b32();
  const svint8_t vmask_f0 = svdup_n_s8((int8_t) 0xF0);
  const svfloat32_t vinv16 = svdup_n_f32(0.0625f);
  const svfloat32_t vzero = svdup_n_f32(0.0f);
  const svfloat32_t vmin = svdup_n_f32(min);
  const svfloat32_t vmax = svdup_n_f32(max);

  for (size_t m_start = 0; m_start < mr; ++m_start) {
    const int8_t* a0 = (const int8_t*) ((uintptr_t) a + m_start * a_row_stride);
    int32_t a_zp_val;
    float a_scale_val;
    __builtin_memcpy(&a_zp_val, a0 + k_rup_32, sizeof(int32_t));
    __builtin_memcpy(
        &a_scale_val, a0 + k_rup_32 + sizeof(int32_t), sizeof(float));
    const svfloat32_t va_zp = svdup_n_f32((float) a_zp_val);
    const svfloat32_t va_scale = svdup_n_f32(a_scale_val);
    float* c0 = (float*) ((uintptr_t) c + m_start * cm_stride);

    for (size_t n_start = 0; n_start < nc; n_start += nr) {
      const uint8_t* w_ptr =
          (const uint8_t*) w + (n_start / nr) * w_panel_stride;
      const float* w_trailer = (const float*) (w_ptr + num_blocks * w_bl_stride);
      svfloat32_t vf0 = svmla_f32_x(
          pg_32_all, vzero, svld1_f32(pg_32_all, w_trailer), va_zp);
      const int8_t* a_inc = a0;

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t b = 0; b < num_blocks; ++b) {
        const svfloat32_t vscale = svmul_f32_x(
            pg_32_all,
            svreinterpret_f32_u32(svlsl_n_u32_x(
                pg_32_all,
                svld1uh_u32(pg_32_all, (const uint16_t*) (w_ptr + w_bl_bytes)),
                16)),
            vinv16);

        size_t k_left = bl;
        while (k_left > 0) {
          const size_t k_step = (k_left < 65536) ? k_left : 65536;
          svint32_t vacc = svdup_n_s32(0);
          XNN_PRAGMA_CLANG("clang loop unroll(disable)")
          for (size_t k_in = 0; k_in < k_step; k_in += 32) {
            const svint8_t va0 = svld1rq_s8(pg_8_all, a_inc);
            const svint8_t va1 = svld1rq_s8(pg_8_all, a_inc + 16);
            a_inc += 32;

            const svint8_t vb0 = svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, 0);
            const svint8_t vb1 = svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, 1);
            const svint8_t vb2 = svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, 2);
            const svint8_t vb3 = svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, 3);
            w_ptr += 4 * svl_b;

            vacc = svdot_lane_s32(vacc, svlsl_n_s8_x(pg_8_all, vb0, 4), va0, 0);
            vacc = svdot_lane_s32(vacc, svand_s8_x(pg_8_all, vb0, vmask_f0), va0, 1);
            vacc = svdot_lane_s32(vacc, svlsl_n_s8_x(pg_8_all, vb1, 4), va0, 2);
            vacc = svdot_lane_s32(vacc, svand_s8_x(pg_8_all, vb1, vmask_f0), va0, 3);
            vacc = svdot_lane_s32(vacc, svlsl_n_s8_x(pg_8_all, vb2, 4), va1, 0);
            vacc = svdot_lane_s32(vacc, svand_s8_x(pg_8_all, vb2, vmask_f0), va1, 1);
            vacc = svdot_lane_s32(vacc, svlsl_n_s8_x(pg_8_all, vb3, 4), va1, 2);
            vacc = svdot_lane_s32(vacc, svand_s8_x(pg_8_all, vb3, vmask_f0), va1, 3);
          }
          vf0 = svmla_f32_x(
              pg_32_all, vf0, svcvt_f32_s32_x(pg_32_all, vacc), vscale);
          k_left -= k_step;
        }
        w_ptr += w_scale_bytes;
      }

      const svfloat32_t vbias = svld1_f32(pg_32_all, w_trailer + vl);
      vf0 = svmla_f32_x(pg_32_all, vbias, vf0, va_scale);
      vf0 = svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, vf0, vmin), vmax);
      svst1_f32(svwhilelt_b32_u64(n_start, nc), c0 + n_start, vf0);
    }
  }
}

void xnn_qp8_f32_qb4w_gemm_minmax_ukernel_1x16c8s2__sme(
    size_t mr,
    size_t nc,
    size_t kc,
    const void* a,
    const void* w,
    void* c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    const void* params)
{
  float* c = (float*) c_ptr;
  if XNN_UNLIKELY(mr == 0 || nc == 0) {
    return;
  }
  assert(kc != 0);
  assert(cn_stride == sizeof(float));
  (void) cn_stride;
  assert(params != NULL);
  const struct xnn_f32_qb4w_minmax_params* minmax_params =
      (const struct xnn_f32_qb4w_minmax_params*) params;
  const size_t bl = minmax_params->scalar.blocksize;
  assert(bl != 0);
  assert((bl % 32) == 0);
  assert((kc % bl) == 0);
#if defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__)
  if (XNN_LIKELY(svcntsw() == 16 && bl <= 65536)) {
    qp8_f32_qb4w_gemm_1x16c8s2_neon_impl(
        mr, nc, kc, bl, a, w, c, cm_stride,
        minmax_params->scalar.min, minmax_params->scalar.max);
    return;
  }
#endif
  qp8_f32_qb4w_gemm_1x16c8s2_sme_impl(
      mr, nc, kc, bl, a, w, c, cm_stride,
      minmax_params->scalar.min, minmax_params->scalar.max);
}

#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
