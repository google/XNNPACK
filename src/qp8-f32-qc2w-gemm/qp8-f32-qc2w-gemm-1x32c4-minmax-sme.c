// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
#include <arm_neon.h>
#include <arm_sme.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/unaligned.h"

size_t xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme_get_mr(void) {
  return 1;
}

size_t xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme_get_nr(void) {
  return 2 * svcntsw();
}

// Non-streaming NEON DOTPROD fast path for SVL=512b (nr=32): avoids SME mode
// transitions and shared SME-unit contention across threads during M=1 decode.
#if defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__)
#if !defined(__ARM_FEATURE_DOTPROD)
__attribute__((target("+dotprod")))
#endif
static void qp8_f32_qc2w_gemm_1x32c4_neon_dot_impl(
    size_t m, size_t n, size_t k, const void* lhs_packed,
    const void* rhs_packed, float* dst, size_t dst_stride_row, float clamp_min,
    float clamp_max) {
  const size_t nr = 32;
  const size_t k_internal = (k + 31) & ~(size_t)31;
  const size_t lhs_row_stride =
      k_internal * sizeof(int8_t) + sizeof(int32_t) + sizeof(float);
  const size_t rhs_weight_bytes = nr * (k_internal / 4);
  const size_t rhs_block_stride =
      rhs_weight_bytes + nr * (sizeof(int32_t) + sizeof(float) + sizeof(float));

  const int8x16_t vmask_c0 = vdupq_n_s8((int8_t)0xC0);
  const float32x4_t vmin = vdupq_n_f32(clamp_min);
  const float32x4_t vmax = vdupq_n_f32(clamp_max);

  for (size_t m_idx = 0; m_idx < m; ++m_idx) {
    const uint8_t* lhs_row =
        (const uint8_t*)lhs_packed + m_idx * lhs_row_stride;
    const int32_t lhs_neg_zp_val = unaligned_load_s32(lhs_row + k_internal);
    const float lhs_scale_val =
        unaligned_load_f32(lhs_row + k_internal + sizeof(int32_t));
    const int32x4_t vlhs_zp = vdupq_n_s32(lhs_neg_zp_val);
    const float32x4_t vlhs_scale = vdupq_n_f32(lhs_scale_val);
    float* dst_row = (float*)((uintptr_t)dst + m_idx * dst_stride_row);

    const uint8_t* rhs_block = (const uint8_t*)rhs_packed;
    for (size_t n_idx = 0; n_idx < n;
         n_idx += nr, rhs_block += rhs_block_stride) {
      int32x4_t vacc0 = vdupq_n_s32(0);
      int32x4_t vacc1 = vdupq_n_s32(0);
      int32x4_t vacc2 = vdupq_n_s32(0);
      int32x4_t vacc3 = vdupq_n_s32(0);
      int32x4_t vacc4 = vdupq_n_s32(0);
      int32x4_t vacc5 = vdupq_n_s32(0);
      int32x4_t vacc6 = vdupq_n_s32(0);
      int32x4_t vacc7 = vdupq_n_s32(0);

      const int8_t* a_ptr = (const int8_t*)lhs_row;
      const int8_t* w_ptr = (const int8_t*)rhs_block;
      for (size_t k_idx = 0; k_idx < k_internal; k_idx += 16) {
        const int8x16_t va = vld1q_s8(a_ptr);
        a_ptr += 16;

        {
          const int8x16_t vw0 = vld1q_s8(w_ptr + 0);
          const int8x16_t vw1 = vld1q_s8(w_ptr + 16);
          const int8x16_t vw2 = vld1q_s8(w_ptr + 32);
          const int8x16_t vw3 = vld1q_s8(w_ptr + 48);
          vacc0 = vdotq_laneq_s32(vacc0, vshlq_n_s8(vw0, 6), va, 0);
          vacc1 = vdotq_laneq_s32(vacc1, vshlq_n_s8(vw1, 6), va, 0);
          vacc2 = vdotq_laneq_s32(vacc2, vshlq_n_s8(vw2, 6), va, 0);
          vacc3 = vdotq_laneq_s32(vacc3, vshlq_n_s8(vw3, 6), va, 0);

          vacc0 = vdotq_laneq_s32(
              vacc0, vandq_s8(vshlq_n_s8(vw0, 4), vmask_c0), va, 1);
          vacc1 = vdotq_laneq_s32(
              vacc1, vandq_s8(vshlq_n_s8(vw1, 4), vmask_c0), va, 1);
          vacc2 = vdotq_laneq_s32(
              vacc2, vandq_s8(vshlq_n_s8(vw2, 4), vmask_c0), va, 1);
          vacc3 = vdotq_laneq_s32(
              vacc3, vandq_s8(vshlq_n_s8(vw3, 4), vmask_c0), va, 1);

          vacc0 = vdotq_laneq_s32(
              vacc0, vandq_s8(vshlq_n_s8(vw0, 2), vmask_c0), va, 2);
          vacc1 = vdotq_laneq_s32(
              vacc1, vandq_s8(vshlq_n_s8(vw1, 2), vmask_c0), va, 2);
          vacc2 = vdotq_laneq_s32(
              vacc2, vandq_s8(vshlq_n_s8(vw2, 2), vmask_c0), va, 2);
          vacc3 = vdotq_laneq_s32(
              vacc3, vandq_s8(vshlq_n_s8(vw3, 2), vmask_c0), va, 2);

          vacc0 = vdotq_laneq_s32(vacc0, vandq_s8(vw0, vmask_c0), va, 3);
          vacc1 = vdotq_laneq_s32(vacc1, vandq_s8(vw1, vmask_c0), va, 3);
          vacc2 = vdotq_laneq_s32(vacc2, vandq_s8(vw2, vmask_c0), va, 3);
          vacc3 = vdotq_laneq_s32(vacc3, vandq_s8(vw3, vmask_c0), va, 3);
        }
        {
          const int8x16_t vw4 = vld1q_s8(w_ptr + 64);
          const int8x16_t vw5 = vld1q_s8(w_ptr + 80);
          const int8x16_t vw6 = vld1q_s8(w_ptr + 96);
          const int8x16_t vw7 = vld1q_s8(w_ptr + 112);
          w_ptr += 128;

          vacc4 = vdotq_laneq_s32(vacc4, vshlq_n_s8(vw4, 6), va, 0);
          vacc5 = vdotq_laneq_s32(vacc5, vshlq_n_s8(vw5, 6), va, 0);
          vacc6 = vdotq_laneq_s32(vacc6, vshlq_n_s8(vw6, 6), va, 0);
          vacc7 = vdotq_laneq_s32(vacc7, vshlq_n_s8(vw7, 6), va, 0);

          vacc4 = vdotq_laneq_s32(
              vacc4, vandq_s8(vshlq_n_s8(vw4, 4), vmask_c0), va, 1);
          vacc5 = vdotq_laneq_s32(
              vacc5, vandq_s8(vshlq_n_s8(vw5, 4), vmask_c0), va, 1);
          vacc6 = vdotq_laneq_s32(
              vacc6, vandq_s8(vshlq_n_s8(vw6, 4), vmask_c0), va, 1);
          vacc7 = vdotq_laneq_s32(
              vacc7, vandq_s8(vshlq_n_s8(vw7, 4), vmask_c0), va, 1);

          vacc4 = vdotq_laneq_s32(
              vacc4, vandq_s8(vshlq_n_s8(vw4, 2), vmask_c0), va, 2);
          vacc5 = vdotq_laneq_s32(
              vacc5, vandq_s8(vshlq_n_s8(vw5, 2), vmask_c0), va, 2);
          vacc6 = vdotq_laneq_s32(
              vacc6, vandq_s8(vshlq_n_s8(vw6, 2), vmask_c0), va, 2);
          vacc7 = vdotq_laneq_s32(
              vacc7, vandq_s8(vshlq_n_s8(vw7, 2), vmask_c0), va, 2);

          vacc4 = vdotq_laneq_s32(vacc4, vandq_s8(vw4, vmask_c0), va, 3);
          vacc5 = vdotq_laneq_s32(vacc5, vandq_s8(vw5, vmask_c0), va, 3);
          vacc6 = vdotq_laneq_s32(vacc6, vandq_s8(vw6, vmask_c0), va, 3);
          vacc7 = vdotq_laneq_s32(vacc7, vandq_s8(vw7, vmask_c0), va, 3);
        }
      }

      const int32_t* rhs_sums = (const int32_t*)(rhs_block + rhs_weight_bytes);
      const float* rhs_scales = (const float*)(rhs_sums + nr);
      const float* rhs_biases = rhs_scales + nr;

      int32x4_t accs[8] = {vacc0, vacc1, vacc2, vacc3,
                           vacc4, vacc5, vacc6, vacc7};
      float32x4_t outs[8];
      for (size_t q = 0; q < 8; ++q) {
        const int32x4_t vrsum = vld1q_s32(rhs_sums + 4 * q);
        const float32x4_t vrscale = vld1q_f32(rhs_scales + 4 * q);
        const float32x4_t vrbias = vld1q_f32(rhs_biases + 4 * q);
        const int32x4_t vsum = vmlaq_s32(accs[q], vrsum, vlhs_zp);
        float32x4_t vf = vfmaq_f32(vrbias, vcvtq_f32_s32(vsum),
                                   vmulq_f32(vlhs_scale, vrscale));
        outs[q] = vminq_f32(vmaxq_f32(vf, vmin), vmax);
      }

      float* out_ptr = dst_row + n_idx;
      const size_t n_rem = (n - n_idx < nr) ? (n - n_idx) : nr;
      if (XNN_LIKELY(n_rem == nr)) {
        for (size_t q = 0; q < 8; ++q) {
          vst1q_f32(out_ptr + 4 * q, outs[q]);
        }
      } else {
        size_t q = 0;
        for (; q * 4 + 4 <= n_rem; ++q) {
          vst1q_f32(out_ptr + 4 * q, outs[q]);
        }
        const size_t rem = n_rem - q * 4;
        if (rem != 0) {
          float tmp[4];
          vst1q_f32(tmp, outs[q]);
          for (size_t j = 0; j < rem; ++j) {
            out_ptr[4 * q + j] = tmp[j];
          }
        }
      }
    }
  }
}
#endif

// General VLA SSVE fallback for non-512b SVLs (128b, 256b, 1024b).
__arm_locally_streaming static void
qp8_f32_qc2w_gemm_1x32c4_sme_impl(
    size_t m, size_t n, size_t k, const void* lhs_packed,
    const void* rhs_packed, float* dst, size_t dst_stride_row, float clamp_min,
    float clamp_max) {
  const size_t vl = svcntw();
  const size_t svl_b = svcntb();
  const size_t nr = 2 * vl;
  const size_t k_internal = (k + 31) & ~(size_t)31;
  const size_t lhs_row_stride =
      k_internal * sizeof(int8_t) + sizeof(int32_t) + sizeof(float);
  const size_t rhs_weight_bytes = nr * (k_internal / 4);
  const size_t rhs_block_stride =
      rhs_weight_bytes + nr * (sizeof(int32_t) + sizeof(float) + sizeof(float));

  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const svint8_t vmask_c0 = svdup_n_s8((int8_t)0xC0);
  const svfloat32_t vmin = svdup_n_f32(clamp_min);
  const svfloat32_t vmax = svdup_n_f32(clamp_max);

  for (size_t m_idx = 0; m_idx < m; ++m_idx) {
    const uint8_t* lhs_row =
        (const uint8_t*)lhs_packed + m_idx * lhs_row_stride;
    int32_t lhs_neg_zp_val;
    float lhs_scale_val;
    __builtin_memcpy(&lhs_neg_zp_val, lhs_row + k_internal, sizeof(int32_t));
    __builtin_memcpy(&lhs_scale_val, lhs_row + k_internal + sizeof(int32_t),
                     sizeof(float));
    const svint32_t vlhs_zp = svdup_n_s32(lhs_neg_zp_val);
    const svfloat32_t vlhs_scale = svdup_n_f32(lhs_scale_val);
    float* dst_row = (float*)((uintptr_t)dst + m_idx * dst_stride_row);

    const uint8_t* rhs_block = (const uint8_t*)rhs_packed;
    for (size_t n_idx = 0; n_idx < n;
         n_idx += nr, rhs_block += rhs_block_stride) {
      svint32_t vacc0 = svdup_n_s32(0);
      svint32_t vacc1 = svdup_n_s32(0);

      const int8_t* a_ptr = (const int8_t*)lhs_row;
      const int8_t* w_ptr = (const int8_t*)rhs_block;
      for (size_t k_idx = 0; k_idx < k_internal; k_idx += 16) {
        const svint8_t va = svld1rq_s8(pg8, a_ptr);
        a_ptr += 16;
        const svint8_t vw0 = svld1_vnum_s8(pg8, w_ptr, 0);
        const svint8_t vw1 = svld1_vnum_s8(pg8, w_ptr, 1);
        w_ptr += 2 * svl_b;

        vacc0 = svdot_lane_s32(vacc0, svlsl_n_s8_x(pg8, vw0, 6), va, 0);
        vacc1 = svdot_lane_s32(vacc1, svlsl_n_s8_x(pg8, vw1, 6), va, 0);
        vacc0 = svdot_lane_s32(
            vacc0, svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw0, 4), vmask_c0), va, 1);
        vacc1 = svdot_lane_s32(
            vacc1, svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw1, 4), vmask_c0), va, 1);
        vacc0 = svdot_lane_s32(
            vacc0, svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw0, 2), vmask_c0), va, 2);
        vacc1 = svdot_lane_s32(
            vacc1, svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw1, 2), vmask_c0), va, 2);
        vacc0 = svdot_lane_s32(vacc0, svand_s8_x(pg8, vw0, vmask_c0), va, 3);
        vacc1 = svdot_lane_s32(vacc1, svand_s8_x(pg8, vw1, vmask_c0), va, 3);
      }

      const int32_t* rhs_sums = (const int32_t*)(rhs_block + rhs_weight_bytes);
      const float* rhs_scales = (const float*)(rhs_sums + nr);
      const float* rhs_biases = rhs_scales + nr;

      vacc0 =
          svmla_s32_m(pg32, vacc0, svld1_vnum_s32(pg32, rhs_sums, 0), vlhs_zp);
      vacc1 =
          svmla_s32_m(pg32, vacc1, svld1_vnum_s32(pg32, rhs_sums, 1), vlhs_zp);

      svfloat32_t vf0 = svmla_f32_m(
          pg32, svld1_vnum_f32(pg32, rhs_biases, 0),
          svcvt_f32_s32_x(pg32, vacc0),
          svmul_f32_x(pg32, vlhs_scale, svld1_vnum_f32(pg32, rhs_scales, 0)));
      svfloat32_t vf1 = svmla_f32_m(
          pg32, svld1_vnum_f32(pg32, rhs_biases, 1),
          svcvt_f32_s32_x(pg32, vacc1),
          svmul_f32_x(pg32, vlhs_scale, svld1_vnum_f32(pg32, rhs_scales, 1)));

      const size_t n_rem = n - n_idx;
      const svbool_t p_out0 = svwhilelt_b32_u64(0 * vl, n_rem);
      const svbool_t p_out1 = svwhilelt_b32_u64(1 * vl, n_rem);
      svst1_vnum_f32(p_out0, dst_row + n_idx, 0,
                     svmin_f32_m(pg32, svmax_f32_m(pg32, vf0, vmin), vmax));
      svst1_vnum_f32(p_out1, dst_row + n_idx, 1,
                     svmin_f32_m(pg32, svmax_f32_m(pg32, vf1, vmin), vmax));
    }
  }
}

void xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme(
    size_t m, size_t n, size_t k, const void* lhs_packed,
    const void* rhs_packed, float* dst, size_t dst_stride_row,
    size_t dst_stride_col, struct xnn_f32_minmax_params* minmax_params) {
  (void)dst_stride_col;
  if (m == 0 || n == 0) {
    return;
  }
#if defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__)
  if (XNN_LIKELY(svcntsw() == 16)) {
    qp8_f32_qc2w_gemm_1x32c4_neon_dot_impl(
        m, n, k, lhs_packed, rhs_packed, dst, dst_stride_row,
        minmax_params->scalar.min, minmax_params->scalar.max);
    return;
  }
#endif
  qp8_f32_qc2w_gemm_1x32c4_sme_impl(
      m, n, k, lhs_packed, rhs_packed, dst, dst_stride_row,
      minmax_params->scalar.min, minmax_params->scalar.max);
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
