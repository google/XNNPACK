// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
#include <arm_neon.h>
#include <arm_sme.h>
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"

#if defined(__GNUC__) || defined(__clang__)
#define XNN_PQS8_NOINLINE __attribute__((__noinline__))
#elif defined(_MSC_VER)
#define XNN_PQS8_NOINLINE __declspec(noinline)
#else
#define XNN_PQS8_NOINLINE
#endif

#if !defined(__APPLE__) && \
    (defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__))
#if !defined(__ARM_FEATURE_DOTPROD) && (defined(__GNUC__) || defined(__clang__))
#define XNN_TARGET_DOTPROD __attribute__((target("+dotprod")))
#else
#define XNN_TARGET_DOTPROD
#endif

static XNN_TARGET_DOTPROD XNN_INLINE void xnn_pqs8_qc8w_sme2_neon_store32(
    int32x4_t vacc0, int32x4_t vacc1, int32x4_t vacc2, int32x4_t vacc3,
    int32x4_t vacc4, int32x4_t vacc5, int32x4_t vacc6, int32x4_t vacc7,
    const float* scale_ptr, int32x4_t vzp, int8x16_t vmin, int8x16_t vmax,
    int8_t* dst, size_t nc_rem) {
  const int32x4_t vq0 = vqaddq_s32(
      vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(vacc0), vld1q_f32(scale_ptr + 0))),
      vzp);
  const int32x4_t vq1 = vqaddq_s32(
      vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(vacc1), vld1q_f32(scale_ptr + 4))),
      vzp);
  const int32x4_t vq2 = vqaddq_s32(
      vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(vacc2), vld1q_f32(scale_ptr + 8))),
      vzp);
  const int32x4_t vq3 = vqaddq_s32(
      vcvtnq_s32_f32(
          vmulq_f32(vcvtq_f32_s32(vacc3), vld1q_f32(scale_ptr + 12))),
      vzp);
  const int32x4_t vq4 = vqaddq_s32(
      vcvtnq_s32_f32(
          vmulq_f32(vcvtq_f32_s32(vacc4), vld1q_f32(scale_ptr + 16))),
      vzp);
  const int32x4_t vq5 = vqaddq_s32(
      vcvtnq_s32_f32(
          vmulq_f32(vcvtq_f32_s32(vacc5), vld1q_f32(scale_ptr + 20))),
      vzp);
  const int32x4_t vq6 = vqaddq_s32(
      vcvtnq_s32_f32(
          vmulq_f32(vcvtq_f32_s32(vacc6), vld1q_f32(scale_ptr + 24))),
      vzp);
  const int32x4_t vq7 = vqaddq_s32(
      vcvtnq_s32_f32(
          vmulq_f32(vcvtq_f32_s32(vacc7), vld1q_f32(scale_ptr + 28))),
      vzp);
  const int16x8_t vh01 = vqmovn_high_s32(vqmovn_s32(vq0), vq1);
  const int16x8_t vh23 = vqmovn_high_s32(vqmovn_s32(vq2), vq3);
  const int16x8_t vh45 = vqmovn_high_s32(vqmovn_s32(vq4), vq5);
  const int16x8_t vh67 = vqmovn_high_s32(vqmovn_s32(vq6), vq7);
  const int8x16_t vout0 =
      vmaxq_s8(vminq_s8(vqmovn_high_s16(vqmovn_s16(vh01), vh23), vmax), vmin);
  const int8x16_t vout1 =
      vmaxq_s8(vminq_s8(vqmovn_high_s16(vqmovn_s16(vh45), vh67), vmax), vmin);
  if (XNN_LIKELY(nc_rem >= 32)) {
    vst1q_s8(dst, vout0);
    vst1q_s8(dst + 16, vout1);
  } else {
    int8_t tmp[32];
    vst1q_s8(tmp, vout0);
    vst1q_s8(tmp + 16, vout1);
    memcpy(dst, tmp, nc_rem);
  }
}

static XNN_TARGET_DOTPROD XNN_PQS8_NOINLINE void
xnn_pqs8_qc8w_gemm_1x32c4_sme2_neon_dot(
    size_t nc, size_t kc, const int8_t* lhs_row, const void* w, int8_t* c_inc,
    const union xnn_qs8_qc8w_conv_minmax_params* minmax_params) {
  const size_t k_block4 = (kc - 1) / 4 + 1;
  const size_t w_block_size = 256 + k_block4 * 128;
  // The zero-padded tail of the LHS row is the same for every N block. Build
  // it once, before the other constants, so the loop below has no call.
  const size_t k_tail = kc & ~(size_t)15;
  const size_t rem4 = (kc - k_tail + 3) / 4;
  int8x16_t va_tail = vdupq_n_s8(0);
  if (k_tail < kc) {
    int8_t a_tail[16] = {0};
    memcpy(a_tail, lhs_row + k_tail, kc - k_tail);
    va_tail = vld1q_s8(a_tail);
  }
  const int32x4_t vzp =
      vdupq_n_s32(minmax_params->fp32_scalar.output_zero_point);
  const int8x16_t vmin =
      vdupq_n_s8((int8_t)minmax_params->fp32_scalar.output_min);
  const int8x16_t vmax =
      vdupq_n_s8((int8_t)minmax_params->fp32_scalar.output_max);
  const uint8_t* w_cur = (const uint8_t*)w;

  while (nc > 0) {
    const uint8_t* p0 = w_cur;
    w_cur += w_block_size;
    const int32_t* b0 = (const int32_t*)(const void*)p0;
    int32x4_t vacc0 = vld1q_s32(b0 + 0);
    int32x4_t vacc1 = vld1q_s32(b0 + 4);
    int32x4_t vacc2 = vld1q_s32(b0 + 8);
    int32x4_t vacc3 = vld1q_s32(b0 + 12);
    int32x4_t vacc4 = vld1q_s32(b0 + 16);
    int32x4_t vacc5 = vld1q_s32(b0 + 20);
    int32x4_t vacc6 = vld1q_s32(b0 + 24);
    int32x4_t vacc7 = vld1q_s32(b0 + 28);
    const int8_t* w0 = (const int8_t*)(p0 + 128);
    size_t k = 0;
    for (; k + 16 <= kc; k += 16) {
      const int8x16_t va = vld1q_s8(lhs_row + k);
#define XNN_QC8W_SME2_STEP_1P(LANE)                             \
  vacc0 = vdotq_laneq_s32(vacc0, vld1q_s8(w0 + 0), va, LANE);   \
  vacc1 = vdotq_laneq_s32(vacc1, vld1q_s8(w0 + 16), va, LANE);  \
  vacc2 = vdotq_laneq_s32(vacc2, vld1q_s8(w0 + 32), va, LANE);  \
  vacc3 = vdotq_laneq_s32(vacc3, vld1q_s8(w0 + 48), va, LANE);  \
  vacc4 = vdotq_laneq_s32(vacc4, vld1q_s8(w0 + 64), va, LANE);  \
  vacc5 = vdotq_laneq_s32(vacc5, vld1q_s8(w0 + 80), va, LANE);  \
  vacc6 = vdotq_laneq_s32(vacc6, vld1q_s8(w0 + 96), va, LANE);  \
  vacc7 = vdotq_laneq_s32(vacc7, vld1q_s8(w0 + 112), va, LANE); \
  w0 += 128;
      XNN_QC8W_SME2_STEP_1P(0)
      XNN_QC8W_SME2_STEP_1P(1)
      XNN_QC8W_SME2_STEP_1P(2)
      XNN_QC8W_SME2_STEP_1P(3)
    }
    if (k < kc) {
      const int8x16_t va = va_tail;
      XNN_QC8W_SME2_STEP_1P(0)
      if (rem4 > 1) {
        XNN_QC8W_SME2_STEP_1P(1)
      }
      if (rem4 > 2) {
        XNN_QC8W_SME2_STEP_1P(2)
      }
      if (rem4 > 3) {
        XNN_QC8W_SME2_STEP_1P(3)
      }
    }
#undef XNN_QC8W_SME2_STEP_1P
    xnn_pqs8_qc8w_sme2_neon_store32(
        vacc0, vacc1, vacc2, vacc3, vacc4, vacc5, vacc6, vacc7,
        (const float*)(const void*)w0, vzp, vmin, vmax, c_inc, nc);
    if (nc > 32) {
      c_inc += 32;
      nc -= 32;
    } else {
      break;
    }
  }
}
#undef XNN_TARGET_DOTPROD
#endif

size_t xnn_pqs8_qc8w_gemm_minmax_ukernel_1x32c4__sme2_get_mr(void) {
  return 1;
}

size_t xnn_pqs8_qc8w_gemm_minmax_ukernel_1x32c4__sme2_get_nr(void) {
  return 2 * svcntsw();
}

#if defined(__APPLE__)
#define PREFETCH_W_MATRIX
#endif

__arm_locally_streaming __arm_new("za")
static XNN_PQS8_NOINLINE void xnn_pqs8_qc8w_gemm_1x32c4_sme2_impl(
    size_t mr,
    size_t nc,
    size_t kc,
    const void* lhs_packed,
    const void* w,
    void* dst,
    size_t dst_stride_row,
    size_t dst_stride_col,
    const union xnn_qs8_qc8w_conv_minmax_params* minmax_params)
{
#ifdef PREFETCH_W_MATRIX
  const size_t prfm_line_size = 128;
  const size_t prfm_min_w_size = (16 * 1024 * 1024);
#endif
  if XNN_UNLIKELY(mr == 0 || nc == 0) {
    return;
  }
  assert(mr == 1);
  assert(kc != 0);
  assert(dst_stride_col == sizeof(int8_t));
  (void) mr;
  (void) dst_stride_row;
  (void) dst_stride_col;

  const int32_t output_zero_point = minmax_params->fp32_scalar.output_zero_point;
  const int32_t output_min = minmax_params->fp32_scalar.output_min;
  const int32_t output_max = minmax_params->fp32_scalar.output_max;

  const svint32_t voutput_zp_vec = svdup_n_s32(output_zero_point);
  const svint8_t voutput_min_vec = svdup_n_s8((int8_t) output_min);
  const svint8_t voutput_max_vec = svdup_n_s8((int8_t) output_max);

  const size_t nr = 2 * svcntw();
  const svbool_t pg_8_all = svptrue_b8();
  const svbool_t pg_32_all = svptrue_b32();
  const svcount_t pcnt_8_all = svptrue_c8();
  const svcount_t pcnt_32_all = svptrue_c32();

  const size_t k_block4 = (kc + 3) / 4;
  const size_t k_unroll4 = kc / 16;
  const size_t k_remainder = k_block4 - k_unroll4 * 4;
  const size_t k_tail = kc - k_unroll4 * 16;

  const size_t w_block_size = 4 * nr + k_block4 * 4 * nr + 4 * nr;

  int8_t* c_inc = (int8_t*) dst;
  const uint32_t o2 = (k_unroll4 >= 8) ? 2 : 0;
  const uint32_t o3 = o2 + 1;

#ifdef PREFETCH_W_MATRIX
  const int8_t* w_base = (const int8_t*) w;
  const size_t nc_rup_nr = ((nc + nr - 1) / nr) * nr;
  const size_t total_w_size = (nc_rup_nr / nr) * w_block_size;
  const size_t prfm_dist_size = 16 * 16 * nr;
  const size_t upfront_prefetch_w_block = (prfm_dist_size < w_block_size) ? prfm_dist_size : w_block_size;
  const bool need_prfm = total_w_size > prfm_min_w_size;
#endif

  do {
    svzero_za();

    const int8_t* a_inc = (const int8_t*) lhs_packed;
    const int8_t* w0 = (const int8_t*) w;
    svfloat32x2_t vscale_0;
    svfloat32x2_t vscale_1;
    svint32x4_t vacc_x4;

    if (nc > nr) {
      const int8_t* w1 = w0 + w_block_size;

#ifdef PREFETCH_W_MATRIX
      size_t prfm_base_0 = (size_t) (w0 - w_base);
      size_t prfm_end_0 = need_prfm ? (prfm_base_0 + w_block_size) : 0;
      size_t prfm_pos_0 = need_prfm
          ? ((prfm_base_0 + prfm_line_size - 1) & ~(size_t) (prfm_line_size - 1))
          : 0;
      size_t prfm_acc_0 = need_prfm ? (prfm_base_0 + upfront_prefetch_w_block) : 0;
      for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
      }
      size_t prfm_base_1 = (size_t) (w1 - w_base);
      size_t prfm_end_1 = need_prfm ? (prfm_base_1 + w_block_size) : 0;
      size_t prfm_pos_1 = need_prfm
          ? ((prfm_base_1 + prfm_line_size - 1) & ~(size_t) (prfm_line_size - 1))
          : 0;
      size_t prfm_acc_1 = need_prfm ? (prfm_base_1 + upfront_prefetch_w_block) : 0;
      for (; prfm_pos_1 < prfm_acc_1; prfm_pos_1 += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos_1, 0, 2);
      }
#endif

      svint32x2_t vbias_0 = svld1_s32_x2(pcnt_32_all, (const int32_t*) (const void*) w0); w0 += 4 * nr;
      svint32x2_t vbias_1 = svld1_s32_x2(pcnt_32_all, (const int32_t*) (const void*) w1); w1 += 4 * nr;
      svadd_za32_s32_vg1x4(0, svcreate4_s32(svget2_s32(vbias_0, 0), svget2_s32(vbias_0, 1), svget2_s32(vbias_1, 0), svget2_s32(vbias_1, 1)));

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t k_iter = 0; k_iter < k_unroll4; ++k_iter) {
        svint8_t va = svld1rq_s8(pg_8_all, a_inc); a_inc += 16;

        svint8x2_t vb0_0 = svld1_s8_x2(pcnt_8_all, w0);
        svint8x2_t vb1_0 = svld1_s8_x2(pcnt_8_all, w1);
        svint8x2_t vb0_1 = svld1_s8_x2(pcnt_8_all, w0 + 4 * nr);
        svint8x2_t vb1_1 = svld1_s8_x2(pcnt_8_all, w1 + 4 * nr);
        svint8x2_t vb0_2 = svld1_s8_x2(pcnt_8_all, w0 + 8 * nr);
        svint8x2_t vb1_2 = svld1_s8_x2(pcnt_8_all, w1 + 8 * nr);
        svint8x2_t vb0_3 = svld1_s8_x2(pcnt_8_all, w0 + 12 * nr);
        svint8x2_t vb1_3 = svld1_s8_x2(pcnt_8_all, w1 + 12 * nr);
        w0 += 16 * nr;
        w1 += 16 * nr;

#ifdef PREFETCH_W_MATRIX
        if (prfm_acc_0 < prfm_end_0) {
          prfm_acc_0 += 16 * nr;
          if (prfm_acc_0 > prfm_end_0) {
            prfm_acc_0 = prfm_end_0;
          }
          for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
          }
        }
        if (prfm_acc_1 < prfm_end_1) {
          prfm_acc_1 += 16 * nr;
          if (prfm_acc_1 > prfm_end_1) {
            prfm_acc_1 = prfm_end_1;
          }
          for (; prfm_pos_1 < prfm_acc_1; prfm_pos_1 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_1, 0, 2);
          }
        }
#endif

        svdot_lane_za32_s8_vg1x4(0, svcreate4_s8(svget2_s8(vb0_0, 0), svget2_s8(vb0_0, 1), svget2_s8(vb1_0, 0), svget2_s8(vb1_0, 1)), va, 0);
        svdot_lane_za32_s8_vg1x4(1, svcreate4_s8(svget2_s8(vb0_1, 0), svget2_s8(vb0_1, 1), svget2_s8(vb1_1, 0), svget2_s8(vb1_1, 1)), va, 1);
        svdot_lane_za32_s8_vg1x4(o2, svcreate4_s8(svget2_s8(vb0_2, 0), svget2_s8(vb0_2, 1), svget2_s8(vb1_2, 0), svget2_s8(vb1_2, 1)), va, 2);
        svdot_lane_za32_s8_vg1x4(o3, svcreate4_s8(svget2_s8(vb0_3, 0), svget2_s8(vb0_3, 1), svget2_s8(vb1_3, 0), svget2_s8(vb1_3, 1)), va, 3);
      }

      if (k_remainder != 0) {
        svint8_t va = svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc);

        svint8x2_t vb0_0 = svld1_s8_x2(pcnt_8_all, w0); w0 += 4 * nr;
        svint8x2_t vb1_0 = svld1_s8_x2(pcnt_8_all, w1); w1 += 4 * nr;
        svdot_lane_za32_s8_vg1x4(0, svcreate4_s8(svget2_s8(vb0_0, 0), svget2_s8(vb0_0, 1), svget2_s8(vb1_0, 0), svget2_s8(vb1_0, 1)), va, 0);

        if (k_remainder > 1) {
          svint8x2_t vb0_1 = svld1_s8_x2(pcnt_8_all, w0); w0 += 4 * nr;
          svint8x2_t vb1_1 = svld1_s8_x2(pcnt_8_all, w1); w1 += 4 * nr;
          svdot_lane_za32_s8_vg1x4(1, svcreate4_s8(svget2_s8(vb0_1, 0), svget2_s8(vb0_1, 1), svget2_s8(vb1_1, 0), svget2_s8(vb1_1, 1)), va, 1);
        }
        if (k_remainder > 2) {
          svint8x2_t vb0_2 = svld1_s8_x2(pcnt_8_all, w0); w0 += 4 * nr;
          svint8x2_t vb1_2 = svld1_s8_x2(pcnt_8_all, w1); w1 += 4 * nr;
          svdot_lane_za32_s8_vg1x4(o2, svcreate4_s8(svget2_s8(vb0_2, 0), svget2_s8(vb0_2, 1), svget2_s8(vb1_2, 0), svget2_s8(vb1_2, 1)), va, 2);
        }
        if (k_remainder > 3) {
          svint8x2_t vb0_3 = svld1_s8_x2(pcnt_8_all, w0); w0 += 4 * nr;
          svint8x2_t vb1_3 = svld1_s8_x2(pcnt_8_all, w1); w1 += 4 * nr;
          svdot_lane_za32_s8_vg1x4(o3, svcreate4_s8(svget2_s8(vb0_3, 0), svget2_s8(vb0_3, 1), svget2_s8(vb1_3, 0), svget2_s8(vb1_3, 1)), va, 3);
        }
      }

#ifdef PREFETCH_W_MATRIX
      for (; prfm_pos_0 < prfm_end_0; prfm_pos_0 += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
      }
      for (; prfm_pos_1 < prfm_end_1; prfm_pos_1 += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos_1, 0, 2);
      }
#endif
      vscale_0 = svld1_f32_x2(pcnt_32_all, (const float*) (const void*) w0);
      vscale_1 = svld1_f32_x2(pcnt_32_all, (const float*) (const void*) w1);
      w = w1 + 4 * nr;

      svint32x4_t vacc0_x4 = svread_za32_s32_vg1x4(0);
      svint32x4_t vacc1_x4 = svread_za32_s32_vg1x4(1);
      if (o2 != 0) {
        const svint32x4_t vacc2_x4 = svread_za32_s32_vg1x4(2);
        const svint32x4_t vacc3_x4 = svread_za32_s32_vg1x4(3);
        vacc0_x4 = svcreate4_s32(
            svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 0), svget4_s32(vacc2_x4, 0)),
            svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 1), svget4_s32(vacc2_x4, 1)),
            svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 2), svget4_s32(vacc2_x4, 2)),
            svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 3), svget4_s32(vacc2_x4, 3)));
        vacc1_x4 = svcreate4_s32(
            svadd_s32_x(pg_32_all, svget4_s32(vacc1_x4, 0), svget4_s32(vacc3_x4, 0)),
            svadd_s32_x(pg_32_all, svget4_s32(vacc1_x4, 1), svget4_s32(vacc3_x4, 1)),
            svadd_s32_x(pg_32_all, svget4_s32(vacc1_x4, 2), svget4_s32(vacc3_x4, 2)),
            svadd_s32_x(pg_32_all, svget4_s32(vacc1_x4, 3), svget4_s32(vacc3_x4, 3)));
      }
      vacc_x4 = svcreate4_s32(
          svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 0), svget4_s32(vacc1_x4, 0)),
          svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 1), svget4_s32(vacc1_x4, 1)),
          svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 2), svget4_s32(vacc1_x4, 2)),
          svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 3), svget4_s32(vacc1_x4, 3)));
    } else {
#ifdef PREFETCH_W_MATRIX
      size_t prfm_base_0 = (size_t) (w0 - w_base);
      size_t prfm_end_0 = need_prfm ? (prfm_base_0 + w_block_size) : 0;
      size_t prfm_pos_0 = need_prfm
          ? ((prfm_base_0 + prfm_line_size - 1) & ~(size_t) (prfm_line_size - 1))
          : 0;
      size_t prfm_acc_0 = need_prfm ? (prfm_base_0 + upfront_prefetch_w_block) : 0;
      for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
      }
#endif

      svint32x2_t vbias_0 = svld1_s32_x2(pcnt_32_all, (const int32_t*) (const void*) w0); w0 += 4 * nr;
      svadd_za32_s32_vg1x2(0, vbias_0);

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t k_iter = 0; k_iter < k_unroll4; ++k_iter) {
        svint8_t va = svld1rq_s8(pg_8_all, a_inc); a_inc += 16;

        const svint8x4_t vb0_01 = svld1_s8_x4(pcnt_8_all, w0);
        const svint8x4_t vb0_23 = svld1_s8_x4(pcnt_8_all, w0 + 8 * nr);
        svint8x2_t vb0_0 = svcreate2_s8(svget4_s8(vb0_01, 0), svget4_s8(vb0_01, 1));
        svint8x2_t vb0_1 = svcreate2_s8(svget4_s8(vb0_01, 2), svget4_s8(vb0_01, 3));
        svint8x2_t vb0_2 = svcreate2_s8(svget4_s8(vb0_23, 0), svget4_s8(vb0_23, 1));
        svint8x2_t vb0_3 = svcreate2_s8(svget4_s8(vb0_23, 2), svget4_s8(vb0_23, 3));
        w0 += 16 * nr;

#ifdef PREFETCH_W_MATRIX
        if (prfm_acc_0 < prfm_end_0) {
          prfm_acc_0 += 16 * nr;
          if (prfm_acc_0 > prfm_end_0) {
            prfm_acc_0 = prfm_end_0;
          }
          for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
          }
        }
#endif

        svdot_lane_za32_s8_vg1x2(0, vb0_0, va, 0);
        svdot_lane_za32_s8_vg1x2(1, vb0_1, va, 1);
        svdot_lane_za32_s8_vg1x2(2, vb0_2, va, 2);
        svdot_lane_za32_s8_vg1x2(3, vb0_3, va, 3);
      }

      if (k_remainder != 0) {
        svint8_t va = svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc);

        svint8x2_t vb0_0 = svld1_s8_x2(pcnt_8_all, w0); w0 += 4 * nr;
        svdot_lane_za32_s8_vg1x2(0, vb0_0, va, 0);

        if (k_remainder > 1) {
          svint8x2_t vb0_1 = svld1_s8_x2(pcnt_8_all, w0); w0 += 4 * nr;
          svdot_lane_za32_s8_vg1x2(1, vb0_1, va, 1);
        }
        if (k_remainder > 2) {
          svint8x2_t vb0_2 = svld1_s8_x2(pcnt_8_all, w0); w0 += 4 * nr;
          svdot_lane_za32_s8_vg1x2(2, vb0_2, va, 2);
        }
        if (k_remainder > 3) {
          svint8x2_t vb0_3 = svld1_s8_x2(pcnt_8_all, w0); w0 += 4 * nr;
          svdot_lane_za32_s8_vg1x2(3, vb0_3, va, 3);
        }
      }

#ifdef PREFETCH_W_MATRIX
      for (; prfm_pos_0 < prfm_end_0; prfm_pos_0 += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
      }
#endif
      vscale_0 = svld1_f32_x2(pcnt_32_all, (const float*) (const void*) w0);
      vscale_1 = vscale_0;
      w = w0 + 4 * nr;

      svint32x2_t vacc0_x2 = svread_za32_s32_vg1x2(0);
      svint32x2_t vacc1_x2 = svread_za32_s32_vg1x2(1);
      svint32x2_t vacc2_x2 = svread_za32_s32_vg1x2(2);
      svint32x2_t vacc3_x2 = svread_za32_s32_vg1x2(3);
      const svint32_t vsum_0 = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all, svget2_s32(vacc0_x2, 0), svget2_s32(vacc1_x2, 0)),
          svadd_s32_x(pg_32_all, svget2_s32(vacc2_x2, 0), svget2_s32(vacc3_x2, 0)));
      const svint32_t vsum_1 = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all, svget2_s32(vacc0_x2, 1), svget2_s32(vacc1_x2, 1)),
          svadd_s32_x(pg_32_all, svget2_s32(vacc2_x2, 1), svget2_s32(vacc3_x2, 1)));
      vacc_x4 = svcreate4_s32(vsum_0, vsum_1, vsum_0, vsum_1);
    }

    svfloat32x4_t vout_x4 = svcvt_f32_s32_x4(vacc_x4);

    svfloat32x4_t scaled_x4 = svcreate4_f32(
        svmul_f32_x(pg_32_all, svget4_f32(vout_x4, 0), svget2_f32(vscale_0, 0)),
        svmul_f32_x(pg_32_all, svget4_f32(vout_x4, 1), svget2_f32(vscale_0, 1)),
        svmul_f32_x(pg_32_all, svget4_f32(vout_x4, 2), svget2_f32(vscale_1, 0)),
        svmul_f32_x(pg_32_all, svget4_f32(vout_x4, 3), svget2_f32(vscale_1, 1)));

    scaled_x4 = svrintn_f32_x4(scaled_x4);

    svint32x4_t vquant_x4 = svcvt_s32_f32_x4(scaled_x4);
    vquant_x4 = svcreate4_s32(
        svqadd_s32(svget4_s32(vquant_x4, 0), voutput_zp_vec),
        svqadd_s32(svget4_s32(vquant_x4, 1), voutput_zp_vec),
        svqadd_s32(svget4_s32(vquant_x4, 2), voutput_zp_vec),
        svqadd_s32(svget4_s32(vquant_x4, 3), voutput_zp_vec));

    svint8_t vout_8 = svqcvt_s8_s32_x4(vquant_x4);
    vout_8 = svmax_s8_x(pg_8_all, vout_8, voutput_min_vec);
    vout_8 = svmin_s8_x(pg_8_all, vout_8, voutput_max_vec);

    svst1_s8(svwhilelt_b8_u64(0, nc), c_inc, vout_8);

    if (nc > 2 * nr) {
      c_inc += 2 * nr;
      nc -= 2 * nr;
    } else {
      nc = 0;
    }
  } while (nc != 0);
}

#undef PREFETCH_W_MATRIX

void xnn_pqs8_qc8w_gemm_minmax_ukernel_1x32c4__sme2(
    size_t mr, size_t nc, size_t kc, const void* lhs_packed, const void* w,
    void* dst, size_t dst_stride_row, size_t dst_stride_col,
    const void* minmax_params_ptr) {
  const union xnn_qs8_qc8w_conv_minmax_params* minmax_params =
      (const union xnn_qs8_qc8w_conv_minmax_params*)minmax_params_ptr;
  if XNN_UNLIKELY (mr == 0 || nc == 0) {
    return;
  }
#if !defined(__APPLE__) && \
    (defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__))
  // Use zero-smstart AdvSIMD dotprod for L1/L2-resident weights (<= 2M
  // elements); larger DRAM-bound shapes stay on the 2-panel streaming SME2
  // path.
  if (2 * svcntsw() == 32 && kc != 0 && kc <= (2 * 1024 * 1024) / nc) {
    assert(mr == 1);
    assert(dst_stride_col == sizeof(int8_t));
    xnn_pqs8_qc8w_gemm_1x32c4_sme2_neon_dot(nc, kc, (const int8_t*)lhs_packed,
                                            w, (int8_t*)dst, minmax_params);
    return;
  }
#endif
  xnn_pqs8_qc8w_gemm_1x32c4_sme2_impl(mr, nc, kc, lhs_packed, w, dst,
                                      dst_stride_row, dst_stride_col,
                                      minmax_params);
}

#undef XNN_PQS8_NOINLINE

#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
