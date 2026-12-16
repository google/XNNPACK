// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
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

static XNN_TARGET_DOTPROD XNN_INLINE void xnn_pqs8_qc8w_neon_store32(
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
xnn_pqs8_qc8w_gemm_1x32c4_neon_dot(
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
#if defined(__GNUC__) || defined(__clang__)
      __builtin_prefetch(w0 + 512, 0, 0);
#endif
      const int8x16_t va = vld1q_s8(lhs_row + k);
#define XNN_QC8W_STEP_1P(LANE)                                  \
  vacc0 = vdotq_laneq_s32(vacc0, vld1q_s8(w0 + 0), va, LANE);   \
  vacc1 = vdotq_laneq_s32(vacc1, vld1q_s8(w0 + 16), va, LANE);  \
  vacc2 = vdotq_laneq_s32(vacc2, vld1q_s8(w0 + 32), va, LANE);  \
  vacc3 = vdotq_laneq_s32(vacc3, vld1q_s8(w0 + 48), va, LANE);  \
  vacc4 = vdotq_laneq_s32(vacc4, vld1q_s8(w0 + 64), va, LANE);  \
  vacc5 = vdotq_laneq_s32(vacc5, vld1q_s8(w0 + 80), va, LANE);  \
  vacc6 = vdotq_laneq_s32(vacc6, vld1q_s8(w0 + 96), va, LANE);  \
  vacc7 = vdotq_laneq_s32(vacc7, vld1q_s8(w0 + 112), va, LANE); \
  w0 += 128;
      XNN_QC8W_STEP_1P(0)
      XNN_QC8W_STEP_1P(1)
      XNN_QC8W_STEP_1P(2)
      XNN_QC8W_STEP_1P(3)
    }
    if (k < kc) {
      const int8x16_t va = va_tail;
      XNN_QC8W_STEP_1P(0)
      if (rem4 > 1) {
        XNN_QC8W_STEP_1P(1)
      }
      if (rem4 > 2) {
        XNN_QC8W_STEP_1P(2)
      }
      if (rem4 > 3) {
        XNN_QC8W_STEP_1P(3)
      }
    }
#undef XNN_QC8W_STEP_1P
    xnn_pqs8_qc8w_neon_store32(vacc0, vacc1, vacc2, vacc3, vacc4, vacc5, vacc6,
                               vacc7, (const float*)(const void*)w0, vzp, vmin,
                               vmax, c_inc, nc);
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

size_t xnn_pqs8_qc8w_gemm_minmax_ukernel_1x32c4__sme_get_mr(void) {
  return 1;
}

size_t xnn_pqs8_qc8w_gemm_minmax_ukernel_1x32c4__sme_get_nr(void) {
  return 2 * svcntsw();
}

#if defined(__APPLE__)
#define PREFETCH_W_MATRIX
#endif

__arm_locally_streaming __arm_new("za")
static XNN_PQS8_NOINLINE void xnn_pqs8_qc8w_gemm_1x32c4_sme_impl(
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

  const svfloat32_t vmagic_bias = svdup_n_f32(12582912.0f);
  const svint32_t vmagic_min = svdup_n_s32(INT32_C(0x4B400000) + (output_min - output_zero_point));
  const svint32_t vmagic_max = svdup_n_s32(INT32_C(0x4B400000) + (output_max - output_zero_point));
  const svint16_t vzp_s16 = svdup_n_s16((int16_t) output_zero_point);

  const size_t vl = svcntw();
  const size_t nr = 2 * vl;
  const svbool_t pg_8_all = svptrue_b8();
  const svbool_t pg_16_all = svptrue_b16();
  const svbool_t pg_32_all = svptrue_b32();
  const svuint8_t vrow_idx = svlsr_n_u8_x(pg_8_all, svindex_u8(0, 1), 2);
  const svbool_t pg_row_0 = svcmpeq_n_u8(pg_8_all, vrow_idx, 0);
  const svbool_t pg_row_1 = svcmpeq_n_u8(pg_8_all, vrow_idx, 1);
  const svbool_t pg_row_2 = svcmpeq_n_u8(pg_8_all, vrow_idx, 2);
  const svbool_t pg_row_3 = svcmpeq_n_u8(pg_8_all, vrow_idx, 3);

  const size_t k_block4 = (kc + 3) / 4;
  const size_t k_unroll4 = kc / 16;
  const size_t k_remainder = k_block4 - k_unroll4 * 4;
  const size_t k_tail = kc - k_unroll4 * 16;

  const size_t w_block_size = 4 * nr + k_block4 * 4 * nr + 4 * nr;

  int8_t* c_inc = (int8_t*) dst;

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
    svfloat32_t vscale_0;
    svfloat32_t vscale_1;
    svfloat32_t vscale_2;
    svfloat32_t vscale_3;
    svint32_t vacc_0;
    svint32_t vacc_1;
    svint32_t vacc_2;
    svint32_t vacc_3;

    if (nc <= vl) {
      svwrite_hor_za32_s32_m(0, 0, pg_32_all, svld1_s32(pg_32_all, (const int32_t*) (const void*) w0));
      w0 += 4 * nr;

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t k_iter = 0; k_iter < k_unroll4; ++k_iter) {
        const svint8_t va = svld1rq_s8(pg_8_all, a_inc); a_inc += 16;
        const svint8_t vb0 = svld1_vnum_s8(pg_8_all, w0, 0);
        const svint8_t vb1 = svld1_vnum_s8(pg_8_all, w0, 2);
        const svint8_t vb2 = svld1_vnum_s8(pg_8_all, w0, 4);
        const svint8_t vb3 = svld1_vnum_s8(pg_8_all, w0, 6);
        w0 += 16 * nr;
        svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va, vb0);
        svmopa_za32_s8_m(1, pg_8_all, pg_8_all, va, vb1);
        svmopa_za32_s8_m(2, pg_8_all, pg_8_all, va, vb2);
        svmopa_za32_s8_m(3, pg_8_all, pg_8_all, va, vb3);
      }

      if (k_remainder != 0) {
        const svint8_t va = svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc);
        svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
        w0 += 4 * nr;
        if (k_remainder > 1) {
          svmopa_za32_s8_m(1, pg_8_all, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          w0 += 4 * nr;
        }
        if (k_remainder > 2) {
          svmopa_za32_s8_m(2, pg_8_all, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          w0 += 4 * nr;
        }
        if (k_remainder > 3) {
          svmopa_za32_s8_m(3, pg_8_all, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          w0 += 4 * nr;
        }
      }

      const svfloat32_t vscale = svld1_f32(pg_32_all, (const float*) (const void*) w0);
      const svint32_t vacc = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 0),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 1)),
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, 2),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, 3)));
      const svfloat32_t vf = svmul_f32_x(pg_32_all, svcvt_f32_s32_x(pg_32_all, vacc), vscale);
      const svint32_t vc = svclamp_s32(svreinterpret_s32_f32(svadd_f32_x(pg_32_all, vf, vmagic_bias)), vmagic_min, vmagic_max);
      const svint16_t vh = svadd_s16_x(pg_16_all, svreinterpret_s16_s32(vc), vzp_s16);
      svst1b_s32(svwhilelt_b32_u64(0, nc), c_inc, svreinterpret_s32_s16(vh));
      return;
    }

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

      svwrite_hor_za32_s32_m(0, 0, pg_32_all, svld1_vnum_s32(pg_32_all, (const int32_t*) (const void*) w0, 0));
      svwrite_hor_za32_s32_m(1, 0, pg_32_all, svld1_vnum_s32(pg_32_all, (const int32_t*) (const void*) w0, 1));
      svwrite_hor_za32_s32_m(2, 0, pg_32_all, svld1_vnum_s32(pg_32_all, (const int32_t*) (const void*) w1, 0));
      svwrite_hor_za32_s32_m(3, 0, pg_32_all, svld1_vnum_s32(pg_32_all, (const int32_t*) (const void*) w1, 1));
      w0 += 4 * nr;
      w1 += 4 * nr;

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t k_iter = 0; k_iter < k_unroll4; ++k_iter) {
        const svint8_t va = svld1rq_s8(pg_8_all, a_inc); a_inc += 16;

        const svint8_t vb0_0_0 = svld1_vnum_s8(pg_8_all, w0, 0);
        const svint8_t vb0_0_1 = svld1_vnum_s8(pg_8_all, w0, 1);
        const svint8_t vb1_0_0 = svld1_vnum_s8(pg_8_all, w1, 0);
        const svint8_t vb1_0_1 = svld1_vnum_s8(pg_8_all, w1, 1);
        const svint8_t vb0_1_0 = svld1_vnum_s8(pg_8_all, w0, 2);
        const svint8_t vb0_1_1 = svld1_vnum_s8(pg_8_all, w0, 3);
        const svint8_t vb1_1_0 = svld1_vnum_s8(pg_8_all, w1, 2);
        const svint8_t vb1_1_1 = svld1_vnum_s8(pg_8_all, w1, 3);
        const svint8_t vb0_2_0 = svld1_vnum_s8(pg_8_all, w0, 4);
        const svint8_t vb0_2_1 = svld1_vnum_s8(pg_8_all, w0, 5);
        const svint8_t vb1_2_0 = svld1_vnum_s8(pg_8_all, w1, 4);
        const svint8_t vb1_2_1 = svld1_vnum_s8(pg_8_all, w1, 5);
        const svint8_t vb0_3_0 = svld1_vnum_s8(pg_8_all, w0, 6);
        const svint8_t vb0_3_1 = svld1_vnum_s8(pg_8_all, w0, 7);
        const svint8_t vb1_3_0 = svld1_vnum_s8(pg_8_all, w1, 6);
        const svint8_t vb1_3_1 = svld1_vnum_s8(pg_8_all, w1, 7);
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

        svmopa_za32_s8_m(0, pg_row_0, pg_8_all, va, vb0_0_0);
        svmopa_za32_s8_m(1, pg_row_0, pg_8_all, va, vb0_0_1);
        svmopa_za32_s8_m(2, pg_row_0, pg_8_all, va, vb1_0_0);
        svmopa_za32_s8_m(3, pg_row_0, pg_8_all, va, vb1_0_1);
        svmopa_za32_s8_m(0, pg_row_1, pg_8_all, va, vb0_1_0);
        svmopa_za32_s8_m(1, pg_row_1, pg_8_all, va, vb0_1_1);
        svmopa_za32_s8_m(2, pg_row_1, pg_8_all, va, vb1_1_0);
        svmopa_za32_s8_m(3, pg_row_1, pg_8_all, va, vb1_1_1);
        svmopa_za32_s8_m(0, pg_row_2, pg_8_all, va, vb0_2_0);
        svmopa_za32_s8_m(1, pg_row_2, pg_8_all, va, vb0_2_1);
        svmopa_za32_s8_m(2, pg_row_2, pg_8_all, va, vb1_2_0);
        svmopa_za32_s8_m(3, pg_row_2, pg_8_all, va, vb1_2_1);
        svmopa_za32_s8_m(0, pg_row_3, pg_8_all, va, vb0_3_0);
        svmopa_za32_s8_m(1, pg_row_3, pg_8_all, va, vb0_3_1);
        svmopa_za32_s8_m(2, pg_row_3, pg_8_all, va, vb1_3_0);
        svmopa_za32_s8_m(3, pg_row_3, pg_8_all, va, vb1_3_1);
      }

      if (k_remainder != 0) {
        const svint8_t va = svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc);

        svmopa_za32_s8_m(0, pg_row_0, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
        svmopa_za32_s8_m(1, pg_row_0, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 1));
        svmopa_za32_s8_m(2, pg_row_0, pg_8_all, va, svld1_vnum_s8(pg_8_all, w1, 0));
        svmopa_za32_s8_m(3, pg_row_0, pg_8_all, va, svld1_vnum_s8(pg_8_all, w1, 1));
        w0 += 4 * nr;
        w1 += 4 * nr;
        if (k_remainder > 1) {
          svmopa_za32_s8_m(0, pg_row_1, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          svmopa_za32_s8_m(1, pg_row_1, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 1));
          svmopa_za32_s8_m(2, pg_row_1, pg_8_all, va, svld1_vnum_s8(pg_8_all, w1, 0));
          svmopa_za32_s8_m(3, pg_row_1, pg_8_all, va, svld1_vnum_s8(pg_8_all, w1, 1));
          w0 += 4 * nr;
          w1 += 4 * nr;
        }
        if (k_remainder > 2) {
          svmopa_za32_s8_m(0, pg_row_2, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          svmopa_za32_s8_m(1, pg_row_2, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 1));
          svmopa_za32_s8_m(2, pg_row_2, pg_8_all, va, svld1_vnum_s8(pg_8_all, w1, 0));
          svmopa_za32_s8_m(3, pg_row_2, pg_8_all, va, svld1_vnum_s8(pg_8_all, w1, 1));
          w0 += 4 * nr;
          w1 += 4 * nr;
        }
        if (k_remainder > 3) {
          svmopa_za32_s8_m(0, pg_row_3, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          svmopa_za32_s8_m(1, pg_row_3, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 1));
          svmopa_za32_s8_m(2, pg_row_3, pg_8_all, va, svld1_vnum_s8(pg_8_all, w1, 0));
          svmopa_za32_s8_m(3, pg_row_3, pg_8_all, va, svld1_vnum_s8(pg_8_all, w1, 1));
          w0 += 4 * nr;
          w1 += 4 * nr;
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
      vscale_0 = svld1_vnum_f32(pg_32_all, (const float*) (const void*) w0, 0);
      vscale_1 = svld1_vnum_f32(pg_32_all, (const float*) (const void*) w0, 1);
      vscale_2 = svld1_vnum_f32(pg_32_all, (const float*) (const void*) w1, 0);
      vscale_3 = svld1_vnum_f32(pg_32_all, (const float*) (const void*) w1, 1);
      w = w1 + 4 * nr;

      vacc_0 = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 0),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 1)),
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 2),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 3)));
      vacc_1 = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 0),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 1)),
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 2),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 3)));
      vacc_2 = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, 0),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, 1)),
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, 2),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, 3)));
      vacc_3 = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, 0),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, 1)),
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, 2),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, 3)));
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

      svwrite_hor_za32_s32_m(0, 0, pg_32_all, svld1_vnum_s32(pg_32_all, (const int32_t*) (const void*) w0, 0));
      svwrite_hor_za32_s32_m(1, 0, pg_32_all, svld1_vnum_s32(pg_32_all, (const int32_t*) (const void*) w0, 1));
      w0 += 4 * nr;

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t k_iter = 0; k_iter < k_unroll4; ++k_iter) {
        const svint8_t va = svld1rq_s8(pg_8_all, a_inc); a_inc += 16;

        const svint8_t vb0_0_0 = svld1_vnum_s8(pg_8_all, w0, 0);
        const svint8_t vb0_0_1 = svld1_vnum_s8(pg_8_all, w0, 1);
        const svint8_t vb0_1_0 = svld1_vnum_s8(pg_8_all, w0, 2);
        const svint8_t vb0_1_1 = svld1_vnum_s8(pg_8_all, w0, 3);
        const svint8_t vb0_2_0 = svld1_vnum_s8(pg_8_all, w0, 4);
        const svint8_t vb0_2_1 = svld1_vnum_s8(pg_8_all, w0, 5);
        const svint8_t vb0_3_0 = svld1_vnum_s8(pg_8_all, w0, 6);
        const svint8_t vb0_3_1 = svld1_vnum_s8(pg_8_all, w0, 7);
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

        svmopa_za32_s8_m(0, pg_row_0, pg_8_all, va, vb0_0_0);
        svmopa_za32_s8_m(1, pg_row_0, pg_8_all, va, vb0_0_1);
        svmopa_za32_s8_m(2, pg_row_1, pg_8_all, va, vb0_1_0);
        svmopa_za32_s8_m(3, pg_row_1, pg_8_all, va, vb0_1_1);
        svmopa_za32_s8_m(0, pg_row_2, pg_8_all, va, vb0_2_0);
        svmopa_za32_s8_m(1, pg_row_2, pg_8_all, va, vb0_2_1);
        svmopa_za32_s8_m(2, pg_row_3, pg_8_all, va, vb0_3_0);
        svmopa_za32_s8_m(3, pg_row_3, pg_8_all, va, vb0_3_1);
      }

      if (k_remainder != 0) {
        const svint8_t va = svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc);

        svmopa_za32_s8_m(0, pg_row_0, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
        svmopa_za32_s8_m(1, pg_row_0, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 1));
        w0 += 4 * nr;
        if (k_remainder > 1) {
          svmopa_za32_s8_m(2, pg_row_1, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          svmopa_za32_s8_m(3, pg_row_1, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 1));
          w0 += 4 * nr;
        }
        if (k_remainder > 2) {
          svmopa_za32_s8_m(0, pg_row_2, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          svmopa_za32_s8_m(1, pg_row_2, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 1));
          w0 += 4 * nr;
        }
        if (k_remainder > 3) {
          svmopa_za32_s8_m(2, pg_row_3, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 0));
          svmopa_za32_s8_m(3, pg_row_3, pg_8_all, va, svld1_vnum_s8(pg_8_all, w0, 1));
          w0 += 4 * nr;
        }
      }

#ifdef PREFETCH_W_MATRIX
      for (; prfm_pos_0 < prfm_end_0; prfm_pos_0 += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
      }
#endif
      vscale_0 = svld1_vnum_f32(pg_32_all, (const float*) (const void*) w0, 0);
      vscale_1 = svld1_vnum_f32(pg_32_all, (const float*) (const void*) w0, 1);
      vscale_2 = vscale_0;
      vscale_3 = vscale_1;
      w = w0 + 4 * nr;

      vacc_0 = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 0),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, 1)),
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 2),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, 3)));
      vacc_1 = svadd_s32_x(pg_32_all,
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 0),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, 1)),
          svadd_s32_x(pg_32_all,
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 2),
              svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, 3)));
      vacc_2 = vacc_0;
      vacc_3 = vacc_1;
    }

    const svfloat32_t vf_0 = svmul_f32_x(pg_32_all, svcvt_f32_s32_x(pg_32_all, vacc_0), vscale_0);
    const svfloat32_t vf_1 = svmul_f32_x(pg_32_all, svcvt_f32_s32_x(pg_32_all, vacc_1), vscale_1);
    const svfloat32_t vf_2 = svmul_f32_x(pg_32_all, svcvt_f32_s32_x(pg_32_all, vacc_2), vscale_2);
    const svfloat32_t vf_3 = svmul_f32_x(pg_32_all, svcvt_f32_s32_x(pg_32_all, vacc_3), vscale_3);
    const svint32_t vc_0 = svclamp_s32(svreinterpret_s32_f32(svadd_f32_x(pg_32_all, vf_0, vmagic_bias)), vmagic_min, vmagic_max);
    const svint32_t vc_1 = svclamp_s32(svreinterpret_s32_f32(svadd_f32_x(pg_32_all, vf_1, vmagic_bias)), vmagic_min, vmagic_max);
    const svint32_t vc_2 = svclamp_s32(svreinterpret_s32_f32(svadd_f32_x(pg_32_all, vf_2, vmagic_bias)), vmagic_min, vmagic_max);
    const svint32_t vc_3 = svclamp_s32(svreinterpret_s32_f32(svadd_f32_x(pg_32_all, vf_3, vmagic_bias)), vmagic_min, vmagic_max);
    const svint16_t vh_01 = svadd_s16_x(pg_16_all, svuzp1_s16(svreinterpret_s16_s32(vc_0), svreinterpret_s16_s32(vc_1)), vzp_s16);
    const svint16_t vh_23 = svadd_s16_x(pg_16_all, svuzp1_s16(svreinterpret_s16_s32(vc_2), svreinterpret_s16_s32(vc_3)), vzp_s16);
    const svint8_t vout = svuzp1_s8(svreinterpret_s8_s16(vh_01), svreinterpret_s8_s16(vh_23));

    svst1_s8(svwhilelt_b8_u64(0, nc), c_inc, vout);

    if (nc > 2 * nr) {
      c_inc += 2 * nr;
      nc -= 2 * nr;
    } else {
      nc = 0;
    }
  } while (nc != 0);
}

#undef PREFETCH_W_MATRIX

void xnn_pqs8_qc8w_gemm_minmax_ukernel_1x32c4__sme(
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
  if (2 * svcntsw() == 32 && kc != 0) {
    const size_t k_block4 = (kc - 1) / 4 + 1;
    const size_t w_block_size = 256 + k_block4 * 128;
    const size_t num_blocks = (nc - 1) / 32 + 1;
    // Avoid smstart/smstop on tiny shapes (<= 8 KiB) and use non-streaming
    // AdvSIMD dotprod on DRAM-bound shapes (> 20 MiB).
    if (k_block4 > (20 * 1024 * 1024 - 256) / 128 ||
        num_blocks > (20 * 1024 * 1024) / w_block_size || kc <= 8192 / nc) {
      assert(mr == 1);
      assert(dst_stride_col == sizeof(int8_t));
      xnn_pqs8_qc8w_gemm_1x32c4_neon_dot(nc, kc, (const int8_t*)lhs_packed, w,
                                         (int8_t*)dst, minmax_params);
      return;
    }
  }
#endif
  xnn_pqs8_qc8w_gemm_1x32c4_sme_impl(mr, nc, kc, lhs_packed, w, dst,
                                     dst_stride_row, dst_stride_col,
                                     minmax_params);
}

#undef XNN_PQS8_NOINLINE

#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
