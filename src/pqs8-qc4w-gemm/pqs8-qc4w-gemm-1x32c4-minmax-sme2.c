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

#if defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__)
#if !defined(__ARM_FEATURE_DOTPROD) && (defined(__GNUC__) || defined(__clang__))
#define XNN_TARGET_DOTPROD __attribute__((target("+dotprod")))
#else
#define XNN_TARGET_DOTPROD
#endif

static XNN_TARGET_DOTPROD XNN_INLINE void xnn_pqs8_qc4w_sme2_neon_store32(
    int32x4_t vacc0, int32x4_t vacc1, int32x4_t vacc2, int32x4_t vacc3,
    int32x4_t vacc4, int32x4_t vacc5, int32x4_t vacc6, int32x4_t vacc7,
    const int32_t* bias_ptr, const float* scale_ptr, int32x4_t vzp,
    int8x16_t vmin, int8x16_t vmax, int8_t* dst, size_t nc_rem) {
  vacc0 = vaddq_s32(vshrq_n_s32(vacc0, 4), vld1q_s32(bias_ptr + 0));
  vacc1 = vaddq_s32(vshrq_n_s32(vacc1, 4), vld1q_s32(bias_ptr + 4));
  vacc2 = vaddq_s32(vshrq_n_s32(vacc2, 4), vld1q_s32(bias_ptr + 8));
  vacc3 = vaddq_s32(vshrq_n_s32(vacc3, 4), vld1q_s32(bias_ptr + 12));
  vacc4 = vaddq_s32(vshrq_n_s32(vacc4, 4), vld1q_s32(bias_ptr + 16));
  vacc5 = vaddq_s32(vshrq_n_s32(vacc5, 4), vld1q_s32(bias_ptr + 20));
  vacc6 = vaddq_s32(vshrq_n_s32(vacc6, 4), vld1q_s32(bias_ptr + 24));
  vacc7 = vaddq_s32(vshrq_n_s32(vacc7, 4), vld1q_s32(bias_ptr + 28));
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
xnn_pqs8_qc4w_gemm_1x32c4_sme2_neon_dot(
    size_t nc, size_t kc, const int8_t* lhs_row, const void* w, int8_t* c_inc,
    const union xnn_qs8_qc8w_conv_minmax_params* minmax_params) {
  const size_t k_rounded_32 = ((kc + 31) / 32) * 32;
  const size_t k_block4_rounded = k_rounded_32 / 4;
  const size_t scale_off = 128 + k_block4_rounded * 64;
  const size_t w_block_size = scale_off + 128;
  // The zero-padded tail of the LHS row is the same for every N block. Build
  // it once, before the other constants, so the loops below have no call.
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
  const int8x16_t vmask_f0 = vdupq_n_s8((int8_t)0xF0);
  const uint8_t* w_cur = (const uint8_t*)w;

#define XNN_QC4W_UNPACK_DOT(VACC_E, VACC_O, W_PTR, LANE)                  \
  do {                                                                    \
    const int8x16_t vw = vld1q_s8(W_PTR);                                 \
    const int8x16_t vlo = vshlq_n_s8(vw, 4);                              \
    const int8x16_t vhi = vandq_s8(vw, vmask_f0);                         \
    VACC_E = vdotq_laneq_s32(VACC_E, vzip1q_s8(vlo, vhi), va, LANE);      \
    VACC_O = vdotq_laneq_s32(VACC_O, vzip2q_s8(vlo, vhi), va, LANE);      \
  } while (0)
#define XNN_QC4W_STEP_2P(LANE)                       \
  XNN_QC4W_UNPACK_DOT(vacc0, vacc1, w0 + 0, LANE);   \
  XNN_QC4W_UNPACK_DOT(vacc2, vacc3, w0 + 16, LANE);  \
  XNN_QC4W_UNPACK_DOT(vacc4, vacc5, w0 + 32, LANE);  \
  XNN_QC4W_UNPACK_DOT(vacc6, vacc7, w0 + 48, LANE);  \
  XNN_QC4W_UNPACK_DOT(vacc8, vacc9, w1 + 0, LANE);   \
  XNN_QC4W_UNPACK_DOT(vacc10, vacc11, w1 + 16, LANE);\
  XNN_QC4W_UNPACK_DOT(vacc12, vacc13, w1 + 32, LANE);\
  XNN_QC4W_UNPACK_DOT(vacc14, vacc15, w1 + 48, LANE);\
  w0 += 64;                                          \
  w1 += 64;

  while (nc > 32) {
    const uint8_t* p0 = w_cur;
    const uint8_t* p1 = p0 + w_block_size;
    w_cur = p1 + w_block_size;
    int32x4_t vacc0 = vdupq_n_s32(0);
    int32x4_t vacc1 = vdupq_n_s32(0);
    int32x4_t vacc2 = vdupq_n_s32(0);
    int32x4_t vacc3 = vdupq_n_s32(0);
    int32x4_t vacc4 = vdupq_n_s32(0);
    int32x4_t vacc5 = vdupq_n_s32(0);
    int32x4_t vacc6 = vdupq_n_s32(0);
    int32x4_t vacc7 = vdupq_n_s32(0);
    int32x4_t vacc8 = vdupq_n_s32(0);
    int32x4_t vacc9 = vdupq_n_s32(0);
    int32x4_t vacc10 = vdupq_n_s32(0);
    int32x4_t vacc11 = vdupq_n_s32(0);
    int32x4_t vacc12 = vdupq_n_s32(0);
    int32x4_t vacc13 = vdupq_n_s32(0);
    int32x4_t vacc14 = vdupq_n_s32(0);
    int32x4_t vacc15 = vdupq_n_s32(0);
    const int8_t* w0 = (const int8_t*)(p0 + 128);
    const int8_t* w1 = (const int8_t*)(p1 + 128);
    size_t k = 0;

    for (; k + 16 <= kc; k += 16) {
      const int8x16_t va = vld1q_s8(lhs_row + k);
      XNN_QC4W_STEP_2P(0)
      XNN_QC4W_STEP_2P(1)
      XNN_QC4W_STEP_2P(2)
      XNN_QC4W_STEP_2P(3)
    }
    if (k < kc) {
      const int8x16_t va = va_tail;
      XNN_QC4W_STEP_2P(0)
      if (rem4 > 1) { XNN_QC4W_STEP_2P(1) }
      if (rem4 > 2) { XNN_QC4W_STEP_2P(2) }
      if (rem4 > 3) { XNN_QC4W_STEP_2P(3) }
    }

    xnn_pqs8_qc4w_sme2_neon_store32(
        vacc0, vacc1, vacc2, vacc3, vacc4, vacc5, vacc6, vacc7,
        (const int32_t*)(const void*)p0,
        (const float*)(const void*)(p0 + scale_off), vzp, vmin, vmax, c_inc,
        32);
    xnn_pqs8_qc4w_sme2_neon_store32(
        vacc8, vacc9, vacc10, vacc11, vacc12, vacc13, vacc14, vacc15,
        (const int32_t*)(const void*)p1,
        (const float*)(const void*)(p1 + scale_off), vzp, vmin, vmax,
        c_inc + 32, nc - 32);
    if (nc > 64) {
      c_inc += 64;
      nc -= 64;
    } else {
      return;
    }
  }
#undef XNN_QC4W_STEP_2P

#define XNN_QC4W_STEP_1P(LANE)                      \
  XNN_QC4W_UNPACK_DOT(vacc0, vacc1, w0 + 0, LANE);  \
  XNN_QC4W_UNPACK_DOT(vacc2, vacc3, w0 + 16, LANE); \
  XNN_QC4W_UNPACK_DOT(vacc4, vacc5, w0 + 32, LANE); \
  XNN_QC4W_UNPACK_DOT(vacc6, vacc7, w0 + 48, LANE); \
  w0 += 64;

  if (nc > 0) {
    const uint8_t* p0 = w_cur;
    int32x4_t vacc0 = vdupq_n_s32(0);
    int32x4_t vacc1 = vdupq_n_s32(0);
    int32x4_t vacc2 = vdupq_n_s32(0);
    int32x4_t vacc3 = vdupq_n_s32(0);
    int32x4_t vacc4 = vdupq_n_s32(0);
    int32x4_t vacc5 = vdupq_n_s32(0);
    int32x4_t vacc6 = vdupq_n_s32(0);
    int32x4_t vacc7 = vdupq_n_s32(0);
    const int8_t* w0 = (const int8_t*)(p0 + 128);
    size_t k = 0;

    for (; k + 16 <= kc; k += 16) {
      const int8x16_t va = vld1q_s8(lhs_row + k);
      XNN_QC4W_STEP_1P(0)
      XNN_QC4W_STEP_1P(1)
      XNN_QC4W_STEP_1P(2)
      XNN_QC4W_STEP_1P(3)
    }
    if (k < kc) {
      const int8x16_t va = va_tail;
      XNN_QC4W_STEP_1P(0)
      if (rem4 > 1) { XNN_QC4W_STEP_1P(1) }
      if (rem4 > 2) { XNN_QC4W_STEP_1P(2) }
      if (rem4 > 3) { XNN_QC4W_STEP_1P(3) }
    }

    xnn_pqs8_qc4w_sme2_neon_store32(
        vacc0, vacc1, vacc2, vacc3, vacc4, vacc5, vacc6, vacc7,
        (const int32_t*)(const void*)p0,
        (const float*)(const void*)(p0 + scale_off), vzp, vmin, vmax, c_inc,
        nc);
  }
#undef XNN_QC4W_STEP_1P
#undef XNN_QC4W_UNPACK_DOT
}
#undef XNN_TARGET_DOTPROD
#endif

size_t xnn_pqs8_qc4w_gemm_minmax_fp32_ukernel_1x32c4__sme2_get_mr(void) {
  return 1;
}

size_t xnn_pqs8_qc4w_gemm_minmax_fp32_ukernel_1x32c4__sme2_get_nr(void) {
  return 2 * svcntsw();
}

#if defined(__APPLE__)
#define PREFETCH_W_MATRIX
#endif

__arm_locally_streaming __arm_new("za", "zt0")
static XNN_PQS8_NOINLINE void xnn_pqs8_qc4w_gemm_1x32c4_sme2_impl(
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

  static const int8_t lut[64] = {
      0,  0, 0, 0, 1,  0, 0, 0, 2,  0, 0,  0, 3,  0, 0,  0,
      4,  0, 0, 0, 5,  0, 0, 0, 6,  0, 0,  0, 7,  0, 0,  0,
      -8, 0, 0, 0, -7, 0, 0, 0, -6, 0, 0,  0, -5, 0, 0,  0,
      -4, 0, 0, 0, -3, 0, 0, 0, -2, 0, 0,  0, -1, 0, 0,  0};
  svldr_zt(0, &lut[0]);

  const int32_t output_zero_point = minmax_params->fp32_scalar.output_zero_point;
  const int32_t output_min = minmax_params->fp32_scalar.output_min;
  const int32_t output_max = minmax_params->fp32_scalar.output_max;

  const svint32_t voutput_zp_vec = svdup_n_s32(output_zero_point);
  const svint8_t voutput_min_vec = svdup_n_s8((int8_t) output_min);
  const svint8_t voutput_max_vec = svdup_n_s8((int8_t) output_max);

  const svbool_t pg_8_all = svptrue_b8();
  const svbool_t pg_32_all = svptrue_b32();
  const svcount_t pcnt_8_all = svptrue_c8();
  const svcount_t pcnt_32_all = svptrue_c32();
  const size_t nr = 2 * svcntw();

  const size_t k_rounded_32 = ((kc + 31) / 32) * 32;
  const size_t k_block4_rounded = k_rounded_32 / 4;
  const size_t k_iters = k_rounded_32 / 16;
  const size_t k_full = kc / 16;
  const size_t k_tail = kc & 15;
  const size_t k_active_iters = (kc + 15) / 16;
  const size_t k_pad_bytes = (k_iters - k_active_iters) * 8 * nr;
  const uint32_t o1 = (k_active_iters <= 16) ? 0 : 1;
#if defined(__APPLE__)
  const uint32_t o3 = (k_active_iters <= 16) ? 2 : 3;
#endif

  const size_t w_block_size = 4 * nr + k_block4_rounded * 2 * nr + 4 * nr;

  int8_t* c_inc = (int8_t*) dst;

#ifdef PREFETCH_W_MATRIX
  const int8_t* w_base = (const int8_t*) w;
  const size_t nc_rup_nr = ((nc + nr - 1) / nr) * nr;
  const size_t total_w_size = (nc_rup_nr / nr) * w_block_size;
  const size_t prfm_dist_size = 16 * 8 * nr;
  const size_t upfront_prefetch_w_block = (prfm_dist_size < w_block_size) ? prfm_dist_size : w_block_size;
  const bool need_prfm = total_w_size > prfm_min_w_size;
#endif

  if (nc <= svcntw()) {
    svzero_za();

    const int8_t* a_inc = (const int8_t*) lhs_packed;
    const int8_t* w0 = (const int8_t*) w;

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

    const svint32_t vbias = svld1_s32(pg_32_all, (const int32_t*) (const void*) w0); w0 += 4 * nr;
    const svfloat32_t vscale = svld1_f32(pg_32_all, (const float*) (const void*) (w0 + k_block4_rounded * 2 * nr));

    uint32_t so = 0;
    XNN_PRAGMA_CLANG("clang loop unroll(disable)")
    for (size_t k_iter = 0; k_iter < k_full; ++k_iter) {
      const svint32_t va = svreinterpret_s32_s8(svld1rq_s8(pg_8_all, a_inc)); a_inc += 16;

      svint8x4_t vb0_x4 = svld1_s8_x4(pcnt_8_all, w0); w0 += 8 * nr;

#ifdef PREFETCH_W_MATRIX
      if (prfm_acc_0 < prfm_end_0) {
        prfm_acc_0 += 8 * nr;
        if (prfm_acc_0 > prfm_end_0) {
          prfm_acc_0 = prfm_end_0;
        }
        for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
          __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
        }
      }
#endif

      svint8_t vb_0 = svluti4_lane_zt_s8(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 0)), 0);
      svint8_t vb_1 = svluti4_lane_zt_s8(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 1)), 0);
      svint8_t vb_2 = svluti4_lane_zt_s8(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 2)), 0);
      svint8_t vb_3 = svluti4_lane_zt_s8(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 3)), 0);

      svint8x2_t va_01 = svcreate2_s8(svreinterpret_s8_s32(svdup_lane_s32(va, 0)), svreinterpret_s8_s32(svdup_lane_s32(va, 1)));
      svint8x2_t va_23 = svcreate2_s8(svreinterpret_s8_s32(svdup_lane_s32(va, 2)), svreinterpret_s8_s32(svdup_lane_s32(va, 3)));

      svdot_za32_s8_vg1x2(so, svcreate2_s8(vb_0, vb_1), va_01);
      svdot_za32_s8_vg1x2(so + 1, svcreate2_s8(vb_2, vb_3), va_23);
      so ^= 2;
    }

    if (k_tail != 0) {
      const svint32_t va = svreinterpret_s32_s8(svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc));

      svint8x4_t vb0_x4 = svld1_s8_x4(pcnt_8_all, w0); w0 += 8 * nr;

#ifdef PREFETCH_W_MATRIX
      if (prfm_acc_0 < prfm_end_0) {
        prfm_acc_0 += 8 * nr;
        if (prfm_acc_0 > prfm_end_0) {
          prfm_acc_0 = prfm_end_0;
        }
        for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
          __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
        }
      }
#endif

      svint8_t vb_0 = svluti4_lane_zt_s8(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 0)), 0);
      svint8_t vb_1 = svluti4_lane_zt_s8(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 1)), 0);
      svint8_t vb_2 = svluti4_lane_zt_s8(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 2)), 0);
      svint8_t vb_3 = svluti4_lane_zt_s8(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 3)), 0);

      svint8x2_t va_01 = svcreate2_s8(svreinterpret_s8_s32(svdup_lane_s32(va, 0)), svreinterpret_s8_s32(svdup_lane_s32(va, 1)));
      svint8x2_t va_23 = svcreate2_s8(svreinterpret_s8_s32(svdup_lane_s32(va, 2)), svreinterpret_s8_s32(svdup_lane_s32(va, 3)));

      svdot_za32_s8_vg1x2(so, svcreate2_s8(vb_0, vb_1), va_01);
      svdot_za32_s8_vg1x2(so + 1, svcreate2_s8(vb_2, vb_3), va_23);
    }

#ifdef PREFETCH_W_MATRIX
    for (; prfm_pos_0 < prfm_end_0; prfm_pos_0 += prfm_line_size) {
      __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
    }
#endif

    svint32x2_t vacc0_x2 = svread_za32_s32_vg1x2(0);
    svint32x2_t vacc1_x2 = svread_za32_s32_vg1x2(1);
    svint32x2_t vacc2_x2 = svread_za32_s32_vg1x2(2);
    svint32x2_t vacc3_x2 = svread_za32_s32_vg1x2(3);
    svint32_t vacc = svadd_s32_x(pg_32_all,
        svadd_s32_x(pg_32_all, svadd_s32_x(pg_32_all, svget2_s32(vacc0_x2, 0), svget2_s32(vacc0_x2, 1)),
                    svadd_s32_x(pg_32_all, svget2_s32(vacc1_x2, 0), svget2_s32(vacc1_x2, 1))),
        svadd_s32_x(pg_32_all, svadd_s32_x(pg_32_all, svget2_s32(vacc2_x2, 0), svget2_s32(vacc2_x2, 1)),
                    svadd_s32_x(pg_32_all, svget2_s32(vacc3_x2, 0), svget2_s32(vacc3_x2, 1))));
    vacc = svadd_s32_x(pg_32_all, vacc, vbias);

    svfloat32_t vscaled = svmul_f32_x(pg_32_all, svcvt_f32_s32_x(pg_32_all, vacc), vscale);
    svint32_t vquant = svqadd_s32(svcvt_s32_f32_x(pg_32_all, svrintn_f32_x(pg_32_all, vscaled)), voutput_zp_vec);

    svint8_t vout_8 = svqcvt_s8_s32_x4(svcreate4_s32(vquant, vquant, vquant, vquant));
    vout_8 = svmax_s8_x(pg_8_all, vout_8, voutput_min_vec);
    vout_8 = svmin_s8_x(pg_8_all, vout_8, voutput_max_vec);

    svst1_s8(svwhilelt_b8_u64(0, nc), c_inc, vout_8);
    return;
  }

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
#if defined(__APPLE__)
      svadd_za32_s32_vg1x2(0, vbias_0);
      svadd_za32_s32_vg1x2(2, vbias_1);
#else
      svadd_za32_s32_vg1x4(0, svcreate4_s32(svget2_s32(vbias_0, 0), svget2_s32(vbias_0, 1), svget2_s32(vbias_1, 0), svget2_s32(vbias_1, 1)));
#endif

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t k_iter = 0; k_iter < k_full; ++k_iter) {
        svint8_t va = svld1rq_s8(pg_8_all, a_inc); a_inc += 16;

        svint8x4_t vb0_x4 = svld1_s8_x4(pcnt_8_all, w0); w0 += 8 * nr;
        svint8x4_t vb1_x4 = svld1_s8_x4(pcnt_8_all, w1); w1 += 8 * nr;

#ifdef PREFETCH_W_MATRIX
        if (prfm_acc_0 < prfm_end_0) {
          prfm_acc_0 += 8 * nr;
          if (prfm_acc_0 > prfm_end_0) {
            prfm_acc_0 = prfm_end_0;
          }
          for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
          }
        }
        if (prfm_acc_1 < prfm_end_1) {
          prfm_acc_1 += 8 * nr;
          if (prfm_acc_1 > prfm_end_1) {
            prfm_acc_1 = prfm_end_1;
          }
          for (; prfm_pos_1 < prfm_acc_1; prfm_pos_1 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_1, 0, 2);
          }
        }
#endif

        svint8x2_t vb0_0 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 0)), 0);
        svint8x2_t vb1_0 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb1_x4, 0)), 0);
        svint8x2_t vb0_1 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 1)), 0);
        svint8x2_t vb1_1 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb1_x4, 1)), 0);
        svint8x2_t vb0_2 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 2)), 0);
        svint8x2_t vb1_2 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb1_x4, 2)), 0);
        svint8x2_t vb0_3 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 3)), 0);
        svint8x2_t vb1_3 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb1_x4, 3)), 0);

#if defined(__APPLE__)
        svdot_lane_za32_s8_vg1x2(0, vb0_0, va, 0);
        svdot_lane_za32_s8_vg1x2(2, vb1_0, va, 0);
        svdot_lane_za32_s8_vg1x2(o1, vb0_1, va, 1);
        svdot_lane_za32_s8_vg1x2(o3, vb1_1, va, 1);
        svdot_lane_za32_s8_vg1x2(0, vb0_2, va, 2);
        svdot_lane_za32_s8_vg1x2(2, vb1_2, va, 2);
        svdot_lane_za32_s8_vg1x2(o1, vb0_3, va, 3);
        svdot_lane_za32_s8_vg1x2(o3, vb1_3, va, 3);
#else
        svdot_lane_za32_s8_vg1x4(0, svcreate4_s8(svget2_s8(vb0_0, 0), svget2_s8(vb0_0, 1), svget2_s8(vb1_0, 0), svget2_s8(vb1_0, 1)), va, 0);
        svdot_lane_za32_s8_vg1x4(1, svcreate4_s8(svget2_s8(vb0_1, 0), svget2_s8(vb0_1, 1), svget2_s8(vb1_1, 0), svget2_s8(vb1_1, 1)), va, 1);
        svdot_lane_za32_s8_vg1x4(2, svcreate4_s8(svget2_s8(vb0_2, 0), svget2_s8(vb0_2, 1), svget2_s8(vb1_2, 0), svget2_s8(vb1_2, 1)), va, 2);
        svdot_lane_za32_s8_vg1x4(3, svcreate4_s8(svget2_s8(vb0_3, 0), svget2_s8(vb0_3, 1), svget2_s8(vb1_3, 0), svget2_s8(vb1_3, 1)), va, 3);
#endif
      }

      if (k_tail != 0) {
        svint8_t va = svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc);

        svint8x4_t vb0_x4 = svld1_s8_x4(pcnt_8_all, w0); w0 += 8 * nr;
        svint8x4_t vb1_x4 = svld1_s8_x4(pcnt_8_all, w1); w1 += 8 * nr;

#ifdef PREFETCH_W_MATRIX
        if (prfm_acc_0 < prfm_end_0) {
          prfm_acc_0 += 8 * nr;
          if (prfm_acc_0 > prfm_end_0) {
            prfm_acc_0 = prfm_end_0;
          }
          for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
          }
        }
        if (prfm_acc_1 < prfm_end_1) {
          prfm_acc_1 += 8 * nr;
          if (prfm_acc_1 > prfm_end_1) {
            prfm_acc_1 = prfm_end_1;
          }
          for (; prfm_pos_1 < prfm_acc_1; prfm_pos_1 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_1, 0, 2);
          }
        }
#endif

        svint8x2_t vb0_0 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 0)), 0);
        svint8x2_t vb1_0 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb1_x4, 0)), 0);
        svint8x2_t vb0_1 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 1)), 0);
        svint8x2_t vb1_1 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb1_x4, 1)), 0);
        svint8x2_t vb0_2 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 2)), 0);
        svint8x2_t vb1_2 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb1_x4, 2)), 0);
        svint8x2_t vb0_3 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 3)), 0);
        svint8x2_t vb1_3 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb1_x4, 3)), 0);

#if defined(__APPLE__)
        svdot_lane_za32_s8_vg1x2(0, vb0_0, va, 0);
        svdot_lane_za32_s8_vg1x2(2, vb1_0, va, 0);
        svdot_lane_za32_s8_vg1x2(o1, vb0_1, va, 1);
        svdot_lane_za32_s8_vg1x2(o3, vb1_1, va, 1);
        svdot_lane_za32_s8_vg1x2(0, vb0_2, va, 2);
        svdot_lane_za32_s8_vg1x2(2, vb1_2, va, 2);
        svdot_lane_za32_s8_vg1x2(o1, vb0_3, va, 3);
        svdot_lane_za32_s8_vg1x2(o3, vb1_3, va, 3);
#else
        svdot_lane_za32_s8_vg1x4(0, svcreate4_s8(svget2_s8(vb0_0, 0), svget2_s8(vb0_0, 1), svget2_s8(vb1_0, 0), svget2_s8(vb1_0, 1)), va, 0);
        svdot_lane_za32_s8_vg1x4(1, svcreate4_s8(svget2_s8(vb0_1, 0), svget2_s8(vb0_1, 1), svget2_s8(vb1_1, 0), svget2_s8(vb1_1, 1)), va, 1);
        svdot_lane_za32_s8_vg1x4(2, svcreate4_s8(svget2_s8(vb0_2, 0), svget2_s8(vb0_2, 1), svget2_s8(vb1_2, 0), svget2_s8(vb1_2, 1)), va, 2);
        svdot_lane_za32_s8_vg1x4(3, svcreate4_s8(svget2_s8(vb0_3, 0), svget2_s8(vb0_3, 1), svget2_s8(vb1_3, 0), svget2_s8(vb1_3, 1)), va, 3);
#endif
      }

      w0 += k_pad_bytes;
      w1 += k_pad_bytes;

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

#if defined(__APPLE__)
      svint32x2_t vacc0_x2 = svread_za32_s32_vg1x2(0);
      svint32x2_t vacc2_x2 = svread_za32_s32_vg1x2(2);
      vacc_x4 = svcreate4_s32(svget2_s32(vacc0_x2, 0), svget2_s32(vacc0_x2, 1), svget2_s32(vacc2_x2, 0), svget2_s32(vacc2_x2, 1));
      if (o1 != 0) {
        svint32x2_t vacc1_x2 = svread_za32_s32_vg1x2(1);
        svint32x2_t vacc3_x2 = svread_za32_s32_vg1x2(3);
        vacc_x4 = svcreate4_s32(
            svadd_s32_x(pg_32_all, svget2_s32(vacc0_x2, 0), svget2_s32(vacc1_x2, 0)),
            svadd_s32_x(pg_32_all, svget2_s32(vacc0_x2, 1), svget2_s32(vacc1_x2, 1)),
            svadd_s32_x(pg_32_all, svget2_s32(vacc2_x2, 0), svget2_s32(vacc3_x2, 0)),
            svadd_s32_x(pg_32_all, svget2_s32(vacc2_x2, 1), svget2_s32(vacc3_x2, 1)));
      }
#else
      const svint32x4_t vacc0_x4 = svread_za32_s32_vg1x4(0);
      const svint32x4_t vacc1_x4 = svread_za32_s32_vg1x4(1);
      const svint32x4_t vacc2_x4 = svread_za32_s32_vg1x4(2);
      const svint32x4_t vacc3_x4 = svread_za32_s32_vg1x4(3);
      vacc_x4 = svcreate4_s32(
          svadd_s32_x(pg_32_all, svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 0), svget4_s32(vacc2_x4, 0)),
                      svadd_s32_x(pg_32_all, svget4_s32(vacc1_x4, 0), svget4_s32(vacc3_x4, 0))),
          svadd_s32_x(pg_32_all, svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 1), svget4_s32(vacc2_x4, 1)),
                      svadd_s32_x(pg_32_all, svget4_s32(vacc1_x4, 1), svget4_s32(vacc3_x4, 1))),
          svadd_s32_x(pg_32_all, svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 2), svget4_s32(vacc2_x4, 2)),
                      svadd_s32_x(pg_32_all, svget4_s32(vacc1_x4, 2), svget4_s32(vacc3_x4, 2))),
          svadd_s32_x(pg_32_all, svadd_s32_x(pg_32_all, svget4_s32(vacc0_x4, 3), svget4_s32(vacc2_x4, 3)),
                      svadd_s32_x(pg_32_all, svget4_s32(vacc1_x4, 3), svget4_s32(vacc3_x4, 3))));
#endif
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
      for (size_t k_iter = 0; k_iter < k_full; ++k_iter) {
        svint8_t va = svld1rq_s8(pg_8_all, a_inc); a_inc += 16;

        svint8x4_t vb0_x4 = svld1_s8_x4(pcnt_8_all, w0); w0 += 8 * nr;

#ifdef PREFETCH_W_MATRIX
        if (prfm_acc_0 < prfm_end_0) {
          prfm_acc_0 += 8 * nr;
          if (prfm_acc_0 > prfm_end_0) {
            prfm_acc_0 = prfm_end_0;
          }
          for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
          }
        }
#endif

        svint8x2_t vb0_0 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 0)), 0);
        svint8x2_t vb0_1 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 1)), 0);
        svint8x2_t vb0_2 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 2)), 0);
        svint8x2_t vb0_3 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 3)), 0);

        svdot_lane_za32_s8_vg1x2(0, vb0_0, va, 0);
        svdot_lane_za32_s8_vg1x2(o1, vb0_1, va, 1);
        svdot_lane_za32_s8_vg1x2(0, vb0_2, va, 2);
        svdot_lane_za32_s8_vg1x2(o1, vb0_3, va, 3);
      }

      if (k_tail != 0) {
        svint8_t va = svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc);

        svint8x4_t vb0_x4 = svld1_s8_x4(pcnt_8_all, w0); w0 += 8 * nr;

#ifdef PREFETCH_W_MATRIX
        if (prfm_acc_0 < prfm_end_0) {
          prfm_acc_0 += 8 * nr;
          if (prfm_acc_0 > prfm_end_0) {
            prfm_acc_0 = prfm_end_0;
          }
          for (; prfm_pos_0 < prfm_acc_0; prfm_pos_0 += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
          }
        }
#endif

        svint8x2_t vb0_0 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 0)), 0);
        svint8x2_t vb0_1 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 1)), 0);
        svint8x2_t vb0_2 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 2)), 0);
        svint8x2_t vb0_3 = svluti4_lane_zt_s8_x2(0, svreinterpret_u8_s8(svget4_s8(vb0_x4, 3)), 0);

        svdot_lane_za32_s8_vg1x2(0, vb0_0, va, 0);
        svdot_lane_za32_s8_vg1x2(o1, vb0_1, va, 1);
        svdot_lane_za32_s8_vg1x2(0, vb0_2, va, 2);
        svdot_lane_za32_s8_vg1x2(o1, vb0_3, va, 3);
      }

      w0 += k_pad_bytes;

#ifdef PREFETCH_W_MATRIX
      for (; prfm_pos_0 < prfm_end_0; prfm_pos_0 += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos_0, 0, 2);
      }
#endif
      vscale_0 = svld1_f32_x2(pcnt_32_all, (const float*) (const void*) w0);
      vscale_1 = vscale_0;
      w = w0 + 4 * nr;

      svint32x2_t vacc0_x2 = svread_za32_s32_vg1x2(0);
      vacc_x4 = svcreate4_s32(svget2_s32(vacc0_x2, 0), svget2_s32(vacc0_x2, 1), svget2_s32(vacc0_x2, 0), svget2_s32(vacc0_x2, 1));
      if (o1 != 0) {
        svint32x2_t vacc1_x2 = svread_za32_s32_vg1x2(1);
        const svint32_t vs0 = svadd_s32_x(pg_32_all, svget2_s32(vacc0_x2, 0), svget2_s32(vacc1_x2, 0));
        const svint32_t vs1 = svadd_s32_x(pg_32_all, svget2_s32(vacc0_x2, 1), svget2_s32(vacc1_x2, 1));
        vacc_x4 = svcreate4_s32(vs0, vs1, vs0, vs1);
      }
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

void xnn_pqs8_qc4w_gemm_minmax_fp32_ukernel_1x32c4__sme2(
    size_t mr, size_t nc, size_t kc, const void* lhs_packed, const void* w,
    void* dst, size_t dst_stride_row, size_t dst_stride_col,
    const void* minmax_params_ptr) {
  const union xnn_qs8_qc8w_conv_minmax_params* minmax_params =
      (const union xnn_qs8_qc8w_conv_minmax_params*) minmax_params_ptr;
  if XNN_UNLIKELY (mr == 0 || nc == 0) {
    return;
  }
#if defined(__ARM_FEATURE_DOTPROD) || defined(__GNUC__) || defined(__clang__)
  // Use zero-smstart AdvSIMD dotprod for small shapes; larger shapes stay on
  // the streaming SME2 path, which overtakes it earlier on Apple. kc <= 65536
  // keeps the x16-scaled int32 sums from overflowing.
#if defined(__APPLE__)
  const size_t max_neon_elements = 16 * 1024;
#else
  const size_t max_neon_elements = 128 * 1024;
#endif
  if (2 * svcntsw() == 32 && kc != 0 && kc <= 65536 &&
      kc <= max_neon_elements / nc) {
    assert(mr == 1);
    assert(dst_stride_col == sizeof(int8_t));
    xnn_pqs8_qc4w_gemm_1x32c4_sme2_neon_dot(nc, kc, (const int8_t*)lhs_packed,
                                            w, (int8_t*)dst, minmax_params);
    return;
  }
#endif
  xnn_pqs8_qc4w_gemm_1x32c4_sme2_impl(mr, nc, kc, lhs_packed, w, dst,
                                      dst_stride_row, dst_stride_col,
                                      minmax_params);
}

#undef XNN_PQS8_NOINLINE

#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
