// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/unaligned.h"

static XNN_INLINE void store_panel_8(float* dst_row, size_t n_rem,
                                     int32x4_t acc0, int32x4_t acc1,
                                     int32x4_t acc2, int32x4_t acc3,
                                     const uint8_t* rhs_trailer,
                                     int32x4_t vlhs_zp, float32x4_t vlhs_scale,
                                     float32x4_t vmin, float32x4_t vmax) {
  const int32_t* rsum = (const int32_t*)rhs_trailer;
  const float* rscale = (const float*)(rsum + 8);
  const float* rbias = rscale + 8;

  int32x4_t v0 = vpaddq_s32(acc0, acc1);
  int32x4_t v1 = vpaddq_s32(acc2, acc3);
  v0 = vmlaq_s32(v0, vld1q_s32(rsum + 0), vlhs_zp);
  v1 = vmlaq_s32(v1, vld1q_s32(rsum + 4), vlhs_zp);

  float32x4_t f0 =
      vfmaq_f32(vld1q_f32(rbias + 0), vcvtq_f32_s32(v0),
                vmulq_f32(vlhs_scale, vld1q_f32(rscale + 0)));
  float32x4_t f1 =
      vfmaq_f32(vld1q_f32(rbias + 4), vcvtq_f32_s32(v1),
                vmulq_f32(vlhs_scale, vld1q_f32(rscale + 4)));
  f0 = vminq_f32(vmaxq_f32(f0, vmin), vmax);
  f1 = vminq_f32(vmaxq_f32(f1, vmin), vmax);

  if (XNN_LIKELY(n_rem >= 8)) {
    vst1q_f32(dst_row + 0, f0);
    vst1q_f32(dst_row + 4, f1);
    return;
  }
  if (n_rem >= 4) {
    vst1q_f32(dst_row + 0, f0);
    float tmp[4];
    vst1q_f32(tmp, f1);
    for (size_t j = 4; j < n_rem; ++j) {
      dst_row[j] = tmp[j - 4];
    }
  } else {
    float tmp[4];
    vst1q_f32(tmp, f0);
    for (size_t j = 0; j < n_rem; ++j) {
      dst_row[j] = tmp[j];
    }
  }
}

void xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x8c16s2__aarch64_neondot(
    size_t m, size_t n, size_t k, const void* lhs_packed,
    const void* rhs_packed, float* dst, size_t dst_stride_row,
    size_t dst_stride_col, struct xnn_f32_minmax_params* minmax_params) {
  (void)dst_stride_col;
  if (m == 0 || n == 0) {
    return;
  }

  const size_t nr = 8;
  const size_t k_internal = (k + 31) & ~(size_t)31;
  const size_t lhs_row_stride =
      k_internal * sizeof(int8_t) + sizeof(int32_t) + sizeof(float);
  const size_t rhs_weight_bytes = nr * (k_internal / 4);
  const size_t rhs_block_stride =
      rhs_weight_bytes + nr * (sizeof(int32_t) + sizeof(float) + sizeof(float));

  const int8x16_t vmask_c0 = vdupq_n_s8((int8_t)0xC0);
  const float32x4_t vmin = vdupq_n_f32(minmax_params->scalar.min);
  const float32x4_t vmax = vdupq_n_f32(minmax_params->scalar.max);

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
    size_t n_idx = 0;

    // Process 2 nr-panels (16 columns) per pass to amortize activation loads.
    for (; n_idx + 2 * nr <= n; n_idx += 2 * nr) {
      const uint8_t* rhs0 = rhs_block;
      const uint8_t* rhs1 = rhs_block + rhs_block_stride;
      rhs_block += 2 * rhs_block_stride;

      int32x4_t acc0 = vdupq_n_s32(0);
      int32x4_t acc1 = vdupq_n_s32(0);
      int32x4_t acc2 = vdupq_n_s32(0);
      int32x4_t acc3 = vdupq_n_s32(0);
      int32x4_t acc4 = vdupq_n_s32(0);
      int32x4_t acc5 = vdupq_n_s32(0);
      int32x4_t acc6 = vdupq_n_s32(0);
      int32x4_t acc7 = vdupq_n_s32(0);

      const int8_t* a_ptr = (const int8_t*)lhs_row;
      const int8_t* w0 = (const int8_t*)rhs0;
      const int8_t* w1 = (const int8_t*)rhs1;
      for (size_t k_idx = 0; k_idx < k_internal; k_idx += 32) {
        const int64x2_t va01 = vreinterpretq_s64_s8(vld1q_s8(a_ptr + 0));
        const int64x2_t va23 = vreinterpretq_s64_s8(vld1q_s8(a_ptr + 16));
        a_ptr += 32;
        const int8x16_t va_p0 = vreinterpretq_s8_s64(vdupq_laneq_s64(va01, 0));
        const int8x16_t va_p1 = vreinterpretq_s8_s64(vdupq_laneq_s64(va01, 1));
        const int8x16_t va_p2 = vreinterpretq_s8_s64(vdupq_laneq_s64(va23, 0));
        const int8x16_t va_p3 = vreinterpretq_s8_s64(vdupq_laneq_s64(va23, 1));

        {
          const int8x16_t vw0 = vld1q_s8(w0 + 0);
          const int8x16_t vw1 = vld1q_s8(w0 + 16);
          const int8x16_t vw2 = vld1q_s8(w0 + 32);
          const int8x16_t vw3 = vld1q_s8(w0 + 48);
          w0 += 64;

          acc0 = vdotq_s32(acc0, vshlq_n_s8(vw0, 6), va_p0);
          acc1 = vdotq_s32(acc1, vshlq_n_s8(vw1, 6), va_p0);
          acc2 = vdotq_s32(acc2, vshlq_n_s8(vw2, 6), va_p0);
          acc3 = vdotq_s32(acc3, vshlq_n_s8(vw3, 6), va_p0);

          acc0 = vdotq_s32(acc0, vandq_s8(vshlq_n_s8(vw0, 4), vmask_c0), va_p1);
          acc1 = vdotq_s32(acc1, vandq_s8(vshlq_n_s8(vw1, 4), vmask_c0), va_p1);
          acc2 = vdotq_s32(acc2, vandq_s8(vshlq_n_s8(vw2, 4), vmask_c0), va_p1);
          acc3 = vdotq_s32(acc3, vandq_s8(vshlq_n_s8(vw3, 4), vmask_c0), va_p1);

          acc0 = vdotq_s32(acc0, vandq_s8(vshlq_n_s8(vw0, 2), vmask_c0), va_p2);
          acc1 = vdotq_s32(acc1, vandq_s8(vshlq_n_s8(vw1, 2), vmask_c0), va_p2);
          acc2 = vdotq_s32(acc2, vandq_s8(vshlq_n_s8(vw2, 2), vmask_c0), va_p2);
          acc3 = vdotq_s32(acc3, vandq_s8(vshlq_n_s8(vw3, 2), vmask_c0), va_p2);

          acc0 = vdotq_s32(acc0, vandq_s8(vw0, vmask_c0), va_p3);
          acc1 = vdotq_s32(acc1, vandq_s8(vw1, vmask_c0), va_p3);
          acc2 = vdotq_s32(acc2, vandq_s8(vw2, vmask_c0), va_p3);
          acc3 = vdotq_s32(acc3, vandq_s8(vw3, vmask_c0), va_p3);
        }
        {
          const int8x16_t vw4 = vld1q_s8(w1 + 0);
          const int8x16_t vw5 = vld1q_s8(w1 + 16);
          const int8x16_t vw6 = vld1q_s8(w1 + 32);
          const int8x16_t vw7 = vld1q_s8(w1 + 48);
          w1 += 64;

          acc4 = vdotq_s32(acc4, vshlq_n_s8(vw4, 6), va_p0);
          acc5 = vdotq_s32(acc5, vshlq_n_s8(vw5, 6), va_p0);
          acc6 = vdotq_s32(acc6, vshlq_n_s8(vw6, 6), va_p0);
          acc7 = vdotq_s32(acc7, vshlq_n_s8(vw7, 6), va_p0);

          acc4 = vdotq_s32(acc4, vandq_s8(vshlq_n_s8(vw4, 4), vmask_c0), va_p1);
          acc5 = vdotq_s32(acc5, vandq_s8(vshlq_n_s8(vw5, 4), vmask_c0), va_p1);
          acc6 = vdotq_s32(acc6, vandq_s8(vshlq_n_s8(vw6, 4), vmask_c0), va_p1);
          acc7 = vdotq_s32(acc7, vandq_s8(vshlq_n_s8(vw7, 4), vmask_c0), va_p1);

          acc4 = vdotq_s32(acc4, vandq_s8(vshlq_n_s8(vw4, 2), vmask_c0), va_p2);
          acc5 = vdotq_s32(acc5, vandq_s8(vshlq_n_s8(vw5, 2), vmask_c0), va_p2);
          acc6 = vdotq_s32(acc6, vandq_s8(vshlq_n_s8(vw6, 2), vmask_c0), va_p2);
          acc7 = vdotq_s32(acc7, vandq_s8(vshlq_n_s8(vw7, 2), vmask_c0), va_p2);

          acc4 = vdotq_s32(acc4, vandq_s8(vw4, vmask_c0), va_p3);
          acc5 = vdotq_s32(acc5, vandq_s8(vw5, vmask_c0), va_p3);
          acc6 = vdotq_s32(acc6, vandq_s8(vw6, vmask_c0), va_p3);
          acc7 = vdotq_s32(acc7, vandq_s8(vw7, vmask_c0), va_p3);
        }
      }

      store_panel_8(dst_row + n_idx, 8, acc0, acc1, acc2, acc3,
                    rhs0 + rhs_weight_bytes, vlhs_zp, vlhs_scale, vmin, vmax);
      store_panel_8(dst_row + n_idx + nr, 8, acc4, acc5, acc6, acc7,
                    rhs1 + rhs_weight_bytes, vlhs_zp, vlhs_scale, vmin, vmax);
    }

    for (; n_idx < n; n_idx += nr, rhs_block += rhs_block_stride) {
      int32x4_t acc0 = vdupq_n_s32(0);
      int32x4_t acc1 = vdupq_n_s32(0);
      int32x4_t acc2 = vdupq_n_s32(0);
      int32x4_t acc3 = vdupq_n_s32(0);

      const int8_t* a_ptr = (const int8_t*)lhs_row;
      const int8_t* w0 = (const int8_t*)rhs_block;
      for (size_t k_idx = 0; k_idx < k_internal; k_idx += 32) {
        const int64x2_t va01 = vreinterpretq_s64_s8(vld1q_s8(a_ptr + 0));
        const int64x2_t va23 = vreinterpretq_s64_s8(vld1q_s8(a_ptr + 16));
        a_ptr += 32;
        const int8x16_t va_p0 = vreinterpretq_s8_s64(vdupq_laneq_s64(va01, 0));
        const int8x16_t va_p1 = vreinterpretq_s8_s64(vdupq_laneq_s64(va01, 1));
        const int8x16_t va_p2 = vreinterpretq_s8_s64(vdupq_laneq_s64(va23, 0));
        const int8x16_t va_p3 = vreinterpretq_s8_s64(vdupq_laneq_s64(va23, 1));

        const int8x16_t vw0 = vld1q_s8(w0 + 0);
        const int8x16_t vw1 = vld1q_s8(w0 + 16);
        const int8x16_t vw2 = vld1q_s8(w0 + 32);
        const int8x16_t vw3 = vld1q_s8(w0 + 48);
        w0 += 64;

        acc0 = vdotq_s32(acc0, vshlq_n_s8(vw0, 6), va_p0);
        acc1 = vdotq_s32(acc1, vshlq_n_s8(vw1, 6), va_p0);
        acc2 = vdotq_s32(acc2, vshlq_n_s8(vw2, 6), va_p0);
        acc3 = vdotq_s32(acc3, vshlq_n_s8(vw3, 6), va_p0);

        acc0 = vdotq_s32(acc0, vandq_s8(vshlq_n_s8(vw0, 4), vmask_c0), va_p1);
        acc1 = vdotq_s32(acc1, vandq_s8(vshlq_n_s8(vw1, 4), vmask_c0), va_p1);
        acc2 = vdotq_s32(acc2, vandq_s8(vshlq_n_s8(vw2, 4), vmask_c0), va_p1);
        acc3 = vdotq_s32(acc3, vandq_s8(vshlq_n_s8(vw3, 4), vmask_c0), va_p1);

        acc0 = vdotq_s32(acc0, vandq_s8(vshlq_n_s8(vw0, 2), vmask_c0), va_p2);
        acc1 = vdotq_s32(acc1, vandq_s8(vshlq_n_s8(vw1, 2), vmask_c0), va_p2);
        acc2 = vdotq_s32(acc2, vandq_s8(vshlq_n_s8(vw2, 2), vmask_c0), va_p2);
        acc3 = vdotq_s32(acc3, vandq_s8(vshlq_n_s8(vw3, 2), vmask_c0), va_p2);

        acc0 = vdotq_s32(acc0, vandq_s8(vw0, vmask_c0), va_p3);
        acc1 = vdotq_s32(acc1, vandq_s8(vw1, vmask_c0), va_p3);
        acc2 = vdotq_s32(acc2, vandq_s8(vw2, vmask_c0), va_p3);
        acc3 = vdotq_s32(acc3, vandq_s8(vw3, vmask_c0), va_p3);
      }

      store_panel_8(dst_row + n_idx, n - n_idx, acc0, acc1, acc2, acc3,
                    rhs_block + rhs_weight_bytes, vlhs_zp, vlhs_scale, vmin,
                    vmax);
    }
  }
}
