// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <arm_neon.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/microparams.h"

static XNN_INLINE void store_row_8(float* dst_row, size_t n_rem,
                                   float32x4_t vf0, float32x4_t vf1) {
  if (XNN_LIKELY(n_rem >= 8)) {
    vst1q_f32(dst_row + 0, vf0);
    vst1q_f32(dst_row + 4, vf1);
    return;
  }
  if (n_rem >= 4) {
    vst1q_f32(dst_row + 0, vf0);
    float tmp[4];
    vst1q_f32(tmp, vf1);
    for (size_t j = 4; j < n_rem; ++j) {
      dst_row[j] = tmp[j - 4];
    }
  } else {
    float tmp[4];
    vst1q_f32(tmp, vf0);
    for (size_t j = 0; j < n_rem; ++j) {
      dst_row[j] = tmp[j];
    }
  }
}

static XNN_INLINE void finalize_and_store_pair(
    float* dst_row0, float* dst_row1, bool store_row1, size_t n_rem,
    int32x4_t c01, int32x4_t c23, int32x4_t c45, int32x4_t c67,
    int32x4_t vrsum0, int32x4_t vrsum1, float32x4_t vrscale0,
    float32x4_t vrscale1, float32x4_t vrbias0, float32x4_t vrbias1,
    int32_t zp0, float scale0, int32_t zp1, float scale1, float32x4_t vmin,
    float32x4_t vmax) {
  // vmmlaq_s32 outputs [r0c0, r0c1, r1c0, r1c1]. Combine adjacent column pairs.
  int32x4_t r0_lo = vcombine_s32(vget_low_s32(c01), vget_low_s32(c23));
  int32x4_t r0_hi = vcombine_s32(vget_low_s32(c45), vget_low_s32(c67));

  const int32x4_t vzp0 = vdupq_n_s32(zp0);
  const float32x4_t vs0 = vdupq_n_f32(scale0);
  r0_lo = vmlaq_s32(r0_lo, vrsum0, vzp0);
  r0_hi = vmlaq_s32(r0_hi, vrsum1, vzp0);
  float32x4_t f0_lo =
      vfmaq_f32(vrbias0, vcvtq_f32_s32(r0_lo), vmulq_f32(vs0, vrscale0));
  float32x4_t f0_hi =
      vfmaq_f32(vrbias1, vcvtq_f32_s32(r0_hi), vmulq_f32(vs0, vrscale1));
  f0_lo = vminq_f32(vmaxq_f32(f0_lo, vmin), vmax);
  f0_hi = vminq_f32(vmaxq_f32(f0_hi, vmin), vmax);
  store_row_8(dst_row0, n_rem, f0_lo, f0_hi);

  if (store_row1) {
    int32x4_t r1_lo = vcombine_s32(vget_high_s32(c01), vget_high_s32(c23));
    int32x4_t r1_hi = vcombine_s32(vget_high_s32(c45), vget_high_s32(c67));

    const int32x4_t vzp1 = vdupq_n_s32(zp1);
    const float32x4_t vs1 = vdupq_n_f32(scale1);
    r1_lo = vmlaq_s32(r1_lo, vrsum0, vzp1);
    r1_hi = vmlaq_s32(r1_hi, vrsum1, vzp1);
    float32x4_t f1_lo =
        vfmaq_f32(vrbias0, vcvtq_f32_s32(r1_lo), vmulq_f32(vs1, vrscale0));
    float32x4_t f1_hi =
        vfmaq_f32(vrbias1, vcvtq_f32_s32(r1_hi), vmulq_f32(vs1, vrscale1));
    f1_lo = vminq_f32(vmaxq_f32(f1_lo, vmin), vmax);
    f1_hi = vminq_f32(vmaxq_f32(f1_hi, vmin), vmax);
    store_row_8(dst_row1, n_rem, f1_lo, f1_hi);
  }
}

void xnn_qp8_f32_qc2w_gemm_minmax_ukernel_8x8c16s2__neoni8mm_mstep2(
    size_t m, size_t n, size_t k, const void* lhs_packed,
    const void* rhs_packed, float* dst, size_t dst_stride_row,
    size_t dst_stride_col, struct xnn_f32_minmax_params* minmax_params) {
  (void)dst_stride_col;
  if (m == 0 || n == 0) {
    return;
  }

  const size_t mr = 8;
  const size_t mr_packed = 4;
  const size_t nr = 8;
  const size_t k_internal = (k + 31) & ~(size_t)31;
  const size_t lhs_panel_stride =
      mr_packed * (k_internal * sizeof(int8_t) + sizeof(int32_t) +
                   sizeof(float));
  const size_t rhs_weight_bytes = nr * (k_internal / 4);
  const size_t rhs_block_stride =
      rhs_weight_bytes + nr * (sizeof(int32_t) + sizeof(float) + sizeof(float));

  const int8x16_t vmask_c0 = vdupq_n_s8((int8_t)0xC0);
  const float32x4_t vmin = vdupq_n_f32(minmax_params->scalar.min);
  const float32x4_t vmax = vdupq_n_f32(minmax_params->scalar.max);

  for (size_t m_idx = 0; m_idx < m; m_idx += mr) {
    const size_t m_rem = (m - m_idx < mr) ? (m - m_idx) : mr;
    const uint8_t* a_panel0 =
        (const uint8_t*)lhs_packed + (m_idx / mr_packed) * lhs_panel_stride;
    const int32_t* zp_panel0 =
        (const int32_t*)(a_panel0 + mr_packed * k_internal);
    const float* scale_panel0 = (const float*)(zp_panel0 + mr_packed);

    if (m_rem <= 4) {
      const uint8_t* rhs_block = (const uint8_t*)rhs_packed;
      for (size_t n_idx = 0; n_idx < n;
           n_idx += nr, rhs_block += rhs_block_stride) {
        int32x4_t acc01_0 = vdupq_n_s32(0);
        int32x4_t acc01_1 = vdupq_n_s32(0);
        int32x4_t acc01_2 = vdupq_n_s32(0);
        int32x4_t acc01_3 = vdupq_n_s32(0);
        int32x4_t acc23_0 = vdupq_n_s32(0);
        int32x4_t acc23_1 = vdupq_n_s32(0);
        int32x4_t acc23_2 = vdupq_n_s32(0);
        int32x4_t acc23_3 = vdupq_n_s32(0);

        const int8_t* a0 = (const int8_t*)a_panel0;
        const int8_t* w = (const int8_t*)rhs_block;
        for (size_t k_idx = 0; k_idx < k_internal; k_idx += 32) {
          const int8x16_t vw0 = vld1q_s8(w + 0);
          const int8x16_t vw1 = vld1q_s8(w + 16);
          const int8x16_t vw2 = vld1q_s8(w + 32);
          const int8x16_t vw3 = vld1q_s8(w + 48);
          w += 64;

          {
            const int8x16_t va01 = vld1q_s8(a0 + 0);
            const int8x16_t va23 = vld1q_s8(a0 + 16);
            const int8x16_t vb0 = vshlq_n_s8(vw0, 6);
            const int8x16_t vb1 = vshlq_n_s8(vw1, 6);
            const int8x16_t vb2 = vshlq_n_s8(vw2, 6);
            const int8x16_t vb3 = vshlq_n_s8(vw3, 6);
            acc01_0 = vmmlaq_s32(acc01_0, va01, vb0);
            acc01_1 = vmmlaq_s32(acc01_1, va01, vb1);
            acc01_2 = vmmlaq_s32(acc01_2, va01, vb2);
            acc01_3 = vmmlaq_s32(acc01_3, va01, vb3);
            acc23_0 = vmmlaq_s32(acc23_0, va23, vb0);
            acc23_1 = vmmlaq_s32(acc23_1, va23, vb1);
            acc23_2 = vmmlaq_s32(acc23_2, va23, vb2);
            acc23_3 = vmmlaq_s32(acc23_3, va23, vb3);
          }
          {
            const int8x16_t va01 = vld1q_s8(a0 + 32);
            const int8x16_t va23 = vld1q_s8(a0 + 48);
            const int8x16_t vb0 = vandq_s8(vshlq_n_s8(vw0, 4), vmask_c0);
            const int8x16_t vb1 = vandq_s8(vshlq_n_s8(vw1, 4), vmask_c0);
            const int8x16_t vb2 = vandq_s8(vshlq_n_s8(vw2, 4), vmask_c0);
            const int8x16_t vb3 = vandq_s8(vshlq_n_s8(vw3, 4), vmask_c0);
            acc01_0 = vmmlaq_s32(acc01_0, va01, vb0);
            acc01_1 = vmmlaq_s32(acc01_1, va01, vb1);
            acc01_2 = vmmlaq_s32(acc01_2, va01, vb2);
            acc01_3 = vmmlaq_s32(acc01_3, va01, vb3);
            acc23_0 = vmmlaq_s32(acc23_0, va23, vb0);
            acc23_1 = vmmlaq_s32(acc23_1, va23, vb1);
            acc23_2 = vmmlaq_s32(acc23_2, va23, vb2);
            acc23_3 = vmmlaq_s32(acc23_3, va23, vb3);
          }
          {
            const int8x16_t va01 = vld1q_s8(a0 + 64);
            const int8x16_t va23 = vld1q_s8(a0 + 80);
            const int8x16_t vb0 = vandq_s8(vshlq_n_s8(vw0, 2), vmask_c0);
            const int8x16_t vb1 = vandq_s8(vshlq_n_s8(vw1, 2), vmask_c0);
            const int8x16_t vb2 = vandq_s8(vshlq_n_s8(vw2, 2), vmask_c0);
            const int8x16_t vb3 = vandq_s8(vshlq_n_s8(vw3, 2), vmask_c0);
            acc01_0 = vmmlaq_s32(acc01_0, va01, vb0);
            acc01_1 = vmmlaq_s32(acc01_1, va01, vb1);
            acc01_2 = vmmlaq_s32(acc01_2, va01, vb2);
            acc01_3 = vmmlaq_s32(acc01_3, va01, vb3);
            acc23_0 = vmmlaq_s32(acc23_0, va23, vb0);
            acc23_1 = vmmlaq_s32(acc23_1, va23, vb1);
            acc23_2 = vmmlaq_s32(acc23_2, va23, vb2);
            acc23_3 = vmmlaq_s32(acc23_3, va23, vb3);
          }
          {
            const int8x16_t va01 = vld1q_s8(a0 + 96);
            const int8x16_t va23 = vld1q_s8(a0 + 112);
            const int8x16_t vb0 = vandq_s8(vw0, vmask_c0);
            const int8x16_t vb1 = vandq_s8(vw1, vmask_c0);
            const int8x16_t vb2 = vandq_s8(vw2, vmask_c0);
            const int8x16_t vb3 = vandq_s8(vw3, vmask_c0);
            acc01_0 = vmmlaq_s32(acc01_0, va01, vb0);
            acc01_1 = vmmlaq_s32(acc01_1, va01, vb1);
            acc01_2 = vmmlaq_s32(acc01_2, va01, vb2);
            acc01_3 = vmmlaq_s32(acc01_3, va01, vb3);
            acc23_0 = vmmlaq_s32(acc23_0, va23, vb0);
            acc23_1 = vmmlaq_s32(acc23_1, va23, vb1);
            acc23_2 = vmmlaq_s32(acc23_2, va23, vb2);
            acc23_3 = vmmlaq_s32(acc23_3, va23, vb3);
          }
          a0 += 128;
        }

        const int32_t* rsum = (const int32_t*)(rhs_block + rhs_weight_bytes);
        const float* rscale = (const float*)(rsum + nr);
        const float* rbias = rscale + nr;
        const int32x4_t vrsum0 = vld1q_s32(rsum + 0);
        const int32x4_t vrsum1 = vld1q_s32(rsum + 4);
        const float32x4_t vrscale0 = vld1q_f32(rscale + 0);
        const float32x4_t vrscale1 = vld1q_f32(rscale + 4);
        const float32x4_t vrbias0 = vld1q_f32(rbias + 0);
        const float32x4_t vrbias1 = vld1q_f32(rbias + 4);

        const size_t n_rem = n - n_idx;
        float* c0 = (float*)((uintptr_t)dst + (m_idx + 0) * dst_stride_row) +
                    n_idx;
        float* c1 = (float*)((uintptr_t)dst + (m_idx + 1) * dst_stride_row) +
                    n_idx;
        finalize_and_store_pair(c0, c1, m_rem > 1, n_rem, acc01_0, acc01_1,
                                acc01_2, acc01_3, vrsum0, vrsum1, vrscale0,
                                vrscale1, vrbias0, vrbias1, zp_panel0[0],
                                scale_panel0[0], zp_panel0[1], scale_panel0[1],
                                vmin, vmax);
        if (m_rem > 2) {
          float* c2 = (float*)((uintptr_t)dst + (m_idx + 2) * dst_stride_row) +
                      n_idx;
          float* c3 = (float*)((uintptr_t)dst + (m_idx + 3) * dst_stride_row) +
                      n_idx;
          finalize_and_store_pair(c2, c3, m_rem > 3, n_rem, acc23_0, acc23_1,
                                  acc23_2, acc23_3, vrsum0, vrsum1, vrscale0,
                                  vrscale1, vrbias0, vrbias1, zp_panel0[2],
                                  scale_panel0[2], zp_panel0[3],
                                  scale_panel0[3], vmin, vmax);
        }
      }
      continue;
    }

    const uint8_t* a_panel1 = a_panel0 + lhs_panel_stride;
    const int32_t* zp_panel1 =
        (const int32_t*)(a_panel1 + mr_packed * k_internal);
    const float* scale_panel1 = (const float*)(zp_panel1 + mr_packed);

    const uint8_t* rhs_block = (const uint8_t*)rhs_packed;
    for (size_t n_idx = 0; n_idx < n;
         n_idx += nr, rhs_block += rhs_block_stride) {
      int32x4_t acc01_0 = vdupq_n_s32(0);
      int32x4_t acc01_1 = vdupq_n_s32(0);
      int32x4_t acc01_2 = vdupq_n_s32(0);
      int32x4_t acc01_3 = vdupq_n_s32(0);
      int32x4_t acc23_0 = vdupq_n_s32(0);
      int32x4_t acc23_1 = vdupq_n_s32(0);
      int32x4_t acc23_2 = vdupq_n_s32(0);
      int32x4_t acc23_3 = vdupq_n_s32(0);
      int32x4_t acc45_0 = vdupq_n_s32(0);
      int32x4_t acc45_1 = vdupq_n_s32(0);
      int32x4_t acc45_2 = vdupq_n_s32(0);
      int32x4_t acc45_3 = vdupq_n_s32(0);
      int32x4_t acc67_0 = vdupq_n_s32(0);
      int32x4_t acc67_1 = vdupq_n_s32(0);
      int32x4_t acc67_2 = vdupq_n_s32(0);
      int32x4_t acc67_3 = vdupq_n_s32(0);

      const int8_t* a0 = (const int8_t*)a_panel0;
      const int8_t* a1 = (const int8_t*)a_panel1;
      const int8_t* w = (const int8_t*)rhs_block;
      for (size_t k_idx = 0; k_idx < k_internal; k_idx += 32) {
        const int8x16_t vw0 = vld1q_s8(w + 0);
        const int8x16_t vw1 = vld1q_s8(w + 16);
        const int8x16_t vw2 = vld1q_s8(w + 32);
        const int8x16_t vw3 = vld1q_s8(w + 48);
        w += 64;

        {
          const int8x16_t va01 = vld1q_s8(a0 + 0);
          const int8x16_t va23 = vld1q_s8(a0 + 16);
          const int8x16_t va45 = vld1q_s8(a1 + 0);
          const int8x16_t va67 = vld1q_s8(a1 + 16);
          const int8x16_t vb0 = vshlq_n_s8(vw0, 6);
          const int8x16_t vb1 = vshlq_n_s8(vw1, 6);
          const int8x16_t vb2 = vshlq_n_s8(vw2, 6);
          const int8x16_t vb3 = vshlq_n_s8(vw3, 6);
          acc01_0 = vmmlaq_s32(acc01_0, va01, vb0);
          acc01_1 = vmmlaq_s32(acc01_1, va01, vb1);
          acc01_2 = vmmlaq_s32(acc01_2, va01, vb2);
          acc01_3 = vmmlaq_s32(acc01_3, va01, vb3);
          acc23_0 = vmmlaq_s32(acc23_0, va23, vb0);
          acc23_1 = vmmlaq_s32(acc23_1, va23, vb1);
          acc23_2 = vmmlaq_s32(acc23_2, va23, vb2);
          acc23_3 = vmmlaq_s32(acc23_3, va23, vb3);
          acc45_0 = vmmlaq_s32(acc45_0, va45, vb0);
          acc45_1 = vmmlaq_s32(acc45_1, va45, vb1);
          acc45_2 = vmmlaq_s32(acc45_2, va45, vb2);
          acc45_3 = vmmlaq_s32(acc45_3, va45, vb3);
          acc67_0 = vmmlaq_s32(acc67_0, va67, vb0);
          acc67_1 = vmmlaq_s32(acc67_1, va67, vb1);
          acc67_2 = vmmlaq_s32(acc67_2, va67, vb2);
          acc67_3 = vmmlaq_s32(acc67_3, va67, vb3);
        }
        {
          const int8x16_t va01 = vld1q_s8(a0 + 32);
          const int8x16_t va23 = vld1q_s8(a0 + 48);
          const int8x16_t va45 = vld1q_s8(a1 + 32);
          const int8x16_t va67 = vld1q_s8(a1 + 48);
          const int8x16_t vb0 = vandq_s8(vshlq_n_s8(vw0, 4), vmask_c0);
          const int8x16_t vb1 = vandq_s8(vshlq_n_s8(vw1, 4), vmask_c0);
          const int8x16_t vb2 = vandq_s8(vshlq_n_s8(vw2, 4), vmask_c0);
          const int8x16_t vb3 = vandq_s8(vshlq_n_s8(vw3, 4), vmask_c0);
          acc01_0 = vmmlaq_s32(acc01_0, va01, vb0);
          acc01_1 = vmmlaq_s32(acc01_1, va01, vb1);
          acc01_2 = vmmlaq_s32(acc01_2, va01, vb2);
          acc01_3 = vmmlaq_s32(acc01_3, va01, vb3);
          acc23_0 = vmmlaq_s32(acc23_0, va23, vb0);
          acc23_1 = vmmlaq_s32(acc23_1, va23, vb1);
          acc23_2 = vmmlaq_s32(acc23_2, va23, vb2);
          acc23_3 = vmmlaq_s32(acc23_3, va23, vb3);
          acc45_0 = vmmlaq_s32(acc45_0, va45, vb0);
          acc45_1 = vmmlaq_s32(acc45_1, va45, vb1);
          acc45_2 = vmmlaq_s32(acc45_2, va45, vb2);
          acc45_3 = vmmlaq_s32(acc45_3, va45, vb3);
          acc67_0 = vmmlaq_s32(acc67_0, va67, vb0);
          acc67_1 = vmmlaq_s32(acc67_1, va67, vb1);
          acc67_2 = vmmlaq_s32(acc67_2, va67, vb2);
          acc67_3 = vmmlaq_s32(acc67_3, va67, vb3);
        }
        {
          const int8x16_t va01 = vld1q_s8(a0 + 64);
          const int8x16_t va23 = vld1q_s8(a0 + 80);
          const int8x16_t va45 = vld1q_s8(a1 + 64);
          const int8x16_t va67 = vld1q_s8(a1 + 80);
          const int8x16_t vb0 = vandq_s8(vshlq_n_s8(vw0, 2), vmask_c0);
          const int8x16_t vb1 = vandq_s8(vshlq_n_s8(vw1, 2), vmask_c0);
          const int8x16_t vb2 = vandq_s8(vshlq_n_s8(vw2, 2), vmask_c0);
          const int8x16_t vb3 = vandq_s8(vshlq_n_s8(vw3, 2), vmask_c0);
          acc01_0 = vmmlaq_s32(acc01_0, va01, vb0);
          acc01_1 = vmmlaq_s32(acc01_1, va01, vb1);
          acc01_2 = vmmlaq_s32(acc01_2, va01, vb2);
          acc01_3 = vmmlaq_s32(acc01_3, va01, vb3);
          acc23_0 = vmmlaq_s32(acc23_0, va23, vb0);
          acc23_1 = vmmlaq_s32(acc23_1, va23, vb1);
          acc23_2 = vmmlaq_s32(acc23_2, va23, vb2);
          acc23_3 = vmmlaq_s32(acc23_3, va23, vb3);
          acc45_0 = vmmlaq_s32(acc45_0, va45, vb0);
          acc45_1 = vmmlaq_s32(acc45_1, va45, vb1);
          acc45_2 = vmmlaq_s32(acc45_2, va45, vb2);
          acc45_3 = vmmlaq_s32(acc45_3, va45, vb3);
          acc67_0 = vmmlaq_s32(acc67_0, va67, vb0);
          acc67_1 = vmmlaq_s32(acc67_1, va67, vb1);
          acc67_2 = vmmlaq_s32(acc67_2, va67, vb2);
          acc67_3 = vmmlaq_s32(acc67_3, va67, vb3);
        }
        {
          const int8x16_t va01 = vld1q_s8(a0 + 96);
          const int8x16_t va23 = vld1q_s8(a0 + 112);
          const int8x16_t va45 = vld1q_s8(a1 + 96);
          const int8x16_t va67 = vld1q_s8(a1 + 112);
          const int8x16_t vb0 = vandq_s8(vw0, vmask_c0);
          const int8x16_t vb1 = vandq_s8(vw1, vmask_c0);
          const int8x16_t vb2 = vandq_s8(vw2, vmask_c0);
          const int8x16_t vb3 = vandq_s8(vw3, vmask_c0);
          acc01_0 = vmmlaq_s32(acc01_0, va01, vb0);
          acc01_1 = vmmlaq_s32(acc01_1, va01, vb1);
          acc01_2 = vmmlaq_s32(acc01_2, va01, vb2);
          acc01_3 = vmmlaq_s32(acc01_3, va01, vb3);
          acc23_0 = vmmlaq_s32(acc23_0, va23, vb0);
          acc23_1 = vmmlaq_s32(acc23_1, va23, vb1);
          acc23_2 = vmmlaq_s32(acc23_2, va23, vb2);
          acc23_3 = vmmlaq_s32(acc23_3, va23, vb3);
          acc45_0 = vmmlaq_s32(acc45_0, va45, vb0);
          acc45_1 = vmmlaq_s32(acc45_1, va45, vb1);
          acc45_2 = vmmlaq_s32(acc45_2, va45, vb2);
          acc45_3 = vmmlaq_s32(acc45_3, va45, vb3);
          acc67_0 = vmmlaq_s32(acc67_0, va67, vb0);
          acc67_1 = vmmlaq_s32(acc67_1, va67, vb1);
          acc67_2 = vmmlaq_s32(acc67_2, va67, vb2);
          acc67_3 = vmmlaq_s32(acc67_3, va67, vb3);
        }
        a0 += 128;
        a1 += 128;
      }

      const int32_t* rsum = (const int32_t*)(rhs_block + rhs_weight_bytes);
      const float* rscale = (const float*)(rsum + nr);
      const float* rbias = rscale + nr;
      const int32x4_t vrsum0 = vld1q_s32(rsum + 0);
      const int32x4_t vrsum1 = vld1q_s32(rsum + 4);
      const float32x4_t vrscale0 = vld1q_f32(rscale + 0);
      const float32x4_t vrscale1 = vld1q_f32(rscale + 4);
      const float32x4_t vrbias0 = vld1q_f32(rbias + 0);
      const float32x4_t vrbias1 = vld1q_f32(rbias + 4);

      const size_t n_rem = n - n_idx;
      float* c0 = (float*)((uintptr_t)dst + (m_idx + 0) * dst_stride_row) +
                  n_idx;
      float* c1 = (float*)((uintptr_t)dst + (m_idx + 1) * dst_stride_row) +
                  n_idx;
      float* c2 = (float*)((uintptr_t)dst + (m_idx + 2) * dst_stride_row) +
                  n_idx;
      float* c3 = (float*)((uintptr_t)dst + (m_idx + 3) * dst_stride_row) +
                  n_idx;
      float* c4 = (float*)((uintptr_t)dst + (m_idx + 4) * dst_stride_row) +
                  n_idx;
      float* c5 = (float*)((uintptr_t)dst + (m_idx + 5) * dst_stride_row) +
                  n_idx;
      finalize_and_store_pair(c0, c1, true, n_rem, acc01_0, acc01_1, acc01_2,
                              acc01_3, vrsum0, vrsum1, vrscale0, vrscale1,
                              vrbias0, vrbias1, zp_panel0[0], scale_panel0[0],
                              zp_panel0[1], scale_panel0[1], vmin, vmax);
      finalize_and_store_pair(c2, c3, true, n_rem, acc23_0, acc23_1, acc23_2,
                              acc23_3, vrsum0, vrsum1, vrscale0, vrscale1,
                              vrbias0, vrbias1, zp_panel0[2], scale_panel0[2],
                              zp_panel0[3], scale_panel0[3], vmin, vmax);
      finalize_and_store_pair(c4, c5, m_rem > 5, n_rem, acc45_0, acc45_1,
                              acc45_2, acc45_3, vrsum0, vrsum1, vrscale0,
                              vrscale1, vrbias0, vrbias1, zp_panel1[0],
                              scale_panel1[0], zp_panel1[1], scale_panel1[1],
                              vmin, vmax);
      if (m_rem > 6) {
        float* c6 = (float*)((uintptr_t)dst + (m_idx + 6) * dst_stride_row) +
                    n_idx;
        float* c7 = (float*)((uintptr_t)dst + (m_idx + 7) * dst_stride_row) +
                    n_idx;
        finalize_and_store_pair(c6, c7, m_rem > 7, n_rem, acc67_0, acc67_1,
                                acc67_2, acc67_3, vrsum0, vrsum1, vrscale0,
                                vrscale1, vrbias0, vrbias1, zp_panel1[2],
                                scale_panel1[2], zp_panel1[3], scale_panel1[3],
                                vmin, vmax);
      }
    }
  }
}
