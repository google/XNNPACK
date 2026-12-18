// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
#include <arm_sme.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"

size_t xnn_qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme_get_mr(void) {
  return 2 * svcntsw();
}

size_t xnn_qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme_get_nr(void) {
  return 2 * svcntsw();
}

// Signed 2-bit weights are packed 4 k-planes per byte (bits [1:0], [3:2],
// [5:4], [7:6]) and unpacked into the top 2 bits of int8 (64 * w in
// {-128, -64, 0, 64}) without SME2 LUTI2. The packer pre-scales rhs sums by 64
// and rhs scales by 1/64 so the factor cancels exactly.
__arm_locally_streaming __arm_new("za") static void
qp8_f32_qc2w_gemm_32x32c4_sme_impl(
    size_t m, size_t n, size_t k, const void* lhs_packed,
    const void* rhs_packed, float* dst, size_t dst_stride_row, float clamp_min,
    float clamp_max) {
  const size_t vl = svcntw();
  const size_t svl_b = svcntb();
  const size_t mr = 2 * vl;
  const size_t nr = 2 * vl;
  const size_t k_internal = (k + 31) & ~(size_t)31;
  const size_t lhs_block_stride =
      mr * (k_internal * sizeof(int8_t) + sizeof(int32_t) + sizeof(float));
  const size_t rhs_weight_bytes = nr * (k_internal / 4);
  const size_t rhs_block_stride =
      rhs_weight_bytes + nr * (sizeof(int32_t) + sizeof(float) + sizeof(float));

  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const svint8_t vmask_c0 = svdup_n_s8((int8_t)0xC0);
  const svfloat32_t vmin = svdup_n_f32(clamp_min);
  const svfloat32_t vmax = svdup_n_f32(clamp_max);

  const uint8_t* lhs_block = (const uint8_t*)lhs_packed;
  for (size_t m_idx = 0; m_idx < m;
       m_idx += mr, lhs_block += lhs_block_stride) {
    const size_t m_rem = (m - m_idx < mr) ? (m - m_idx) : mr;
    const int32_t* lhs_neg_zps = (const int32_t*)(lhs_block + mr * k_internal);
    const float* lhs_scales = (const float*)(lhs_neg_zps + mr);

    if (m_rem <= vl) {
      // Small-M path: process two nr panels (4*vl columns) in ZA0..ZA3.
      const uint8_t* rhs_block = (const uint8_t*)rhs_packed;
      for (size_t n_idx = 0; n_idx < n; n_idx += 2 * nr) {
        const bool has_panel1 = (n_idx + nr < n);
        const uint8_t* rhs0 = rhs_block;
        const uint8_t* rhs1 = has_panel1 ? (rhs_block + rhs_block_stride) : rhs0;
        rhs_block += 2 * rhs_block_stride;

        svzero_za();

        const int8_t* a_ptr = (const int8_t*)lhs_block;
        const int8_t* w0_ptr = (const int8_t*)rhs0;
        const int8_t* w1_ptr = (const int8_t*)rhs1;
        if (has_panel1) {
          for (size_t k_idx = 0; k_idx < k_internal; k_idx += 16) {
            const svint8_t vw0 = svld1_vnum_s8(pg8, w0_ptr, 0);
            const svint8_t vw1 = svld1_vnum_s8(pg8, w0_ptr, 1);
            const svint8_t vw2 = svld1_vnum_s8(pg8, w1_ptr, 0);
            const svint8_t vw3 = svld1_vnum_s8(pg8, w1_ptr, 1);
            w0_ptr += 2 * svl_b;
            w1_ptr += 2 * svl_b;

            const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 0);
            const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 2);
            const svint8_t va2 = svld1_vnum_s8(pg8, a_ptr, 4);
            const svint8_t va3 = svld1_vnum_s8(pg8, a_ptr, 6);
            a_ptr += 8 * svl_b;
            __asm__("" : "+r"(a_ptr), "+r"(w0_ptr), "+r"(w1_ptr));

            svmopa_za32_s8_m(0, pg8, pg8, va0, svlsl_n_s8_x(pg8, vw0, 6));
            svmopa_za32_s8_m(1, pg8, pg8, va0, svlsl_n_s8_x(pg8, vw1, 6));
            svmopa_za32_s8_m(2, pg8, pg8, va0, svlsl_n_s8_x(pg8, vw2, 6));
            svmopa_za32_s8_m(3, pg8, pg8, va0, svlsl_n_s8_x(pg8, vw3, 6));

            svmopa_za32_s8_m(
                0, pg8, pg8, va1,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw0, 4), vmask_c0));
            svmopa_za32_s8_m(
                1, pg8, pg8, va1,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw1, 4), vmask_c0));
            svmopa_za32_s8_m(
                2, pg8, pg8, va1,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw2, 4), vmask_c0));
            svmopa_za32_s8_m(
                3, pg8, pg8, va1,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw3, 4), vmask_c0));

            svmopa_za32_s8_m(
                0, pg8, pg8, va2,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw0, 2), vmask_c0));
            svmopa_za32_s8_m(
                1, pg8, pg8, va2,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw1, 2), vmask_c0));
            svmopa_za32_s8_m(
                2, pg8, pg8, va2,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw2, 2), vmask_c0));
            svmopa_za32_s8_m(
                3, pg8, pg8, va2,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw3, 2), vmask_c0));

            svmopa_za32_s8_m(0, pg8, pg8, va3, svand_s8_x(pg8, vw0, vmask_c0));
            svmopa_za32_s8_m(1, pg8, pg8, va3, svand_s8_x(pg8, vw1, vmask_c0));
            svmopa_za32_s8_m(2, pg8, pg8, va3, svand_s8_x(pg8, vw2, vmask_c0));
            svmopa_za32_s8_m(3, pg8, pg8, va3, svand_s8_x(pg8, vw3, vmask_c0));
          }

          const int32_t* rsum0 = (const int32_t*)(rhs0 + rhs_weight_bytes);
          const float* rscale0 = (const float*)(rsum0 + nr);
          const float* rbias0 = rscale0 + nr;
          const int32_t* rsum1 = (const int32_t*)(rhs1 + rhs_weight_bytes);
          const float* rscale1 = (const float*)(rsum1 + nr);
          const float* rbias1 = rscale1 + nr;

          const svint32_t vrsum0 = svld1_vnum_s32(pg32, rsum0, 0);
          const svint32_t vrsum1 = svld1_vnum_s32(pg32, rsum0, 1);
          const svint32_t vrsum2 = svld1_vnum_s32(pg32, rsum1, 0);
          const svint32_t vrsum3 = svld1_vnum_s32(pg32, rsum1, 1);

          const svfloat32_t vrscale0 = svld1_vnum_f32(pg32, rscale0, 0);
          const svfloat32_t vrscale1 = svld1_vnum_f32(pg32, rscale0, 1);
          const svfloat32_t vrscale2 = svld1_vnum_f32(pg32, rscale1, 0);
          const svfloat32_t vrscale3 = svld1_vnum_f32(pg32, rscale1, 1);

          const svfloat32_t vrbias0 = svld1_vnum_f32(pg32, rbias0, 0);
          const svfloat32_t vrbias1 = svld1_vnum_f32(pg32, rbias0, 1);
          const svfloat32_t vrbias2 = svld1_vnum_f32(pg32, rbias1, 0);
          const svfloat32_t vrbias3 = svld1_vnum_f32(pg32, rbias1, 1);

          const size_t n_rem = n - n_idx;
          const svbool_t p_out0 = svwhilelt_b32_u64(0 * vl, n_rem);
          const svbool_t p_out1 = svwhilelt_b32_u64(1 * vl, n_rem);
          const svbool_t p_out2 = svwhilelt_b32_u64(2 * vl, n_rem);
          const svbool_t p_out3 = svwhilelt_b32_u64(3 * vl, n_rem);

          for (size_t row = 0; row < m_rem; ++row) {
            const svint32_t vlhs_zp = svdup_n_s32(lhs_neg_zps[row]);
            const svfloat32_t vlhs_scale = svdup_n_f32(lhs_scales[row]);

            svint32_t a0 = svread_hor_za32_s32_m(svundef_s32(), pg32, 0, row);
            svint32_t a1 = svread_hor_za32_s32_m(svundef_s32(), pg32, 1, row);
            svint32_t a2 = svread_hor_za32_s32_m(svundef_s32(), pg32, 2, row);
            svint32_t a3 = svread_hor_za32_s32_m(svundef_s32(), pg32, 3, row);

            a0 = svmla_s32_m(pg32, a0, vrsum0, vlhs_zp);
            a1 = svmla_s32_m(pg32, a1, vrsum1, vlhs_zp);
            a2 = svmla_s32_m(pg32, a2, vrsum2, vlhs_zp);
            a3 = svmla_s32_m(pg32, a3, vrsum3, vlhs_zp);

            svfloat32_t f0 =
                svmla_f32_m(pg32, vrbias0, svcvt_f32_s32_x(pg32, a0),
                            svmul_f32_x(pg32, vlhs_scale, vrscale0));
            svfloat32_t f1 =
                svmla_f32_m(pg32, vrbias1, svcvt_f32_s32_x(pg32, a1),
                            svmul_f32_x(pg32, vlhs_scale, vrscale1));
            svfloat32_t f2 =
                svmla_f32_m(pg32, vrbias2, svcvt_f32_s32_x(pg32, a2),
                            svmul_f32_x(pg32, vlhs_scale, vrscale2));
            svfloat32_t f3 =
                svmla_f32_m(pg32, vrbias3, svcvt_f32_s32_x(pg32, a3),
                            svmul_f32_x(pg32, vlhs_scale, vrscale3));

            float* dst_ptr =
                (float*)((uintptr_t)dst + (m_idx + row) * dst_stride_row) +
                n_idx;
            svst1_vnum_f32(p_out0, dst_ptr, 0,
                           svmin_f32_m(pg32, svmax_f32_m(pg32, f0, vmin), vmax));
            svst1_vnum_f32(p_out1, dst_ptr, 1,
                           svmin_f32_m(pg32, svmax_f32_m(pg32, f1, vmin), vmax));
            svst1_vnum_f32(p_out2, dst_ptr, 2,
                           svmin_f32_m(pg32, svmax_f32_m(pg32, f2, vmin), vmax));
            svst1_vnum_f32(p_out3, dst_ptr, 3,
                           svmin_f32_m(pg32, svmax_f32_m(pg32, f3, vmin), vmax));
          }
        } else {
          for (size_t k_idx = 0; k_idx < k_internal; k_idx += 16) {
            const svint8_t vw0 = svld1_vnum_s8(pg8, w0_ptr, 0);
            const svint8_t vw1 = svld1_vnum_s8(pg8, w0_ptr, 1);
            w0_ptr += 2 * svl_b;

            const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 0);
            const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 2);
            const svint8_t va2 = svld1_vnum_s8(pg8, a_ptr, 4);
            const svint8_t va3 = svld1_vnum_s8(pg8, a_ptr, 6);
            a_ptr += 8 * svl_b;
            __asm__("" : "+r"(a_ptr), "+r"(w0_ptr));

            svmopa_za32_s8_m(0, pg8, pg8, va0, svlsl_n_s8_x(pg8, vw0, 6));
            svmopa_za32_s8_m(1, pg8, pg8, va0, svlsl_n_s8_x(pg8, vw1, 6));

            svmopa_za32_s8_m(
                0, pg8, pg8, va1,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw0, 4), vmask_c0));
            svmopa_za32_s8_m(
                1, pg8, pg8, va1,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw1, 4), vmask_c0));

            svmopa_za32_s8_m(
                0, pg8, pg8, va2,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw0, 2), vmask_c0));
            svmopa_za32_s8_m(
                1, pg8, pg8, va2,
                svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw1, 2), vmask_c0));

            svmopa_za32_s8_m(0, pg8, pg8, va3, svand_s8_x(pg8, vw0, vmask_c0));
            svmopa_za32_s8_m(1, pg8, pg8, va3, svand_s8_x(pg8, vw1, vmask_c0));
          }

          const int32_t* rsum0 = (const int32_t*)(rhs0 + rhs_weight_bytes);
          const float* rscale0 = (const float*)(rsum0 + nr);
          const float* rbias0 = rscale0 + nr;

          const svint32_t vrsum0 = svld1_vnum_s32(pg32, rsum0, 0);
          const svint32_t vrsum1 = svld1_vnum_s32(pg32, rsum0, 1);
          const svfloat32_t vrscale0 = svld1_vnum_f32(pg32, rscale0, 0);
          const svfloat32_t vrscale1 = svld1_vnum_f32(pg32, rscale0, 1);
          const svfloat32_t vrbias0 = svld1_vnum_f32(pg32, rbias0, 0);
          const svfloat32_t vrbias1 = svld1_vnum_f32(pg32, rbias0, 1);

          const size_t n_rem = n - n_idx;
          const svbool_t p_out0 = svwhilelt_b32_u64(0 * vl, n_rem);
          const svbool_t p_out1 = svwhilelt_b32_u64(1 * vl, n_rem);

          for (size_t row = 0; row < m_rem; ++row) {
            const svint32_t vlhs_zp = svdup_n_s32(lhs_neg_zps[row]);
            const svfloat32_t vlhs_scale = svdup_n_f32(lhs_scales[row]);

            svint32_t a0 = svread_hor_za32_s32_m(svundef_s32(), pg32, 0, row);
            svint32_t a1 = svread_hor_za32_s32_m(svundef_s32(), pg32, 1, row);
            a0 = svmla_s32_m(pg32, a0, vrsum0, vlhs_zp);
            a1 = svmla_s32_m(pg32, a1, vrsum1, vlhs_zp);

            svfloat32_t f0 =
                svmla_f32_m(pg32, vrbias0, svcvt_f32_s32_x(pg32, a0),
                            svmul_f32_x(pg32, vlhs_scale, vrscale0));
            svfloat32_t f1 =
                svmla_f32_m(pg32, vrbias1, svcvt_f32_s32_x(pg32, a1),
                            svmul_f32_x(pg32, vlhs_scale, vrscale1));

            float* dst_ptr =
                (float*)((uintptr_t)dst + (m_idx + row) * dst_stride_row) +
                n_idx;
            svst1_vnum_f32(p_out0, dst_ptr, 0,
                           svmin_f32_m(pg32, svmax_f32_m(pg32, f0, vmin), vmax));
            svst1_vnum_f32(p_out1, dst_ptr, 1,
                           svmin_f32_m(pg32, svmax_f32_m(pg32, f1, vmin), vmax));
          }
        }
      }
      continue;
    }

    // Full 2VL x 2VL path using ZA0..ZA3.
    const uint8_t* rhs_block = (const uint8_t*)rhs_packed;
    for (size_t n_idx = 0; n_idx < n;
         n_idx += nr, rhs_block += rhs_block_stride) {
      svzero_za();

      const int8_t* a_ptr = (const int8_t*)lhs_block;
      const int8_t* w_ptr = (const int8_t*)rhs_block;
      // k_internal is a multiple of 32: unroll 2x k_group (32 k-elements/iter).
      for (size_t k_idx = 0; k_idx < k_internal; k_idx += 32) {
        const svint8_t vw0 = svld1_vnum_s8(pg8, w_ptr, 0);
        const svint8_t vw1 = svld1_vnum_s8(pg8, w_ptr, 1);
        const svint8_t vw2 = svld1_vnum_s8(pg8, w_ptr, 2);
        const svint8_t vw3 = svld1_vnum_s8(pg8, w_ptr, 3);
        w_ptr += 4 * svl_b;

        // First 16 k-elements (vw0, vw1)
        {
          const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 0);
          const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 1);
          const svint8_t vb0 = svlsl_n_s8_x(pg8, vw0, 6);
          const svint8_t vb1 = svlsl_n_s8_x(pg8, vw1, 6);
          svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
          svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
          svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
          svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
        }
        {
          const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 2);
          const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 3);
          const svint8_t vb0 =
              svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw0, 4), vmask_c0);
          const svint8_t vb1 =
              svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw1, 4), vmask_c0);
          svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
          svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
          svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
          svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
        }
        {
          const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 4);
          const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 5);
          const svint8_t vb0 =
              svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw0, 2), vmask_c0);
          const svint8_t vb1 =
              svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw1, 2), vmask_c0);
          svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
          svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
          svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
          svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
        }
        {
          const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 6);
          const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 7);
          const svint8_t vb0 = svand_s8_x(pg8, vw0, vmask_c0);
          const svint8_t vb1 = svand_s8_x(pg8, vw1, vmask_c0);
          svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
          svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
          svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
          svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
        }
        a_ptr += 8 * svl_b;

        // Second 16 k-elements (vw2, vw3)
        {
          const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 0);
          const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 1);
          const svint8_t vb0 = svlsl_n_s8_x(pg8, vw2, 6);
          const svint8_t vb1 = svlsl_n_s8_x(pg8, vw3, 6);
          svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
          svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
          svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
          svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
        }
        {
          const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 2);
          const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 3);
          const svint8_t vb0 =
              svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw2, 4), vmask_c0);
          const svint8_t vb1 =
              svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw3, 4), vmask_c0);
          svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
          svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
          svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
          svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
        }
        {
          const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 4);
          const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 5);
          const svint8_t vb0 =
              svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw2, 2), vmask_c0);
          const svint8_t vb1 =
              svand_s8_x(pg8, svlsl_n_s8_x(pg8, vw3, 2), vmask_c0);
          svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
          svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
          svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
          svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
        }
        {
          const svint8_t va0 = svld1_vnum_s8(pg8, a_ptr, 6);
          const svint8_t va1 = svld1_vnum_s8(pg8, a_ptr, 7);
          const svint8_t vb0 = svand_s8_x(pg8, vw2, vmask_c0);
          const svint8_t vb1 = svand_s8_x(pg8, vw3, vmask_c0);
          svmopa_za32_s8_m(0, pg8, pg8, va0, vb0);
          svmopa_za32_s8_m(1, pg8, pg8, va0, vb1);
          svmopa_za32_s8_m(2, pg8, pg8, va1, vb0);
          svmopa_za32_s8_m(3, pg8, pg8, va1, vb1);
        }
        a_ptr += 8 * svl_b;
        __asm__("" : "+r"(a_ptr), "+r"(w_ptr));
      }

      const int32_t* rhs_sums = (const int32_t*)(rhs_block + rhs_weight_bytes);
      const float* rhs_scales = (const float*)(rhs_sums + nr);
      const float* rhs_biases = rhs_scales + nr;

      const svint32_t vrsum0 = svld1_vnum_s32(pg32, rhs_sums, 0);
      const svint32_t vrsum1 = svld1_vnum_s32(pg32, rhs_sums, 1);
      const svfloat32_t vrscale0 = svld1_vnum_f32(pg32, rhs_scales, 0);
      const svfloat32_t vrscale1 = svld1_vnum_f32(pg32, rhs_scales, 1);
      const svfloat32_t vrbias0 = svld1_vnum_f32(pg32, rhs_biases, 0);
      const svfloat32_t vrbias1 = svld1_vnum_f32(pg32, rhs_biases, 1);

      const size_t n_rem = n - n_idx;
      const svbool_t p_out0 = svwhilelt_b32_u64(0 * vl, n_rem);
      const svbool_t p_out1 = svwhilelt_b32_u64(1 * vl, n_rem);

      // Top vl rows from ZA0, ZA1.
      for (size_t row = 0; row < vl; row += 2) {
        const svint32_t vzp0 = svdup_n_s32(lhs_neg_zps[row]);
        const svint32_t vzp1 = svdup_n_s32(lhs_neg_zps[row + 1]);
        const svfloat32_t vs0 = svdup_n_f32(lhs_scales[row]);
        const svfloat32_t vs1 = svdup_n_f32(lhs_scales[row + 1]);

        svint32_t a0 = svread_hor_za32_s32_m(svundef_s32(), pg32, 0, row);
        svint32_t a1 = svread_hor_za32_s32_m(svundef_s32(), pg32, 1, row);
        svint32_t b0 = svread_hor_za32_s32_m(svundef_s32(), pg32, 0, row + 1);
        svint32_t b1 = svread_hor_za32_s32_m(svundef_s32(), pg32, 1, row + 1);

        a0 = svmla_s32_m(pg32, a0, vrsum0, vzp0);
        a1 = svmla_s32_m(pg32, a1, vrsum1, vzp0);
        b0 = svmla_s32_m(pg32, b0, vrsum0, vzp1);
        b1 = svmla_s32_m(pg32, b1, vrsum1, vzp1);

        svfloat32_t af0 = svmla_f32_m(pg32, vrbias0, svcvt_f32_s32_x(pg32, a0),
                                      svmul_f32_x(pg32, vs0, vrscale0));
        svfloat32_t af1 = svmla_f32_m(pg32, vrbias1, svcvt_f32_s32_x(pg32, a1),
                                      svmul_f32_x(pg32, vs0, vrscale1));
        svfloat32_t bf0 = svmla_f32_m(pg32, vrbias0, svcvt_f32_s32_x(pg32, b0),
                                      svmul_f32_x(pg32, vs1, vrscale0));
        svfloat32_t bf1 = svmla_f32_m(pg32, vrbias1, svcvt_f32_s32_x(pg32, b1),
                                      svmul_f32_x(pg32, vs1, vrscale1));

        float* dst0 =
            (float*)((uintptr_t)dst + (m_idx + row) * dst_stride_row) + n_idx;
        float* dst1 =
            (float*)((uintptr_t)dst + (m_idx + row + 1) * dst_stride_row) +
            n_idx;
        svst1_vnum_f32(p_out0, dst0, 0,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, af0, vmin), vmax));
        svst1_vnum_f32(p_out1, dst0, 1,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, af1, vmin), vmax));
        svst1_vnum_f32(p_out0, dst1, 0,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, bf0, vmin), vmax));
        svst1_vnum_f32(p_out1, dst1, 1,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, bf1, vmin), vmax));
      }

      // Bottom m_rem - vl rows from ZA2, ZA3.
      const size_t bot_rows = m_rem - vl;
      size_t row = 0;
      for (; row + 2 <= bot_rows; row += 2) {
        const svint32_t vzp0 = svdup_n_s32(lhs_neg_zps[vl + row]);
        const svint32_t vzp1 = svdup_n_s32(lhs_neg_zps[vl + row + 1]);
        const svfloat32_t vs0 = svdup_n_f32(lhs_scales[vl + row]);
        const svfloat32_t vs1 = svdup_n_f32(lhs_scales[vl + row + 1]);

        svint32_t a0 = svread_hor_za32_s32_m(svundef_s32(), pg32, 2, row);
        svint32_t a1 = svread_hor_za32_s32_m(svundef_s32(), pg32, 3, row);
        svint32_t b0 = svread_hor_za32_s32_m(svundef_s32(), pg32, 2, row + 1);
        svint32_t b1 = svread_hor_za32_s32_m(svundef_s32(), pg32, 3, row + 1);

        a0 = svmla_s32_m(pg32, a0, vrsum0, vzp0);
        a1 = svmla_s32_m(pg32, a1, vrsum1, vzp0);
        b0 = svmla_s32_m(pg32, b0, vrsum0, vzp1);
        b1 = svmla_s32_m(pg32, b1, vrsum1, vzp1);

        svfloat32_t af0 = svmla_f32_m(pg32, vrbias0, svcvt_f32_s32_x(pg32, a0),
                                      svmul_f32_x(pg32, vs0, vrscale0));
        svfloat32_t af1 = svmla_f32_m(pg32, vrbias1, svcvt_f32_s32_x(pg32, a1),
                                      svmul_f32_x(pg32, vs0, vrscale1));
        svfloat32_t bf0 = svmla_f32_m(pg32, vrbias0, svcvt_f32_s32_x(pg32, b0),
                                      svmul_f32_x(pg32, vs1, vrscale0));
        svfloat32_t bf1 = svmla_f32_m(pg32, vrbias1, svcvt_f32_s32_x(pg32, b1),
                                      svmul_f32_x(pg32, vs1, vrscale1));

        float* dst0 =
            (float*)((uintptr_t)dst + (m_idx + vl + row) * dst_stride_row) +
            n_idx;
        float* dst1 =
            (float*)((uintptr_t)dst + (m_idx + vl + row + 1) * dst_stride_row) +
            n_idx;
        svst1_vnum_f32(p_out0, dst0, 0,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, af0, vmin), vmax));
        svst1_vnum_f32(p_out1, dst0, 1,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, af1, vmin), vmax));
        svst1_vnum_f32(p_out0, dst1, 0,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, bf0, vmin), vmax));
        svst1_vnum_f32(p_out1, dst1, 1,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, bf1, vmin), vmax));
      }
      if (row < bot_rows) {
        const svint32_t vzp = svdup_n_s32(lhs_neg_zps[vl + row]);
        const svfloat32_t vs = svdup_n_f32(lhs_scales[vl + row]);

        svint32_t a0 = svread_hor_za32_s32_m(svundef_s32(), pg32, 2, row);
        svint32_t a1 = svread_hor_za32_s32_m(svundef_s32(), pg32, 3, row);
        a0 = svmla_s32_m(pg32, a0, vrsum0, vzp);
        a1 = svmla_s32_m(pg32, a1, vrsum1, vzp);

        svfloat32_t af0 = svmla_f32_m(pg32, vrbias0, svcvt_f32_s32_x(pg32, a0),
                                      svmul_f32_x(pg32, vs, vrscale0));
        svfloat32_t af1 = svmla_f32_m(pg32, vrbias1, svcvt_f32_s32_x(pg32, a1),
                                      svmul_f32_x(pg32, vs, vrscale1));

        float* dst0 =
            (float*)((uintptr_t)dst + (m_idx + vl + row) * dst_stride_row) +
            n_idx;
        svst1_vnum_f32(p_out0, dst0, 0,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, af0, vmin), vmax));
        svst1_vnum_f32(p_out1, dst0, 1,
                       svmin_f32_m(pg32, svmax_f32_m(pg32, af1, vmin), vmax));
      }
    }
  }
}

void xnn_qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme(
    size_t m, size_t n, size_t k, const void* lhs_packed,
    const void* rhs_packed, float* dst, size_t dst_stride_row,
    size_t dst_stride_col, struct xnn_f32_minmax_params* minmax_params) {
  (void)dst_stride_col;
  if (m == 0 || n == 0) {
    return;
  }
  qp8_f32_qc2w_gemm_32x32c4_sme_impl(
      m, n, k, lhs_packed, rhs_packed, dst, dst_stride_row,
      minmax_params->scalar.min, minmax_params->scalar.max);
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
