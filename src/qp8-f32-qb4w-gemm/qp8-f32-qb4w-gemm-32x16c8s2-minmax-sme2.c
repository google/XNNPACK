// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
#include <arm_sme.h>
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"

size_t xnn_qp8_f32_qb4w_gemm_minmax_ukernel_32x16c8s2__sme2_get_mr(void) {
  return 2 * svcntsw();
}

size_t xnn_qp8_f32_qb4w_gemm_minmax_ukernel_32x16c8s2__sme2_get_nr(void) {
  return svcntsw();
}

#if defined(__APPLE__)
#define PREFETCH_W_MATRIX
#endif

__arm_locally_streaming __arm_new("za")
static void qp8_f32_qb4w_gemm_32x16c8s2_sme2_impl(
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
#ifdef PREFETCH_W_MATRIX
  const size_t prfm_line_size = 128;
  const size_t prfm_min_w_size = (16 * 1024 * 1024);
#endif
  const size_t vl = svcntw();
  const size_t svl_b = svcntb();
  const size_t mr_packed = 2 * vl;
  const size_t nr = vl;
  const size_t k_rup_32 = ((kc + 31) / 32) * 32;
  const size_t num_blocks = kc / bl;
  const size_t a_block_stride =
      mr_packed * (k_rup_32 * sizeof(int8_t) + sizeof(int32_t) + sizeof(float));
  const size_t w_bl_bytes = nr * (bl / 2);
  const size_t w_scale_bytes = nr * sizeof(uint16_t);
  const size_t w_bl_stride = w_bl_bytes + w_scale_bytes;
  const size_t w_panel_stride =
      num_blocks * w_bl_stride + 2 * nr * sizeof(float);

  const svbool_t pg_8_all = svptrue_b8();
  const svbool_t pg_32_all = svptrue_b32();
  const svcount_t pcnt_8_all = svptrue_c8();
  const svint8_t vmask_f0 = svdup_n_s8((int8_t) 0xF0);
  const svfloat32_t vinv16 = svdup_n_f32(0.0625f);
  const svfloat32_t vmin = svdup_n_f32(min);
  const svfloat32_t vmax = svdup_n_f32(max);

#ifdef PREFETCH_W_MATRIX
  const size_t nc_rup_nr = ((nc + nr - 1) / nr) * nr;
  const size_t total_w_size = (nc_rup_nr / nr) * w_panel_stride;
  const bool need_prfm = (total_w_size > prfm_min_w_size);
  const size_t prfm_dist_size = 16 * (4 * svl_b);
#endif

  for (size_t m_start = 0; m_start < mr; m_start += mr_packed) {
    const size_t m_chunk =
        (mr - m_start < mr_packed) ? (mr - m_start) : mr_packed;
    const uint8_t* a0 =
        (const uint8_t*) a + (m_start / mr_packed) * a_block_stride;
    const int32_t* a_zp = (const int32_t*) (a0 + mr_packed * k_rup_32);
    const float* a_scale = (const float*) (a_zp + mr_packed);

    if (m_chunk > vl) {
#ifdef PREFETCH_W_MATRIX
      const uint8_t* w_base = (const uint8_t*) w;
      const size_t prfm_end = need_prfm ? total_w_size : 0;
      size_t prfm_pos = 0;
      size_t prfm_acc =
          need_prfm ? ((prfm_dist_size < total_w_size) ? prfm_dist_size
                                                       : total_w_size)
                    : 0;
      for (; prfm_pos < prfm_acc; prfm_pos += prfm_line_size) {
        __builtin_prefetch(w_base + prfm_pos, 0, 2);
      }
#endif
      for (size_t n_start = 0; n_start < nc; n_start += nr) {
        const uint8_t* w_panel =
            (const uint8_t*) w + (n_start / nr) * w_panel_stride;
        const float* w_trailer =
            (const float*) (w_panel + num_blocks * w_bl_stride);

        svzero_za();
        {
          const svfloat32_t vrsum = svld1_f32(pg_32_all, w_trailer);
          const svfloat32_t vzp0 =
              svcvt_f32_s32_x(pg_32_all, svld1_s32(pg_32_all, a_zp));
          const svfloat32_t vzp1 =
              svcvt_f32_s32_x(pg_32_all, svld1_s32(pg_32_all, a_zp + vl));
          svmopa_za32_f32_m(0, pg_32_all, pg_32_all, vzp0, vrsum);
          svmopa_za32_f32_m(1, pg_32_all, pg_32_all, vzp1, vrsum);
        }

        const int8_t* a_inc = (const int8_t*) a0;
        const uint8_t* w_ptr = w_panel;

        if (XNN_LIKELY(vl == 16 && bl == 32 && num_blocks > 0)) {
          svint8x4_t vr = svld1_s8_x4(pcnt_8_all, (const int8_t*) w_ptr);
          svfloat32_t vscale = svmul_f32_x(
              pg_32_all,
              svreinterpret_f32_u32(svlsl_n_u32_x(
                  pg_32_all,
                  svld1uh_u32(pg_32_all,
                              (const uint16_t*) (w_ptr + 4 * svl_b)),
                  16)),
              vinv16);
          w_ptr += w_bl_stride;

          XNN_PRAGMA_CLANG("clang loop unroll(disable)")
          for (size_t b = 0; b < num_blocks; ++b) {
            {
              const svint8_t vr0 = svget4_s8(vr, 0);
              const svint8_t vr1 = svget4_s8(vr, 1);
              const svint8_t vb0_lo = svlsl_n_s8_x(pg_8_all, vr0, 4);
              const svint8_t vb0_hi = svand_s8_x(pg_8_all, vr0, vmask_f0);
              const svint8_t vb1_lo = svlsl_n_s8_x(pg_8_all, vr1, 4);
              const svint8_t vb1_hi = svand_s8_x(pg_8_all, vr1, vmask_f0);
              const svint8x4_t va01 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 0);
              const svint8x4_t va23 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 4);

              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va01, 0), vb0_lo);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va01, 1), vb0_lo);
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va01, 2), vb0_hi);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va01, 3), vb0_hi);

              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va23, 0), vb1_lo);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va23, 1), vb1_lo);
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va23, 2), vb1_hi);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va23, 3), vb1_hi);
            }
            {
              const svint8_t vr2 = svget4_s8(vr, 2);
              const svint8_t vr3 = svget4_s8(vr, 3);
              const svint8_t vb2_lo = svlsl_n_s8_x(pg_8_all, vr2, 4);
              const svint8_t vb2_hi = svand_s8_x(pg_8_all, vr2, vmask_f0);
              const svint8_t vb3_lo = svlsl_n_s8_x(pg_8_all, vr3, 4);
              const svint8_t vb3_hi = svand_s8_x(pg_8_all, vr3, vmask_f0);
              const svint8x4_t va45 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 8);
              const svint8x4_t va67 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 12);
              a_inc += 16 * svl_b;

              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va45, 0), vb2_lo);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va45, 1), vb2_lo);
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va45, 2), vb2_hi);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va45, 3), vb2_hi);

              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va67, 0), vb3_lo);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va67, 1), vb3_lo);
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va67, 2), vb3_hi);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va67, 3), vb3_hi);
            }

            const svfloat32_t vscale_cur = vscale;
            if (XNN_LIKELY(b + 1 < num_blocks)) {
              vr = svld1_s8_x4(pcnt_8_all, (const int8_t*) w_ptr);
              vscale = svmul_f32_x(
                  pg_32_all,
                  svreinterpret_f32_u32(svlsl_n_u32_x(
                      pg_32_all,
                      svld1uh_u32(pg_32_all,
                                  (const uint16_t*) (w_ptr + 4 * svl_b)),
                      16)),
                  vinv16);
              w_ptr += w_bl_stride;
            }
#ifdef PREFETCH_W_MATRIX
            if (prfm_acc < prfm_end) {
              prfm_acc += w_bl_stride;
              if (prfm_acc > prfm_end) prfm_acc = prfm_end;
              for (; prfm_pos < prfm_acc; prfm_pos += prfm_line_size) {
                __builtin_prefetch(w_base + prfm_pos, 0, 2);
              }
            }
#endif
#if !defined(__APPLE__)
            const svint32x2_t i20 = svread_za32_s32_vg1x2(2);
            const svint32x2_t i30 = svread_za32_s32_vg1x2(3);
            const svint32x2_t i21 = svread_za32_s32_vg1x2(6);
            const svint32x2_t i31 = svread_za32_s32_vg1x2(7);
            const svint32x2_t i22 = svread_za32_s32_vg1x2(10);
            const svint32x2_t i32 = svread_za32_s32_vg1x2(11);
            const svint32x2_t i23 = svread_za32_s32_vg1x2(14);
            const svint32x2_t i33 = svread_za32_s32_vg1x2(15);
            svmla_single_za32_f32_vg1x2(0, svcvt_f32_s32_x2(i20), vscale_cur);
            svmla_single_za32_f32_vg1x2(1, svcvt_f32_s32_x2(i30), vscale_cur);
            svmla_single_za32_f32_vg1x2(4, svcvt_f32_s32_x2(i21), vscale_cur);
            svmla_single_za32_f32_vg1x2(5, svcvt_f32_s32_x2(i31), vscale_cur);
            svmla_single_za32_f32_vg1x2(8, svcvt_f32_s32_x2(i22), vscale_cur);
            svmla_single_za32_f32_vg1x2(9, svcvt_f32_s32_x2(i32), vscale_cur);
            svmla_single_za32_f32_vg1x2(12, svcvt_f32_s32_x2(i23), vscale_cur);
            svmla_single_za32_f32_vg1x2(13, svcvt_f32_s32_x2(i33), vscale_cur);

            const svint32x2_t i24 = svread_za32_s32_vg1x2(18);
            const svint32x2_t i34 = svread_za32_s32_vg1x2(19);
            const svint32x2_t i25 = svread_za32_s32_vg1x2(22);
            const svint32x2_t i35 = svread_za32_s32_vg1x2(23);
            const svint32x2_t i26 = svread_za32_s32_vg1x2(26);
            const svint32x2_t i36 = svread_za32_s32_vg1x2(27);
            const svint32x2_t i27 = svread_za32_s32_vg1x2(30);
            const svint32x2_t i37 = svread_za32_s32_vg1x2(31);
            svzero_mask_za(0xCC);
            svmla_single_za32_f32_vg1x2(16, svcvt_f32_s32_x2(i24), vscale_cur);
            svmla_single_za32_f32_vg1x2(17, svcvt_f32_s32_x2(i34), vscale_cur);
            svmla_single_za32_f32_vg1x2(20, svcvt_f32_s32_x2(i25), vscale_cur);
            svmla_single_za32_f32_vg1x2(21, svcvt_f32_s32_x2(i35), vscale_cur);
            svmla_single_za32_f32_vg1x2(24, svcvt_f32_s32_x2(i26), vscale_cur);
            svmla_single_za32_f32_vg1x2(25, svcvt_f32_s32_x2(i36), vscale_cur);
            svmla_single_za32_f32_vg1x2(28, svcvt_f32_s32_x2(i27), vscale_cur);
            svmla_single_za32_f32_vg1x2(29, svcvt_f32_s32_x2(i37), vscale_cur);
#else
            const svint32x4_t i20 = svread_za32_s32_vg1x4(2);
            const svint32x4_t i30 = svread_za32_s32_vg1x4(3);
            const svint32x4_t i21 = svread_za32_s32_vg1x4(6);
            const svint32x4_t i31 = svread_za32_s32_vg1x4(7);
            const svfloat32x4_t f20 = svcvt_f32_s32_x4(i20);
            const svfloat32x4_t f30 = svcvt_f32_s32_x4(i30);
            const svfloat32x4_t f21 = svcvt_f32_s32_x4(i21);
            const svfloat32x4_t f31 = svcvt_f32_s32_x4(i31);
            svmla_single_za32_f32_vg1x4(0, f20, vscale_cur);
            svmla_single_za32_f32_vg1x4(1, f30, vscale_cur);
            svmla_single_za32_f32_vg1x4(4, f21, vscale_cur);
            svmla_single_za32_f32_vg1x4(5, f31, vscale_cur);

            const svint32x4_t i22 = svread_za32_s32_vg1x4(10);
            const svint32x4_t i32 = svread_za32_s32_vg1x4(11);
            const svint32x4_t i23 = svread_za32_s32_vg1x4(14);
            const svint32x4_t i33 = svread_za32_s32_vg1x4(15);
            svzero_mask_za(0xCC);
            const svfloat32x4_t f22 = svcvt_f32_s32_x4(i22);
            const svfloat32x4_t f32 = svcvt_f32_s32_x4(i32);
            const svfloat32x4_t f23 = svcvt_f32_s32_x4(i23);
            const svfloat32x4_t f33 = svcvt_f32_s32_x4(i33);
            svmla_single_za32_f32_vg1x4(8, f22, vscale_cur);
            svmla_single_za32_f32_vg1x4(9, f32, vscale_cur);
            svmla_single_za32_f32_vg1x4(12, f23, vscale_cur);
            svmla_single_za32_f32_vg1x4(13, f33, vscale_cur);
#endif
          }
        } else {
          XNN_PRAGMA_CLANG("clang loop unroll(disable)")
          for (size_t b = 0; b < num_blocks; ++b) {
            const svfloat32_t vscale = svmul_f32_x(
                pg_32_all,
                svreinterpret_f32_u32(svlsl_n_u32_x(
                    pg_32_all,
                    svld1uh_u32(pg_32_all,
                                (const uint16_t*) (w_ptr + w_bl_bytes)),
                    16)),
                vinv16);
            size_t k_left = bl;
            while (k_left > 0) {
              const size_t k_step = (k_left < 65536) ? k_left : 65536;
              XNN_PRAGMA_CLANG("clang loop unroll(disable)")
              for (size_t k_in = 0; k_in < k_step; k_in += 32) {
                const svint8x4_t vr =
                    svld1_s8_x4(pcnt_8_all, (const int8_t*) w_ptr);
                w_ptr += 4 * svl_b;
#ifdef PREFETCH_W_MATRIX
                if (prfm_acc < prfm_end) {
                  prfm_acc += 4 * svl_b;
                  if (prfm_acc > prfm_end) prfm_acc = prfm_end;
                  for (; prfm_pos < prfm_acc; prfm_pos += prfm_line_size) {
                    __builtin_prefetch(w_base + prfm_pos, 0, 2);
                  }
                }
#endif
                {
                  const svint8_t vr0 = svget4_s8(vr, 0);
                  const svint8_t vr1 = svget4_s8(vr, 1);
                  const svint8_t vb0_lo = svlsl_n_s8_x(pg_8_all, vr0, 4);
                  const svint8_t vb0_hi = svand_s8_x(pg_8_all, vr0, vmask_f0);
                  const svint8_t vb1_lo = svlsl_n_s8_x(pg_8_all, vr1, 4);
                  const svint8_t vb1_hi = svand_s8_x(pg_8_all, vr1, vmask_f0);
                  const svint8x4_t va01 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 0);
                  const svint8x4_t va23 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 4);
                  svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va01, 0), vb0_lo);
                  svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va01, 1), vb0_lo);
                  svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va01, 2), vb0_hi);
                  svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va01, 3), vb0_hi);
                  svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va23, 0), vb1_lo);
                  svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va23, 1), vb1_lo);
                  svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va23, 2), vb1_hi);
                  svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va23, 3), vb1_hi);
                }
                {
                  const svint8_t vr2 = svget4_s8(vr, 2);
                  const svint8_t vr3 = svget4_s8(vr, 3);
                  const svint8_t vb2_lo = svlsl_n_s8_x(pg_8_all, vr2, 4);
                  const svint8_t vb2_hi = svand_s8_x(pg_8_all, vr2, vmask_f0);
                  const svint8_t vb3_lo = svlsl_n_s8_x(pg_8_all, vr3, 4);
                  const svint8_t vb3_hi = svand_s8_x(pg_8_all, vr3, vmask_f0);
                  const svint8x4_t va45 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 8);
                  const svint8x4_t va67 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 12);
                  a_inc += 16 * svl_b;
                  svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va45, 0), vb2_lo);
                  svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va45, 1), vb2_lo);
                  svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va45, 2), vb2_hi);
                  svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va45, 3), vb2_hi);
                  svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va67, 0), vb3_lo);
                  svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va67, 1), vb3_lo);
                  svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va67, 2), vb3_hi);
                  svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va67, 3), vb3_hi);
                }
              }
              if (XNN_LIKELY(vl == 16)) {
#if !defined(__APPLE__)
                const svint32x2_t i20 = svread_za32_s32_vg1x2(2);
                const svint32x2_t i30 = svread_za32_s32_vg1x2(3);
                const svint32x2_t i21 = svread_za32_s32_vg1x2(6);
                const svint32x2_t i31 = svread_za32_s32_vg1x2(7);
                const svint32x2_t i22 = svread_za32_s32_vg1x2(10);
                const svint32x2_t i32 = svread_za32_s32_vg1x2(11);
                const svint32x2_t i23 = svread_za32_s32_vg1x2(14);
                const svint32x2_t i33 = svread_za32_s32_vg1x2(15);
                svmla_single_za32_f32_vg1x2(0, svcvt_f32_s32_x2(i20), vscale);
                svmla_single_za32_f32_vg1x2(1, svcvt_f32_s32_x2(i30), vscale);
                svmla_single_za32_f32_vg1x2(4, svcvt_f32_s32_x2(i21), vscale);
                svmla_single_za32_f32_vg1x2(5, svcvt_f32_s32_x2(i31), vscale);
                svmla_single_za32_f32_vg1x2(8, svcvt_f32_s32_x2(i22), vscale);
                svmla_single_za32_f32_vg1x2(9, svcvt_f32_s32_x2(i32), vscale);
                svmla_single_za32_f32_vg1x2(12, svcvt_f32_s32_x2(i23), vscale);
                svmla_single_za32_f32_vg1x2(13, svcvt_f32_s32_x2(i33), vscale);

                const svint32x2_t i24 = svread_za32_s32_vg1x2(18);
                const svint32x2_t i34 = svread_za32_s32_vg1x2(19);
                const svint32x2_t i25 = svread_za32_s32_vg1x2(22);
                const svint32x2_t i35 = svread_za32_s32_vg1x2(23);
                const svint32x2_t i26 = svread_za32_s32_vg1x2(26);
                const svint32x2_t i36 = svread_za32_s32_vg1x2(27);
                const svint32x2_t i27 = svread_za32_s32_vg1x2(30);
                const svint32x2_t i37 = svread_za32_s32_vg1x2(31);
                svzero_mask_za(0xCC);
                svmla_single_za32_f32_vg1x2(16, svcvt_f32_s32_x2(i24), vscale);
                svmla_single_za32_f32_vg1x2(17, svcvt_f32_s32_x2(i34), vscale);
                svmla_single_za32_f32_vg1x2(20, svcvt_f32_s32_x2(i25), vscale);
                svmla_single_za32_f32_vg1x2(21, svcvt_f32_s32_x2(i35), vscale);
                svmla_single_za32_f32_vg1x2(24, svcvt_f32_s32_x2(i26), vscale);
                svmla_single_za32_f32_vg1x2(25, svcvt_f32_s32_x2(i36), vscale);
                svmla_single_za32_f32_vg1x2(28, svcvt_f32_s32_x2(i27), vscale);
                svmla_single_za32_f32_vg1x2(29, svcvt_f32_s32_x2(i37), vscale);
#else
                const svint32x4_t i20 = svread_za32_s32_vg1x4(2);
                const svint32x4_t i30 = svread_za32_s32_vg1x4(3);
                const svint32x4_t i21 = svread_za32_s32_vg1x4(6);
                const svint32x4_t i31 = svread_za32_s32_vg1x4(7);
                const svfloat32x4_t f20 = svcvt_f32_s32_x4(i20);
                const svfloat32x4_t f30 = svcvt_f32_s32_x4(i30);
                const svfloat32x4_t f21 = svcvt_f32_s32_x4(i21);
                const svfloat32x4_t f31 = svcvt_f32_s32_x4(i31);
                svmla_single_za32_f32_vg1x4(0, f20, vscale);
                svmla_single_za32_f32_vg1x4(1, f30, vscale);
                svmla_single_za32_f32_vg1x4(4, f21, vscale);
                svmla_single_za32_f32_vg1x4(5, f31, vscale);

                const svint32x4_t i22 = svread_za32_s32_vg1x4(10);
                const svint32x4_t i32 = svread_za32_s32_vg1x4(11);
                const svint32x4_t i23 = svread_za32_s32_vg1x4(14);
                const svint32x4_t i33 = svread_za32_s32_vg1x4(15);
                svzero_mask_za(0xCC);
                const svfloat32x4_t f22 = svcvt_f32_s32_x4(i22);
                const svfloat32x4_t f32 = svcvt_f32_s32_x4(i32);
                const svfloat32x4_t f23 = svcvt_f32_s32_x4(i23);
                const svfloat32x4_t f33 = svcvt_f32_s32_x4(i33);
                svmla_single_za32_f32_vg1x4(8, f22, vscale);
                svmla_single_za32_f32_vg1x4(9, f32, vscale);
                svmla_single_za32_f32_vg1x4(12, f23, vscale);
                svmla_single_za32_f32_vg1x4(13, f33, vscale);
#endif
              } else {
#if !defined(__APPLE__)
                const size_t vl_half = vl / 2;
                XNN_PRAGMA_CLANG("clang loop unroll(disable)")
                for (size_t r = 0; r < vl_half; ++r) {
                  const uint32_t base = (uint32_t) (4 * r);
                  const svint32x2_t i2 = svread_za32_s32_vg1x2(base + 2);
                  const svint32x2_t i3 = svread_za32_s32_vg1x2(base + 3);
                  svmla_single_za32_f32_vg1x2(base + 0, svcvt_f32_s32_x2(i2),
                                              vscale);
                  svmla_single_za32_f32_vg1x2(base + 1, svcvt_f32_s32_x2(i3),
                                              vscale);
                }
#else
                const size_t vl_quarter = vl / 4;
                XNN_PRAGMA_CLANG("clang loop unroll(disable)")
                for (size_t r = 0; r < vl_quarter; ++r) {
                  const uint32_t base = (uint32_t) (4 * r);
                  const svint32x4_t i2 = svread_za32_s32_vg1x4(base + 2);
                  const svint32x4_t i3 = svread_za32_s32_vg1x4(base + 3);
                  svmla_single_za32_f32_vg1x4(base + 0, svcvt_f32_s32_x4(i2),
                                              vscale);
                  svmla_single_za32_f32_vg1x4(base + 1, svcvt_f32_s32_x4(i3),
                                              vscale);
                }
#endif
                svzero_mask_za(0xCC);
              }
              k_left -= k_step;
            }
            w_ptr += w_scale_bytes;
#ifdef PREFETCH_W_MATRIX
            if (prfm_acc < prfm_end) {
              prfm_acc += w_scale_bytes;
              if (prfm_acc > prfm_end) prfm_acc = prfm_end;
              for (; prfm_pos < prfm_acc; prfm_pos += prfm_line_size) {
                __builtin_prefetch(w_base + prfm_pos, 0, 2);
              }
            }
#endif
          }
        }

#ifdef PREFETCH_W_MATRIX
        if (prfm_acc < prfm_end) {
          prfm_acc += 2 * nr * sizeof(float);
          if (prfm_acc > prfm_end) prfm_acc = prfm_end;
          for (; prfm_pos < prfm_acc; prfm_pos += prfm_line_size) {
            __builtin_prefetch(w_base + prfm_pos, 0, 2);
          }
        }
#endif
        const svfloat32_t vbias = svld1_f32(pg_32_all, w_trailer + vl);
        const svbool_t pn = svwhilelt_b32_u64(n_start, nc);

        uint8_t* c_inc =
            (uint8_t*) c + m_start * cm_stride + n_start * sizeof(float);
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t r = 0; r < vl; r += 4) {
          const svfloat32_t vs0 = svld1rq_f32(pg_32_all, a_scale + r);
          const svfloat32x4_t z0 = svread_hor_za32_f32_vg4(0, (uint32_t) r);
          const svfloat32x4_t c0 = svclamp_single_f32_x4(
              svcreate4_f32(
                  svmla_lane_f32(vbias, svget4_f32(z0, 0), vs0, 0),
                  svmla_lane_f32(vbias, svget4_f32(z0, 1), vs0, 1),
                  svmla_lane_f32(vbias, svget4_f32(z0, 2), vs0, 2),
                  svmla_lane_f32(vbias, svget4_f32(z0, 3), vs0, 3)),
              vmin, vmax);
          svst1_f32(pn, (float*) (c_inc + 0 * cm_stride), svget4_f32(c0, 0));
          svst1_f32(pn, (float*) (c_inc + 1 * cm_stride), svget4_f32(c0, 1));
          svst1_f32(pn, (float*) (c_inc + 2 * cm_stride), svget4_f32(c0, 2));
          svst1_f32(pn, (float*) (c_inc + 3 * cm_stride), svget4_f32(c0, 3));
          c_inc += 4 * cm_stride;
        }
        const size_t m_lower = m_chunk - vl;
        size_t r1 = 0;
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (; r1 + 4 <= m_lower; r1 += 4) {
          const svfloat32_t vs1 = svld1rq_f32(pg_32_all, a_scale + vl + r1);
          const svfloat32x4_t z1 = svread_hor_za32_f32_vg4(1, (uint32_t) r1);
          const svfloat32x4_t c1 = svclamp_single_f32_x4(
              svcreate4_f32(
                  svmla_lane_f32(vbias, svget4_f32(z1, 0), vs1, 0),
                  svmla_lane_f32(vbias, svget4_f32(z1, 1), vs1, 1),
                  svmla_lane_f32(vbias, svget4_f32(z1, 2), vs1, 2),
                  svmla_lane_f32(vbias, svget4_f32(z1, 3), vs1, 3)),
              vmin, vmax);
          svst1_f32(pn, (float*) (c_inc + 0 * cm_stride), svget4_f32(c1, 0));
          svst1_f32(pn, (float*) (c_inc + 1 * cm_stride), svget4_f32(c1, 1));
          svst1_f32(pn, (float*) (c_inc + 2 * cm_stride), svget4_f32(c1, 2));
          svst1_f32(pn, (float*) (c_inc + 3 * cm_stride), svget4_f32(c1, 3));
          c_inc += 4 * cm_stride;
        }
        for (; r1 < m_lower; ++r1) {
          svfloat32_t v1 = svread_hor_za32_f32_m(
              svundef_f32(), pg_32_all, 1, (uint32_t) r1);
          v1 = svmla_f32_x(
              pg_32_all, vbias, v1, svdup_n_f32(a_scale[vl + r1]));
          svst1_f32(pn, (float*) c_inc, svclamp_f32(v1, vmin, vmax));
          c_inc += cm_stride;
        }
      }
    } else {
      size_t n_start = 0;
      for (; n_start + nr < nc; n_start += 2 * nr) {
        const uint8_t* w0 =
            (const uint8_t*) w + (n_start / nr) * w_panel_stride;
        const uint8_t* w1 = w0 + w_panel_stride;
        const float* w_trailer0 =
            (const float*) (w0 + num_blocks * w_bl_stride);
        const float* w_trailer1 =
            (const float*) (w1 + num_blocks * w_bl_stride);

        svzero_za();
        {
          const svfloat32_t vzp0 =
              svcvt_f32_s32_x(pg_32_all, svld1_s32(pg_32_all, a_zp));
          svmopa_za32_f32_m(0, pg_32_all, pg_32_all, vzp0,
                            svld1_f32(pg_32_all, w_trailer0));
          svmopa_za32_f32_m(1, pg_32_all, pg_32_all, vzp0,
                            svld1_f32(pg_32_all, w_trailer1));
        }

        const int8_t* a_inc = (const int8_t*) a0;
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t b = 0; b < num_blocks; ++b) {
          const svfloat32_t vscale0 = svmul_f32_x(
              pg_32_all,
              svreinterpret_f32_u32(svlsl_n_u32_x(
                  pg_32_all,
                  svld1uh_u32(pg_32_all,
                              (const uint16_t*) (w0 + w_bl_bytes)),
                  16)),
              vinv16);
          const svfloat32_t vscale1 = svmul_f32_x(
              pg_32_all,
              svreinterpret_f32_u32(svlsl_n_u32_x(
                  pg_32_all,
                  svld1uh_u32(pg_32_all,
                              (const uint16_t*) (w1 + w_bl_bytes)),
                  16)),
              vinv16);

          size_t k_left = bl;
          while (k_left > 0) {
            const size_t k_step = (k_left < 65536) ? k_left : 65536;
            XNN_PRAGMA_CLANG("clang loop unroll(disable)")
            for (size_t k_in = 0; k_in < k_step; k_in += 32) {
              const svint8x4_t vr0 = svld1_s8_x4(pcnt_8_all, (const int8_t*) w0);
              const svint8x4_t vr1 = svld1_s8_x4(pcnt_8_all, (const int8_t*) w1);
              w0 += 4 * svl_b;
              w1 += 4 * svl_b;

              {
                const svint8_t b0 = svget4_s8(vr0, 0);
                const svint8_t b1 = svget4_s8(vr1, 0);
                const svint8x4_t va01 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 0);
                svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va01, 0),
                                 svlsl_n_s8_x(pg_8_all, b0, 4));
                svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va01, 0),
                                 svlsl_n_s8_x(pg_8_all, b1, 4));
                svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va01, 2),
                                 svand_s8_x(pg_8_all, b0, vmask_f0));
                svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va01, 2),
                                 svand_s8_x(pg_8_all, b1, vmask_f0));
              }
              {
                const svint8_t b0 = svget4_s8(vr0, 1);
                const svint8_t b1 = svget4_s8(vr1, 1);
                const svint8x4_t va23 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 4);
                svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va23, 0),
                                 svlsl_n_s8_x(pg_8_all, b0, 4));
                svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va23, 0),
                                 svlsl_n_s8_x(pg_8_all, b1, 4));
                svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va23, 2),
                                 svand_s8_x(pg_8_all, b0, vmask_f0));
                svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va23, 2),
                                 svand_s8_x(pg_8_all, b1, vmask_f0));
              }
              {
                const svint8_t b0 = svget4_s8(vr0, 2);
                const svint8_t b1 = svget4_s8(vr1, 2);
                const svint8x4_t va45 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 8);
                svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va45, 0),
                                 svlsl_n_s8_x(pg_8_all, b0, 4));
                svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va45, 0),
                                 svlsl_n_s8_x(pg_8_all, b1, 4));
                svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va45, 2),
                                 svand_s8_x(pg_8_all, b0, vmask_f0));
                svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va45, 2),
                                 svand_s8_x(pg_8_all, b1, vmask_f0));
              }
              {
                const svint8_t b0 = svget4_s8(vr0, 3);
                const svint8_t b1 = svget4_s8(vr1, 3);
                const svint8x4_t va67 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 12);
                a_inc += 16 * svl_b;
                svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va67, 0),
                                 svlsl_n_s8_x(pg_8_all, b0, 4));
                svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va67, 0),
                                 svlsl_n_s8_x(pg_8_all, b1, 4));
                svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va67, 2),
                                 svand_s8_x(pg_8_all, b0, vmask_f0));
                svmopa_za32_s8_m(3, pg_8_all, pg_8_all, svget4_s8(va67, 2),
                                 svand_s8_x(pg_8_all, b1, vmask_f0));
              }
            }
#if !defined(__APPLE__)
            const size_t vl_half = vl / 2;
            XNN_PRAGMA_CLANG("clang loop unroll(disable)")
            for (size_t r = 0; r < vl_half; ++r) {
              const uint32_t base = (uint32_t) (4 * r);
              const svint32x2_t i2 = svread_za32_s32_vg1x2(base + 2);
              const svint32x2_t i3 = svread_za32_s32_vg1x2(base + 3);
              svmla_single_za32_f32_vg1x2(base + 0, svcvt_f32_s32_x2(i2),
                                          vscale0);
              svmla_single_za32_f32_vg1x2(base + 1, svcvt_f32_s32_x2(i3),
                                          vscale1);
            }
#else
            const size_t vl_quarter = vl / 4;
            XNN_PRAGMA_CLANG("clang loop unroll(disable)")
            for (size_t r = 0; r < vl_quarter; ++r) {
              const uint32_t base = (uint32_t) (4 * r);
              const svint32x4_t i2 = svread_za32_s32_vg1x4(base + 2);
              const svint32x4_t i3 = svread_za32_s32_vg1x4(base + 3);
              svmla_single_za32_f32_vg1x4(base + 0, svcvt_f32_s32_x4(i2),
                                          vscale0);
              svmla_single_za32_f32_vg1x4(base + 1, svcvt_f32_s32_x4(i3),
                                          vscale1);
            }
#endif
            svzero_mask_za(0xCC);
            k_left -= k_step;
          }
          w0 += w_scale_bytes;
          w1 += w_scale_bytes;
        }

        const svfloat32_t vbias0 = svld1_f32(pg_32_all, w_trailer0 + vl);
        const svfloat32_t vbias1 = svld1_f32(pg_32_all, w_trailer1 + vl);
        const svbool_t pn0 = svwhilelt_b32_u64(n_start, nc);
        const svbool_t pn1 = svwhilelt_b32_u64(n_start + nr, nc);

        uint8_t* c_inc =
            (uint8_t*) c + m_start * cm_stride + n_start * sizeof(float);
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t r = 0; r < m_chunk; ++r) {
          const svfloat32_t va_scale = svdup_n_f32(a_scale[r]);
          svfloat32_t v0 = svread_hor_za32_f32_m(
              svundef_f32(), pg_32_all, 0, (uint32_t) r);
          svfloat32_t v1 = svread_hor_za32_f32_m(
              svundef_f32(), pg_32_all, 1, (uint32_t) r);
          v0 = svmla_f32_x(pg_32_all, vbias0, v0, va_scale);
          v1 = svmla_f32_x(pg_32_all, vbias1, v1, va_scale);
          svst1_f32(pn0, (float*) c_inc, svclamp_f32(v0, vmin, vmax));
          svst1_f32(pn1, (float*) c_inc + vl, svclamp_f32(v1, vmin, vmax));
          c_inc += cm_stride;
        }
      }

      if (n_start < nc) {
        const uint8_t* w_ptr =
            (const uint8_t*) w + (n_start / nr) * w_panel_stride;
        const float* w_trailer =
            (const float*) (w_ptr + num_blocks * w_bl_stride);

        svzero_za();
        {
          const svfloat32_t vzp0 =
              svcvt_f32_s32_x(pg_32_all, svld1_s32(pg_32_all, a_zp));
          svmopa_za32_f32_m(0, pg_32_all, pg_32_all, vzp0,
                            svld1_f32(pg_32_all, w_trailer));
        }

        const int8_t* a_inc = (const int8_t*) a0;
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t b = 0; b < num_blocks; ++b) {
          const svfloat32_t vscale = svmul_f32_x(
              pg_32_all,
              svreinterpret_f32_u32(svlsl_n_u32_x(
                  pg_32_all,
                  svld1uh_u32(pg_32_all,
                              (const uint16_t*) (w_ptr + w_bl_bytes)),
                  16)),
              vinv16);

          size_t k_left = bl;
          while (k_left > 0) {
            const size_t k_step = (k_left < 65536) ? k_left : 65536;
            XNN_PRAGMA_CLANG("clang loop unroll(disable)")
            for (size_t k_in = 0; k_in < k_step; k_in += 32) {
              const svint8x4_t vr =
                  svld1_s8_x4(pcnt_8_all, (const int8_t*) w_ptr);
              w_ptr += 4 * svl_b;
              const svint8x4_t va01 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 0);
              const svint8x4_t va23 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 4);
              const svint8x4_t va45 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 8);
              const svint8x4_t va67 = svld1_vnum_s8_x4(pcnt_8_all, a_inc, 12);
              a_inc += 16 * svl_b;

              const svint8_t vr0 = svget4_s8(vr, 0);
              const svint8_t vr1 = svget4_s8(vr, 1);
              const svint8_t vr2 = svget4_s8(vr, 2);
              const svint8_t vr3 = svget4_s8(vr, 3);

              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va01, 0),
                               svlsl_n_s8_x(pg_8_all, vr0, 4));
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va01, 2),
                               svand_s8_x(pg_8_all, vr0, vmask_f0));
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va23, 0),
                               svlsl_n_s8_x(pg_8_all, vr1, 4));
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va23, 2),
                               svand_s8_x(pg_8_all, vr1, vmask_f0));
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va45, 0),
                               svlsl_n_s8_x(pg_8_all, vr2, 4));
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va45, 2),
                               svand_s8_x(pg_8_all, vr2, vmask_f0));
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va67, 0),
                               svlsl_n_s8_x(pg_8_all, vr3, 4));
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, svget4_s8(va67, 2),
                               svand_s8_x(pg_8_all, vr3, vmask_f0));
            }
#if !defined(__APPLE__)
            const size_t vl_half = vl / 2;
            XNN_PRAGMA_CLANG("clang loop unroll(disable)")
            for (size_t r = 0; r < vl_half; ++r) {
              const uint32_t base = (uint32_t) (4 * r);
              const svint32x2_t i2 = svread_za32_s32_vg1x2(base + 2);
              svmla_single_za32_f32_vg1x2(base + 0, svcvt_f32_s32_x2(i2),
                                          vscale);
            }
#else
            const size_t vl_quarter = vl / 4;
            XNN_PRAGMA_CLANG("clang loop unroll(disable)")
            for (size_t r = 0; r < vl_quarter; ++r) {
              const uint32_t base = (uint32_t) (4 * r);
              const svint32x4_t i2 = svread_za32_s32_vg1x4(base + 2);
              svmla_single_za32_f32_vg1x4(base + 0, svcvt_f32_s32_x4(i2),
                                          vscale);
            }
#endif
            svzero_mask_za(0x44);
            k_left -= k_step;
          }
          w_ptr += w_scale_bytes;
        }

        const svfloat32_t vbias = svld1_f32(pg_32_all, w_trailer + vl);
        const svbool_t pn = svwhilelt_b32_u64(n_start, nc);

        uint8_t* c_inc =
            (uint8_t*) c + m_start * cm_stride + n_start * sizeof(float);
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t r = 0; r < m_chunk; ++r) {
          svfloat32_t v0 = svread_hor_za32_f32_m(
              svundef_f32(), pg_32_all, 0, (uint32_t) r);
          v0 = svmla_f32_x(pg_32_all, vbias, v0, svdup_n_f32(a_scale[r]));
          svst1_f32(pn, (float*) c_inc, svclamp_f32(v0, vmin, vmax));
          c_inc += cm_stride;
        }
      }
    }
  }
}

void xnn_qp8_f32_qb4w_gemm_minmax_ukernel_32x16c8s2__sme2(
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
  assert(minmax_params->scalar.blocksize != 0);
  assert((minmax_params->scalar.blocksize % 32) == 0);
  assert((kc % minmax_params->scalar.blocksize) == 0);
  qp8_f32_qb4w_gemm_32x16c8s2_sme2_impl(
      mr, nc, kc, minmax_params->scalar.blocksize, a, w, c, cm_stride,
      minmax_params->scalar.min, minmax_params->scalar.max);
}

#ifdef PREFETCH_W_MATRIX
#undef PREFETCH_W_MATRIX
#endif

#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
