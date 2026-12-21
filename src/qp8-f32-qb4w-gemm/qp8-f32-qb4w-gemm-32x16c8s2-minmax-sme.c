// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
#include <arm_sme.h>
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"

size_t xnn_qp8_f32_qb4w_gemm_minmax_ukernel_32x16c8s2__sme_get_mr(void) {
  return 2 * svcntsw();
}

size_t xnn_qp8_f32_qb4w_gemm_minmax_ukernel_32x16c8s2__sme_get_nr(void) {
  return svcntsw();
}

#if !defined(__APPLE__)
__arm_locally_streaming __arm_new("za")
static void qp8_f32_qb4w_gemm_32x16c8s2_sme_zreg_impl(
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
  const size_t svl_b = 64;
  const size_t mr_packed = 32;
  const size_t nr = 16;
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
  const svint8_t vmask_f0 = svdup_n_s8((int8_t) 0xF0);
  const svfloat32_t vinv16 = svdup_n_f32(0.0625f);
  const svfloat32_t vmin = svdup_n_f32(min);
  const svfloat32_t vmax = svdup_n_f32(max);

  for (size_t m_start = 0; m_start < mr; m_start += mr_packed) {
    const size_t m_chunk =
        (mr - m_start < mr_packed) ? (mr - m_start) : mr_packed;
    const uint8_t* a0 =
        (const uint8_t*) a + (m_start / mr_packed) * a_block_stride;
    const int32_t* a_zp = (const int32_t*) (a0 + mr_packed * k_rup_32);
    const float* a_scale = (const float*) (a_zp + mr_packed);
    const size_t num_halves = (m_chunk > 16) ? 2 : 1;

    for (size_t n_start = 0; n_start < nc; n_start += nr) {
      const uint8_t* w_panel =
          (const uint8_t*) w + (n_start / nr) * w_panel_stride;
      const float* w_trailer =
          (const float*) (w_panel + num_blocks * w_bl_stride);
      const svbool_t pn = svwhilelt_b32_u64(n_start, nc);

      for (size_t half = 0; half < num_halves; ++half) {
        const size_t row_base = half * 16;
        const size_t rows =
            (m_chunk - row_base < 16) ? (m_chunk - row_base) : 16;

        const svfloat32_t vrsum = svld1_f32(pg_32_all, w_trailer);
        const svfloat32_t vzp0 = svcvt_f32_s32_x(
            pg_32_all, svld1rq_s32(pg_32_all, a_zp + row_base + 0));
        const svfloat32_t vzp1 = svcvt_f32_s32_x(
            pg_32_all, svld1rq_s32(pg_32_all, a_zp + row_base + 4));
        const svfloat32_t vzp2 = svcvt_f32_s32_x(
            pg_32_all, svld1rq_s32(pg_32_all, a_zp + row_base + 8));
        const svfloat32_t vzp3 = svcvt_f32_s32_x(
            pg_32_all, svld1rq_s32(pg_32_all, a_zp + row_base + 12));

        const svfloat32_t vzero = svdup_n_f32(0.0f);
        svfloat32_t f0 = svmla_lane_f32(vzero, vrsum, vzp0, 0);
        svfloat32_t f1 = svmla_lane_f32(vzero, vrsum, vzp0, 1);
        svfloat32_t f2 = svmla_lane_f32(vzero, vrsum, vzp0, 2);
        svfloat32_t f3 = svmla_lane_f32(vzero, vrsum, vzp0, 3);
        svfloat32_t f4 = svmla_lane_f32(vzero, vrsum, vzp1, 0);
        svfloat32_t f5 = svmla_lane_f32(vzero, vrsum, vzp1, 1);
        svfloat32_t f6 = svmla_lane_f32(vzero, vrsum, vzp1, 2);
        svfloat32_t f7 = svmla_lane_f32(vzero, vrsum, vzp1, 3);
        svfloat32_t f8 = svmla_lane_f32(vzero, vrsum, vzp2, 0);
        svfloat32_t f9 = svmla_lane_f32(vzero, vrsum, vzp2, 1);
        svfloat32_t f10 = svmla_lane_f32(vzero, vrsum, vzp2, 2);
        svfloat32_t f11 = svmla_lane_f32(vzero, vrsum, vzp2, 3);
        svfloat32_t f12 = svmla_lane_f32(vzero, vrsum, vzp3, 0);
        svfloat32_t f13 = svmla_lane_f32(vzero, vrsum, vzp3, 1);
        svfloat32_t f14 = svmla_lane_f32(vzero, vrsum, vzp3, 2);
        svfloat32_t f15 = svmla_lane_f32(vzero, vrsum, vzp3, 3);

        if (XNN_LIKELY(num_blocks > 0)) {
          const int8_t* a_inc = (const int8_t*) a0 + half * svl_b;
          const uint8_t* w_ptr = w_panel;

          if (XNN_LIKELY(bl == 32)) {
            svzero_mask_za(0x11);
            for (int t = 0; t < 4; ++t) {
              const svint8_t vb =
                  svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, t);
              const svint8_t va_lo =
                  svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 0);
              const svint8_t va_hi =
                  svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 2);
              svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va_lo,
                               svlsl_n_s8_x(pg_8_all, vb, 4));
              svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va_hi,
                               svand_s8_x(pg_8_all, vb, vmask_f0));
            }
            svfloat32_t vscale_prev = svmul_f32_x(
                pg_32_all,
                svreinterpret_f32_u32(svlsl_n_u32_x(
                    pg_32_all,
                    svld1uh_u32(pg_32_all,
                                (const uint16_t*) (w_ptr + 4 * svl_b)),
                    16)),
                vinv16);
            w_ptr += w_bl_stride;
            a_inc += 16 * svl_b;

            XNN_PRAGMA_CLANG("clang loop unroll(disable)")
            for (size_t b = 1; b < num_blocks; ++b) {
              if (b & 1) {
                svzero_mask_za(0x22);
                for (int t = 0; t < 4; ++t) {
                  const svint8_t vb =
                      svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, t);
                  const svint8_t va_lo =
                      svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 0);
                  const svint8_t va_hi =
                      svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 2);
                  svmopa_za32_s8_m(1, pg_8_all, pg_8_all, va_lo,
                                   svlsl_n_s8_x(pg_8_all, vb, 4));
                  svmopa_za32_s8_m(1, pg_8_all, pg_8_all, va_hi,
                                   svand_s8_x(pg_8_all, vb, vmask_f0));
                }
                const svfloat32_t vscale_next = svmul_f32_x(
                    pg_32_all,
                    svreinterpret_f32_u32(svlsl_n_u32_x(
                        pg_32_all,
                        svld1uh_u32(pg_32_all,
                                    (const uint16_t*) (w_ptr + 4 * svl_b)),
                        16)),
                    vinv16);
                w_ptr += w_bl_stride;
                a_inc += 16 * svl_b;

                const svint32_t i0 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 0);
                const svint32_t i1 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 1);
                const svint32_t i2 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 2);
                const svint32_t i3 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 3);
                f0 = svmla_f32_x(pg_32_all, f0, svcvt_f32_s32_x(pg_32_all, i0), vscale_prev);
                f1 = svmla_f32_x(pg_32_all, f1, svcvt_f32_s32_x(pg_32_all, i1), vscale_prev);
                f2 = svmla_f32_x(pg_32_all, f2, svcvt_f32_s32_x(pg_32_all, i2), vscale_prev);
                f3 = svmla_f32_x(pg_32_all, f3, svcvt_f32_s32_x(pg_32_all, i3), vscale_prev);

                const svint32_t i4 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 4);
                const svint32_t i5 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 5);
                const svint32_t i6 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 6);
                const svint32_t i7 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 7);
                f4 = svmla_f32_x(pg_32_all, f4, svcvt_f32_s32_x(pg_32_all, i4), vscale_prev);
                f5 = svmla_f32_x(pg_32_all, f5, svcvt_f32_s32_x(pg_32_all, i5), vscale_prev);
                f6 = svmla_f32_x(pg_32_all, f6, svcvt_f32_s32_x(pg_32_all, i6), vscale_prev);
                f7 = svmla_f32_x(pg_32_all, f7, svcvt_f32_s32_x(pg_32_all, i7), vscale_prev);

                const svint32_t i8 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 8);
                const svint32_t i9 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 9);
                const svint32_t i10 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 10);
                const svint32_t i11 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 11);
                f8 = svmla_f32_x(pg_32_all, f8, svcvt_f32_s32_x(pg_32_all, i8), vscale_prev);
                f9 = svmla_f32_x(pg_32_all, f9, svcvt_f32_s32_x(pg_32_all, i9), vscale_prev);
                f10 = svmla_f32_x(pg_32_all, f10, svcvt_f32_s32_x(pg_32_all, i10), vscale_prev);
                f11 = svmla_f32_x(pg_32_all, f11, svcvt_f32_s32_x(pg_32_all, i11), vscale_prev);

                const svint32_t i12 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 12);
                const svint32_t i13 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 13);
                const svint32_t i14 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 14);
                const svint32_t i15 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 15);
                f12 = svmla_f32_x(pg_32_all, f12, svcvt_f32_s32_x(pg_32_all, i12), vscale_prev);
                f13 = svmla_f32_x(pg_32_all, f13, svcvt_f32_s32_x(pg_32_all, i13), vscale_prev);
                f14 = svmla_f32_x(pg_32_all, f14, svcvt_f32_s32_x(pg_32_all, i14), vscale_prev);
                f15 = svmla_f32_x(pg_32_all, f15, svcvt_f32_s32_x(pg_32_all, i15), vscale_prev);

                vscale_prev = vscale_next;
              } else {
                svzero_mask_za(0x11);
                for (int t = 0; t < 4; ++t) {
                  const svint8_t vb =
                      svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, t);
                  const svint8_t va_lo =
                      svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 0);
                  const svint8_t va_hi =
                      svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 2);
                  svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va_lo,
                                   svlsl_n_s8_x(pg_8_all, vb, 4));
                  svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va_hi,
                                   svand_s8_x(pg_8_all, vb, vmask_f0));
                }
                const svfloat32_t vscale_next = svmul_f32_x(
                    pg_32_all,
                    svreinterpret_f32_u32(svlsl_n_u32_x(
                        pg_32_all,
                        svld1uh_u32(pg_32_all,
                                    (const uint16_t*) (w_ptr + 4 * svl_b)),
                        16)),
                    vinv16);
                w_ptr += w_bl_stride;
                a_inc += 16 * svl_b;

                const svint32_t i0 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 0);
                const svint32_t i1 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 1);
                const svint32_t i2 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 2);
                const svint32_t i3 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 3);
                f0 = svmla_f32_x(pg_32_all, f0, svcvt_f32_s32_x(pg_32_all, i0), vscale_prev);
                f1 = svmla_f32_x(pg_32_all, f1, svcvt_f32_s32_x(pg_32_all, i1), vscale_prev);
                f2 = svmla_f32_x(pg_32_all, f2, svcvt_f32_s32_x(pg_32_all, i2), vscale_prev);
                f3 = svmla_f32_x(pg_32_all, f3, svcvt_f32_s32_x(pg_32_all, i3), vscale_prev);

                const svint32_t i4 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 4);
                const svint32_t i5 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 5);
                const svint32_t i6 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 6);
                const svint32_t i7 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 7);
                f4 = svmla_f32_x(pg_32_all, f4, svcvt_f32_s32_x(pg_32_all, i4), vscale_prev);
                f5 = svmla_f32_x(pg_32_all, f5, svcvt_f32_s32_x(pg_32_all, i5), vscale_prev);
                f6 = svmla_f32_x(pg_32_all, f6, svcvt_f32_s32_x(pg_32_all, i6), vscale_prev);
                f7 = svmla_f32_x(pg_32_all, f7, svcvt_f32_s32_x(pg_32_all, i7), vscale_prev);

                const svint32_t i8 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 8);
                const svint32_t i9 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 9);
                const svint32_t i10 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 10);
                const svint32_t i11 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 11);
                f8 = svmla_f32_x(pg_32_all, f8, svcvt_f32_s32_x(pg_32_all, i8), vscale_prev);
                f9 = svmla_f32_x(pg_32_all, f9, svcvt_f32_s32_x(pg_32_all, i9), vscale_prev);
                f10 = svmla_f32_x(pg_32_all, f10, svcvt_f32_s32_x(pg_32_all, i10), vscale_prev);
                f11 = svmla_f32_x(pg_32_all, f11, svcvt_f32_s32_x(pg_32_all, i11), vscale_prev);

                const svint32_t i12 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 12);
                const svint32_t i13 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 13);
                const svint32_t i14 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 14);
                const svint32_t i15 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 15);
                f12 = svmla_f32_x(pg_32_all, f12, svcvt_f32_s32_x(pg_32_all, i12), vscale_prev);
                f13 = svmla_f32_x(pg_32_all, f13, svcvt_f32_s32_x(pg_32_all, i13), vscale_prev);
                f14 = svmla_f32_x(pg_32_all, f14, svcvt_f32_s32_x(pg_32_all, i14), vscale_prev);
                f15 = svmla_f32_x(pg_32_all, f15, svcvt_f32_s32_x(pg_32_all, i15), vscale_prev);

                vscale_prev = vscale_next;
              }
            }
            if (num_blocks & 1) {
              const svint32_t i0 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 0);
              const svint32_t i1 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 1);
              const svint32_t i2 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 2);
              const svint32_t i3 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 3);
              f0 = svmla_f32_x(pg_32_all, f0, svcvt_f32_s32_x(pg_32_all, i0), vscale_prev);
              f1 = svmla_f32_x(pg_32_all, f1, svcvt_f32_s32_x(pg_32_all, i1), vscale_prev);
              f2 = svmla_f32_x(pg_32_all, f2, svcvt_f32_s32_x(pg_32_all, i2), vscale_prev);
              f3 = svmla_f32_x(pg_32_all, f3, svcvt_f32_s32_x(pg_32_all, i3), vscale_prev);

              const svint32_t i4 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 4);
              const svint32_t i5 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 5);
              const svint32_t i6 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 6);
              const svint32_t i7 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 7);
              f4 = svmla_f32_x(pg_32_all, f4, svcvt_f32_s32_x(pg_32_all, i4), vscale_prev);
              f5 = svmla_f32_x(pg_32_all, f5, svcvt_f32_s32_x(pg_32_all, i5), vscale_prev);
              f6 = svmla_f32_x(pg_32_all, f6, svcvt_f32_s32_x(pg_32_all, i6), vscale_prev);
              f7 = svmla_f32_x(pg_32_all, f7, svcvt_f32_s32_x(pg_32_all, i7), vscale_prev);

              const svint32_t i8 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 8);
              const svint32_t i9 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 9);
              const svint32_t i10 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 10);
              const svint32_t i11 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 11);
              f8 = svmla_f32_x(pg_32_all, f8, svcvt_f32_s32_x(pg_32_all, i8), vscale_prev);
              f9 = svmla_f32_x(pg_32_all, f9, svcvt_f32_s32_x(pg_32_all, i9), vscale_prev);
              f10 = svmla_f32_x(pg_32_all, f10, svcvt_f32_s32_x(pg_32_all, i10), vscale_prev);
              f11 = svmla_f32_x(pg_32_all, f11, svcvt_f32_s32_x(pg_32_all, i11), vscale_prev);

              const svint32_t i12 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 12);
              const svint32_t i13 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 13);
              const svint32_t i14 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 14);
              const svint32_t i15 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 15);
              f12 = svmla_f32_x(pg_32_all, f12, svcvt_f32_s32_x(pg_32_all, i12), vscale_prev);
              f13 = svmla_f32_x(pg_32_all, f13, svcvt_f32_s32_x(pg_32_all, i13), vscale_prev);
              f14 = svmla_f32_x(pg_32_all, f14, svcvt_f32_s32_x(pg_32_all, i14), vscale_prev);
              f15 = svmla_f32_x(pg_32_all, f15, svcvt_f32_s32_x(pg_32_all, i15), vscale_prev);
            } else {
              const svint32_t i0 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 0);
              const svint32_t i1 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 1);
              const svint32_t i2 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 2);
              const svint32_t i3 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 3);
              f0 = svmla_f32_x(pg_32_all, f0, svcvt_f32_s32_x(pg_32_all, i0), vscale_prev);
              f1 = svmla_f32_x(pg_32_all, f1, svcvt_f32_s32_x(pg_32_all, i1), vscale_prev);
              f2 = svmla_f32_x(pg_32_all, f2, svcvt_f32_s32_x(pg_32_all, i2), vscale_prev);
              f3 = svmla_f32_x(pg_32_all, f3, svcvt_f32_s32_x(pg_32_all, i3), vscale_prev);

              const svint32_t i4 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 4);
              const svint32_t i5 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 5);
              const svint32_t i6 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 6);
              const svint32_t i7 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 7);
              f4 = svmla_f32_x(pg_32_all, f4, svcvt_f32_s32_x(pg_32_all, i4), vscale_prev);
              f5 = svmla_f32_x(pg_32_all, f5, svcvt_f32_s32_x(pg_32_all, i5), vscale_prev);
              f6 = svmla_f32_x(pg_32_all, f6, svcvt_f32_s32_x(pg_32_all, i6), vscale_prev);
              f7 = svmla_f32_x(pg_32_all, f7, svcvt_f32_s32_x(pg_32_all, i7), vscale_prev);

              const svint32_t i8 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 8);
              const svint32_t i9 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 9);
              const svint32_t i10 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 10);
              const svint32_t i11 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 11);
              f8 = svmla_f32_x(pg_32_all, f8, svcvt_f32_s32_x(pg_32_all, i8), vscale_prev);
              f9 = svmla_f32_x(pg_32_all, f9, svcvt_f32_s32_x(pg_32_all, i9), vscale_prev);
              f10 = svmla_f32_x(pg_32_all, f10, svcvt_f32_s32_x(pg_32_all, i10), vscale_prev);
              f11 = svmla_f32_x(pg_32_all, f11, svcvt_f32_s32_x(pg_32_all, i11), vscale_prev);

              const svint32_t i12 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 12);
              const svint32_t i13 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 13);
              const svint32_t i14 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 14);
              const svint32_t i15 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 15);
              f12 = svmla_f32_x(pg_32_all, f12, svcvt_f32_s32_x(pg_32_all, i12), vscale_prev);
              f13 = svmla_f32_x(pg_32_all, f13, svcvt_f32_s32_x(pg_32_all, i13), vscale_prev);
              f14 = svmla_f32_x(pg_32_all, f14, svcvt_f32_s32_x(pg_32_all, i14), vscale_prev);
              f15 = svmla_f32_x(pg_32_all, f15, svcvt_f32_s32_x(pg_32_all, i15), vscale_prev);
            }
          } else {
            svzero_mask_za(0x11);
            svfloat32_t vscale_prev = svmul_f32_x(
                pg_32_all,
                svreinterpret_f32_u32(svlsl_n_u32_x(
                    pg_32_all,
                    svld1uh_u32(pg_32_all,
                                (const uint16_t*) (w_ptr + w_bl_bytes)),
                    16)),
                vinv16);
            for (size_t k_in = 0; k_in < bl; k_in += 32) {
              for (int t = 0; t < 4; ++t) {
                const svint8_t vb =
                    svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, t);
                const svint8_t va_lo =
                    svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 0);
                const svint8_t va_hi =
                    svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 2);
                svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va_lo,
                                 svlsl_n_s8_x(pg_8_all, vb, 4));
                svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va_hi,
                                 svand_s8_x(pg_8_all, vb, vmask_f0));
              }
              w_ptr += 4 * svl_b;
              a_inc += 16 * svl_b;
            }
            w_ptr += w_scale_bytes;

            XNN_PRAGMA_CLANG("clang loop unroll(disable)")
            for (size_t b = 1; b < num_blocks; ++b) {
              if (b & 1) {
                svzero_mask_za(0x22);
                const svfloat32_t vscale_next = svmul_f32_x(
                    pg_32_all,
                    svreinterpret_f32_u32(svlsl_n_u32_x(
                        pg_32_all,
                        svld1uh_u32(pg_32_all,
                                    (const uint16_t*) (w_ptr + w_bl_bytes)),
                        16)),
                    vinv16);
                for (size_t k_in = 0; k_in < bl; k_in += 32) {
                  for (int t = 0; t < 4; ++t) {
                    const svint8_t vb =
                        svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, t);
                    const svint8_t va_lo =
                        svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 0);
                    const svint8_t va_hi =
                        svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 2);
                    svmopa_za32_s8_m(1, pg_8_all, pg_8_all, va_lo,
                                     svlsl_n_s8_x(pg_8_all, vb, 4));
                    svmopa_za32_s8_m(1, pg_8_all, pg_8_all, va_hi,
                                     svand_s8_x(pg_8_all, vb, vmask_f0));
                  }
                  w_ptr += 4 * svl_b;
                  a_inc += 16 * svl_b;
                }
                w_ptr += w_scale_bytes;

                const svint32_t i0 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 0);
                const svint32_t i1 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 1);
                const svint32_t i2 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 2);
                const svint32_t i3 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 3);
                f0 = svmla_f32_x(pg_32_all, f0, svcvt_f32_s32_x(pg_32_all, i0), vscale_prev);
                f1 = svmla_f32_x(pg_32_all, f1, svcvt_f32_s32_x(pg_32_all, i1), vscale_prev);
                f2 = svmla_f32_x(pg_32_all, f2, svcvt_f32_s32_x(pg_32_all, i2), vscale_prev);
                f3 = svmla_f32_x(pg_32_all, f3, svcvt_f32_s32_x(pg_32_all, i3), vscale_prev);

                const svint32_t i4 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 4);
                const svint32_t i5 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 5);
                const svint32_t i6 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 6);
                const svint32_t i7 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 7);
                f4 = svmla_f32_x(pg_32_all, f4, svcvt_f32_s32_x(pg_32_all, i4), vscale_prev);
                f5 = svmla_f32_x(pg_32_all, f5, svcvt_f32_s32_x(pg_32_all, i5), vscale_prev);
                f6 = svmla_f32_x(pg_32_all, f6, svcvt_f32_s32_x(pg_32_all, i6), vscale_prev);
                f7 = svmla_f32_x(pg_32_all, f7, svcvt_f32_s32_x(pg_32_all, i7), vscale_prev);

                const svint32_t i8 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 8);
                const svint32_t i9 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 9);
                const svint32_t i10 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 10);
                const svint32_t i11 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 11);
                f8 = svmla_f32_x(pg_32_all, f8, svcvt_f32_s32_x(pg_32_all, i8), vscale_prev);
                f9 = svmla_f32_x(pg_32_all, f9, svcvt_f32_s32_x(pg_32_all, i9), vscale_prev);
                f10 = svmla_f32_x(pg_32_all, f10, svcvt_f32_s32_x(pg_32_all, i10), vscale_prev);
                f11 = svmla_f32_x(pg_32_all, f11, svcvt_f32_s32_x(pg_32_all, i11), vscale_prev);

                const svint32_t i12 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 12);
                const svint32_t i13 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 13);
                const svint32_t i14 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 14);
                const svint32_t i15 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 15);
                f12 = svmla_f32_x(pg_32_all, f12, svcvt_f32_s32_x(pg_32_all, i12), vscale_prev);
                f13 = svmla_f32_x(pg_32_all, f13, svcvt_f32_s32_x(pg_32_all, i13), vscale_prev);
                f14 = svmla_f32_x(pg_32_all, f14, svcvt_f32_s32_x(pg_32_all, i14), vscale_prev);
                f15 = svmla_f32_x(pg_32_all, f15, svcvt_f32_s32_x(pg_32_all, i15), vscale_prev);

                vscale_prev = vscale_next;
              } else {
                svzero_mask_za(0x11);
                const svfloat32_t vscale_next = svmul_f32_x(
                    pg_32_all,
                    svreinterpret_f32_u32(svlsl_n_u32_x(
                        pg_32_all,
                        svld1uh_u32(pg_32_all,
                                    (const uint16_t*) (w_ptr + w_bl_bytes)),
                        16)),
                    vinv16);
                for (size_t k_in = 0; k_in < bl; k_in += 32) {
                  for (int t = 0; t < 4; ++t) {
                    const svint8_t vb =
                        svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, t);
                    const svint8_t va_lo =
                        svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 0);
                    const svint8_t va_hi =
                        svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 2);
                    svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va_lo,
                                     svlsl_n_s8_x(pg_8_all, vb, 4));
                    svmopa_za32_s8_m(0, pg_8_all, pg_8_all, va_hi,
                                     svand_s8_x(pg_8_all, vb, vmask_f0));
                  }
                  w_ptr += 4 * svl_b;
                  a_inc += 16 * svl_b;
                }
                w_ptr += w_scale_bytes;

                const svint32_t i0 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 0);
                const svint32_t i1 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 1);
                const svint32_t i2 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 2);
                const svint32_t i3 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 3);
                f0 = svmla_f32_x(pg_32_all, f0, svcvt_f32_s32_x(pg_32_all, i0), vscale_prev);
                f1 = svmla_f32_x(pg_32_all, f1, svcvt_f32_s32_x(pg_32_all, i1), vscale_prev);
                f2 = svmla_f32_x(pg_32_all, f2, svcvt_f32_s32_x(pg_32_all, i2), vscale_prev);
                f3 = svmla_f32_x(pg_32_all, f3, svcvt_f32_s32_x(pg_32_all, i3), vscale_prev);

                const svint32_t i4 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 4);
                const svint32_t i5 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 5);
                const svint32_t i6 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 6);
                const svint32_t i7 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 7);
                f4 = svmla_f32_x(pg_32_all, f4, svcvt_f32_s32_x(pg_32_all, i4), vscale_prev);
                f5 = svmla_f32_x(pg_32_all, f5, svcvt_f32_s32_x(pg_32_all, i5), vscale_prev);
                f6 = svmla_f32_x(pg_32_all, f6, svcvt_f32_s32_x(pg_32_all, i6), vscale_prev);
                f7 = svmla_f32_x(pg_32_all, f7, svcvt_f32_s32_x(pg_32_all, i7), vscale_prev);

                const svint32_t i8 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 8);
                const svint32_t i9 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 9);
                const svint32_t i10 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 10);
                const svint32_t i11 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 11);
                f8 = svmla_f32_x(pg_32_all, f8, svcvt_f32_s32_x(pg_32_all, i8), vscale_prev);
                f9 = svmla_f32_x(pg_32_all, f9, svcvt_f32_s32_x(pg_32_all, i9), vscale_prev);
                f10 = svmla_f32_x(pg_32_all, f10, svcvt_f32_s32_x(pg_32_all, i10), vscale_prev);
                f11 = svmla_f32_x(pg_32_all, f11, svcvt_f32_s32_x(pg_32_all, i11), vscale_prev);

                const svint32_t i12 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 12);
                const svint32_t i13 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 13);
                const svint32_t i14 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 14);
                const svint32_t i15 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 15);
                f12 = svmla_f32_x(pg_32_all, f12, svcvt_f32_s32_x(pg_32_all, i12), vscale_prev);
                f13 = svmla_f32_x(pg_32_all, f13, svcvt_f32_s32_x(pg_32_all, i13), vscale_prev);
                f14 = svmla_f32_x(pg_32_all, f14, svcvt_f32_s32_x(pg_32_all, i14), vscale_prev);
                f15 = svmla_f32_x(pg_32_all, f15, svcvt_f32_s32_x(pg_32_all, i15), vscale_prev);

                vscale_prev = vscale_next;
              }
            }
            if (num_blocks & 1) {
              const svint32_t i0 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 0);
              const svint32_t i1 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 1);
              const svint32_t i2 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 2);
              const svint32_t i3 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 3);
              f0 = svmla_f32_x(pg_32_all, f0, svcvt_f32_s32_x(pg_32_all, i0), vscale_prev);
              f1 = svmla_f32_x(pg_32_all, f1, svcvt_f32_s32_x(pg_32_all, i1), vscale_prev);
              f2 = svmla_f32_x(pg_32_all, f2, svcvt_f32_s32_x(pg_32_all, i2), vscale_prev);
              f3 = svmla_f32_x(pg_32_all, f3, svcvt_f32_s32_x(pg_32_all, i3), vscale_prev);

              const svint32_t i4 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 4);
              const svint32_t i5 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 5);
              const svint32_t i6 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 6);
              const svint32_t i7 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 7);
              f4 = svmla_f32_x(pg_32_all, f4, svcvt_f32_s32_x(pg_32_all, i4), vscale_prev);
              f5 = svmla_f32_x(pg_32_all, f5, svcvt_f32_s32_x(pg_32_all, i5), vscale_prev);
              f6 = svmla_f32_x(pg_32_all, f6, svcvt_f32_s32_x(pg_32_all, i6), vscale_prev);
              f7 = svmla_f32_x(pg_32_all, f7, svcvt_f32_s32_x(pg_32_all, i7), vscale_prev);

              const svint32_t i8 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 8);
              const svint32_t i9 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 9);
              const svint32_t i10 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 10);
              const svint32_t i11 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 11);
              f8 = svmla_f32_x(pg_32_all, f8, svcvt_f32_s32_x(pg_32_all, i8), vscale_prev);
              f9 = svmla_f32_x(pg_32_all, f9, svcvt_f32_s32_x(pg_32_all, i9), vscale_prev);
              f10 = svmla_f32_x(pg_32_all, f10, svcvt_f32_s32_x(pg_32_all, i10), vscale_prev);
              f11 = svmla_f32_x(pg_32_all, f11, svcvt_f32_s32_x(pg_32_all, i11), vscale_prev);

              const svint32_t i12 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 12);
              const svint32_t i13 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 13);
              const svint32_t i14 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 14);
              const svint32_t i15 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 0, 15);
              f12 = svmla_f32_x(pg_32_all, f12, svcvt_f32_s32_x(pg_32_all, i12), vscale_prev);
              f13 = svmla_f32_x(pg_32_all, f13, svcvt_f32_s32_x(pg_32_all, i13), vscale_prev);
              f14 = svmla_f32_x(pg_32_all, f14, svcvt_f32_s32_x(pg_32_all, i14), vscale_prev);
              f15 = svmla_f32_x(pg_32_all, f15, svcvt_f32_s32_x(pg_32_all, i15), vscale_prev);
            } else {
              const svint32_t i0 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 0);
              const svint32_t i1 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 1);
              const svint32_t i2 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 2);
              const svint32_t i3 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 3);
              f0 = svmla_f32_x(pg_32_all, f0, svcvt_f32_s32_x(pg_32_all, i0), vscale_prev);
              f1 = svmla_f32_x(pg_32_all, f1, svcvt_f32_s32_x(pg_32_all, i1), vscale_prev);
              f2 = svmla_f32_x(pg_32_all, f2, svcvt_f32_s32_x(pg_32_all, i2), vscale_prev);
              f3 = svmla_f32_x(pg_32_all, f3, svcvt_f32_s32_x(pg_32_all, i3), vscale_prev);

              const svint32_t i4 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 4);
              const svint32_t i5 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 5);
              const svint32_t i6 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 6);
              const svint32_t i7 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 7);
              f4 = svmla_f32_x(pg_32_all, f4, svcvt_f32_s32_x(pg_32_all, i4), vscale_prev);
              f5 = svmla_f32_x(pg_32_all, f5, svcvt_f32_s32_x(pg_32_all, i5), vscale_prev);
              f6 = svmla_f32_x(pg_32_all, f6, svcvt_f32_s32_x(pg_32_all, i6), vscale_prev);
              f7 = svmla_f32_x(pg_32_all, f7, svcvt_f32_s32_x(pg_32_all, i7), vscale_prev);

              const svint32_t i8 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 8);
              const svint32_t i9 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 9);
              const svint32_t i10 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 10);
              const svint32_t i11 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 11);
              f8 = svmla_f32_x(pg_32_all, f8, svcvt_f32_s32_x(pg_32_all, i8), vscale_prev);
              f9 = svmla_f32_x(pg_32_all, f9, svcvt_f32_s32_x(pg_32_all, i9), vscale_prev);
              f10 = svmla_f32_x(pg_32_all, f10, svcvt_f32_s32_x(pg_32_all, i10), vscale_prev);
              f11 = svmla_f32_x(pg_32_all, f11, svcvt_f32_s32_x(pg_32_all, i11), vscale_prev);

              const svint32_t i12 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 12);
              const svint32_t i13 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 13);
              const svint32_t i14 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 14);
              const svint32_t i15 = svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 1, 15);
              f12 = svmla_f32_x(pg_32_all, f12, svcvt_f32_s32_x(pg_32_all, i12), vscale_prev);
              f13 = svmla_f32_x(pg_32_all, f13, svcvt_f32_s32_x(pg_32_all, i13), vscale_prev);
              f14 = svmla_f32_x(pg_32_all, f14, svcvt_f32_s32_x(pg_32_all, i14), vscale_prev);
              f15 = svmla_f32_x(pg_32_all, f15, svcvt_f32_s32_x(pg_32_all, i15), vscale_prev);
            }
          }
        }

        const svfloat32_t vbias = svld1_f32(pg_32_all, w_trailer + 16);
        uint8_t* c_inc = (uint8_t*) c +
                         (m_start + row_base) * cm_stride +
                         n_start * sizeof(float);

        if (XNN_LIKELY(rows == 16)) {
          const svfloat32_t vs0 = svld1rq_f32(pg_32_all, a_scale + row_base + 0);
          svst1_f32(pn, (float*) (c_inc + 0 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f0, vs0, 0), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 1 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f1, vs0, 1), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 2 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f2, vs0, 2), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 3 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f3, vs0, 3), vmin), vmax));

          const svfloat32_t vs1 = svld1rq_f32(pg_32_all, a_scale + row_base + 4);
          svst1_f32(pn, (float*) (c_inc + 4 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f4, vs1, 0), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 5 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f5, vs1, 1), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 6 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f6, vs1, 2), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 7 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f7, vs1, 3), vmin), vmax));

          const svfloat32_t vs2 = svld1rq_f32(pg_32_all, a_scale + row_base + 8);
          svst1_f32(pn, (float*) (c_inc + 8 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f8, vs2, 0), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 9 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f9, vs2, 1), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 10 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f10, vs2, 2), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 11 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f11, vs2, 3), vmin), vmax));

          const svfloat32_t vs3 = svld1rq_f32(pg_32_all, a_scale + row_base + 12);
          svst1_f32(pn, (float*) (c_inc + 12 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f12, vs3, 0), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 13 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f13, vs3, 1), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 14 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f14, vs3, 2), vmin), vmax));
          svst1_f32(pn, (float*) (c_inc + 15 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, f15, vs3, 3), vmin), vmax));
        } else {
          if (rows > 0) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f0, svdup_n_f32(a_scale[row_base + 0]));
            svst1_f32(pn, (float*) (c_inc + 0 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 1) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f1, svdup_n_f32(a_scale[row_base + 1]));
            svst1_f32(pn, (float*) (c_inc + 1 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 2) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f2, svdup_n_f32(a_scale[row_base + 2]));
            svst1_f32(pn, (float*) (c_inc + 2 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 3) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f3, svdup_n_f32(a_scale[row_base + 3]));
            svst1_f32(pn, (float*) (c_inc + 3 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 4) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f4, svdup_n_f32(a_scale[row_base + 4]));
            svst1_f32(pn, (float*) (c_inc + 4 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 5) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f5, svdup_n_f32(a_scale[row_base + 5]));
            svst1_f32(pn, (float*) (c_inc + 5 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 6) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f6, svdup_n_f32(a_scale[row_base + 6]));
            svst1_f32(pn, (float*) (c_inc + 6 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 7) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f7, svdup_n_f32(a_scale[row_base + 7]));
            svst1_f32(pn, (float*) (c_inc + 7 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 8) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f8, svdup_n_f32(a_scale[row_base + 8]));
            svst1_f32(pn, (float*) (c_inc + 8 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 9) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f9, svdup_n_f32(a_scale[row_base + 9]));
            svst1_f32(pn, (float*) (c_inc + 9 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 10) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f10, svdup_n_f32(a_scale[row_base + 10]));
            svst1_f32(pn, (float*) (c_inc + 10 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 11) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f11, svdup_n_f32(a_scale[row_base + 11]));
            svst1_f32(pn, (float*) (c_inc + 11 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 12) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f12, svdup_n_f32(a_scale[row_base + 12]));
            svst1_f32(pn, (float*) (c_inc + 12 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 13) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f13, svdup_n_f32(a_scale[row_base + 13]));
            svst1_f32(pn, (float*) (c_inc + 13 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
          if (rows > 14) {
            svfloat32_t v = svmla_f32_x(pg_32_all, vbias, f14, svdup_n_f32(a_scale[row_base + 14]));
            svst1_f32(pn, (float*) (c_inc + 14 * cm_stride), svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v, vmin), vmax));
          }
        }
      }
    }
  }
}
#endif  // !defined(__APPLE__)

__arm_locally_streaming __arm_new("za")
static void qp8_f32_qb4w_gemm_32x16c8s2_sme_impl(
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
  const svint8_t vmask_f0 = svdup_n_s8((int8_t) 0xF0);
  const svfloat32_t vinv16 = svdup_n_f32(0.0625f);
  const svfloat32_t vmin = svdup_n_f32(min);
  const svfloat32_t vmax = svdup_n_f32(max);

  for (size_t m_start = 0; m_start < mr; m_start += mr_packed) {
    const size_t m_chunk =
        (mr - m_start < mr_packed) ? (mr - m_start) : mr_packed;
    const uint8_t* a0 =
        (const uint8_t*) a + (m_start / mr_packed) * a_block_stride;
    const int32_t* a_zp = (const int32_t*) (a0 + mr_packed * k_rup_32);
    const float* a_scale = (const float*) (a_zp + mr_packed);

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
        svmopa_za32_f32_m(0, pg_32_all, pg_32_all, vzp0, vrsum);
        if (m_chunk > vl) {
          const svfloat32_t vzp1 =
              svcvt_f32_s32_x(pg_32_all, svld1_s32(pg_32_all, a_zp + vl));
          svmopa_za32_f32_m(1, pg_32_all, pg_32_all, vzp1, vrsum);
        }
      }

      const int8_t* a_inc = (const int8_t*) a0;
      const uint8_t* w_ptr = w_panel;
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
            for (int t = 0; t < 4; ++t) {
              const svint8_t vb =
                  svld1_vnum_s8(pg_8_all, (const int8_t*) w_ptr, t);
              const svint8_t vb_lo = svlsl_n_s8_x(pg_8_all, vb, 4);
              const svint8_t vb_hi = svand_s8_x(pg_8_all, vb, vmask_f0);
              const svint8_t va0 = svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 0);
              const svint8_t va1 = svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 1);
              const svint8_t va2 = svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 2);
              const svint8_t va3 = svld1_vnum_s8(pg_8_all, a_inc, 4 * t + 3);
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, va0, vb_lo);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, va1, vb_lo);
              svmopa_za32_s8_m(2, pg_8_all, pg_8_all, va2, vb_hi);
              svmopa_za32_s8_m(3, pg_8_all, pg_8_all, va3, vb_hi);
            }
            w_ptr += 4 * svl_b;
            a_inc += 16 * svl_b;
          }

          XNN_PRAGMA_CLANG("clang loop unroll(disable)")
          for (size_t r = 0; r < vl; r += 2) {
            const uint32_t r0 = (uint32_t) r;
            const uint32_t r1 = (uint32_t) (r + 1);
            const svint32_t i20 =
                svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, r0);
            const svint32_t i30 =
                svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, r0);
            const svint32_t i21 =
                svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 2, r1);
            const svint32_t i31 =
                svread_hor_za32_s32_m(svundef_s32(), pg_32_all, 3, r1);
            const svfloat32_t a00 =
                svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 0, r0);
            const svfloat32_t a10 =
                svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 1, r0);
            const svfloat32_t a01 =
                svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 0, r1);
            const svfloat32_t a11 =
                svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 1, r1);
            svwrite_hor_za32_f32_m(
                0, r0, pg_32_all,
                svmla_f32_x(pg_32_all, a00, svcvt_f32_s32_x(pg_32_all, i20), vscale));
            svwrite_hor_za32_f32_m(
                1, r0, pg_32_all,
                svmla_f32_x(pg_32_all, a10, svcvt_f32_s32_x(pg_32_all, i30), vscale));
            svwrite_hor_za32_f32_m(
                0, r1, pg_32_all,
                svmla_f32_x(pg_32_all, a01, svcvt_f32_s32_x(pg_32_all, i21), vscale));
            svwrite_hor_za32_f32_m(
                1, r1, pg_32_all,
                svmla_f32_x(pg_32_all, a11, svcvt_f32_s32_x(pg_32_all, i31), vscale));
          }
          svzero_mask_za(0xCC);
          k_left -= k_step;
        }
        w_ptr += w_scale_bytes;
      }

      const svfloat32_t vbias = svld1_f32(pg_32_all, w_trailer + vl);
      const svbool_t pn = svwhilelt_b32_u64(n_start, nc);
      uint8_t* c_top =
          (uint8_t*) c + m_start * cm_stride + n_start * sizeof(float);

      if (XNN_LIKELY(m_chunk == mr_packed)) {
        uint8_t* c_bot = c_top + vl * cm_stride;
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t r = 0; r < vl; r += 4) {
          const svfloat32_t vs0 = svld1rq_f32(pg_32_all, a_scale + r);
          const svfloat32_t vs1 = svld1rq_f32(pg_32_all, a_scale + vl + r);
          const svfloat32_t z00 =
              svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 0, (uint32_t) (r + 0));
          const svfloat32_t z01 =
              svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 0, (uint32_t) (r + 1));
          const svfloat32_t z02 =
              svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 0, (uint32_t) (r + 2));
          const svfloat32_t z03 =
              svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 0, (uint32_t) (r + 3));
          const svfloat32_t z10 =
              svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 1, (uint32_t) (r + 0));
          const svfloat32_t z11 =
              svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 1, (uint32_t) (r + 1));
          const svfloat32_t z12 =
              svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 1, (uint32_t) (r + 2));
          const svfloat32_t z13 =
              svread_hor_za32_f32_m(svundef_f32(), pg_32_all, 1, (uint32_t) (r + 3));
          svst1_f32(pn, (float*) (c_top + 0 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, z00, vs0, 0), vmin), vmax));
          svst1_f32(pn, (float*) (c_top + 1 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, z01, vs0, 1), vmin), vmax));
          svst1_f32(pn, (float*) (c_top + 2 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, z02, vs0, 2), vmin), vmax));
          svst1_f32(pn, (float*) (c_top + 3 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, z03, vs0, 3), vmin), vmax));
          svst1_f32(pn, (float*) (c_bot + 0 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, z10, vs1, 0), vmin), vmax));
          svst1_f32(pn, (float*) (c_bot + 1 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, z11, vs1, 1), vmin), vmax));
          svst1_f32(pn, (float*) (c_bot + 2 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, z12, vs1, 2), vmin), vmax));
          svst1_f32(pn, (float*) (c_bot + 3 * cm_stride),
                    svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, svmla_lane_f32(vbias, z13, vs1, 3), vmin), vmax));
          c_top += 4 * cm_stride;
          c_bot += 4 * cm_stride;
        }
      } else {
        const size_t m_upper = (m_chunk < vl) ? m_chunk : vl;
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t r = 0; r < m_upper; ++r) {
          svfloat32_t v0 = svread_hor_za32_f32_m(
              svundef_f32(), pg_32_all, 0, (uint32_t) r);
          v0 = svmla_f32_x(pg_32_all, vbias, v0, svdup_n_f32(a_scale[r]));
          v0 = svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v0, vmin), vmax);
          svst1_f32(pn, (float*) c_top, v0);
          c_top += cm_stride;
        }
        if (m_chunk > vl) {
          const size_t m_lower = m_chunk - vl;
          uint8_t* c_bot =
              (uint8_t*) c + (m_start + vl) * cm_stride + n_start * sizeof(float);
          XNN_PRAGMA_CLANG("clang loop unroll(disable)")
          for (size_t r = 0; r < m_lower; ++r) {
            svfloat32_t v1 = svread_hor_za32_f32_m(
                svundef_f32(), pg_32_all, 1, (uint32_t) r);
            v1 = svmla_f32_x(
                pg_32_all, vbias, v1, svdup_n_f32(a_scale[vl + r]));
            v1 = svmin_f32_m(pg_32_all, svmax_f32_m(pg_32_all, v1, vmin), vmax);
            svst1_f32(pn, (float*) c_bot, v1);
            c_bot += cm_stride;
          }
        }
      }
    }
  }
}

void xnn_qp8_f32_qb4w_gemm_minmax_ukernel_32x16c8s2__sme(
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
#if !defined(__APPLE__)
  if (XNN_LIKELY(svcntsw() == 16 && bl <= 64)) {
    qp8_f32_qb4w_gemm_32x16c8s2_sme_zreg_impl(
        mr, nc, kc, bl, a, w, c, cm_stride,
        minmax_params->scalar.min, minmax_params->scalar.max);
    return;
  }
#endif  // !defined(__APPLE__)
  qp8_f32_qb4w_gemm_32x16c8s2_sme_impl(
      mr, nc, kc, bl, a, w, c, cm_stride,
      minmax_params->scalar.min, minmax_params->scalar.max);
}

#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
