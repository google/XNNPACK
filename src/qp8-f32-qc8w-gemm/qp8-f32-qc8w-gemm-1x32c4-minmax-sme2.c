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

#if defined(__APPLE__)
#define PREFETCH_W_MATRIX
#endif

__arm_locally_streaming __arm_new("za")
void xnn_qp8_f32_qc8w_gemm_minmax_ukernel_1x32c4__sme2(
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
  if XNN_UNLIKELY(mr == 0 || nc == 0) {
    return;
  }
  assert(mr == 1);
  assert(kc != 0);
  assert(cn_stride == sizeof(float));
  (void) mr;
  (void) cm_stride;
  (void) cn_stride;

  float* c0 = (float*)c_ptr;
  const int8_t* a0 = (const int8_t*)a;
  const struct xnn_f32_minmax_params* minmax_params =
      (const struct xnn_f32_minmax_params*)params;

  const size_t vl = svcntw();
  const size_t nr = 2 * vl;
  const size_t k_rup_32 = (kc + 31) & ~(size_t)31;
  const size_t w_weights_bytes = nr * k_rup_32;
  const size_t w_offset_nr = nr * (k_rup_32 + 12);
  const size_t k_full = kc / 16;
  const size_t k_tail = kc - k_full * 16;
  const size_t k_rem4 = (k_tail + 3) / 4;

  const svbool_t pg_8_all = svptrue_b8();
  const svbool_t pg_32_all = svptrue_b32();
  const svcount_t pcnt_8_all = svptrue_c8();
  const svcount_t pcnt_32_all = svptrue_c32();

  int32_t lhs_zp;
  float lhs_scale;
  __builtin_memcpy(&lhs_zp, a0 + k_rup_32, sizeof(int32_t));
  __builtin_memcpy(&lhs_scale, a0 + k_rup_32 + sizeof(int32_t), sizeof(float));
  const svint32_t vzp_mr0 = svdup_n_s32(lhs_zp);
  const svfloat32_t vinvs_mr0 = svdup_n_f32(lhs_scale);
  const svfloat32_t voutput_min = svdup_n_f32(minmax_params->scalar.min);
  const svfloat32_t voutput_max = svdup_n_f32(minmax_params->scalar.max);

#ifdef PREFETCH_W_MATRIX
  const size_t prfm_line_size = 128;
  const size_t prfm_min_w_size = 16 * 1024 * 1024;
  const size_t nc_rup_nr = ((nc + nr - 1) / nr) * nr;
  const size_t total_w_size = (nc_rup_nr / nr) * w_offset_nr;
  const size_t prfm_dist_size = 16 * 16 * nr;
  const size_t upfront_prfm =
      (prfm_dist_size < w_offset_nr) ? prfm_dist_size : w_offset_nr;
  const bool need_prfm = total_w_size > prfm_min_w_size;
#endif

  const uint8_t* w_cur = (const uint8_t*)w;
  do {
    svzero_za();
    const int8_t* a_inc = a0;
    const uint8_t* p0 = w_cur;
    const int8_t* w0 = (const int8_t*)p0;

#ifdef PREFETCH_W_MATRIX
    size_t prfm_pos = 0;
    size_t prfm_acc = need_prfm ? upfront_prfm : w_offset_nr;
    if (need_prfm) {
      for (; prfm_pos < prfm_acc; prfm_pos += prfm_line_size) {
        __builtin_prefetch(p0 + prfm_pos, 0, 2);
      }
    }
#endif

    // Single-panel loop: one contiguous weight stream via ld1b x4 (8*nr bytes
    // per load) avoids two-stream DRAM/L2 contention while still issuing 4
    // independent vg1x2 dots per 16 K elements.
    XNN_PRAGMA_CLANG("clang loop unroll(disable)")
    for (size_t k_iter = 0; k_iter < k_full; ++k_iter) {
      const svint8_t va = svld1rq_s8(pg_8_all, a_inc);
      a_inc += 16;
      const svint8x4_t vb01 = svld1_s8_x4(pcnt_8_all, w0);
      const svint8x4_t vb23 = svld1_s8_x4(pcnt_8_all, w0 + 8 * nr);
      w0 += 16 * nr;

      svdot_lane_za32_s8_vg1x2(
          0, svcreate2_s8(svget4_s8(vb01, 0), svget4_s8(vb01, 1)), va, 0);
      svdot_lane_za32_s8_vg1x2(
          1, svcreate2_s8(svget4_s8(vb01, 2), svget4_s8(vb01, 3)), va, 1);
      svdot_lane_za32_s8_vg1x2(
          2, svcreate2_s8(svget4_s8(vb23, 0), svget4_s8(vb23, 1)), va, 2);
      svdot_lane_za32_s8_vg1x2(
          3, svcreate2_s8(svget4_s8(vb23, 2), svget4_s8(vb23, 3)), va, 3);

#ifdef PREFETCH_W_MATRIX
      if (prfm_acc < w_offset_nr) {
        prfm_acc += 16 * nr;
        if (prfm_acc > w_offset_nr) {
          prfm_acc = w_offset_nr;
        }
        for (; prfm_pos < prfm_acc; prfm_pos += prfm_line_size) {
          __builtin_prefetch(p0 + prfm_pos, 0, 2);
        }
      }
#endif
    }

    if (k_rem4 != 0) {
      const svint8_t va = svld1rq_s8(svwhilelt_b8_u64(0, k_tail), a_inc);
      for (size_t j = 0; j < k_rem4; ++j) {
        const svint8x2_t vb0 = svld1_s8_x2(pcnt_8_all, w0);
        w0 += 4 * nr;
        switch (j) {
          case 0:
            svdot_lane_za32_s8_vg1x2(0, vb0, va, 0);
            break;
          case 1:
            svdot_lane_za32_s8_vg1x2(1, vb0, va, 1);
            break;
          case 2:
            svdot_lane_za32_s8_vg1x2(2, vb0, va, 2);
            break;
          default:
            svdot_lane_za32_s8_vg1x2(3, vb0, va, 3);
            break;
        }
      }
    }

    const int32_t* t0 = (const int32_t*)(const void*)(p0 + w_weights_bytes);
    const svint32x2_t vksum_01 = svld1_s32_x2(pcnt_32_all, t0);
    const svfloat32x2_t vfilter_01 =
        svld1_f32_x2(pcnt_32_all, (const float*)(t0 + nr));
    const svfloat32x2_t vbias_01 =
        svld1_f32_x2(pcnt_32_all, (const float*)(t0 + 2 * nr));

    const svint32x2_t za0 = svread_za32_s32_vg1x2(0);
    const svint32x2_t za1 = svread_za32_s32_vg1x2(1);
    const svint32x2_t za2 = svread_za32_s32_vg1x2(2);
    const svint32x2_t za3 = svread_za32_s32_vg1x2(3);

    const svint32_t vacco_0 = svadd_s32_x(
        pg_32_all,
        svadd_s32_x(pg_32_all, svget2_s32(za0, 0), svget2_s32(za1, 0)),
        svadd_s32_x(pg_32_all, svget2_s32(za2, 0), svget2_s32(za3, 0)));
    const svint32_t vacco_1 = svadd_s32_x(
        pg_32_all,
        svadd_s32_x(pg_32_all, svget2_s32(za0, 1), svget2_s32(za1, 1)),
        svadd_s32_x(pg_32_all, svget2_s32(za2, 1), svget2_s32(za3, 1)));

    const svfloat32x2_t vf_x2 = svcvt_f32_s32_x2(svcreate2_s32(
        svmla_s32_x(pg_32_all, vacco_0, svget2_s32(vksum_01, 0), vzp_mr0),
        svmla_s32_x(pg_32_all, vacco_1, svget2_s32(vksum_01, 1), vzp_mr0)));

    const svfloat32x2_t vout01 = svclamp(
        svcreate2_f32(
            svmad_f32_m(
                pg_32_all, svget2_f32(vf_x2, 0),
                svmul_f32_x(pg_32_all, svget2_f32(vfilter_01, 0), vinvs_mr0),
                svget2_f32(vbias_01, 0)),
            svmad_f32_m(
                pg_32_all, svget2_f32(vf_x2, 1),
                svmul_f32_x(pg_32_all, svget2_f32(vfilter_01, 1), vinvs_mr0),
                svget2_f32(vbias_01, 1))),
        voutput_min, voutput_max);

    svst1_f32_x2(svwhilelt_c32_u64(0, nc, 2), c0, vout01);

    if (nc > nr) {
      c0 += nr;
      w_cur += w_offset_nr;
      nc -= nr;
    } else {
      nc = 0;
    }
  } while (nc != 0);
}

#undef PREFETCH_W_MATRIX

size_t xnn_qp8_f32_qc8w_gemm_minmax_ukernel_1x32c4__sme2_get_mr() {
  return 1;
}

size_t xnn_qp8_f32_qc8w_gemm_minmax_ukernel_1x32c4__sme2_get_nr() {
  return 2 * svcntsw();
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
