// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-igemm/scalar.c.in
//   Generator: tools/xngen
//
// Copyright 2021 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/igemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"



void xnn_qu8_igemm_minmax_rndnu_ukernel_4x4__scalar(
    size_t mr,
    size_t nc,
    size_t kc,
    size_t ks,
    const void** restrict a_ptr,
    const void* restrict w,
    void* restrict c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    size_t a_offset,
    const void* zero_ptr,
    const void* restrict params_ptr) XNN_DISABLE_UBSAN
{
  const uint8_t** a = (const uint8_t**) a_ptr;
  uint8_t* c = (uint8_t*) c_ptr;
  const uint8_t* zero = (const uint8_t*) zero_ptr;
  const union xnn_qu8_conv_minmax_params* params = (const union xnn_qu8_conv_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 4);
  assert(nc != 0);
  assert(kc != 0);
  assert(ks != 0);
  assert(ks % (4 * sizeof(void*)) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  uint8_t* c0 = c;
  uint8_t* c1 = (uint8_t*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    c1 = c0;
  }
  uint8_t* c2 = (uint8_t*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    c2 = c1;
  }
  uint8_t* c3 = (uint8_t*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 4) {
    c3 = c2;
  }

  const int32_t vmultiplier = params->rndnu_scalar.multiplier;
  const int64_t vrounding = params->rndnu_scalar.rounding;
  const uint32_t vshift = params->rndnu_scalar.shift;
  const int32_t voutput_min_less_zero_point = (int32_t) params->rndnu_scalar.output_min - (int32_t) params->rndnu_scalar.output_zero_point;
  const int32_t voutput_max_less_zero_point = (int32_t) params->rndnu_scalar.output_max - (int32_t) params->rndnu_scalar.output_zero_point;
  const int32_t voutput_zero_point = params->rndnu_scalar.output_zero_point;

  const int32_t vb_zero_point = params->rndnu_scalar.kernel_zero_point;
  do {
    int32_t vacc0x0 = ((const int32_t*) w)[0];
    int32_t vacc0x1 = ((const int32_t*) w)[1];
    int32_t vacc0x2 = ((const int32_t*) w)[2];
    int32_t vacc0x3 = ((const int32_t*) w)[3];
    int32_t vacc1x0 = vacc0x0;
    int32_t vacc1x1 = vacc0x1;
    int32_t vacc1x2 = vacc0x2;
    int32_t vacc1x3 = vacc0x3;
    int32_t vacc2x0 = vacc0x0;
    int32_t vacc2x1 = vacc0x1;
    int32_t vacc2x2 = vacc0x2;
    int32_t vacc2x3 = vacc0x3;
    int32_t vacc3x0 = vacc0x0;
    int32_t vacc3x1 = vacc0x1;
    int32_t vacc3x2 = vacc0x2;
    int32_t vacc3x3 = vacc0x3;
    w = (const void*) ((const int32_t*) w + 4);

    size_t p = ks;
    do {
      const uint8_t* restrict a0 = a[0];
      assert(a0 != NULL);
      if XNN_UNPREDICTABLE(a0 != zero) {
        a0 = (const uint8_t*) ((uintptr_t) a0 + a_offset);
      }
      const uint8_t* restrict a1 = a[1];
      assert(a1 != NULL);
      if XNN_UNPREDICTABLE(a1 != zero) {
        a1 = (const uint8_t*) ((uintptr_t) a1 + a_offset);
      }
      const uint8_t* restrict a2 = a[2];
      assert(a2 != NULL);
      if XNN_UNPREDICTABLE(a2 != zero) {
        a2 = (const uint8_t*) ((uintptr_t) a2 + a_offset);
      }
      const uint8_t* restrict a3 = a[3];
      assert(a3 != NULL);
      if XNN_UNPREDICTABLE(a3 != zero) {
        a3 = (const uint8_t*) ((uintptr_t) a3 + a_offset);
      }
      a += 4;

      size_t k = kc;
      do {
        const int32_t va0 = (int32_t) (uint32_t) *a0++;
        const int32_t va1 = (int32_t) (uint32_t) *a1++;
        const int32_t va2 = (int32_t) (uint32_t) *a2++;
        const int32_t va3 = (int32_t) (uint32_t) *a3++;

        const int32_t vb0 = (int32_t) (uint32_t) ((const uint8_t*) w)[0] - vb_zero_point;
        const int32_t vb1 = (int32_t) (uint32_t) ((const uint8_t*) w)[1] - vb_zero_point;
        const int32_t vb2 = (int32_t) (uint32_t) ((const uint8_t*) w)[2] - vb_zero_point;
        const int32_t vb3 = (int32_t) (uint32_t) ((const uint8_t*) w)[3] - vb_zero_point;
        w = (const void*) ((const uint8_t*) w + 4);

        vacc0x0 += va0 * vb0;
        vacc0x1 += va0 * vb1;
        vacc0x2 += va0 * vb2;
        vacc0x3 += va0 * vb3;
        vacc1x0 += va1 * vb0;
        vacc1x1 += va1 * vb1;
        vacc1x2 += va1 * vb2;
        vacc1x3 += va1 * vb3;
        vacc2x0 += va2 * vb0;
        vacc2x1 += va2 * vb1;
        vacc2x2 += va2 * vb2;
        vacc2x3 += va2 * vb3;
        vacc3x0 += va3 * vb0;
        vacc3x1 += va3 * vb1;
        vacc3x2 += va3 * vb2;
        vacc3x3 += va3 * vb3;

        k -= sizeof(uint8_t);
      } while (k != 0);
      p -= 4 * sizeof(void*);
    } while (p != 0);

    const int64_t vextacc0x0 = math_mulext_s32(vacc0x0, vmultiplier) + vrounding;
    const int64_t vextacc0x1 = math_mulext_s32(vacc0x1, vmultiplier) + vrounding;
    const int64_t vextacc0x2 = math_mulext_s32(vacc0x2, vmultiplier) + vrounding;
    const int64_t vextacc0x3 = math_mulext_s32(vacc0x3, vmultiplier) + vrounding;
    const int64_t vextacc1x0 = math_mulext_s32(vacc1x0, vmultiplier) + vrounding;
    const int64_t vextacc1x1 = math_mulext_s32(vacc1x1, vmultiplier) + vrounding;
    const int64_t vextacc1x2 = math_mulext_s32(vacc1x2, vmultiplier) + vrounding;
    const int64_t vextacc1x3 = math_mulext_s32(vacc1x3, vmultiplier) + vrounding;
    const int64_t vextacc2x0 = math_mulext_s32(vacc2x0, vmultiplier) + vrounding;
    const int64_t vextacc2x1 = math_mulext_s32(vacc2x1, vmultiplier) + vrounding;
    const int64_t vextacc2x2 = math_mulext_s32(vacc2x2, vmultiplier) + vrounding;
    const int64_t vextacc2x3 = math_mulext_s32(vacc2x3, vmultiplier) + vrounding;
    const int64_t vextacc3x0 = math_mulext_s32(vacc3x0, vmultiplier) + vrounding;
    const int64_t vextacc3x1 = math_mulext_s32(vacc3x1, vmultiplier) + vrounding;
    const int64_t vextacc3x2 = math_mulext_s32(vacc3x2, vmultiplier) + vrounding;
    const int64_t vextacc3x3 = math_mulext_s32(vacc3x3, vmultiplier) + vrounding;

    int64_t vout0x0_64 = math_asr_s64(vextacc0x0, vshift);
    vout0x0_64 = math_max_s64(vout0x0_64, (int64_t) voutput_min_less_zero_point);
    vout0x0_64 = math_min_s64(vout0x0_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout0x0 = (int32_t) vout0x0_64;
    int64_t vout0x1_64 = math_asr_s64(vextacc0x1, vshift);
    vout0x1_64 = math_max_s64(vout0x1_64, (int64_t) voutput_min_less_zero_point);
    vout0x1_64 = math_min_s64(vout0x1_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout0x1 = (int32_t) vout0x1_64;
    int64_t vout0x2_64 = math_asr_s64(vextacc0x2, vshift);
    vout0x2_64 = math_max_s64(vout0x2_64, (int64_t) voutput_min_less_zero_point);
    vout0x2_64 = math_min_s64(vout0x2_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout0x2 = (int32_t) vout0x2_64;
    int64_t vout0x3_64 = math_asr_s64(vextacc0x3, vshift);
    vout0x3_64 = math_max_s64(vout0x3_64, (int64_t) voutput_min_less_zero_point);
    vout0x3_64 = math_min_s64(vout0x3_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout0x3 = (int32_t) vout0x3_64;
    int64_t vout1x0_64 = math_asr_s64(vextacc1x0, vshift);
    vout1x0_64 = math_max_s64(vout1x0_64, (int64_t) voutput_min_less_zero_point);
    vout1x0_64 = math_min_s64(vout1x0_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout1x0 = (int32_t) vout1x0_64;
    int64_t vout1x1_64 = math_asr_s64(vextacc1x1, vshift);
    vout1x1_64 = math_max_s64(vout1x1_64, (int64_t) voutput_min_less_zero_point);
    vout1x1_64 = math_min_s64(vout1x1_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout1x1 = (int32_t) vout1x1_64;
    int64_t vout1x2_64 = math_asr_s64(vextacc1x2, vshift);
    vout1x2_64 = math_max_s64(vout1x2_64, (int64_t) voutput_min_less_zero_point);
    vout1x2_64 = math_min_s64(vout1x2_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout1x2 = (int32_t) vout1x2_64;
    int64_t vout1x3_64 = math_asr_s64(vextacc1x3, vshift);
    vout1x3_64 = math_max_s64(vout1x3_64, (int64_t) voutput_min_less_zero_point);
    vout1x3_64 = math_min_s64(vout1x3_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout1x3 = (int32_t) vout1x3_64;
    int64_t vout2x0_64 = math_asr_s64(vextacc2x0, vshift);
    vout2x0_64 = math_max_s64(vout2x0_64, (int64_t) voutput_min_less_zero_point);
    vout2x0_64 = math_min_s64(vout2x0_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout2x0 = (int32_t) vout2x0_64;
    int64_t vout2x1_64 = math_asr_s64(vextacc2x1, vshift);
    vout2x1_64 = math_max_s64(vout2x1_64, (int64_t) voutput_min_less_zero_point);
    vout2x1_64 = math_min_s64(vout2x1_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout2x1 = (int32_t) vout2x1_64;
    int64_t vout2x2_64 = math_asr_s64(vextacc2x2, vshift);
    vout2x2_64 = math_max_s64(vout2x2_64, (int64_t) voutput_min_less_zero_point);
    vout2x2_64 = math_min_s64(vout2x2_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout2x2 = (int32_t) vout2x2_64;
    int64_t vout2x3_64 = math_asr_s64(vextacc2x3, vshift);
    vout2x3_64 = math_max_s64(vout2x3_64, (int64_t) voutput_min_less_zero_point);
    vout2x3_64 = math_min_s64(vout2x3_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout2x3 = (int32_t) vout2x3_64;
    int64_t vout3x0_64 = math_asr_s64(vextacc3x0, vshift);
    vout3x0_64 = math_max_s64(vout3x0_64, (int64_t) voutput_min_less_zero_point);
    vout3x0_64 = math_min_s64(vout3x0_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout3x0 = (int32_t) vout3x0_64;
    int64_t vout3x1_64 = math_asr_s64(vextacc3x1, vshift);
    vout3x1_64 = math_max_s64(vout3x1_64, (int64_t) voutput_min_less_zero_point);
    vout3x1_64 = math_min_s64(vout3x1_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout3x1 = (int32_t) vout3x1_64;
    int64_t vout3x2_64 = math_asr_s64(vextacc3x2, vshift);
    vout3x2_64 = math_max_s64(vout3x2_64, (int64_t) voutput_min_less_zero_point);
    vout3x2_64 = math_min_s64(vout3x2_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout3x2 = (int32_t) vout3x2_64;
    int64_t vout3x3_64 = math_asr_s64(vextacc3x3, vshift);
    vout3x3_64 = math_max_s64(vout3x3_64, (int64_t) voutput_min_less_zero_point);
    vout3x3_64 = math_min_s64(vout3x3_64, (int64_t) voutput_max_less_zero_point);
    int32_t vout3x3 = (int32_t) vout3x3_64;

    vout0x0 = math_max_s32(vout0x0, voutput_min_less_zero_point);
    vout0x1 = math_max_s32(vout0x1, voutput_min_less_zero_point);
    vout0x2 = math_max_s32(vout0x2, voutput_min_less_zero_point);
    vout0x3 = math_max_s32(vout0x3, voutput_min_less_zero_point);
    vout1x0 = math_max_s32(vout1x0, voutput_min_less_zero_point);
    vout1x1 = math_max_s32(vout1x1, voutput_min_less_zero_point);
    vout1x2 = math_max_s32(vout1x2, voutput_min_less_zero_point);
    vout1x3 = math_max_s32(vout1x3, voutput_min_less_zero_point);
    vout2x0 = math_max_s32(vout2x0, voutput_min_less_zero_point);
    vout2x1 = math_max_s32(vout2x1, voutput_min_less_zero_point);
    vout2x2 = math_max_s32(vout2x2, voutput_min_less_zero_point);
    vout2x3 = math_max_s32(vout2x3, voutput_min_less_zero_point);
    vout3x0 = math_max_s32(vout3x0, voutput_min_less_zero_point);
    vout3x1 = math_max_s32(vout3x1, voutput_min_less_zero_point);
    vout3x2 = math_max_s32(vout3x2, voutput_min_less_zero_point);
    vout3x3 = math_max_s32(vout3x3, voutput_min_less_zero_point);

    vout0x0 = math_min_s32(vout0x0, voutput_max_less_zero_point);
    vout0x1 = math_min_s32(vout0x1, voutput_max_less_zero_point);
    vout0x2 = math_min_s32(vout0x2, voutput_max_less_zero_point);
    vout0x3 = math_min_s32(vout0x3, voutput_max_less_zero_point);
    vout1x0 = math_min_s32(vout1x0, voutput_max_less_zero_point);
    vout1x1 = math_min_s32(vout1x1, voutput_max_less_zero_point);
    vout1x2 = math_min_s32(vout1x2, voutput_max_less_zero_point);
    vout1x3 = math_min_s32(vout1x3, voutput_max_less_zero_point);
    vout2x0 = math_min_s32(vout2x0, voutput_max_less_zero_point);
    vout2x1 = math_min_s32(vout2x1, voutput_max_less_zero_point);
    vout2x2 = math_min_s32(vout2x2, voutput_max_less_zero_point);
    vout2x3 = math_min_s32(vout2x3, voutput_max_less_zero_point);
    vout3x0 = math_min_s32(vout3x0, voutput_max_less_zero_point);
    vout3x1 = math_min_s32(vout3x1, voutput_max_less_zero_point);
    vout3x2 = math_min_s32(vout3x2, voutput_max_less_zero_point);
    vout3x3 = math_min_s32(vout3x3, voutput_max_less_zero_point);

    vout0x0 += voutput_zero_point;
    vout0x1 += voutput_zero_point;
    vout0x2 += voutput_zero_point;
    vout0x3 += voutput_zero_point;
    vout1x0 += voutput_zero_point;
    vout1x1 += voutput_zero_point;
    vout1x2 += voutput_zero_point;
    vout1x3 += voutput_zero_point;
    vout2x0 += voutput_zero_point;
    vout2x1 += voutput_zero_point;
    vout2x2 += voutput_zero_point;
    vout2x3 += voutput_zero_point;
    vout3x0 += voutput_zero_point;
    vout3x1 += voutput_zero_point;
    vout3x2 += voutput_zero_point;
    vout3x3 += voutput_zero_point;

    if XNN_LIKELY(nc >= 4) {
      c3[0] = (uint8_t) vout3x0;
      c3[1] = (uint8_t) vout3x1;
      c3[2] = (uint8_t) vout3x2;
      c3[3] = (uint8_t) vout3x3;
      c2[0] = (uint8_t) vout2x0;
      c2[1] = (uint8_t) vout2x1;
      c2[2] = (uint8_t) vout2x2;
      c2[3] = (uint8_t) vout2x3;
      c1[0] = (uint8_t) vout1x0;
      c1[1] = (uint8_t) vout1x1;
      c1[2] = (uint8_t) vout1x2;
      c1[3] = (uint8_t) vout1x3;
      c0[0] = (uint8_t) vout0x0;
      c0[1] = (uint8_t) vout0x1;
      c0[2] = (uint8_t) vout0x2;
      c0[3] = (uint8_t) vout0x3;

      c3 = (uint8_t*) ((uintptr_t) c3 + cn_stride);
      c2 = (uint8_t*) ((uintptr_t) c2 + cn_stride);
      c1 = (uint8_t*) ((uintptr_t) c1 + cn_stride);
      c0 = (uint8_t*) ((uintptr_t) c0 + cn_stride);

      a = (const uint8_t**restrict) ((uintptr_t) a - ks);
      nc -= 4;
    } else {
      if (nc & 2) {
        c3[0] = (uint8_t) vout3x0;
        c3[1] = (uint8_t) vout3x1;
        vout3x0 = vout3x2;
        c3 += 2;
        c2[0] = (uint8_t) vout2x0;
        c2[1] = (uint8_t) vout2x1;
        vout2x0 = vout2x2;
        c2 += 2;
        c1[0] = (uint8_t) vout1x0;
        c1[1] = (uint8_t) vout1x1;
        vout1x0 = vout1x2;
        c1 += 2;
        c0[0] = (uint8_t) vout0x0;
        c0[1] = (uint8_t) vout0x1;
        vout0x0 = vout0x2;
        c0 += 2;
      }
      if (nc & 1) {
        c3[0] = (uint8_t) vout3x0;
        c2[0] = (uint8_t) vout2x0;
        c1[0] = (uint8_t) vout1x0;
        c0[0] = (uint8_t) vout0x0;
      }

      nc = 0;
    }
  } while (nc != 0);
}
