// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-gemm/c4-neondot.c.in
//   Generator: tools/xngen
//
// Copyright 2020 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <arm_neon.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"


void xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c4__neondotfp16arith(
    size_t mr,
    size_t nc,
    size_t kc,
    const void* restrict a_ptr,
    size_t a_stride,
    const void* restrict w,
    void* restrict c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    const void* restrict params_ptr,
    const float* row_sum,
    const struct xnn_qd8_quantization_params* restrict quantization_params) XNN_OOB_READS
{
  const int8_t* a = (const int8_t*) a_ptr;
  xnn_float16* c = (xnn_float16*) c_ptr;
  const struct xnn_f16_minmax_params* params = (const struct xnn_f16_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 8);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(int8_t) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  const size_t original_kc = kc;
  kc = round_up_po2(kc, 4 * sizeof(int8_t));
  const int8_t* a0 = a;
  uint16_t* c0 = (uint16_t*) c;
  const int8_t* a1 = (const int8_t*) ((uintptr_t) a0 + a_stride);
  uint16_t* c1 = (uint16_t*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    a1 = a0;
    c1 = c0;
  }
  const int8_t* a2 = (const int8_t*) ((uintptr_t) a1 + a_stride);
  uint16_t* c2 = (uint16_t*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    a2 = a1;
    c2 = c1;
  }
  const int8_t* a3 = (const int8_t*) ((uintptr_t) a2 + a_stride);
  uint16_t* c3 = (uint16_t*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 4) {
    a3 = a2;
    c3 = c2;
  }
  const int8_t* a4 = (const int8_t*) ((uintptr_t) a3 + a_stride);
  uint16_t* c4 = (uint16_t*) ((uintptr_t) c3 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 4) {
    a4 = a3;
    c4 = c3;
  }
  const int8_t* a5 = (const int8_t*) ((uintptr_t) a4 + a_stride);
  uint16_t* c5 = (uint16_t*) ((uintptr_t) c4 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 6) {
    a5 = a4;
    c5 = c4;
  }
  const int8_t* a6 = (const int8_t*) ((uintptr_t) a5 + a_stride);
  uint16_t* c6 = (uint16_t*) ((uintptr_t) c5 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 6) {
    a6 = a5;
    c6 = c5;
  }
  const int8_t* a7 = (const int8_t*) ((uintptr_t) a6 + a_stride);
  uint16_t* c7 = (uint16_t*) ((uintptr_t) c6 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 8) {
    a7 = a6;
    c7 = c6;
  }

  const uint8x16_t vmask03 = vmovq_n_u8(UINT8_C(0x03));
  // Loop over groups of 16 columns.
  do {
    // Initialize the bias with the scaled left-hand weight sums.
    const int32x4_t vksum0123 = vld1q_s32(w); w = (const int32_t*) w + 4;
    const int32x4_t vksum4567 = vld1q_s32(w); w = (const int32_t*) w + 4;
    const int32x4_t vksum89AB = vld1q_s32(w); w = (const int32_t*) w + 4;
    const int32x4_t vksumCDEF = vld1q_s32(w); w = (const int32_t*) w + 4;
    const int32x4_t vinput_zero_point0 = vld1q_dup_s32(&quantization_params[0].zero_point);
    int32x4_t vacc0x0123 = vmulq_s32(vksum0123, vinput_zero_point0);
    int32x4_t vacc0x4567 = vmulq_s32(vksum4567, vinput_zero_point0);
    int32x4_t vacc0x89AB = vmulq_s32(vksum89AB, vinput_zero_point0);
    int32x4_t vacc0xCDEF = vmulq_s32(vksumCDEF, vinput_zero_point0);
    const int32x4_t vinput_zero_point1 = vld1q_dup_s32(&quantization_params[1].zero_point);
    int32x4_t vacc1x0123 = vmulq_s32(vksum0123, vinput_zero_point1);
    int32x4_t vacc1x4567 = vmulq_s32(vksum4567, vinput_zero_point1);
    int32x4_t vacc1x89AB = vmulq_s32(vksum89AB, vinput_zero_point1);
    int32x4_t vacc1xCDEF = vmulq_s32(vksumCDEF, vinput_zero_point1);
    const int32x4_t vinput_zero_point2 = vld1q_dup_s32(&quantization_params[2].zero_point);
    int32x4_t vacc2x0123 = vmulq_s32(vksum0123, vinput_zero_point2);
    int32x4_t vacc2x4567 = vmulq_s32(vksum4567, vinput_zero_point2);
    int32x4_t vacc2x89AB = vmulq_s32(vksum89AB, vinput_zero_point2);
    int32x4_t vacc2xCDEF = vmulq_s32(vksumCDEF, vinput_zero_point2);
    const int32x4_t vinput_zero_point3 = vld1q_dup_s32(&quantization_params[3].zero_point);
    int32x4_t vacc3x0123 = vmulq_s32(vksum0123, vinput_zero_point3);
    int32x4_t vacc3x4567 = vmulq_s32(vksum4567, vinput_zero_point3);
    int32x4_t vacc3x89AB = vmulq_s32(vksum89AB, vinput_zero_point3);
    int32x4_t vacc3xCDEF = vmulq_s32(vksumCDEF, vinput_zero_point3);
    const int32x4_t vinput_zero_point4 = vld1q_dup_s32(&quantization_params[4].zero_point);
    int32x4_t vacc4x0123 = vmulq_s32(vksum0123, vinput_zero_point4);
    int32x4_t vacc4x4567 = vmulq_s32(vksum4567, vinput_zero_point4);
    int32x4_t vacc4x89AB = vmulq_s32(vksum89AB, vinput_zero_point4);
    int32x4_t vacc4xCDEF = vmulq_s32(vksumCDEF, vinput_zero_point4);
    const int32x4_t vinput_zero_point5 = vld1q_dup_s32(&quantization_params[5].zero_point);
    int32x4_t vacc5x0123 = vmulq_s32(vksum0123, vinput_zero_point5);
    int32x4_t vacc5x4567 = vmulq_s32(vksum4567, vinput_zero_point5);
    int32x4_t vacc5x89AB = vmulq_s32(vksum89AB, vinput_zero_point5);
    int32x4_t vacc5xCDEF = vmulq_s32(vksumCDEF, vinput_zero_point5);
    const int32x4_t vinput_zero_point6 = vld1q_dup_s32(&quantization_params[6].zero_point);
    int32x4_t vacc6x0123 = vmulq_s32(vksum0123, vinput_zero_point6);
    int32x4_t vacc6x4567 = vmulq_s32(vksum4567, vinput_zero_point6);
    int32x4_t vacc6x89AB = vmulq_s32(vksum89AB, vinput_zero_point6);
    int32x4_t vacc6xCDEF = vmulq_s32(vksumCDEF, vinput_zero_point6);
    const int32x4_t vinput_zero_point7 = vld1q_dup_s32(&quantization_params[7].zero_point);
    int32x4_t vacc7x0123 = vmulq_s32(vksum0123, vinput_zero_point7);
    int32x4_t vacc7x4567 = vmulq_s32(vksum4567, vinput_zero_point7);
    int32x4_t vacc7x89AB = vmulq_s32(vksum89AB, vinput_zero_point7);
    int32x4_t vacc7xCDEF = vmulq_s32(vksumCDEF, vinput_zero_point7);
    // TODO: move kernel zero point after weights
    const void* kzp = w;
    w = (const float*)w + 16;

    // Inner accumulation loop along the 16 columns.
    size_t k = kc;
    // 4x partial unrolled loop to load 16 bytes at a time.
    while (k >= 16 * sizeof(int8_t)) {
      // Load a 8x16 block of activations.
      const int8x16_t va_0x16 = vld1q_s8(a0); a0 += 16;
      const int8x16_t va_1x16 = vld1q_s8(a1); a1 += 16;
      const int8x16_t va_2x16 = vld1q_s8(a2); a2 += 16;
      const int8x16_t va_3x16 = vld1q_s8(a3); a3 += 16;
      const int8x16_t va_4x16 = vld1q_s8(a4); a4 += 16;
      const int8x16_t va_5x16 = vld1q_s8(a5); a5 += 16;
      const int8x16_t va_6x16 = vld1q_s8(a6); a6 += 16;
      const int8x16_t va_7x16 = vld1q_s8(a7); a7 += 16;

      // Load a 16x16 block of weights.
      const uint8x16_t vbb0123x16 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb4567x16 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb89ABx16 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbbCDEFx16 = vld1q_u8(w); w = (const uint8_t*) w + 16;

      // Single accumulator: unpack all 4 crumbs upfront (saving AND on crumb 3 via unsigned >> 6).
      const int8x16_t vb0123x0123 = vreinterpretq_s8_u8(vandq_u8(vbb0123x16, vmask03));
      const int8x16_t vb4567x0123 = vreinterpretq_s8_u8(vandq_u8(vbb4567x16, vmask03));
      const int8x16_t vb89ABx0123 = vreinterpretq_s8_u8(vandq_u8(vbb89ABx16, vmask03));
      const int8x16_t vbCDEFx0123 = vreinterpretq_s8_u8(vandq_u8(vbbCDEFx16, vmask03));
      const int8x16_t vb0123x4567 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb0123x16, 2), vmask03));
      const int8x16_t vb4567x4567 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb4567x16, 2), vmask03));
      const int8x16_t vb89ABx4567 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb89ABx16, 2), vmask03));
      const int8x16_t vbCDEFx4567 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbCDEFx16, 2), vmask03));
      const int8x16_t vb0123x89AB = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb0123x16, 4), vmask03));
      const int8x16_t vb4567x89AB = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb4567x16, 4), vmask03));
      const int8x16_t vb89ABx89AB = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb89ABx16, 4), vmask03));
      const int8x16_t vbCDEFx89AB = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbCDEFx16, 4), vmask03));
      const int8x16_t vb0123xCDEF = vreinterpretq_s8_u8(vshrq_n_u8(vbb0123x16, 6));
      const int8x16_t vb4567xCDEF = vreinterpretq_s8_u8(vshrq_n_u8(vbb4567x16, 6));
      const int8x16_t vb89ABxCDEF = vreinterpretq_s8_u8(vshrq_n_u8(vbb89ABx16, 6));
      const int8x16_t vbCDEFxCDEF = vreinterpretq_s8_u8(vshrq_n_u8(vbbCDEFx16, 6));

      // Multiply-accumulate: 8x16 * 16x16 --> 8x16.
      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x0123, vget_low_s8(va_0x16), 0);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb4567x0123, vget_low_s8(va_0x16), 0);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb89ABx0123, vget_low_s8(va_0x16), 0);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vbCDEFx0123, vget_low_s8(va_0x16), 0);

      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x4567, vget_low_s8(va_0x16), 1);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb4567x4567, vget_low_s8(va_0x16), 1);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb89ABx4567, vget_low_s8(va_0x16), 1);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vbCDEFx4567, vget_low_s8(va_0x16), 1);

      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x89AB, vget_high_s8(va_0x16), 0);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb4567x89AB, vget_high_s8(va_0x16), 0);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb89ABx89AB, vget_high_s8(va_0x16), 0);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vbCDEFx89AB, vget_high_s8(va_0x16), 0);

      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123xCDEF, vget_high_s8(va_0x16), 1);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb4567xCDEF, vget_high_s8(va_0x16), 1);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb89ABxCDEF, vget_high_s8(va_0x16), 1);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vbCDEFxCDEF, vget_high_s8(va_0x16), 1);
      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x0123, vget_low_s8(va_1x16), 0);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb4567x0123, vget_low_s8(va_1x16), 0);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb89ABx0123, vget_low_s8(va_1x16), 0);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vbCDEFx0123, vget_low_s8(va_1x16), 0);

      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x4567, vget_low_s8(va_1x16), 1);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb4567x4567, vget_low_s8(va_1x16), 1);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb89ABx4567, vget_low_s8(va_1x16), 1);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vbCDEFx4567, vget_low_s8(va_1x16), 1);

      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x89AB, vget_high_s8(va_1x16), 0);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb4567x89AB, vget_high_s8(va_1x16), 0);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb89ABx89AB, vget_high_s8(va_1x16), 0);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vbCDEFx89AB, vget_high_s8(va_1x16), 0);

      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123xCDEF, vget_high_s8(va_1x16), 1);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb4567xCDEF, vget_high_s8(va_1x16), 1);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb89ABxCDEF, vget_high_s8(va_1x16), 1);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vbCDEFxCDEF, vget_high_s8(va_1x16), 1);
      vacc2x0123 = vdotq_lane_s32(vacc2x0123, vb0123x0123, vget_low_s8(va_2x16), 0);
      vacc2x4567 = vdotq_lane_s32(vacc2x4567, vb4567x0123, vget_low_s8(va_2x16), 0);
      vacc2x89AB = vdotq_lane_s32(vacc2x89AB, vb89ABx0123, vget_low_s8(va_2x16), 0);
      vacc2xCDEF = vdotq_lane_s32(vacc2xCDEF, vbCDEFx0123, vget_low_s8(va_2x16), 0);

      vacc2x0123 = vdotq_lane_s32(vacc2x0123, vb0123x4567, vget_low_s8(va_2x16), 1);
      vacc2x4567 = vdotq_lane_s32(vacc2x4567, vb4567x4567, vget_low_s8(va_2x16), 1);
      vacc2x89AB = vdotq_lane_s32(vacc2x89AB, vb89ABx4567, vget_low_s8(va_2x16), 1);
      vacc2xCDEF = vdotq_lane_s32(vacc2xCDEF, vbCDEFx4567, vget_low_s8(va_2x16), 1);

      vacc2x0123 = vdotq_lane_s32(vacc2x0123, vb0123x89AB, vget_high_s8(va_2x16), 0);
      vacc2x4567 = vdotq_lane_s32(vacc2x4567, vb4567x89AB, vget_high_s8(va_2x16), 0);
      vacc2x89AB = vdotq_lane_s32(vacc2x89AB, vb89ABx89AB, vget_high_s8(va_2x16), 0);
      vacc2xCDEF = vdotq_lane_s32(vacc2xCDEF, vbCDEFx89AB, vget_high_s8(va_2x16), 0);

      vacc2x0123 = vdotq_lane_s32(vacc2x0123, vb0123xCDEF, vget_high_s8(va_2x16), 1);
      vacc2x4567 = vdotq_lane_s32(vacc2x4567, vb4567xCDEF, vget_high_s8(va_2x16), 1);
      vacc2x89AB = vdotq_lane_s32(vacc2x89AB, vb89ABxCDEF, vget_high_s8(va_2x16), 1);
      vacc2xCDEF = vdotq_lane_s32(vacc2xCDEF, vbCDEFxCDEF, vget_high_s8(va_2x16), 1);
      vacc3x0123 = vdotq_lane_s32(vacc3x0123, vb0123x0123, vget_low_s8(va_3x16), 0);
      vacc3x4567 = vdotq_lane_s32(vacc3x4567, vb4567x0123, vget_low_s8(va_3x16), 0);
      vacc3x89AB = vdotq_lane_s32(vacc3x89AB, vb89ABx0123, vget_low_s8(va_3x16), 0);
      vacc3xCDEF = vdotq_lane_s32(vacc3xCDEF, vbCDEFx0123, vget_low_s8(va_3x16), 0);

      vacc3x0123 = vdotq_lane_s32(vacc3x0123, vb0123x4567, vget_low_s8(va_3x16), 1);
      vacc3x4567 = vdotq_lane_s32(vacc3x4567, vb4567x4567, vget_low_s8(va_3x16), 1);
      vacc3x89AB = vdotq_lane_s32(vacc3x89AB, vb89ABx4567, vget_low_s8(va_3x16), 1);
      vacc3xCDEF = vdotq_lane_s32(vacc3xCDEF, vbCDEFx4567, vget_low_s8(va_3x16), 1);

      vacc3x0123 = vdotq_lane_s32(vacc3x0123, vb0123x89AB, vget_high_s8(va_3x16), 0);
      vacc3x4567 = vdotq_lane_s32(vacc3x4567, vb4567x89AB, vget_high_s8(va_3x16), 0);
      vacc3x89AB = vdotq_lane_s32(vacc3x89AB, vb89ABx89AB, vget_high_s8(va_3x16), 0);
      vacc3xCDEF = vdotq_lane_s32(vacc3xCDEF, vbCDEFx89AB, vget_high_s8(va_3x16), 0);

      vacc3x0123 = vdotq_lane_s32(vacc3x0123, vb0123xCDEF, vget_high_s8(va_3x16), 1);
      vacc3x4567 = vdotq_lane_s32(vacc3x4567, vb4567xCDEF, vget_high_s8(va_3x16), 1);
      vacc3x89AB = vdotq_lane_s32(vacc3x89AB, vb89ABxCDEF, vget_high_s8(va_3x16), 1);
      vacc3xCDEF = vdotq_lane_s32(vacc3xCDEF, vbCDEFxCDEF, vget_high_s8(va_3x16), 1);
      vacc4x0123 = vdotq_lane_s32(vacc4x0123, vb0123x0123, vget_low_s8(va_4x16), 0);
      vacc4x4567 = vdotq_lane_s32(vacc4x4567, vb4567x0123, vget_low_s8(va_4x16), 0);
      vacc4x89AB = vdotq_lane_s32(vacc4x89AB, vb89ABx0123, vget_low_s8(va_4x16), 0);
      vacc4xCDEF = vdotq_lane_s32(vacc4xCDEF, vbCDEFx0123, vget_low_s8(va_4x16), 0);

      vacc4x0123 = vdotq_lane_s32(vacc4x0123, vb0123x4567, vget_low_s8(va_4x16), 1);
      vacc4x4567 = vdotq_lane_s32(vacc4x4567, vb4567x4567, vget_low_s8(va_4x16), 1);
      vacc4x89AB = vdotq_lane_s32(vacc4x89AB, vb89ABx4567, vget_low_s8(va_4x16), 1);
      vacc4xCDEF = vdotq_lane_s32(vacc4xCDEF, vbCDEFx4567, vget_low_s8(va_4x16), 1);

      vacc4x0123 = vdotq_lane_s32(vacc4x0123, vb0123x89AB, vget_high_s8(va_4x16), 0);
      vacc4x4567 = vdotq_lane_s32(vacc4x4567, vb4567x89AB, vget_high_s8(va_4x16), 0);
      vacc4x89AB = vdotq_lane_s32(vacc4x89AB, vb89ABx89AB, vget_high_s8(va_4x16), 0);
      vacc4xCDEF = vdotq_lane_s32(vacc4xCDEF, vbCDEFx89AB, vget_high_s8(va_4x16), 0);

      vacc4x0123 = vdotq_lane_s32(vacc4x0123, vb0123xCDEF, vget_high_s8(va_4x16), 1);
      vacc4x4567 = vdotq_lane_s32(vacc4x4567, vb4567xCDEF, vget_high_s8(va_4x16), 1);
      vacc4x89AB = vdotq_lane_s32(vacc4x89AB, vb89ABxCDEF, vget_high_s8(va_4x16), 1);
      vacc4xCDEF = vdotq_lane_s32(vacc4xCDEF, vbCDEFxCDEF, vget_high_s8(va_4x16), 1);
      vacc5x0123 = vdotq_lane_s32(vacc5x0123, vb0123x0123, vget_low_s8(va_5x16), 0);
      vacc5x4567 = vdotq_lane_s32(vacc5x4567, vb4567x0123, vget_low_s8(va_5x16), 0);
      vacc5x89AB = vdotq_lane_s32(vacc5x89AB, vb89ABx0123, vget_low_s8(va_5x16), 0);
      vacc5xCDEF = vdotq_lane_s32(vacc5xCDEF, vbCDEFx0123, vget_low_s8(va_5x16), 0);

      vacc5x0123 = vdotq_lane_s32(vacc5x0123, vb0123x4567, vget_low_s8(va_5x16), 1);
      vacc5x4567 = vdotq_lane_s32(vacc5x4567, vb4567x4567, vget_low_s8(va_5x16), 1);
      vacc5x89AB = vdotq_lane_s32(vacc5x89AB, vb89ABx4567, vget_low_s8(va_5x16), 1);
      vacc5xCDEF = vdotq_lane_s32(vacc5xCDEF, vbCDEFx4567, vget_low_s8(va_5x16), 1);

      vacc5x0123 = vdotq_lane_s32(vacc5x0123, vb0123x89AB, vget_high_s8(va_5x16), 0);
      vacc5x4567 = vdotq_lane_s32(vacc5x4567, vb4567x89AB, vget_high_s8(va_5x16), 0);
      vacc5x89AB = vdotq_lane_s32(vacc5x89AB, vb89ABx89AB, vget_high_s8(va_5x16), 0);
      vacc5xCDEF = vdotq_lane_s32(vacc5xCDEF, vbCDEFx89AB, vget_high_s8(va_5x16), 0);

      vacc5x0123 = vdotq_lane_s32(vacc5x0123, vb0123xCDEF, vget_high_s8(va_5x16), 1);
      vacc5x4567 = vdotq_lane_s32(vacc5x4567, vb4567xCDEF, vget_high_s8(va_5x16), 1);
      vacc5x89AB = vdotq_lane_s32(vacc5x89AB, vb89ABxCDEF, vget_high_s8(va_5x16), 1);
      vacc5xCDEF = vdotq_lane_s32(vacc5xCDEF, vbCDEFxCDEF, vget_high_s8(va_5x16), 1);
      vacc6x0123 = vdotq_lane_s32(vacc6x0123, vb0123x0123, vget_low_s8(va_6x16), 0);
      vacc6x4567 = vdotq_lane_s32(vacc6x4567, vb4567x0123, vget_low_s8(va_6x16), 0);
      vacc6x89AB = vdotq_lane_s32(vacc6x89AB, vb89ABx0123, vget_low_s8(va_6x16), 0);
      vacc6xCDEF = vdotq_lane_s32(vacc6xCDEF, vbCDEFx0123, vget_low_s8(va_6x16), 0);

      vacc6x0123 = vdotq_lane_s32(vacc6x0123, vb0123x4567, vget_low_s8(va_6x16), 1);
      vacc6x4567 = vdotq_lane_s32(vacc6x4567, vb4567x4567, vget_low_s8(va_6x16), 1);
      vacc6x89AB = vdotq_lane_s32(vacc6x89AB, vb89ABx4567, vget_low_s8(va_6x16), 1);
      vacc6xCDEF = vdotq_lane_s32(vacc6xCDEF, vbCDEFx4567, vget_low_s8(va_6x16), 1);

      vacc6x0123 = vdotq_lane_s32(vacc6x0123, vb0123x89AB, vget_high_s8(va_6x16), 0);
      vacc6x4567 = vdotq_lane_s32(vacc6x4567, vb4567x89AB, vget_high_s8(va_6x16), 0);
      vacc6x89AB = vdotq_lane_s32(vacc6x89AB, vb89ABx89AB, vget_high_s8(va_6x16), 0);
      vacc6xCDEF = vdotq_lane_s32(vacc6xCDEF, vbCDEFx89AB, vget_high_s8(va_6x16), 0);

      vacc6x0123 = vdotq_lane_s32(vacc6x0123, vb0123xCDEF, vget_high_s8(va_6x16), 1);
      vacc6x4567 = vdotq_lane_s32(vacc6x4567, vb4567xCDEF, vget_high_s8(va_6x16), 1);
      vacc6x89AB = vdotq_lane_s32(vacc6x89AB, vb89ABxCDEF, vget_high_s8(va_6x16), 1);
      vacc6xCDEF = vdotq_lane_s32(vacc6xCDEF, vbCDEFxCDEF, vget_high_s8(va_6x16), 1);
      vacc7x0123 = vdotq_lane_s32(vacc7x0123, vb0123x0123, vget_low_s8(va_7x16), 0);
      vacc7x4567 = vdotq_lane_s32(vacc7x4567, vb4567x0123, vget_low_s8(va_7x16), 0);
      vacc7x89AB = vdotq_lane_s32(vacc7x89AB, vb89ABx0123, vget_low_s8(va_7x16), 0);
      vacc7xCDEF = vdotq_lane_s32(vacc7xCDEF, vbCDEFx0123, vget_low_s8(va_7x16), 0);

      vacc7x0123 = vdotq_lane_s32(vacc7x0123, vb0123x4567, vget_low_s8(va_7x16), 1);
      vacc7x4567 = vdotq_lane_s32(vacc7x4567, vb4567x4567, vget_low_s8(va_7x16), 1);
      vacc7x89AB = vdotq_lane_s32(vacc7x89AB, vb89ABx4567, vget_low_s8(va_7x16), 1);
      vacc7xCDEF = vdotq_lane_s32(vacc7xCDEF, vbCDEFx4567, vget_low_s8(va_7x16), 1);

      vacc7x0123 = vdotq_lane_s32(vacc7x0123, vb0123x89AB, vget_high_s8(va_7x16), 0);
      vacc7x4567 = vdotq_lane_s32(vacc7x4567, vb4567x89AB, vget_high_s8(va_7x16), 0);
      vacc7x89AB = vdotq_lane_s32(vacc7x89AB, vb89ABx89AB, vget_high_s8(va_7x16), 0);
      vacc7xCDEF = vdotq_lane_s32(vacc7xCDEF, vbCDEFx89AB, vget_high_s8(va_7x16), 0);

      vacc7x0123 = vdotq_lane_s32(vacc7x0123, vb0123xCDEF, vget_high_s8(va_7x16), 1);
      vacc7x4567 = vdotq_lane_s32(vacc7x4567, vb4567xCDEF, vget_high_s8(va_7x16), 1);
      vacc7x89AB = vdotq_lane_s32(vacc7x89AB, vb89ABxCDEF, vget_high_s8(va_7x16), 1);
      vacc7xCDEF = vdotq_lane_s32(vacc7xCDEF, vbCDEFxCDEF, vget_high_s8(va_7x16), 1);

      k -= 16 * sizeof(int8_t);
    }
    // Handle up to 8 final positions of `k`.
    if XNN_UNLIKELY(k > 0) {
      uint8x16_t vb01234567x0123 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      uint8x16_t vb01234567x4567 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      uint8x16_t vb01234567x89AB = vld1q_u8(w); w = (const uint8_t*) w + 16;
      uint8x16_t vb01234567xCDEF = vld1q_u8(w); w = (const uint8_t*) w + 16;
    // 2x partial unrolled loop to load 8 bytes at a time.
    while (k >= 8 * sizeof(int8_t)) {
      // Load a 8x8 block of activations.
      const int8x8_t va0x01234567 = vld1_s8(a0); a0 += 8;
      const int8x8_t va1x01234567 = vld1_s8(a1); a1 += 8;
      const int8x8_t va2x01234567 = vld1_s8(a2); a2 += 8;
      const int8x8_t va3x01234567 = vld1_s8(a3); a3 += 8;
      const int8x8_t va4x01234567 = vld1_s8(a4); a4 += 8;
      const int8x8_t va5x01234567 = vld1_s8(a5); a5 += 8;
      const int8x8_t va6x01234567 = vld1_s8(a6); a6 += 8;
      const int8x8_t va7x01234567 = vld1_s8(a7); a7 += 8;

      // Load a 8x16 block of weights.
      const int8x16_t vb0123x0123 = vreinterpretq_s8_u8(vandq_u8(vb01234567x0123, vmask03));
      const int8x16_t vb0123x4567 = vreinterpretq_s8_u8(vandq_u8(vb01234567x4567, vmask03));
      const int8x16_t vb0123x89AB = vreinterpretq_s8_u8(vandq_u8(vb01234567x89AB, vmask03));
      const int8x16_t vb0123xCDEF = vreinterpretq_s8_u8(vandq_u8(vb01234567xCDEF, vmask03));
      const int8x16_t vb4567x0123 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vb01234567x0123, 2), vmask03));
      const int8x16_t vb4567x4567 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vb01234567x4567, 2), vmask03));
      const int8x16_t vb4567x89AB = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vb01234567x89AB, 2), vmask03));
      const int8x16_t vb4567xCDEF = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vb01234567xCDEF, 2), vmask03));

      // Multiply-accumulate: 8x8 * 8x16 --> 8x16.
      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x0123, va0x01234567, 0);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb0123x4567, va0x01234567, 0);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb0123x89AB, va0x01234567, 0);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vb0123xCDEF, va0x01234567, 0);
      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x0123, va1x01234567, 0);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb0123x4567, va1x01234567, 0);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb0123x89AB, va1x01234567, 0);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vb0123xCDEF, va1x01234567, 0);
      vacc2x0123 = vdotq_lane_s32(vacc2x0123, vb0123x0123, va2x01234567, 0);
      vacc2x4567 = vdotq_lane_s32(vacc2x4567, vb0123x4567, va2x01234567, 0);
      vacc2x89AB = vdotq_lane_s32(vacc2x89AB, vb0123x89AB, va2x01234567, 0);
      vacc2xCDEF = vdotq_lane_s32(vacc2xCDEF, vb0123xCDEF, va2x01234567, 0);
      vacc3x0123 = vdotq_lane_s32(vacc3x0123, vb0123x0123, va3x01234567, 0);
      vacc3x4567 = vdotq_lane_s32(vacc3x4567, vb0123x4567, va3x01234567, 0);
      vacc3x89AB = vdotq_lane_s32(vacc3x89AB, vb0123x89AB, va3x01234567, 0);
      vacc3xCDEF = vdotq_lane_s32(vacc3xCDEF, vb0123xCDEF, va3x01234567, 0);
      vacc4x0123 = vdotq_lane_s32(vacc4x0123, vb0123x0123, va4x01234567, 0);
      vacc4x4567 = vdotq_lane_s32(vacc4x4567, vb0123x4567, va4x01234567, 0);
      vacc4x89AB = vdotq_lane_s32(vacc4x89AB, vb0123x89AB, va4x01234567, 0);
      vacc4xCDEF = vdotq_lane_s32(vacc4xCDEF, vb0123xCDEF, va4x01234567, 0);
      vacc5x0123 = vdotq_lane_s32(vacc5x0123, vb0123x0123, va5x01234567, 0);
      vacc5x4567 = vdotq_lane_s32(vacc5x4567, vb0123x4567, va5x01234567, 0);
      vacc5x89AB = vdotq_lane_s32(vacc5x89AB, vb0123x89AB, va5x01234567, 0);
      vacc5xCDEF = vdotq_lane_s32(vacc5xCDEF, vb0123xCDEF, va5x01234567, 0);
      vacc6x0123 = vdotq_lane_s32(vacc6x0123, vb0123x0123, va6x01234567, 0);
      vacc6x4567 = vdotq_lane_s32(vacc6x4567, vb0123x4567, va6x01234567, 0);
      vacc6x89AB = vdotq_lane_s32(vacc6x89AB, vb0123x89AB, va6x01234567, 0);
      vacc6xCDEF = vdotq_lane_s32(vacc6xCDEF, vb0123xCDEF, va6x01234567, 0);
      vacc7x0123 = vdotq_lane_s32(vacc7x0123, vb0123x0123, va7x01234567, 0);
      vacc7x4567 = vdotq_lane_s32(vacc7x4567, vb0123x4567, va7x01234567, 0);
      vacc7x89AB = vdotq_lane_s32(vacc7x89AB, vb0123x89AB, va7x01234567, 0);
      vacc7xCDEF = vdotq_lane_s32(vacc7xCDEF, vb0123xCDEF, va7x01234567, 0);
      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb4567x0123, va0x01234567, 1);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb4567x4567, va0x01234567, 1);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb4567x89AB, va0x01234567, 1);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vb4567xCDEF, va0x01234567, 1);
      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb4567x0123, va1x01234567, 1);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb4567x4567, va1x01234567, 1);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb4567x89AB, va1x01234567, 1);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vb4567xCDEF, va1x01234567, 1);
      vacc2x0123 = vdotq_lane_s32(vacc2x0123, vb4567x0123, va2x01234567, 1);
      vacc2x4567 = vdotq_lane_s32(vacc2x4567, vb4567x4567, va2x01234567, 1);
      vacc2x89AB = vdotq_lane_s32(vacc2x89AB, vb4567x89AB, va2x01234567, 1);
      vacc2xCDEF = vdotq_lane_s32(vacc2xCDEF, vb4567xCDEF, va2x01234567, 1);
      vacc3x0123 = vdotq_lane_s32(vacc3x0123, vb4567x0123, va3x01234567, 1);
      vacc3x4567 = vdotq_lane_s32(vacc3x4567, vb4567x4567, va3x01234567, 1);
      vacc3x89AB = vdotq_lane_s32(vacc3x89AB, vb4567x89AB, va3x01234567, 1);
      vacc3xCDEF = vdotq_lane_s32(vacc3xCDEF, vb4567xCDEF, va3x01234567, 1);
      vacc4x0123 = vdotq_lane_s32(vacc4x0123, vb4567x0123, va4x01234567, 1);
      vacc4x4567 = vdotq_lane_s32(vacc4x4567, vb4567x4567, va4x01234567, 1);
      vacc4x89AB = vdotq_lane_s32(vacc4x89AB, vb4567x89AB, va4x01234567, 1);
      vacc4xCDEF = vdotq_lane_s32(vacc4xCDEF, vb4567xCDEF, va4x01234567, 1);
      vacc5x0123 = vdotq_lane_s32(vacc5x0123, vb4567x0123, va5x01234567, 1);
      vacc5x4567 = vdotq_lane_s32(vacc5x4567, vb4567x4567, va5x01234567, 1);
      vacc5x89AB = vdotq_lane_s32(vacc5x89AB, vb4567x89AB, va5x01234567, 1);
      vacc5xCDEF = vdotq_lane_s32(vacc5xCDEF, vb4567xCDEF, va5x01234567, 1);
      vacc6x0123 = vdotq_lane_s32(vacc6x0123, vb4567x0123, va6x01234567, 1);
      vacc6x4567 = vdotq_lane_s32(vacc6x4567, vb4567x4567, va6x01234567, 1);
      vacc6x89AB = vdotq_lane_s32(vacc6x89AB, vb4567x89AB, va6x01234567, 1);
      vacc6xCDEF = vdotq_lane_s32(vacc6xCDEF, vb4567xCDEF, va6x01234567, 1);
      vacc7x0123 = vdotq_lane_s32(vacc7x0123, vb4567x0123, va7x01234567, 1);
      vacc7x4567 = vdotq_lane_s32(vacc7x4567, vb4567x4567, va7x01234567, 1);
      vacc7x89AB = vdotq_lane_s32(vacc7x89AB, vb4567x89AB, va7x01234567, 1);
      vacc7xCDEF = vdotq_lane_s32(vacc7xCDEF, vb4567xCDEF, va7x01234567, 1);

      k -= 8 * sizeof(int8_t);
      vb01234567x0123 = vshrq_n_u8(vb01234567x0123, 4);
      vb01234567x4567 = vshrq_n_u8(vb01234567x4567, 4);
      vb01234567x89AB = vshrq_n_u8(vb01234567x89AB, 4);
      vb01234567xCDEF = vshrq_n_u8(vb01234567xCDEF, 4);
    }
    // Handle up to 4 final positions of `k`
    if XNN_UNLIKELY(k != 0) {
      // Load a 8x4 block of activations.
      const int8x8_t va0x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a0)); a0 += 4;
      const int8x8_t va1x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a1)); a1 += 4;
      const int8x8_t va2x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a2)); a2 += 4;
      const int8x8_t va3x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a3)); a3 += 4;
      const int8x8_t va4x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a4)); a4 += 4;
      const int8x8_t va5x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a5)); a5 += 4;
      const int8x8_t va6x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a6)); a6 += 4;
      const int8x8_t va7x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a7)); a7 += 4;

      const int8x16_t vb0123x0123 = vreinterpretq_s8_u8(vandq_u8(vb01234567x0123, vmask03));
      const int8x16_t vb0123x4567 = vreinterpretq_s8_u8(vandq_u8(vb01234567x4567, vmask03));
      const int8x16_t vb0123x89AB = vreinterpretq_s8_u8(vandq_u8(vb01234567x89AB, vmask03));
      const int8x16_t vb0123xCDEF = vreinterpretq_s8_u8(vandq_u8(vb01234567xCDEF, vmask03));

      // Multiply-accumulate: 8x4 * 4x16 --> 8x16.
      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x0123, va0x0123, 0);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb0123x4567, va0x0123, 0);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb0123x89AB, va0x0123, 0);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vb0123xCDEF, va0x0123, 0);
      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x0123, va1x0123, 0);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb0123x4567, va1x0123, 0);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb0123x89AB, va1x0123, 0);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vb0123xCDEF, va1x0123, 0);
      vacc2x0123 = vdotq_lane_s32(vacc2x0123, vb0123x0123, va2x0123, 0);
      vacc2x4567 = vdotq_lane_s32(vacc2x4567, vb0123x4567, va2x0123, 0);
      vacc2x89AB = vdotq_lane_s32(vacc2x89AB, vb0123x89AB, va2x0123, 0);
      vacc2xCDEF = vdotq_lane_s32(vacc2xCDEF, vb0123xCDEF, va2x0123, 0);
      vacc3x0123 = vdotq_lane_s32(vacc3x0123, vb0123x0123, va3x0123, 0);
      vacc3x4567 = vdotq_lane_s32(vacc3x4567, vb0123x4567, va3x0123, 0);
      vacc3x89AB = vdotq_lane_s32(vacc3x89AB, vb0123x89AB, va3x0123, 0);
      vacc3xCDEF = vdotq_lane_s32(vacc3xCDEF, vb0123xCDEF, va3x0123, 0);
      vacc4x0123 = vdotq_lane_s32(vacc4x0123, vb0123x0123, va4x0123, 0);
      vacc4x4567 = vdotq_lane_s32(vacc4x4567, vb0123x4567, va4x0123, 0);
      vacc4x89AB = vdotq_lane_s32(vacc4x89AB, vb0123x89AB, va4x0123, 0);
      vacc4xCDEF = vdotq_lane_s32(vacc4xCDEF, vb0123xCDEF, va4x0123, 0);
      vacc5x0123 = vdotq_lane_s32(vacc5x0123, vb0123x0123, va5x0123, 0);
      vacc5x4567 = vdotq_lane_s32(vacc5x4567, vb0123x4567, va5x0123, 0);
      vacc5x89AB = vdotq_lane_s32(vacc5x89AB, vb0123x89AB, va5x0123, 0);
      vacc5xCDEF = vdotq_lane_s32(vacc5xCDEF, vb0123xCDEF, va5x0123, 0);
      vacc6x0123 = vdotq_lane_s32(vacc6x0123, vb0123x0123, va6x0123, 0);
      vacc6x4567 = vdotq_lane_s32(vacc6x4567, vb0123x4567, va6x0123, 0);
      vacc6x89AB = vdotq_lane_s32(vacc6x89AB, vb0123x89AB, va6x0123, 0);
      vacc6xCDEF = vdotq_lane_s32(vacc6xCDEF, vb0123xCDEF, va6x0123, 0);
      vacc7x0123 = vdotq_lane_s32(vacc7x0123, vb0123x0123, va7x0123, 0);
      vacc7x4567 = vdotq_lane_s32(vacc7x4567, vb0123x4567, va7x0123, 0);
      vacc7x89AB = vdotq_lane_s32(vacc7x89AB, vb0123x89AB, va7x0123, 0);
      vacc7xCDEF = vdotq_lane_s32(vacc7xCDEF, vb0123xCDEF, va7x0123, 0);
    }
    }

    float32x4_t vout0x0123 = vcvtq_f32_s32(vacc0x0123);
    float32x4_t vout0x4567 = vcvtq_f32_s32(vacc0x4567);
    float32x4_t vout0x89AB = vcvtq_f32_s32(vacc0x89AB);
    float32x4_t vout0xCDEF = vcvtq_f32_s32(vacc0xCDEF);
    float32x4_t vout1x0123 = vcvtq_f32_s32(vacc1x0123);
    float32x4_t vout1x4567 = vcvtq_f32_s32(vacc1x4567);
    float32x4_t vout1x89AB = vcvtq_f32_s32(vacc1x89AB);
    float32x4_t vout1xCDEF = vcvtq_f32_s32(vacc1xCDEF);
    float32x4_t vout2x0123 = vcvtq_f32_s32(vacc2x0123);
    float32x4_t vout2x4567 = vcvtq_f32_s32(vacc2x4567);
    float32x4_t vout2x89AB = vcvtq_f32_s32(vacc2x89AB);
    float32x4_t vout2xCDEF = vcvtq_f32_s32(vacc2xCDEF);
    float32x4_t vout3x0123 = vcvtq_f32_s32(vacc3x0123);
    float32x4_t vout3x4567 = vcvtq_f32_s32(vacc3x4567);
    float32x4_t vout3x89AB = vcvtq_f32_s32(vacc3x89AB);
    float32x4_t vout3xCDEF = vcvtq_f32_s32(vacc3xCDEF);
    float32x4_t vout4x0123 = vcvtq_f32_s32(vacc4x0123);
    float32x4_t vout4x4567 = vcvtq_f32_s32(vacc4x4567);
    float32x4_t vout4x89AB = vcvtq_f32_s32(vacc4x89AB);
    float32x4_t vout4xCDEF = vcvtq_f32_s32(vacc4xCDEF);
    float32x4_t vout5x0123 = vcvtq_f32_s32(vacc5x0123);
    float32x4_t vout5x4567 = vcvtq_f32_s32(vacc5x4567);
    float32x4_t vout5x89AB = vcvtq_f32_s32(vacc5x89AB);
    float32x4_t vout5xCDEF = vcvtq_f32_s32(vacc5xCDEF);
    float32x4_t vout6x0123 = vcvtq_f32_s32(vacc6x0123);
    float32x4_t vout6x4567 = vcvtq_f32_s32(vacc6x4567);
    float32x4_t vout6x89AB = vcvtq_f32_s32(vacc6x89AB);
    float32x4_t vout6xCDEF = vcvtq_f32_s32(vacc6xCDEF);
    float32x4_t vout7x0123 = vcvtq_f32_s32(vacc7x0123);
    float32x4_t vout7x4567 = vcvtq_f32_s32(vacc7x4567);
    float32x4_t vout7x89AB = vcvtq_f32_s32(vacc7x89AB);
    float32x4_t vout7xCDEF = vcvtq_f32_s32(vacc7xCDEF);
    const float32x4_t vtwo = vdupq_n_f32(2.0f);
    const float32x4_t kernel_zero_points_0123 = vld1q_f32(kzp); kzp = (const float*)kzp + 4;
    const float32x4_t biased_kernel_zero_points_0123 = vaddq_f32(kernel_zero_points_0123, vtwo);
    const float32x4_t kernel_zero_points_4567 = vld1q_f32(kzp); kzp = (const float*)kzp + 4;
    const float32x4_t biased_kernel_zero_points_4567 = vaddq_f32(kernel_zero_points_4567, vtwo);
    const float32x4_t kernel_zero_points_89AB = vld1q_f32(kzp); kzp = (const float*)kzp + 4;
    const float32x4_t biased_kernel_zero_points_89AB = vaddq_f32(kernel_zero_points_89AB, vtwo);
    const float32x4_t kernel_zero_points_CDEF = vld1q_f32(kzp); kzp = (const float*)kzp + 4;
    const float32x4_t biased_kernel_zero_points_CDEF = vaddq_f32(kernel_zero_points_CDEF, vtwo);

    // Subtract out the scaled left-hand row sums.
    const float32x4_t lh_row_sum_0 = vld1q_dup_f32(&row_sum[0]);
    vout0x0123 = vfmsq_f32(vout0x0123, biased_kernel_zero_points_0123, lh_row_sum_0);
    vout0x4567 = vfmsq_f32(vout0x4567, biased_kernel_zero_points_4567, lh_row_sum_0);
    vout0x89AB = vfmsq_f32(vout0x89AB, biased_kernel_zero_points_89AB, lh_row_sum_0);
    vout0xCDEF = vfmsq_f32(vout0xCDEF, biased_kernel_zero_points_CDEF, lh_row_sum_0);
    const float32x4_t lh_row_sum_1 = vld1q_dup_f32(&row_sum[1]);
    vout1x0123 = vfmsq_f32(vout1x0123, biased_kernel_zero_points_0123, lh_row_sum_1);
    vout1x4567 = vfmsq_f32(vout1x4567, biased_kernel_zero_points_4567, lh_row_sum_1);
    vout1x89AB = vfmsq_f32(vout1x89AB, biased_kernel_zero_points_89AB, lh_row_sum_1);
    vout1xCDEF = vfmsq_f32(vout1xCDEF, biased_kernel_zero_points_CDEF, lh_row_sum_1);
    const float32x4_t lh_row_sum_2 = vld1q_dup_f32(&row_sum[2]);
    vout2x0123 = vfmsq_f32(vout2x0123, biased_kernel_zero_points_0123, lh_row_sum_2);
    vout2x4567 = vfmsq_f32(vout2x4567, biased_kernel_zero_points_4567, lh_row_sum_2);
    vout2x89AB = vfmsq_f32(vout2x89AB, biased_kernel_zero_points_89AB, lh_row_sum_2);
    vout2xCDEF = vfmsq_f32(vout2xCDEF, biased_kernel_zero_points_CDEF, lh_row_sum_2);
    const float32x4_t lh_row_sum_3 = vld1q_dup_f32(&row_sum[3]);
    vout3x0123 = vfmsq_f32(vout3x0123, biased_kernel_zero_points_0123, lh_row_sum_3);
    vout3x4567 = vfmsq_f32(vout3x4567, biased_kernel_zero_points_4567, lh_row_sum_3);
    vout3x89AB = vfmsq_f32(vout3x89AB, biased_kernel_zero_points_89AB, lh_row_sum_3);
    vout3xCDEF = vfmsq_f32(vout3xCDEF, biased_kernel_zero_points_CDEF, lh_row_sum_3);
    const float32x4_t lh_row_sum_4 = vld1q_dup_f32(&row_sum[4]);
    vout4x0123 = vfmsq_f32(vout4x0123, biased_kernel_zero_points_0123, lh_row_sum_4);
    vout4x4567 = vfmsq_f32(vout4x4567, biased_kernel_zero_points_4567, lh_row_sum_4);
    vout4x89AB = vfmsq_f32(vout4x89AB, biased_kernel_zero_points_89AB, lh_row_sum_4);
    vout4xCDEF = vfmsq_f32(vout4xCDEF, biased_kernel_zero_points_CDEF, lh_row_sum_4);
    const float32x4_t lh_row_sum_5 = vld1q_dup_f32(&row_sum[5]);
    vout5x0123 = vfmsq_f32(vout5x0123, biased_kernel_zero_points_0123, lh_row_sum_5);
    vout5x4567 = vfmsq_f32(vout5x4567, biased_kernel_zero_points_4567, lh_row_sum_5);
    vout5x89AB = vfmsq_f32(vout5x89AB, biased_kernel_zero_points_89AB, lh_row_sum_5);
    vout5xCDEF = vfmsq_f32(vout5xCDEF, biased_kernel_zero_points_CDEF, lh_row_sum_5);
    const float32x4_t lh_row_sum_6 = vld1q_dup_f32(&row_sum[6]);
    vout6x0123 = vfmsq_f32(vout6x0123, biased_kernel_zero_points_0123, lh_row_sum_6);
    vout6x4567 = vfmsq_f32(vout6x4567, biased_kernel_zero_points_4567, lh_row_sum_6);
    vout6x89AB = vfmsq_f32(vout6x89AB, biased_kernel_zero_points_89AB, lh_row_sum_6);
    vout6xCDEF = vfmsq_f32(vout6xCDEF, biased_kernel_zero_points_CDEF, lh_row_sum_6);
    const float32x4_t lh_row_sum_7 = vld1q_dup_f32(&row_sum[7]);
    vout7x0123 = vfmsq_f32(vout7x0123, biased_kernel_zero_points_0123, lh_row_sum_7);
    vout7x4567 = vfmsq_f32(vout7x4567, biased_kernel_zero_points_4567, lh_row_sum_7);
    vout7x89AB = vfmsq_f32(vout7x89AB, biased_kernel_zero_points_89AB, lh_row_sum_7);
    vout7xCDEF = vfmsq_f32(vout7xCDEF, biased_kernel_zero_points_CDEF, lh_row_sum_7);

    // Add the product of left/right-hand zero points and `kc`.
    const float32x4_t vscaled_input_zero_point_0 =
      vdupq_n_f32((float)original_kc * quantization_params[0].zero_point);
    const float32x4_t vscaled_input_zero_point_1 =
      vdupq_n_f32((float)original_kc * quantization_params[1].zero_point);
    const float32x4_t vscaled_input_zero_point_2 =
      vdupq_n_f32((float)original_kc * quantization_params[2].zero_point);
    const float32x4_t vscaled_input_zero_point_3 =
      vdupq_n_f32((float)original_kc * quantization_params[3].zero_point);
    const float32x4_t vscaled_input_zero_point_4 =
      vdupq_n_f32((float)original_kc * quantization_params[4].zero_point);
    const float32x4_t vscaled_input_zero_point_5 =
      vdupq_n_f32((float)original_kc * quantization_params[5].zero_point);
    const float32x4_t vscaled_input_zero_point_6 =
      vdupq_n_f32((float)original_kc * quantization_params[6].zero_point);
    const float32x4_t vscaled_input_zero_point_7 =
      vdupq_n_f32((float)original_kc * quantization_params[7].zero_point);
    vout0x0123 =
      vmlaq_f32(vout0x0123, kernel_zero_points_0123, vscaled_input_zero_point_0);
    vout0x4567 =
      vmlaq_f32(vout0x4567, kernel_zero_points_4567, vscaled_input_zero_point_0);
    vout0x89AB =
      vmlaq_f32(vout0x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_0);
    vout0xCDEF =
      vmlaq_f32(vout0xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_0);
    vout1x0123 =
      vmlaq_f32(vout1x0123, kernel_zero_points_0123, vscaled_input_zero_point_1);
    vout1x4567 =
      vmlaq_f32(vout1x4567, kernel_zero_points_4567, vscaled_input_zero_point_1);
    vout1x89AB =
      vmlaq_f32(vout1x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_1);
    vout1xCDEF =
      vmlaq_f32(vout1xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_1);
    vout2x0123 =
      vmlaq_f32(vout2x0123, kernel_zero_points_0123, vscaled_input_zero_point_2);
    vout2x4567 =
      vmlaq_f32(vout2x4567, kernel_zero_points_4567, vscaled_input_zero_point_2);
    vout2x89AB =
      vmlaq_f32(vout2x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_2);
    vout2xCDEF =
      vmlaq_f32(vout2xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_2);
    vout3x0123 =
      vmlaq_f32(vout3x0123, kernel_zero_points_0123, vscaled_input_zero_point_3);
    vout3x4567 =
      vmlaq_f32(vout3x4567, kernel_zero_points_4567, vscaled_input_zero_point_3);
    vout3x89AB =
      vmlaq_f32(vout3x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_3);
    vout3xCDEF =
      vmlaq_f32(vout3xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_3);
    vout4x0123 =
      vmlaq_f32(vout4x0123, kernel_zero_points_0123, vscaled_input_zero_point_4);
    vout4x4567 =
      vmlaq_f32(vout4x4567, kernel_zero_points_4567, vscaled_input_zero_point_4);
    vout4x89AB =
      vmlaq_f32(vout4x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_4);
    vout4xCDEF =
      vmlaq_f32(vout4xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_4);
    vout5x0123 =
      vmlaq_f32(vout5x0123, kernel_zero_points_0123, vscaled_input_zero_point_5);
    vout5x4567 =
      vmlaq_f32(vout5x4567, kernel_zero_points_4567, vscaled_input_zero_point_5);
    vout5x89AB =
      vmlaq_f32(vout5x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_5);
    vout5xCDEF =
      vmlaq_f32(vout5xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_5);
    vout6x0123 =
      vmlaq_f32(vout6x0123, kernel_zero_points_0123, vscaled_input_zero_point_6);
    vout6x4567 =
      vmlaq_f32(vout6x4567, kernel_zero_points_4567, vscaled_input_zero_point_6);
    vout6x89AB =
      vmlaq_f32(vout6x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_6);
    vout6xCDEF =
      vmlaq_f32(vout6xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_6);
    vout7x0123 =
      vmlaq_f32(vout7x0123, kernel_zero_points_0123, vscaled_input_zero_point_7);
    vout7x4567 =
      vmlaq_f32(vout7x4567, kernel_zero_points_4567, vscaled_input_zero_point_7);
    vout7x89AB =
      vmlaq_f32(vout7x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_7);
    vout7xCDEF =
      vmlaq_f32(vout7xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_7);
    const float32x4_t vinput_scale01 = vreinterpretq_f32_s32(vld1q_s32(&quantization_params[0].zero_point));
    vout0x0123 = vmulq_lane_f32(vout0x0123, vget_low_f32(vinput_scale01), 1);
    vout1x0123 = vmulq_lane_f32(vout1x0123, vget_high_f32(vinput_scale01), 1);
    vout0x4567 = vmulq_lane_f32(vout0x4567, vget_low_f32(vinput_scale01), 1);
    vout1x4567 = vmulq_lane_f32(vout1x4567, vget_high_f32(vinput_scale01), 1);
    vout0x89AB = vmulq_lane_f32(vout0x89AB, vget_low_f32(vinput_scale01), 1);
    vout1x89AB = vmulq_lane_f32(vout1x89AB, vget_high_f32(vinput_scale01), 1);
    vout0xCDEF = vmulq_lane_f32(vout0xCDEF, vget_low_f32(vinput_scale01), 1);
    vout1xCDEF = vmulq_lane_f32(vout1xCDEF, vget_high_f32(vinput_scale01), 1);
    const float32x4_t vinput_scale23 = vreinterpretq_f32_s32(vld1q_s32(&quantization_params[2].zero_point));
    vout2x0123 = vmulq_lane_f32(vout2x0123, vget_low_f32(vinput_scale23), 1);
    vout3x0123 = vmulq_lane_f32(vout3x0123, vget_high_f32(vinput_scale23), 1);
    vout2x4567 = vmulq_lane_f32(vout2x4567, vget_low_f32(vinput_scale23), 1);
    vout3x4567 = vmulq_lane_f32(vout3x4567, vget_high_f32(vinput_scale23), 1);
    vout2x89AB = vmulq_lane_f32(vout2x89AB, vget_low_f32(vinput_scale23), 1);
    vout3x89AB = vmulq_lane_f32(vout3x89AB, vget_high_f32(vinput_scale23), 1);
    vout2xCDEF = vmulq_lane_f32(vout2xCDEF, vget_low_f32(vinput_scale23), 1);
    vout3xCDEF = vmulq_lane_f32(vout3xCDEF, vget_high_f32(vinput_scale23), 1);
    const float32x4_t vinput_scale45 = vreinterpretq_f32_s32(vld1q_s32(&quantization_params[4].zero_point));
    vout4x0123 = vmulq_lane_f32(vout4x0123, vget_low_f32(vinput_scale45), 1);
    vout5x0123 = vmulq_lane_f32(vout5x0123, vget_high_f32(vinput_scale45), 1);
    vout4x4567 = vmulq_lane_f32(vout4x4567, vget_low_f32(vinput_scale45), 1);
    vout5x4567 = vmulq_lane_f32(vout5x4567, vget_high_f32(vinput_scale45), 1);
    vout4x89AB = vmulq_lane_f32(vout4x89AB, vget_low_f32(vinput_scale45), 1);
    vout5x89AB = vmulq_lane_f32(vout5x89AB, vget_high_f32(vinput_scale45), 1);
    vout4xCDEF = vmulq_lane_f32(vout4xCDEF, vget_low_f32(vinput_scale45), 1);
    vout5xCDEF = vmulq_lane_f32(vout5xCDEF, vget_high_f32(vinput_scale45), 1);
    const float32x4_t vinput_scale67 = vreinterpretq_f32_s32(vld1q_s32(&quantization_params[6].zero_point));
    vout6x0123 = vmulq_lane_f32(vout6x0123, vget_low_f32(vinput_scale67), 1);
    vout7x0123 = vmulq_lane_f32(vout7x0123, vget_high_f32(vinput_scale67), 1);
    vout6x4567 = vmulq_lane_f32(vout6x4567, vget_low_f32(vinput_scale67), 1);
    vout7x4567 = vmulq_lane_f32(vout7x4567, vget_high_f32(vinput_scale67), 1);
    vout6x89AB = vmulq_lane_f32(vout6x89AB, vget_low_f32(vinput_scale67), 1);
    vout7x89AB = vmulq_lane_f32(vout7x89AB, vget_high_f32(vinput_scale67), 1);
    vout6xCDEF = vmulq_lane_f32(vout6xCDEF, vget_low_f32(vinput_scale67), 1);
    vout7xCDEF = vmulq_lane_f32(vout7xCDEF, vget_high_f32(vinput_scale67), 1);

    const float32x4_t vfilter_output_scale0123 = vld1q_f32(w); w = (const float*) w + 4;
    const float32x4_t vfilter_output_scale4567 = vld1q_f32(w); w = (const float*) w + 4;
    const float32x4_t vfilter_output_scale89AB = vld1q_f32(w); w = (const float*) w + 4;
    const float32x4_t vfilter_output_scaleCDEF = vld1q_f32(w); w = (const float*) w + 4;

    const float32x4_t vbias0123 = vld1q_f32(w); w = (const float*) w + 4;
    #if XNN_ARCH_ARM64
      vout0x0123 = vfmaq_f32(vbias0123, vout0x0123, vfilter_output_scale0123);
      vout1x0123 = vfmaq_f32(vbias0123, vout1x0123, vfilter_output_scale0123);
      vout2x0123 = vfmaq_f32(vbias0123, vout2x0123, vfilter_output_scale0123);
      vout3x0123 = vfmaq_f32(vbias0123, vout3x0123, vfilter_output_scale0123);
      vout4x0123 = vfmaq_f32(vbias0123, vout4x0123, vfilter_output_scale0123);
      vout5x0123 = vfmaq_f32(vbias0123, vout5x0123, vfilter_output_scale0123);
      vout6x0123 = vfmaq_f32(vbias0123, vout6x0123, vfilter_output_scale0123);
      vout7x0123 = vfmaq_f32(vbias0123, vout7x0123, vfilter_output_scale0123);
    #else
      vout0x0123 = vmlaq_f32(vbias0123, vout0x0123, vfilter_output_scale0123);
      vout1x0123 = vmlaq_f32(vbias0123, vout1x0123, vfilter_output_scale0123);
      vout2x0123 = vmlaq_f32(vbias0123, vout2x0123, vfilter_output_scale0123);
      vout3x0123 = vmlaq_f32(vbias0123, vout3x0123, vfilter_output_scale0123);
      vout4x0123 = vmlaq_f32(vbias0123, vout4x0123, vfilter_output_scale0123);
      vout5x0123 = vmlaq_f32(vbias0123, vout5x0123, vfilter_output_scale0123);
      vout6x0123 = vmlaq_f32(vbias0123, vout6x0123, vfilter_output_scale0123);
      vout7x0123 = vmlaq_f32(vbias0123, vout7x0123, vfilter_output_scale0123);
    #endif
    const float32x4_t vbias4567 = vld1q_f32(w); w = (const float*) w + 4;
    #if XNN_ARCH_ARM64
      vout0x4567 = vfmaq_f32(vbias4567, vout0x4567, vfilter_output_scale4567);
      vout1x4567 = vfmaq_f32(vbias4567, vout1x4567, vfilter_output_scale4567);
      vout2x4567 = vfmaq_f32(vbias4567, vout2x4567, vfilter_output_scale4567);
      vout3x4567 = vfmaq_f32(vbias4567, vout3x4567, vfilter_output_scale4567);
      vout4x4567 = vfmaq_f32(vbias4567, vout4x4567, vfilter_output_scale4567);
      vout5x4567 = vfmaq_f32(vbias4567, vout5x4567, vfilter_output_scale4567);
      vout6x4567 = vfmaq_f32(vbias4567, vout6x4567, vfilter_output_scale4567);
      vout7x4567 = vfmaq_f32(vbias4567, vout7x4567, vfilter_output_scale4567);
    #else
      vout0x4567 = vmlaq_f32(vbias4567, vout0x4567, vfilter_output_scale4567);
      vout1x4567 = vmlaq_f32(vbias4567, vout1x4567, vfilter_output_scale4567);
      vout2x4567 = vmlaq_f32(vbias4567, vout2x4567, vfilter_output_scale4567);
      vout3x4567 = vmlaq_f32(vbias4567, vout3x4567, vfilter_output_scale4567);
      vout4x4567 = vmlaq_f32(vbias4567, vout4x4567, vfilter_output_scale4567);
      vout5x4567 = vmlaq_f32(vbias4567, vout5x4567, vfilter_output_scale4567);
      vout6x4567 = vmlaq_f32(vbias4567, vout6x4567, vfilter_output_scale4567);
      vout7x4567 = vmlaq_f32(vbias4567, vout7x4567, vfilter_output_scale4567);
    #endif
    const float32x4_t vbias89AB = vld1q_f32(w); w = (const float*) w + 4;
    #if XNN_ARCH_ARM64
      vout0x89AB = vfmaq_f32(vbias89AB, vout0x89AB, vfilter_output_scale89AB);
      vout1x89AB = vfmaq_f32(vbias89AB, vout1x89AB, vfilter_output_scale89AB);
      vout2x89AB = vfmaq_f32(vbias89AB, vout2x89AB, vfilter_output_scale89AB);
      vout3x89AB = vfmaq_f32(vbias89AB, vout3x89AB, vfilter_output_scale89AB);
      vout4x89AB = vfmaq_f32(vbias89AB, vout4x89AB, vfilter_output_scale89AB);
      vout5x89AB = vfmaq_f32(vbias89AB, vout5x89AB, vfilter_output_scale89AB);
      vout6x89AB = vfmaq_f32(vbias89AB, vout6x89AB, vfilter_output_scale89AB);
      vout7x89AB = vfmaq_f32(vbias89AB, vout7x89AB, vfilter_output_scale89AB);
    #else
      vout0x89AB = vmlaq_f32(vbias89AB, vout0x89AB, vfilter_output_scale89AB);
      vout1x89AB = vmlaq_f32(vbias89AB, vout1x89AB, vfilter_output_scale89AB);
      vout2x89AB = vmlaq_f32(vbias89AB, vout2x89AB, vfilter_output_scale89AB);
      vout3x89AB = vmlaq_f32(vbias89AB, vout3x89AB, vfilter_output_scale89AB);
      vout4x89AB = vmlaq_f32(vbias89AB, vout4x89AB, vfilter_output_scale89AB);
      vout5x89AB = vmlaq_f32(vbias89AB, vout5x89AB, vfilter_output_scale89AB);
      vout6x89AB = vmlaq_f32(vbias89AB, vout6x89AB, vfilter_output_scale89AB);
      vout7x89AB = vmlaq_f32(vbias89AB, vout7x89AB, vfilter_output_scale89AB);
    #endif
    const float32x4_t vbiasCDEF = vld1q_f32(w); w = (const float*) w + 4;
    #if XNN_ARCH_ARM64
      vout0xCDEF = vfmaq_f32(vbiasCDEF, vout0xCDEF, vfilter_output_scaleCDEF);
      vout1xCDEF = vfmaq_f32(vbiasCDEF, vout1xCDEF, vfilter_output_scaleCDEF);
      vout2xCDEF = vfmaq_f32(vbiasCDEF, vout2xCDEF, vfilter_output_scaleCDEF);
      vout3xCDEF = vfmaq_f32(vbiasCDEF, vout3xCDEF, vfilter_output_scaleCDEF);
      vout4xCDEF = vfmaq_f32(vbiasCDEF, vout4xCDEF, vfilter_output_scaleCDEF);
      vout5xCDEF = vfmaq_f32(vbiasCDEF, vout5xCDEF, vfilter_output_scaleCDEF);
      vout6xCDEF = vfmaq_f32(vbiasCDEF, vout6xCDEF, vfilter_output_scaleCDEF);
      vout7xCDEF = vfmaq_f32(vbiasCDEF, vout7xCDEF, vfilter_output_scaleCDEF);
    #else
      vout0xCDEF = vmlaq_f32(vbiasCDEF, vout0xCDEF, vfilter_output_scaleCDEF);
      vout1xCDEF = vmlaq_f32(vbiasCDEF, vout1xCDEF, vfilter_output_scaleCDEF);
      vout2xCDEF = vmlaq_f32(vbiasCDEF, vout2xCDEF, vfilter_output_scaleCDEF);
      vout3xCDEF = vmlaq_f32(vbiasCDEF, vout3xCDEF, vfilter_output_scaleCDEF);
      vout4xCDEF = vmlaq_f32(vbiasCDEF, vout4xCDEF, vfilter_output_scaleCDEF);
      vout5xCDEF = vmlaq_f32(vbiasCDEF, vout5xCDEF, vfilter_output_scaleCDEF);
      vout6xCDEF = vmlaq_f32(vbiasCDEF, vout6xCDEF, vfilter_output_scaleCDEF);
      vout7xCDEF = vmlaq_f32(vbiasCDEF, vout7xCDEF, vfilter_output_scaleCDEF);
    #endif

    float16x8_t vfp16out0x01234567 = vcombine_f16(vcvt_f16_f32(vout0x0123), vcvt_f16_f32(vout0x4567));
    float16x8_t vfp16out0x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout0x89AB), vcvt_f16_f32(vout0xCDEF));
    float16x8_t vfp16out1x01234567 = vcombine_f16(vcvt_f16_f32(vout1x0123), vcvt_f16_f32(vout1x4567));
    float16x8_t vfp16out1x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout1x89AB), vcvt_f16_f32(vout1xCDEF));
    float16x8_t vfp16out2x01234567 = vcombine_f16(vcvt_f16_f32(vout2x0123), vcvt_f16_f32(vout2x4567));
    float16x8_t vfp16out2x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout2x89AB), vcvt_f16_f32(vout2xCDEF));
    float16x8_t vfp16out3x01234567 = vcombine_f16(vcvt_f16_f32(vout3x0123), vcvt_f16_f32(vout3x4567));
    float16x8_t vfp16out3x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout3x89AB), vcvt_f16_f32(vout3xCDEF));
    float16x8_t vfp16out4x01234567 = vcombine_f16(vcvt_f16_f32(vout4x0123), vcvt_f16_f32(vout4x4567));
    float16x8_t vfp16out4x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout4x89AB), vcvt_f16_f32(vout4xCDEF));
    float16x8_t vfp16out5x01234567 = vcombine_f16(vcvt_f16_f32(vout5x0123), vcvt_f16_f32(vout5x4567));
    float16x8_t vfp16out5x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout5x89AB), vcvt_f16_f32(vout5xCDEF));
    float16x8_t vfp16out6x01234567 = vcombine_f16(vcvt_f16_f32(vout6x0123), vcvt_f16_f32(vout6x4567));
    float16x8_t vfp16out6x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout6x89AB), vcvt_f16_f32(vout6xCDEF));
    float16x8_t vfp16out7x01234567 = vcombine_f16(vcvt_f16_f32(vout7x0123), vcvt_f16_f32(vout7x4567));
    float16x8_t vfp16out7x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout7x89AB), vcvt_f16_f32(vout7xCDEF));

    const float16x8_t voutput_min = vreinterpretq_f16_u16(vld1q_dup_u16((const uint16_t*) &params->scalar.min));
    vfp16out0x01234567 = vmaxq_f16(vfp16out0x01234567, voutput_min);
    vfp16out0x89ABCDEF = vmaxq_f16(vfp16out0x89ABCDEF, voutput_min);
    vfp16out1x01234567 = vmaxq_f16(vfp16out1x01234567, voutput_min);
    vfp16out1x89ABCDEF = vmaxq_f16(vfp16out1x89ABCDEF, voutput_min);
    vfp16out2x01234567 = vmaxq_f16(vfp16out2x01234567, voutput_min);
    vfp16out2x89ABCDEF = vmaxq_f16(vfp16out2x89ABCDEF, voutput_min);
    vfp16out3x01234567 = vmaxq_f16(vfp16out3x01234567, voutput_min);
    vfp16out3x89ABCDEF = vmaxq_f16(vfp16out3x89ABCDEF, voutput_min);
    vfp16out4x01234567 = vmaxq_f16(vfp16out4x01234567, voutput_min);
    vfp16out4x89ABCDEF = vmaxq_f16(vfp16out4x89ABCDEF, voutput_min);
    vfp16out5x01234567 = vmaxq_f16(vfp16out5x01234567, voutput_min);
    vfp16out5x89ABCDEF = vmaxq_f16(vfp16out5x89ABCDEF, voutput_min);
    vfp16out6x01234567 = vmaxq_f16(vfp16out6x01234567, voutput_min);
    vfp16out6x89ABCDEF = vmaxq_f16(vfp16out6x89ABCDEF, voutput_min);
    vfp16out7x01234567 = vmaxq_f16(vfp16out7x01234567, voutput_min);
    vfp16out7x89ABCDEF = vmaxq_f16(vfp16out7x89ABCDEF, voutput_min);
    const float16x8_t voutput_max = vreinterpretq_f16_u16(vld1q_dup_u16((const uint16_t*) &params->scalar.max));
    vfp16out0x01234567 = vminq_f16(vfp16out0x01234567, voutput_max);
    vfp16out0x89ABCDEF = vminq_f16(vfp16out0x89ABCDEF, voutput_max);
    vfp16out1x01234567 = vminq_f16(vfp16out1x01234567, voutput_max);
    vfp16out1x89ABCDEF = vminq_f16(vfp16out1x89ABCDEF, voutput_max);
    vfp16out2x01234567 = vminq_f16(vfp16out2x01234567, voutput_max);
    vfp16out2x89ABCDEF = vminq_f16(vfp16out2x89ABCDEF, voutput_max);
    vfp16out3x01234567 = vminq_f16(vfp16out3x01234567, voutput_max);
    vfp16out3x89ABCDEF = vminq_f16(vfp16out3x89ABCDEF, voutput_max);
    vfp16out4x01234567 = vminq_f16(vfp16out4x01234567, voutput_max);
    vfp16out4x89ABCDEF = vminq_f16(vfp16out4x89ABCDEF, voutput_max);
    vfp16out5x01234567 = vminq_f16(vfp16out5x01234567, voutput_max);
    vfp16out5x89ABCDEF = vminq_f16(vfp16out5x89ABCDEF, voutput_max);
    vfp16out6x01234567 = vminq_f16(vfp16out6x01234567, voutput_max);
    vfp16out6x89ABCDEF = vminq_f16(vfp16out6x89ABCDEF, voutput_max);
    vfp16out7x01234567 = vminq_f16(vfp16out7x01234567, voutput_max);
    vfp16out7x89ABCDEF = vminq_f16(vfp16out7x89ABCDEF, voutput_max);
    if XNN_LIKELY(nc >= 16) {
      vst1q_u16(c0, vreinterpretq_u16_f16(vfp16out0x01234567));
      vst1q_u16(c0 + 8, vreinterpretq_u16_f16(vfp16out0x89ABCDEF));
      vst1q_u16(c1, vreinterpretq_u16_f16(vfp16out1x01234567));
      vst1q_u16(c1 + 8, vreinterpretq_u16_f16(vfp16out1x89ABCDEF));
      vst1q_u16(c2, vreinterpretq_u16_f16(vfp16out2x01234567));
      vst1q_u16(c2 + 8, vreinterpretq_u16_f16(vfp16out2x89ABCDEF));
      vst1q_u16(c3, vreinterpretq_u16_f16(vfp16out3x01234567));
      vst1q_u16(c3 + 8, vreinterpretq_u16_f16(vfp16out3x89ABCDEF));
      vst1q_u16(c4, vreinterpretq_u16_f16(vfp16out4x01234567));
      vst1q_u16(c4 + 8, vreinterpretq_u16_f16(vfp16out4x89ABCDEF));
      vst1q_u16(c5, vreinterpretq_u16_f16(vfp16out5x01234567));
      vst1q_u16(c5 + 8, vreinterpretq_u16_f16(vfp16out5x89ABCDEF));
      vst1q_u16(c6, vreinterpretq_u16_f16(vfp16out6x01234567));
      vst1q_u16(c6 + 8, vreinterpretq_u16_f16(vfp16out6x89ABCDEF));
      vst1q_u16(c7, vreinterpretq_u16_f16(vfp16out7x01234567));
      vst1q_u16(c7 + 8, vreinterpretq_u16_f16(vfp16out7x89ABCDEF));

      a0 = (const int8_t*) ((uintptr_t) a0 - kc);
      a1 = (const int8_t*) ((uintptr_t) a1 - kc);
      a2 = (const int8_t*) ((uintptr_t) a2 - kc);
      a3 = (const int8_t*) ((uintptr_t) a3 - kc);
      a4 = (const int8_t*) ((uintptr_t) a4 - kc);
      a5 = (const int8_t*) ((uintptr_t) a5 - kc);
      a6 = (const int8_t*) ((uintptr_t) a6 - kc);
      a7 = (const int8_t*) ((uintptr_t) a7 - kc);

      c0 = (uint16_t*) ((uintptr_t) c0 + cn_stride);
      c1 = (uint16_t*) ((uintptr_t) c1 + cn_stride);
      c2 = (uint16_t*) ((uintptr_t) c2 + cn_stride);
      c3 = (uint16_t*) ((uintptr_t) c3 + cn_stride);
      c4 = (uint16_t*) ((uintptr_t) c4 + cn_stride);
      c5 = (uint16_t*) ((uintptr_t) c5 + cn_stride);
      c6 = (uint16_t*) ((uintptr_t) c6 + cn_stride);
      c7 = (uint16_t*) ((uintptr_t) c7 + cn_stride);

      nc -= 16;
    } else {
     if (nc & 8) {
       vst1q_u16(c0, vreinterpretq_u16_f16(vfp16out0x01234567)); c0 += 8;
       vfp16out0x01234567 = vfp16out0x89ABCDEF;
       vst1q_u16(c1, vreinterpretq_u16_f16(vfp16out1x01234567)); c1 += 8;
       vfp16out1x01234567 = vfp16out1x89ABCDEF;
       vst1q_u16(c2, vreinterpretq_u16_f16(vfp16out2x01234567)); c2 += 8;
       vfp16out2x01234567 = vfp16out2x89ABCDEF;
       vst1q_u16(c3, vreinterpretq_u16_f16(vfp16out3x01234567)); c3 += 8;
       vfp16out3x01234567 = vfp16out3x89ABCDEF;
       vst1q_u16(c4, vreinterpretq_u16_f16(vfp16out4x01234567)); c4 += 8;
       vfp16out4x01234567 = vfp16out4x89ABCDEF;
       vst1q_u16(c5, vreinterpretq_u16_f16(vfp16out5x01234567)); c5 += 8;
       vfp16out5x01234567 = vfp16out5x89ABCDEF;
       vst1q_u16(c6, vreinterpretq_u16_f16(vfp16out6x01234567)); c6 += 8;
       vfp16out6x01234567 = vfp16out6x89ABCDEF;
       vst1q_u16(c7, vreinterpretq_u16_f16(vfp16out7x01234567)); c7 += 8;
       vfp16out7x01234567 = vfp16out7x89ABCDEF;
     }
     float16x4_t vfp16out0x0123 = vget_low_f16(vfp16out0x01234567);
     float16x4_t vfp16out1x0123 = vget_low_f16(vfp16out1x01234567);
     float16x4_t vfp16out2x0123 = vget_low_f16(vfp16out2x01234567);
     float16x4_t vfp16out3x0123 = vget_low_f16(vfp16out3x01234567);
     float16x4_t vfp16out4x0123 = vget_low_f16(vfp16out4x01234567);
     float16x4_t vfp16out5x0123 = vget_low_f16(vfp16out5x01234567);
     float16x4_t vfp16out6x0123 = vget_low_f16(vfp16out6x01234567);
     float16x4_t vfp16out7x0123 = vget_low_f16(vfp16out7x01234567);
     if (nc & 4) {
       vst1_u16(c0, vreinterpret_u16_f16(vfp16out0x0123)); c0 += 4;
       vst1_u16(c1, vreinterpret_u16_f16(vfp16out1x0123)); c1 += 4;
       vst1_u16(c2, vreinterpret_u16_f16(vfp16out2x0123)); c2 += 4;
       vst1_u16(c3, vreinterpret_u16_f16(vfp16out3x0123)); c3 += 4;
       vst1_u16(c4, vreinterpret_u16_f16(vfp16out4x0123)); c4 += 4;
       vst1_u16(c5, vreinterpret_u16_f16(vfp16out5x0123)); c5 += 4;
       vst1_u16(c6, vreinterpret_u16_f16(vfp16out6x0123)); c6 += 4;
       vst1_u16(c7, vreinterpret_u16_f16(vfp16out7x0123)); c7 += 4;
       vfp16out0x0123 = vget_high_f16(vfp16out0x01234567);
       vfp16out1x0123 = vget_high_f16(vfp16out1x01234567);
       vfp16out2x0123 = vget_high_f16(vfp16out2x01234567);
       vfp16out3x0123 = vget_high_f16(vfp16out3x01234567);
       vfp16out4x0123 = vget_high_f16(vfp16out4x01234567);
       vfp16out5x0123 = vget_high_f16(vfp16out5x01234567);
       vfp16out6x0123 = vget_high_f16(vfp16out6x01234567);
       vfp16out7x0123 = vget_high_f16(vfp16out7x01234567);
     }
     if (nc & 2) {
       vst1_lane_u32((void*) c0, vreinterpret_u32_f16(vfp16out0x0123), 0); c0 += 2;
       vst1_lane_u32((void*) c1, vreinterpret_u32_f16(vfp16out1x0123), 0); c1 += 2;
       vst1_lane_u32((void*) c2, vreinterpret_u32_f16(vfp16out2x0123), 0); c2 += 2;
       vst1_lane_u32((void*) c3, vreinterpret_u32_f16(vfp16out3x0123), 0); c3 += 2;
       vst1_lane_u32((void*) c4, vreinterpret_u32_f16(vfp16out4x0123), 0); c4 += 2;
       vst1_lane_u32((void*) c5, vreinterpret_u32_f16(vfp16out5x0123), 0); c5 += 2;
       vst1_lane_u32((void*) c6, vreinterpret_u32_f16(vfp16out6x0123), 0); c6 += 2;
       vst1_lane_u32((void*) c7, vreinterpret_u32_f16(vfp16out7x0123), 0); c7 += 2;
       vfp16out0x0123 = vext_f16(vfp16out0x0123, vfp16out0x0123, 2);
       vfp16out1x0123 = vext_f16(vfp16out1x0123, vfp16out1x0123, 2);
       vfp16out2x0123 = vext_f16(vfp16out2x0123, vfp16out2x0123, 2);
       vfp16out3x0123 = vext_f16(vfp16out3x0123, vfp16out3x0123, 2);
       vfp16out4x0123 = vext_f16(vfp16out4x0123, vfp16out4x0123, 2);
       vfp16out5x0123 = vext_f16(vfp16out5x0123, vfp16out5x0123, 2);
       vfp16out6x0123 = vext_f16(vfp16out6x0123, vfp16out6x0123, 2);
       vfp16out7x0123 = vext_f16(vfp16out7x0123, vfp16out7x0123, 2);
     }
     if (nc & 1) {
       vst1_lane_u16(c0, vreinterpret_u16_f16(vfp16out0x0123), 0);
       vst1_lane_u16(c1, vreinterpret_u16_f16(vfp16out1x0123), 0);
       vst1_lane_u16(c2, vreinterpret_u16_f16(vfp16out2x0123), 0);
       vst1_lane_u16(c3, vreinterpret_u16_f16(vfp16out3x0123), 0);
       vst1_lane_u16(c4, vreinterpret_u16_f16(vfp16out4x0123), 0);
       vst1_lane_u16(c5, vreinterpret_u16_f16(vfp16out5x0123), 0);
       vst1_lane_u16(c6, vreinterpret_u16_f16(vfp16out6x0123), 0);
       vst1_lane_u16(c7, vreinterpret_u16_f16(vfp16out7x0123), 0);
     }
      nc = 0;
    }
  } while (nc != 0);
}
