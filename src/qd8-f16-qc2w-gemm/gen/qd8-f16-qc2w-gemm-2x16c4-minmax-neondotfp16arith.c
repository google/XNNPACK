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


void xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x16c4__neondotfp16arith(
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
  assert(mr <= 2);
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
  if XNN_UNPREDICTABLE(mr != 2) {
    a1 = a0;
    c1 = c0;
  }

  const uint8x16_t vmask03 = vmovq_n_u8(UINT8_C(0x03));
  const uint8x16_t vmask0c = vmovq_n_u8(UINT8_C(0x0C));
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
    // TODO: move kernel zero point after weights
    const void* kzp = w;
    w = (const float*)w + 16;
    int32x4_t vacc1x0x0123 = vdupq_n_s32(0);
    int32x4_t vacc1x0x4567 = vdupq_n_s32(0);
    int32x4_t vacc1x0x89AB = vdupq_n_s32(0);
    int32x4_t vacc1x0xCDEF = vdupq_n_s32(0);
    int32x4_t vacc1x1x0123 = vdupq_n_s32(0);
    int32x4_t vacc1x1x4567 = vdupq_n_s32(0);
    int32x4_t vacc1x1x89AB = vdupq_n_s32(0);
    int32x4_t vacc1x1xCDEF = vdupq_n_s32(0);

    // Inner accumulation loop along the 16 columns.
    size_t k = kc;
    // 4x partial unrolled loop to load 16 bytes at a time.
    while (k >= 16 * sizeof(int8_t)) {
      // Load a 2x16 block of activations.
      const int8x16_t va_0x16 = vld1q_s8(a0); a0 += 16;
      const int8x16_t va_1x16 = vld1q_s8(a1); a1 += 16;

      // Load a 16x16 block of weights.
      const uint8x16_t vbb0123x16 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb4567x16 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb89ABx16 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbbCDEFx16 = vld1q_u8(w); w = (const uint8_t*) w + 16;

      // First crumb (bits [1:0], scale 1 -> vacc).
      const int8x16_t vb0123x0123 = vreinterpretq_s8_u8(vandq_u8(vbb0123x16, vmask03));
      const int8x16_t vb4567x0123 = vreinterpretq_s8_u8(vandq_u8(vbb4567x16, vmask03));
      const int8x16_t vb89ABx0123 = vreinterpretq_s8_u8(vandq_u8(vbb89ABx16, vmask03));
      const int8x16_t vbCDEFx0123 = vreinterpretq_s8_u8(vandq_u8(vbbCDEFx16, vmask03));
      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x0123, vget_low_s8(va_0x16), 0);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb4567x0123, vget_low_s8(va_0x16), 0);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb89ABx0123, vget_low_s8(va_0x16), 0);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vbCDEFx0123, vget_low_s8(va_0x16), 0);
      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x0123, vget_low_s8(va_1x16), 0);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb4567x0123, vget_low_s8(va_1x16), 0);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb89ABx0123, vget_low_s8(va_1x16), 0);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vbCDEFx0123, vget_low_s8(va_1x16), 0);

      // Second crumb (bits [3:2], scale 4 -> vacc1x).
      const int8x16_t vb0123x4567 = vreinterpretq_s8_u8(vandq_u8(vbb0123x16, vmask0c));
      const int8x16_t vb4567x4567 = vreinterpretq_s8_u8(vandq_u8(vbb4567x16, vmask0c));
      const int8x16_t vb89ABx4567 = vreinterpretq_s8_u8(vandq_u8(vbb89ABx16, vmask0c));
      const int8x16_t vbCDEFx4567 = vreinterpretq_s8_u8(vandq_u8(vbbCDEFx16, vmask0c));
      vacc1x0x0123 = vdotq_lane_s32(vacc1x0x0123, vb0123x4567, vget_low_s8(va_0x16), 1);
      vacc1x0x4567 = vdotq_lane_s32(vacc1x0x4567, vb4567x4567, vget_low_s8(va_0x16), 1);
      vacc1x0x89AB = vdotq_lane_s32(vacc1x0x89AB, vb89ABx4567, vget_low_s8(va_0x16), 1);
      vacc1x0xCDEF = vdotq_lane_s32(vacc1x0xCDEF, vbCDEFx4567, vget_low_s8(va_0x16), 1);
      vacc1x1x0123 = vdotq_lane_s32(vacc1x1x0123, vb0123x4567, vget_low_s8(va_1x16), 1);
      vacc1x1x4567 = vdotq_lane_s32(vacc1x1x4567, vb4567x4567, vget_low_s8(va_1x16), 1);
      vacc1x1x89AB = vdotq_lane_s32(vacc1x1x89AB, vb89ABx4567, vget_low_s8(va_1x16), 1);
      vacc1x1xCDEF = vdotq_lane_s32(vacc1x1xCDEF, vbCDEFx4567, vget_low_s8(va_1x16), 1);

      // Shift high nibble once for third and fourth crumbs.
      const uint8x16_t vbb0123x_hi = vshrq_n_u8(vbb0123x16, 4);
      const uint8x16_t vbb4567x_hi = vshrq_n_u8(vbb4567x16, 4);
      const uint8x16_t vbb89ABx_hi = vshrq_n_u8(vbb89ABx16, 4);
      const uint8x16_t vbbCDEFx_hi = vshrq_n_u8(vbbCDEFx16, 4);

      // Third crumb (bits [5:4], scale 1 -> vacc).
      const int8x16_t vb0123x89AB = vreinterpretq_s8_u8(vandq_u8(vbb0123x_hi, vmask03));
      const int8x16_t vb4567x89AB = vreinterpretq_s8_u8(vandq_u8(vbb4567x_hi, vmask03));
      const int8x16_t vb89ABx89AB = vreinterpretq_s8_u8(vandq_u8(vbb89ABx_hi, vmask03));
      const int8x16_t vbCDEFx89AB = vreinterpretq_s8_u8(vandq_u8(vbbCDEFx_hi, vmask03));
      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x89AB, vget_high_s8(va_0x16), 0);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb4567x89AB, vget_high_s8(va_0x16), 0);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb89ABx89AB, vget_high_s8(va_0x16), 0);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vbCDEFx89AB, vget_high_s8(va_0x16), 0);
      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x89AB, vget_high_s8(va_1x16), 0);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb4567x89AB, vget_high_s8(va_1x16), 0);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb89ABx89AB, vget_high_s8(va_1x16), 0);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vbCDEFx89AB, vget_high_s8(va_1x16), 0);

      // Fourth crumb (bits [7:6], scale 4 -> vacc1x).
      const int8x16_t vb0123xCDEF = vreinterpretq_s8_u8(vandq_u8(vbb0123x_hi, vmask0c));
      const int8x16_t vb4567xCDEF = vreinterpretq_s8_u8(vandq_u8(vbb4567x_hi, vmask0c));
      const int8x16_t vb89ABxCDEF = vreinterpretq_s8_u8(vandq_u8(vbb89ABx_hi, vmask0c));
      const int8x16_t vbCDEFxCDEF = vreinterpretq_s8_u8(vandq_u8(vbbCDEFx_hi, vmask0c));
      vacc1x0x0123 = vdotq_lane_s32(vacc1x0x0123, vb0123xCDEF, vget_high_s8(va_0x16), 1);
      vacc1x0x4567 = vdotq_lane_s32(vacc1x0x4567, vb4567xCDEF, vget_high_s8(va_0x16), 1);
      vacc1x0x89AB = vdotq_lane_s32(vacc1x0x89AB, vb89ABxCDEF, vget_high_s8(va_0x16), 1);
      vacc1x0xCDEF = vdotq_lane_s32(vacc1x0xCDEF, vbCDEFxCDEF, vget_high_s8(va_0x16), 1);
      vacc1x1x0123 = vdotq_lane_s32(vacc1x1x0123, vb0123xCDEF, vget_high_s8(va_1x16), 1);
      vacc1x1x4567 = vdotq_lane_s32(vacc1x1x4567, vb4567xCDEF, vget_high_s8(va_1x16), 1);
      vacc1x1x89AB = vdotq_lane_s32(vacc1x1x89AB, vb89ABxCDEF, vget_high_s8(va_1x16), 1);
      vacc1x1xCDEF = vdotq_lane_s32(vacc1x1xCDEF, vbCDEFxCDEF, vget_high_s8(va_1x16), 1);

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
      // Load a 2x8 block of activations.
      const int8x8_t va0x01234567 = vld1_s8(a0); a0 += 8;
      const int8x8_t va1x01234567 = vld1_s8(a1); a1 += 8;

      // Load a 8x16 block of weights.
      const int8x16_t vb0123x0123 = vreinterpretq_s8_u8(vandq_u8(vb01234567x0123, vmask03));
      const int8x16_t vb0123x4567 = vreinterpretq_s8_u8(vandq_u8(vb01234567x4567, vmask03));
      const int8x16_t vb0123x89AB = vreinterpretq_s8_u8(vandq_u8(vb01234567x89AB, vmask03));
      const int8x16_t vb0123xCDEF = vreinterpretq_s8_u8(vandq_u8(vb01234567xCDEF, vmask03));
      const int8x16_t vb4567x0123 = vreinterpretq_s8_u8(vandq_u8(vb01234567x0123, vmask0c));
      const int8x16_t vb4567x4567 = vreinterpretq_s8_u8(vandq_u8(vb01234567x4567, vmask0c));
      const int8x16_t vb4567x89AB = vreinterpretq_s8_u8(vandq_u8(vb01234567x89AB, vmask0c));
      const int8x16_t vb4567xCDEF = vreinterpretq_s8_u8(vandq_u8(vb01234567xCDEF, vmask0c));

      // Multiply-accumulate: 2x8 * 8x16 --> 2x16.
      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x0123, va0x01234567, 0);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb0123x4567, va0x01234567, 0);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb0123x89AB, va0x01234567, 0);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vb0123xCDEF, va0x01234567, 0);
      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x0123, va1x01234567, 0);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb0123x4567, va1x01234567, 0);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb0123x89AB, va1x01234567, 0);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vb0123xCDEF, va1x01234567, 0);
      vacc1x0x0123 = vdotq_lane_s32(vacc1x0x0123, vb4567x0123, va0x01234567, 1);
      vacc1x0x4567 = vdotq_lane_s32(vacc1x0x4567, vb4567x4567, va0x01234567, 1);
      vacc1x0x89AB = vdotq_lane_s32(vacc1x0x89AB, vb4567x89AB, va0x01234567, 1);
      vacc1x0xCDEF = vdotq_lane_s32(vacc1x0xCDEF, vb4567xCDEF, va0x01234567, 1);
      vacc1x1x0123 = vdotq_lane_s32(vacc1x1x0123, vb4567x0123, va1x01234567, 1);
      vacc1x1x4567 = vdotq_lane_s32(vacc1x1x4567, vb4567x4567, va1x01234567, 1);
      vacc1x1x89AB = vdotq_lane_s32(vacc1x1x89AB, vb4567x89AB, va1x01234567, 1);
      vacc1x1xCDEF = vdotq_lane_s32(vacc1x1xCDEF, vb4567xCDEF, va1x01234567, 1);

      k -= 8 * sizeof(int8_t);
      vb01234567x0123 = vshrq_n_u8(vb01234567x0123, 4);
      vb01234567x4567 = vshrq_n_u8(vb01234567x4567, 4);
      vb01234567x89AB = vshrq_n_u8(vb01234567x89AB, 4);
      vb01234567xCDEF = vshrq_n_u8(vb01234567xCDEF, 4);
    }
    // Handle up to 4 final positions of `k`
    if XNN_UNLIKELY(k != 0) {
      // Load a 2x4 block of activations.
      const int8x8_t va0x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a0)); a0 += 4;
      const int8x8_t va1x0123 = vreinterpret_s8_s32(vld1_dup_s32((const int32_t*)a1)); a1 += 4;

      const int8x16_t vb0123x0123 = vreinterpretq_s8_u8(vandq_u8(vb01234567x0123, vmask03));
      const int8x16_t vb0123x4567 = vreinterpretq_s8_u8(vandq_u8(vb01234567x4567, vmask03));
      const int8x16_t vb0123x89AB = vreinterpretq_s8_u8(vandq_u8(vb01234567x89AB, vmask03));
      const int8x16_t vb0123xCDEF = vreinterpretq_s8_u8(vandq_u8(vb01234567xCDEF, vmask03));

      // Multiply-accumulate: 2x4 * 4x16 --> 2x16.
      vacc0x0123 = vdotq_lane_s32(vacc0x0123, vb0123x0123, va0x0123, 0);
      vacc0x4567 = vdotq_lane_s32(vacc0x4567, vb0123x4567, va0x0123, 0);
      vacc0x89AB = vdotq_lane_s32(vacc0x89AB, vb0123x89AB, va0x0123, 0);
      vacc0xCDEF = vdotq_lane_s32(vacc0xCDEF, vb0123xCDEF, va0x0123, 0);
      vacc1x0123 = vdotq_lane_s32(vacc1x0123, vb0123x0123, va1x0123, 0);
      vacc1x4567 = vdotq_lane_s32(vacc1x4567, vb0123x4567, va1x0123, 0);
      vacc1x89AB = vdotq_lane_s32(vacc1x89AB, vb0123x89AB, va1x0123, 0);
      vacc1xCDEF = vdotq_lane_s32(vacc1xCDEF, vb0123xCDEF, va1x0123, 0);
    }
    }
    vacc0x0123 = vsraq_n_s32(vacc0x0123, vacc1x0x0123, 2);
    vacc0x4567 = vsraq_n_s32(vacc0x4567, vacc1x0x4567, 2);
    vacc0x89AB = vsraq_n_s32(vacc0x89AB, vacc1x0x89AB, 2);
    vacc0xCDEF = vsraq_n_s32(vacc0xCDEF, vacc1x0xCDEF, 2);
    vacc1x0123 = vsraq_n_s32(vacc1x0123, vacc1x1x0123, 2);
    vacc1x4567 = vsraq_n_s32(vacc1x4567, vacc1x1x4567, 2);
    vacc1x89AB = vsraq_n_s32(vacc1x89AB, vacc1x1x89AB, 2);
    vacc1xCDEF = vsraq_n_s32(vacc1xCDEF, vacc1x1xCDEF, 2);

    float32x4_t vout0x0123 = vcvtq_f32_s32(vacc0x0123);
    float32x4_t vout0x4567 = vcvtq_f32_s32(vacc0x4567);
    float32x4_t vout0x89AB = vcvtq_f32_s32(vacc0x89AB);
    float32x4_t vout0xCDEF = vcvtq_f32_s32(vacc0xCDEF);
    float32x4_t vout1x0123 = vcvtq_f32_s32(vacc1x0123);
    float32x4_t vout1x4567 = vcvtq_f32_s32(vacc1x4567);
    float32x4_t vout1x89AB = vcvtq_f32_s32(vacc1x89AB);
    float32x4_t vout1xCDEF = vcvtq_f32_s32(vacc1xCDEF);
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

    // Add the product of left/right-hand zero points and `kc`.
    const float32x4_t vscaled_input_zero_point_0 =
      vdupq_n_f32((float)original_kc * quantization_params[0].zero_point);
    const float32x4_t vscaled_input_zero_point_1 =
      vdupq_n_f32((float)original_kc * quantization_params[1].zero_point);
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
    const float32x4_t vinput_scale01 = vreinterpretq_f32_s32(vld1q_s32(&quantization_params[0].zero_point));
    vout0x0123 = vmulq_lane_f32(vout0x0123, vget_low_f32(vinput_scale01), 1);
    vout1x0123 = vmulq_lane_f32(vout1x0123, vget_high_f32(vinput_scale01), 1);
    vout0x4567 = vmulq_lane_f32(vout0x4567, vget_low_f32(vinput_scale01), 1);
    vout1x4567 = vmulq_lane_f32(vout1x4567, vget_high_f32(vinput_scale01), 1);
    vout0x89AB = vmulq_lane_f32(vout0x89AB, vget_low_f32(vinput_scale01), 1);
    vout1x89AB = vmulq_lane_f32(vout1x89AB, vget_high_f32(vinput_scale01), 1);
    vout0xCDEF = vmulq_lane_f32(vout0xCDEF, vget_low_f32(vinput_scale01), 1);
    vout1xCDEF = vmulq_lane_f32(vout1xCDEF, vget_high_f32(vinput_scale01), 1);

    const float32x4_t vfilter_output_scale0123 = vld1q_f32(w); w = (const float*) w + 4;
    const float32x4_t vfilter_output_scale4567 = vld1q_f32(w); w = (const float*) w + 4;
    const float32x4_t vfilter_output_scale89AB = vld1q_f32(w); w = (const float*) w + 4;
    const float32x4_t vfilter_output_scaleCDEF = vld1q_f32(w); w = (const float*) w + 4;

    const float32x4_t vbias0123 = vld1q_f32(w); w = (const float*) w + 4;
    #if XNN_ARCH_ARM64
      vout0x0123 = vfmaq_f32(vbias0123, vout0x0123, vfilter_output_scale0123);
      vout1x0123 = vfmaq_f32(vbias0123, vout1x0123, vfilter_output_scale0123);
    #else
      vout0x0123 = vmlaq_f32(vbias0123, vout0x0123, vfilter_output_scale0123);
      vout1x0123 = vmlaq_f32(vbias0123, vout1x0123, vfilter_output_scale0123);
    #endif
    const float32x4_t vbias4567 = vld1q_f32(w); w = (const float*) w + 4;
    #if XNN_ARCH_ARM64
      vout0x4567 = vfmaq_f32(vbias4567, vout0x4567, vfilter_output_scale4567);
      vout1x4567 = vfmaq_f32(vbias4567, vout1x4567, vfilter_output_scale4567);
    #else
      vout0x4567 = vmlaq_f32(vbias4567, vout0x4567, vfilter_output_scale4567);
      vout1x4567 = vmlaq_f32(vbias4567, vout1x4567, vfilter_output_scale4567);
    #endif
    const float32x4_t vbias89AB = vld1q_f32(w); w = (const float*) w + 4;
    #if XNN_ARCH_ARM64
      vout0x89AB = vfmaq_f32(vbias89AB, vout0x89AB, vfilter_output_scale89AB);
      vout1x89AB = vfmaq_f32(vbias89AB, vout1x89AB, vfilter_output_scale89AB);
    #else
      vout0x89AB = vmlaq_f32(vbias89AB, vout0x89AB, vfilter_output_scale89AB);
      vout1x89AB = vmlaq_f32(vbias89AB, vout1x89AB, vfilter_output_scale89AB);
    #endif
    const float32x4_t vbiasCDEF = vld1q_f32(w); w = (const float*) w + 4;
    #if XNN_ARCH_ARM64
      vout0xCDEF = vfmaq_f32(vbiasCDEF, vout0xCDEF, vfilter_output_scaleCDEF);
      vout1xCDEF = vfmaq_f32(vbiasCDEF, vout1xCDEF, vfilter_output_scaleCDEF);
    #else
      vout0xCDEF = vmlaq_f32(vbiasCDEF, vout0xCDEF, vfilter_output_scaleCDEF);
      vout1xCDEF = vmlaq_f32(vbiasCDEF, vout1xCDEF, vfilter_output_scaleCDEF);
    #endif

    float16x8_t vfp16out0x01234567 = vcombine_f16(vcvt_f16_f32(vout0x0123), vcvt_f16_f32(vout0x4567));
    float16x8_t vfp16out0x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout0x89AB), vcvt_f16_f32(vout0xCDEF));
    float16x8_t vfp16out1x01234567 = vcombine_f16(vcvt_f16_f32(vout1x0123), vcvt_f16_f32(vout1x4567));
    float16x8_t vfp16out1x89ABCDEF = vcombine_f16(vcvt_f16_f32(vout1x89AB), vcvt_f16_f32(vout1xCDEF));

    const float16x8_t voutput_min = vreinterpretq_f16_u16(vld1q_dup_u16((const uint16_t*) &params->scalar.min));
    vfp16out0x01234567 = vmaxq_f16(vfp16out0x01234567, voutput_min);
    vfp16out0x89ABCDEF = vmaxq_f16(vfp16out0x89ABCDEF, voutput_min);
    vfp16out1x01234567 = vmaxq_f16(vfp16out1x01234567, voutput_min);
    vfp16out1x89ABCDEF = vmaxq_f16(vfp16out1x89ABCDEF, voutput_min);
    const float16x8_t voutput_max = vreinterpretq_f16_u16(vld1q_dup_u16((const uint16_t*) &params->scalar.max));
    vfp16out0x01234567 = vminq_f16(vfp16out0x01234567, voutput_max);
    vfp16out0x89ABCDEF = vminq_f16(vfp16out0x89ABCDEF, voutput_max);
    vfp16out1x01234567 = vminq_f16(vfp16out1x01234567, voutput_max);
    vfp16out1x89ABCDEF = vminq_f16(vfp16out1x89ABCDEF, voutput_max);
    if XNN_LIKELY(nc >= 16) {
      vst1q_u16(c0, vreinterpretq_u16_f16(vfp16out0x01234567));
      vst1q_u16(c0 + 8, vreinterpretq_u16_f16(vfp16out0x89ABCDEF));
      vst1q_u16(c1, vreinterpretq_u16_f16(vfp16out1x01234567));
      vst1q_u16(c1 + 8, vreinterpretq_u16_f16(vfp16out1x89ABCDEF));

      a0 = (const int8_t*) ((uintptr_t) a0 - kc);
      a1 = (const int8_t*) ((uintptr_t) a1 - kc);

      c0 = (uint16_t*) ((uintptr_t) c0 + cn_stride);
      c1 = (uint16_t*) ((uintptr_t) c1 + cn_stride);

      nc -= 16;
    } else {
     if (nc & 8) {
       vst1q_u16(c0, vreinterpretq_u16_f16(vfp16out0x01234567)); c0 += 8;
       vfp16out0x01234567 = vfp16out0x89ABCDEF;
       vst1q_u16(c1, vreinterpretq_u16_f16(vfp16out1x01234567)); c1 += 8;
       vfp16out1x01234567 = vfp16out1x89ABCDEF;
     }
     float16x4_t vfp16out0x0123 = vget_low_f16(vfp16out0x01234567);
     float16x4_t vfp16out1x0123 = vget_low_f16(vfp16out1x01234567);
     if (nc & 4) {
       vst1_u16(c0, vreinterpret_u16_f16(vfp16out0x0123)); c0 += 4;
       vst1_u16(c1, vreinterpret_u16_f16(vfp16out1x0123)); c1 += 4;
       vfp16out0x0123 = vget_high_f16(vfp16out0x01234567);
       vfp16out1x0123 = vget_high_f16(vfp16out1x01234567);
     }
     if (nc & 2) {
       vst1_lane_u32((void*) c0, vreinterpret_u32_f16(vfp16out0x0123), 0); c0 += 2;
       vst1_lane_u32((void*) c1, vreinterpret_u32_f16(vfp16out1x0123), 0); c1 += 2;
       vfp16out0x0123 = vext_f16(vfp16out0x0123, vfp16out0x0123, 2);
       vfp16out1x0123 = vext_f16(vfp16out1x0123, vfp16out1x0123, 2);
     }
     if (nc & 1) {
       vst1_lane_u16(c0, vreinterpret_u16_f16(vfp16out0x0123), 0);
       vst1_lane_u16(c1, vreinterpret_u16_f16(vfp16out1x0123), 0);
     }
      nc = 0;
    }
  } while (nc != 0);
}
