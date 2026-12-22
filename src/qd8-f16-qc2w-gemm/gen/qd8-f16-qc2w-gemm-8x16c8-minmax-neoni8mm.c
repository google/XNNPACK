// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-gemm/c8-neoni8mm.c.in
//   Generator: tools/xngen
//
// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <arm_neon.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"


void xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__neoni8mm(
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
  kc = round_up_po2(kc, 8 * sizeof(int8_t));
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
    // Initialize accumulators with bias. 16 bias values are loaded from the
    // weight matrix, at the start of the group of 16 columns.
    const int32x4_t vinput_zero_point01 = vld1q_s32(&quantization_params[0].zero_point);
    const int32x4_t vksum0123 = vld1q_s32(w); w = (const int32_t*) w + 4;
    const int32x4_t vksumzp0x0123 = vmulq_lane_s32(vksum0123, vget_low_s32(vinput_zero_point01), 0);
    const int32x4_t vksumzp1x0123 = vmulq_lane_s32(vksum0123, vget_high_s32(vinput_zero_point01), 0);
    const int32x4_t vksum4567 = vld1q_s32(w); w = (const int32_t*) w + 4;
    const int32x4_t vksumzp0x4567 = vmulq_lane_s32(vksum4567, vget_low_s32(vinput_zero_point01), 0);
    const int32x4_t vksumzp1x4567 = vmulq_lane_s32(vksum4567, vget_high_s32(vinput_zero_point01), 0);
    const int32x4_t vksum89AB = vld1q_s32(w); w = (const int32_t*) w + 4;
    const int32x4_t vksumzp0x89AB = vmulq_lane_s32(vksum89AB, vget_low_s32(vinput_zero_point01), 0);
    const int32x4_t vksumzp1x89AB = vmulq_lane_s32(vksum89AB, vget_high_s32(vinput_zero_point01), 0);
    const int32x4_t vksumCDEF = vld1q_s32(w); w = (const int32_t*) w + 4;
    const int32x4_t vksumzp0xCDEF = vmulq_lane_s32(vksumCDEF, vget_low_s32(vinput_zero_point01), 0);
    const int32x4_t vksumzp1xCDEF = vmulq_lane_s32(vksumCDEF, vget_high_s32(vinput_zero_point01), 0);
    const int32x4_t vinput_zero_point23 = vld1q_s32(&quantization_params[2].zero_point);
    const int32x4_t vksumzp2x0123 = vmulq_lane_s32(vksum0123, vget_low_s32(vinput_zero_point23), 0);
    const int32x4_t vksumzp3x0123 = vmulq_lane_s32(vksum0123, vget_high_s32(vinput_zero_point23), 0);
    const int32x4_t vksumzp2x4567 = vmulq_lane_s32(vksum4567, vget_low_s32(vinput_zero_point23), 0);
    const int32x4_t vksumzp3x4567 = vmulq_lane_s32(vksum4567, vget_high_s32(vinput_zero_point23), 0);
    const int32x4_t vksumzp2x89AB = vmulq_lane_s32(vksum89AB, vget_low_s32(vinput_zero_point23), 0);
    const int32x4_t vksumzp3x89AB = vmulq_lane_s32(vksum89AB, vget_high_s32(vinput_zero_point23), 0);
    const int32x4_t vksumzp2xCDEF = vmulq_lane_s32(vksumCDEF, vget_low_s32(vinput_zero_point23), 0);
    const int32x4_t vksumzp3xCDEF = vmulq_lane_s32(vksumCDEF, vget_high_s32(vinput_zero_point23), 0);
    const int32x4_t vinput_zero_point45 = vld1q_s32(&quantization_params[4].zero_point);
    const int32x4_t vksumzp4x0123 = vmulq_lane_s32(vksum0123, vget_low_s32(vinput_zero_point45), 0);
    const int32x4_t vksumzp5x0123 = vmulq_lane_s32(vksum0123, vget_high_s32(vinput_zero_point45), 0);
    const int32x4_t vksumzp4x4567 = vmulq_lane_s32(vksum4567, vget_low_s32(vinput_zero_point45), 0);
    const int32x4_t vksumzp5x4567 = vmulq_lane_s32(vksum4567, vget_high_s32(vinput_zero_point45), 0);
    const int32x4_t vksumzp4x89AB = vmulq_lane_s32(vksum89AB, vget_low_s32(vinput_zero_point45), 0);
    const int32x4_t vksumzp5x89AB = vmulq_lane_s32(vksum89AB, vget_high_s32(vinput_zero_point45), 0);
    const int32x4_t vksumzp4xCDEF = vmulq_lane_s32(vksumCDEF, vget_low_s32(vinput_zero_point45), 0);
    const int32x4_t vksumzp5xCDEF = vmulq_lane_s32(vksumCDEF, vget_high_s32(vinput_zero_point45), 0);
    const int32x4_t vinput_zero_point67 = vld1q_s32(&quantization_params[6].zero_point);
    const int32x4_t vksumzp6x0123 = vmulq_lane_s32(vksum0123, vget_low_s32(vinput_zero_point67), 0);
    const int32x4_t vksumzp7x0123 = vmulq_lane_s32(vksum0123, vget_high_s32(vinput_zero_point67), 0);
    const int32x4_t vksumzp6x4567 = vmulq_lane_s32(vksum4567, vget_low_s32(vinput_zero_point67), 0);
    const int32x4_t vksumzp7x4567 = vmulq_lane_s32(vksum4567, vget_high_s32(vinput_zero_point67), 0);
    const int32x4_t vksumzp6x89AB = vmulq_lane_s32(vksum89AB, vget_low_s32(vinput_zero_point67), 0);
    const int32x4_t vksumzp7x89AB = vmulq_lane_s32(vksum89AB, vget_high_s32(vinput_zero_point67), 0);
    const int32x4_t vksumzp6xCDEF = vmulq_lane_s32(vksumCDEF, vget_low_s32(vinput_zero_point67), 0);
    const int32x4_t vksumzp7xCDEF = vmulq_lane_s32(vksumCDEF, vget_high_s32(vinput_zero_point67), 0);

    int32x4_t vacc01x01 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp0x0123), vreinterpretq_u64_s32(vksumzp1x0123)));
    int32x4_t vacc01x23 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp0x0123), vreinterpretq_u64_s32(vksumzp1x0123)));
    int32x4_t vacc01x45 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp0x4567), vreinterpretq_u64_s32(vksumzp1x4567)));
    int32x4_t vacc01x67 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp0x4567), vreinterpretq_u64_s32(vksumzp1x4567)));
    int32x4_t vacc01x89 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp0x89AB), vreinterpretq_u64_s32(vksumzp1x89AB)));
    int32x4_t vacc01xAB = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp0x89AB), vreinterpretq_u64_s32(vksumzp1x89AB)));
    int32x4_t vacc01xCD = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp0xCDEF), vreinterpretq_u64_s32(vksumzp1xCDEF)));
    int32x4_t vacc01xEF = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp0xCDEF), vreinterpretq_u64_s32(vksumzp1xCDEF)));
    int32x4_t vacc23x01 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp2x0123), vreinterpretq_u64_s32(vksumzp3x0123)));
    int32x4_t vacc23x23 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp2x0123), vreinterpretq_u64_s32(vksumzp3x0123)));
    int32x4_t vacc23x45 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp2x4567), vreinterpretq_u64_s32(vksumzp3x4567)));
    int32x4_t vacc23x67 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp2x4567), vreinterpretq_u64_s32(vksumzp3x4567)));
    int32x4_t vacc23x89 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp2x89AB), vreinterpretq_u64_s32(vksumzp3x89AB)));
    int32x4_t vacc23xAB = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp2x89AB), vreinterpretq_u64_s32(vksumzp3x89AB)));
    int32x4_t vacc23xCD = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp2xCDEF), vreinterpretq_u64_s32(vksumzp3xCDEF)));
    int32x4_t vacc23xEF = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp2xCDEF), vreinterpretq_u64_s32(vksumzp3xCDEF)));
    int32x4_t vacc45x01 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp4x0123), vreinterpretq_u64_s32(vksumzp5x0123)));
    int32x4_t vacc45x23 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp4x0123), vreinterpretq_u64_s32(vksumzp5x0123)));
    int32x4_t vacc45x45 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp4x4567), vreinterpretq_u64_s32(vksumzp5x4567)));
    int32x4_t vacc45x67 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp4x4567), vreinterpretq_u64_s32(vksumzp5x4567)));
    int32x4_t vacc45x89 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp4x89AB), vreinterpretq_u64_s32(vksumzp5x89AB)));
    int32x4_t vacc45xAB = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp4x89AB), vreinterpretq_u64_s32(vksumzp5x89AB)));
    int32x4_t vacc45xCD = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp4xCDEF), vreinterpretq_u64_s32(vksumzp5xCDEF)));
    int32x4_t vacc45xEF = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp4xCDEF), vreinterpretq_u64_s32(vksumzp5xCDEF)));
    int32x4_t vacc67x01 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp6x0123), vreinterpretq_u64_s32(vksumzp7x0123)));
    int32x4_t vacc67x23 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp6x0123), vreinterpretq_u64_s32(vksumzp7x0123)));
    int32x4_t vacc67x45 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp6x4567), vreinterpretq_u64_s32(vksumzp7x4567)));
    int32x4_t vacc67x67 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp6x4567), vreinterpretq_u64_s32(vksumzp7x4567)));
    int32x4_t vacc67x89 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp6x89AB), vreinterpretq_u64_s32(vksumzp7x89AB)));
    int32x4_t vacc67xAB = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp6x89AB), vreinterpretq_u64_s32(vksumzp7x89AB)));
    int32x4_t vacc67xCD = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vksumzp6xCDEF), vreinterpretq_u64_s32(vksumzp7xCDEF)));
    int32x4_t vacc67xEF = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vksumzp6xCDEF), vreinterpretq_u64_s32(vksumzp7xCDEF)));
    const void* kzp = w;
    w = (const float*) w + 16;

    // Inner accumulation loop along the 16 columns.
    size_t k = kc;
    // 2x partial unrolled loop to load 8 bytes at a time.

    uint64x2x2_t va01x0123456789ABCDEF;
    va01x0123456789ABCDEF.val[0] = vdupq_n_u64(0);
    va01x0123456789ABCDEF.val[1] = vdupq_n_u64(0);
    uint64x2x2_t va23x0123456789ABCDEF;
    va23x0123456789ABCDEF.val[0] = vdupq_n_u64(0);
    va23x0123456789ABCDEF.val[1] = vdupq_n_u64(0);
    uint64x2x2_t va45x0123456789ABCDEF;
    va45x0123456789ABCDEF.val[0] = vdupq_n_u64(0);
    va45x0123456789ABCDEF.val[1] = vdupq_n_u64(0);
    uint64x2x2_t va67x0123456789ABCDEF;
    va67x0123456789ABCDEF.val[0] = vdupq_n_u64(0);
    va67x0123456789ABCDEF.val[1] = vdupq_n_u64(0);

    // 4x partial unrolled loop to process 32 K-elements (4 planes x 8) at a time.
    while (k >= 32 * sizeof(int8_t)) {
      // Load a 32x16 block of 2-bit weights (4 planes packed per byte).
      const uint8x16_t vbb01 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb23 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb45 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb67 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb89 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbbAB = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbbCD = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbbEF = vld1q_u8(w); w = (const uint8_t*) w + 16;

      // Load first 8x16 block of activations (planes 0 and 1).
      va01x0123456789ABCDEF = vld2q_lane_u64((const void*) a0, va01x0123456789ABCDEF, 0); a0 += 16;
      va23x0123456789ABCDEF = vld2q_lane_u64((const void*) a2, va23x0123456789ABCDEF, 0); a2 += 16;
      va45x0123456789ABCDEF = vld2q_lane_u64((const void*) a4, va45x0123456789ABCDEF, 0); a4 += 16;
      va67x0123456789ABCDEF = vld2q_lane_u64((const void*) a6, va67x0123456789ABCDEF, 0); a6 += 16;
      va01x0123456789ABCDEF = vld2q_lane_u64((const void*) a1, va01x0123456789ABCDEF, 1); a1 += 16;
      va23x0123456789ABCDEF = vld2q_lane_u64((const void*) a3, va23x0123456789ABCDEF, 1); a3 += 16;
      va45x0123456789ABCDEF = vld2q_lane_u64((const void*) a5, va45x0123456789ABCDEF, 1); a5 += 16;
      va67x0123456789ABCDEF = vld2q_lane_u64((const void*) a7, va67x0123456789ABCDEF, 1); a7 += 16;
      const int8x16_t va01x01234567 = vreinterpretq_s8_u64(va01x0123456789ABCDEF.val[0]);
      const int8x16_t va01x89ABCDEF = vreinterpretq_s8_u64(va01x0123456789ABCDEF.val[1]);
      const int8x16_t va23x01234567 = vreinterpretq_s8_u64(va23x0123456789ABCDEF.val[0]);
      const int8x16_t va23x89ABCDEF = vreinterpretq_s8_u64(va23x0123456789ABCDEF.val[1]);
      const int8x16_t va45x01234567 = vreinterpretq_s8_u64(va45x0123456789ABCDEF.val[0]);
      const int8x16_t va45x89ABCDEF = vreinterpretq_s8_u64(va45x0123456789ABCDEF.val[1]);
      const int8x16_t va67x01234567 = vreinterpretq_s8_u64(va67x0123456789ABCDEF.val[0]);
      const int8x16_t va67x89ABCDEF = vreinterpretq_s8_u64(va67x0123456789ABCDEF.val[1]);

      // Plane 0 (bits [1:0], scale 1 -> vacc).
      const int8x16_t vb01x0 = vreinterpretq_s8_u8(vandq_u8(vbb01, vmask03));
      vacc01x01 = vmmlaq_s32(vacc01x01, va01x01234567, vb01x0);
      vacc23x01 = vmmlaq_s32(vacc23x01, va23x01234567, vb01x0);
      vacc45x01 = vmmlaq_s32(vacc45x01, va45x01234567, vb01x0);
      vacc67x01 = vmmlaq_s32(vacc67x01, va67x01234567, vb01x0);
      const int8x16_t vb23x0 = vreinterpretq_s8_u8(vandq_u8(vbb23, vmask03));
      vacc01x23 = vmmlaq_s32(vacc01x23, va01x01234567, vb23x0);
      vacc23x23 = vmmlaq_s32(vacc23x23, va23x01234567, vb23x0);
      vacc45x23 = vmmlaq_s32(vacc45x23, va45x01234567, vb23x0);
      vacc67x23 = vmmlaq_s32(vacc67x23, va67x01234567, vb23x0);
      const int8x16_t vb45x0 = vreinterpretq_s8_u8(vandq_u8(vbb45, vmask03));
      vacc01x45 = vmmlaq_s32(vacc01x45, va01x01234567, vb45x0);
      vacc23x45 = vmmlaq_s32(vacc23x45, va23x01234567, vb45x0);
      vacc45x45 = vmmlaq_s32(vacc45x45, va45x01234567, vb45x0);
      vacc67x45 = vmmlaq_s32(vacc67x45, va67x01234567, vb45x0);
      const int8x16_t vb67x0 = vreinterpretq_s8_u8(vandq_u8(vbb67, vmask03));
      vacc01x67 = vmmlaq_s32(vacc01x67, va01x01234567, vb67x0);
      vacc23x67 = vmmlaq_s32(vacc23x67, va23x01234567, vb67x0);
      vacc45x67 = vmmlaq_s32(vacc45x67, va45x01234567, vb67x0);
      vacc67x67 = vmmlaq_s32(vacc67x67, va67x01234567, vb67x0);
      const int8x16_t vb89x0 = vreinterpretq_s8_u8(vandq_u8(vbb89, vmask03));
      vacc01x89 = vmmlaq_s32(vacc01x89, va01x01234567, vb89x0);
      vacc23x89 = vmmlaq_s32(vacc23x89, va23x01234567, vb89x0);
      vacc45x89 = vmmlaq_s32(vacc45x89, va45x01234567, vb89x0);
      vacc67x89 = vmmlaq_s32(vacc67x89, va67x01234567, vb89x0);
      const int8x16_t vbABx0 = vreinterpretq_s8_u8(vandq_u8(vbbAB, vmask03));
      vacc01xAB = vmmlaq_s32(vacc01xAB, va01x01234567, vbABx0);
      vacc23xAB = vmmlaq_s32(vacc23xAB, va23x01234567, vbABx0);
      vacc45xAB = vmmlaq_s32(vacc45xAB, va45x01234567, vbABx0);
      vacc67xAB = vmmlaq_s32(vacc67xAB, va67x01234567, vbABx0);
      const int8x16_t vbCDx0 = vreinterpretq_s8_u8(vandq_u8(vbbCD, vmask03));
      vacc01xCD = vmmlaq_s32(vacc01xCD, va01x01234567, vbCDx0);
      vacc23xCD = vmmlaq_s32(vacc23xCD, va23x01234567, vbCDx0);
      vacc45xCD = vmmlaq_s32(vacc45xCD, va45x01234567, vbCDx0);
      vacc67xCD = vmmlaq_s32(vacc67xCD, va67x01234567, vbCDx0);
      const int8x16_t vbEFx0 = vreinterpretq_s8_u8(vandq_u8(vbbEF, vmask03));
      vacc01xEF = vmmlaq_s32(vacc01xEF, va01x01234567, vbEFx0);
      vacc23xEF = vmmlaq_s32(vacc23xEF, va23x01234567, vbEFx0);
      vacc45xEF = vmmlaq_s32(vacc45xEF, va45x01234567, vbEFx0);
      vacc67xEF = vmmlaq_s32(vacc67xEF, va67x01234567, vbEFx0);

      // Plane 1 (bits [3:2], scale 1 -> vacc).
      const int8x16_t vb01x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb01, 2), vmask03));
      vacc01x01 = vmmlaq_s32(vacc01x01, va01x89ABCDEF, vb01x1);
      vacc23x01 = vmmlaq_s32(vacc23x01, va23x89ABCDEF, vb01x1);
      vacc45x01 = vmmlaq_s32(vacc45x01, va45x89ABCDEF, vb01x1);
      vacc67x01 = vmmlaq_s32(vacc67x01, va67x89ABCDEF, vb01x1);
      const int8x16_t vb23x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb23, 2), vmask03));
      vacc01x23 = vmmlaq_s32(vacc01x23, va01x89ABCDEF, vb23x1);
      vacc23x23 = vmmlaq_s32(vacc23x23, va23x89ABCDEF, vb23x1);
      vacc45x23 = vmmlaq_s32(vacc45x23, va45x89ABCDEF, vb23x1);
      vacc67x23 = vmmlaq_s32(vacc67x23, va67x89ABCDEF, vb23x1);
      const int8x16_t vb45x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb45, 2), vmask03));
      vacc01x45 = vmmlaq_s32(vacc01x45, va01x89ABCDEF, vb45x1);
      vacc23x45 = vmmlaq_s32(vacc23x45, va23x89ABCDEF, vb45x1);
      vacc45x45 = vmmlaq_s32(vacc45x45, va45x89ABCDEF, vb45x1);
      vacc67x45 = vmmlaq_s32(vacc67x45, va67x89ABCDEF, vb45x1);
      const int8x16_t vb67x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb67, 2), vmask03));
      vacc01x67 = vmmlaq_s32(vacc01x67, va01x89ABCDEF, vb67x1);
      vacc23x67 = vmmlaq_s32(vacc23x67, va23x89ABCDEF, vb67x1);
      vacc45x67 = vmmlaq_s32(vacc45x67, va45x89ABCDEF, vb67x1);
      vacc67x67 = vmmlaq_s32(vacc67x67, va67x89ABCDEF, vb67x1);
      const int8x16_t vb89x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb89, 2), vmask03));
      vacc01x89 = vmmlaq_s32(vacc01x89, va01x89ABCDEF, vb89x1);
      vacc23x89 = vmmlaq_s32(vacc23x89, va23x89ABCDEF, vb89x1);
      vacc45x89 = vmmlaq_s32(vacc45x89, va45x89ABCDEF, vb89x1);
      vacc67x89 = vmmlaq_s32(vacc67x89, va67x89ABCDEF, vb89x1);
      const int8x16_t vbABx1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbAB, 2), vmask03));
      vacc01xAB = vmmlaq_s32(vacc01xAB, va01x89ABCDEF, vbABx1);
      vacc23xAB = vmmlaq_s32(vacc23xAB, va23x89ABCDEF, vbABx1);
      vacc45xAB = vmmlaq_s32(vacc45xAB, va45x89ABCDEF, vbABx1);
      vacc67xAB = vmmlaq_s32(vacc67xAB, va67x89ABCDEF, vbABx1);
      const int8x16_t vbCDx1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbCD, 2), vmask03));
      vacc01xCD = vmmlaq_s32(vacc01xCD, va01x89ABCDEF, vbCDx1);
      vacc23xCD = vmmlaq_s32(vacc23xCD, va23x89ABCDEF, vbCDx1);
      vacc45xCD = vmmlaq_s32(vacc45xCD, va45x89ABCDEF, vbCDx1);
      vacc67xCD = vmmlaq_s32(vacc67xCD, va67x89ABCDEF, vbCDx1);
      const int8x16_t vbEFx1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbEF, 2), vmask03));
      vacc01xEF = vmmlaq_s32(vacc01xEF, va01x89ABCDEF, vbEFx1);
      vacc23xEF = vmmlaq_s32(vacc23xEF, va23x89ABCDEF, vbEFx1);
      vacc45xEF = vmmlaq_s32(vacc45xEF, va45x89ABCDEF, vbEFx1);
      vacc67xEF = vmmlaq_s32(vacc67xEF, va67x89ABCDEF, vbEFx1);

      // Load second 8x16 block of activations (planes 2 and 3).
      va01x0123456789ABCDEF = vld2q_lane_u64((const void*) a0, va01x0123456789ABCDEF, 0); a0 += 16;
      va23x0123456789ABCDEF = vld2q_lane_u64((const void*) a2, va23x0123456789ABCDEF, 0); a2 += 16;
      va45x0123456789ABCDEF = vld2q_lane_u64((const void*) a4, va45x0123456789ABCDEF, 0); a4 += 16;
      va67x0123456789ABCDEF = vld2q_lane_u64((const void*) a6, va67x0123456789ABCDEF, 0); a6 += 16;
      va01x0123456789ABCDEF = vld2q_lane_u64((const void*) a1, va01x0123456789ABCDEF, 1); a1 += 16;
      va23x0123456789ABCDEF = vld2q_lane_u64((const void*) a3, va23x0123456789ABCDEF, 1); a3 += 16;
      va45x0123456789ABCDEF = vld2q_lane_u64((const void*) a5, va45x0123456789ABCDEF, 1); a5 += 16;
      va67x0123456789ABCDEF = vld2q_lane_u64((const void*) a7, va67x0123456789ABCDEF, 1); a7 += 16;
      const int8x16_t va01x2 = vreinterpretq_s8_u64(va01x0123456789ABCDEF.val[0]);
      const int8x16_t va01x3 = vreinterpretq_s8_u64(va01x0123456789ABCDEF.val[1]);
      const int8x16_t va23x2 = vreinterpretq_s8_u64(va23x0123456789ABCDEF.val[0]);
      const int8x16_t va23x3 = vreinterpretq_s8_u64(va23x0123456789ABCDEF.val[1]);
      const int8x16_t va45x2 = vreinterpretq_s8_u64(va45x0123456789ABCDEF.val[0]);
      const int8x16_t va45x3 = vreinterpretq_s8_u64(va45x0123456789ABCDEF.val[1]);
      const int8x16_t va67x2 = vreinterpretq_s8_u64(va67x0123456789ABCDEF.val[0]);
      const int8x16_t va67x3 = vreinterpretq_s8_u64(va67x0123456789ABCDEF.val[1]);

      // Plane 2 (bits [5:4], scale 1 -> vacc).
      const int8x16_t vb01x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb01, 4), vmask03));
      vacc01x01 = vmmlaq_s32(vacc01x01, va01x2, vb01x2);
      vacc23x01 = vmmlaq_s32(vacc23x01, va23x2, vb01x2);
      vacc45x01 = vmmlaq_s32(vacc45x01, va45x2, vb01x2);
      vacc67x01 = vmmlaq_s32(vacc67x01, va67x2, vb01x2);
      const int8x16_t vb23x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb23, 4), vmask03));
      vacc01x23 = vmmlaq_s32(vacc01x23, va01x2, vb23x2);
      vacc23x23 = vmmlaq_s32(vacc23x23, va23x2, vb23x2);
      vacc45x23 = vmmlaq_s32(vacc45x23, va45x2, vb23x2);
      vacc67x23 = vmmlaq_s32(vacc67x23, va67x2, vb23x2);
      const int8x16_t vb45x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb45, 4), vmask03));
      vacc01x45 = vmmlaq_s32(vacc01x45, va01x2, vb45x2);
      vacc23x45 = vmmlaq_s32(vacc23x45, va23x2, vb45x2);
      vacc45x45 = vmmlaq_s32(vacc45x45, va45x2, vb45x2);
      vacc67x45 = vmmlaq_s32(vacc67x45, va67x2, vb45x2);
      const int8x16_t vb67x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb67, 4), vmask03));
      vacc01x67 = vmmlaq_s32(vacc01x67, va01x2, vb67x2);
      vacc23x67 = vmmlaq_s32(vacc23x67, va23x2, vb67x2);
      vacc45x67 = vmmlaq_s32(vacc45x67, va45x2, vb67x2);
      vacc67x67 = vmmlaq_s32(vacc67x67, va67x2, vb67x2);
      const int8x16_t vb89x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb89, 4), vmask03));
      vacc01x89 = vmmlaq_s32(vacc01x89, va01x2, vb89x2);
      vacc23x89 = vmmlaq_s32(vacc23x89, va23x2, vb89x2);
      vacc45x89 = vmmlaq_s32(vacc45x89, va45x2, vb89x2);
      vacc67x89 = vmmlaq_s32(vacc67x89, va67x2, vb89x2);
      const int8x16_t vbABx2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbAB, 4), vmask03));
      vacc01xAB = vmmlaq_s32(vacc01xAB, va01x2, vbABx2);
      vacc23xAB = vmmlaq_s32(vacc23xAB, va23x2, vbABx2);
      vacc45xAB = vmmlaq_s32(vacc45xAB, va45x2, vbABx2);
      vacc67xAB = vmmlaq_s32(vacc67xAB, va67x2, vbABx2);
      const int8x16_t vbCDx2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbCD, 4), vmask03));
      vacc01xCD = vmmlaq_s32(vacc01xCD, va01x2, vbCDx2);
      vacc23xCD = vmmlaq_s32(vacc23xCD, va23x2, vbCDx2);
      vacc45xCD = vmmlaq_s32(vacc45xCD, va45x2, vbCDx2);
      vacc67xCD = vmmlaq_s32(vacc67xCD, va67x2, vbCDx2);
      const int8x16_t vbEFx2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbEF, 4), vmask03));
      vacc01xEF = vmmlaq_s32(vacc01xEF, va01x2, vbEFx2);
      vacc23xEF = vmmlaq_s32(vacc23xEF, va23x2, vbEFx2);
      vacc45xEF = vmmlaq_s32(vacc45xEF, va45x2, vbEFx2);
      vacc67xEF = vmmlaq_s32(vacc67xEF, va67x2, vbEFx2);

      // Plane 3 (bits [7:6], unsigned >> 6, scale 1 -> vacc).
      const int8x16_t vb01x3 = vreinterpretq_s8_u8(vshrq_n_u8(vbb01, 6));
      vacc01x01 = vmmlaq_s32(vacc01x01, va01x3, vb01x3);
      vacc23x01 = vmmlaq_s32(vacc23x01, va23x3, vb01x3);
      vacc45x01 = vmmlaq_s32(vacc45x01, va45x3, vb01x3);
      vacc67x01 = vmmlaq_s32(vacc67x01, va67x3, vb01x3);
      const int8x16_t vb23x3 = vreinterpretq_s8_u8(vshrq_n_u8(vbb23, 6));
      vacc01x23 = vmmlaq_s32(vacc01x23, va01x3, vb23x3);
      vacc23x23 = vmmlaq_s32(vacc23x23, va23x3, vb23x3);
      vacc45x23 = vmmlaq_s32(vacc45x23, va45x3, vb23x3);
      vacc67x23 = vmmlaq_s32(vacc67x23, va67x3, vb23x3);
      const int8x16_t vb45x3 = vreinterpretq_s8_u8(vshrq_n_u8(vbb45, 6));
      vacc01x45 = vmmlaq_s32(vacc01x45, va01x3, vb45x3);
      vacc23x45 = vmmlaq_s32(vacc23x45, va23x3, vb45x3);
      vacc45x45 = vmmlaq_s32(vacc45x45, va45x3, vb45x3);
      vacc67x45 = vmmlaq_s32(vacc67x45, va67x3, vb45x3);
      const int8x16_t vb67x3 = vreinterpretq_s8_u8(vshrq_n_u8(vbb67, 6));
      vacc01x67 = vmmlaq_s32(vacc01x67, va01x3, vb67x3);
      vacc23x67 = vmmlaq_s32(vacc23x67, va23x3, vb67x3);
      vacc45x67 = vmmlaq_s32(vacc45x67, va45x3, vb67x3);
      vacc67x67 = vmmlaq_s32(vacc67x67, va67x3, vb67x3);
      const int8x16_t vb89x3 = vreinterpretq_s8_u8(vshrq_n_u8(vbb89, 6));
      vacc01x89 = vmmlaq_s32(vacc01x89, va01x3, vb89x3);
      vacc23x89 = vmmlaq_s32(vacc23x89, va23x3, vb89x3);
      vacc45x89 = vmmlaq_s32(vacc45x89, va45x3, vb89x3);
      vacc67x89 = vmmlaq_s32(vacc67x89, va67x3, vb89x3);
      const int8x16_t vbABx3 = vreinterpretq_s8_u8(vshrq_n_u8(vbbAB, 6));
      vacc01xAB = vmmlaq_s32(vacc01xAB, va01x3, vbABx3);
      vacc23xAB = vmmlaq_s32(vacc23xAB, va23x3, vbABx3);
      vacc45xAB = vmmlaq_s32(vacc45xAB, va45x3, vbABx3);
      vacc67xAB = vmmlaq_s32(vacc67xAB, va67x3, vbABx3);
      const int8x16_t vbCDx3 = vreinterpretq_s8_u8(vshrq_n_u8(vbbCD, 6));
      vacc01xCD = vmmlaq_s32(vacc01xCD, va01x3, vbCDx3);
      vacc23xCD = vmmlaq_s32(vacc23xCD, va23x3, vbCDx3);
      vacc45xCD = vmmlaq_s32(vacc45xCD, va45x3, vbCDx3);
      vacc67xCD = vmmlaq_s32(vacc67xCD, va67x3, vbCDx3);
      const int8x16_t vbEFx3 = vreinterpretq_s8_u8(vshrq_n_u8(vbbEF, 6));
      vacc01xEF = vmmlaq_s32(vacc01xEF, va01x3, vbEFx3);
      vacc23xEF = vmmlaq_s32(vacc23xEF, va23x3, vbEFx3);
      vacc45xEF = vmmlaq_s32(vacc45xEF, va45x3, vbEFx3);
      vacc67xEF = vmmlaq_s32(vacc67xEF, va67x3, vbEFx3);

      k -= 32 * sizeof(int8_t);
    }
    // Handle remaining 8, 16, or 24 positions of `k`.
    if XNN_UNLIKELY(k != 0) {
      const uint8x16_t vbb01 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb23 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb45 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb67 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbb89 = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbbAB = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbbCD = vld1q_u8(w); w = (const uint8_t*) w + 16;
      const uint8x16_t vbbEF = vld1q_u8(w); w = (const uint8_t*) w + 16;

      if (k >= 16 * sizeof(int8_t)) {
        va01x0123456789ABCDEF = vld2q_lane_u64((const void*) a0, va01x0123456789ABCDEF, 0); a0 += 16;
        va23x0123456789ABCDEF = vld2q_lane_u64((const void*) a2, va23x0123456789ABCDEF, 0); a2 += 16;
        va45x0123456789ABCDEF = vld2q_lane_u64((const void*) a4, va45x0123456789ABCDEF, 0); a4 += 16;
        va67x0123456789ABCDEF = vld2q_lane_u64((const void*) a6, va67x0123456789ABCDEF, 0); a6 += 16;
        va01x0123456789ABCDEF = vld2q_lane_u64((const void*) a1, va01x0123456789ABCDEF, 1); a1 += 16;
        va23x0123456789ABCDEF = vld2q_lane_u64((const void*) a3, va23x0123456789ABCDEF, 1); a3 += 16;
        va45x0123456789ABCDEF = vld2q_lane_u64((const void*) a5, va45x0123456789ABCDEF, 1); a5 += 16;
        va67x0123456789ABCDEF = vld2q_lane_u64((const void*) a7, va67x0123456789ABCDEF, 1); a7 += 16;
        const int8x16_t va01x01234567 = vreinterpretq_s8_u64(va01x0123456789ABCDEF.val[0]);
        const int8x16_t va01x89ABCDEF = vreinterpretq_s8_u64(va01x0123456789ABCDEF.val[1]);
        const int8x16_t va23x01234567 = vreinterpretq_s8_u64(va23x0123456789ABCDEF.val[0]);
        const int8x16_t va23x89ABCDEF = vreinterpretq_s8_u64(va23x0123456789ABCDEF.val[1]);
        const int8x16_t va45x01234567 = vreinterpretq_s8_u64(va45x0123456789ABCDEF.val[0]);
        const int8x16_t va45x89ABCDEF = vreinterpretq_s8_u64(va45x0123456789ABCDEF.val[1]);
        const int8x16_t va67x01234567 = vreinterpretq_s8_u64(va67x0123456789ABCDEF.val[0]);
        const int8x16_t va67x89ABCDEF = vreinterpretq_s8_u64(va67x0123456789ABCDEF.val[1]);

        const int8x16_t vb01x0 = vreinterpretq_s8_u8(vandq_u8(vbb01, vmask03));
        vacc01x01 = vmmlaq_s32(vacc01x01, va01x01234567, vb01x0);
        vacc23x01 = vmmlaq_s32(vacc23x01, va23x01234567, vb01x0);
        vacc45x01 = vmmlaq_s32(vacc45x01, va45x01234567, vb01x0);
        vacc67x01 = vmmlaq_s32(vacc67x01, va67x01234567, vb01x0);
        const int8x16_t vb23x0 = vreinterpretq_s8_u8(vandq_u8(vbb23, vmask03));
        vacc01x23 = vmmlaq_s32(vacc01x23, va01x01234567, vb23x0);
        vacc23x23 = vmmlaq_s32(vacc23x23, va23x01234567, vb23x0);
        vacc45x23 = vmmlaq_s32(vacc45x23, va45x01234567, vb23x0);
        vacc67x23 = vmmlaq_s32(vacc67x23, va67x01234567, vb23x0);
        const int8x16_t vb45x0 = vreinterpretq_s8_u8(vandq_u8(vbb45, vmask03));
        vacc01x45 = vmmlaq_s32(vacc01x45, va01x01234567, vb45x0);
        vacc23x45 = vmmlaq_s32(vacc23x45, va23x01234567, vb45x0);
        vacc45x45 = vmmlaq_s32(vacc45x45, va45x01234567, vb45x0);
        vacc67x45 = vmmlaq_s32(vacc67x45, va67x01234567, vb45x0);
        const int8x16_t vb67x0 = vreinterpretq_s8_u8(vandq_u8(vbb67, vmask03));
        vacc01x67 = vmmlaq_s32(vacc01x67, va01x01234567, vb67x0);
        vacc23x67 = vmmlaq_s32(vacc23x67, va23x01234567, vb67x0);
        vacc45x67 = vmmlaq_s32(vacc45x67, va45x01234567, vb67x0);
        vacc67x67 = vmmlaq_s32(vacc67x67, va67x01234567, vb67x0);
        const int8x16_t vb89x0 = vreinterpretq_s8_u8(vandq_u8(vbb89, vmask03));
        vacc01x89 = vmmlaq_s32(vacc01x89, va01x01234567, vb89x0);
        vacc23x89 = vmmlaq_s32(vacc23x89, va23x01234567, vb89x0);
        vacc45x89 = vmmlaq_s32(vacc45x89, va45x01234567, vb89x0);
        vacc67x89 = vmmlaq_s32(vacc67x89, va67x01234567, vb89x0);
        const int8x16_t vbABx0 = vreinterpretq_s8_u8(vandq_u8(vbbAB, vmask03));
        vacc01xAB = vmmlaq_s32(vacc01xAB, va01x01234567, vbABx0);
        vacc23xAB = vmmlaq_s32(vacc23xAB, va23x01234567, vbABx0);
        vacc45xAB = vmmlaq_s32(vacc45xAB, va45x01234567, vbABx0);
        vacc67xAB = vmmlaq_s32(vacc67xAB, va67x01234567, vbABx0);
        const int8x16_t vbCDx0 = vreinterpretq_s8_u8(vandq_u8(vbbCD, vmask03));
        vacc01xCD = vmmlaq_s32(vacc01xCD, va01x01234567, vbCDx0);
        vacc23xCD = vmmlaq_s32(vacc23xCD, va23x01234567, vbCDx0);
        vacc45xCD = vmmlaq_s32(vacc45xCD, va45x01234567, vbCDx0);
        vacc67xCD = vmmlaq_s32(vacc67xCD, va67x01234567, vbCDx0);
        const int8x16_t vbEFx0 = vreinterpretq_s8_u8(vandq_u8(vbbEF, vmask03));
        vacc01xEF = vmmlaq_s32(vacc01xEF, va01x01234567, vbEFx0);
        vacc23xEF = vmmlaq_s32(vacc23xEF, va23x01234567, vbEFx0);
        vacc45xEF = vmmlaq_s32(vacc45xEF, va45x01234567, vbEFx0);
        vacc67xEF = vmmlaq_s32(vacc67xEF, va67x01234567, vbEFx0);
        const int8x16_t vb01x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb01, 2), vmask03));
        vacc01x01 = vmmlaq_s32(vacc01x01, va01x89ABCDEF, vb01x1);
        vacc23x01 = vmmlaq_s32(vacc23x01, va23x89ABCDEF, vb01x1);
        vacc45x01 = vmmlaq_s32(vacc45x01, va45x89ABCDEF, vb01x1);
        vacc67x01 = vmmlaq_s32(vacc67x01, va67x89ABCDEF, vb01x1);
        const int8x16_t vb23x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb23, 2), vmask03));
        vacc01x23 = vmmlaq_s32(vacc01x23, va01x89ABCDEF, vb23x1);
        vacc23x23 = vmmlaq_s32(vacc23x23, va23x89ABCDEF, vb23x1);
        vacc45x23 = vmmlaq_s32(vacc45x23, va45x89ABCDEF, vb23x1);
        vacc67x23 = vmmlaq_s32(vacc67x23, va67x89ABCDEF, vb23x1);
        const int8x16_t vb45x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb45, 2), vmask03));
        vacc01x45 = vmmlaq_s32(vacc01x45, va01x89ABCDEF, vb45x1);
        vacc23x45 = vmmlaq_s32(vacc23x45, va23x89ABCDEF, vb45x1);
        vacc45x45 = vmmlaq_s32(vacc45x45, va45x89ABCDEF, vb45x1);
        vacc67x45 = vmmlaq_s32(vacc67x45, va67x89ABCDEF, vb45x1);
        const int8x16_t vb67x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb67, 2), vmask03));
        vacc01x67 = vmmlaq_s32(vacc01x67, va01x89ABCDEF, vb67x1);
        vacc23x67 = vmmlaq_s32(vacc23x67, va23x89ABCDEF, vb67x1);
        vacc45x67 = vmmlaq_s32(vacc45x67, va45x89ABCDEF, vb67x1);
        vacc67x67 = vmmlaq_s32(vacc67x67, va67x89ABCDEF, vb67x1);
        const int8x16_t vb89x1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb89, 2), vmask03));
        vacc01x89 = vmmlaq_s32(vacc01x89, va01x89ABCDEF, vb89x1);
        vacc23x89 = vmmlaq_s32(vacc23x89, va23x89ABCDEF, vb89x1);
        vacc45x89 = vmmlaq_s32(vacc45x89, va45x89ABCDEF, vb89x1);
        vacc67x89 = vmmlaq_s32(vacc67x89, va67x89ABCDEF, vb89x1);
        const int8x16_t vbABx1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbAB, 2), vmask03));
        vacc01xAB = vmmlaq_s32(vacc01xAB, va01x89ABCDEF, vbABx1);
        vacc23xAB = vmmlaq_s32(vacc23xAB, va23x89ABCDEF, vbABx1);
        vacc45xAB = vmmlaq_s32(vacc45xAB, va45x89ABCDEF, vbABx1);
        vacc67xAB = vmmlaq_s32(vacc67xAB, va67x89ABCDEF, vbABx1);
        const int8x16_t vbCDx1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbCD, 2), vmask03));
        vacc01xCD = vmmlaq_s32(vacc01xCD, va01x89ABCDEF, vbCDx1);
        vacc23xCD = vmmlaq_s32(vacc23xCD, va23x89ABCDEF, vbCDx1);
        vacc45xCD = vmmlaq_s32(vacc45xCD, va45x89ABCDEF, vbCDx1);
        vacc67xCD = vmmlaq_s32(vacc67xCD, va67x89ABCDEF, vbCDx1);
        const int8x16_t vbEFx1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbEF, 2), vmask03));
        vacc01xEF = vmmlaq_s32(vacc01xEF, va01x89ABCDEF, vbEFx1);
        vacc23xEF = vmmlaq_s32(vacc23xEF, va23x89ABCDEF, vbEFx1);
        vacc45xEF = vmmlaq_s32(vacc45xEF, va45x89ABCDEF, vbEFx1);
        vacc67xEF = vmmlaq_s32(vacc67xEF, va67x89ABCDEF, vbEFx1);

        k -= 16 * sizeof(int8_t);
        if (k != 0) {
          uint64x2_t va01x2 = vld1q_dup_u64((const void*) a0); a0 += 8;
          uint64x2_t va23x2 = vld1q_dup_u64((const void*) a2); a2 += 8;
          uint64x2_t va45x2 = vld1q_dup_u64((const void*) a4); a4 += 8;
          uint64x2_t va67x2 = vld1q_dup_u64((const void*) a6); a6 += 8;
          va01x2 = vld1q_lane_u64((const void*) a1, va01x2, 1); a1 += 8;
          va23x2 = vld1q_lane_u64((const void*) a3, va23x2, 1); a3 += 8;
          va45x2 = vld1q_lane_u64((const void*) a5, va45x2, 1); a5 += 8;
          va67x2 = vld1q_lane_u64((const void*) a7, va67x2, 1); a7 += 8;
          const int8x16_t vb01x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb01, 4), vmask03));
          vacc01x01 = vmmlaq_s32(vacc01x01, vreinterpretq_s8_u64(va01x2), vb01x2);
          vacc23x01 = vmmlaq_s32(vacc23x01, vreinterpretq_s8_u64(va23x2), vb01x2);
          vacc45x01 = vmmlaq_s32(vacc45x01, vreinterpretq_s8_u64(va45x2), vb01x2);
          vacc67x01 = vmmlaq_s32(vacc67x01, vreinterpretq_s8_u64(va67x2), vb01x2);
          const int8x16_t vb23x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb23, 4), vmask03));
          vacc01x23 = vmmlaq_s32(vacc01x23, vreinterpretq_s8_u64(va01x2), vb23x2);
          vacc23x23 = vmmlaq_s32(vacc23x23, vreinterpretq_s8_u64(va23x2), vb23x2);
          vacc45x23 = vmmlaq_s32(vacc45x23, vreinterpretq_s8_u64(va45x2), vb23x2);
          vacc67x23 = vmmlaq_s32(vacc67x23, vreinterpretq_s8_u64(va67x2), vb23x2);
          const int8x16_t vb45x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb45, 4), vmask03));
          vacc01x45 = vmmlaq_s32(vacc01x45, vreinterpretq_s8_u64(va01x2), vb45x2);
          vacc23x45 = vmmlaq_s32(vacc23x45, vreinterpretq_s8_u64(va23x2), vb45x2);
          vacc45x45 = vmmlaq_s32(vacc45x45, vreinterpretq_s8_u64(va45x2), vb45x2);
          vacc67x45 = vmmlaq_s32(vacc67x45, vreinterpretq_s8_u64(va67x2), vb45x2);
          const int8x16_t vb67x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb67, 4), vmask03));
          vacc01x67 = vmmlaq_s32(vacc01x67, vreinterpretq_s8_u64(va01x2), vb67x2);
          vacc23x67 = vmmlaq_s32(vacc23x67, vreinterpretq_s8_u64(va23x2), vb67x2);
          vacc45x67 = vmmlaq_s32(vacc45x67, vreinterpretq_s8_u64(va45x2), vb67x2);
          vacc67x67 = vmmlaq_s32(vacc67x67, vreinterpretq_s8_u64(va67x2), vb67x2);
          const int8x16_t vb89x2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbb89, 4), vmask03));
          vacc01x89 = vmmlaq_s32(vacc01x89, vreinterpretq_s8_u64(va01x2), vb89x2);
          vacc23x89 = vmmlaq_s32(vacc23x89, vreinterpretq_s8_u64(va23x2), vb89x2);
          vacc45x89 = vmmlaq_s32(vacc45x89, vreinterpretq_s8_u64(va45x2), vb89x2);
          vacc67x89 = vmmlaq_s32(vacc67x89, vreinterpretq_s8_u64(va67x2), vb89x2);
          const int8x16_t vbABx2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbAB, 4), vmask03));
          vacc01xAB = vmmlaq_s32(vacc01xAB, vreinterpretq_s8_u64(va01x2), vbABx2);
          vacc23xAB = vmmlaq_s32(vacc23xAB, vreinterpretq_s8_u64(va23x2), vbABx2);
          vacc45xAB = vmmlaq_s32(vacc45xAB, vreinterpretq_s8_u64(va45x2), vbABx2);
          vacc67xAB = vmmlaq_s32(vacc67xAB, vreinterpretq_s8_u64(va67x2), vbABx2);
          const int8x16_t vbCDx2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbCD, 4), vmask03));
          vacc01xCD = vmmlaq_s32(vacc01xCD, vreinterpretq_s8_u64(va01x2), vbCDx2);
          vacc23xCD = vmmlaq_s32(vacc23xCD, vreinterpretq_s8_u64(va23x2), vbCDx2);
          vacc45xCD = vmmlaq_s32(vacc45xCD, vreinterpretq_s8_u64(va45x2), vbCDx2);
          vacc67xCD = vmmlaq_s32(vacc67xCD, vreinterpretq_s8_u64(va67x2), vbCDx2);
          const int8x16_t vbEFx2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vbbEF, 4), vmask03));
          vacc01xEF = vmmlaq_s32(vacc01xEF, vreinterpretq_s8_u64(va01x2), vbEFx2);
          vacc23xEF = vmmlaq_s32(vacc23xEF, vreinterpretq_s8_u64(va23x2), vbEFx2);
          vacc45xEF = vmmlaq_s32(vacc45xEF, vreinterpretq_s8_u64(va45x2), vbEFx2);
          vacc67xEF = vmmlaq_s32(vacc67xEF, vreinterpretq_s8_u64(va67x2), vbEFx2);
        }
      } else {
        uint64x2_t va01x0 = vld1q_dup_u64((const void*) a0); a0 += 8;
        uint64x2_t va23x0 = vld1q_dup_u64((const void*) a2); a2 += 8;
        uint64x2_t va45x0 = vld1q_dup_u64((const void*) a4); a4 += 8;
        uint64x2_t va67x0 = vld1q_dup_u64((const void*) a6); a6 += 8;
        va01x0 = vld1q_lane_u64((const void*) a1, va01x0, 1); a1 += 8;
        va23x0 = vld1q_lane_u64((const void*) a3, va23x0, 1); a3 += 8;
        va45x0 = vld1q_lane_u64((const void*) a5, va45x0, 1); a5 += 8;
        va67x0 = vld1q_lane_u64((const void*) a7, va67x0, 1); a7 += 8;
        const int8x16_t vb01x0 = vreinterpretq_s8_u8(vandq_u8(vbb01, vmask03));
        vacc01x01 = vmmlaq_s32(vacc01x01, vreinterpretq_s8_u64(va01x0), vb01x0);
        vacc23x01 = vmmlaq_s32(vacc23x01, vreinterpretq_s8_u64(va23x0), vb01x0);
        vacc45x01 = vmmlaq_s32(vacc45x01, vreinterpretq_s8_u64(va45x0), vb01x0);
        vacc67x01 = vmmlaq_s32(vacc67x01, vreinterpretq_s8_u64(va67x0), vb01x0);
        const int8x16_t vb23x0 = vreinterpretq_s8_u8(vandq_u8(vbb23, vmask03));
        vacc01x23 = vmmlaq_s32(vacc01x23, vreinterpretq_s8_u64(va01x0), vb23x0);
        vacc23x23 = vmmlaq_s32(vacc23x23, vreinterpretq_s8_u64(va23x0), vb23x0);
        vacc45x23 = vmmlaq_s32(vacc45x23, vreinterpretq_s8_u64(va45x0), vb23x0);
        vacc67x23 = vmmlaq_s32(vacc67x23, vreinterpretq_s8_u64(va67x0), vb23x0);
        const int8x16_t vb45x0 = vreinterpretq_s8_u8(vandq_u8(vbb45, vmask03));
        vacc01x45 = vmmlaq_s32(vacc01x45, vreinterpretq_s8_u64(va01x0), vb45x0);
        vacc23x45 = vmmlaq_s32(vacc23x45, vreinterpretq_s8_u64(va23x0), vb45x0);
        vacc45x45 = vmmlaq_s32(vacc45x45, vreinterpretq_s8_u64(va45x0), vb45x0);
        vacc67x45 = vmmlaq_s32(vacc67x45, vreinterpretq_s8_u64(va67x0), vb45x0);
        const int8x16_t vb67x0 = vreinterpretq_s8_u8(vandq_u8(vbb67, vmask03));
        vacc01x67 = vmmlaq_s32(vacc01x67, vreinterpretq_s8_u64(va01x0), vb67x0);
        vacc23x67 = vmmlaq_s32(vacc23x67, vreinterpretq_s8_u64(va23x0), vb67x0);
        vacc45x67 = vmmlaq_s32(vacc45x67, vreinterpretq_s8_u64(va45x0), vb67x0);
        vacc67x67 = vmmlaq_s32(vacc67x67, vreinterpretq_s8_u64(va67x0), vb67x0);
        const int8x16_t vb89x0 = vreinterpretq_s8_u8(vandq_u8(vbb89, vmask03));
        vacc01x89 = vmmlaq_s32(vacc01x89, vreinterpretq_s8_u64(va01x0), vb89x0);
        vacc23x89 = vmmlaq_s32(vacc23x89, vreinterpretq_s8_u64(va23x0), vb89x0);
        vacc45x89 = vmmlaq_s32(vacc45x89, vreinterpretq_s8_u64(va45x0), vb89x0);
        vacc67x89 = vmmlaq_s32(vacc67x89, vreinterpretq_s8_u64(va67x0), vb89x0);
        const int8x16_t vbABx0 = vreinterpretq_s8_u8(vandq_u8(vbbAB, vmask03));
        vacc01xAB = vmmlaq_s32(vacc01xAB, vreinterpretq_s8_u64(va01x0), vbABx0);
        vacc23xAB = vmmlaq_s32(vacc23xAB, vreinterpretq_s8_u64(va23x0), vbABx0);
        vacc45xAB = vmmlaq_s32(vacc45xAB, vreinterpretq_s8_u64(va45x0), vbABx0);
        vacc67xAB = vmmlaq_s32(vacc67xAB, vreinterpretq_s8_u64(va67x0), vbABx0);
        const int8x16_t vbCDx0 = vreinterpretq_s8_u8(vandq_u8(vbbCD, vmask03));
        vacc01xCD = vmmlaq_s32(vacc01xCD, vreinterpretq_s8_u64(va01x0), vbCDx0);
        vacc23xCD = vmmlaq_s32(vacc23xCD, vreinterpretq_s8_u64(va23x0), vbCDx0);
        vacc45xCD = vmmlaq_s32(vacc45xCD, vreinterpretq_s8_u64(va45x0), vbCDx0);
        vacc67xCD = vmmlaq_s32(vacc67xCD, vreinterpretq_s8_u64(va67x0), vbCDx0);
        const int8x16_t vbEFx0 = vreinterpretq_s8_u8(vandq_u8(vbbEF, vmask03));
        vacc01xEF = vmmlaq_s32(vacc01xEF, vreinterpretq_s8_u64(va01x0), vbEFx0);
        vacc23xEF = vmmlaq_s32(vacc23xEF, vreinterpretq_s8_u64(va23x0), vbEFx0);
        vacc45xEF = vmmlaq_s32(vacc45xEF, vreinterpretq_s8_u64(va45x0), vbEFx0);
        vacc67xEF = vmmlaq_s32(vacc67xEF, vreinterpretq_s8_u64(va67x0), vbEFx0);
      }
    }

    int32x4_t vacc0x0123 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc01x01), vreinterpretq_u64_s32(vacc01x23)));
    int32x4_t vacc1x0123 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc01x01), vreinterpretq_u64_s32(vacc01x23)));
    int32x4_t vacc0x4567 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc01x45), vreinterpretq_u64_s32(vacc01x67)));
    int32x4_t vacc1x4567 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc01x45), vreinterpretq_u64_s32(vacc01x67)));
    int32x4_t vacc0x89AB = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc01x89), vreinterpretq_u64_s32(vacc01xAB)));
    int32x4_t vacc1x89AB = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc01x89), vreinterpretq_u64_s32(vacc01xAB)));
    int32x4_t vacc0xCDEF = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc01xCD), vreinterpretq_u64_s32(vacc01xEF)));
    int32x4_t vacc1xCDEF = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc01xCD), vreinterpretq_u64_s32(vacc01xEF)));
    int32x4_t vacc2x0123 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc23x01), vreinterpretq_u64_s32(vacc23x23)));
    int32x4_t vacc3x0123 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc23x01), vreinterpretq_u64_s32(vacc23x23)));
    int32x4_t vacc2x4567 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc23x45), vreinterpretq_u64_s32(vacc23x67)));
    int32x4_t vacc3x4567 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc23x45), vreinterpretq_u64_s32(vacc23x67)));
    int32x4_t vacc2x89AB = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc23x89), vreinterpretq_u64_s32(vacc23xAB)));
    int32x4_t vacc3x89AB = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc23x89), vreinterpretq_u64_s32(vacc23xAB)));
    int32x4_t vacc2xCDEF = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc23xCD), vreinterpretq_u64_s32(vacc23xEF)));
    int32x4_t vacc3xCDEF = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc23xCD), vreinterpretq_u64_s32(vacc23xEF)));
    int32x4_t vacc4x0123 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc45x01), vreinterpretq_u64_s32(vacc45x23)));
    int32x4_t vacc5x0123 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc45x01), vreinterpretq_u64_s32(vacc45x23)));
    int32x4_t vacc4x4567 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc45x45), vreinterpretq_u64_s32(vacc45x67)));
    int32x4_t vacc5x4567 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc45x45), vreinterpretq_u64_s32(vacc45x67)));
    int32x4_t vacc4x89AB = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc45x89), vreinterpretq_u64_s32(vacc45xAB)));
    int32x4_t vacc5x89AB = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc45x89), vreinterpretq_u64_s32(vacc45xAB)));
    int32x4_t vacc4xCDEF = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc45xCD), vreinterpretq_u64_s32(vacc45xEF)));
    int32x4_t vacc5xCDEF = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc45xCD), vreinterpretq_u64_s32(vacc45xEF)));
    int32x4_t vacc6x0123 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc67x01), vreinterpretq_u64_s32(vacc67x23)));
    int32x4_t vacc7x0123 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc67x01), vreinterpretq_u64_s32(vacc67x23)));
    int32x4_t vacc6x4567 = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc67x45), vreinterpretq_u64_s32(vacc67x67)));
    int32x4_t vacc7x4567 = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc67x45), vreinterpretq_u64_s32(vacc67x67)));
    int32x4_t vacc6x89AB = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc67x89), vreinterpretq_u64_s32(vacc67xAB)));
    int32x4_t vacc7x89AB = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc67x89), vreinterpretq_u64_s32(vacc67xAB)));
    int32x4_t vacc6xCDEF = vreinterpretq_s32_u64(vtrn1q_u64(vreinterpretq_u64_s32(vacc67xCD), vreinterpretq_u64_s32(vacc67xEF)));
    int32x4_t vacc7xCDEF = vreinterpretq_s32_u64(vtrn2q_u64(vreinterpretq_u64_s32(vacc67xCD), vreinterpretq_u64_s32(vacc67xEF)));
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
    const float32x4_t kernel_zero_points_0123 = vld1q_f32(kzp); kzp = (const float*) kzp + 4;
    const float32x4_t biased_kernel_zero_points_0123 = vaddq_f32(kernel_zero_points_0123, vtwo);
    const float32x4_t kernel_zero_points_4567 = vld1q_f32(kzp); kzp = (const float*) kzp + 4;
    const float32x4_t biased_kernel_zero_points_4567 = vaddq_f32(kernel_zero_points_4567, vtwo);
    const float32x4_t kernel_zero_points_89AB = vld1q_f32(kzp); kzp = (const float*) kzp + 4;
    const float32x4_t biased_kernel_zero_points_89AB = vaddq_f32(kernel_zero_points_89AB, vtwo);
    const float32x4_t kernel_zero_points_CDEF = vld1q_f32(kzp); kzp = (const float*) kzp + 4;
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
      vfmaq_f32(vout0x0123, kernel_zero_points_0123, vscaled_input_zero_point_0);
    vout0x4567 =
      vfmaq_f32(vout0x4567, kernel_zero_points_4567, vscaled_input_zero_point_0);
    vout0x89AB =
      vfmaq_f32(vout0x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_0);
    vout0xCDEF =
      vfmaq_f32(vout0xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_0);
    vout1x0123 =
      vfmaq_f32(vout1x0123, kernel_zero_points_0123, vscaled_input_zero_point_1);
    vout1x4567 =
      vfmaq_f32(vout1x4567, kernel_zero_points_4567, vscaled_input_zero_point_1);
    vout1x89AB =
      vfmaq_f32(vout1x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_1);
    vout1xCDEF =
      vfmaq_f32(vout1xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_1);
    vout2x0123 =
      vfmaq_f32(vout2x0123, kernel_zero_points_0123, vscaled_input_zero_point_2);
    vout2x4567 =
      vfmaq_f32(vout2x4567, kernel_zero_points_4567, vscaled_input_zero_point_2);
    vout2x89AB =
      vfmaq_f32(vout2x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_2);
    vout2xCDEF =
      vfmaq_f32(vout2xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_2);
    vout3x0123 =
      vfmaq_f32(vout3x0123, kernel_zero_points_0123, vscaled_input_zero_point_3);
    vout3x4567 =
      vfmaq_f32(vout3x4567, kernel_zero_points_4567, vscaled_input_zero_point_3);
    vout3x89AB =
      vfmaq_f32(vout3x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_3);
    vout3xCDEF =
      vfmaq_f32(vout3xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_3);
    vout4x0123 =
      vfmaq_f32(vout4x0123, kernel_zero_points_0123, vscaled_input_zero_point_4);
    vout4x4567 =
      vfmaq_f32(vout4x4567, kernel_zero_points_4567, vscaled_input_zero_point_4);
    vout4x89AB =
      vfmaq_f32(vout4x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_4);
    vout4xCDEF =
      vfmaq_f32(vout4xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_4);
    vout5x0123 =
      vfmaq_f32(vout5x0123, kernel_zero_points_0123, vscaled_input_zero_point_5);
    vout5x4567 =
      vfmaq_f32(vout5x4567, kernel_zero_points_4567, vscaled_input_zero_point_5);
    vout5x89AB =
      vfmaq_f32(vout5x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_5);
    vout5xCDEF =
      vfmaq_f32(vout5xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_5);
    vout6x0123 =
      vfmaq_f32(vout6x0123, kernel_zero_points_0123, vscaled_input_zero_point_6);
    vout6x4567 =
      vfmaq_f32(vout6x4567, kernel_zero_points_4567, vscaled_input_zero_point_6);
    vout6x89AB =
      vfmaq_f32(vout6x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_6);
    vout6xCDEF =
      vfmaq_f32(vout6xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_6);
    vout7x0123 =
      vfmaq_f32(vout7x0123, kernel_zero_points_0123, vscaled_input_zero_point_7);
    vout7x4567 =
      vfmaq_f32(vout7x4567, kernel_zero_points_4567, vscaled_input_zero_point_7);
    vout7x89AB =
      vfmaq_f32(vout7x89AB, kernel_zero_points_89AB, vscaled_input_zero_point_7);
    vout7xCDEF =
      vfmaq_f32(vout7xCDEF, kernel_zero_points_CDEF, vscaled_input_zero_point_7);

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
    vout0x0123 = vfmaq_f32(vbias0123, vout0x0123, vfilter_output_scale0123);
    vout1x0123 = vfmaq_f32(vbias0123, vout1x0123, vfilter_output_scale0123);
    vout2x0123 = vfmaq_f32(vbias0123, vout2x0123, vfilter_output_scale0123);
    vout3x0123 = vfmaq_f32(vbias0123, vout3x0123, vfilter_output_scale0123);
    vout4x0123 = vfmaq_f32(vbias0123, vout4x0123, vfilter_output_scale0123);
    vout5x0123 = vfmaq_f32(vbias0123, vout5x0123, vfilter_output_scale0123);
    vout6x0123 = vfmaq_f32(vbias0123, vout6x0123, vfilter_output_scale0123);
    vout7x0123 = vfmaq_f32(vbias0123, vout7x0123, vfilter_output_scale0123);
    const float32x4_t vbias4567 = vld1q_f32(w); w = (const float*) w + 4;
    vout0x4567 = vfmaq_f32(vbias4567, vout0x4567, vfilter_output_scale4567);
    vout1x4567 = vfmaq_f32(vbias4567, vout1x4567, vfilter_output_scale4567);
    vout2x4567 = vfmaq_f32(vbias4567, vout2x4567, vfilter_output_scale4567);
    vout3x4567 = vfmaq_f32(vbias4567, vout3x4567, vfilter_output_scale4567);
    vout4x4567 = vfmaq_f32(vbias4567, vout4x4567, vfilter_output_scale4567);
    vout5x4567 = vfmaq_f32(vbias4567, vout5x4567, vfilter_output_scale4567);
    vout6x4567 = vfmaq_f32(vbias4567, vout6x4567, vfilter_output_scale4567);
    vout7x4567 = vfmaq_f32(vbias4567, vout7x4567, vfilter_output_scale4567);
    const float32x4_t vbias89AB = vld1q_f32(w); w = (const float*) w + 4;
    vout0x89AB = vfmaq_f32(vbias89AB, vout0x89AB, vfilter_output_scale89AB);
    vout1x89AB = vfmaq_f32(vbias89AB, vout1x89AB, vfilter_output_scale89AB);
    vout2x89AB = vfmaq_f32(vbias89AB, vout2x89AB, vfilter_output_scale89AB);
    vout3x89AB = vfmaq_f32(vbias89AB, vout3x89AB, vfilter_output_scale89AB);
    vout4x89AB = vfmaq_f32(vbias89AB, vout4x89AB, vfilter_output_scale89AB);
    vout5x89AB = vfmaq_f32(vbias89AB, vout5x89AB, vfilter_output_scale89AB);
    vout6x89AB = vfmaq_f32(vbias89AB, vout6x89AB, vfilter_output_scale89AB);
    vout7x89AB = vfmaq_f32(vbias89AB, vout7x89AB, vfilter_output_scale89AB);
    const float32x4_t vbiasCDEF = vld1q_f32(w); w = (const float*) w + 4;
    vout0xCDEF = vfmaq_f32(vbiasCDEF, vout0xCDEF, vfilter_output_scaleCDEF);
    vout1xCDEF = vfmaq_f32(vbiasCDEF, vout1xCDEF, vfilter_output_scaleCDEF);
    vout2xCDEF = vfmaq_f32(vbiasCDEF, vout2xCDEF, vfilter_output_scaleCDEF);
    vout3xCDEF = vfmaq_f32(vbiasCDEF, vout3xCDEF, vfilter_output_scaleCDEF);
    vout4xCDEF = vfmaq_f32(vbiasCDEF, vout4xCDEF, vfilter_output_scaleCDEF);
    vout5xCDEF = vfmaq_f32(vbiasCDEF, vout5xCDEF, vfilter_output_scaleCDEF);
    vout6xCDEF = vfmaq_f32(vbiasCDEF, vout6xCDEF, vfilter_output_scaleCDEF);
    vout7xCDEF = vfmaq_f32(vbiasCDEF, vout7xCDEF, vfilter_output_scaleCDEF);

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
