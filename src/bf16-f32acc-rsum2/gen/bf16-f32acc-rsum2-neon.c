// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/neon.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <arm_neon.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

static XNN_INLINE float reduce_add_f32x4(float32x4_t v) {
  float32x2_t v2 = vadd_f32(vget_low_f32(v), vget_high_f32(v));
  v2 = vpadd_f32(v2, v2);
  return vget_lane_f32(v2, 0);
}


void xnn_bf16_f32acc_rsum2_ukernel__neon_u8(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  double total = 0.0;
  const size_t chunk_bytes = 4096;
  while (batch >= 8 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (8 * sizeof(uint16_t));
    batch -= chunk;

    float32x4_t vacc0 = vmovq_n_f32(0.0f);
    for (; chunk != 0; chunk -= 8 * sizeof(uint16_t)) {
      const uint16x8_t vu0 = vld1q_u16(i + 0);
      i += 8;

      const float32x4_t vlo0 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu0), 16));
      const float32x4_t vhi0 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu0), 16));
      #if __ARM_FEATURE_FMA
      vacc0 = vfmaq_f32(vacc0, vlo0, vlo0);
      vacc0 = vfmaq_f32(vacc0, vhi0, vhi0);
      #else
      vacc0 = vmlaq_f32(vacc0, vlo0, vlo0);
      vacc0 = vmlaq_f32(vacc0, vhi0, vhi0);
      #endif
    }
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    float32x4_t vacc = vmovq_n_f32(0.0f);
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const uint16x8_t vu = vld1q_u16(tail);
      const float32x4_t vlo =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu), 16));
      const float32x4_t vhi =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu), 16));
      #if __ARM_FEATURE_FMA
      vacc = vfmaq_f32(vacc, vlo, vlo);
      vacc = vfmaq_f32(vacc, vhi, vhi);
      #else
      vacc = vmlaq_f32(vacc, vlo, vlo);
      vacc = vmlaq_f32(vacc, vhi, vhi);
      #endif
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__neon_u16_acc2(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  double total = 0.0;
  const size_t chunk_bytes = 8192;
  while (batch >= 16 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (16 * sizeof(uint16_t));
    batch -= chunk;

    float32x4_t vacc0 = vmovq_n_f32(0.0f);
    float32x4_t vacc1 = vmovq_n_f32(0.0f);
    for (; chunk != 0; chunk -= 16 * sizeof(uint16_t)) {
      const uint16x8_t vu0 = vld1q_u16(i + 0);
      const uint16x8_t vu1 = vld1q_u16(i + 8);
      i += 16;

      const float32x4_t vlo0 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu0), 16));
      const float32x4_t vhi0 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu0), 16));
      const float32x4_t vlo1 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu1), 16));
      const float32x4_t vhi1 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu1), 16));
      #if __ARM_FEATURE_FMA
      vacc0 = vfmaq_f32(vacc0, vlo0, vlo0);
      vacc0 = vfmaq_f32(vacc0, vhi0, vhi0);
      vacc1 = vfmaq_f32(vacc1, vlo1, vlo1);
      vacc1 = vfmaq_f32(vacc1, vhi1, vhi1);
      #else
      vacc0 = vmlaq_f32(vacc0, vlo0, vlo0);
      vacc0 = vmlaq_f32(vacc0, vhi0, vhi0);
      vacc1 = vmlaq_f32(vacc1, vlo1, vlo1);
      vacc1 = vmlaq_f32(vacc1, vhi1, vhi1);
      #endif
    }
    vacc0 = vaddq_f32(vacc0, vacc1);
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    float32x4_t vacc = vmovq_n_f32(0.0f);
    if (batch >= 8 * sizeof(uint16_t)) {
      const uint16x8_t vu = vld1q_u16(i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const float32x4_t vlo =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu), 16));
      const float32x4_t vhi =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu), 16));
      #if __ARM_FEATURE_FMA
      vacc = vfmaq_f32(vacc, vlo, vlo);
      vacc = vfmaq_f32(vacc, vhi, vhi);
      #else
      vacc = vmlaq_f32(vacc, vlo, vlo);
      vacc = vmlaq_f32(vacc, vhi, vhi);
      #endif
    }
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const uint16x8_t vu = vld1q_u16(tail);
      const float32x4_t vlo =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu), 16));
      const float32x4_t vhi =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu), 16));
      #if __ARM_FEATURE_FMA
      vacc = vfmaq_f32(vacc, vlo, vlo);
      vacc = vfmaq_f32(vacc, vhi, vhi);
      #else
      vacc = vmlaq_f32(vacc, vlo, vlo);
      vacc = vmlaq_f32(vacc, vhi, vhi);
      #endif
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__neon_u32_acc4(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  double total = 0.0;
  const size_t chunk_bytes = 16384;
  while (batch >= 32 * sizeof(uint16_t)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (32 * sizeof(uint16_t));
    batch -= chunk;

    float32x4_t vacc0 = vmovq_n_f32(0.0f);
    float32x4_t vacc1 = vmovq_n_f32(0.0f);
    float32x4_t vacc2 = vmovq_n_f32(0.0f);
    float32x4_t vacc3 = vmovq_n_f32(0.0f);
    for (; chunk != 0; chunk -= 32 * sizeof(uint16_t)) {
      const uint16x8_t vu0 = vld1q_u16(i + 0);
      const uint16x8_t vu1 = vld1q_u16(i + 8);
      const uint16x8_t vu2 = vld1q_u16(i + 16);
      const uint16x8_t vu3 = vld1q_u16(i + 24);
      i += 32;

      const float32x4_t vlo0 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu0), 16));
      const float32x4_t vhi0 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu0), 16));
      const float32x4_t vlo1 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu1), 16));
      const float32x4_t vhi1 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu1), 16));
      const float32x4_t vlo2 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu2), 16));
      const float32x4_t vhi2 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu2), 16));
      const float32x4_t vlo3 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu3), 16));
      const float32x4_t vhi3 =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu3), 16));
      #if __ARM_FEATURE_FMA
      vacc0 = vfmaq_f32(vacc0, vlo0, vlo0);
      vacc0 = vfmaq_f32(vacc0, vhi0, vhi0);
      vacc1 = vfmaq_f32(vacc1, vlo1, vlo1);
      vacc1 = vfmaq_f32(vacc1, vhi1, vhi1);
      vacc2 = vfmaq_f32(vacc2, vlo2, vlo2);
      vacc2 = vfmaq_f32(vacc2, vhi2, vhi2);
      vacc3 = vfmaq_f32(vacc3, vlo3, vlo3);
      vacc3 = vfmaq_f32(vacc3, vhi3, vhi3);
      #else
      vacc0 = vmlaq_f32(vacc0, vlo0, vlo0);
      vacc0 = vmlaq_f32(vacc0, vhi0, vhi0);
      vacc1 = vmlaq_f32(vacc1, vlo1, vlo1);
      vacc1 = vmlaq_f32(vacc1, vhi1, vhi1);
      vacc2 = vmlaq_f32(vacc2, vlo2, vlo2);
      vacc2 = vmlaq_f32(vacc2, vhi2, vhi2);
      vacc3 = vmlaq_f32(vacc3, vlo3, vlo3);
      vacc3 = vmlaq_f32(vacc3, vhi3, vhi3);
      #endif
    }
    vacc0 = vaddq_f32(vacc0, vacc2);
    vacc1 = vaddq_f32(vacc1, vacc3);
    vacc0 = vaddq_f32(vacc0, vacc1);
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch != 0) {
    float32x4_t vacc = vmovq_n_f32(0.0f);
    if (batch >= 8 * sizeof(uint16_t)) {
      const uint16x8_t vu = vld1q_u16(i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const float32x4_t vlo =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu), 16));
      const float32x4_t vhi =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu), 16));
      #if __ARM_FEATURE_FMA
      vacc = vfmaq_f32(vacc, vlo, vlo);
      vacc = vfmaq_f32(vacc, vhi, vhi);
      #else
      vacc = vmlaq_f32(vacc, vlo, vlo);
      vacc = vmlaq_f32(vacc, vhi, vhi);
      #endif
    }
    if (batch >= 8 * sizeof(uint16_t)) {
      const uint16x8_t vu = vld1q_u16(i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const float32x4_t vlo =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu), 16));
      const float32x4_t vhi =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu), 16));
      #if __ARM_FEATURE_FMA
      vacc = vfmaq_f32(vacc, vlo, vlo);
      vacc = vfmaq_f32(vacc, vhi, vhi);
      #else
      vacc = vmlaq_f32(vacc, vlo, vlo);
      vacc = vmlaq_f32(vacc, vhi, vhi);
      #endif
    }
    if (batch >= 8 * sizeof(uint16_t)) {
      const uint16x8_t vu = vld1q_u16(i);
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      const float32x4_t vlo =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu), 16));
      const float32x4_t vhi =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu), 16));
      #if __ARM_FEATURE_FMA
      vacc = vfmaq_f32(vacc, vlo, vlo);
      vacc = vfmaq_f32(vacc, vhi, vhi);
      #else
      vacc = vmlaq_f32(vacc, vlo, vlo);
      vacc = vmlaq_f32(vacc, vhi, vhi);
      #endif
    }
    if XNN_UNLIKELY(batch != 0) {
      assert(batch >= 1 * sizeof(uint16_t));
      assert(batch <= 7 * sizeof(uint16_t));
      uint16_t tail[8] = {0};
      memcpy(tail, i, batch);
      const uint16x8_t vu = vld1q_u16(tail);
      const float32x4_t vlo =
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vu), 16));
      const float32x4_t vhi =
          vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vu), 16));
      #if __ARM_FEATURE_FMA
      vacc = vfmaq_f32(vacc, vlo, vlo);
      vacc = vfmaq_f32(vacc, vhi, vhi);
      #else
      vacc = vmlaq_f32(vacc, vlo, vlo);
      vacc = vmlaq_f32(vacc, vhi, vhi);
      #endif
    }
    total += (double) reduce_add_f32x4(vacc);
  }

  *output += (float) (total * (double) params->scalar.scale);
}
