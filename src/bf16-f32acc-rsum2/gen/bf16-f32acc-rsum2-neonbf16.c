// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/neonbf16.c.in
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

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

static XNN_INLINE float reduce_add_f32x4(float32x4_t v) {
  float32x2_t v2 = vadd_f32(vget_low_f32(v), vget_high_f32(v));
  v2 = vpadd_f32(v2, v2);
  return vget_lane_f32(v2, 0);
}


void xnn_bf16_f32acc_rsum2_ukernel__neonbf16_u8(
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
      const bfloat16x8_t vb0 =
          vreinterpretq_bf16_u16(vld1q_u16(i + 0));
      i += 8;

      vacc0 = vbfdotq_f32(vacc0, vb0, vb0);
    }
    total += (double) reduce_add_f32x4(vacc0);
  }

  if XNN_UNLIKELY(batch != 0) {
    assert(batch >= 1 * sizeof(uint16_t));
    assert(batch <= 7 * sizeof(uint16_t));
    float tail_acc = 0.0f;
    do {
      const float x = uint32_as_float((uint32_t) (*i++) << 16);
      tail_acc += x * x;
      batch -= sizeof(uint16_t);
    } while (batch != 0);
    total += (double) tail_acc;
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__neonbf16_u16_acc2(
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
      const bfloat16x8_t vb0 =
          vreinterpretq_bf16_u16(vld1q_u16(i + 0));
      const bfloat16x8_t vb1 =
          vreinterpretq_bf16_u16(vld1q_u16(i + 8));
      i += 16;

      vacc0 = vbfdotq_f32(vacc0, vb0, vb0);
      vacc1 = vbfdotq_f32(vacc1, vb1, vb1);
    }
    vacc0 = vaddq_f32(vacc0, vacc1);
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch >= 8 * sizeof(uint16_t)) {
    float32x4_t vacc = vmovq_n_f32(0.0f);
    if (batch >= 8 * sizeof(uint16_t)) {
      const bfloat16x8_t vb = vreinterpretq_bf16_u16(vld1q_u16(i));
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      vacc = vbfdotq_f32(vacc, vb, vb);
    }
    total += (double) reduce_add_f32x4(vacc);
  }
  if XNN_UNLIKELY(batch != 0) {
    assert(batch >= 1 * sizeof(uint16_t));
    assert(batch <= 7 * sizeof(uint16_t));
    float tail_acc = 0.0f;
    do {
      const float x = uint32_as_float((uint32_t) (*i++) << 16);
      tail_acc += x * x;
      batch -= sizeof(uint16_t);
    } while (batch != 0);
    total += (double) tail_acc;
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__neonbf16_u32_acc4(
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
      const bfloat16x8_t vb0 =
          vreinterpretq_bf16_u16(vld1q_u16(i + 0));
      const bfloat16x8_t vb1 =
          vreinterpretq_bf16_u16(vld1q_u16(i + 8));
      const bfloat16x8_t vb2 =
          vreinterpretq_bf16_u16(vld1q_u16(i + 16));
      const bfloat16x8_t vb3 =
          vreinterpretq_bf16_u16(vld1q_u16(i + 24));
      i += 32;

      vacc0 = vbfdotq_f32(vacc0, vb0, vb0);
      vacc1 = vbfdotq_f32(vacc1, vb1, vb1);
      vacc2 = vbfdotq_f32(vacc2, vb2, vb2);
      vacc3 = vbfdotq_f32(vacc3, vb3, vb3);
    }
    vacc0 = vaddq_f32(vacc0, vacc2);
    vacc1 = vaddq_f32(vacc1, vacc3);
    vacc0 = vaddq_f32(vacc0, vacc1);
    total += (double) reduce_add_f32x4(vacc0);
  }

  if (batch >= 8 * sizeof(uint16_t)) {
    float32x4_t vacc = vmovq_n_f32(0.0f);
    if (batch >= 8 * sizeof(uint16_t)) {
      const bfloat16x8_t vb = vreinterpretq_bf16_u16(vld1q_u16(i));
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      vacc = vbfdotq_f32(vacc, vb, vb);
    }
    if (batch >= 8 * sizeof(uint16_t)) {
      const bfloat16x8_t vb = vreinterpretq_bf16_u16(vld1q_u16(i));
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      vacc = vbfdotq_f32(vacc, vb, vb);
    }
    if (batch >= 8 * sizeof(uint16_t)) {
      const bfloat16x8_t vb = vreinterpretq_bf16_u16(vld1q_u16(i));
      i += 8;
      batch -= 8 * sizeof(uint16_t);
      vacc = vbfdotq_f32(vacc, vb, vb);
    }
    total += (double) reduce_add_f32x4(vacc);
  }
  if XNN_UNLIKELY(batch != 0) {
    assert(batch >= 1 * sizeof(uint16_t));
    assert(batch <= 7 * sizeof(uint16_t));
    float tail_acc = 0.0f;
    do {
      const float x = uint32_as_float((uint32_t) (*i++) << 16);
      tail_acc += x * x;
      batch -= sizeof(uint16_t);
    } while (batch != 0);
    total += (double) tail_acc;
  }

  *output += (float) (total * (double) params->scalar.scale);
}
