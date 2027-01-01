// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-rsum2/neonfp16arith.c.in
//   Generator: tools/xngen
//
// Copyright 2025 Google LLC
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


void xnn_f16_f32acc_rsum2_ukernel__neonfp16fmlal_u8_acc2(
    size_t batch, const void* input_ptr, void* output_ptr,
    const void* restrict params_ptr) {
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  float32x4_t vacc0 = vmovq_n_f32(0.0f);
  float32x4_t vacc1 = vmovq_n_f32(0.0f);
  for (; batch >= 8 * sizeof(uint16_t); batch -= 8 * sizeof(uint16_t)) {
    const float16x8_t vh01 = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;

    vacc0 = vfmlalq_low_f16(vacc0, vh01, vh01);
    vacc1 = vfmlalq_high_f16(vacc1, vh01, vh01);
  }
  vacc0 = vaddq_f32(vacc0, vacc1);
  const float32x2_t vscale = vdup_n_f32(params->scalar.scale);
  if XNN_UNLIKELY(batch & (4 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u16(vld1_u16((const void*) i));
    i += 4;
    const float16x8_t vhq = vcombine_f16(vh, vh);
    vacc0 = vfmlalq_low_f16(vacc0, vhq, vhq);
  }
  float32x2_t vacc = vadd_f32(vget_low_f32(vacc0), vget_high_f32(vacc0));
  if XNN_UNLIKELY(batch & (2 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u32(vld1_dup_u32((const void*) i));
    i += 2;
    vacc = vfmlal_low_f16(vacc, vh, vh);
  }
  vacc = vpadd_f32(vacc, vacc);
  if XNN_UNLIKELY(batch & (1 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u16(vld1_dup_u16(i));
    vacc = vfmlal_low_f16(vacc, vh, vh);
  }
  vacc = vmul_f32(vacc, vscale);

  float vout = vget_lane_f32(vacc, 0);
  *output += vout;
}

void xnn_f16_f32acc_rsum2_ukernel__neonfp16fmlal_u16_acc4(
    size_t batch, const void* input_ptr, void* output_ptr,
    const void* restrict params_ptr) {
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  float32x4_t vacc0 = vmovq_n_f32(0.0f);
  float32x4_t vacc1 = vmovq_n_f32(0.0f);
  float32x4_t vacc2 = vmovq_n_f32(0.0f);
  float32x4_t vacc3 = vmovq_n_f32(0.0f);
  for (; batch >= 16 * sizeof(uint16_t); batch -= 16 * sizeof(uint16_t)) {
    const float16x8_t vh01 = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;
    const float16x8_t vh23 = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;

    vacc0 = vfmlalq_low_f16(vacc0, vh01, vh01);
    vacc1 = vfmlalq_high_f16(vacc1, vh01, vh01);
    vacc2 = vfmlalq_low_f16(vacc2, vh23, vh23);
    vacc3 = vfmlalq_high_f16(vacc3, vh23, vh23);
  }
  if (batch >= 8 * sizeof(uint16_t)) {
    const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;
    batch -= 8 * sizeof(uint16_t);
    vacc0 = vfmlalq_low_f16(vacc0, vh, vh);
    vacc1 = vfmlalq_high_f16(vacc1, vh, vh);
  }
  vacc0 = vaddq_f32(vacc0, vacc2);
  vacc1 = vaddq_f32(vacc1, vacc3);
  vacc0 = vaddq_f32(vacc0, vacc1);
  const float32x2_t vscale = vdup_n_f32(params->scalar.scale);
  if XNN_UNLIKELY(batch & (4 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u16(vld1_u16((const void*) i));
    i += 4;
    const float16x8_t vhq = vcombine_f16(vh, vh);
    vacc0 = vfmlalq_low_f16(vacc0, vhq, vhq);
  }
  float32x2_t vacc = vadd_f32(vget_low_f32(vacc0), vget_high_f32(vacc0));
  if XNN_UNLIKELY(batch & (2 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u32(vld1_dup_u32((const void*) i));
    i += 2;
    vacc = vfmlal_low_f16(vacc, vh, vh);
  }
  vacc = vpadd_f32(vacc, vacc);
  if XNN_UNLIKELY(batch & (1 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u16(vld1_dup_u16(i));
    vacc = vfmlal_low_f16(vacc, vh, vh);
  }
  vacc = vmul_f32(vacc, vscale);

  float vout = vget_lane_f32(vacc, 0);
  *output += vout;
}

void xnn_f16_f32acc_rsum2_ukernel__neonfp16fmlal_u32_acc8(
    size_t batch, const void* input_ptr, void* output_ptr,
    const void* restrict params_ptr) {
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(batch != 0);
  assert(batch % sizeof(uint16_t) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const uint16_t* i = (const uint16_t*) input;
  float32x4_t vacc0 = vmovq_n_f32(0.0f);
  float32x4_t vacc1 = vmovq_n_f32(0.0f);
  float32x4_t vacc2 = vmovq_n_f32(0.0f);
  float32x4_t vacc3 = vmovq_n_f32(0.0f);
  float32x4_t vacc4 = vmovq_n_f32(0.0f);
  float32x4_t vacc5 = vmovq_n_f32(0.0f);
  float32x4_t vacc6 = vmovq_n_f32(0.0f);
  float32x4_t vacc7 = vmovq_n_f32(0.0f);
  for (; batch >= 32 * sizeof(uint16_t); batch -= 32 * sizeof(uint16_t)) {
    const float16x8_t vh01 = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;
    const float16x8_t vh23 = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;
    const float16x8_t vh45 = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;
    const float16x8_t vh67 = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;

    vacc0 = vfmlalq_low_f16(vacc0, vh01, vh01);
    vacc1 = vfmlalq_high_f16(vacc1, vh01, vh01);
    vacc2 = vfmlalq_low_f16(vacc2, vh23, vh23);
    vacc3 = vfmlalq_high_f16(vacc3, vh23, vh23);
    vacc4 = vfmlalq_low_f16(vacc4, vh45, vh45);
    vacc5 = vfmlalq_high_f16(vacc5, vh45, vh45);
    vacc6 = vfmlalq_low_f16(vacc6, vh67, vh67);
    vacc7 = vfmlalq_high_f16(vacc7, vh67, vh67);
  }
  if (batch >= 8 * sizeof(uint16_t)) {
    const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;
    batch -= 8 * sizeof(uint16_t);
    vacc0 = vfmlalq_low_f16(vacc0, vh, vh);
    vacc1 = vfmlalq_high_f16(vacc1, vh, vh);
  }
  if (batch >= 8 * sizeof(uint16_t)) {
    const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;
    batch -= 8 * sizeof(uint16_t);
    vacc2 = vfmlalq_low_f16(vacc2, vh, vh);
    vacc3 = vfmlalq_high_f16(vacc3, vh, vh);
  }
  if (batch >= 8 * sizeof(uint16_t)) {
    const float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(i));
    i += 8;
    batch -= 8 * sizeof(uint16_t);
    vacc4 = vfmlalq_low_f16(vacc4, vh, vh);
    vacc5 = vfmlalq_high_f16(vacc5, vh, vh);
  }
  vacc0 = vaddq_f32(vacc0, vacc4);
  vacc1 = vaddq_f32(vacc1, vacc5);
  vacc2 = vaddq_f32(vacc2, vacc6);
  vacc3 = vaddq_f32(vacc3, vacc7);
  vacc0 = vaddq_f32(vacc0, vacc2);
  vacc1 = vaddq_f32(vacc1, vacc3);
  vacc0 = vaddq_f32(vacc0, vacc1);
  const float32x2_t vscale = vdup_n_f32(params->scalar.scale);
  if XNN_UNLIKELY(batch & (4 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u16(vld1_u16((const void*) i));
    i += 4;
    const float16x8_t vhq = vcombine_f16(vh, vh);
    vacc0 = vfmlalq_low_f16(vacc0, vhq, vhq);
  }
  float32x2_t vacc = vadd_f32(vget_low_f32(vacc0), vget_high_f32(vacc0));
  if XNN_UNLIKELY(batch & (2 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u32(vld1_dup_u32((const void*) i));
    i += 2;
    vacc = vfmlal_low_f16(vacc, vh, vh);
  }
  vacc = vpadd_f32(vacc, vacc);
  if XNN_UNLIKELY(batch & (1 * sizeof(uint16_t))) {
    const float16x4_t vh = vreinterpret_f16_u16(vld1_dup_u16(i));
    vacc = vfmlal_low_f16(vacc, vh, vh);
  }
  vacc = vmul_f32(vacc, vscale);

  float vout = vget_lane_f32(vacc, 0);
  *output += vout;
}
