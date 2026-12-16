// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-vbinary/neon.c.in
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
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/vbinary.h"

static inline void load_bf16x8_as_f32(
    const uint16_t* input, float32x4_t* lo, float32x4_t* hi) {
  const uint16x8_t vbf = vld1q_u16(input);
#if XNN_ARCH_ARM64
  const uint16x8_t vzero = vdupq_n_u16(0);
  *lo = vreinterpretq_f32_u16(vzip1q_u16(vzero, vbf));
  *hi = vreinterpretq_f32_u16(vzip2q_u16(vzero, vbf));
#else
  *lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vbf), 16));
  *hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vbf), 16));
#endif
}

static inline uint16x8_t convert_f32x8_to_bf16(float32x4_t lo, float32x4_t hi) {
  const uint32x4_t vbias = vdupq_n_u32(UINT32_C(0x00007FFF));
  const uint32x4_t vone = vdupq_n_u32(UINT32_C(1));

  const uint32x4_t vi_lo = vreinterpretq_u32_f32(lo);
  const uint32x4_t vi_hi = vreinterpretq_u32_f32(hi);
  const uint32x4_t vlsb_lo = vandq_u32(vshrq_n_u32(vi_lo, 16), vone);
  const uint32x4_t vlsb_hi = vandq_u32(vshrq_n_u32(vi_hi, 16), vone);
  const uint16x4_t vbf_lo = vaddhn_u32(vi_lo, vaddq_u32(vlsb_lo, vbias));
  #if XNN_ARCH_ARM64
    return vaddhn_high_u32(vbf_lo, vi_hi, vaddq_u32(vlsb_hi, vbias));
  #else
    return vcombine_u16(vbf_lo, vaddhn_u32(vi_hi, vaddq_u32(vlsb_hi, vbias)));
  #endif
}

void xnn_bf16_vprelu_ukernel__neon_u16(
    size_t batch,
    const void* input_a_ptr,
    const void* input_b_ptr,
    void* output_ptr,
    const void* restrict params) XNN_OOB_READS
{
  const xnn_bfloat16* input_a = (const xnn_bfloat16*) input_a_ptr;
  const xnn_bfloat16* input_b = (const xnn_bfloat16*) input_b_ptr;
  xnn_bfloat16* output = (xnn_bfloat16*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input_a != NULL);
  assert(input_b != NULL);
  assert(output != NULL);

  const uint16_t* a = (const uint16_t*) input_a;
  const uint16_t* b = (const uint16_t*) input_b;
  uint16_t* o = (uint16_t*) output;
  for (; batch >= 16 * sizeof(xnn_bfloat16);
       batch -= 16 * sizeof(xnn_bfloat16)) {
    float32x4_t va0, va1;
    load_bf16x8_as_f32(a + 0, &va0, &va1);
    float32x4_t vb0, vb1;
    load_bf16x8_as_f32(b + 0, &vb0, &vb1);
    float32x4_t va2, va3;
    load_bf16x8_as_f32(a + 8, &va2, &va3);
    float32x4_t vb2, vb3;
    load_bf16x8_as_f32(b + 8, &vb2, &vb3);
    a += 16;
    b += 16;

    float32x4_t vy0 = vmulq_f32(va0, vb0);
    float32x4_t vy1 = vmulq_f32(va1, vb1);
    float32x4_t vy2 = vmulq_f32(va2, vb2);
    float32x4_t vy3 = vmulq_f32(va3, vb3);
    vy0 = vbslq_f32(vcltq_s32(vreinterpretq_s32_f32(va0), vmovq_n_s32(0)), vy0, va0);
    vy1 = vbslq_f32(vcltq_s32(vreinterpretq_s32_f32(va1), vmovq_n_s32(0)), vy1, va1);
    vy2 = vbslq_f32(vcltq_s32(vreinterpretq_s32_f32(va2), vmovq_n_s32(0)), vy2, va2);
    vy3 = vbslq_f32(vcltq_s32(vreinterpretq_s32_f32(va3), vmovq_n_s32(0)), vy3, va3);

    vst1q_u16(o + 0, convert_f32x8_to_bf16(vy0, vy1));
    vst1q_u16(o + 8, convert_f32x8_to_bf16(vy2, vy3));
    o += 16;
  }
  for (; batch >= 8 * sizeof(xnn_bfloat16); batch -= 8 * sizeof(xnn_bfloat16)) {
    float32x4_t va0, va1;
    load_bf16x8_as_f32(a, &va0, &va1);
    a += 8;
    float32x4_t vb0, vb1;
    load_bf16x8_as_f32(b, &vb0, &vb1);
    b += 8;

    float32x4_t vy0 = vmulq_f32(va0, vb0);
    float32x4_t vy1 = vmulq_f32(va1, vb1);
    vy0 = vbslq_f32(vcltq_s32(vreinterpretq_s32_f32(va0), vmovq_n_s32(0)), vy0, va0);
    vy1 = vbslq_f32(vcltq_s32(vreinterpretq_s32_f32(va1), vmovq_n_s32(0)), vy1, va1);

    vst1q_u16(o, convert_f32x8_to_bf16(vy0, vy1));
    o += 8;
  }
  if XNN_UNLIKELY(batch != 0) {
    float32x4_t va0, va1;
    load_bf16x8_as_f32(a, &va0, &va1);
    float32x4_t vb0, vb1;
    load_bf16x8_as_f32(b, &vb0, &vb1);

    float32x4_t vy0 = vmulq_f32(va0, vb0);
    float32x4_t vy1 = vmulq_f32(va1, vb1);
    vy0 = vbslq_f32(vcltq_s32(vreinterpretq_s32_f32(va0), vmovq_n_s32(0)), vy0, va0);
    vy1 = vbslq_f32(vcltq_s32(vreinterpretq_s32_f32(va1), vmovq_n_s32(0)), vy1, va1);

    const uint16x8_t vy = convert_f32x8_to_bf16(vy0, vy1);
    uint16x4_t vy_lo = vget_low_u16(vy);
    if (batch & (4 * sizeof(xnn_bfloat16))) {
      vst1_u16(o, vy_lo); o += 4;
      vy_lo = vget_high_u16(vy);
    }
    if (batch & (2 * sizeof(xnn_bfloat16))) {
      vst1_lane_u32((void*) o, vreinterpret_u32_u16(vy_lo), 0); o += 2;
      vy_lo = vext_u16(vy_lo, vy_lo, 2);
    }
    if (batch & (1 * sizeof(xnn_bfloat16))) {
      vst1_lane_u16(o, vy_lo, 0);
    }
  }
}
