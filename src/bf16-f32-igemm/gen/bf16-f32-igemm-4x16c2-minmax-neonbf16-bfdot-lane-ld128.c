// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32-igemm/c2-neonbf16-bfdot-lane-ld128.c.in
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
#include "src/xnnpack/igemm.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/unaligned.h"


// Packed weights layout, per block of 16 output channels:
//   float bias[16];
//   for each kernel element, for each pair of input channels:
//     uint16_t kernel[16][2];  // bf16
//
// Each pair of input channels is multiplied with the pairs of weights using
// BFDOT.
void xnn_bf16_f32_igemm_minmax_ukernel_4x16c2__neonbf16_bfdot_lane_ld128(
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
    const void* restrict params_ptr)
{
  const xnn_bfloat16** a = (const xnn_bfloat16**) a_ptr;
  float* c = (float*) c_ptr;
  const xnn_bfloat16* zero = (const xnn_bfloat16*) zero_ptr;
  const struct xnn_f32_minmax_params* params = (const struct xnn_f32_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 4);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(xnn_bfloat16) == 0);
  assert(ks != 0);
  assert(ks % (4 * sizeof(void*)) == 0);
  assert(a_offset % sizeof(xnn_bfloat16) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

  float* c0 = c;
  float* c1 = (float*) ((uintptr_t) c0 + cm_stride);
  if XNN_UNPREDICTABLE(mr < 2) {
    c1 = c0;
  }
  float* c2 = (float*) ((uintptr_t) c1 + cm_stride);
  if XNN_UNPREDICTABLE(mr <= 2) {
    c2 = c1;
  }
  float* c3 = (float*) ((uintptr_t) c2 + cm_stride);
  if XNN_UNPREDICTABLE(mr != 4) {
    c3 = c2;
  }

  const float32x4_t vmin = vdupq_n_f32(params->scalar.min);
  const float32x4_t vmax = vdupq_n_f32(params->scalar.max);
  do {
    float32x4_t vacc0x0 = vld1q_f32((const float*) w + 0);
    float32x4_t vacc0x1 = vld1q_f32((const float*) w + 4);
    float32x4_t vacc0x2 = vld1q_f32((const float*) w + 8);
    float32x4_t vacc0x3 = vld1q_f32((const float*) w + 12);
    float32x4_t vacc1x0 = vacc0x0;
    float32x4_t vacc1x1 = vacc0x1;
    float32x4_t vacc1x2 = vacc0x2;
    float32x4_t vacc1x3 = vacc0x3;
    float32x4_t vacc2x0 = vacc0x0;
    float32x4_t vacc2x1 = vacc0x1;
    float32x4_t vacc2x2 = vacc0x2;
    float32x4_t vacc2x3 = vacc0x3;
    float32x4_t vacc3x0 = vacc0x0;
    float32x4_t vacc3x1 = vacc0x1;
    float32x4_t vacc3x2 = vacc0x2;
    float32x4_t vacc3x3 = vacc0x3;
    const uint16_t* wk = (const uint16_t*) ((const float*) w + 16);

    size_t p = ks;
    do {
      const uint16_t* restrict a0 = (const uint16_t*) a[0];
      assert(a0 != NULL);
      if XNN_UNPREDICTABLE(a0 != (const uint16_t*) zero) {
        a0 = (const uint16_t*) ((uintptr_t) a0 + a_offset);
      }
      const uint16_t* restrict a1 = (const uint16_t*) a[1];
      assert(a1 != NULL);
      if XNN_UNPREDICTABLE(a1 != (const uint16_t*) zero) {
        a1 = (const uint16_t*) ((uintptr_t) a1 + a_offset);
      }
      const uint16_t* restrict a2 = (const uint16_t*) a[2];
      assert(a2 != NULL);
      if XNN_UNPREDICTABLE(a2 != (const uint16_t*) zero) {
        a2 = (const uint16_t*) ((uintptr_t) a2 + a_offset);
      }
      const uint16_t* restrict a3 = (const uint16_t*) a[3];
      assert(a3 != NULL);
      if XNN_UNPREDICTABLE(a3 != (const uint16_t*) zero) {
        a3 = (const uint16_t*) ((uintptr_t) a3 + a_offset);
      }
      a += 4;

      size_t k = kc;
      for (; k >= 8 * sizeof(xnn_bfloat16); k -= 8 * sizeof(xnn_bfloat16)) {
        const bfloat16x8_t va0 = vreinterpretq_bf16_u16(vld1q_u16(a0));
        a0 += 8;
        const bfloat16x8_t va1 = vreinterpretq_bf16_u16(vld1q_u16(a1));
        a1 += 8;
        const bfloat16x8_t va2 = vreinterpretq_bf16_u16(vld1q_u16(a2));
        a2 += 8;
        const bfloat16x8_t va3 = vreinterpretq_bf16_u16(vld1q_u16(a3));
        a3 += 8;

        const bfloat16x8_t vb0c0 = vreinterpretq_bf16_u16(vld1q_u16(wk + 0));
        const bfloat16x8_t vb1c0 = vreinterpretq_bf16_u16(vld1q_u16(wk + 8));
        const bfloat16x8_t vb2c0 = vreinterpretq_bf16_u16(vld1q_u16(wk + 16));
        const bfloat16x8_t vb3c0 = vreinterpretq_bf16_u16(vld1q_u16(wk + 24));
        vacc0x0 = vbfdotq_laneq_f32(vacc0x0, vb0c0, va0, 0);
        vacc0x1 = vbfdotq_laneq_f32(vacc0x1, vb1c0, va0, 0);
        vacc0x2 = vbfdotq_laneq_f32(vacc0x2, vb2c0, va0, 0);
        vacc0x3 = vbfdotq_laneq_f32(vacc0x3, vb3c0, va0, 0);
        vacc1x0 = vbfdotq_laneq_f32(vacc1x0, vb0c0, va1, 0);
        vacc1x1 = vbfdotq_laneq_f32(vacc1x1, vb1c0, va1, 0);
        vacc1x2 = vbfdotq_laneq_f32(vacc1x2, vb2c0, va1, 0);
        vacc1x3 = vbfdotq_laneq_f32(vacc1x3, vb3c0, va1, 0);
        vacc2x0 = vbfdotq_laneq_f32(vacc2x0, vb0c0, va2, 0);
        vacc2x1 = vbfdotq_laneq_f32(vacc2x1, vb1c0, va2, 0);
        vacc2x2 = vbfdotq_laneq_f32(vacc2x2, vb2c0, va2, 0);
        vacc2x3 = vbfdotq_laneq_f32(vacc2x3, vb3c0, va2, 0);
        vacc3x0 = vbfdotq_laneq_f32(vacc3x0, vb0c0, va3, 0);
        vacc3x1 = vbfdotq_laneq_f32(vacc3x1, vb1c0, va3, 0);
        vacc3x2 = vbfdotq_laneq_f32(vacc3x2, vb2c0, va3, 0);
        vacc3x3 = vbfdotq_laneq_f32(vacc3x3, vb3c0, va3, 0);
        const bfloat16x8_t vb0c1 = vreinterpretq_bf16_u16(vld1q_u16(wk + 32));
        const bfloat16x8_t vb1c1 = vreinterpretq_bf16_u16(vld1q_u16(wk + 40));
        const bfloat16x8_t vb2c1 = vreinterpretq_bf16_u16(vld1q_u16(wk + 48));
        const bfloat16x8_t vb3c1 = vreinterpretq_bf16_u16(vld1q_u16(wk + 56));
        vacc0x0 = vbfdotq_laneq_f32(vacc0x0, vb0c1, va0, 1);
        vacc0x1 = vbfdotq_laneq_f32(vacc0x1, vb1c1, va0, 1);
        vacc0x2 = vbfdotq_laneq_f32(vacc0x2, vb2c1, va0, 1);
        vacc0x3 = vbfdotq_laneq_f32(vacc0x3, vb3c1, va0, 1);
        vacc1x0 = vbfdotq_laneq_f32(vacc1x0, vb0c1, va1, 1);
        vacc1x1 = vbfdotq_laneq_f32(vacc1x1, vb1c1, va1, 1);
        vacc1x2 = vbfdotq_laneq_f32(vacc1x2, vb2c1, va1, 1);
        vacc1x3 = vbfdotq_laneq_f32(vacc1x3, vb3c1, va1, 1);
        vacc2x0 = vbfdotq_laneq_f32(vacc2x0, vb0c1, va2, 1);
        vacc2x1 = vbfdotq_laneq_f32(vacc2x1, vb1c1, va2, 1);
        vacc2x2 = vbfdotq_laneq_f32(vacc2x2, vb2c1, va2, 1);
        vacc2x3 = vbfdotq_laneq_f32(vacc2x3, vb3c1, va2, 1);
        vacc3x0 = vbfdotq_laneq_f32(vacc3x0, vb0c1, va3, 1);
        vacc3x1 = vbfdotq_laneq_f32(vacc3x1, vb1c1, va3, 1);
        vacc3x2 = vbfdotq_laneq_f32(vacc3x2, vb2c1, va3, 1);
        vacc3x3 = vbfdotq_laneq_f32(vacc3x3, vb3c1, va3, 1);
        const bfloat16x8_t vb0c2 = vreinterpretq_bf16_u16(vld1q_u16(wk + 64));
        const bfloat16x8_t vb1c2 = vreinterpretq_bf16_u16(vld1q_u16(wk + 72));
        const bfloat16x8_t vb2c2 = vreinterpretq_bf16_u16(vld1q_u16(wk + 80));
        const bfloat16x8_t vb3c2 = vreinterpretq_bf16_u16(vld1q_u16(wk + 88));
        vacc0x0 = vbfdotq_laneq_f32(vacc0x0, vb0c2, va0, 2);
        vacc0x1 = vbfdotq_laneq_f32(vacc0x1, vb1c2, va0, 2);
        vacc0x2 = vbfdotq_laneq_f32(vacc0x2, vb2c2, va0, 2);
        vacc0x3 = vbfdotq_laneq_f32(vacc0x3, vb3c2, va0, 2);
        vacc1x0 = vbfdotq_laneq_f32(vacc1x0, vb0c2, va1, 2);
        vacc1x1 = vbfdotq_laneq_f32(vacc1x1, vb1c2, va1, 2);
        vacc1x2 = vbfdotq_laneq_f32(vacc1x2, vb2c2, va1, 2);
        vacc1x3 = vbfdotq_laneq_f32(vacc1x3, vb3c2, va1, 2);
        vacc2x0 = vbfdotq_laneq_f32(vacc2x0, vb0c2, va2, 2);
        vacc2x1 = vbfdotq_laneq_f32(vacc2x1, vb1c2, va2, 2);
        vacc2x2 = vbfdotq_laneq_f32(vacc2x2, vb2c2, va2, 2);
        vacc2x3 = vbfdotq_laneq_f32(vacc2x3, vb3c2, va2, 2);
        vacc3x0 = vbfdotq_laneq_f32(vacc3x0, vb0c2, va3, 2);
        vacc3x1 = vbfdotq_laneq_f32(vacc3x1, vb1c2, va3, 2);
        vacc3x2 = vbfdotq_laneq_f32(vacc3x2, vb2c2, va3, 2);
        vacc3x3 = vbfdotq_laneq_f32(vacc3x3, vb3c2, va3, 2);
        const bfloat16x8_t vb0c3 = vreinterpretq_bf16_u16(vld1q_u16(wk + 96));
        const bfloat16x8_t vb1c3 = vreinterpretq_bf16_u16(vld1q_u16(wk + 104));
        const bfloat16x8_t vb2c3 = vreinterpretq_bf16_u16(vld1q_u16(wk + 112));
        const bfloat16x8_t vb3c3 = vreinterpretq_bf16_u16(vld1q_u16(wk + 120));
        vacc0x0 = vbfdotq_laneq_f32(vacc0x0, vb0c3, va0, 3);
        vacc0x1 = vbfdotq_laneq_f32(vacc0x1, vb1c3, va0, 3);
        vacc0x2 = vbfdotq_laneq_f32(vacc0x2, vb2c3, va0, 3);
        vacc0x3 = vbfdotq_laneq_f32(vacc0x3, vb3c3, va0, 3);
        vacc1x0 = vbfdotq_laneq_f32(vacc1x0, vb0c3, va1, 3);
        vacc1x1 = vbfdotq_laneq_f32(vacc1x1, vb1c3, va1, 3);
        vacc1x2 = vbfdotq_laneq_f32(vacc1x2, vb2c3, va1, 3);
        vacc1x3 = vbfdotq_laneq_f32(vacc1x3, vb3c3, va1, 3);
        vacc2x0 = vbfdotq_laneq_f32(vacc2x0, vb0c3, va2, 3);
        vacc2x1 = vbfdotq_laneq_f32(vacc2x1, vb1c3, va2, 3);
        vacc2x2 = vbfdotq_laneq_f32(vacc2x2, vb2c3, va2, 3);
        vacc2x3 = vbfdotq_laneq_f32(vacc2x3, vb3c3, va2, 3);
        vacc3x0 = vbfdotq_laneq_f32(vacc3x0, vb0c3, va3, 3);
        vacc3x1 = vbfdotq_laneq_f32(vacc3x1, vb1c3, va3, 3);
        vacc3x2 = vbfdotq_laneq_f32(vacc3x2, vb2c3, va3, 3);
        vacc3x3 = vbfdotq_laneq_f32(vacc3x3, vb3c3, va3, 3);
        wk += 128;
      }
      // Remaining pairs of input channels. When the number of input channels
      // is odd, only the last one is loaded, so bytes past the end of the row
      // can't leak into the result through the zero-padded weights.
      while (k != 0) {
        uint32_t va0_pair;
        uint32_t va1_pair;
        uint32_t va2_pair;
        uint32_t va3_pair;
        if XNN_LIKELY(k >= 2 * sizeof(xnn_bfloat16)) {
          va0_pair = unaligned_load_u32(a0);
          a0 += 2;
          va1_pair = unaligned_load_u32(a1);
          a1 += 2;
          va2_pair = unaligned_load_u32(a2);
          a2 += 2;
          va3_pair = unaligned_load_u32(a3);
          a3 += 2;
          k -= 2 * sizeof(xnn_bfloat16);
        } else {
          va0_pair = (uint32_t) *a0;
          va1_pair = (uint32_t) *a1;
          va2_pair = (uint32_t) *a2;
          va3_pair = (uint32_t) *a3;
          k = 0;
        }
        const bfloat16x8_t va0 = vreinterpretq_bf16_u32(vdupq_n_u32(va0_pair));
        const bfloat16x8_t va1 = vreinterpretq_bf16_u32(vdupq_n_u32(va1_pair));
        const bfloat16x8_t va2 = vreinterpretq_bf16_u32(vdupq_n_u32(va2_pair));
        const bfloat16x8_t va3 = vreinterpretq_bf16_u32(vdupq_n_u32(va3_pair));

        const bfloat16x8_t vb0 = vreinterpretq_bf16_u16(vld1q_u16(wk + 0));
        const bfloat16x8_t vb1 = vreinterpretq_bf16_u16(vld1q_u16(wk + 8));
        const bfloat16x8_t vb2 = vreinterpretq_bf16_u16(vld1q_u16(wk + 16));
        const bfloat16x8_t vb3 = vreinterpretq_bf16_u16(vld1q_u16(wk + 24));
        wk += 32;

        vacc0x0 = vbfdotq_f32(vacc0x0, vb0, va0);
        vacc0x1 = vbfdotq_f32(vacc0x1, vb1, va0);
        vacc0x2 = vbfdotq_f32(vacc0x2, vb2, va0);
        vacc0x3 = vbfdotq_f32(vacc0x3, vb3, va0);
        vacc1x0 = vbfdotq_f32(vacc1x0, vb0, va1);
        vacc1x1 = vbfdotq_f32(vacc1x1, vb1, va1);
        vacc1x2 = vbfdotq_f32(vacc1x2, vb2, va1);
        vacc1x3 = vbfdotq_f32(vacc1x3, vb3, va1);
        vacc2x0 = vbfdotq_f32(vacc2x0, vb0, va2);
        vacc2x1 = vbfdotq_f32(vacc2x1, vb1, va2);
        vacc2x2 = vbfdotq_f32(vacc2x2, vb2, va2);
        vacc2x3 = vbfdotq_f32(vacc2x3, vb3, va2);
        vacc3x0 = vbfdotq_f32(vacc3x0, vb0, va3);
        vacc3x1 = vbfdotq_f32(vacc3x1, vb1, va3);
        vacc3x2 = vbfdotq_f32(vacc3x2, vb2, va3);
        vacc3x3 = vbfdotq_f32(vacc3x3, vb3, va3);
      }
      p -= 4 * sizeof(void*);
    } while (p != 0);
    w = (const void*) wk;

    vacc0x0 = vmaxq_f32(vacc0x0, vmin);
    vacc0x1 = vmaxq_f32(vacc0x1, vmin);
    vacc0x2 = vmaxq_f32(vacc0x2, vmin);
    vacc0x3 = vmaxq_f32(vacc0x3, vmin);
    vacc1x0 = vmaxq_f32(vacc1x0, vmin);
    vacc1x1 = vmaxq_f32(vacc1x1, vmin);
    vacc1x2 = vmaxq_f32(vacc1x2, vmin);
    vacc1x3 = vmaxq_f32(vacc1x3, vmin);
    vacc2x0 = vmaxq_f32(vacc2x0, vmin);
    vacc2x1 = vmaxq_f32(vacc2x1, vmin);
    vacc2x2 = vmaxq_f32(vacc2x2, vmin);
    vacc2x3 = vmaxq_f32(vacc2x3, vmin);
    vacc3x0 = vmaxq_f32(vacc3x0, vmin);
    vacc3x1 = vmaxq_f32(vacc3x1, vmin);
    vacc3x2 = vmaxq_f32(vacc3x2, vmin);
    vacc3x3 = vmaxq_f32(vacc3x3, vmin);
    vacc0x0 = vminq_f32(vacc0x0, vmax);
    vacc0x1 = vminq_f32(vacc0x1, vmax);
    vacc0x2 = vminq_f32(vacc0x2, vmax);
    vacc0x3 = vminq_f32(vacc0x3, vmax);
    vacc1x0 = vminq_f32(vacc1x0, vmax);
    vacc1x1 = vminq_f32(vacc1x1, vmax);
    vacc1x2 = vminq_f32(vacc1x2, vmax);
    vacc1x3 = vminq_f32(vacc1x3, vmax);
    vacc2x0 = vminq_f32(vacc2x0, vmax);
    vacc2x1 = vminq_f32(vacc2x1, vmax);
    vacc2x2 = vminq_f32(vacc2x2, vmax);
    vacc2x3 = vminq_f32(vacc2x3, vmax);
    vacc3x0 = vminq_f32(vacc3x0, vmax);
    vacc3x1 = vminq_f32(vacc3x1, vmax);
    vacc3x2 = vminq_f32(vacc3x2, vmax);
    vacc3x3 = vminq_f32(vacc3x3, vmax);

    if XNN_LIKELY(nc >= 16) {
      vst1q_f32(c3 + 0, vacc3x0);
      vst1q_f32(c3 + 4, vacc3x1);
      vst1q_f32(c3 + 8, vacc3x2);
      vst1q_f32(c3 + 12, vacc3x3);
      c3 = (float*) ((uintptr_t) c3 + cn_stride);
      vst1q_f32(c2 + 0, vacc2x0);
      vst1q_f32(c2 + 4, vacc2x1);
      vst1q_f32(c2 + 8, vacc2x2);
      vst1q_f32(c2 + 12, vacc2x3);
      c2 = (float*) ((uintptr_t) c2 + cn_stride);
      vst1q_f32(c1 + 0, vacc1x0);
      vst1q_f32(c1 + 4, vacc1x1);
      vst1q_f32(c1 + 8, vacc1x2);
      vst1q_f32(c1 + 12, vacc1x3);
      c1 = (float*) ((uintptr_t) c1 + cn_stride);
      vst1q_f32(c0 + 0, vacc0x0);
      vst1q_f32(c0 + 4, vacc0x1);
      vst1q_f32(c0 + 8, vacc0x2);
      vst1q_f32(c0 + 12, vacc0x3);
      c0 = (float*) ((uintptr_t) c0 + cn_stride);

      a = (const xnn_bfloat16**restrict) ((uintptr_t) a - ks);
      nc -= 16;
    } else {
      if (nc & 8) {
        vst1q_f32(c3, vacc3x0);
        vst1q_f32(c3 + 4, vacc3x1);
        vacc3x0 = vacc3x2;
        vacc3x1 = vacc3x3;
        c3 += 8;
        vst1q_f32(c2, vacc2x0);
        vst1q_f32(c2 + 4, vacc2x1);
        vacc2x0 = vacc2x2;
        vacc2x1 = vacc2x3;
        c2 += 8;
        vst1q_f32(c1, vacc1x0);
        vst1q_f32(c1 + 4, vacc1x1);
        vacc1x0 = vacc1x2;
        vacc1x1 = vacc1x3;
        c1 += 8;
        vst1q_f32(c0, vacc0x0);
        vst1q_f32(c0 + 4, vacc0x1);
        vacc0x0 = vacc0x2;
        vacc0x1 = vacc0x3;
        c0 += 8;
      }
      if (nc & 4) {
        vst1q_f32(c3, vacc3x0);
        vacc3x0 = vacc3x1;
        c3 += 4;
        vst1q_f32(c2, vacc2x0);
        vacc2x0 = vacc2x1;
        c2 += 4;
        vst1q_f32(c1, vacc1x0);
        vacc1x0 = vacc1x1;
        c1 += 4;
        vst1q_f32(c0, vacc0x0);
        vacc0x0 = vacc0x1;
        c0 += 4;
      }
      float32x2_t vacc3_lo = vget_low_f32(vacc3x0);
      float32x2_t vacc2_lo = vget_low_f32(vacc2x0);
      float32x2_t vacc1_lo = vget_low_f32(vacc1x0);
      float32x2_t vacc0_lo = vget_low_f32(vacc0x0);
      if (nc & 2) {
        vst1_f32(c3, vacc3_lo);
        vacc3_lo = vget_high_f32(vacc3x0);
        c3 += 2;
        vst1_f32(c2, vacc2_lo);
        vacc2_lo = vget_high_f32(vacc2x0);
        c2 += 2;
        vst1_f32(c1, vacc1_lo);
        vacc1_lo = vget_high_f32(vacc1x0);
        c1 += 2;
        vst1_f32(c0, vacc0_lo);
        vacc0_lo = vget_high_f32(vacc0x0);
        c0 += 2;
      }
      if (nc & 1) {
        vst1_lane_f32(c3, vacc3_lo, 0);
        vst1_lane_f32(c2, vacc2_lo, 0);
        vst1_lane_f32(c1, vacc1_lo, 0);
        vst1_lane_f32(c0, vacc0_lo, 0);
      }
      nc = 0;
    }
  } while (nc != 0);
}
