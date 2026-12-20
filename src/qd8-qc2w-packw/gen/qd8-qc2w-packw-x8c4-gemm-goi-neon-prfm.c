// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/x8-packw/c4-neon-qc2w.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// 2 bit (qc2w) weight packing for KR=4.  Each 4 byte KR block of 16 crumbs per
// row is transposed into 4 planes where byte j holds crumbs j, j+4, j+8, j+12:
//   out[j] = s[j] | s[j+4] << 2 | s[j+8] << 4 | s[j+12] << 6
//
// The main loop processes 4 rows x 4 KR blocks (64 bytes) at a time:
// 1. Deinterleave the 4 byte planes across 4 rows with vuzpq_u8.
// 2. Transpose 4x4 crumbs via 4-bit vsli/vsri and 2-bit vbsl.
// 3. Fuse byte re-interleave and 4x4 KR-block transpose with vtrnq_u8/vtrnq_u16.
// 4. Sum crumbs per row (32 bit lane) with vcntq_u8.

#include <arm_neon.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/packw.h"
#include "src/xnnpack/prefetch.h"
#include "src/xnnpack/unaligned.h"

// QD8 stores unsigned crumbs (raw ^ 2).  Crumbs beyond KC rounded up to 4
// are padded with raw 2 (unsigned 0).  Crumbs between KC and KC rounded up
// to 4 are raw 0 (unsigned 2).

// Load 'n' bytes from 'address' into a uint32_t, padding the remaining bytes
// with 'pad_value'.  If 'rem' is non-zero, one more byte is loaded, keeping
// only its low 'rem' crumbs and clearing its upper crumbs to 0.
XNN_INLINE static uint32_t safe_load_u32(const void* address, size_t n, size_t rem, uint8_t pad_value) {
  uint32_t value = (uint32_t) pad_value * 0x01010101U;
  assert(n + (rem != 0) <= sizeof(uint32_t));
  const uint8_t* bytes = (const uint8_t*) address;
  for (size_t i = 0; i < n; ++i) {
    ((uint8_t*) &value)[i] = bytes[i];
  }
  if (rem != 0) {
    ((uint8_t*) &value)[n] = (uint8_t) (bytes[n] & ((1u << (rem * 2)) - 1));
  }
  return value;
}

XNN_INLINE static uint32x4_t load4_u32(
    const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3) {
  uint32x4_t v = vdupq_n_u32(unaligned_load_u32(w0));
  v = vsetq_lane_u32(unaligned_load_u32(w1), v, 1);
  v = vsetq_lane_u32(unaligned_load_u32(w2), v, 2);
  v = vsetq_lane_u32(unaligned_load_u32(w3), v, 3);
  return v;
}

XNN_INLINE static uint32x4_t safe_load4_u32(
    const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3,
    size_t n, size_t rem, uint8_t pad_value) {
  uint32x4_t v = vdupq_n_u32(safe_load_u32(w0, n, rem, pad_value));
  v = vsetq_lane_u32(safe_load_u32(w1, n, rem, pad_value), v, 1);
  v = vsetq_lane_u32(safe_load_u32(w2, n, rem, pad_value), v, 2);
  v = vsetq_lane_u32(safe_load_u32(w3, n, rem, pad_value), v, 3);
  return v;
}

// Convert 4 rows x 4 KR blocks (16 bytes per row) from packed crumbs to planar
// KR blocks.  Output val[k] holds KR block k for rows 0..3 (1 row per 32 bit
// lane).
XNN_INLINE static uint8x16x4_t xnn_packed2planar_4x4(
    uint8x16_t r0, uint8x16_t r1, uint8x16_t r2, uint8x16_t r3,
    uint8x16_t v0x33) {
  const uint8x16x2_t eo01 = vuzpq_u8(r0, r1);
  const uint8x16x2_t eo23 = vuzpq_u8(r2, r3);
  const uint8x16x2_t p02 = vuzpq_u8(eo01.val[0], eo23.val[0]);
  const uint8x16x2_t p13 = vuzpq_u8(eo01.val[1], eo23.val[1]);
  const uint8x16_t p0 = p02.val[0];
  const uint8x16_t p2 = p02.val[1];
  const uint8x16_t p1 = p13.val[0];
  const uint8x16_t p3 = p13.val[1];

  const uint8x16_t a0 = vsliq_n_u8(p0, p2, 4);
  const uint8x16_t a2 = vsriq_n_u8(p2, p0, 4);
  const uint8x16_t a1 = vsliq_n_u8(p1, p3, 4);
  const uint8x16_t a3 = vsriq_n_u8(p3, p1, 4);

  const uint8x16_t q0 = vbslq_u8(v0x33, a0, vshlq_n_u8(a1, 2));
  const uint8x16_t q1 = vbslq_u8(v0x33, vshrq_n_u8(a0, 2), a1);
  const uint8x16_t q2 = vbslq_u8(v0x33, a2, vshlq_n_u8(a3, 2));
  const uint8x16_t q3 = vbslq_u8(v0x33, vshrq_n_u8(a2, 2), a3);

  const uint8x16x2_t u01 = vtrnq_u8(q0, q1);
  const uint8x16x2_t u23 = vtrnq_u8(q2, q3);
  const uint16x8x2_t o02 = vtrnq_u16(
      vreinterpretq_u16_u8(u01.val[0]), vreinterpretq_u16_u8(u23.val[0]));
  const uint16x8x2_t o13 = vtrnq_u16(
      vreinterpretq_u16_u8(u01.val[1]), vreinterpretq_u16_u8(u23.val[1]));

  uint8x16x4_t res;
  res.val[0] = vreinterpretq_u8_u16(o02.val[0]);
  res.val[1] = vreinterpretq_u8_u16(o13.val[0]);
  res.val[2] = vreinterpretq_u8_u16(o02.val[1]);
  res.val[3] = vreinterpretq_u8_u16(o13.val[1]);
  return res;
}

// Convert 1 KR block of 4 rows (1 row per 32 bit lane) with two delta swaps.
XNN_INLINE static uint32x4_t xnn_packed2planar_u32(uint32x4_t vx) {
  const uint32x4_t vmask6 = vdupq_n_u32(0x00CC00CC);
  const uint32x4_t vmask12 = vdupq_n_u32(0x0000F0F0);
  uint32x4_t vt = vandq_u32(veorq_u32(vx, vshrq_n_u32(vx, 6)), vmask6);
  vx = veorq_u32(veorq_u32(vx, vt), vshlq_n_u32(vt, 6));
  vt = vandq_u32(veorq_u32(vx, vshrq_n_u32(vx, 12)), vmask12);
  vx = veorq_u32(veorq_u32(vx, vt), vshlq_n_u32(vt, 12));
  return vx;
}

// Per-byte sum of 16 unsigned 2 bit crumbs across 4 vectors of the same rows:
// sum(2*hi + lo) = popcnt(v) + popcnt(v & 0xAA), in [0, 48].
XNN_INLINE static uint8x16_t xnn_crumbsum_u2_4(
    uint8x16_t a, uint8x16_t b, uint8x16_t c, uint8x16_t d,
    uint8x16_t v0xAA) {
  const uint8x16_t call = vaddq_u8(
      vaddq_u8(vcntq_u8(a), vcntq_u8(b)),
      vaddq_u8(vcntq_u8(c), vcntq_u8(d)));
  const uint8x16_t hi01 = vbslq_u8(v0xAA, a, vshrq_n_u8(b, 1));
  const uint8x16_t hi23 = vbslq_u8(v0xAA, c, vshrq_n_u8(d, 1));
  return vaddq_u8(call, vaddq_u8(vcntq_u8(hi01), vcntq_u8(hi23)));
}

void xnn_qd8_qc2w_packw_gemm_goi_ukernel_x8c4__neon_prfm(
  size_t g,
  size_t nc,
  size_t kc,
  size_t nr,
  size_t kr,
  size_t sr,
  size_t n_stride,
  const void* weights_ptr,
  const void* bias_ptr,
  const void* scale,
  void* packed_weights,
  size_t extra_bytes,
  const void* params_ptr)
{
  const uint8_t* weights = (const uint8_t*) weights_ptr;
  const int32_t* bias = (const int32_t*) bias_ptr;
  const struct xnn_qd8_qc2w_packing_params* params = (const struct xnn_qd8_qc2w_packing_params*) params_ptr;
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr == 8);
  assert(kr == 4);
  assert(sr == 1);
  assert(weights != NULL);
  assert(packed_weights != NULL);
  assert(params != NULL);
  assert((n_stride & 3) == 0);

  // KR=4 2 bit with 4 planes is 4 bytes.  Measure in bytes.  Rows are byte
  // aligned, so when KC is not a multiple of 4 the last byte of each row holds
  // 1 to 3 crumbs and its upper crumbs are padding.
  const size_t k4 = (kc + 3) & ~(size_t) 3;
  const size_t kc_rem = kc & 3;
  const size_t row_stride = n_stride >> 2;
  kc >>= 2;

  uint8_t* out = (uint8_t*) packed_weights;
  const int32_t* b = (const int32_t*) bias;

  const uint8x16_t v0x33 = vdupq_n_u8(0x33);
  const uint8x16_t v0xAA = vdupq_n_u8(0xAA);
  // ksum = sum(raw ^ 2) - 2 * k4.  Crumbs beyond k4 are unsigned 0.
  const int32x4_t vksum_bias = vdupq_n_s32((int32_t) (2 * k4));
  const int32x4_t vzeropoint = vdupq_n_s32((int32_t) params->input_zero_point);

  do {
    const float* kzp = params->kernel_zero_point;
    const uint8_t* wb = weights;
    size_t n = nc;
    // NC main loop multiple of 8, then NC remainder (1..7) with w
    // pointers clamped to the last row.
    while (n != 0) {
      const size_t nb = n < 8 ? n : 8;
      const uint8_t* w0 = wb;
      const uint8_t* w1 = w0 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 1) {
        w1 = w0;
      }
      const uint8_t* w2 = w1 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 2) {
        w2 = w1;
      }
      const uint8_t* w3 = w2 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 3) {
        w3 = w2;
      }
      const uint8_t* w4 = w3 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 4) {
        w4 = w3;
      }
      const uint8_t* w5 = w4 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 5) {
        w5 = w4;
      }
      const uint8_t* w6 = w5 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 6) {
        w6 = w5;
      }
      const uint8_t* w7 = w6 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 7) {
        w7 = w6;
      }

      int32_t* packed_b = (int32_t*) out;
      float* packed_kzp = (float*) (out + 8 * sizeof(int32_t));
      if XNN_LIKELY(nb == 8) {
        if XNN_LIKELY(b != NULL) {
          vst1q_s32(packed_b + 0, vld1q_s32(b + 0));
          vst1q_s32(packed_b + 4, vld1q_s32(b + 4));
        } else {
          vst1q_s32(packed_b + 0, vdupq_n_s32(0));
          vst1q_s32(packed_b + 4, vdupq_n_s32(0));
        }
        if XNN_LIKELY(kzp != NULL) {
          vst1q_f32(packed_kzp + 0, vld1q_f32(kzp + 0));
          vst1q_f32(packed_kzp + 4, vld1q_f32(kzp + 4));
        } else {
          vst1q_f32(packed_kzp + 0, vdupq_n_f32(0.0f));
          vst1q_f32(packed_kzp + 4, vdupq_n_f32(0.0f));
        }
      } else {
        vst1q_s32(packed_b + 0, vdupq_n_s32(0));
        vst1q_s32(packed_b + 4, vdupq_n_s32(0));
        if XNN_LIKELY(b != NULL) {
          for (size_t i = 0; i < nb; ++i) {
            packed_b[i] = b[i];
          }
        }
        vst1q_f32(packed_kzp + 0, vdupq_n_f32(0.0f));
        vst1q_f32(packed_kzp + 4, vdupq_n_f32(0.0f));
        if XNN_LIKELY(kzp != NULL) {
          for (size_t i = 0; i < nb; ++i) {
            packed_kzp[i] = kzp[i];
          }
        }
      }
      if XNN_LIKELY(b != NULL) {
        b += nb;
      }
      if XNN_LIKELY(kzp != NULL) {
        kzp += nb;
      }
      out += 8 * (sizeof(int32_t) + sizeof(float));

      xnn_prefetch_to_l1(w0 + 0);
      xnn_prefetch_to_l1(w1 + 0);
      xnn_prefetch_to_l1(w2 + 0);
      xnn_prefetch_to_l1(w3 + 0);
      xnn_prefetch_to_l1(w4 + 0);
      xnn_prefetch_to_l1(w5 + 0);
      xnn_prefetch_to_l1(w6 + 0);
      xnn_prefetch_to_l1(w7 + 0);
      xnn_prefetch_to_l1(w0 + 64);
      xnn_prefetch_to_l1(w1 + 64);
      xnn_prefetch_to_l1(w2 + 64);
      xnn_prefetch_to_l1(w3 + 64);
      xnn_prefetch_to_l1(w4 + 64);
      xnn_prefetch_to_l1(w5 + 64);
      xnn_prefetch_to_l1(w6 + 64);
      xnn_prefetch_to_l1(w7 + 64);

      uint32x4_t vacc0 = vdupq_n_u32(0);
      uint32x4_t vacc4 = vdupq_n_u32(0);

      size_t k = kc;
      // KC main loop multiple of 8x32 bytes
      for (; k >= 32; k -= 32) {
        const uint8x16x4_t o0_0 = xnn_packed2planar_4x4(
            veorq_u8(vld1q_u8(w0 + 0), v0xAA),
            veorq_u8(vld1q_u8(w1 + 0), v0xAA),
            veorq_u8(vld1q_u8(w2 + 0), v0xAA),
            veorq_u8(vld1q_u8(w3 + 0), v0xAA), v0x33);
        const uint8x16_t s0_0 = xnn_crumbsum_u2_4(
            o0_0.val[0], o0_0.val[1],
            o0_0.val[2], o0_0.val[3], v0xAA);
        uint8x16_t vsum0 = s0_0;
        const uint8x16x4_t o4_0 = xnn_packed2planar_4x4(
            veorq_u8(vld1q_u8(w4 + 0), v0xAA),
            veorq_u8(vld1q_u8(w5 + 0), v0xAA),
            veorq_u8(vld1q_u8(w6 + 0), v0xAA),
            veorq_u8(vld1q_u8(w7 + 0), v0xAA), v0x33);
        vst1q_u8(out + 0, o0_0.val[0]);
        vst1q_u8(out + 16, o4_0.val[0]);
        vst1q_u8(out + 32, o0_0.val[1]);
        vst1q_u8(out + 48, o4_0.val[1]);
        vst1q_u8(out + 64, o0_0.val[2]);
        vst1q_u8(out + 80, o4_0.val[2]);
        vst1q_u8(out + 96, o0_0.val[3]);
        vst1q_u8(out + 112, o4_0.val[3]);
        const uint8x16_t s4_0 = xnn_crumbsum_u2_4(
            o4_0.val[0], o4_0.val[1],
            o4_0.val[2], o4_0.val[3], v0xAA);
        uint8x16_t vsum4 = s4_0;
        const uint8x16x4_t o0_4 = xnn_packed2planar_4x4(
            veorq_u8(vld1q_u8(w0 + 16), v0xAA),
            veorq_u8(vld1q_u8(w1 + 16), v0xAA),
            veorq_u8(vld1q_u8(w2 + 16), v0xAA),
            veorq_u8(vld1q_u8(w3 + 16), v0xAA), v0x33);
        const uint8x16_t s0_4 = xnn_crumbsum_u2_4(
            o0_4.val[0], o0_4.val[1],
            o0_4.val[2], o0_4.val[3], v0xAA);
        vsum0 = vaddq_u8(vsum0, s0_4);
        const uint8x16x4_t o4_4 = xnn_packed2planar_4x4(
            veorq_u8(vld1q_u8(w4 + 16), v0xAA),
            veorq_u8(vld1q_u8(w5 + 16), v0xAA),
            veorq_u8(vld1q_u8(w6 + 16), v0xAA),
            veorq_u8(vld1q_u8(w7 + 16), v0xAA), v0x33);
        vst1q_u8(out + 128, o0_4.val[0]);
        vst1q_u8(out + 144, o4_4.val[0]);
        vst1q_u8(out + 160, o0_4.val[1]);
        vst1q_u8(out + 176, o4_4.val[1]);
        vst1q_u8(out + 192, o0_4.val[2]);
        vst1q_u8(out + 208, o4_4.val[2]);
        vst1q_u8(out + 224, o0_4.val[3]);
        vst1q_u8(out + 240, o4_4.val[3]);
        const uint8x16_t s4_4 = xnn_crumbsum_u2_4(
            o4_4.val[0], o4_4.val[1],
            o4_4.val[2], o4_4.val[3], v0xAA);
        vsum4 = vaddq_u8(vsum4, s4_4);

        // 8 bit sums of 32 unsigned crumbs are in [0, 96].
        vacc0 = vpadalq_u16(vacc0, vpaddlq_u8(vsum0));
        vacc4 = vpadalq_u16(vacc4, vpaddlq_u8(vsum4));

        xnn_prefetch_to_l1(w0 + 512);
        xnn_prefetch_to_l1(w1 + 512);
        xnn_prefetch_to_l1(w2 + 512);
        xnn_prefetch_to_l1(w3 + 512);
        xnn_prefetch_to_l1(w4 + 512);
        xnn_prefetch_to_l1(w5 + 512);
        xnn_prefetch_to_l1(w6 + 512);
        xnn_prefetch_to_l1(w7 + 512);

        w0 += 32;
        w1 += 32;
        w2 += 32;
        w3 += 32;
        w4 += 32;
        w5 += 32;
        w6 += 32;
        w7 += 32;
        out += 256;
      }

      // KC remainder multiple of 8x4 bytes
      for (; k >= 4; k -= 4) {
        const uint8x16_t v0 = veorq_u8(
            vreinterpretq_u8_u32(load4_u32(w0, w1, w2, w3)), v0xAA);
        const uint8x16_t s0 = vaddq_u8(vcntq_u8(v0), vcntq_u8(vandq_u8(v0, v0xAA)));
        vacc0 = vpadalq_u16(vacc0, vpaddlq_u8(s0));
        vst1q_u8(out + 0,
                 vreinterpretq_u8_u32(xnn_packed2planar_u32(vreinterpretq_u32_u8(v0))));
        const uint8x16_t v4 = veorq_u8(
            vreinterpretq_u8_u32(load4_u32(w4, w5, w6, w7)), v0xAA);
        const uint8x16_t s4 = vaddq_u8(vcntq_u8(v4), vcntq_u8(vandq_u8(v4, v0xAA)));
        vacc4 = vpadalq_u16(vacc4, vpaddlq_u8(s4));
        vst1q_u8(out + 16,
                 vreinterpretq_u8_u32(xnn_packed2planar_u32(vreinterpretq_u32_u8(v4))));

        w0 += 4;
        w1 += 4;
        w2 += 4;
        w3 += 4;
        w4 += 4;
        w5 += 4;
        w6 += 4;
        w7 += 4;
        out += 32;
      }

      // KC remainder of 1..4 bytes, including the partial last byte
      if (k != 0 || kc_rem != 0) {
        assert(k + (kc_rem != 0) >= 1 && k + (kc_rem != 0) <= 4);
        const uint8x16_t v0 = veorq_u8(
            vreinterpretq_u8_u32(safe_load4_u32(
                w0, w1, w2, w3, k, kc_rem, 0xAA)),
            v0xAA);
        const uint8x16_t s0 = vaddq_u8(vcntq_u8(v0), vcntq_u8(vandq_u8(v0, v0xAA)));
        vacc0 = vpadalq_u16(vacc0, vpaddlq_u8(s0));
        vst1q_u8(out + 0,
                 vreinterpretq_u8_u32(xnn_packed2planar_u32(vreinterpretq_u32_u8(v0))));
        const uint8x16_t v4 = veorq_u8(
            vreinterpretq_u8_u32(safe_load4_u32(
                w4, w5, w6, w7, k, kc_rem, 0xAA)),
            v0xAA);
        const uint8x16_t s4 = vaddq_u8(vcntq_u8(v4), vcntq_u8(vandq_u8(v4, v0xAA)));
        vacc4 = vpadalq_u16(vacc4, vpaddlq_u8(s4));
        vst1q_u8(out + 16,
                 vreinterpretq_u8_u32(xnn_packed2planar_u32(vreinterpretq_u32_u8(v4))));

        out += 32;
      }

      const int32x4_t vksum0 = vsubq_s32(vreinterpretq_s32_u32(vacc0), vksum_bias);
      const int32x4_t vksum4 = vsubq_s32(vreinterpretq_s32_u32(vacc4), vksum_bias);
      vst1q_s32(packed_b + 0, vmlsq_s32(vld1q_s32(packed_b + 0), vksum0, vzeropoint));
      vst1q_s32(packed_b + 4, vmlsq_s32(vld1q_s32(packed_b + 4), vksum4, vzeropoint));

      out = (uint8_t*) ((uintptr_t) out + extra_bytes);
      wb += 8 * row_stride;
      n -= nb;
    }

    weights += nc * row_stride;
  } while (--g != 0);
}
