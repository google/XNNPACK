// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/x8-packw/c8-neon-qc2w.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// 2 bit (qc2w) weight packing for KR=8.  Each 8 byte KR block of 32 crumbs per
// row is transposed into 4 planes where byte j (j = 0..7) holds crumbs
// j, j+8, j+16, j+24:
//   out[j] = s[j] | s[j+8] << 2 | s[j+16] << 4 | s[j+24] << 6
//
// Because crumbs 0..3, 8..11, 16..19, 24..27 live in even bytes (0, 2, 4, 6)
// and crumbs 4..7, 12..15, 20..23, 28..31 live in odd bytes (1, 3, 5, 7):
// 1. Deinterleave even/odd bytes of 4 rows x 4 KR blocks (32B/row) with vld2q_u8.
// 2. Transpose 4x4 crumbs on even and odd halves via xnn_packed2planar_4x4.
// 3. Re-interleave 32-bit even/odd halves (out[0..3] and out[4..7]) with zip + vst1q.
// 4. Sum unsigned crumbs per row (32 bit lane) with vcntq_u8.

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

// Load 'n' bytes from 'address' into a uint64_t, padding the remaining bytes
// with 'pad_value'.  If 'rem' is non-zero, one more byte is loaded, keeping
// only its low 'rem' crumbs and clearing its upper crumbs to 0.
XNN_INLINE static uint64_t safe_load_u64(const void* address, size_t n, size_t rem, uint8_t pad_value) {
  uint64_t value = (uint64_t) pad_value * 0x0101010101010101ULL;
  assert(n + (rem != 0) <= sizeof(uint64_t));
  const uint8_t* bytes = (const uint8_t*) address;
  for (size_t i = 0; i < n; ++i) {
    ((uint8_t*) &value)[i] = bytes[i];
  }
  if (rem != 0) {
    ((uint8_t*) &value)[n] = (uint8_t) (bytes[n] & ((1u << (rem * 2)) - 1));
  }
  return value;
}

// Convert 4 rows x 4 4-byte blocks (16 bytes per row) from packed crumbs to
// planar 4-byte blocks.  Output val[k] holds block k for rows 0..3 (1 row per
// 32 bit lane).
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

// Convert 1 4-byte half-block of 4 rows (1 row per 32 bit lane) with two delta
// swaps.
XNN_INLINE static uint32x4_t xnn_packed2planar_u32(uint32x4_t vx) {
  const uint32x4_t vmask6 = vdupq_n_u32(0x00CC00CC);
  const uint32x4_t vmask12 = vdupq_n_u32(0x0000F0F0);
  uint32x4_t vt = vandq_u32(veorq_u32(vx, vshrq_n_u32(vx, 6)), vmask6);
  vx = veorq_u32(veorq_u32(vx, vt), vshlq_n_u32(vt, 6));
  vt = vandq_u32(veorq_u32(vx, vshrq_n_u32(vx, 12)), vmask12);
  vx = veorq_u32(veorq_u32(vx, vt), vshlq_n_u32(vt, 12));
  return vx;
}

// Interleave 32-bit even/odd half-blocks of 4 rows and store 32 bytes.
XNN_INLINE static void xnn_store_interleaved_u32(
    uint8_t* dst, uint32x4_t ev, uint32x4_t od) {
#if XNN_ARCH_ARM64
  vst1q_u8(dst, vreinterpretq_u8_u32(vzip1q_u32(ev, od)));
  vst1q_u8(dst + 16, vreinterpretq_u8_u32(vzip2q_u32(ev, od)));
#else
  const uint32x4x2_t z = vzipq_u32(ev, od);
  vst1q_u8(dst, vreinterpretq_u8_u32(z.val[0]));
  vst1q_u8(dst + 16, vreinterpretq_u8_u32(z.val[1]));
#endif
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

void xnn_qd8_qc2w_packw_gemm_goi_ukernel_x8c8__neon_prfm(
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
  assert(kr == 8);
  assert(sr == 1);
  assert(weights != NULL);
  assert(packed_weights != NULL);
  assert(params != NULL);
  assert((n_stride & 3) == 0);

  // KR=8 2 bit with 4 planes is 8 bytes.  Measure in bytes.  Rows are byte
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
        const uint8x16x2_t d0 = vld2q_u8(w0);
        const uint8x16x2_t d1 = vld2q_u8(w1);
        const uint8x16x2_t d2 = vld2q_u8(w2);
        const uint8x16x2_t d3 = vld2q_u8(w3);
        const uint8x16x4_t oev0 = xnn_packed2planar_4x4(
            veorq_u8(d0.val[0], v0xAA),
            veorq_u8(d1.val[0], v0xAA),
            veorq_u8(d2.val[0], v0xAA),
            veorq_u8(d3.val[0], v0xAA), v0x33);
        const uint8x16_t sev0 = xnn_crumbsum_u2_4(
            oev0.val[0], oev0.val[1],
            oev0.val[2], oev0.val[3], v0xAA);
        const uint8x16x4_t ood0 = xnn_packed2planar_4x4(
            veorq_u8(d0.val[1], v0xAA),
            veorq_u8(d1.val[1], v0xAA),
            veorq_u8(d2.val[1], v0xAA),
            veorq_u8(d3.val[1], v0xAA), v0x33);
        xnn_store_interleaved_u32(
            out + 0,
            vreinterpretq_u32_u8(oev0.val[0]),
            vreinterpretq_u32_u8(ood0.val[0]));
        xnn_store_interleaved_u32(
            out + 64,
            vreinterpretq_u32_u8(oev0.val[1]),
            vreinterpretq_u32_u8(ood0.val[1]));
        xnn_store_interleaved_u32(
            out + 128,
            vreinterpretq_u32_u8(oev0.val[2]),
            vreinterpretq_u32_u8(ood0.val[2]));
        xnn_store_interleaved_u32(
            out + 192,
            vreinterpretq_u32_u8(oev0.val[3]),
            vreinterpretq_u32_u8(ood0.val[3]));
        const uint8x16_t sod0 = xnn_crumbsum_u2_4(
            ood0.val[0], ood0.val[1],
            ood0.val[2], ood0.val[3], v0xAA);
        // 8 bit sums of 32 unsigned crumbs are in [0, 96].
        vacc0 = vpadalq_u16(vacc0, vpaddlq_u8(vaddq_u8(sev0, sod0)));
        const uint8x16x2_t d4 = vld2q_u8(w4);
        const uint8x16x2_t d5 = vld2q_u8(w5);
        const uint8x16x2_t d6 = vld2q_u8(w6);
        const uint8x16x2_t d7 = vld2q_u8(w7);
        const uint8x16x4_t oev4 = xnn_packed2planar_4x4(
            veorq_u8(d4.val[0], v0xAA),
            veorq_u8(d5.val[0], v0xAA),
            veorq_u8(d6.val[0], v0xAA),
            veorq_u8(d7.val[0], v0xAA), v0x33);
        const uint8x16_t sev4 = xnn_crumbsum_u2_4(
            oev4.val[0], oev4.val[1],
            oev4.val[2], oev4.val[3], v0xAA);
        const uint8x16x4_t ood4 = xnn_packed2planar_4x4(
            veorq_u8(d4.val[1], v0xAA),
            veorq_u8(d5.val[1], v0xAA),
            veorq_u8(d6.val[1], v0xAA),
            veorq_u8(d7.val[1], v0xAA), v0x33);
        xnn_store_interleaved_u32(
            out + 32,
            vreinterpretq_u32_u8(oev4.val[0]),
            vreinterpretq_u32_u8(ood4.val[0]));
        xnn_store_interleaved_u32(
            out + 96,
            vreinterpretq_u32_u8(oev4.val[1]),
            vreinterpretq_u32_u8(ood4.val[1]));
        xnn_store_interleaved_u32(
            out + 160,
            vreinterpretq_u32_u8(oev4.val[2]),
            vreinterpretq_u32_u8(ood4.val[2]));
        xnn_store_interleaved_u32(
            out + 224,
            vreinterpretq_u32_u8(oev4.val[3]),
            vreinterpretq_u32_u8(ood4.val[3]));
        const uint8x16_t sod4 = xnn_crumbsum_u2_4(
            ood4.val[0], ood4.val[1],
            ood4.val[2], ood4.val[3], v0xAA);
        // 8 bit sums of 32 unsigned crumbs are in [0, 96].
        vacc4 = vpadalq_u16(vacc4, vpaddlq_u8(vaddq_u8(sev4, sod4)));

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

      // KC remainder multiple of 8x8 bytes
      for (; k >= 8; k -= 8) {
        const uint8x16_t v0a = veorq_u8(
            vreinterpretq_u8_u64(vcombine_u64(
                vcreate_u64(unaligned_load_u64(w0)),
                vcreate_u64(unaligned_load_u64(w1)))),
            v0xAA);
        const uint8x16_t v0b = veorq_u8(
            vreinterpretq_u8_u64(vcombine_u64(
                vcreate_u64(unaligned_load_u64(w2)),
                vcreate_u64(unaligned_load_u64(w3)))),
            v0xAA);
        const uint8x16x2_t eo0 = vuzpq_u8(v0a, v0b);
        const uint8x16_t s0 = vaddq_u8(
            vaddq_u8(vcntq_u8(eo0.val[0]), vcntq_u8(eo0.val[1])),
            vcntq_u8(vbslq_u8(v0xAA, eo0.val[0], vshrq_n_u8(eo0.val[1], 1))));
        vacc0 = vpadalq_u16(vacc0, vpaddlq_u8(s0));
        xnn_store_interleaved_u32(
            out + 0,
            xnn_packed2planar_u32(vreinterpretq_u32_u8(eo0.val[0])),
            xnn_packed2planar_u32(vreinterpretq_u32_u8(eo0.val[1])));
        const uint8x16_t v4a = veorq_u8(
            vreinterpretq_u8_u64(vcombine_u64(
                vcreate_u64(unaligned_load_u64(w4)),
                vcreate_u64(unaligned_load_u64(w5)))),
            v0xAA);
        const uint8x16_t v4b = veorq_u8(
            vreinterpretq_u8_u64(vcombine_u64(
                vcreate_u64(unaligned_load_u64(w6)),
                vcreate_u64(unaligned_load_u64(w7)))),
            v0xAA);
        const uint8x16x2_t eo4 = vuzpq_u8(v4a, v4b);
        const uint8x16_t s4 = vaddq_u8(
            vaddq_u8(vcntq_u8(eo4.val[0]), vcntq_u8(eo4.val[1])),
            vcntq_u8(vbslq_u8(v0xAA, eo4.val[0], vshrq_n_u8(eo4.val[1], 1))));
        vacc4 = vpadalq_u16(vacc4, vpaddlq_u8(s4));
        xnn_store_interleaved_u32(
            out + 32,
            xnn_packed2planar_u32(vreinterpretq_u32_u8(eo4.val[0])),
            xnn_packed2planar_u32(vreinterpretq_u32_u8(eo4.val[1])));

        w0 += 8;
        w1 += 8;
        w2 += 8;
        w3 += 8;
        w4 += 8;
        w5 += 8;
        w6 += 8;
        w7 += 8;
        out += 64;
      }

      // KC remainder of 1..8 bytes, including the partial last byte
      if (k != 0 || kc_rem != 0) {
        assert(k + (kc_rem != 0) >= 1 && k + (kc_rem != 0) <= 8);
        const uint8x16_t v0a = veorq_u8(
            vreinterpretq_u8_u64(vcombine_u64(
                vcreate_u64(safe_load_u64(w0, k, kc_rem, 0xAA)),
                vcreate_u64(safe_load_u64(w1, k, kc_rem, 0xAA)))),
            v0xAA);
        const uint8x16_t v0b = veorq_u8(
            vreinterpretq_u8_u64(vcombine_u64(
                vcreate_u64(safe_load_u64(w2, k, kc_rem, 0xAA)),
                vcreate_u64(safe_load_u64(w3, k, kc_rem, 0xAA)))),
            v0xAA);
        const uint8x16x2_t eo0 = vuzpq_u8(v0a, v0b);
        const uint8x16_t s0 = vaddq_u8(
            vaddq_u8(vcntq_u8(eo0.val[0]), vcntq_u8(eo0.val[1])),
            vcntq_u8(vbslq_u8(v0xAA, eo0.val[0], vshrq_n_u8(eo0.val[1], 1))));
        vacc0 = vpadalq_u16(vacc0, vpaddlq_u8(s0));
        xnn_store_interleaved_u32(
            out + 0,
            xnn_packed2planar_u32(vreinterpretq_u32_u8(eo0.val[0])),
            xnn_packed2planar_u32(vreinterpretq_u32_u8(eo0.val[1])));
        const uint8x16_t v4a = veorq_u8(
            vreinterpretq_u8_u64(vcombine_u64(
                vcreate_u64(safe_load_u64(w4, k, kc_rem, 0xAA)),
                vcreate_u64(safe_load_u64(w5, k, kc_rem, 0xAA)))),
            v0xAA);
        const uint8x16_t v4b = veorq_u8(
            vreinterpretq_u8_u64(vcombine_u64(
                vcreate_u64(safe_load_u64(w6, k, kc_rem, 0xAA)),
                vcreate_u64(safe_load_u64(w7, k, kc_rem, 0xAA)))),
            v0xAA);
        const uint8x16x2_t eo4 = vuzpq_u8(v4a, v4b);
        const uint8x16_t s4 = vaddq_u8(
            vaddq_u8(vcntq_u8(eo4.val[0]), vcntq_u8(eo4.val[1])),
            vcntq_u8(vbslq_u8(v0xAA, eo4.val[0], vshrq_n_u8(eo4.val[1], 1))));
        vacc4 = vpadalq_u16(vacc4, vpaddlq_u8(s4));
        xnn_store_interleaved_u32(
            out + 32,
            xnn_packed2planar_u32(vreinterpretq_u32_u8(eo4.val[0])),
            xnn_packed2planar_u32(vreinterpretq_u32_u8(eo4.val[1])));

        out += 64;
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
