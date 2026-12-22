// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/x8-packw/kr-avx2-qc2w.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// 2 bit (qc2w) weight packing.  Same structure as the 4 bit packing in
// kr-avxvnni.c.in, but packed2planar converts 4 planes of 2 bit crumbs.
//
// For KR=8, each row of 32 consecutive crumbs (8 bytes) is packed into 8
// bytes where byte j holds crumbs j, j+8, j+16 and j+24:
//   out[j] = s[j] | s[j+8] << 2 | s[j+16] << 4 | s[j+24] << 6

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <immintrin.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/packw.h"
#include "src/xnnpack/prefetch.h"
#include "src/xnnpack/unaligned.h"

// Prefetch: PRFM_LINES cache lines of each row before the KC loop and PRFM_DIST
// bytes ahead in the 4 x KR main loop.  Tuned on the Gemma 4 shapes: the 16
// row kernel benefits from a longer initial prefetch.
// QD8 stores unsigned crumbs (raw ^ 2).  Crumbs beyond KC rounded up to 4
// are padded with raw 2 (unsigned 0).  Crumbs between KC and KC rounded up to
// 4 are raw 0 (unsigned 2).

// Load 'n' bytes from 'address' into a uint64_t, padding the remaining bytes
// with 'pad_value'.  If 'rem' is non-zero, one more byte is loaded, but only
// its low 'rem' crumbs are used and its upper crumbs are replaced by 0.
// This handles KC that is not a multiple of 4 crumbs (a partial last byte).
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

// Accumulate the sum of crumbs (raw ^ 2) of each row (64 bit lane) into vacc.
// vlut maps a nibble of 2 raw crumbs to the sum of (crumb ^ 2).
static XNN_INTRINSIC
__m256i xnn_crumbsum(const __m256i v, const __m256i vlut, const __m256i vnibble_mask) {
  const __m256i vlo = _mm256_and_si256(v, vnibble_mask);
  const __m256i vhi = _mm256_and_si256(_mm256_srli_epi16(v, 4), vnibble_mask);
  return _mm256_add_epi8(_mm256_shuffle_epi8(vlut, vlo), _mm256_shuffle_epi8(vlut, vhi));
}

// Convert a vector of 4 rows from packed crumbs to 4 planes.
// Within each 64 bit lane, the input is 4 planes of 8 crumbs (16 bits each) and
// the output byte j holds crumb j of each plane.
// 1. Shuffle bytes so each 32 bit lane holds 1 byte (4 crumbs) of each plane.
// 2. Transpose the 4x4 crumbs in each 32 bit lane with 2 delta swaps.
static XNN_INTRINSIC
__m256i xnn_packed2planar(const __m256i v, const __m256i vshuffle, const __m256i vmask6, const __m256i vmask12, const __m256i vxor) {
  __m256i vt;
  __m256i vx = _mm256_shuffle_epi8(v, vshuffle);
  vt = _mm256_and_si256(_mm256_xor_si256(vx, _mm256_srli_epi32(vx, 6)), vmask6);
  vx = _mm256_xor_si256(_mm256_xor_si256(vx, vt), _mm256_slli_epi32(vt, 6));
  vt = _mm256_and_si256(_mm256_xor_si256(vx, _mm256_srli_epi32(vx, 12)), vmask12);
  vx = _mm256_xor_si256(_mm256_xor_si256(vx, vt), _mm256_slli_epi32(vt, 12));
  return _mm256_xor_si256(vx, vxor);  // int2 -> uint2
}

void xnn_qd8_qc2w_packw_gemm_goi_ukernel_x8c8__avx2_prfm(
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

  int8_t* out = (int8_t*) packed_weights;
  const int32_t* b = (const int32_t*) bias;

  const __m256i vlut = _mm256_setr_epi8(
    4, 5, 2, 3, 5, 6, 3, 4, 2, 3, 0, 1, 3, 4, 1, 2,
    4, 5, 2, 3, 5, 6, 3, 4, 2, 3, 0, 1, 3, 4, 1, 2);
  const __m256i vnibble_mask = _mm256_set1_epi8(0x0F);
  const __m256i vshuffle = _mm256_setr_epi8(
    0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15,
    0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15);
  const __m256i vmask6 = _mm256_set1_epi32(0x00CC00CC);
  const __m256i vmask12 = _mm256_set1_epi32(0x0000F0F0);
  const __m256i vxor = _mm256_set1_epi8((char) 0xAA);
  const __m256i vzero = _mm256_setzero_si256();
  // ksum = sum(raw ^ 2) - 2 * k4.  Crumbs beyond k4 are unsigned 0.
  const __m256i vksum_bias = _mm256_set1_epi32((int32_t) (2 * k4));
  const __m256i vzeropoint = _mm256_set1_epi32((int32_t) params->input_zero_point + 0);

  do {
    const float* kzp = params->kernel_zero_point;
    // NC main loop multiple of 8
    const uint8_t* w0 = (const uint8_t*) weights;
    size_t n = nc;
    for (;n >= 8; n -= 8) {
      const uint8_t* w1 = w0 + row_stride;
      const uint8_t* w2 = w1 + row_stride;
      const uint8_t* w3 = w2 + row_stride;
      const uint8_t* w4 = w3 + row_stride;
      const uint8_t* w5 = w4 + row_stride;
      const uint8_t* w6 = w5 + row_stride;
      const uint8_t* w7 = w6 + row_stride;

      int32_t* packed_b = (int32_t*) out;
      if XNN_LIKELY(b != NULL) {
        _mm256_storeu_si256((__m256i*) (out + 0), _mm256_loadu_si256((const __m256i*) (b + 0)));
        b += 8;
      } else {
        _mm256_storeu_si256((__m256i*) (out + 0), vzero);
      }
      out += 8 * sizeof(int32_t);

      // Kernel zero points
      if XNN_LIKELY(kzp != NULL) {
        _mm256_storeu_ps((float*) (out + 0), _mm256_loadu_ps(kzp + 0));
        kzp += 8;
      } else {
        _mm256_storeu_si256((__m256i*) (out + 0), vzero);
      }
      out += 8 * sizeof(float);

      xnn_prefetch_to_l1((const int8_t*) w0 + 0);
      xnn_prefetch_to_l1((const int8_t*) w0 + 64);
      xnn_prefetch_to_l1((const int8_t*) w1 + 0);
      xnn_prefetch_to_l1((const int8_t*) w1 + 64);
      xnn_prefetch_to_l1((const int8_t*) w2 + 0);
      xnn_prefetch_to_l1((const int8_t*) w2 + 64);
      xnn_prefetch_to_l1((const int8_t*) w3 + 0);
      xnn_prefetch_to_l1((const int8_t*) w3 + 64);
      xnn_prefetch_to_l1((const int8_t*) w4 + 0);
      xnn_prefetch_to_l1((const int8_t*) w4 + 64);
      xnn_prefetch_to_l1((const int8_t*) w5 + 0);
      xnn_prefetch_to_l1((const int8_t*) w5 + 64);
      xnn_prefetch_to_l1((const int8_t*) w6 + 0);
      xnn_prefetch_to_l1((const int8_t*) w6 + 64);
      xnn_prefetch_to_l1((const int8_t*) w7 + 0);
      xnn_prefetch_to_l1((const int8_t*) w7 + 64);

      __m256i vacc0 = _mm256_setzero_si256();
      __m256i vacc4 = _mm256_setzero_si256();

      size_t k = kc;
      // KC main loop multiple of 8x32 bytes
      for (; k >= 32; k -= 32) {
        const __m256i v0_0123 = _mm256_loadu_si256((const __m256i*) w0);
        const __m256i v1_0123 = _mm256_loadu_si256((const __m256i*) w1);
        const __m256i v2_0123 = _mm256_loadu_si256((const __m256i*) w2);
        const __m256i v3_0123 = _mm256_loadu_si256((const __m256i*) w3);
        const __m256i v4_0123 = _mm256_loadu_si256((const __m256i*) w4);
        const __m256i v5_0123 = _mm256_loadu_si256((const __m256i*) w5);
        const __m256i v6_0123 = _mm256_loadu_si256((const __m256i*) w6);
        const __m256i v7_0123 = _mm256_loadu_si256((const __m256i*) w7);

        const __m256i v01_02 = _mm256_unpacklo_epi64(v0_0123, v1_0123);
        const __m256i v01_13 = _mm256_unpackhi_epi64(v0_0123, v1_0123);
        const __m256i v23_02 = _mm256_unpacklo_epi64(v2_0123, v3_0123);
        const __m256i v23_13 = _mm256_unpackhi_epi64(v2_0123, v3_0123);
        const __m256i v45_02 = _mm256_unpacklo_epi64(v4_0123, v5_0123);
        const __m256i v45_13 = _mm256_unpackhi_epi64(v4_0123, v5_0123);
        const __m256i v67_02 = _mm256_unpacklo_epi64(v6_0123, v7_0123);
        const __m256i v67_13 = _mm256_unpackhi_epi64(v6_0123, v7_0123);

        xnn_prefetch_to_l1((const int8_t*) w0 + 256);
        xnn_prefetch_to_l1((const int8_t*) w1 + 256);
        xnn_prefetch_to_l1((const int8_t*) w2 + 256);
        xnn_prefetch_to_l1((const int8_t*) w3 + 256);
        xnn_prefetch_to_l1((const int8_t*) w4 + 256);
        xnn_prefetch_to_l1((const int8_t*) w5 + 256);
        xnn_prefetch_to_l1((const int8_t*) w6 + 256);
        xnn_prefetch_to_l1((const int8_t*) w7 + 256);

        __m256i v0_0 = _mm256_permute2f128_si256(v01_02, v23_02, _MM_SHUFFLE(0, 2, 0, 0));
        __m256i v0_1 = _mm256_permute2f128_si256(v01_13, v23_13, _MM_SHUFFLE(0, 2, 0, 0));
        __m256i v0_2 = _mm256_permute2f128_si256(v01_02, v23_02, _MM_SHUFFLE(0, 3, 0, 1));
        __m256i v0_3 = _mm256_permute2f128_si256(v01_13, v23_13, _MM_SHUFFLE(0, 3, 0, 1));
        __m256i v4_0 = _mm256_permute2f128_si256(v45_02, v67_02, _MM_SHUFFLE(0, 2, 0, 0));
        __m256i v4_1 = _mm256_permute2f128_si256(v45_13, v67_13, _MM_SHUFFLE(0, 2, 0, 0));
        __m256i v4_2 = _mm256_permute2f128_si256(v45_02, v67_02, _MM_SHUFFLE(0, 3, 0, 1));
        __m256i v4_3 = _mm256_permute2f128_si256(v45_13, v67_13, _MM_SHUFFLE(0, 3, 0, 1));

        __m256i vsum0 = xnn_crumbsum(v0_0, vlut, vnibble_mask);
        vsum0 = _mm256_add_epi8(vsum0, xnn_crumbsum(v0_1, vlut, vnibble_mask));
        vsum0 = _mm256_add_epi8(vsum0, xnn_crumbsum(v0_2, vlut, vnibble_mask));
        vsum0 = _mm256_add_epi8(vsum0, xnn_crumbsum(v0_3, vlut, vnibble_mask));
        __m256i vsum4 = xnn_crumbsum(v4_0, vlut, vnibble_mask);
        vsum4 = _mm256_add_epi8(vsum4, xnn_crumbsum(v4_1, vlut, vnibble_mask));
        vsum4 = _mm256_add_epi8(vsum4, xnn_crumbsum(v4_2, vlut, vnibble_mask));
        vsum4 = _mm256_add_epi8(vsum4, xnn_crumbsum(v4_3, vlut, vnibble_mask));
        vacc0 = _mm256_add_epi64(vacc0, _mm256_sad_epu8(vsum0, vzero));
        vacc4 = _mm256_add_epi64(vacc4, _mm256_sad_epu8(vsum4, vzero));

        v0_0 = xnn_packed2planar(v0_0, vshuffle, vmask6, vmask12, vxor);
        v0_1 = xnn_packed2planar(v0_1, vshuffle, vmask6, vmask12, vxor);
        v0_2 = xnn_packed2planar(v0_2, vshuffle, vmask6, vmask12, vxor);
        v0_3 = xnn_packed2planar(v0_3, vshuffle, vmask6, vmask12, vxor);
        v4_0 = xnn_packed2planar(v4_0, vshuffle, vmask6, vmask12, vxor);
        v4_1 = xnn_packed2planar(v4_1, vshuffle, vmask6, vmask12, vxor);
        v4_2 = xnn_packed2planar(v4_2, vshuffle, vmask6, vmask12, vxor);
        v4_3 = xnn_packed2planar(v4_3, vshuffle, vmask6, vmask12, vxor);

        _mm256_storeu_si256((__m256i *)&out[0],  v0_0);
        _mm256_storeu_si256((__m256i *)&out[32],  v4_0);
        _mm256_storeu_si256((__m256i *)&out[64],  v0_1);
        _mm256_storeu_si256((__m256i *)&out[96],  v4_1);
        _mm256_storeu_si256((__m256i *)&out[128],  v0_2);
        _mm256_storeu_si256((__m256i *)&out[160],  v4_2);
        _mm256_storeu_si256((__m256i *)&out[192],  v0_3);
        _mm256_storeu_si256((__m256i *)&out[224],  v4_3);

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

      // KC main loop multiple of 8x8 bytes
      for (; k >= 8; k -= 8) {
        __m256i v0 = _mm256_set1_epi64x((int64_t) unaligned_load_u64(w0));
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w1)), 0x0C);
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w2)), 0x30);
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w3)), 0xC0);
        __m256i v4 = _mm256_set1_epi64x((int64_t) unaligned_load_u64(w4));
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w5)), 0x0C);
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w6)), 0x30);
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w7)), 0xC0);

        vacc0 = _mm256_add_epi64(vacc0, _mm256_sad_epu8(xnn_crumbsum(v0, vlut, vnibble_mask), vzero));
        vacc4 = _mm256_add_epi64(vacc4, _mm256_sad_epu8(xnn_crumbsum(v4, vlut, vnibble_mask), vzero));
        v0 = xnn_packed2planar(v0, vshuffle, vmask6, vmask12, vxor);
        v4 = xnn_packed2planar(v4, vshuffle, vmask6, vmask12, vxor);

        _mm256_storeu_si256((__m256i *)&out[0],  v0);
        _mm256_storeu_si256((__m256i *)&out[32],  v4);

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

        __m256i v0 = _mm256_set1_epi64x((int64_t) safe_load_u64(w0, k, kc_rem, 0xAA));
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) safe_load_u64(w1, k, kc_rem, 0xAA)), 0x0C);
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) safe_load_u64(w2, k, kc_rem, 0xAA)), 0x30);
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) safe_load_u64(w3, k, kc_rem, 0xAA)), 0xC0);
        __m256i v4 = _mm256_set1_epi64x((int64_t) safe_load_u64(w4, k, kc_rem, 0xAA));
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) safe_load_u64(w5, k, kc_rem, 0xAA)), 0x0C);
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) safe_load_u64(w6, k, kc_rem, 0xAA)), 0x30);
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) safe_load_u64(w7, k, kc_rem, 0xAA)), 0xC0);

        w0 += k;
        w1 += k;
        w2 += k;
        w3 += k;
        w4 += k;
        w5 += k;
        w6 += k;
        w7 += k;

        vacc0 = _mm256_add_epi64(vacc0, _mm256_sad_epu8(xnn_crumbsum(v0, vlut, vnibble_mask), vzero));
        vacc4 = _mm256_add_epi64(vacc4, _mm256_sad_epu8(xnn_crumbsum(v4, vlut, vnibble_mask), vzero));
        v0 = xnn_packed2planar(v0, vshuffle, vmask6, vmask12, vxor);
        v4 = xnn_packed2planar(v4, vshuffle, vmask6, vmask12, vxor);

        _mm256_storeu_si256((__m256i *)&out[0],  v0);
        _mm256_storeu_si256((__m256i *)&out[32],  v4);

        out += 64;
      }

      __m256i vksum0 = _mm256_hadd_epi32(vacc0, vacc4);
      vksum0 = _mm256_permute4x64_epi64(vksum0, _MM_SHUFFLE(3, 1, 2, 0));
      vksum0 = _mm256_mullo_epi32(_mm256_sub_epi32(vksum0, vksum_bias), vzeropoint);
      __m256i vpack0 =  _mm256_loadu_si256((const __m256i*) (packed_b + 0));
      vpack0 = _mm256_sub_epi32(vpack0, vksum0);
      _mm256_storeu_si256((__m256i *) (packed_b + 0), vpack0);
      out = (int8_t*) ((uintptr_t) out + extra_bytes);
      w0 = w7 + row_stride - kc;
    }

    // NC remainder (1..7)
    // Same as main loop except bias is copied and w pointers are clamped
    if XNN_UNLIKELY(n != 0) {
      assert(n >= 1 && n <= 7);
      // Clamp weight pointers for NC remainder
      const uint8_t* w1 = w0 + row_stride;
      if XNN_UNPREDICTABLE(n < 2) {
        w1 = w0;
      }
      const uint8_t* w2 = w1 + row_stride;
      if XNN_UNPREDICTABLE(n <= 2) {
        w2 = w1;
      }
      const uint8_t* w3 = w2 + row_stride;
      if XNN_UNPREDICTABLE(n < 4) {
        w3 = w2;
      }
      const uint8_t* w4 = w3 + row_stride;
      if XNN_UNPREDICTABLE(n <= 4) {
        w4 = w3;
      }
      const uint8_t* w5 = w4 + row_stride;
      if XNN_UNPREDICTABLE(n < 6) {
        w5 = w4;
      }
      const uint8_t* w6 = w5 + row_stride;
      if XNN_UNPREDICTABLE(n <= 6) {
        w6 = w5;
      }
      const uint8_t* w7 = w6 + row_stride;
      if XNN_UNPREDICTABLE(n < 8) {
        w7 = w6;
      }

      int32_t* packed_b = (int32_t*) out;
      _mm256_storeu_si256((__m256i*) (out + 0), vzero);
      if XNN_LIKELY(b != NULL) {
        for (size_t nb = 0; nb < n; ++nb) {
          packed_b[nb] = b[nb];
        }
        b += n;
      }
      out += 8 * sizeof(int32_t);

      // Kernel zero points
      _mm256_storeu_si256((__m256i*) (out + 0), vzero);
      if XNN_LIKELY(kzp != NULL) {
        for (size_t nb = 0; nb < n; ++nb) {
          ((float*) out)[nb] = kzp[nb];
        }
      }
      out += 8 * sizeof(float);

      xnn_prefetch_to_l1((const int8_t*) w0 + 0);
      xnn_prefetch_to_l1((const int8_t*) w0 + 64);
      xnn_prefetch_to_l1((const int8_t*) w1 + 0);
      xnn_prefetch_to_l1((const int8_t*) w1 + 64);
      xnn_prefetch_to_l1((const int8_t*) w2 + 0);
      xnn_prefetch_to_l1((const int8_t*) w2 + 64);
      xnn_prefetch_to_l1((const int8_t*) w3 + 0);
      xnn_prefetch_to_l1((const int8_t*) w3 + 64);
      xnn_prefetch_to_l1((const int8_t*) w4 + 0);
      xnn_prefetch_to_l1((const int8_t*) w4 + 64);
      xnn_prefetch_to_l1((const int8_t*) w5 + 0);
      xnn_prefetch_to_l1((const int8_t*) w5 + 64);
      xnn_prefetch_to_l1((const int8_t*) w6 + 0);
      xnn_prefetch_to_l1((const int8_t*) w6 + 64);
      xnn_prefetch_to_l1((const int8_t*) w7 + 0);
      xnn_prefetch_to_l1((const int8_t*) w7 + 64);

      __m256i vacc0 = _mm256_setzero_si256();
      __m256i vacc4 = _mm256_setzero_si256();

      size_t k = kc;
      // KC main loop multiple of 8x32 bytes
      for (; k >= 32; k -= 32) {
        const __m256i v0_0123 = _mm256_loadu_si256((const __m256i*) w0);
        const __m256i v1_0123 = _mm256_loadu_si256((const __m256i*) w1);
        const __m256i v2_0123 = _mm256_loadu_si256((const __m256i*) w2);
        const __m256i v3_0123 = _mm256_loadu_si256((const __m256i*) w3);
        const __m256i v4_0123 = _mm256_loadu_si256((const __m256i*) w4);
        const __m256i v5_0123 = _mm256_loadu_si256((const __m256i*) w5);
        const __m256i v6_0123 = _mm256_loadu_si256((const __m256i*) w6);
        const __m256i v7_0123 = _mm256_loadu_si256((const __m256i*) w7);

        const __m256i v01_02 = _mm256_unpacklo_epi64(v0_0123, v1_0123);
        const __m256i v01_13 = _mm256_unpackhi_epi64(v0_0123, v1_0123);
        const __m256i v23_02 = _mm256_unpacklo_epi64(v2_0123, v3_0123);
        const __m256i v23_13 = _mm256_unpackhi_epi64(v2_0123, v3_0123);
        const __m256i v45_02 = _mm256_unpacklo_epi64(v4_0123, v5_0123);
        const __m256i v45_13 = _mm256_unpackhi_epi64(v4_0123, v5_0123);
        const __m256i v67_02 = _mm256_unpacklo_epi64(v6_0123, v7_0123);
        const __m256i v67_13 = _mm256_unpackhi_epi64(v6_0123, v7_0123);

        xnn_prefetch_to_l1((const int8_t*) w0 + 256);
        xnn_prefetch_to_l1((const int8_t*) w1 + 256);
        xnn_prefetch_to_l1((const int8_t*) w2 + 256);
        xnn_prefetch_to_l1((const int8_t*) w3 + 256);
        xnn_prefetch_to_l1((const int8_t*) w4 + 256);
        xnn_prefetch_to_l1((const int8_t*) w5 + 256);
        xnn_prefetch_to_l1((const int8_t*) w6 + 256);
        xnn_prefetch_to_l1((const int8_t*) w7 + 256);

        __m256i v0_0 = _mm256_permute2f128_si256(v01_02, v23_02, _MM_SHUFFLE(0, 2, 0, 0));
        __m256i v0_1 = _mm256_permute2f128_si256(v01_13, v23_13, _MM_SHUFFLE(0, 2, 0, 0));
        __m256i v0_2 = _mm256_permute2f128_si256(v01_02, v23_02, _MM_SHUFFLE(0, 3, 0, 1));
        __m256i v0_3 = _mm256_permute2f128_si256(v01_13, v23_13, _MM_SHUFFLE(0, 3, 0, 1));
        __m256i v4_0 = _mm256_permute2f128_si256(v45_02, v67_02, _MM_SHUFFLE(0, 2, 0, 0));
        __m256i v4_1 = _mm256_permute2f128_si256(v45_13, v67_13, _MM_SHUFFLE(0, 2, 0, 0));
        __m256i v4_2 = _mm256_permute2f128_si256(v45_02, v67_02, _MM_SHUFFLE(0, 3, 0, 1));
        __m256i v4_3 = _mm256_permute2f128_si256(v45_13, v67_13, _MM_SHUFFLE(0, 3, 0, 1));

        __m256i vsum0 = xnn_crumbsum(v0_0, vlut, vnibble_mask);
        vsum0 = _mm256_add_epi8(vsum0, xnn_crumbsum(v0_1, vlut, vnibble_mask));
        vsum0 = _mm256_add_epi8(vsum0, xnn_crumbsum(v0_2, vlut, vnibble_mask));
        vsum0 = _mm256_add_epi8(vsum0, xnn_crumbsum(v0_3, vlut, vnibble_mask));
        __m256i vsum4 = xnn_crumbsum(v4_0, vlut, vnibble_mask);
        vsum4 = _mm256_add_epi8(vsum4, xnn_crumbsum(v4_1, vlut, vnibble_mask));
        vsum4 = _mm256_add_epi8(vsum4, xnn_crumbsum(v4_2, vlut, vnibble_mask));
        vsum4 = _mm256_add_epi8(vsum4, xnn_crumbsum(v4_3, vlut, vnibble_mask));
        vacc0 = _mm256_add_epi64(vacc0, _mm256_sad_epu8(vsum0, vzero));
        vacc4 = _mm256_add_epi64(vacc4, _mm256_sad_epu8(vsum4, vzero));

        v0_0 = xnn_packed2planar(v0_0, vshuffle, vmask6, vmask12, vxor);
        v0_1 = xnn_packed2planar(v0_1, vshuffle, vmask6, vmask12, vxor);
        v0_2 = xnn_packed2planar(v0_2, vshuffle, vmask6, vmask12, vxor);
        v0_3 = xnn_packed2planar(v0_3, vshuffle, vmask6, vmask12, vxor);
        v4_0 = xnn_packed2planar(v4_0, vshuffle, vmask6, vmask12, vxor);
        v4_1 = xnn_packed2planar(v4_1, vshuffle, vmask6, vmask12, vxor);
        v4_2 = xnn_packed2planar(v4_2, vshuffle, vmask6, vmask12, vxor);
        v4_3 = xnn_packed2planar(v4_3, vshuffle, vmask6, vmask12, vxor);

        _mm256_storeu_si256((__m256i *)&out[0],  v0_0);
        _mm256_storeu_si256((__m256i *)&out[32],  v4_0);
        _mm256_storeu_si256((__m256i *)&out[64],  v0_1);
        _mm256_storeu_si256((__m256i *)&out[96],  v4_1);
        _mm256_storeu_si256((__m256i *)&out[128],  v0_2);
        _mm256_storeu_si256((__m256i *)&out[160],  v4_2);
        _mm256_storeu_si256((__m256i *)&out[192],  v0_3);
        _mm256_storeu_si256((__m256i *)&out[224],  v4_3);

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

      // KC main loop multiple of 8x8 bytes
      for (; k >= 8; k -= 8) {
        __m256i v0 = _mm256_set1_epi64x((int64_t) unaligned_load_u64(w0));
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w1)), 0x0C);
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w2)), 0x30);
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w3)), 0xC0);
        __m256i v4 = _mm256_set1_epi64x((int64_t) unaligned_load_u64(w4));
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w5)), 0x0C);
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w6)), 0x30);
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) unaligned_load_u64(w7)), 0xC0);

        vacc0 = _mm256_add_epi64(vacc0, _mm256_sad_epu8(xnn_crumbsum(v0, vlut, vnibble_mask), vzero));
        vacc4 = _mm256_add_epi64(vacc4, _mm256_sad_epu8(xnn_crumbsum(v4, vlut, vnibble_mask), vzero));
        v0 = xnn_packed2planar(v0, vshuffle, vmask6, vmask12, vxor);
        v4 = xnn_packed2planar(v4, vshuffle, vmask6, vmask12, vxor);

        _mm256_storeu_si256((__m256i *)&out[0],  v0);
        _mm256_storeu_si256((__m256i *)&out[32],  v4);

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

        __m256i v0 = _mm256_set1_epi64x((int64_t) safe_load_u64(w0, k, kc_rem, 0xAA));
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) safe_load_u64(w1, k, kc_rem, 0xAA)), 0x0C);
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) safe_load_u64(w2, k, kc_rem, 0xAA)), 0x30);
        v0 = _mm256_blend_epi32(v0, _mm256_set1_epi64x((int64_t) safe_load_u64(w3, k, kc_rem, 0xAA)), 0xC0);
        __m256i v4 = _mm256_set1_epi64x((int64_t) safe_load_u64(w4, k, kc_rem, 0xAA));
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) safe_load_u64(w5, k, kc_rem, 0xAA)), 0x0C);
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) safe_load_u64(w6, k, kc_rem, 0xAA)), 0x30);
        v4 = _mm256_blend_epi32(v4, _mm256_set1_epi64x((int64_t) safe_load_u64(w7, k, kc_rem, 0xAA)), 0xC0);

        w0 += k;
        w1 += k;
        w2 += k;
        w3 += k;
        w4 += k;
        w5 += k;
        w6 += k;
        w7 += k;

        vacc0 = _mm256_add_epi64(vacc0, _mm256_sad_epu8(xnn_crumbsum(v0, vlut, vnibble_mask), vzero));
        vacc4 = _mm256_add_epi64(vacc4, _mm256_sad_epu8(xnn_crumbsum(v4, vlut, vnibble_mask), vzero));
        v0 = xnn_packed2planar(v0, vshuffle, vmask6, vmask12, vxor);
        v4 = xnn_packed2planar(v4, vshuffle, vmask6, vmask12, vxor);

        _mm256_storeu_si256((__m256i *)&out[0],  v0);
        _mm256_storeu_si256((__m256i *)&out[32],  v4);

        out += 64;
      }

      __m256i vksum0 = _mm256_hadd_epi32(vacc0, vacc4);
      vksum0 = _mm256_permute4x64_epi64(vksum0, _MM_SHUFFLE(3, 1, 2, 0));
      vksum0 = _mm256_mullo_epi32(_mm256_sub_epi32(vksum0, vksum_bias), vzeropoint);
      __m256i vpack0 =  _mm256_loadu_si256((const __m256i*) (packed_b + 0));
      vpack0 = _mm256_sub_epi32(vpack0, vksum0);
      _mm256_storeu_si256((__m256i *) (packed_b + 0), vpack0);

      out = (int8_t*) ((uintptr_t) out + extra_bytes);
    }

    weights = (const uint8_t*)((intptr_t) weights + nc * row_stride);
  } while (--g != 0);
}
