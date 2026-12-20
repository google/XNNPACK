// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/x8-packw/c4-avxvnni-qc2w.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// 2 bit (qc2w) weight packing for KR=4.  Same layout as kr-avx2-qc2w.c.in but
// for KR=4 a block of 16 crumbs (4 bytes) per row is packed into 4 bytes where
// byte j holds crumbs j, j+4, j+8 and j+12:
//   out[j] = s[j] | s[j+4] << 2 | s[j+8] << 4 | s[j+12] << 6
// Each 32 bit lane holds 1 row, so packed2planar is just a 4x4 crumb transpose
// within each 32 bit lane.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <immintrin.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/packw.h"
#include "src/xnnpack/prefetch.h"
#include "src/xnnpack/unaligned.h"

// Prefetch: PRFM_DIST bytes ahead in the 8 x KR main loop.  Tuned on the
// Gemma 4 shapes: an initial prefetch of each row does not help this kernel.
// QD8 stores unsigned crumbs (raw ^ 2).  Crumbs beyond KC rounded up to 4 are
// padded with raw 2 (unsigned 0).  Crumbs between KC and KC rounded up to 4 are
// raw 0 (unsigned 2).

// Load 'n' bytes from 'address' into a uint32_t, padding the remaining bytes
// with 'pad_value'.  If 'rem' is non-zero, one more byte is loaded, but only
// its low 'rem' crumbs are used and its upper crumbs are replaced by 0.
// This handles KC that is not a multiple of 4 crumbs (a partial last byte).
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

// Sum of (crumb ^ 2) per byte.
// vlut maps a nibble of 2 raw crumbs to the sum of (crumb ^ 2).
static XNN_INTRINSIC
__m256i xnn_crumbsum(const __m256i v, const __m256i vlut, const __m256i vnibble_mask) {
  const __m256i vlo = _mm256_and_si256(v, vnibble_mask);
  const __m256i vhi = _mm256_and_si256(_mm256_srli_epi16(v, 4), vnibble_mask);
  return _mm256_add_epi8(_mm256_shuffle_epi8(vlut, vlo), _mm256_shuffle_epi8(vlut, vhi));
}

// Convert a vector of 8 rows (1 per 32 bit lane) from packed crumbs to 4
// planes: transpose the 4x4 crumbs in each 32 bit lane with 2 delta swaps.
static XNN_INTRINSIC
__m256i xnn_packed2planar(const __m256i v, const __m256i vmask6, const __m256i vmask12, const __m256i vxor) {
  __m256i vt;
  __m256i vx = v;
  vt = _mm256_ternarylogic_epi32(vx, _mm256_srli_epi32(vx, 6), vmask6, 0x28);  // (a ^ b) & c
  vx = _mm256_ternarylogic_epi32(vx, vt, _mm256_slli_epi32(vt, 6), 0x96);      // a ^ b ^ c
  vt = _mm256_ternarylogic_epi32(vx, _mm256_srli_epi32(vx, 12), vmask12, 0x28);
  vx = _mm256_ternarylogic_epi32(vx, vt, _mm256_slli_epi32(vt, 12), 0x96);
  return _mm256_xor_si256(vx, vxor);  // int2 -> uint2
}

void xnn_qd8_qc2w_packw_gemm_goi_ukernel_x64c4__avx256vnni_prfm(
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
  assert(nr == 64);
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

  int8_t* out = (int8_t*) packed_weights;
  const int32_t* b = (const int32_t*) bias;

  const __m256i vlut = _mm256_setr_epi8(
    4, 5, 2, 3, 5, 6, 3, 4, 2, 3, 0, 1, 3, 4, 1, 2,
    4, 5, 2, 3, 5, 6, 3, 4, 2, 3, 0, 1, 3, 4, 1, 2);
  const __m256i vnibble_mask = _mm256_set1_epi8(0x0F);
  const __m256i vmask6 = _mm256_set1_epi32(0x00CC00CC);
  const __m256i vmask12 = _mm256_set1_epi32(0x0000F0F0);
  const __m256i vxor = _mm256_set1_epi8((char) 0xAA);
  const __m256i vone = _mm256_set1_epi8(1);
  const __m256i vzero = _mm256_setzero_si256();
  // ksum = sum(raw ^ 2) - 2 * k4.  Crumbs beyond k4 are unsigned 0.
  const __m256i vksum_bias = _mm256_set1_epi32((int32_t) (2 * k4));
  const __m256i vzeropoint = _mm256_set1_epi32((int32_t) params->input_zero_point);

  do {
    const float* kzp = params->kernel_zero_point;
    const uint8_t* w0 = (const uint8_t*) weights;
    size_t n = nc;
    // NC main loop multiple of 64, then NC remainder (1..63) with w
    // pointers clamped to the last row.
    while (n != 0) {
      const size_t nb = n < 64 ? n : 64;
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
      const uint8_t* w8 = w7 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 8) {
        w8 = w7;
      }
      const uint8_t* w9 = w8 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 9) {
        w9 = w8;
      }
      const uint8_t* w10 = w9 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 10) {
        w10 = w9;
      }
      const uint8_t* w11 = w10 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 11) {
        w11 = w10;
      }
      const uint8_t* w12 = w11 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 12) {
        w12 = w11;
      }
      const uint8_t* w13 = w12 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 13) {
        w13 = w12;
      }
      const uint8_t* w14 = w13 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 14) {
        w14 = w13;
      }
      const uint8_t* w15 = w14 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 15) {
        w15 = w14;
      }
      const uint8_t* w16 = w15 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 16) {
        w16 = w15;
      }
      const uint8_t* w17 = w16 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 17) {
        w17 = w16;
      }
      const uint8_t* w18 = w17 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 18) {
        w18 = w17;
      }
      const uint8_t* w19 = w18 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 19) {
        w19 = w18;
      }
      const uint8_t* w20 = w19 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 20) {
        w20 = w19;
      }
      const uint8_t* w21 = w20 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 21) {
        w21 = w20;
      }
      const uint8_t* w22 = w21 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 22) {
        w22 = w21;
      }
      const uint8_t* w23 = w22 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 23) {
        w23 = w22;
      }
      const uint8_t* w24 = w23 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 24) {
        w24 = w23;
      }
      const uint8_t* w25 = w24 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 25) {
        w25 = w24;
      }
      const uint8_t* w26 = w25 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 26) {
        w26 = w25;
      }
      const uint8_t* w27 = w26 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 27) {
        w27 = w26;
      }
      const uint8_t* w28 = w27 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 28) {
        w28 = w27;
      }
      const uint8_t* w29 = w28 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 29) {
        w29 = w28;
      }
      const uint8_t* w30 = w29 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 30) {
        w30 = w29;
      }
      const uint8_t* w31 = w30 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 31) {
        w31 = w30;
      }
      const uint8_t* w32 = w31 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 32) {
        w32 = w31;
      }
      const uint8_t* w33 = w32 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 33) {
        w33 = w32;
      }
      const uint8_t* w34 = w33 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 34) {
        w34 = w33;
      }
      const uint8_t* w35 = w34 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 35) {
        w35 = w34;
      }
      const uint8_t* w36 = w35 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 36) {
        w36 = w35;
      }
      const uint8_t* w37 = w36 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 37) {
        w37 = w36;
      }
      const uint8_t* w38 = w37 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 38) {
        w38 = w37;
      }
      const uint8_t* w39 = w38 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 39) {
        w39 = w38;
      }
      const uint8_t* w40 = w39 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 40) {
        w40 = w39;
      }
      const uint8_t* w41 = w40 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 41) {
        w41 = w40;
      }
      const uint8_t* w42 = w41 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 42) {
        w42 = w41;
      }
      const uint8_t* w43 = w42 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 43) {
        w43 = w42;
      }
      const uint8_t* w44 = w43 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 44) {
        w44 = w43;
      }
      const uint8_t* w45 = w44 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 45) {
        w45 = w44;
      }
      const uint8_t* w46 = w45 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 46) {
        w46 = w45;
      }
      const uint8_t* w47 = w46 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 47) {
        w47 = w46;
      }
      const uint8_t* w48 = w47 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 48) {
        w48 = w47;
      }
      const uint8_t* w49 = w48 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 49) {
        w49 = w48;
      }
      const uint8_t* w50 = w49 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 50) {
        w50 = w49;
      }
      const uint8_t* w51 = w50 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 51) {
        w51 = w50;
      }
      const uint8_t* w52 = w51 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 52) {
        w52 = w51;
      }
      const uint8_t* w53 = w52 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 53) {
        w53 = w52;
      }
      const uint8_t* w54 = w53 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 54) {
        w54 = w53;
      }
      const uint8_t* w55 = w54 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 55) {
        w55 = w54;
      }
      const uint8_t* w56 = w55 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 56) {
        w56 = w55;
      }
      const uint8_t* w57 = w56 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 57) {
        w57 = w56;
      }
      const uint8_t* w58 = w57 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 58) {
        w58 = w57;
      }
      const uint8_t* w59 = w58 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 59) {
        w59 = w58;
      }
      const uint8_t* w60 = w59 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 60) {
        w60 = w59;
      }
      const uint8_t* w61 = w60 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 61) {
        w61 = w60;
      }
      const uint8_t* w62 = w61 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 62) {
        w62 = w61;
      }
      const uint8_t* w63 = w62 + row_stride;
      if XNN_UNPREDICTABLE(nb <= 63) {
        w63 = w62;
      }

      int32_t* packed_b = (int32_t*) out;
      float* packed_kzp = (float*) (out + 64 * sizeof(int32_t));
      if XNN_LIKELY(nb == 64) {
        if XNN_LIKELY(b != NULL) {
          _mm256_storeu_si256((__m256i*) (packed_b + 0), _mm256_loadu_si256((const __m256i*) (b + 0)));
          _mm256_storeu_si256((__m256i*) (packed_b + 8), _mm256_loadu_si256((const __m256i*) (b + 8)));
          _mm256_storeu_si256((__m256i*) (packed_b + 16), _mm256_loadu_si256((const __m256i*) (b + 16)));
          _mm256_storeu_si256((__m256i*) (packed_b + 24), _mm256_loadu_si256((const __m256i*) (b + 24)));
          _mm256_storeu_si256((__m256i*) (packed_b + 32), _mm256_loadu_si256((const __m256i*) (b + 32)));
          _mm256_storeu_si256((__m256i*) (packed_b + 40), _mm256_loadu_si256((const __m256i*) (b + 40)));
          _mm256_storeu_si256((__m256i*) (packed_b + 48), _mm256_loadu_si256((const __m256i*) (b + 48)));
          _mm256_storeu_si256((__m256i*) (packed_b + 56), _mm256_loadu_si256((const __m256i*) (b + 56)));
        } else {
          _mm256_storeu_si256((__m256i*) (packed_b + 0), vzero);
          _mm256_storeu_si256((__m256i*) (packed_b + 8), vzero);
          _mm256_storeu_si256((__m256i*) (packed_b + 16), vzero);
          _mm256_storeu_si256((__m256i*) (packed_b + 24), vzero);
          _mm256_storeu_si256((__m256i*) (packed_b + 32), vzero);
          _mm256_storeu_si256((__m256i*) (packed_b + 40), vzero);
          _mm256_storeu_si256((__m256i*) (packed_b + 48), vzero);
          _mm256_storeu_si256((__m256i*) (packed_b + 56), vzero);
        }
        if XNN_LIKELY(kzp != NULL) {
          _mm256_storeu_ps(packed_kzp + 0, _mm256_loadu_ps(kzp + 0));
          _mm256_storeu_ps(packed_kzp + 8, _mm256_loadu_ps(kzp + 8));
          _mm256_storeu_ps(packed_kzp + 16, _mm256_loadu_ps(kzp + 16));
          _mm256_storeu_ps(packed_kzp + 24, _mm256_loadu_ps(kzp + 24));
          _mm256_storeu_ps(packed_kzp + 32, _mm256_loadu_ps(kzp + 32));
          _mm256_storeu_ps(packed_kzp + 40, _mm256_loadu_ps(kzp + 40));
          _mm256_storeu_ps(packed_kzp + 48, _mm256_loadu_ps(kzp + 48));
          _mm256_storeu_ps(packed_kzp + 56, _mm256_loadu_ps(kzp + 56));
        } else {
          _mm256_storeu_si256((__m256i*) (packed_kzp + 0), vzero);
          _mm256_storeu_si256((__m256i*) (packed_kzp + 8), vzero);
          _mm256_storeu_si256((__m256i*) (packed_kzp + 16), vzero);
          _mm256_storeu_si256((__m256i*) (packed_kzp + 24), vzero);
          _mm256_storeu_si256((__m256i*) (packed_kzp + 32), vzero);
          _mm256_storeu_si256((__m256i*) (packed_kzp + 40), vzero);
          _mm256_storeu_si256((__m256i*) (packed_kzp + 48), vzero);
          _mm256_storeu_si256((__m256i*) (packed_kzp + 56), vzero);
        }
      } else {
        _mm256_storeu_si256((__m256i*) (packed_b + 0), vzero);
        _mm256_storeu_si256((__m256i*) (packed_b + 8), vzero);
        _mm256_storeu_si256((__m256i*) (packed_b + 16), vzero);
        _mm256_storeu_si256((__m256i*) (packed_b + 24), vzero);
        _mm256_storeu_si256((__m256i*) (packed_b + 32), vzero);
        _mm256_storeu_si256((__m256i*) (packed_b + 40), vzero);
        _mm256_storeu_si256((__m256i*) (packed_b + 48), vzero);
        _mm256_storeu_si256((__m256i*) (packed_b + 56), vzero);
        _mm256_storeu_si256((__m256i*) (packed_kzp + 0), vzero);
        _mm256_storeu_si256((__m256i*) (packed_kzp + 8), vzero);
        _mm256_storeu_si256((__m256i*) (packed_kzp + 16), vzero);
        _mm256_storeu_si256((__m256i*) (packed_kzp + 24), vzero);
        _mm256_storeu_si256((__m256i*) (packed_kzp + 32), vzero);
        _mm256_storeu_si256((__m256i*) (packed_kzp + 40), vzero);
        _mm256_storeu_si256((__m256i*) (packed_kzp + 48), vzero);
        _mm256_storeu_si256((__m256i*) (packed_kzp + 56), vzero);
        if XNN_LIKELY(b != NULL) {
          for (size_t i = 0; i < nb; ++i) {
            packed_b[i] = b[i];
          }
        }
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
      out += 64 * (sizeof(int32_t) + sizeof(float));


      __m256i vacc0 = _mm256_setzero_si256();
      __m256i vacc8 = _mm256_setzero_si256();
      __m256i vacc16 = _mm256_setzero_si256();
      __m256i vacc24 = _mm256_setzero_si256();
      __m256i vacc32 = _mm256_setzero_si256();
      __m256i vacc40 = _mm256_setzero_si256();
      __m256i vacc48 = _mm256_setzero_si256();
      __m256i vacc56 = _mm256_setzero_si256();

      size_t k = kc;
      // KC main loop multiple of 64x32 bytes
      for (; k >= 32; k -= 32) {
        {
          // Transpose 8 rows x 8 KR blocks of 4 bytes.
          const __m256i vr0 = _mm256_loadu_si256((const __m256i*) w0);
          const __m256i vr1 = _mm256_loadu_si256((const __m256i*) w1);
          const __m256i vr2 = _mm256_loadu_si256((const __m256i*) w2);
          const __m256i vr3 = _mm256_loadu_si256((const __m256i*) w3);
          const __m256i vr4 = _mm256_loadu_si256((const __m256i*) w4);
          const __m256i vr5 = _mm256_loadu_si256((const __m256i*) w5);
          const __m256i vr6 = _mm256_loadu_si256((const __m256i*) w6);
          const __m256i vr7 = _mm256_loadu_si256((const __m256i*) w7);
          xnn_prefetch_to_l1((const int8_t*) w0 + 512);
          xnn_prefetch_to_l1((const int8_t*) w1 + 512);
          xnn_prefetch_to_l1((const int8_t*) w2 + 512);
          xnn_prefetch_to_l1((const int8_t*) w3 + 512);
          xnn_prefetch_to_l1((const int8_t*) w4 + 512);
          xnn_prefetch_to_l1((const int8_t*) w5 + 512);
          xnn_prefetch_to_l1((const int8_t*) w6 + 512);
          xnn_prefetch_to_l1((const int8_t*) w7 + 512);
          const __m256i vt0 = _mm256_unpacklo_epi32(vr0, vr1);
          const __m256i vt1 = _mm256_unpackhi_epi32(vr0, vr1);
          const __m256i vt2 = _mm256_unpacklo_epi32(vr2, vr3);
          const __m256i vt3 = _mm256_unpackhi_epi32(vr2, vr3);
          const __m256i vt4 = _mm256_unpacklo_epi32(vr4, vr5);
          const __m256i vt5 = _mm256_unpackhi_epi32(vr4, vr5);
          const __m256i vt6 = _mm256_unpacklo_epi32(vr6, vr7);
          const __m256i vt7 = _mm256_unpackhi_epi32(vr6, vr7);
          const __m256i vu0 = _mm256_unpacklo_epi64(vt0, vt2);
          const __m256i vu1 = _mm256_unpackhi_epi64(vt0, vt2);
          const __m256i vu2 = _mm256_unpacklo_epi64(vt1, vt3);
          const __m256i vu3 = _mm256_unpackhi_epi64(vt1, vt3);
          const __m256i vu4 = _mm256_unpacklo_epi64(vt4, vt6);
          const __m256i vu5 = _mm256_unpackhi_epi64(vt4, vt6);
          const __m256i vu6 = _mm256_unpacklo_epi64(vt5, vt7);
          const __m256i vu7 = _mm256_unpackhi_epi64(vt5, vt7);
          __m256i vb0 = _mm256_permute2x128_si256(vu0, vu4, 0x20);
          __m256i vb4 = _mm256_permute2x128_si256(vu0, vu4, 0x31);
          __m256i vb1 = _mm256_permute2x128_si256(vu1, vu5, 0x20);
          __m256i vb5 = _mm256_permute2x128_si256(vu1, vu5, 0x31);
          __m256i vb2 = _mm256_permute2x128_si256(vu2, vu6, 0x20);
          __m256i vb6 = _mm256_permute2x128_si256(vu2, vu6, 0x31);
          __m256i vb3 = _mm256_permute2x128_si256(vu3, vu7, 0x20);
          __m256i vb7 = _mm256_permute2x128_si256(vu3, vu7, 0x31);

          __m256i vsum = xnn_crumbsum(vb0, vlut, vnibble_mask);
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb1, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb2, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb3, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb4, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb5, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb6, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb7, vlut, vnibble_mask));
          vacc0 = _mm256_dpbusd_epi32(vacc0, vsum, vone);

          vb0 = xnn_packed2planar(vb0, vmask6, vmask12, vxor);
          vb1 = xnn_packed2planar(vb1, vmask6, vmask12, vxor);
          vb2 = xnn_packed2planar(vb2, vmask6, vmask12, vxor);
          vb3 = xnn_packed2planar(vb3, vmask6, vmask12, vxor);
          vb4 = xnn_packed2planar(vb4, vmask6, vmask12, vxor);
          vb5 = xnn_packed2planar(vb5, vmask6, vmask12, vxor);
          vb6 = xnn_packed2planar(vb6, vmask6, vmask12, vxor);
          vb7 = xnn_packed2planar(vb7, vmask6, vmask12, vxor);
          _mm256_storeu_si256((__m256i*) &out[0], vb0);
          _mm256_storeu_si256((__m256i*) &out[256], vb1);
          _mm256_storeu_si256((__m256i*) &out[512], vb2);
          _mm256_storeu_si256((__m256i*) &out[768], vb3);
          _mm256_storeu_si256((__m256i*) &out[1024], vb4);
          _mm256_storeu_si256((__m256i*) &out[1280], vb5);
          _mm256_storeu_si256((__m256i*) &out[1536], vb6);
          _mm256_storeu_si256((__m256i*) &out[1792], vb7);
        }
        {
          // Transpose 8 rows x 8 KR blocks of 4 bytes.
          const __m256i vr0 = _mm256_loadu_si256((const __m256i*) w8);
          const __m256i vr1 = _mm256_loadu_si256((const __m256i*) w9);
          const __m256i vr2 = _mm256_loadu_si256((const __m256i*) w10);
          const __m256i vr3 = _mm256_loadu_si256((const __m256i*) w11);
          const __m256i vr4 = _mm256_loadu_si256((const __m256i*) w12);
          const __m256i vr5 = _mm256_loadu_si256((const __m256i*) w13);
          const __m256i vr6 = _mm256_loadu_si256((const __m256i*) w14);
          const __m256i vr7 = _mm256_loadu_si256((const __m256i*) w15);
          xnn_prefetch_to_l1((const int8_t*) w8 + 512);
          xnn_prefetch_to_l1((const int8_t*) w9 + 512);
          xnn_prefetch_to_l1((const int8_t*) w10 + 512);
          xnn_prefetch_to_l1((const int8_t*) w11 + 512);
          xnn_prefetch_to_l1((const int8_t*) w12 + 512);
          xnn_prefetch_to_l1((const int8_t*) w13 + 512);
          xnn_prefetch_to_l1((const int8_t*) w14 + 512);
          xnn_prefetch_to_l1((const int8_t*) w15 + 512);
          const __m256i vt0 = _mm256_unpacklo_epi32(vr0, vr1);
          const __m256i vt1 = _mm256_unpackhi_epi32(vr0, vr1);
          const __m256i vt2 = _mm256_unpacklo_epi32(vr2, vr3);
          const __m256i vt3 = _mm256_unpackhi_epi32(vr2, vr3);
          const __m256i vt4 = _mm256_unpacklo_epi32(vr4, vr5);
          const __m256i vt5 = _mm256_unpackhi_epi32(vr4, vr5);
          const __m256i vt6 = _mm256_unpacklo_epi32(vr6, vr7);
          const __m256i vt7 = _mm256_unpackhi_epi32(vr6, vr7);
          const __m256i vu0 = _mm256_unpacklo_epi64(vt0, vt2);
          const __m256i vu1 = _mm256_unpackhi_epi64(vt0, vt2);
          const __m256i vu2 = _mm256_unpacklo_epi64(vt1, vt3);
          const __m256i vu3 = _mm256_unpackhi_epi64(vt1, vt3);
          const __m256i vu4 = _mm256_unpacklo_epi64(vt4, vt6);
          const __m256i vu5 = _mm256_unpackhi_epi64(vt4, vt6);
          const __m256i vu6 = _mm256_unpacklo_epi64(vt5, vt7);
          const __m256i vu7 = _mm256_unpackhi_epi64(vt5, vt7);
          __m256i vb0 = _mm256_permute2x128_si256(vu0, vu4, 0x20);
          __m256i vb4 = _mm256_permute2x128_si256(vu0, vu4, 0x31);
          __m256i vb1 = _mm256_permute2x128_si256(vu1, vu5, 0x20);
          __m256i vb5 = _mm256_permute2x128_si256(vu1, vu5, 0x31);
          __m256i vb2 = _mm256_permute2x128_si256(vu2, vu6, 0x20);
          __m256i vb6 = _mm256_permute2x128_si256(vu2, vu6, 0x31);
          __m256i vb3 = _mm256_permute2x128_si256(vu3, vu7, 0x20);
          __m256i vb7 = _mm256_permute2x128_si256(vu3, vu7, 0x31);

          __m256i vsum = xnn_crumbsum(vb0, vlut, vnibble_mask);
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb1, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb2, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb3, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb4, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb5, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb6, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb7, vlut, vnibble_mask));
          vacc8 = _mm256_dpbusd_epi32(vacc8, vsum, vone);

          vb0 = xnn_packed2planar(vb0, vmask6, vmask12, vxor);
          vb1 = xnn_packed2planar(vb1, vmask6, vmask12, vxor);
          vb2 = xnn_packed2planar(vb2, vmask6, vmask12, vxor);
          vb3 = xnn_packed2planar(vb3, vmask6, vmask12, vxor);
          vb4 = xnn_packed2planar(vb4, vmask6, vmask12, vxor);
          vb5 = xnn_packed2planar(vb5, vmask6, vmask12, vxor);
          vb6 = xnn_packed2planar(vb6, vmask6, vmask12, vxor);
          vb7 = xnn_packed2planar(vb7, vmask6, vmask12, vxor);
          _mm256_storeu_si256((__m256i*) &out[32], vb0);
          _mm256_storeu_si256((__m256i*) &out[288], vb1);
          _mm256_storeu_si256((__m256i*) &out[544], vb2);
          _mm256_storeu_si256((__m256i*) &out[800], vb3);
          _mm256_storeu_si256((__m256i*) &out[1056], vb4);
          _mm256_storeu_si256((__m256i*) &out[1312], vb5);
          _mm256_storeu_si256((__m256i*) &out[1568], vb6);
          _mm256_storeu_si256((__m256i*) &out[1824], vb7);
        }
        {
          // Transpose 8 rows x 8 KR blocks of 4 bytes.
          const __m256i vr0 = _mm256_loadu_si256((const __m256i*) w16);
          const __m256i vr1 = _mm256_loadu_si256((const __m256i*) w17);
          const __m256i vr2 = _mm256_loadu_si256((const __m256i*) w18);
          const __m256i vr3 = _mm256_loadu_si256((const __m256i*) w19);
          const __m256i vr4 = _mm256_loadu_si256((const __m256i*) w20);
          const __m256i vr5 = _mm256_loadu_si256((const __m256i*) w21);
          const __m256i vr6 = _mm256_loadu_si256((const __m256i*) w22);
          const __m256i vr7 = _mm256_loadu_si256((const __m256i*) w23);
          xnn_prefetch_to_l1((const int8_t*) w16 + 512);
          xnn_prefetch_to_l1((const int8_t*) w17 + 512);
          xnn_prefetch_to_l1((const int8_t*) w18 + 512);
          xnn_prefetch_to_l1((const int8_t*) w19 + 512);
          xnn_prefetch_to_l1((const int8_t*) w20 + 512);
          xnn_prefetch_to_l1((const int8_t*) w21 + 512);
          xnn_prefetch_to_l1((const int8_t*) w22 + 512);
          xnn_prefetch_to_l1((const int8_t*) w23 + 512);
          const __m256i vt0 = _mm256_unpacklo_epi32(vr0, vr1);
          const __m256i vt1 = _mm256_unpackhi_epi32(vr0, vr1);
          const __m256i vt2 = _mm256_unpacklo_epi32(vr2, vr3);
          const __m256i vt3 = _mm256_unpackhi_epi32(vr2, vr3);
          const __m256i vt4 = _mm256_unpacklo_epi32(vr4, vr5);
          const __m256i vt5 = _mm256_unpackhi_epi32(vr4, vr5);
          const __m256i vt6 = _mm256_unpacklo_epi32(vr6, vr7);
          const __m256i vt7 = _mm256_unpackhi_epi32(vr6, vr7);
          const __m256i vu0 = _mm256_unpacklo_epi64(vt0, vt2);
          const __m256i vu1 = _mm256_unpackhi_epi64(vt0, vt2);
          const __m256i vu2 = _mm256_unpacklo_epi64(vt1, vt3);
          const __m256i vu3 = _mm256_unpackhi_epi64(vt1, vt3);
          const __m256i vu4 = _mm256_unpacklo_epi64(vt4, vt6);
          const __m256i vu5 = _mm256_unpackhi_epi64(vt4, vt6);
          const __m256i vu6 = _mm256_unpacklo_epi64(vt5, vt7);
          const __m256i vu7 = _mm256_unpackhi_epi64(vt5, vt7);
          __m256i vb0 = _mm256_permute2x128_si256(vu0, vu4, 0x20);
          __m256i vb4 = _mm256_permute2x128_si256(vu0, vu4, 0x31);
          __m256i vb1 = _mm256_permute2x128_si256(vu1, vu5, 0x20);
          __m256i vb5 = _mm256_permute2x128_si256(vu1, vu5, 0x31);
          __m256i vb2 = _mm256_permute2x128_si256(vu2, vu6, 0x20);
          __m256i vb6 = _mm256_permute2x128_si256(vu2, vu6, 0x31);
          __m256i vb3 = _mm256_permute2x128_si256(vu3, vu7, 0x20);
          __m256i vb7 = _mm256_permute2x128_si256(vu3, vu7, 0x31);

          __m256i vsum = xnn_crumbsum(vb0, vlut, vnibble_mask);
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb1, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb2, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb3, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb4, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb5, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb6, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb7, vlut, vnibble_mask));
          vacc16 = _mm256_dpbusd_epi32(vacc16, vsum, vone);

          vb0 = xnn_packed2planar(vb0, vmask6, vmask12, vxor);
          vb1 = xnn_packed2planar(vb1, vmask6, vmask12, vxor);
          vb2 = xnn_packed2planar(vb2, vmask6, vmask12, vxor);
          vb3 = xnn_packed2planar(vb3, vmask6, vmask12, vxor);
          vb4 = xnn_packed2planar(vb4, vmask6, vmask12, vxor);
          vb5 = xnn_packed2planar(vb5, vmask6, vmask12, vxor);
          vb6 = xnn_packed2planar(vb6, vmask6, vmask12, vxor);
          vb7 = xnn_packed2planar(vb7, vmask6, vmask12, vxor);
          _mm256_storeu_si256((__m256i*) &out[64], vb0);
          _mm256_storeu_si256((__m256i*) &out[320], vb1);
          _mm256_storeu_si256((__m256i*) &out[576], vb2);
          _mm256_storeu_si256((__m256i*) &out[832], vb3);
          _mm256_storeu_si256((__m256i*) &out[1088], vb4);
          _mm256_storeu_si256((__m256i*) &out[1344], vb5);
          _mm256_storeu_si256((__m256i*) &out[1600], vb6);
          _mm256_storeu_si256((__m256i*) &out[1856], vb7);
        }
        {
          // Transpose 8 rows x 8 KR blocks of 4 bytes.
          const __m256i vr0 = _mm256_loadu_si256((const __m256i*) w24);
          const __m256i vr1 = _mm256_loadu_si256((const __m256i*) w25);
          const __m256i vr2 = _mm256_loadu_si256((const __m256i*) w26);
          const __m256i vr3 = _mm256_loadu_si256((const __m256i*) w27);
          const __m256i vr4 = _mm256_loadu_si256((const __m256i*) w28);
          const __m256i vr5 = _mm256_loadu_si256((const __m256i*) w29);
          const __m256i vr6 = _mm256_loadu_si256((const __m256i*) w30);
          const __m256i vr7 = _mm256_loadu_si256((const __m256i*) w31);
          xnn_prefetch_to_l1((const int8_t*) w24 + 512);
          xnn_prefetch_to_l1((const int8_t*) w25 + 512);
          xnn_prefetch_to_l1((const int8_t*) w26 + 512);
          xnn_prefetch_to_l1((const int8_t*) w27 + 512);
          xnn_prefetch_to_l1((const int8_t*) w28 + 512);
          xnn_prefetch_to_l1((const int8_t*) w29 + 512);
          xnn_prefetch_to_l1((const int8_t*) w30 + 512);
          xnn_prefetch_to_l1((const int8_t*) w31 + 512);
          const __m256i vt0 = _mm256_unpacklo_epi32(vr0, vr1);
          const __m256i vt1 = _mm256_unpackhi_epi32(vr0, vr1);
          const __m256i vt2 = _mm256_unpacklo_epi32(vr2, vr3);
          const __m256i vt3 = _mm256_unpackhi_epi32(vr2, vr3);
          const __m256i vt4 = _mm256_unpacklo_epi32(vr4, vr5);
          const __m256i vt5 = _mm256_unpackhi_epi32(vr4, vr5);
          const __m256i vt6 = _mm256_unpacklo_epi32(vr6, vr7);
          const __m256i vt7 = _mm256_unpackhi_epi32(vr6, vr7);
          const __m256i vu0 = _mm256_unpacklo_epi64(vt0, vt2);
          const __m256i vu1 = _mm256_unpackhi_epi64(vt0, vt2);
          const __m256i vu2 = _mm256_unpacklo_epi64(vt1, vt3);
          const __m256i vu3 = _mm256_unpackhi_epi64(vt1, vt3);
          const __m256i vu4 = _mm256_unpacklo_epi64(vt4, vt6);
          const __m256i vu5 = _mm256_unpackhi_epi64(vt4, vt6);
          const __m256i vu6 = _mm256_unpacklo_epi64(vt5, vt7);
          const __m256i vu7 = _mm256_unpackhi_epi64(vt5, vt7);
          __m256i vb0 = _mm256_permute2x128_si256(vu0, vu4, 0x20);
          __m256i vb4 = _mm256_permute2x128_si256(vu0, vu4, 0x31);
          __m256i vb1 = _mm256_permute2x128_si256(vu1, vu5, 0x20);
          __m256i vb5 = _mm256_permute2x128_si256(vu1, vu5, 0x31);
          __m256i vb2 = _mm256_permute2x128_si256(vu2, vu6, 0x20);
          __m256i vb6 = _mm256_permute2x128_si256(vu2, vu6, 0x31);
          __m256i vb3 = _mm256_permute2x128_si256(vu3, vu7, 0x20);
          __m256i vb7 = _mm256_permute2x128_si256(vu3, vu7, 0x31);

          __m256i vsum = xnn_crumbsum(vb0, vlut, vnibble_mask);
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb1, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb2, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb3, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb4, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb5, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb6, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb7, vlut, vnibble_mask));
          vacc24 = _mm256_dpbusd_epi32(vacc24, vsum, vone);

          vb0 = xnn_packed2planar(vb0, vmask6, vmask12, vxor);
          vb1 = xnn_packed2planar(vb1, vmask6, vmask12, vxor);
          vb2 = xnn_packed2planar(vb2, vmask6, vmask12, vxor);
          vb3 = xnn_packed2planar(vb3, vmask6, vmask12, vxor);
          vb4 = xnn_packed2planar(vb4, vmask6, vmask12, vxor);
          vb5 = xnn_packed2planar(vb5, vmask6, vmask12, vxor);
          vb6 = xnn_packed2planar(vb6, vmask6, vmask12, vxor);
          vb7 = xnn_packed2planar(vb7, vmask6, vmask12, vxor);
          _mm256_storeu_si256((__m256i*) &out[96], vb0);
          _mm256_storeu_si256((__m256i*) &out[352], vb1);
          _mm256_storeu_si256((__m256i*) &out[608], vb2);
          _mm256_storeu_si256((__m256i*) &out[864], vb3);
          _mm256_storeu_si256((__m256i*) &out[1120], vb4);
          _mm256_storeu_si256((__m256i*) &out[1376], vb5);
          _mm256_storeu_si256((__m256i*) &out[1632], vb6);
          _mm256_storeu_si256((__m256i*) &out[1888], vb7);
        }
        {
          // Transpose 8 rows x 8 KR blocks of 4 bytes.
          const __m256i vr0 = _mm256_loadu_si256((const __m256i*) w32);
          const __m256i vr1 = _mm256_loadu_si256((const __m256i*) w33);
          const __m256i vr2 = _mm256_loadu_si256((const __m256i*) w34);
          const __m256i vr3 = _mm256_loadu_si256((const __m256i*) w35);
          const __m256i vr4 = _mm256_loadu_si256((const __m256i*) w36);
          const __m256i vr5 = _mm256_loadu_si256((const __m256i*) w37);
          const __m256i vr6 = _mm256_loadu_si256((const __m256i*) w38);
          const __m256i vr7 = _mm256_loadu_si256((const __m256i*) w39);
          xnn_prefetch_to_l1((const int8_t*) w32 + 512);
          xnn_prefetch_to_l1((const int8_t*) w33 + 512);
          xnn_prefetch_to_l1((const int8_t*) w34 + 512);
          xnn_prefetch_to_l1((const int8_t*) w35 + 512);
          xnn_prefetch_to_l1((const int8_t*) w36 + 512);
          xnn_prefetch_to_l1((const int8_t*) w37 + 512);
          xnn_prefetch_to_l1((const int8_t*) w38 + 512);
          xnn_prefetch_to_l1((const int8_t*) w39 + 512);
          const __m256i vt0 = _mm256_unpacklo_epi32(vr0, vr1);
          const __m256i vt1 = _mm256_unpackhi_epi32(vr0, vr1);
          const __m256i vt2 = _mm256_unpacklo_epi32(vr2, vr3);
          const __m256i vt3 = _mm256_unpackhi_epi32(vr2, vr3);
          const __m256i vt4 = _mm256_unpacklo_epi32(vr4, vr5);
          const __m256i vt5 = _mm256_unpackhi_epi32(vr4, vr5);
          const __m256i vt6 = _mm256_unpacklo_epi32(vr6, vr7);
          const __m256i vt7 = _mm256_unpackhi_epi32(vr6, vr7);
          const __m256i vu0 = _mm256_unpacklo_epi64(vt0, vt2);
          const __m256i vu1 = _mm256_unpackhi_epi64(vt0, vt2);
          const __m256i vu2 = _mm256_unpacklo_epi64(vt1, vt3);
          const __m256i vu3 = _mm256_unpackhi_epi64(vt1, vt3);
          const __m256i vu4 = _mm256_unpacklo_epi64(vt4, vt6);
          const __m256i vu5 = _mm256_unpackhi_epi64(vt4, vt6);
          const __m256i vu6 = _mm256_unpacklo_epi64(vt5, vt7);
          const __m256i vu7 = _mm256_unpackhi_epi64(vt5, vt7);
          __m256i vb0 = _mm256_permute2x128_si256(vu0, vu4, 0x20);
          __m256i vb4 = _mm256_permute2x128_si256(vu0, vu4, 0x31);
          __m256i vb1 = _mm256_permute2x128_si256(vu1, vu5, 0x20);
          __m256i vb5 = _mm256_permute2x128_si256(vu1, vu5, 0x31);
          __m256i vb2 = _mm256_permute2x128_si256(vu2, vu6, 0x20);
          __m256i vb6 = _mm256_permute2x128_si256(vu2, vu6, 0x31);
          __m256i vb3 = _mm256_permute2x128_si256(vu3, vu7, 0x20);
          __m256i vb7 = _mm256_permute2x128_si256(vu3, vu7, 0x31);

          __m256i vsum = xnn_crumbsum(vb0, vlut, vnibble_mask);
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb1, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb2, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb3, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb4, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb5, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb6, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb7, vlut, vnibble_mask));
          vacc32 = _mm256_dpbusd_epi32(vacc32, vsum, vone);

          vb0 = xnn_packed2planar(vb0, vmask6, vmask12, vxor);
          vb1 = xnn_packed2planar(vb1, vmask6, vmask12, vxor);
          vb2 = xnn_packed2planar(vb2, vmask6, vmask12, vxor);
          vb3 = xnn_packed2planar(vb3, vmask6, vmask12, vxor);
          vb4 = xnn_packed2planar(vb4, vmask6, vmask12, vxor);
          vb5 = xnn_packed2planar(vb5, vmask6, vmask12, vxor);
          vb6 = xnn_packed2planar(vb6, vmask6, vmask12, vxor);
          vb7 = xnn_packed2planar(vb7, vmask6, vmask12, vxor);
          _mm256_storeu_si256((__m256i*) &out[128], vb0);
          _mm256_storeu_si256((__m256i*) &out[384], vb1);
          _mm256_storeu_si256((__m256i*) &out[640], vb2);
          _mm256_storeu_si256((__m256i*) &out[896], vb3);
          _mm256_storeu_si256((__m256i*) &out[1152], vb4);
          _mm256_storeu_si256((__m256i*) &out[1408], vb5);
          _mm256_storeu_si256((__m256i*) &out[1664], vb6);
          _mm256_storeu_si256((__m256i*) &out[1920], vb7);
        }
        {
          // Transpose 8 rows x 8 KR blocks of 4 bytes.
          const __m256i vr0 = _mm256_loadu_si256((const __m256i*) w40);
          const __m256i vr1 = _mm256_loadu_si256((const __m256i*) w41);
          const __m256i vr2 = _mm256_loadu_si256((const __m256i*) w42);
          const __m256i vr3 = _mm256_loadu_si256((const __m256i*) w43);
          const __m256i vr4 = _mm256_loadu_si256((const __m256i*) w44);
          const __m256i vr5 = _mm256_loadu_si256((const __m256i*) w45);
          const __m256i vr6 = _mm256_loadu_si256((const __m256i*) w46);
          const __m256i vr7 = _mm256_loadu_si256((const __m256i*) w47);
          xnn_prefetch_to_l1((const int8_t*) w40 + 512);
          xnn_prefetch_to_l1((const int8_t*) w41 + 512);
          xnn_prefetch_to_l1((const int8_t*) w42 + 512);
          xnn_prefetch_to_l1((const int8_t*) w43 + 512);
          xnn_prefetch_to_l1((const int8_t*) w44 + 512);
          xnn_prefetch_to_l1((const int8_t*) w45 + 512);
          xnn_prefetch_to_l1((const int8_t*) w46 + 512);
          xnn_prefetch_to_l1((const int8_t*) w47 + 512);
          const __m256i vt0 = _mm256_unpacklo_epi32(vr0, vr1);
          const __m256i vt1 = _mm256_unpackhi_epi32(vr0, vr1);
          const __m256i vt2 = _mm256_unpacklo_epi32(vr2, vr3);
          const __m256i vt3 = _mm256_unpackhi_epi32(vr2, vr3);
          const __m256i vt4 = _mm256_unpacklo_epi32(vr4, vr5);
          const __m256i vt5 = _mm256_unpackhi_epi32(vr4, vr5);
          const __m256i vt6 = _mm256_unpacklo_epi32(vr6, vr7);
          const __m256i vt7 = _mm256_unpackhi_epi32(vr6, vr7);
          const __m256i vu0 = _mm256_unpacklo_epi64(vt0, vt2);
          const __m256i vu1 = _mm256_unpackhi_epi64(vt0, vt2);
          const __m256i vu2 = _mm256_unpacklo_epi64(vt1, vt3);
          const __m256i vu3 = _mm256_unpackhi_epi64(vt1, vt3);
          const __m256i vu4 = _mm256_unpacklo_epi64(vt4, vt6);
          const __m256i vu5 = _mm256_unpackhi_epi64(vt4, vt6);
          const __m256i vu6 = _mm256_unpacklo_epi64(vt5, vt7);
          const __m256i vu7 = _mm256_unpackhi_epi64(vt5, vt7);
          __m256i vb0 = _mm256_permute2x128_si256(vu0, vu4, 0x20);
          __m256i vb4 = _mm256_permute2x128_si256(vu0, vu4, 0x31);
          __m256i vb1 = _mm256_permute2x128_si256(vu1, vu5, 0x20);
          __m256i vb5 = _mm256_permute2x128_si256(vu1, vu5, 0x31);
          __m256i vb2 = _mm256_permute2x128_si256(vu2, vu6, 0x20);
          __m256i vb6 = _mm256_permute2x128_si256(vu2, vu6, 0x31);
          __m256i vb3 = _mm256_permute2x128_si256(vu3, vu7, 0x20);
          __m256i vb7 = _mm256_permute2x128_si256(vu3, vu7, 0x31);

          __m256i vsum = xnn_crumbsum(vb0, vlut, vnibble_mask);
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb1, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb2, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb3, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb4, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb5, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb6, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb7, vlut, vnibble_mask));
          vacc40 = _mm256_dpbusd_epi32(vacc40, vsum, vone);

          vb0 = xnn_packed2planar(vb0, vmask6, vmask12, vxor);
          vb1 = xnn_packed2planar(vb1, vmask6, vmask12, vxor);
          vb2 = xnn_packed2planar(vb2, vmask6, vmask12, vxor);
          vb3 = xnn_packed2planar(vb3, vmask6, vmask12, vxor);
          vb4 = xnn_packed2planar(vb4, vmask6, vmask12, vxor);
          vb5 = xnn_packed2planar(vb5, vmask6, vmask12, vxor);
          vb6 = xnn_packed2planar(vb6, vmask6, vmask12, vxor);
          vb7 = xnn_packed2planar(vb7, vmask6, vmask12, vxor);
          _mm256_storeu_si256((__m256i*) &out[160], vb0);
          _mm256_storeu_si256((__m256i*) &out[416], vb1);
          _mm256_storeu_si256((__m256i*) &out[672], vb2);
          _mm256_storeu_si256((__m256i*) &out[928], vb3);
          _mm256_storeu_si256((__m256i*) &out[1184], vb4);
          _mm256_storeu_si256((__m256i*) &out[1440], vb5);
          _mm256_storeu_si256((__m256i*) &out[1696], vb6);
          _mm256_storeu_si256((__m256i*) &out[1952], vb7);
        }
        {
          // Transpose 8 rows x 8 KR blocks of 4 bytes.
          const __m256i vr0 = _mm256_loadu_si256((const __m256i*) w48);
          const __m256i vr1 = _mm256_loadu_si256((const __m256i*) w49);
          const __m256i vr2 = _mm256_loadu_si256((const __m256i*) w50);
          const __m256i vr3 = _mm256_loadu_si256((const __m256i*) w51);
          const __m256i vr4 = _mm256_loadu_si256((const __m256i*) w52);
          const __m256i vr5 = _mm256_loadu_si256((const __m256i*) w53);
          const __m256i vr6 = _mm256_loadu_si256((const __m256i*) w54);
          const __m256i vr7 = _mm256_loadu_si256((const __m256i*) w55);
          xnn_prefetch_to_l1((const int8_t*) w48 + 512);
          xnn_prefetch_to_l1((const int8_t*) w49 + 512);
          xnn_prefetch_to_l1((const int8_t*) w50 + 512);
          xnn_prefetch_to_l1((const int8_t*) w51 + 512);
          xnn_prefetch_to_l1((const int8_t*) w52 + 512);
          xnn_prefetch_to_l1((const int8_t*) w53 + 512);
          xnn_prefetch_to_l1((const int8_t*) w54 + 512);
          xnn_prefetch_to_l1((const int8_t*) w55 + 512);
          const __m256i vt0 = _mm256_unpacklo_epi32(vr0, vr1);
          const __m256i vt1 = _mm256_unpackhi_epi32(vr0, vr1);
          const __m256i vt2 = _mm256_unpacklo_epi32(vr2, vr3);
          const __m256i vt3 = _mm256_unpackhi_epi32(vr2, vr3);
          const __m256i vt4 = _mm256_unpacklo_epi32(vr4, vr5);
          const __m256i vt5 = _mm256_unpackhi_epi32(vr4, vr5);
          const __m256i vt6 = _mm256_unpacklo_epi32(vr6, vr7);
          const __m256i vt7 = _mm256_unpackhi_epi32(vr6, vr7);
          const __m256i vu0 = _mm256_unpacklo_epi64(vt0, vt2);
          const __m256i vu1 = _mm256_unpackhi_epi64(vt0, vt2);
          const __m256i vu2 = _mm256_unpacklo_epi64(vt1, vt3);
          const __m256i vu3 = _mm256_unpackhi_epi64(vt1, vt3);
          const __m256i vu4 = _mm256_unpacklo_epi64(vt4, vt6);
          const __m256i vu5 = _mm256_unpackhi_epi64(vt4, vt6);
          const __m256i vu6 = _mm256_unpacklo_epi64(vt5, vt7);
          const __m256i vu7 = _mm256_unpackhi_epi64(vt5, vt7);
          __m256i vb0 = _mm256_permute2x128_si256(vu0, vu4, 0x20);
          __m256i vb4 = _mm256_permute2x128_si256(vu0, vu4, 0x31);
          __m256i vb1 = _mm256_permute2x128_si256(vu1, vu5, 0x20);
          __m256i vb5 = _mm256_permute2x128_si256(vu1, vu5, 0x31);
          __m256i vb2 = _mm256_permute2x128_si256(vu2, vu6, 0x20);
          __m256i vb6 = _mm256_permute2x128_si256(vu2, vu6, 0x31);
          __m256i vb3 = _mm256_permute2x128_si256(vu3, vu7, 0x20);
          __m256i vb7 = _mm256_permute2x128_si256(vu3, vu7, 0x31);

          __m256i vsum = xnn_crumbsum(vb0, vlut, vnibble_mask);
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb1, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb2, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb3, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb4, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb5, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb6, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb7, vlut, vnibble_mask));
          vacc48 = _mm256_dpbusd_epi32(vacc48, vsum, vone);

          vb0 = xnn_packed2planar(vb0, vmask6, vmask12, vxor);
          vb1 = xnn_packed2planar(vb1, vmask6, vmask12, vxor);
          vb2 = xnn_packed2planar(vb2, vmask6, vmask12, vxor);
          vb3 = xnn_packed2planar(vb3, vmask6, vmask12, vxor);
          vb4 = xnn_packed2planar(vb4, vmask6, vmask12, vxor);
          vb5 = xnn_packed2planar(vb5, vmask6, vmask12, vxor);
          vb6 = xnn_packed2planar(vb6, vmask6, vmask12, vxor);
          vb7 = xnn_packed2planar(vb7, vmask6, vmask12, vxor);
          _mm256_storeu_si256((__m256i*) &out[192], vb0);
          _mm256_storeu_si256((__m256i*) &out[448], vb1);
          _mm256_storeu_si256((__m256i*) &out[704], vb2);
          _mm256_storeu_si256((__m256i*) &out[960], vb3);
          _mm256_storeu_si256((__m256i*) &out[1216], vb4);
          _mm256_storeu_si256((__m256i*) &out[1472], vb5);
          _mm256_storeu_si256((__m256i*) &out[1728], vb6);
          _mm256_storeu_si256((__m256i*) &out[1984], vb7);
        }
        {
          // Transpose 8 rows x 8 KR blocks of 4 bytes.
          const __m256i vr0 = _mm256_loadu_si256((const __m256i*) w56);
          const __m256i vr1 = _mm256_loadu_si256((const __m256i*) w57);
          const __m256i vr2 = _mm256_loadu_si256((const __m256i*) w58);
          const __m256i vr3 = _mm256_loadu_si256((const __m256i*) w59);
          const __m256i vr4 = _mm256_loadu_si256((const __m256i*) w60);
          const __m256i vr5 = _mm256_loadu_si256((const __m256i*) w61);
          const __m256i vr6 = _mm256_loadu_si256((const __m256i*) w62);
          const __m256i vr7 = _mm256_loadu_si256((const __m256i*) w63);
          xnn_prefetch_to_l1((const int8_t*) w56 + 512);
          xnn_prefetch_to_l1((const int8_t*) w57 + 512);
          xnn_prefetch_to_l1((const int8_t*) w58 + 512);
          xnn_prefetch_to_l1((const int8_t*) w59 + 512);
          xnn_prefetch_to_l1((const int8_t*) w60 + 512);
          xnn_prefetch_to_l1((const int8_t*) w61 + 512);
          xnn_prefetch_to_l1((const int8_t*) w62 + 512);
          xnn_prefetch_to_l1((const int8_t*) w63 + 512);
          const __m256i vt0 = _mm256_unpacklo_epi32(vr0, vr1);
          const __m256i vt1 = _mm256_unpackhi_epi32(vr0, vr1);
          const __m256i vt2 = _mm256_unpacklo_epi32(vr2, vr3);
          const __m256i vt3 = _mm256_unpackhi_epi32(vr2, vr3);
          const __m256i vt4 = _mm256_unpacklo_epi32(vr4, vr5);
          const __m256i vt5 = _mm256_unpackhi_epi32(vr4, vr5);
          const __m256i vt6 = _mm256_unpacklo_epi32(vr6, vr7);
          const __m256i vt7 = _mm256_unpackhi_epi32(vr6, vr7);
          const __m256i vu0 = _mm256_unpacklo_epi64(vt0, vt2);
          const __m256i vu1 = _mm256_unpackhi_epi64(vt0, vt2);
          const __m256i vu2 = _mm256_unpacklo_epi64(vt1, vt3);
          const __m256i vu3 = _mm256_unpackhi_epi64(vt1, vt3);
          const __m256i vu4 = _mm256_unpacklo_epi64(vt4, vt6);
          const __m256i vu5 = _mm256_unpackhi_epi64(vt4, vt6);
          const __m256i vu6 = _mm256_unpacklo_epi64(vt5, vt7);
          const __m256i vu7 = _mm256_unpackhi_epi64(vt5, vt7);
          __m256i vb0 = _mm256_permute2x128_si256(vu0, vu4, 0x20);
          __m256i vb4 = _mm256_permute2x128_si256(vu0, vu4, 0x31);
          __m256i vb1 = _mm256_permute2x128_si256(vu1, vu5, 0x20);
          __m256i vb5 = _mm256_permute2x128_si256(vu1, vu5, 0x31);
          __m256i vb2 = _mm256_permute2x128_si256(vu2, vu6, 0x20);
          __m256i vb6 = _mm256_permute2x128_si256(vu2, vu6, 0x31);
          __m256i vb3 = _mm256_permute2x128_si256(vu3, vu7, 0x20);
          __m256i vb7 = _mm256_permute2x128_si256(vu3, vu7, 0x31);

          __m256i vsum = xnn_crumbsum(vb0, vlut, vnibble_mask);
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb1, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb2, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb3, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb4, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb5, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb6, vlut, vnibble_mask));
          vsum = _mm256_add_epi8(vsum, xnn_crumbsum(vb7, vlut, vnibble_mask));
          vacc56 = _mm256_dpbusd_epi32(vacc56, vsum, vone);

          vb0 = xnn_packed2planar(vb0, vmask6, vmask12, vxor);
          vb1 = xnn_packed2planar(vb1, vmask6, vmask12, vxor);
          vb2 = xnn_packed2planar(vb2, vmask6, vmask12, vxor);
          vb3 = xnn_packed2planar(vb3, vmask6, vmask12, vxor);
          vb4 = xnn_packed2planar(vb4, vmask6, vmask12, vxor);
          vb5 = xnn_packed2planar(vb5, vmask6, vmask12, vxor);
          vb6 = xnn_packed2planar(vb6, vmask6, vmask12, vxor);
          vb7 = xnn_packed2planar(vb7, vmask6, vmask12, vxor);
          _mm256_storeu_si256((__m256i*) &out[224], vb0);
          _mm256_storeu_si256((__m256i*) &out[480], vb1);
          _mm256_storeu_si256((__m256i*) &out[736], vb2);
          _mm256_storeu_si256((__m256i*) &out[992], vb3);
          _mm256_storeu_si256((__m256i*) &out[1248], vb4);
          _mm256_storeu_si256((__m256i*) &out[1504], vb5);
          _mm256_storeu_si256((__m256i*) &out[1760], vb6);
          _mm256_storeu_si256((__m256i*) &out[2016], vb7);
        }

        w0 += 32;
        w1 += 32;
        w2 += 32;
        w3 += 32;
        w4 += 32;
        w5 += 32;
        w6 += 32;
        w7 += 32;
        w8 += 32;
        w9 += 32;
        w10 += 32;
        w11 += 32;
        w12 += 32;
        w13 += 32;
        w14 += 32;
        w15 += 32;
        w16 += 32;
        w17 += 32;
        w18 += 32;
        w19 += 32;
        w20 += 32;
        w21 += 32;
        w22 += 32;
        w23 += 32;
        w24 += 32;
        w25 += 32;
        w26 += 32;
        w27 += 32;
        w28 += 32;
        w29 += 32;
        w30 += 32;
        w31 += 32;
        w32 += 32;
        w33 += 32;
        w34 += 32;
        w35 += 32;
        w36 += 32;
        w37 += 32;
        w38 += 32;
        w39 += 32;
        w40 += 32;
        w41 += 32;
        w42 += 32;
        w43 += 32;
        w44 += 32;
        w45 += 32;
        w46 += 32;
        w47 += 32;
        w48 += 32;
        w49 += 32;
        w50 += 32;
        w51 += 32;
        w52 += 32;
        w53 += 32;
        w54 += 32;
        w55 += 32;
        w56 += 32;
        w57 += 32;
        w58 += 32;
        w59 += 32;
        w60 += 32;
        w61 += 32;
        w62 += 32;
        w63 += 32;
        out += 2048;
      }

      // KC main loop multiple of 64x4 bytes
      for (; k >= 4; k -= 4) {
        __m256i v0 = _mm256_setr_epi32(
          (int32_t) unaligned_load_u32(w0),
          (int32_t) unaligned_load_u32(w1),
          (int32_t) unaligned_load_u32(w2),
          (int32_t) unaligned_load_u32(w3),
          (int32_t) unaligned_load_u32(w4),
          (int32_t) unaligned_load_u32(w5),
          (int32_t) unaligned_load_u32(w6),
          (int32_t) unaligned_load_u32(w7));
        __m256i v8 = _mm256_setr_epi32(
          (int32_t) unaligned_load_u32(w8),
          (int32_t) unaligned_load_u32(w9),
          (int32_t) unaligned_load_u32(w10),
          (int32_t) unaligned_load_u32(w11),
          (int32_t) unaligned_load_u32(w12),
          (int32_t) unaligned_load_u32(w13),
          (int32_t) unaligned_load_u32(w14),
          (int32_t) unaligned_load_u32(w15));
        __m256i v16 = _mm256_setr_epi32(
          (int32_t) unaligned_load_u32(w16),
          (int32_t) unaligned_load_u32(w17),
          (int32_t) unaligned_load_u32(w18),
          (int32_t) unaligned_load_u32(w19),
          (int32_t) unaligned_load_u32(w20),
          (int32_t) unaligned_load_u32(w21),
          (int32_t) unaligned_load_u32(w22),
          (int32_t) unaligned_load_u32(w23));
        __m256i v24 = _mm256_setr_epi32(
          (int32_t) unaligned_load_u32(w24),
          (int32_t) unaligned_load_u32(w25),
          (int32_t) unaligned_load_u32(w26),
          (int32_t) unaligned_load_u32(w27),
          (int32_t) unaligned_load_u32(w28),
          (int32_t) unaligned_load_u32(w29),
          (int32_t) unaligned_load_u32(w30),
          (int32_t) unaligned_load_u32(w31));
        __m256i v32 = _mm256_setr_epi32(
          (int32_t) unaligned_load_u32(w32),
          (int32_t) unaligned_load_u32(w33),
          (int32_t) unaligned_load_u32(w34),
          (int32_t) unaligned_load_u32(w35),
          (int32_t) unaligned_load_u32(w36),
          (int32_t) unaligned_load_u32(w37),
          (int32_t) unaligned_load_u32(w38),
          (int32_t) unaligned_load_u32(w39));
        __m256i v40 = _mm256_setr_epi32(
          (int32_t) unaligned_load_u32(w40),
          (int32_t) unaligned_load_u32(w41),
          (int32_t) unaligned_load_u32(w42),
          (int32_t) unaligned_load_u32(w43),
          (int32_t) unaligned_load_u32(w44),
          (int32_t) unaligned_load_u32(w45),
          (int32_t) unaligned_load_u32(w46),
          (int32_t) unaligned_load_u32(w47));
        __m256i v48 = _mm256_setr_epi32(
          (int32_t) unaligned_load_u32(w48),
          (int32_t) unaligned_load_u32(w49),
          (int32_t) unaligned_load_u32(w50),
          (int32_t) unaligned_load_u32(w51),
          (int32_t) unaligned_load_u32(w52),
          (int32_t) unaligned_load_u32(w53),
          (int32_t) unaligned_load_u32(w54),
          (int32_t) unaligned_load_u32(w55));
        __m256i v56 = _mm256_setr_epi32(
          (int32_t) unaligned_load_u32(w56),
          (int32_t) unaligned_load_u32(w57),
          (int32_t) unaligned_load_u32(w58),
          (int32_t) unaligned_load_u32(w59),
          (int32_t) unaligned_load_u32(w60),
          (int32_t) unaligned_load_u32(w61),
          (int32_t) unaligned_load_u32(w62),
          (int32_t) unaligned_load_u32(w63));
        vacc0 = _mm256_dpbusd_epi32(vacc0, xnn_crumbsum(v0, vlut, vnibble_mask), vone);
        vacc8 = _mm256_dpbusd_epi32(vacc8, xnn_crumbsum(v8, vlut, vnibble_mask), vone);
        vacc16 = _mm256_dpbusd_epi32(vacc16, xnn_crumbsum(v16, vlut, vnibble_mask), vone);
        vacc24 = _mm256_dpbusd_epi32(vacc24, xnn_crumbsum(v24, vlut, vnibble_mask), vone);
        vacc32 = _mm256_dpbusd_epi32(vacc32, xnn_crumbsum(v32, vlut, vnibble_mask), vone);
        vacc40 = _mm256_dpbusd_epi32(vacc40, xnn_crumbsum(v40, vlut, vnibble_mask), vone);
        vacc48 = _mm256_dpbusd_epi32(vacc48, xnn_crumbsum(v48, vlut, vnibble_mask), vone);
        vacc56 = _mm256_dpbusd_epi32(vacc56, xnn_crumbsum(v56, vlut, vnibble_mask), vone);
        v0 = xnn_packed2planar(v0, vmask6, vmask12, vxor);
        v8 = xnn_packed2planar(v8, vmask6, vmask12, vxor);
        v16 = xnn_packed2planar(v16, vmask6, vmask12, vxor);
        v24 = xnn_packed2planar(v24, vmask6, vmask12, vxor);
        v32 = xnn_packed2planar(v32, vmask6, vmask12, vxor);
        v40 = xnn_packed2planar(v40, vmask6, vmask12, vxor);
        v48 = xnn_packed2planar(v48, vmask6, vmask12, vxor);
        v56 = xnn_packed2planar(v56, vmask6, vmask12, vxor);
        _mm256_storeu_si256((__m256i*) &out[0], v0);
        _mm256_storeu_si256((__m256i*) &out[32], v8);
        _mm256_storeu_si256((__m256i*) &out[64], v16);
        _mm256_storeu_si256((__m256i*) &out[96], v24);
        _mm256_storeu_si256((__m256i*) &out[128], v32);
        _mm256_storeu_si256((__m256i*) &out[160], v40);
        _mm256_storeu_si256((__m256i*) &out[192], v48);
        _mm256_storeu_si256((__m256i*) &out[224], v56);

        w0 += 4;
        w1 += 4;
        w2 += 4;
        w3 += 4;
        w4 += 4;
        w5 += 4;
        w6 += 4;
        w7 += 4;
        w8 += 4;
        w9 += 4;
        w10 += 4;
        w11 += 4;
        w12 += 4;
        w13 += 4;
        w14 += 4;
        w15 += 4;
        w16 += 4;
        w17 += 4;
        w18 += 4;
        w19 += 4;
        w20 += 4;
        w21 += 4;
        w22 += 4;
        w23 += 4;
        w24 += 4;
        w25 += 4;
        w26 += 4;
        w27 += 4;
        w28 += 4;
        w29 += 4;
        w30 += 4;
        w31 += 4;
        w32 += 4;
        w33 += 4;
        w34 += 4;
        w35 += 4;
        w36 += 4;
        w37 += 4;
        w38 += 4;
        w39 += 4;
        w40 += 4;
        w41 += 4;
        w42 += 4;
        w43 += 4;
        w44 += 4;
        w45 += 4;
        w46 += 4;
        w47 += 4;
        w48 += 4;
        w49 += 4;
        w50 += 4;
        w51 += 4;
        w52 += 4;
        w53 += 4;
        w54 += 4;
        w55 += 4;
        w56 += 4;
        w57 += 4;
        w58 += 4;
        w59 += 4;
        w60 += 4;
        w61 += 4;
        w62 += 4;
        w63 += 4;
        out += 256;
      }

      // KC remainder of 1..4 bytes, including the partial last byte
      if (k != 0 || kc_rem != 0) {
        assert(k + (kc_rem != 0) >= 1 && k + (kc_rem != 0) <= 4);

        __m256i v0 = _mm256_setr_epi32(
          (int32_t) safe_load_u32(w0, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w1, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w2, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w3, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w4, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w5, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w6, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w7, k, kc_rem, 0xAA));
        __m256i v8 = _mm256_setr_epi32(
          (int32_t) safe_load_u32(w8, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w9, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w10, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w11, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w12, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w13, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w14, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w15, k, kc_rem, 0xAA));
        __m256i v16 = _mm256_setr_epi32(
          (int32_t) safe_load_u32(w16, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w17, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w18, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w19, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w20, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w21, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w22, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w23, k, kc_rem, 0xAA));
        __m256i v24 = _mm256_setr_epi32(
          (int32_t) safe_load_u32(w24, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w25, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w26, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w27, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w28, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w29, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w30, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w31, k, kc_rem, 0xAA));
        __m256i v32 = _mm256_setr_epi32(
          (int32_t) safe_load_u32(w32, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w33, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w34, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w35, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w36, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w37, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w38, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w39, k, kc_rem, 0xAA));
        __m256i v40 = _mm256_setr_epi32(
          (int32_t) safe_load_u32(w40, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w41, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w42, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w43, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w44, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w45, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w46, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w47, k, kc_rem, 0xAA));
        __m256i v48 = _mm256_setr_epi32(
          (int32_t) safe_load_u32(w48, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w49, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w50, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w51, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w52, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w53, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w54, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w55, k, kc_rem, 0xAA));
        __m256i v56 = _mm256_setr_epi32(
          (int32_t) safe_load_u32(w56, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w57, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w58, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w59, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w60, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w61, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w62, k, kc_rem, 0xAA),
          (int32_t) safe_load_u32(w63, k, kc_rem, 0xAA));
        vacc0 = _mm256_dpbusd_epi32(vacc0, xnn_crumbsum(v0, vlut, vnibble_mask), vone);
        vacc8 = _mm256_dpbusd_epi32(vacc8, xnn_crumbsum(v8, vlut, vnibble_mask), vone);
        vacc16 = _mm256_dpbusd_epi32(vacc16, xnn_crumbsum(v16, vlut, vnibble_mask), vone);
        vacc24 = _mm256_dpbusd_epi32(vacc24, xnn_crumbsum(v24, vlut, vnibble_mask), vone);
        vacc32 = _mm256_dpbusd_epi32(vacc32, xnn_crumbsum(v32, vlut, vnibble_mask), vone);
        vacc40 = _mm256_dpbusd_epi32(vacc40, xnn_crumbsum(v40, vlut, vnibble_mask), vone);
        vacc48 = _mm256_dpbusd_epi32(vacc48, xnn_crumbsum(v48, vlut, vnibble_mask), vone);
        vacc56 = _mm256_dpbusd_epi32(vacc56, xnn_crumbsum(v56, vlut, vnibble_mask), vone);
        v0 = xnn_packed2planar(v0, vmask6, vmask12, vxor);
        v8 = xnn_packed2planar(v8, vmask6, vmask12, vxor);
        v16 = xnn_packed2planar(v16, vmask6, vmask12, vxor);
        v24 = xnn_packed2planar(v24, vmask6, vmask12, vxor);
        v32 = xnn_packed2planar(v32, vmask6, vmask12, vxor);
        v40 = xnn_packed2planar(v40, vmask6, vmask12, vxor);
        v48 = xnn_packed2planar(v48, vmask6, vmask12, vxor);
        v56 = xnn_packed2planar(v56, vmask6, vmask12, vxor);
        _mm256_storeu_si256((__m256i*) &out[0], v0);
        _mm256_storeu_si256((__m256i*) &out[32], v8);
        _mm256_storeu_si256((__m256i*) &out[64], v16);
        _mm256_storeu_si256((__m256i*) &out[96], v24);
        _mm256_storeu_si256((__m256i*) &out[128], v32);
        _mm256_storeu_si256((__m256i*) &out[160], v40);
        _mm256_storeu_si256((__m256i*) &out[192], v48);
        _mm256_storeu_si256((__m256i*) &out[224], v56);

        w0 += k;
        w1 += k;
        w2 += k;
        w3 += k;
        w4 += k;
        w5 += k;
        w6 += k;
        w7 += k;
        w8 += k;
        w9 += k;
        w10 += k;
        w11 += k;
        w12 += k;
        w13 += k;
        w14 += k;
        w15 += k;
        w16 += k;
        w17 += k;
        w18 += k;
        w19 += k;
        w20 += k;
        w21 += k;
        w22 += k;
        w23 += k;
        w24 += k;
        w25 += k;
        w26 += k;
        w27 += k;
        w28 += k;
        w29 += k;
        w30 += k;
        w31 += k;
        w32 += k;
        w33 += k;
        w34 += k;
        w35 += k;
        w36 += k;
        w37 += k;
        w38 += k;
        w39 += k;
        w40 += k;
        w41 += k;
        w42 += k;
        w43 += k;
        w44 += k;
        w45 += k;
        w46 += k;
        w47 += k;
        w48 += k;
        w49 += k;
        w50 += k;
        w51 += k;
        w52 += k;
        w53 += k;
        w54 += k;
        w55 += k;
        w56 += k;
        w57 += k;
        w58 += k;
        w59 += k;
        w60 += k;
        w61 += k;
        w62 += k;
        w63 += k;
        out += 256;
      }

      const __m256i vksum0 = _mm256_mullo_epi32(_mm256_sub_epi32(vacc0, vksum_bias), vzeropoint);
      const __m256i vksum8 = _mm256_mullo_epi32(_mm256_sub_epi32(vacc8, vksum_bias), vzeropoint);
      const __m256i vksum16 = _mm256_mullo_epi32(_mm256_sub_epi32(vacc16, vksum_bias), vzeropoint);
      const __m256i vksum24 = _mm256_mullo_epi32(_mm256_sub_epi32(vacc24, vksum_bias), vzeropoint);
      const __m256i vksum32 = _mm256_mullo_epi32(_mm256_sub_epi32(vacc32, vksum_bias), vzeropoint);
      const __m256i vksum40 = _mm256_mullo_epi32(_mm256_sub_epi32(vacc40, vksum_bias), vzeropoint);
      const __m256i vksum48 = _mm256_mullo_epi32(_mm256_sub_epi32(vacc48, vksum_bias), vzeropoint);
      const __m256i vksum56 = _mm256_mullo_epi32(_mm256_sub_epi32(vacc56, vksum_bias), vzeropoint);
      _mm256_storeu_si256((__m256i*) (packed_b + 0), _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*) (packed_b + 0)), vksum0));
      _mm256_storeu_si256((__m256i*) (packed_b + 8), _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*) (packed_b + 8)), vksum8));
      _mm256_storeu_si256((__m256i*) (packed_b + 16), _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*) (packed_b + 16)), vksum16));
      _mm256_storeu_si256((__m256i*) (packed_b + 24), _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*) (packed_b + 24)), vksum24));
      _mm256_storeu_si256((__m256i*) (packed_b + 32), _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*) (packed_b + 32)), vksum32));
      _mm256_storeu_si256((__m256i*) (packed_b + 40), _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*) (packed_b + 40)), vksum40));
      _mm256_storeu_si256((__m256i*) (packed_b + 48), _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*) (packed_b + 48)), vksum48));
      _mm256_storeu_si256((__m256i*) (packed_b + 56), _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*) (packed_b + 56)), vksum56));

      out = (int8_t*) ((uintptr_t) out + extra_bytes);
      w0 = w63 + row_stride - kc;
      n -= nb;
    }

    weights = (const uint8_t*) ((intptr_t) weights + nc * row_stride);
  } while (--g != 0);
}
