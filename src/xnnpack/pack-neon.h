// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_SRC_XNNPACK_PACK_NEON_H_
#define XNNPACK_SRC_XNNPACK_PACK_NEON_H_

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/unaligned.h"

// Builds the vqtbl1q_s8 index vector that shifts the last (k_rem % 16) bytes of
// an overlapping 16-byte load to lane 0 and zero-fills trailing lanes (indices
// >= 16 produce 0 in vqtbl1q_s8).
static XNN_INLINE uint8x16_t xnn_neon_make_tail_tbl_idx_u8(size_t k_rem) {
  if (k_rem == 0 || k_rem == 16) {
    return vdupq_n_u8(0);
  }
  XNN_ALIGN(16)
  static const uint8_t kIota[16] = {
      0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
  };
  const size_t count = k_rem < 16 ? k_rem : k_rem - 16;
  return vaddq_u8(vld1q_u8(kIota), vdupq_n_u8((uint8_t)(16 - count)));
}

// Loads k_rem in [1..15] bytes from each of 4 rows into int8x16_t, zero-padded
// to 16 bytes, via overlapping register loads without stack/memcpy overhead.
static XNN_INLINE void xnn_neon_load_4x16_small_s8(const int8_t* const src[4],
                                                   size_t k_rem,
                                                   int8x16_t out[4]) {
  if (k_rem >= 8) {
    const size_t shift = (16 - k_rem) * 8;
    XNN_PRAGMA_CLANG("clang loop unroll(disable)")
    for (size_t i = 0; i < 4; ++i) {
      const uint64_t lo = unaligned_load_u64(src[i]);
      const uint64_t hi =
          k_rem > 8 ? unaligned_load_u64(src[i] + k_rem - 8) >> shift : 0;
      out[i] =
          vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
    }
  } else if (k_rem >= 4) {
    const size_t shift = (8 - k_rem) * 8;
    XNN_PRAGMA_CLANG("clang loop unroll(disable)")
    for (size_t i = 0; i < 4; ++i) {
      uint64_t lo = unaligned_load_u32(src[i]);
      if (k_rem > 4) {
        lo |= ((uint64_t)(unaligned_load_u32(src[i] + k_rem - 4) >> shift))
              << 32;
      }
      out[i] =
          vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(0)));
    }
  } else {
    XNN_PRAGMA_CLANG("clang loop unroll(disable)")
    for (size_t i = 0; i < 4; ++i) {
      uint64_t lo = k_rem >= 2 ? unaligned_load_u16(src[i]) : 0;
      if (k_rem & 1) {
        lo |= ((uint64_t)(uint8_t)src[i][k_rem - 1]) << ((k_rem - 1) * 8);
      }
      out[i] =
          vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(0)));
    }
  }
}

// Loads k_rem in [1..31] tail bytes ending at row_end for 4 rows, zero-padded
// to 32 bytes. Uses overlapping 16B loads + vqtbl1q_s8 when row_bytes >= 16.
static XNN_INLINE void xnn_neon_load_4x32_tail_s8(
    const int8_t* s0, const int8_t* s1, const int8_t* s2, const int8_t* s3,
    size_t row_bytes, size_t k_rem, uint8x16_t tbl_idx, int8x16_t lo[4],
    int8x16_t hi[4]) {
  const int8_t* const src[4] = {s0, s1, s2, s3};
  if (XNN_UNLIKELY(row_bytes < 16)) {
    xnn_neon_load_4x16_small_s8(src, k_rem, lo);
    for (size_t i = 0; i < 4; ++i) {
      hi[i] = vdupq_n_s8(0);
    }
  } else if (k_rem < 16) {
    const ptrdiff_t off = (ptrdiff_t)k_rem - 16;
    for (size_t i = 0; i < 4; ++i) {
      lo[i] = vqtbl1q_s8(vld1q_s8(src[i] + off), tbl_idx);
      hi[i] = vdupq_n_s8(0);
    }
  } else if (k_rem == 16) {
    for (size_t i = 0; i < 4; ++i) {
      lo[i] = vld1q_s8(src[i]);
      hi[i] = vdupq_n_s8(0);
    }
  } else {
    const ptrdiff_t off = (ptrdiff_t)k_rem - 16;
    for (size_t i = 0; i < 4; ++i) {
      lo[i] = vld1q_s8(src[i]);
      hi[i] = vqtbl1q_s8(vld1q_s8(src[i] + off), tbl_idx);
    }
  }
}

// Interleaves 4 rows x 16 bytes with kr == 4 (4 bytes per row per step) and
// stores 64 contiguous bytes via vst1q_s8_x4. Avoids ST4.4S (which is ~2.5x
// slower on Cortex-A510), preserves sequential 64-byte write-streaming on
// out-of-order cores, and requires only 1-byte destination alignment.
static XNN_INLINE void xnn_neon_store_4x16_k4_s8(int8_t* dst, int8x16_t v0,
                                                 int8x16_t v1, int8x16_t v2,
                                                 int8x16_t v3) {
  const int32x4_t r0 = vreinterpretq_s32_s8(v0);
  const int32x4_t r1 = vreinterpretq_s32_s8(v1);
  const int32x4_t r2 = vreinterpretq_s32_s8(v2);
  const int32x4_t r3 = vreinterpretq_s32_s8(v3);
  const int64x2_t t0 = vreinterpretq_s64_s32(vtrn1q_s32(r0, r1));
  const int64x2_t t1 = vreinterpretq_s64_s32(vtrn2q_s32(r0, r1));
  const int64x2_t t2 = vreinterpretq_s64_s32(vtrn1q_s32(r2, r3));
  const int64x2_t t3 = vreinterpretq_s64_s32(vtrn2q_s32(r2, r3));
  const int8x16x4_t out = {{
      vreinterpretq_s8_s64(vzip1q_s64(t0, t2)),
      vreinterpretq_s8_s64(vzip1q_s64(t1, t3)),
      vreinterpretq_s8_s64(vzip2q_s64(t0, t2)),
      vreinterpretq_s8_s64(vzip2q_s64(t1, t3)),
  }};
  vst1q_s8_x4(dst, out);
}

// Interleaves 4 rows x 16 bytes with kr == 8 (8 bytes per row per step) using
// ST4.2D (vst4q_s64). Requires dst to be 8-byte aligned; beats vst1q_s8_x4 on
// Cortex-A510/A520 and Apple Silicon.
static XNN_INLINE void xnn_neon_store_4x16_k8_s64(int64_t* dst, int8x16_t v0,
                                                  int8x16_t v1, int8x16_t v2,
                                                  int8x16_t v3) {
  const int64x2x4_t t = {{vreinterpretq_s64_s8(v0), vreinterpretq_s64_s8(v1),
                          vreinterpretq_s64_s8(v2), vreinterpretq_s64_s8(v3)}};
  vst4q_s64(dst, t);
}

static XNN_INLINE void xnn_neon_pack_4x32_k4_s8(
    const int8_t* s0, const int8_t* s1, const int8_t* s2, const int8_t* s3,
    int8_t* dst, int16x8_t* a0, int16x8_t* a1, int16x8_t* a2, int16x8_t* a3) {
  const int8x16_t v0a = vld1q_s8(s0), v0b = vld1q_s8(s0 + 16);
  const int8x16_t v1a = vld1q_s8(s1), v1b = vld1q_s8(s1 + 16);
  const int8x16_t v2a = vld1q_s8(s2), v2b = vld1q_s8(s2 + 16);
  const int8x16_t v3a = vld1q_s8(s3), v3b = vld1q_s8(s3 + 16);
  *a0 = vpadalq_s8(vpadalq_s8(*a0, v0a), v0b);
  *a1 = vpadalq_s8(vpadalq_s8(*a1, v1a), v1b);
  *a2 = vpadalq_s8(vpadalq_s8(*a2, v2a), v2b);
  *a3 = vpadalq_s8(vpadalq_s8(*a3, v3a), v3b);
  xnn_neon_store_4x16_k4_s8(dst, v0a, v1a, v2a, v3a);
  xnn_neon_store_4x16_k4_s8(dst + 64, v0b, v1b, v2b, v3b);
}

static XNN_INLINE void xnn_neon_pack_4x32_k8_s64(
    const int8_t* s0, const int8_t* s1, const int8_t* s2, const int8_t* s3,
    int64_t* dst, int16x8_t* a0, int16x8_t* a1, int16x8_t* a2, int16x8_t* a3) {
  const int8x16_t v0a = vld1q_s8(s0), v0b = vld1q_s8(s0 + 16);
  const int8x16_t v1a = vld1q_s8(s1), v1b = vld1q_s8(s1 + 16);
  const int8x16_t v2a = vld1q_s8(s2), v2b = vld1q_s8(s2 + 16);
  const int8x16_t v3a = vld1q_s8(s3), v3b = vld1q_s8(s3 + 16);
  *a0 = vpadalq_s8(vpadalq_s8(*a0, v0a), v0b);
  *a1 = vpadalq_s8(vpadalq_s8(*a1, v1a), v1b);
  *a2 = vpadalq_s8(vpadalq_s8(*a2, v2a), v2b);
  *a3 = vpadalq_s8(vpadalq_s8(*a3, v3a), v3b);
  xnn_neon_store_4x16_k8_s64(dst, v0a, v1a, v2a, v3a);
  xnn_neon_store_4x16_k8_s64(dst + 8, v0b, v1b, v2b, v3b);
}

static XNN_INLINE int32x4_t xnn_neon_reduce_4_s16_to_s32(int16x8_t a0,
                                                         int16x8_t a1,
                                                         int16x8_t a2,
                                                         int16x8_t a3) {
  return vpaddq_s32(vpaddq_s32(vpaddlq_s16(a0), vpaddlq_s16(a1)),
                    vpaddq_s32(vpaddlq_s16(a2), vpaddlq_s16(a3)));
}

static XNN_INLINE void xnn_neon_pack_4x16_k8_strided_s8(
    int8x16_t v0, int8x16_t v1, int8x16_t v2, int8x16_t v3, int8_t* dst0,
    int8_t* dst1, int16x8_t* acc16_01, int16x8_t* acc16_23) {
  const int64x2_t x0 = vreinterpretq_s64_s8(v0);
  const int64x2_t x1 = vreinterpretq_s64_s8(v1);
  const int64x2_t x2 = vreinterpretq_s64_s8(v2);
  const int64x2_t x3 = vreinterpretq_s64_s8(v3);
  const int8x16_t l01 = vreinterpretq_s8_s64(vzip1q_s64(x0, x1));
  const int8x16_t h01 = vreinterpretq_s8_s64(vzip2q_s64(x0, x1));
  const int8x16_t l23 = vreinterpretq_s8_s64(vzip1q_s64(x2, x3));
  const int8x16_t h23 = vreinterpretq_s8_s64(vzip2q_s64(x2, x3));
  *acc16_01 = vpadalq_s8(vpadalq_s8(*acc16_01, l01), h01);
  *acc16_23 = vpadalq_s8(vpadalq_s8(*acc16_23, l23), h23);
  vst1q_s8(dst0 + 0, l01);
  vst1q_s8(dst0 + 16, l23);
  vst1q_s8(dst1 + 0, h01);
  vst1q_s8(dst1 + 16, h23);
}

#endif  // XNN_ARCH_ARM64

#endif  // XNNPACK_SRC_XNNPACK_PACK_NEON_H_
