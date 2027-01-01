// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
#include <arm_neon.h>
#include <arm_sme.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/math.h"
#include "src/xnnpack/pack-lh.h"

#if XNN_COMPILER_HAS_ATTRIBUTE(no_builtin)
#define XNN_NO_MEMSET_BUILTIN __attribute__((no_builtin("memset")))
#else
#define XNN_NO_MEMSET_BUILTIN
#endif

static XNN_INLINE void x8_packlh_neon_transpose_4x4(
    int8x16_t r0, int8x16_t r1, int8x16_t r2, int8x16_t r3,
    int8_t* dst, size_t group_bytes, size_t n_groups) {
  const uint32x4_t v0 = vreinterpretq_u32_s8(r0);
  const uint32x4_t v1 = vreinterpretq_u32_s8(r1);
  const uint32x4_t v2 = vreinterpretq_u32_s8(r2);
  const uint32x4_t v3 = vreinterpretq_u32_s8(r3);
  const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(v0, v1));
  const uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(v0, v1));
  const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(v2, v3));
  const uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(v2, v3));
  vst1q_s8(dst + 0 * group_bytes, vreinterpretq_s8_u64(vtrn1q_u64(t0, t2)));
  if (n_groups > 1) {
    vst1q_s8(dst + 1 * group_bytes, vreinterpretq_s8_u64(vtrn1q_u64(t1, t3)));
    if (n_groups > 2) {
      vst1q_s8(dst + 2 * group_bytes, vreinterpretq_s8_u64(vtrn2q_u64(t0, t2)));
      if (n_groups > 3) {
        vst1q_s8(dst + 3 * group_bytes,
                 vreinterpretq_s8_u64(vtrn2q_u64(t1, t3)));
      }
    }
  }
}

static XNN_INLINE void x8_packlh_neon_transpose_4x2(
    int8x8_t r0, int8x8_t r1, int8x8_t r2, int8x8_t r3,
    int8_t* dst, size_t group_bytes, size_t n_groups) {
  const uint32x2_t v0 = vreinterpret_u32_s8(r0);
  const uint32x2_t v1 = vreinterpret_u32_s8(r1);
  const uint32x2_t v2 = vreinterpret_u32_s8(r2);
  const uint32x2_t v3 = vreinterpret_u32_s8(r3);
  const uint32x2_t a0 = vtrn1_u32(v0, v1);
  const uint32x2_t a1 = vtrn1_u32(v2, v3);
  vst1q_s8(dst + 0 * group_bytes, vreinterpretq_s8_u32(vcombine_u32(a0, a1)));
  if (n_groups > 1) {
    const uint32x2_t b0 = vtrn2_u32(v0, v1);
    const uint32x2_t b1 = vtrn2_u32(v2, v3);
    vst1q_s8(dst + 1 * group_bytes, vreinterpretq_s8_u32(vcombine_u32(b0, b1)));
  }
}

// Packs one block of at most `mr` rows without entering streaming mode.
static XNN_NO_MEMSET_BUILTIN void x8_packlh_neon_block(
    size_t m, size_t k, size_t mr, const int8_t* XNN_RESTRICT lhs,
    size_t lhs_stride, int8_t* XNN_RESTRICT lhs_packed) {
  assert(mr % 4 == 0);
  // Each group holds 4 consecutive bytes from each of the `mr` rows.
  const size_t group_bytes = mr * 4;
  const int8x16_t vzero = vdupq_n_s8(0);
  size_t k_idx = 0;

  if (k >= 16) {
    for (; k_idx + 16 <= k; k_idx += 16) {
      int8_t* dst = lhs_packed + (k_idx / 4) * group_bytes;
      const int8_t* src = lhs + k_idx;
      size_t r = 0;
      for (; r + 4 <= m; r += 4) {
        const int8x16_t r0 = vld1q_s8(src + 0 * lhs_stride);
        const int8x16_t r1 = vld1q_s8(src + 1 * lhs_stride);
        const int8x16_t r2 = vld1q_s8(src + 2 * lhs_stride);
        const int8x16_t r3 = vld1q_s8(src + 3 * lhs_stride);
        src += 4 * lhs_stride;
        x8_packlh_neon_transpose_4x4(r0, r1, r2, r3, dst + r * 4, group_bytes,
                                     4);
      }
      if (r < m) {
        const size_t rem = m - r;
        const int8x16_t r0 = vld1q_s8(src + 0 * lhs_stride);
        const int8x16_t r1 = rem > 1 ? vld1q_s8(src + 1 * lhs_stride) : vzero;
        const int8x16_t r2 = rem > 2 ? vld1q_s8(src + 2 * lhs_stride) : vzero;
        x8_packlh_neon_transpose_4x4(r0, r1, r2, vzero, dst + r * 4,
                                     group_bytes, 4);
        r += 4;
      }
      for (; r < mr; r += 4) {
        int8_t* d = dst + r * 4;
        vst1q_s8(d + 0 * group_bytes, vzero);
        vst1q_s8(d + 1 * group_bytes, vzero);
        vst1q_s8(d + 2 * group_bytes, vzero);
        vst1q_s8(d + 3 * group_bytes, vzero);
      }
    }
    if (k_idx < k) {
      // Overlapped in-bounds 16-byte load at `k - 16`, shifted left and
      // zero-padded via TBL.
      static const uint8_t kShiftMask16[32] = {
          0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,
          11,  12,  13,  14,  15,  255, 255, 255, 255, 255, 255,
          255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
      };
      const size_t k_rem = k - k_idx;
      const size_t n_groups = (k_rem + 3) / 4;
      const uint8x16_t vmask = vld1q_u8(kShiftMask16 + (16 - k_rem));
      int8_t* dst = lhs_packed + (k_idx / 4) * group_bytes;
      const int8_t* src = lhs + (k - 16);
      size_t r = 0;
      for (; r + 4 <= m; r += 4) {
        const int8x16_t r0 = vqtbl1q_s8(vld1q_s8(src + 0 * lhs_stride), vmask);
        const int8x16_t r1 = vqtbl1q_s8(vld1q_s8(src + 1 * lhs_stride), vmask);
        const int8x16_t r2 = vqtbl1q_s8(vld1q_s8(src + 2 * lhs_stride), vmask);
        const int8x16_t r3 = vqtbl1q_s8(vld1q_s8(src + 3 * lhs_stride), vmask);
        src += 4 * lhs_stride;
        x8_packlh_neon_transpose_4x4(r0, r1, r2, r3, dst + r * 4, group_bytes,
                                     n_groups);
      }
      if (r < m) {
        const size_t rem = m - r;
        const int8x16_t r0 = vqtbl1q_s8(vld1q_s8(src + 0 * lhs_stride), vmask);
        const int8x16_t r1 =
            rem > 1 ? vqtbl1q_s8(vld1q_s8(src + 1 * lhs_stride), vmask) : vzero;
        const int8x16_t r2 =
            rem > 2 ? vqtbl1q_s8(vld1q_s8(src + 2 * lhs_stride), vmask) : vzero;
        x8_packlh_neon_transpose_4x4(r0, r1, r2, vzero, dst + r * 4,
                                     group_bytes, n_groups);
        r += 4;
      }
      for (; r < mr; r += 4) {
        int8_t* d = dst + r * 4;
        vst1q_s8(d + 0 * group_bytes, vzero);
        if (n_groups > 1) {
          vst1q_s8(d + 1 * group_bytes, vzero);
          if (n_groups > 2) {
            vst1q_s8(d + 2 * group_bytes, vzero);
            if (n_groups > 3) {
              vst1q_s8(d + 3 * group_bytes, vzero);
            }
          }
        }
      }
    }
    return;
  }

  if (k >= 8) {
    const int8x8_t vzero8 = vdup_n_s8(0);
    {
      int8_t* dst = lhs_packed;
      const int8_t* src = lhs;
      size_t r = 0;
      for (; r + 4 <= m; r += 4) {
        const int8x8_t r0 = vld1_s8(src + 0 * lhs_stride);
        const int8x8_t r1 = vld1_s8(src + 1 * lhs_stride);
        const int8x8_t r2 = vld1_s8(src + 2 * lhs_stride);
        const int8x8_t r3 = vld1_s8(src + 3 * lhs_stride);
        src += 4 * lhs_stride;
        x8_packlh_neon_transpose_4x2(r0, r1, r2, r3, dst + r * 4, group_bytes,
                                     2);
      }
      if (r < m) {
        const size_t rem = m - r;
        const int8x8_t r0 = vld1_s8(src + 0 * lhs_stride);
        const int8x8_t r1 = rem > 1 ? vld1_s8(src + 1 * lhs_stride) : vzero8;
        const int8x8_t r2 = rem > 2 ? vld1_s8(src + 2 * lhs_stride) : vzero8;
        x8_packlh_neon_transpose_4x2(r0, r1, r2, vzero8, dst + r * 4,
                                     group_bytes, 2);
        r += 4;
      }
      for (; r < mr; r += 4) {
        int8_t* d = dst + r * 4;
        vst1q_s8(d + 0 * group_bytes, vzero);
        vst1q_s8(d + 1 * group_bytes, vzero);
      }
    }
    if (k > 8) {
      static const int8_t kShiftMask8[16] = {
          0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1,
      };
      const size_t k_rem = k - 8;
      const size_t n_groups = (k_rem + 3) / 4;
      const int8x8_t vmask = vld1_s8(kShiftMask8 + (8 - k_rem));
      int8_t* dst = lhs_packed + 2 * group_bytes;
      const int8_t* src = lhs + (k - 8);
      size_t r = 0;
      for (; r + 4 <= m; r += 4) {
        const int8x8_t r0 = vtbl1_s8(vld1_s8(src + 0 * lhs_stride), vmask);
        const int8x8_t r1 = vtbl1_s8(vld1_s8(src + 1 * lhs_stride), vmask);
        const int8x8_t r2 = vtbl1_s8(vld1_s8(src + 2 * lhs_stride), vmask);
        const int8x8_t r3 = vtbl1_s8(vld1_s8(src + 3 * lhs_stride), vmask);
        src += 4 * lhs_stride;
        x8_packlh_neon_transpose_4x2(r0, r1, r2, r3, dst + r * 4, group_bytes,
                                     n_groups);
      }
      if (r < m) {
        const size_t rem = m - r;
        const int8x8_t r0 = vtbl1_s8(vld1_s8(src + 0 * lhs_stride), vmask);
        const int8x8_t r1 =
            rem > 1 ? vtbl1_s8(vld1_s8(src + 1 * lhs_stride), vmask) : vzero8;
        const int8x8_t r2 =
            rem > 2 ? vtbl1_s8(vld1_s8(src + 2 * lhs_stride), vmask) : vzero8;
        x8_packlh_neon_transpose_4x2(r0, r1, r2, vzero8, dst + r * 4,
                                     group_bytes, n_groups);
        r += 4;
      }
      for (; r < mr; r += 4) {
        int8_t* d = dst + r * 4;
        vst1q_s8(d + 0 * group_bytes, vzero);
        if (n_groups > 1) {
          vst1q_s8(d + 1 * group_bytes, vzero);
        }
      }
    }
    return;
  }

  if (k >= 4) {
    int8_t* dst = lhs_packed;
    const int8_t* src = lhs;
    for (size_t r = 0; r < m; r++) {
      memcpy(dst + r * 4, src + r * lhs_stride, 4);
    }
    for (size_t r = m; r < mr; r++) {
      int8_t* dz = dst + r * 4;
      dz[0] = 0;
      dz[1] = 0;
      dz[2] = 0;
      dz[3] = 0;
    }
    k_idx = 4;
  }
  if (k_idx < k) {
    const size_t k_rem = k - k_idx;
    int8_t* dst = lhs_packed + (k_idx / 4) * group_bytes;
    const int8_t* src = lhs + k_idx;
    if (k_rem == 1) {
      for (size_t r = 0; r < m; r++) {
        int8_t* d = dst + r * 4;
        d[0] = src[r * lhs_stride];
        d[1] = 0;
        d[2] = 0;
        d[3] = 0;
      }
    } else if (k_rem == 2) {
      for (size_t r = 0; r < m; r++) {
        int8_t* d = dst + r * 4;
        memcpy(d, src + r * lhs_stride, 2);
        d[2] = 0;
        d[3] = 0;
      }
    } else {
      for (size_t r = 0; r < m; r++) {
        int8_t* d = dst + r * 4;
        const int8_t* s = src + r * lhs_stride;
        memcpy(d, s, 2);
        d[2] = s[2];
        d[3] = 0;
      }
    }
    for (size_t r = m; r < mr; r++) {
      int8_t* dz = dst + r * 4;
      dz[0] = 0;
      dz[1] = 0;
      dz[2] = 0;
      dz[3] = 0;
    }
  }
}

size_t xnn_x8_pack_lh_size__sme2(size_t m, size_t k, size_t mr_packed,
                                 size_t kr, size_t sr) {
  assert(kr == 4);
  assert(sr == 1);
  assert(mr_packed == 1 || mr_packed == 2 * svcntsw());
  (void) kr;
  (void) sr;
  const size_t k_align = mr_packed == 1 ? 1 : 4;
  size_t m_rounded;
  size_t k_rounded;
  size_t packed_size;
  if (!xnn_safe_mul(divide_round_up(m, mr_packed), mr_packed, &m_rounded) ||
      !xnn_safe_mul(divide_round_up(k, k_align), k_align, &k_rounded) ||
      !xnn_safe_mul(m_rounded, k_rounded, &packed_size)) {
    return SIZE_MAX;
  }
  return packed_size;
}

size_t xnn_x8_pack_lh_offset__sme2(size_t m, size_t k, size_t mr_packed,
                                   size_t kr, size_t sr) {
  assert(kr == 4);
  assert(sr == 1);
  assert(mr_packed == 1 || mr_packed == 2 * svcntsw());
  (void) kr;
  (void) sr;
  if (mr_packed == 1) {
    return m * k * sizeof(int8_t);
  }
  return m * round_up_po2(k, 4) * sizeof(int8_t);
}

__arm_locally_streaming __arm_new("za")
static void x8_packlh_m_large_sme2_impl(
    size_t m, size_t k,
    const int8_t* XNN_RESTRICT lhs, size_t lhs_stride,
    int8_t* XNN_RESTRICT lhs_packed)
{
  const size_t vl = svcntw();
  const size_t mr2 = 2 * vl;
  const size_t k_rounded_4 = ((k + 3) / 4) * 4;
  const size_t m_rounded_32 = ((m + mr2 - 1) / mr2) * mr2;
  const svbool_t pg_8_all = svptrue_b8();
  const svbool_t pg_32_all = svptrue_b32();
  const svcount_t pcnt_8_all = svptrue_c8();
  const svuint32_t vzero = svdup_n_u32(0);
  const svint8_t vzero_s8 = svdup_n_s8(0);

  for (size_t mr_blk_idx = 0; mr_blk_idx < m_rounded_32; mr_blk_idx += mr2) {
    const size_t valid_rows = (mr_blk_idx + mr2 <= m) ? mr2 : (m - mr_blk_idx);
    const int8_t* lhs_blk = lhs + mr_blk_idx * lhs_stride;
    int8_t* lhs_packed_inc = lhs_packed + mr_blk_idx * k_rounded_4;
    size_t k_idx = 0;

    if (valid_rows <= vl) {
      if (valid_rows < vl) {
        svzero_za();
      }
      for (; k_idx + 8 * vl <= k; k_idx += 8 * vl) {
        const int8_t* src = lhs_blk + k_idx;
        size_t row_idx = 0;
        for (; row_idx + 2 <= valid_rows; row_idx += 2) {
          const int8_t* src1 = src + lhs_stride;
          svint8_t r0_lo = svld1_s8(pg_8_all, src);
          svint8_t r1_lo = svld1_s8(pg_8_all, src1);
          svint8_t r0_hi = svld1_s8(pg_8_all, src + 4 * vl);
          svint8_t r1_hi = svld1_s8(pg_8_all, src1 + 4 * vl);
          src += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_lo, r1_lo)));
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_hi, r1_hi)));
        }
        if (row_idx < valid_rows) {
          svint8_t r0_lo = svld1_s8(pg_8_all, src);
          svint8_t r0_hi = svld1_s8(pg_8_all, src + 4 * vl);
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_lo, vzero_s8)));
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_hi, vzero_s8)));
        }

        for (size_t col = 0; col < vl; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(0, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), vzero, svget4_u32(v0, 1), vzero);
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), vzero, svget4_u32(v0, 3), vzero);
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
        for (size_t col = 0; col < vl; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(1, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), vzero, svget4_u32(v0, 1), vzero);
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), vzero, svget4_u32(v0, 3), vzero);
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
      }

      for (; k_idx + 4 * vl <= k; k_idx += 4 * vl) {
        const int8_t* src = lhs_blk + k_idx;
        size_t row_idx = 0;
        for (; row_idx + 2 <= valid_rows; row_idx += 2) {
          svint8_t r0 = svld1_s8(pg_8_all, src);
          svint8_t r1 = svld1_s8(pg_8_all, src + lhs_stride);
          src += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, r1)));
        }
        if (row_idx < valid_rows) {
          svint8_t r0 = svld1_s8(pg_8_all, src);
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, vzero_s8)));
        }

        for (size_t col = 0; col < vl; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(0, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), vzero, svget4_u32(v0, 1), vzero);
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), vzero, svget4_u32(v0, 3), vzero);
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
      }

      if (k_idx < k_rounded_4) {
        const size_t k_rem = (k > k_idx) ? (k - k_idx) : 0;
        const svbool_t pg = svwhilelt_b8_u64(0, k_rem);
        const size_t n_cols = (k_rounded_4 - k_idx) / 4;

        const int8_t* src = lhs_blk + k_idx;
        size_t row_idx = 0;
        for (; row_idx + 2 <= valid_rows; row_idx += 2) {
          svint8_t r0 = svld1_s8(pg, src);
          svint8_t r1 = svld1_s8(pg, src + lhs_stride);
          src += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, r1)));
        }
        if (row_idx < valid_rows) {
          svint8_t r0 = svld1_s8(pg, src);
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, vzero_s8)));
        }

        size_t col = 0;
        for (; col + 4 <= n_cols; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(0, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), vzero, svget4_u32(v0, 1), vzero);
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), vzero, svget4_u32(v0, 3), vzero);
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
        for (; col + 2 <= n_cols; col += 2) {
          svuint32x2_t v0 = svread_ver_za32_u32_vg2(0, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget2_u32(v0, 0), vzero, svget2_u32(v0, 1), vzero);
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
        }
        if (col < n_cols) {
          svuint32_t v00 = svread_ver_za32_u32_m(svundef_u32(), pg_32_all, 0, (uint32_t) col);
          svst1_s8_x2(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x2(svcreate2_u32(v00, vzero)));
        }
      }
    } else if (XNN_LIKELY(valid_rows == mr2)) {
      for (; k_idx + 8 * vl <= k; k_idx += 8 * vl) {
        const int8_t* src0 = lhs_blk + k_idx;
        const int8_t* src1 = src0 + vl * lhs_stride;
        for (size_t row_idx = 0; row_idx < vl; row_idx += 2) {
          const int8_t* src0_1 = src0 + lhs_stride;
          svint8_t r0_lo = svld1_s8(pg_8_all, src0);
          svint8_t r1_lo = svld1_s8(pg_8_all, src0_1);
          svint8_t r0_hi = svld1_s8(pg_8_all, src0 + 4 * vl);
          svint8_t r1_hi = svld1_s8(pg_8_all, src0_1 + 4 * vl);
          src0 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_lo, r1_lo)));
          svwrite_hor_za32_u32_vg2(2, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_hi, r1_hi)));
        }
        for (size_t row_idx = 0; row_idx < vl; row_idx += 2) {
          const int8_t* src1_1 = src1 + lhs_stride;
          svint8_t r2_lo = svld1_s8(pg_8_all, src1);
          svint8_t r3_lo = svld1_s8(pg_8_all, src1_1);
          svint8_t r2_hi = svld1_s8(pg_8_all, src1 + 4 * vl);
          svint8_t r3_hi = svld1_s8(pg_8_all, src1_1 + 4 * vl);
          src1 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r2_lo, r3_lo)));
          svwrite_hor_za32_u32_vg2(3, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r2_hi, r3_hi)));
        }

        for (size_t col = 0; col < vl; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(0, (uint32_t) col);
          svuint32x4_t v1 = svread_ver_za32_u32_vg4(1, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), svget4_u32(v1, 0), svget4_u32(v0, 1), svget4_u32(v1, 1));
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), svget4_u32(v1, 2), svget4_u32(v0, 3), svget4_u32(v1, 3));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
        for (size_t col = 0; col < vl; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(2, (uint32_t) col);
          svuint32x4_t v1 = svread_ver_za32_u32_vg4(3, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), svget4_u32(v1, 0), svget4_u32(v0, 1), svget4_u32(v1, 1));
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), svget4_u32(v1, 2), svget4_u32(v0, 3), svget4_u32(v1, 3));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
      }

      for (; k_idx + 4 * vl <= k; k_idx += 4 * vl) {
        const int8_t* src0 = lhs_blk + k_idx;
        const int8_t* src1 = src0 + vl * lhs_stride;
        for (size_t row_idx = 0; row_idx < vl; row_idx += 2) {
          svint8_t r0 = svld1_s8(pg_8_all, src0);
          svint8_t r1 = svld1_s8(pg_8_all, src0 + lhs_stride);
          src0 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, r1)));
        }
        for (size_t row_idx = 0; row_idx < vl; row_idx += 2) {
          svint8_t r2 = svld1_s8(pg_8_all, src1);
          svint8_t r3 = svld1_s8(pg_8_all, src1 + lhs_stride);
          src1 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r2, r3)));
        }

        for (size_t col = 0; col < vl; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(0, (uint32_t) col);
          svuint32x4_t v1 = svread_ver_za32_u32_vg4(1, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), svget4_u32(v1, 0), svget4_u32(v0, 1), svget4_u32(v1, 1));
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), svget4_u32(v1, 2), svget4_u32(v0, 3), svget4_u32(v1, 3));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
      }

      if (k_idx < k_rounded_4) {
        const size_t k_rem = (k > k_idx) ? (k - k_idx) : 0;
        const svbool_t pg = svwhilelt_b8_u64(0, k_rem);
        const size_t n_cols = (k_rounded_4 - k_idx) / 4;

        const int8_t* src0 = lhs_blk + k_idx;
        const int8_t* src1 = src0 + vl * lhs_stride;
        for (size_t row_idx = 0; row_idx < vl; row_idx += 2) {
          svint8_t r0 = svld1_s8(pg, src0);
          svint8_t r1 = svld1_s8(pg, src0 + lhs_stride);
          src0 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, r1)));

          svint8_t r2 = svld1_s8(pg, src1);
          svint8_t r3 = svld1_s8(pg, src1 + lhs_stride);
          src1 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r2, r3)));
        }

        size_t col = 0;
        for (; col + 4 <= n_cols; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(0, (uint32_t) col);
          svuint32x4_t v1 = svread_ver_za32_u32_vg4(1, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), svget4_u32(v1, 0), svget4_u32(v0, 1), svget4_u32(v1, 1));
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), svget4_u32(v1, 2), svget4_u32(v0, 3), svget4_u32(v1, 3));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
        for (; col + 2 <= n_cols; col += 2) {
          svuint32x2_t v0 = svread_ver_za32_u32_vg2(0, (uint32_t) col);
          svuint32x2_t v1 = svread_ver_za32_u32_vg2(1, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget2_u32(v0, 0), svget2_u32(v1, 0), svget2_u32(v0, 1), svget2_u32(v1, 1));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
        }
        if (col < n_cols) {
          svuint32_t v00 = svread_ver_za32_u32_m(svundef_u32(), pg_32_all, 0, (uint32_t) col);
          svuint32_t v10 = svread_ver_za32_u32_m(svundef_u32(), pg_32_all, 1, (uint32_t) col);
          svst1_s8_x2(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x2(svcreate2_u32(v00, v10)));
        }
      }
    } else {
      svzero_za();
      const size_t valid_rows_1 = valid_rows - vl;
      for (; k_idx + 8 * vl <= k; k_idx += 8 * vl) {
        const int8_t* src0 = lhs_blk + k_idx;
        for (size_t row_idx = 0; row_idx < vl; row_idx += 2) {
          const int8_t* src0_1 = src0 + lhs_stride;
          svint8_t r0_lo = svld1_s8(pg_8_all, src0);
          svint8_t r1_lo = svld1_s8(pg_8_all, src0_1);
          svint8_t r0_hi = svld1_s8(pg_8_all, src0 + 4 * vl);
          svint8_t r1_hi = svld1_s8(pg_8_all, src0_1 + 4 * vl);
          src0 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_lo, r1_lo)));
          svwrite_hor_za32_u32_vg2(2, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_hi, r1_hi)));
        }
        size_t row_idx = 0;
        for (; row_idx + 2 <= valid_rows_1; row_idx += 2) {
          const int8_t* src0_1 = src0 + lhs_stride;
          svint8_t r0_lo = svld1_s8(pg_8_all, src0);
          svint8_t r1_lo = svld1_s8(pg_8_all, src0_1);
          svint8_t r0_hi = svld1_s8(pg_8_all, src0 + 4 * vl);
          svint8_t r1_hi = svld1_s8(pg_8_all, src0_1 + 4 * vl);
          src0 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_lo, r1_lo)));
          svwrite_hor_za32_u32_vg2(3, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_hi, r1_hi)));
        }
        if (row_idx < valid_rows_1) {
          svint8_t r0_lo = svld1_s8(pg_8_all, src0);
          svint8_t r0_hi = svld1_s8(pg_8_all, src0 + 4 * vl);
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_lo, vzero_s8)));
          svwrite_hor_za32_u32_vg2(3, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0_hi, vzero_s8)));
        }

        for (size_t col = 0; col < vl; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(0, (uint32_t) col);
          svuint32x4_t v1 = svread_ver_za32_u32_vg4(1, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), svget4_u32(v1, 0), svget4_u32(v0, 1), svget4_u32(v1, 1));
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), svget4_u32(v1, 2), svget4_u32(v0, 3), svget4_u32(v1, 3));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
        for (size_t col = 0; col < vl; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(2, (uint32_t) col);
          svuint32x4_t v1 = svread_ver_za32_u32_vg4(3, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), svget4_u32(v1, 0), svget4_u32(v0, 1), svget4_u32(v1, 1));
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), svget4_u32(v1, 2), svget4_u32(v0, 3), svget4_u32(v1, 3));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
      }

      for (; k_idx < k_rounded_4; k_idx += 4 * vl) {
        const size_t k_rem = (k > k_idx) ? (k - k_idx) : 0;
        const svbool_t pg = (k_rem >= 4 * vl) ? pg_8_all : svwhilelt_b8_u64(0, k_rem);
        const size_t n_cols = (k_rounded_4 - k_idx < 4 * vl) ? ((k_rounded_4 - k_idx) / 4) : vl;

        const int8_t* src0 = lhs_blk + k_idx;
        for (size_t row_idx = 0; row_idx < vl; row_idx += 2) {
          svint8_t r0 = svld1_s8(pg, src0);
          svint8_t r1 = svld1_s8(pg, src0 + lhs_stride);
          src0 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(0, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, r1)));
        }
        size_t row_idx = 0;
        for (; row_idx + 2 <= valid_rows_1; row_idx += 2) {
          svint8_t r0 = svld1_s8(pg, src0);
          svint8_t r1 = svld1_s8(pg, src0 + lhs_stride);
          src0 += 2 * lhs_stride;
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, r1)));
        }
        if (row_idx < valid_rows_1) {
          svint8_t r0 = svld1_s8(pg, src0);
          svwrite_hor_za32_u32_vg2(1, (uint32_t) row_idx, svreinterpret_u32_s8_x2(svcreate2_s8(r0, vzero_s8)));
        }

        size_t col = 0;
        for (; col + 4 <= n_cols; col += 4) {
          svuint32x4_t v0 = svread_ver_za32_u32_vg4(0, (uint32_t) col);
          svuint32x4_t v1 = svread_ver_za32_u32_vg4(1, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget4_u32(v0, 0), svget4_u32(v1, 0), svget4_u32(v0, 1), svget4_u32(v1, 1));
          svuint32x4_t comb1 = svcreate4_u32(svget4_u32(v0, 2), svget4_u32(v1, 2), svget4_u32(v0, 3), svget4_u32(v1, 3));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb1));
          lhs_packed_inc += 16 * vl;
        }
        for (; col + 2 <= n_cols; col += 2) {
          svuint32x2_t v0 = svread_ver_za32_u32_vg2(0, (uint32_t) col);
          svuint32x2_t v1 = svread_ver_za32_u32_vg2(1, (uint32_t) col);
          svuint32x4_t comb0 = svcreate4_u32(svget2_u32(v0, 0), svget2_u32(v1, 0), svget2_u32(v0, 1), svget2_u32(v1, 1));
          svst1_s8_x4(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x4(comb0));
          lhs_packed_inc += 16 * vl;
        }
        if (col < n_cols) {
          svuint32_t v00 = svread_ver_za32_u32_m(svundef_u32(), pg_32_all, 0, (uint32_t) col);
          svuint32_t v10 = svread_ver_za32_u32_m(svundef_u32(), pg_32_all, 1, (uint32_t) col);
          svst1_s8_x2(pcnt_8_all, lhs_packed_inc, svreinterpret_s8_u32_x2(svcreate2_u32(v00, v10)));
          lhs_packed_inc += 8 * vl;
        }
      }
    }
  }
}

void xnn_x8_pack_lh_ukernel__sme2(
    size_t m, size_t k, size_t mr, size_t kr, size_t sr, size_t m_idx_start,
    const void* XNN_RESTRICT lhs_ptr, size_t lhs_stride,
    void* XNN_RESTRICT lhs_packed)
{
  const int8_t* lhs = (const int8_t*) lhs_ptr;
  assert(kr == 4);
  assert(sr == 1);
  assert(mr == 1 || mr == 2 * svcntsw());
  assert(m_idx_start == 0);
  (void) kr;
  (void) sr;
  (void) m_idx_start;

  if XNN_UNLIKELY(m == 0 || k == 0) {
    return;
  }
  assert(lhs_stride >= k);

  if (mr == 1) {
    int8_t* out = (int8_t*) lhs_packed;
    for (size_t row = 0; row < m; row++) {
      memcpy(out + row * k, lhs + row * lhs_stride, k * sizeof(int8_t));
    }
  } else if (m <= mr && k <= 64) {
    // A single small block is faster with NEON than entering streaming mode.
    x8_packlh_neon_block(m, k, mr, lhs, lhs_stride, (int8_t*) lhs_packed);
  } else {
    x8_packlh_m_large_sme2_impl(m, k, lhs, lhs_stride, (int8_t*) lhs_packed);
  }
}

#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
