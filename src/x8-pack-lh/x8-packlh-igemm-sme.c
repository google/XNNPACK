// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
#include <arm_neon.h>
#include <arm_sme.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/math.h"
#include "src/xnnpack/pack-lh.h"

static void xnn_x8_packlh_igemm_neon(size_t m, size_t kc, size_t ks,
                                     size_t m_step, const void** XNN_RESTRICT a,
                                     size_t a_offset, const void* zero,
                                     uint8_t* dst_base) {
  const size_t k_padded = (kc + 3) & ~(size_t)3;
  const size_t m_step_bytes = m_step * sizeof(uint32_t);
  const uint8x16_t vzero_u8 = vdupq_n_u8(0);
  const uint32x4_t vzero = vdupq_n_u32(0);

  for (size_t i_m = 0; i_m < m; i_m += m_step) {
    const size_t valid_rows = m - i_m < m_step ? m - i_m : m_step;
    for (size_t i_ks = 0; i_ks < ks; ++i_ks) {
      const void** a_ks = a + i_m * ks + i_ks * m_step;
      uint8_t* dst_blk = dst_base;
      dst_base += m_step * k_padded;

      if (kc == 3) {
        for (size_t r = 0; r < valid_rows; ++r) {
          const void* ptr = a_ks[r];
          const uint8_t* row =
              (const uint8_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                             : (uintptr_t)ptr);
          uint32_t u = (uint32_t)row[0] | ((uint32_t)row[1] << 8) |
                       ((uint32_t)row[2] << 16);
          memcpy(dst_blk + r * sizeof(uint32_t), &u, sizeof(uint32_t));
        }
        if (valid_rows < m_step) {
          memset(dst_blk + valid_rows * sizeof(uint32_t), 0,
                 (m_step - valid_rows) * sizeof(uint32_t));
        }
        continue;
      }

      size_t k_idx = 0;
      for (; k_idx + 16 <= kc; k_idx += 16) {
        uint8_t* d_base = dst_blk + (k_idx / 4) * m_step_bytes;
        size_t r = 0;
        for (; r + 4 <= valid_rows; r += 4) {
          const void* p0 = a_ks[r + 0];
          const void* p1 = a_ks[r + 1];
          const void* p2 = a_ks[r + 2];
          const void* p3 = a_ks[r + 3];
          const int8_t* r0 =
              (const int8_t*)((p0 != zero) ? ((uintptr_t)p0 + a_offset)
                                           : (uintptr_t)p0) +
              k_idx;
          const int8_t* r1 =
              (const int8_t*)((p1 != zero) ? ((uintptr_t)p1 + a_offset)
                                           : (uintptr_t)p1) +
              k_idx;
          const int8_t* r2 =
              (const int8_t*)((p2 != zero) ? ((uintptr_t)p2 + a_offset)
                                           : (uintptr_t)p2) +
              k_idx;
          const int8_t* r3 =
              (const int8_t*)((p3 != zero) ? ((uintptr_t)p3 + a_offset)
                                           : (uintptr_t)p3) +
              k_idx;
          const uint32x4_t v0 = vreinterpretq_u32_s8(vld1q_s8(r0));
          const uint32x4_t v1 = vreinterpretq_u32_s8(vld1q_s8(r1));
          const uint32x4_t v2 = vreinterpretq_u32_s8(vld1q_s8(r2));
          const uint32x4_t v3 = vreinterpretq_u32_s8(vld1q_s8(r3));
          const uint32x4_t t0 = vtrn1q_u32(v0, v1);
          const uint32x4_t t1 = vtrn2q_u32(v0, v1);
          const uint32x4_t t2 = vtrn1q_u32(v2, v3);
          const uint32x4_t t3 = vtrn2q_u32(v2, v3);
          uint8_t* d = d_base + r * sizeof(uint32_t);
          vst1q_u8(
              d + 0 * m_step_bytes,
              vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0),
                                              vreinterpretq_u64_u32(t2))));
          vst1q_u8(
              d + 1 * m_step_bytes,
              vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1),
                                              vreinterpretq_u64_u32(t3))));
          vst1q_u8(
              d + 2 * m_step_bytes,
              vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0),
                                              vreinterpretq_u64_u32(t2))));
          vst1q_u8(
              d + 3 * m_step_bytes,
              vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1),
                                              vreinterpretq_u64_u32(t3))));
        }
        if (r < valid_rows) {
          const size_t rem = valid_rows - r;
          const void* p0 = a_ks[r + 0];
          const int8_t* r0 =
              (const int8_t*)((p0 != zero) ? ((uintptr_t)p0 + a_offset)
                                           : (uintptr_t)p0) +
              k_idx;
          const uint32x4_t v0 = vreinterpretq_u32_s8(vld1q_s8(r0));
          uint32x4_t v1 = vzero;
          uint32x4_t v2 = vzero;
          if (rem > 1) {
            const void* p1 = a_ks[r + 1];
            const int8_t* r1 =
                (const int8_t*)((p1 != zero) ? ((uintptr_t)p1 + a_offset)
                                             : (uintptr_t)p1) +
                k_idx;
            v1 = vreinterpretq_u32_s8(vld1q_s8(r1));
          }
          if (rem > 2) {
            const void* p2 = a_ks[r + 2];
            const int8_t* r2 =
                (const int8_t*)((p2 != zero) ? ((uintptr_t)p2 + a_offset)
                                             : (uintptr_t)p2) +
                k_idx;
            v2 = vreinterpretq_u32_s8(vld1q_s8(r2));
          }
          const uint32x4_t t0 = vtrn1q_u32(v0, v1);
          const uint32x4_t t1 = vtrn2q_u32(v0, v1);
          const uint32x4_t t2 = vtrn1q_u32(v2, vzero);
          const uint32x4_t t3 = vtrn2q_u32(v2, vzero);
          uint8_t* d = d_base + r * sizeof(uint32_t);
          vst1q_u8(
              d + 0 * m_step_bytes,
              vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0),
                                              vreinterpretq_u64_u32(t2))));
          vst1q_u8(
              d + 1 * m_step_bytes,
              vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1),
                                              vreinterpretq_u64_u32(t3))));
          vst1q_u8(
              d + 2 * m_step_bytes,
              vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0),
                                              vreinterpretq_u64_u32(t2))));
          vst1q_u8(
              d + 3 * m_step_bytes,
              vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1),
                                              vreinterpretq_u64_u32(t3))));
          r += 4;
        }
        for (; r + 4 <= m_step; r += 4) {
          uint8_t* d = d_base + r * sizeof(uint32_t);
          vst1q_u8(d + 0 * m_step_bytes, vzero_u8);
          vst1q_u8(d + 1 * m_step_bytes, vzero_u8);
          vst1q_u8(d + 2 * m_step_bytes, vzero_u8);
          vst1q_u8(d + 3 * m_step_bytes, vzero_u8);
        }
      }

      for (; k_idx + 4 <= kc; k_idx += 4) {
        uint8_t* d = dst_blk + (k_idx / 4) * m_step_bytes;
        for (size_t r = 0; r < valid_rows; ++r) {
          const void* ptr = a_ks[r];
          const int8_t* row =
              (const int8_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                            : (uintptr_t)ptr) +
              k_idx;
          memcpy(d + r * sizeof(uint32_t), row, sizeof(uint32_t));
        }
        if (valid_rows < m_step) {
          memset(d + valid_rows * sizeof(uint32_t), 0,
                 (m_step - valid_rows) * sizeof(uint32_t));
        }
      }

      if (k_idx < kc) {
        const size_t tail_bytes = kc - k_idx;
        uint8_t* d = dst_blk + (k_idx / 4) * m_step_bytes;
        for (size_t r = 0; r < valid_rows; ++r) {
          const void* ptr = a_ks[r];
          const int8_t* row =
              (const int8_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                            : (uintptr_t)ptr) +
              k_idx;
          uint32_t u = 0;
          memcpy(&u, row, tail_bytes);
          memcpy(d + r * sizeof(uint32_t), &u, sizeof(uint32_t));
        }
        if (valid_rows < m_step) {
          memset(d + valid_rows * sizeof(uint32_t), 0,
                 (m_step - valid_rows) * sizeof(uint32_t));
        }
      }
    }
  }
}

__arm_locally_streaming __arm_new("za") static __attribute__((noinline)) void
xnn_x8_packlh_igemm_sme_2vl(size_t m, size_t kc, size_t ks,
                            const void** XNN_RESTRICT a, size_t a_offset,
                            const void* zero, uint8_t* dst_base) {
  const size_t vl = svcntw();
  const size_t m_step = 2 * vl;
  const size_t m_step_bytes = m_step * sizeof(uint32_t);
  const size_t k_padded = (kc + 3) & ~(size_t)3;
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();

  for (size_t i_m = 0; i_m < m; i_m += m_step) {
    const size_t valid_rows = m - i_m < m_step ? m - i_m : m_step;
    const size_t rows0 = valid_rows < vl ? valid_rows : vl;
    const size_t rows1 = valid_rows > vl ? valid_rows - vl : 0;
    if (XNN_UNLIKELY(valid_rows < m_step)) {
      svzero_za();
    }

    for (size_t i_ks = 0; i_ks < ks; ++i_ks) {
      // Resolve indirection inline on GP registers to avoid SSVE-to-GP stalls.
      const void** a_ks = a + i_m * ks + i_ks * m_step;
      uint8_t* dst_blk = dst_base;
      dst_base += m_step * k_padded;

      size_t k_idx = 0;
      if (XNN_LIKELY(valid_rows == m_step)) {
        for (; k_idx + 16 * vl <= kc; k_idx += 16 * vl) {
          const size_t kp = k_idx / 4;
          for (size_t p = 0; p < 2; ++p) {
            for (size_t r = 0; r < vl; ++r) {
              const void* ptr = a_ks[p * vl + r];
              const int8_t* row =
                  (const int8_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                                : (uintptr_t)ptr) +
                  k_idx;
              svld1_hor_za8(0, 4 * r + 0, pg8, row + 0 * 4 * vl);
              svld1_hor_za8(0, 4 * r + 1, pg8, row + 1 * 4 * vl);
              svld1_hor_za8(0, 4 * r + 2, pg8, row + 2 * 4 * vl);
              svld1_hor_za8(0, 4 * r + 3, pg8, row + 3 * 4 * vl);
            }
            uint8_t* out_p =
                dst_blk + kp * m_step_bytes + p * vl * sizeof(uint32_t);
            for (size_t c = 0; c < vl; ++c) {
              svst1_ver_za32(0, c, pg32, out_p + (0 * vl + c) * m_step_bytes);
              svst1_ver_za32(1, c, pg32, out_p + (1 * vl + c) * m_step_bytes);
              svst1_ver_za32(2, c, pg32, out_p + (2 * vl + c) * m_step_bytes);
              svst1_ver_za32(3, c, pg32, out_p + (3 * vl + c) * m_step_bytes);
            }
          }
        }
      }

      for (; k_idx < k_padded; k_idx += 8 * vl) {
        const size_t k_rem =
            kc > k_idx ? (kc - k_idx < 8 * vl ? kc - k_idx : 8 * vl) : 0;
        const size_t kp_rem =
            (k_padded - k_idx < 8 * vl ? k_padded - k_idx : 8 * vl) / 4;
        const svbool_t pg8_lo = svwhilelt_b8_u64(0, k_rem);
        const svbool_t pg8_hi = svwhilelt_b8_u64(4 * vl, k_rem);
        for (size_t r = 0; r < rows0; ++r) {
          const void* ptr = a_ks[r];
          const int8_t* row =
              (const int8_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                            : (uintptr_t)ptr) +
              k_idx;
          svld1_hor_za8(0, 4 * r + 0, pg8_lo, row);
          if (k_rem > 4 * vl) {
            svld1_hor_za8(0, 4 * r + 1, pg8_hi, row + 4 * vl);
          }
        }
        for (size_t r = 0; r < rows1; ++r) {
          const void* ptr = a_ks[vl + r];
          const int8_t* row =
              (const int8_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                            : (uintptr_t)ptr) +
              k_idx;
          svld1_hor_za8(0, 4 * r + 2, pg8_lo, row);
          if (k_rem > 4 * vl) {
            svld1_hor_za8(0, 4 * r + 3, pg8_hi, row + 4 * vl);
          }
        }
        const size_t len0 = kp_rem < vl ? kp_rem : vl;
        const size_t len1 = kp_rem > vl ? kp_rem - vl : 0;
        uint8_t* out_ptr = dst_blk + (k_idx / 4) * m_step_bytes;
        for (size_t c = 0; c < len0; ++c) {
          svst1_ver_za32(0, c, pg32, out_ptr);
          svst1_ver_za32(2, c, pg32, out_ptr + vl * sizeof(uint32_t));
          out_ptr += m_step_bytes;
        }
        for (size_t c = 0; c < len1; ++c) {
          svst1_ver_za32(1, c, pg32, out_ptr);
          svst1_ver_za32(3, c, pg32, out_ptr + vl * sizeof(uint32_t));
          out_ptr += m_step_bytes;
        }
      }
    }
  }
}

void xnn_x8_pack_lh_ukernel__igemm_sme(size_t m, size_t kc, size_t ks,
                                       size_t mr_packed, size_t kr, size_t sr,
                                       const void** a, size_t a_offset,
                                       const void* zero, void* lhs_packed) {
  assert(kr == 4);
  assert(mr_packed == 0 || mr_packed == 2 * svcntsw());
  (void)mr_packed;
  (void)kr;
  (void)sr;
  if (XNN_UNLIKELY(m == 0 || kc == 0 || ks == 0)) {
    return;
  }
  const size_t m_step = 2 * svcntsw();
  if ((m_step & 3) == 0) {
    xnn_x8_packlh_igemm_neon(m, kc, ks, m_step, a, a_offset, zero,
                             (uint8_t*)lhs_packed);
    return;
  }
  xnn_x8_packlh_igemm_sme_2vl(m, kc, ks, a, a_offset, zero,
                              (uint8_t*)lhs_packed);
}

size_t xnn_x8_pack_lh_size__igemm_sme(size_t m, size_t kc, size_t ks,
                                      size_t mr_packed, size_t kr, size_t sr) {
  assert(kr == 4);
  assert(mr_packed == 0 || mr_packed == 2 * svcntsw());
  (void)mr_packed;
  (void)kr;
  (void)sr;
  const size_t m_step = 2 * svcntsw();
  size_t m_rounded;
  size_t k_rounded;
  size_t m_ks;
  size_t packed_size;
  if (!xnn_safe_mul(divide_round_up(m, m_step), m_step, &m_rounded) ||
      !xnn_safe_mul(divide_round_up(kc, 4), 4, &k_rounded) ||
      !xnn_safe_mul(m_rounded, ks, &m_ks) ||
      !xnn_safe_mul(m_ks, k_rounded, &packed_size)) {
    return SIZE_MAX;
  }
  return packed_size;
}

size_t xnn_x8_pack_lh_offset__igemm_sme(size_t m, size_t kc, size_t ks,
                                        size_t mr_packed, size_t kr,
                                        size_t sr) {
  assert(kr == 4);
  assert(mr_packed == 0 || mr_packed == 2 * svcntsw());
  (void)mr_packed;
  (void)kr;
  (void)sr;
  size_t k_rounded;
  size_t m_ks;
  size_t offset;
  if (!xnn_safe_mul(divide_round_up(kc, 4), 4, &k_rounded) ||
      !xnn_safe_mul(m, ks, &m_ks) ||
      !xnn_safe_mul(m_ks, k_rounded, &offset)) {
    return SIZE_MAX;
  }
  return offset;
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
