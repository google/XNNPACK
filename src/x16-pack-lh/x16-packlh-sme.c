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

#if !defined(__APPLE__)
static void xnn_x16_packlh_neon(size_t m, size_t k, size_t m_step,
                                const uint8_t* lhs_ptr, size_t lhs_stride,
                                uint8_t* dst_base) {
  const size_t k_padded = (k + 1) & ~(size_t)1;
  const size_t m_step_bytes = m_step * sizeof(uint32_t);
  const uint8x16_t vzero_u8 = vdupq_n_u8(0);
  const uint32x4_t vzero = vdupq_n_u32(0);

  for (size_t i_m = 0; i_m < m; i_m += m_step) {
    const size_t valid_rows = m - i_m < m_step ? m - i_m : m_step;
    const uint8_t* lhs_blk = lhs_ptr + i_m * lhs_stride;
    uint8_t* dst_blk = dst_base + i_m * k_padded * sizeof(uint16_t);
    size_t k_idx = 0;

    for (; k_idx + 8 <= k; k_idx += 8) {
      uint8_t* d_base = dst_blk + (k_idx / 2) * m_step_bytes;
      const uint8_t* src = lhs_blk + k_idx * sizeof(uint16_t);
      size_t r = 0;
      for (; r + 4 <= valid_rows; r += 4) {
        const uint32x4_t v0 =
            vreinterpretq_u32_u8(vld1q_u8(src + 0 * lhs_stride));
        const uint32x4_t v1 =
            vreinterpretq_u32_u8(vld1q_u8(src + 1 * lhs_stride));
        const uint32x4_t v2 =
            vreinterpretq_u32_u8(vld1q_u8(src + 2 * lhs_stride));
        const uint32x4_t v3 =
            vreinterpretq_u32_u8(vld1q_u8(src + 3 * lhs_stride));
        src += 4 * lhs_stride;
        const uint32x4_t t0 = vtrn1q_u32(v0, v1);
        const uint32x4_t t1 = vtrn2q_u32(v0, v1);
        const uint32x4_t t2 = vtrn1q_u32(v2, v3);
        const uint32x4_t t3 = vtrn2q_u32(v2, v3);
        uint8_t* d = d_base + r * sizeof(uint32_t);
        vst1q_u8(d + 0 * m_step_bytes,
                 vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0),
                                                 vreinterpretq_u64_u32(t2))));
        vst1q_u8(d + 1 * m_step_bytes,
                 vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1),
                                                 vreinterpretq_u64_u32(t3))));
        vst1q_u8(d + 2 * m_step_bytes,
                 vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0),
                                                 vreinterpretq_u64_u32(t2))));
        vst1q_u8(d + 3 * m_step_bytes,
                 vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1),
                                                 vreinterpretq_u64_u32(t3))));
      }
      if (r < valid_rows) {
        const size_t rem = valid_rows - r;
        const uint32x4_t v0 =
            vreinterpretq_u32_u8(vld1q_u8(src + 0 * lhs_stride));
        const uint32x4_t v1 =
            rem > 1 ? vreinterpretq_u32_u8(vld1q_u8(src + 1 * lhs_stride))
                    : vzero;
        const uint32x4_t v2 =
            rem > 2 ? vreinterpretq_u32_u8(vld1q_u8(src + 2 * lhs_stride))
                    : vzero;
        const uint32x4_t t0 = vtrn1q_u32(v0, v1);
        const uint32x4_t t1 = vtrn2q_u32(v0, v1);
        const uint32x4_t t2 = vtrn1q_u32(v2, vzero);
        const uint32x4_t t3 = vtrn2q_u32(v2, vzero);
        uint8_t* d = d_base + r * sizeof(uint32_t);
        vst1q_u8(d + 0 * m_step_bytes,
                 vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0),
                                                 vreinterpretq_u64_u32(t2))));
        vst1q_u8(d + 1 * m_step_bytes,
                 vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1),
                                                 vreinterpretq_u64_u32(t3))));
        vst1q_u8(d + 2 * m_step_bytes,
                 vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0),
                                                 vreinterpretq_u64_u32(t2))));
        vst1q_u8(d + 3 * m_step_bytes,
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

    for (; k_idx + 2 <= k; k_idx += 2) {
      uint8_t* d = dst_blk + (k_idx / 2) * m_step_bytes;
      const uint8_t* src = lhs_blk + k_idx * sizeof(uint16_t);
      for (size_t r = 0; r < valid_rows; ++r) {
        memcpy(d + r * sizeof(uint32_t), src + r * lhs_stride,
               sizeof(uint32_t));
      }
      if (valid_rows < m_step) {
        memset(d + valid_rows * sizeof(uint32_t), 0,
               (m_step - valid_rows) * sizeof(uint32_t));
      }
    }

    if (k_idx < k) {
      uint8_t* d = dst_blk + (k_idx / 2) * m_step_bytes;
      const uint8_t* src = lhs_blk + k_idx * sizeof(uint16_t);
      for (size_t r = 0; r < valid_rows; ++r) {
        uint16_t u16;
        memcpy(&u16, src + r * lhs_stride, sizeof(uint16_t));
        uint32_t u32 = (uint32_t)u16;
        memcpy(d + r * sizeof(uint32_t), &u32, sizeof(uint32_t));
      }
      if (valid_rows < m_step) {
        memset(d + valid_rows * sizeof(uint32_t), 0,
               (m_step - valid_rows) * sizeof(uint32_t));
      }
    }
  }
}
#endif

__arm_locally_streaming __arm_new("za") static __attribute__((noinline)) void
xnn_x16_packlh_sme_2vl(size_t m, size_t k, const uint8_t* lhs_ptr,
                       size_t lhs_stride, uint8_t* dst_base) {
  const size_t vl = svcntw();
  const size_t m_step = 2 * vl;
  const size_t m_step_bytes = m_step * sizeof(uint32_t);
  const size_t k_padded = (k + 1) & ~(size_t)1;
  const svbool_t pg16 = svptrue_b16();
  const svbool_t pg32 = svptrue_b32();

  for (size_t i_m = 0; i_m < m; i_m += m_step) {
    const size_t valid_rows = m - i_m < m_step ? m - i_m : m_step;
    uint8_t* dst_blk = dst_base + i_m * k_padded * sizeof(uint16_t);
    size_t k_idx = 0;

    if (XNN_LIKELY(valid_rows == m_step)) {
      for (; k_idx + 8 * vl <= k; k_idx += 8 * vl) {
        const size_t kp = k_idx / 2;
        for (size_t p = 0; p < 2; ++p) {
          const uint8_t* rp =
              lhs_ptr + (i_m + p * vl) * lhs_stride + k_idx * sizeof(uint16_t);
          for (size_t r = 0; r < vl; ++r) {
            svld1_hor_za16(0, 2 * r + 0, pg16, rp + 0 * 2 * vl * sizeof(uint16_t));
            svld1_hor_za16(1, 2 * r + 0, pg16, rp + 1 * 2 * vl * sizeof(uint16_t));
            svld1_hor_za16(0, 2 * r + 1, pg16, rp + 2 * 2 * vl * sizeof(uint16_t));
            svld1_hor_za16(1, 2 * r + 1, pg16, rp + 3 * 2 * vl * sizeof(uint16_t));
            rp += lhs_stride;
          }
          uint8_t* out_p = dst_blk + kp * m_step_bytes + p * vl * sizeof(uint32_t);
          for (size_t c = 0; c < vl; ++c) {
            svst1_ver_za32(0, c, pg32, out_p + (0 * vl + c) * m_step_bytes);
            svst1_ver_za32(1, c, pg32, out_p + (1 * vl + c) * m_step_bytes);
            svst1_ver_za32(2, c, pg32, out_p + (2 * vl + c) * m_step_bytes);
            svst1_ver_za32(3, c, pg32, out_p + (3 * vl + c) * m_step_bytes);
          }
        }
      }
    } else {
      svzero_za();
    }

    const size_t rows0 = valid_rows < vl ? valid_rows : vl;
    const size_t rows1 = valid_rows > vl ? valid_rows - vl : 0;
    for (; k_idx < k_padded; k_idx += 4 * vl) {
      const size_t k_rem =
          k > k_idx ? (k - k_idx < 4 * vl ? k - k_idx : 4 * vl) : 0;
      const size_t kp_rem =
          (k_padded - k_idx < 4 * vl ? k_padded - k_idx : 4 * vl) / 2;
      const svbool_t pg16_lo = svwhilelt_b16_u64(0, k_rem);
      const svbool_t pg16_hi = svwhilelt_b16_u64(2 * vl, k_rem);
      const uint8_t* rp0 =
          lhs_ptr + i_m * lhs_stride + k_idx * sizeof(uint16_t);
      for (size_t r = 0; r < rows0; ++r) {
        svld1_hor_za16(0, 2 * r + 0, pg16_lo, rp0);
        if (k_rem > 2 * vl) {
          svld1_hor_za16(1, 2 * r + 0, pg16_hi, rp0 + 2 * vl * sizeof(uint16_t));
        }
        rp0 += lhs_stride;
      }
      if (rows1 > 0) {
        const uint8_t* rp1 =
            lhs_ptr + (i_m + vl) * lhs_stride + k_idx * sizeof(uint16_t);
        for (size_t r = 0; r < rows1; ++r) {
          svld1_hor_za16(0, 2 * r + 1, pg16_lo, rp1);
          if (k_rem > 2 * vl) {
            svld1_hor_za16(1, 2 * r + 1, pg16_hi,
                           rp1 + 2 * vl * sizeof(uint16_t));
          }
          rp1 += lhs_stride;
        }
      }
      const size_t len0 = kp_rem < vl ? kp_rem : vl;
      const size_t len1 = kp_rem > vl ? kp_rem - vl : 0;
      uint8_t* out_ptr = dst_blk + (k_idx / 2) * m_step_bytes;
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

void xnn_x16_pack_lh_ukernel__sme(size_t m, size_t k, size_t mr_packed,
                                  size_t kr, size_t sr, size_t m_idx_start,
                                  const void* XNN_RESTRICT lhs_ptr,
                                  size_t lhs_stride,
                                  void* XNN_RESTRICT lhs_packed) {
  assert(m_idx_start == 0);
  assert(sr == 1);
  assert(mr_packed == 1 || (mr_packed == 2 * svcntsw() && kr == 2));
  (void)m_idx_start;
  (void)kr;
  (void)sr;
  if (XNN_UNLIKELY(m == 0 || k == 0 || mr_packed == 0)) {
    return;
  }
  const uint8_t* lhs = (const uint8_t*)lhs_ptr;
  if (mr_packed == 1) {
    uint8_t* out = (uint8_t*)lhs_packed;
    const size_t row_bytes = k * sizeof(xnn_float16);
    for (size_t row = 0; row < m; ++row) {
      memcpy(out + row * row_bytes, lhs + row * lhs_stride, row_bytes);
    }
    return;
  }
  const size_t m_step = 2 * svcntsw();
#if !defined(__APPLE__)
  if ((m_step & 3) == 0) {
    xnn_x16_packlh_neon(m, k, m_step, lhs, lhs_stride, (uint8_t*)lhs_packed);
    return;
  }
#endif
  (void)m_step;
  xnn_x16_packlh_sme_2vl(m, k, lhs, lhs_stride, (uint8_t*)lhs_packed);
}

size_t xnn_x16_pack_lh_size__sme(size_t m, size_t k, size_t mr_packed,
                                 size_t kr, size_t sr) {
  assert(sr == 1);
  assert(mr_packed == 1 || (mr_packed == 2 * svcntsw() && kr == 2));
  (void)kr;
  (void)sr;
  size_t num_elements;
  size_t packed_size;
  if (mr_packed == 1) {
    if (!xnn_safe_mul(m, k, &num_elements) ||
        !xnn_safe_mul(num_elements, sizeof(xnn_float16), &packed_size)) {
      return SIZE_MAX;
    }
    return packed_size;
  }
  const size_t m_step = 2 * svcntsw();
  size_t m_rounded;
  size_t k_rounded;
  if (!xnn_safe_mul(divide_round_up(m, m_step), m_step, &m_rounded) ||
      !xnn_safe_mul(divide_round_up(k, 2), 2, &k_rounded) ||
      !xnn_safe_mul(m_rounded, k_rounded, &num_elements) ||
      !xnn_safe_mul(num_elements, sizeof(xnn_float16), &packed_size)) {
    return SIZE_MAX;
  }
  return packed_size;
}

size_t xnn_x16_pack_lh_offset__sme(size_t m, size_t k, size_t mr_packed,
                                   size_t kr, size_t sr) {
  assert(sr == 1);
  assert(mr_packed == 1 || (mr_packed == 2 * svcntsw() && kr == 2));
  (void)kr;
  (void)sr;
  size_t num_elements;
  size_t offset;
  if (mr_packed == 1) {
    if (!xnn_safe_mul(m, k, &num_elements) ||
        !xnn_safe_mul(num_elements, sizeof(xnn_float16), &offset)) {
      return SIZE_MAX;
    }
    return offset;
  }
  size_t k_rounded;
  if (!xnn_safe_mul(divide_round_up(k, 2), 2, &k_rounded) ||
      !xnn_safe_mul(m, k_rounded, &num_elements) ||
      !xnn_safe_mul(num_elements, sizeof(xnn_float16), &offset)) {
    return SIZE_MAX;
  }
  return offset;
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
