// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
#include <arm_sme.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/math.h"
#include "src/xnnpack/pack-lh.h"

__arm_locally_streaming __arm_new("za") static __attribute__((noinline)) void
xnn_x32_packlh_igemm_sme_2vl(size_t m, size_t kc, size_t ks,
                             const void** XNN_RESTRICT a, size_t a_offset,
                             const void* zero, uint32_t* dst_base) {
  const size_t vl = svcntw();
  const size_t m_step = 2 * vl;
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
      uint32_t* dst_blk = dst_base;
      dst_base += m_step * kc;

      size_t k_idx = 0;
      if (XNN_LIKELY(valid_rows == m_step)) {
        for (; k_idx + 4 * vl <= kc; k_idx += 4 * vl) {
          for (size_t p = 0; p < 2; ++p) {
            for (size_t r = 0; r < vl; ++r) {
              const void* ptr = a_ks[p * vl + r];
              const uint32_t* row =
                  (const uint32_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                                  : (uintptr_t)ptr) +
                  k_idx;
              svld1_hor_za32(0, r, pg32, row + 0 * vl);
              svld1_hor_za32(1, r, pg32, row + 1 * vl);
              svld1_hor_za32(2, r, pg32, row + 2 * vl);
              svld1_hor_za32(3, r, pg32, row + 3 * vl);
            }
            uint32_t* out_p = dst_blk + k_idx * m_step + p * vl;
            for (size_t c = 0; c < vl; ++c) {
              svst1_ver_za32(0, c, pg32, out_p + (0 * vl + c) * m_step);
              svst1_ver_za32(1, c, pg32, out_p + (1 * vl + c) * m_step);
              svst1_ver_za32(2, c, pg32, out_p + (2 * vl + c) * m_step);
              svst1_ver_za32(3, c, pg32, out_p + (3 * vl + c) * m_step);
            }
          }
        }
      }

      for (; k_idx < kc; k_idx += 2 * vl) {
        const size_t k_rem = kc - k_idx < 2 * vl ? kc - k_idx : 2 * vl;
        const svbool_t pg_lo = svwhilelt_b32_u64(0, k_rem);
        const svbool_t pg_hi = svwhilelt_b32_u64(vl, k_rem);
        for (size_t r = 0; r < rows0; ++r) {
          const void* ptr = a_ks[r];
          const uint32_t* row =
              (const uint32_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                              : (uintptr_t)ptr) +
              k_idx;
          svld1_hor_za32(0, r, pg_lo, row);
          if (k_rem > vl) {
            svld1_hor_za32(1, r, pg_hi, row + vl);
          }
        }
        for (size_t r = 0; r < rows1; ++r) {
          const void* ptr = a_ks[vl + r];
          const uint32_t* row =
              (const uint32_t*)((ptr != zero) ? ((uintptr_t)ptr + a_offset)
                                              : (uintptr_t)ptr) +
              k_idx;
          svld1_hor_za32(2, r, pg_lo, row);
          if (k_rem > vl) {
            svld1_hor_za32(3, r, pg_hi, row + vl);
          }
        }
        const size_t len0 = k_rem < vl ? k_rem : vl;
        const size_t len1 = k_rem > vl ? k_rem - vl : 0;
        uint32_t* out_ptr = dst_blk + k_idx * m_step;
        for (size_t c = 0; c < len0; ++c) {
          svst1_ver_za32(0, c, pg32, out_ptr);
          svst1_ver_za32(2, c, pg32, out_ptr + vl);
          out_ptr += m_step;
        }
        for (size_t c = 0; c < len1; ++c) {
          svst1_ver_za32(1, c, pg32, out_ptr);
          svst1_ver_za32(3, c, pg32, out_ptr + vl);
          out_ptr += m_step;
        }
      }
    }
  }
}

void xnn_x32_pack_lh_ukernel__igemm_sme(size_t m, size_t kc, size_t ks,
                                        size_t mr_packed, size_t kr, size_t sr,
                                        const void** a, size_t a_offset,
                                        const void* zero, void* lhs_packed) {
  assert(kr == 1);
  assert(mr_packed == 0 || mr_packed == 2 * svcntsw());
  (void)mr_packed;
  (void)kr;
  (void)sr;
  if (XNN_UNLIKELY(m == 0 || kc == 0 || ks == 0)) {
    return;
  }
  xnn_x32_packlh_igemm_sme_2vl(m, kc, ks, a, a_offset, zero,
                               (uint32_t*)lhs_packed);
}

size_t xnn_x32_pack_lh_size__igemm_sme(size_t m, size_t kc, size_t ks,
                                       size_t mr_packed, size_t kr, size_t sr) {
  assert(kr == 1);
  assert(mr_packed == 0 || mr_packed == 2 * svcntsw());
  (void)mr_packed;
  (void)kr;
  (void)sr;
  const size_t m_step = 2 * svcntsw();
  size_t m_rounded;
  size_t m_ks;
  size_t num_elements;
  size_t packed_size;
  if (!xnn_safe_mul(divide_round_up(m, m_step), m_step, &m_rounded) ||
      !xnn_safe_mul(m_rounded, ks, &m_ks) ||
      !xnn_safe_mul(m_ks, kc, &num_elements) ||
      !xnn_safe_mul(num_elements, sizeof(float), &packed_size)) {
    return SIZE_MAX;
  }
  return packed_size;
}

size_t xnn_x32_pack_lh_offset__igemm_sme(size_t m, size_t kc, size_t ks,
                                         size_t mr_packed, size_t kr,
                                         size_t sr) {
  assert(kr == 1);
  assert(mr_packed == 0 || mr_packed == 2 * svcntsw());
  (void)mr_packed;
  (void)kr;
  (void)sr;
  size_t m_ks;
  size_t num_elements;
  size_t offset;
  if (!xnn_safe_mul(m, ks, &m_ks) ||
      !xnn_safe_mul(m_ks, kc, &num_elements) ||
      !xnn_safe_mul(num_elements, sizeof(float), &offset)) {
    return SIZE_MAX;
  }
  return offset;
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
