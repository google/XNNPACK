// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
#include <arm_sme.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/igemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"

size_t xnn_pf16_f16_igemm_minmax_fp16_ukernel_32x32c2__sme2_get_mr(void) {
  return 2 * svcntsw();
}

size_t xnn_pf16_f16_igemm_minmax_fp16_ukernel_32x32c2__sme2_get_nr(void) {
  return 2 * svcntsw();
}

void xnn_pf16_f16_igemm_minmax_fp16_ukernel_32x32c2__sme2(
    size_t mr, size_t nc, size_t kc, size_t ks, const void* packed_lhs,
    const void* w, void* c_ptr, size_t cm_stride, const void* params_ptr) {
  if (XNN_UNLIKELY(mr == 0 || nc == 0)) {
    return;
  }
  const struct xnn_f16_minmax_params* params =
      (const struct xnn_f16_minmax_params*)params_ptr;
  const float min_val = xnn_float16_to_float(params->scalar.min);
  const float max_val = xnn_float16_to_float(params->scalar.max);
  const size_t m_step = 2 * svcntsw();
  const size_t k_total = ks * round_up_po2(kc, 2);
  const size_t lhs_panel_bytes = m_step * k_total * sizeof(xnn_float16);
  const size_t cm_stride_bytes = cm_stride * sizeof(xnn_float16);
  const uint8_t* lhs_bytes = (const uint8_t*)packed_lhs;
  uint8_t* dst_bytes = (uint8_t*)c_ptr;

  for (size_t m_idx = 0; m_idx < mr; m_idx += m_step) {
    const size_t m_rem = mr - m_idx < m_step ? mr - m_idx : m_step;
    xnn_pf16_gemm_minmax_32x32c2_sme2_impl(
        m_rem, nc, k_total, lhs_bytes, w, dst_bytes, cm_stride_bytes,
        sizeof(xnn_float16), min_val, max_val);
    lhs_bytes += lhs_panel_bytes;
    dst_bytes += m_step * cm_stride_bytes;
  }
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
