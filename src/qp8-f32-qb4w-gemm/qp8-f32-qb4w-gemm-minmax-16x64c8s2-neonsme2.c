// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>

#include "src/xnnpack/gemm.h"
#include "src/xnnpack/microparams.h"

#if XNN_ENABLE_KLEIDIAI
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa.h"
#endif  // XNN_ENABLE_KLEIDIAI

size_t xnn_qp8_f32_qb4w_gemm_minmax_ukernel_16x64c8s2__neonsme2_get_mr(void) {
#if XNN_ENABLE_KLEIDIAI
  return kai_get_mr_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa();
#else
  assert(
      "Calling KleidiAI microkernel wrapper, but XNNPACK was compiled without "
      "`XNN_ENABLE_KLEIDIAI`." &&
      0);
  return 0;
#endif  // XNN_ENABLE_KLEIDIAI
}

size_t xnn_qp8_f32_qb4w_gemm_minmax_ukernel_16x64c8s2__neonsme2_get_nr(void) {
#if XNN_ENABLE_KLEIDIAI
  return kai_get_nr_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa();
#else
  assert(
      "Calling KleidiAI microkernel wrapper, but XNNPACK was compiled without "
      "`XNN_ENABLE_KLEIDIAI`." &&
      0);
  return 0;
#endif  // XNN_ENABLE_KLEIDIAI
}

void xnn_qp8_f32_qb4w_gemm_minmax_ukernel_16x64c8s2__neonsme2(
    size_t m, size_t n, size_t k, const void* lhs_packed,
    const void* rhs_packed, void* dst_ptr, size_t dst_stride_row,
    size_t dst_stride_col, const void* params) {
#if XNN_ENABLE_KLEIDIAI
  float* dst = (float*) dst_ptr;
  (void)dst_stride_col;
  const struct xnn_f32_qb4w_minmax_params* minmax_params = params;
  kai_run_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa(
      m, n, k, minmax_params->scalar.blocksize, lhs_packed, rhs_packed, dst,
      dst_stride_row, /*dst_stride_col=*/sizeof(float),
      minmax_params->scalar.min, minmax_params->scalar.max);
#else
  assert(
      "Calling KleidiAI microkernel wrapper, but XNNPACK was compiled without "
      "`XNN_ENABLE_KLEIDIAI`." &&
      0);
#endif  // XNN_ENABLE_KLEIDIAI
}
