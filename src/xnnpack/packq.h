// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_SRC_XNNPACK_PACKQ_H_
#define XNNPACK_SRC_XNNPACK_PACKQ_H_

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/math.h"

#ifdef __cplusplus
extern "C" {
#endif

// These functions have been adapted from KleidiAI's
// `kai_run_lhs_quant_pack_qai8dxp_f32` as a reference scalar implementation.

inline static size_t k_roundedup(size_t k, size_t kr, size_t sr) {
  // Round up k to be a multiple of 32.
  size_t kai_k_multiple_of = 32;
  return round_up(k, kai_k_multiple_of);
}

inline static size_t lhs_packed_stride(size_t k, size_t mr_packed, size_t kr,
                                       size_t sr) {
  const size_t k_internal = k_roundedup(k, kr, sr);
  if (k_internal < k) {
    return SIZE_MAX;
  }

  assert((k_internal % 2) == 0);

  // Assuming the same sizeof() for kai_num_bytes_per_offset and
  // kai_num_bytes_per_multiplier
  static const size_t kai_num_bytes_per_multiplier = sizeof(float);
  static const size_t kai_num_bytes_per_offset = sizeof(int32_t);

  size_t row_bytes = 0;
  if (!xnn_safe_mul(k_internal, sizeof(int8_t), &row_bytes) ||
      !xnn_safe_add(row_bytes, kai_num_bytes_per_multiplier, &row_bytes) ||
      !xnn_safe_add(row_bytes, kai_num_bytes_per_offset, &row_bytes)) {
    return SIZE_MAX;
  }
  size_t stride = 0;
  if (!xnn_safe_mul(mr_packed, row_bytes, &stride)) {
    return SIZE_MAX;
  }
  return stride;
}

XNN_INLINE static size_t xnn_x8_packq_f32qp8_packed_offset(
    size_t m_idx, size_t k, size_t mr_packed, size_t kr, size_t sr) {
  if (mr_packed == 0) {
    return SIZE_MAX;
  }
  // It always points to the beginning of the row
  const size_t stride = lhs_packed_stride(k, mr_packed, kr, sr);
  if (stride == SIZE_MAX) {
    return SIZE_MAX;
  }
  size_t offset = 0;
  if (!xnn_safe_mul(m_idx / mr_packed, stride, &offset)) {
    return SIZE_MAX;
  }
  return offset;
}

XNN_INLINE static size_t xnn_x8_packq_f32qp8_packed_size(size_t m, size_t k,
                                                         size_t mr_packed,
                                                         size_t kr, size_t sr) {
  if (mr_packed == 0) {
    return SIZE_MAX;
  }
  const size_t num_rows = divide_round_up(m, mr_packed);

  size_t k_internal;
  if (!xnn_safe_mul(divide_round_up(k, 32), 32, &k_internal)) {
    return SIZE_MAX;
  }

  // Assuming the same sizeof() for kai_num_bytes_per_offset and
  // kai_num_bytes_per_multiplier
  static const size_t kai_num_bytes_per_multiplier = sizeof(float);
  static const size_t kai_num_bytes_per_offset = sizeof(int32_t);
  size_t row_bytes;
  size_t stride;
  size_t packed_size;
  if (!xnn_safe_add(k_internal * sizeof(int8_t),
                    kai_num_bytes_per_multiplier + kai_num_bytes_per_offset,
                    &row_bytes) ||
      !xnn_safe_mul(mr_packed, row_bytes, &stride) ||
      !xnn_safe_mul(num_rows, stride, &packed_size)) {
    return SIZE_MAX;
  }
  return packed_size;
}

XNN_INLINE static size_t xnn_x8_packq_f32qp8_gemm_packed_size(
    const struct xnn_gemm_config* gemm_config, size_t m, size_t k) {
  const uint32_t mr_packed = m == 1                   ? 1
                             : gemm_config->mr_packed ? gemm_config->mr_packed
                                                      : gemm_config->mr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;

  return xnn_x8_packq_f32qp8_packed_size(m, k, mr_packed, kr, sr);
}

XNN_INLINE static int8_t xnn_x8_packq_f32qp8_get_quantized(
    size_t m_idx, size_t k_idx, const int8_t* lhs_packed, size_t k,
    size_t mr_packed, size_t kr, size_t sr) {
  const int32_t k_block_len = (int32_t)(kr / sr);
  const size_t dst_x = (m_idx % mr_packed);
  const size_t packed_offset =
      xnn_x8_packq_f32qp8_packed_offset(m_idx, k, mr_packed, kr, sr);
  const int8_t* dst_ptr = lhs_packed + packed_offset + dst_x * k_block_len;

  dst_ptr += (k_idx / k_block_len) * (mr_packed - 1) * k_block_len;
  dst_ptr += k_idx;

  return *dst_ptr;
}

XNN_INLINE static float xnn_x8_packq_f32qp8_get_recip_scale(
    size_t m_idx, const int8_t* lhs_packed, size_t k, size_t mr_packed,
    size_t kr, size_t sr) {
  const size_t k_internal = k_roundedup(k, kr, sr);
  const size_t dst_x = (m_idx % mr_packed);
  const size_t packed_offset =
      xnn_x8_packq_f32qp8_packed_offset(m_idx, k, mr_packed, kr, sr);

  // Get the quantization parameters.
  const int8_t* dst_ptr = lhs_packed + packed_offset + mr_packed * k_internal;
  dst_ptr += dst_x * sizeof(int32_t);
  dst_ptr += mr_packed * sizeof(float);
  const float recip_scale = *(const float*)dst_ptr;
  return recip_scale;
}

XNN_INLINE static float xnn_x8_packq_f32qp8_get_neg_nudged_zp(
    size_t m_idx, const int8_t* lhs_packed, size_t k, size_t mr_packed,
    size_t kr, size_t sr) {
  const size_t k_internal = k_roundedup(k, kr, sr);
  const size_t dst_x = (m_idx % mr_packed);
  const size_t packed_offset =
      xnn_x8_packq_f32qp8_packed_offset(m_idx, k, mr_packed, kr, sr);

  // Get the quantization parameters.
  const int8_t* dst_ptr = lhs_packed + packed_offset + mr_packed * k_internal;
  dst_ptr += dst_x * sizeof(int32_t);
  const int32_t neg_nudged_zero_point = *(const int32_t*)dst_ptr;
  return neg_nudged_zero_point;
}

XNN_INLINE static float xnn_x8_packq_f32qp8_get_dequantized(
    size_t m_idx, size_t k_idx, const int8_t* lhs_packed, size_t k,
    size_t mr_packed, size_t kr, size_t sr) {
  const size_t k_internal = k_roundedup(k, kr, sr);
  const int32_t k_block_len = (int32_t)(kr / sr);
  const size_t dst_x = (m_idx % mr_packed);
  const size_t packed_offset =
      xnn_x8_packq_f32qp8_packed_offset(m_idx, k, mr_packed, kr, sr);
  const int8_t* dst_ptr = lhs_packed + packed_offset + dst_x * k_block_len;

  // Get the quantized value.
  dst_ptr += (k_idx / k_block_len) * (mr_packed - 1) * k_block_len;
  dst_ptr += k_idx;
  const int32_t val = *dst_ptr;

  // Get the quantization parameters.
  dst_ptr = lhs_packed + packed_offset + mr_packed * k_internal;
  dst_ptr += dst_x * sizeof(int32_t);
  const int32_t neg_nudged_zero_point = *(const int32_t*)dst_ptr;
  dst_ptr += mr_packed * sizeof(float);
  const float recip_scale = *(const float*)dst_ptr;

  return (val + neg_nudged_zero_point) * recip_scale;
}

#define XNN_UKERNEL(arch_flags, ukernel, unroll)                               \
  XNN_INTERNAL void ukernel(size_t m, size_t k, size_t mr_packed, size_t kr,   \
                            size_t sr, size_t m_idx_start,                     \
                            const void* XNN_RESTRICT lhs, size_t lhs_stride,   \
                            void* XNN_RESTRICT lhs_packed);

#include "src/x8-packq/x8-packq.inc"

#undef XNN_UKERNEL

XNN_INTERNAL void xnn_x8_packq_f16qp8_ukernel__aarch64_neon_u2(
    size_t m, size_t k, size_t mr_packed, size_t kr, size_t sr,
    size_t m_idx_start, const void* XNN_RESTRICT lhs, size_t lhs_stride,
    void* XNN_RESTRICT lhs_packed);

#if XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
// Returns whether `xnn_x8_packq_f32qp8_ukernel__sme2` supports the given
// packing parameters. Must only be called on hardware that supports SME2.
XNN_INTERNAL bool xnn_x8_packq_f32qp8_sme2_is_supported(size_t k, size_t mr,
                                                        size_t kr, size_t sr,
                                                        size_t lhs_stride);

XNN_INTERNAL void xnn_x8_packq_f32qp8_ukernel__sme2(
    size_t m, size_t k, size_t mr_packed, size_t kr, size_t sr,
    size_t m_idx_start, const void* XNN_RESTRICT lhs, size_t lhs_stride,
    void* XNN_RESTRICT lhs_packed);
#endif  // XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // XNNPACK_SRC_XNNPACK_PACKQ_H_
