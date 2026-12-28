// Copyright 2025 Google LLC
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "include/experimental.h"
#include "include/xnnpack.h"
#include "src/operators/fingerprint_id.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/log.h"

#define XNNPACK_FINGERPRINT_FC_OP(...)                                       \
  case XNN_EXPAND_TYPES(xnn_fingerprint_id_fully_connected_nc, __VA_ARGS__): \
    return XNN_CONCAT_TYPES(xnn_fingerprint_fully_connected_nc, __VA_ARGS__)()

static enum xnn_status compute_fingerprint(
    const enum xnn_fingerprint_id fingerprint_id) {
  // LINT.IfChange(fingerprint_compute)
  switch (fingerprint_id) {
    case xnn_fingerprint_id_fully_connected_nc_f16_f16_f16:
    case xnn_fingerprint_id_fully_connected_nc_pf16_pf16_pf16:
    case xnn_fingerprint_id_fully_connected_nc_qd8_f16_qc2w:
    case xnn_fingerprint_id_fully_connected_nc_qdu8_f16_qc2w:
    case xnn_fingerprint_id_fully_connected_nc_qd8_f16_qc4w:
    case xnn_fingerprint_id_fully_connected_nc_qdu8_f16_qc4w:
    case xnn_fingerprint_id_fully_connected_nc_qd8_f16_qb4w:
    case xnn_fingerprint_id_fully_connected_nc_qd8_bf16_qb4w:
    case xnn_fingerprint_id_fully_connected_nc_qdu8_bf16_qb4w:
    case xnn_fingerprint_id_fully_connected_nc_qd8_f32_qc2w:
    case xnn_fingerprint_id_fully_connected_nc_qdu8_f32_qc2w:
    case xnn_fingerprint_id_fully_connected_nc_qd8_f32_qc4w:
    case xnn_fingerprint_id_fully_connected_nc_qdu8_f32_qc4w:
    case xnn_fingerprint_id_fully_connected_nc_qp8_f32_qc2w:
    case xnn_fingerprint_id_fully_connected_nc_qp8_f32_qc4w:
    case xnn_fingerprint_id_fully_connected_nc_qp8_f32_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_qp8_f16_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_qp8_f32_qb4w:
    case xnn_fingerprint_id_fully_connected_nc_qd8_f32_qb4w:
    case xnn_fingerprint_id_fully_connected_nc_qdu8_f32_qb4w:
    case xnn_fingerprint_id_fully_connected_nc_qd8_f32_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_qdu8_f32_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_qd8_f16_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_qdu8_f16_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_bf16_bf16_f32:
    case xnn_fingerprint_id_fully_connected_nc_f32_f32_f32:
    case xnn_fingerprint_id_fully_connected_nc_f32_f32_f32_nr2:
    case xnn_fingerprint_id_fully_connected_nc_pf32_pf32_pf32:
    case xnn_fingerprint_id_fully_connected_nc_f32_f32_qc4w:
    case xnn_fingerprint_id_fully_connected_nc_f32_f32_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_qs8_qs8_qs8:
    case xnn_fingerprint_id_fully_connected_nc_qs8_qs8_qc2w:
    case xnn_fingerprint_id_fully_connected_nc_qs8_qs8_qc4w:
    case xnn_fingerprint_id_fully_connected_nc_qs8_qs8_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_pqs8_pqs8_qc4w:
    case xnn_fingerprint_id_fully_connected_nc_pqs8_pqs8_qc8w:
    case xnn_fingerprint_id_fully_connected_nc_qu8_qu8_qu8:
      return xnn_fingerprint_fully_connected_nc(fingerprint_id);
    case xnn_fingerprint_id_test_f16_f32_qc8w_nr2:
      xnn_set_fingerprint(
          (struct xnn_fingerprint){.id = fingerprint_id, .value = 0xbadbeef});
      return xnn_status_success;
    case xnn_fingerprint_id_convolution2d_nchw_f16_f16_f16_conv2d_hwc2chw:
    case xnn_fingerprint_id_convolution2d_nchw_f16_f16_f16_conv2d_hwc2chw_fp32_static_weights:
    case xnn_fingerprint_id_convolution2d_nchw_f16_f16_f16_dwconv:
    case xnn_fingerprint_id_convolution2d_nchw_f16_f16_f16_dwconv_fp32_static_weights:
    case xnn_fingerprint_id_convolution2d_nchw_f32_f32_f32_dwconv:
    case xnn_fingerprint_id_convolution2d_nchw_f32_f32_f32_conv2d_hwc2chw:
      return xnn_fingerprint_convolution2d_nchw(fingerprint_id);
    case xnn_fingerprint_id_convolution2d_nhwc_f16_f16_f16_vmulcaddc_fp32_static_weights:
    case xnn_fingerprint_id_convolution2d_nhwc_f16_f16_f16_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_f16_f16_f16_dwconv_fp32_static_weights:
    case xnn_fingerprint_id_convolution2d_nhwc_f16_f16_f16_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_f16_f16_f16_fp32_static_weights:
    case xnn_fingerprint_id_convolution2d_nhwc_f16_f16_f16:
    case xnn_fingerprint_id_convolution2d_nhwc_pf16_pf16_pf16_vmulcaddc_fp32_static_weights:
    case xnn_fingerprint_id_convolution2d_nhwc_pf16_pf16_pf16_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_pf16_pf16_pf16_dwconv_fp32_static_weights:
    case xnn_fingerprint_id_convolution2d_nhwc_pf16_pf16_pf16_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_pf16_pf16_pf16_fp32_static_weights:
    case xnn_fingerprint_id_convolution2d_nhwc_pf16_pf16_pf16:
    case xnn_fingerprint_id_convolution2d_nhwc_f32_f32_f32_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_f32_f32_f32_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_f32_f32_f32_dwconv_kai_dwconv_1vlx1b:
    case xnn_fingerprint_id_convolution2d_nhwc_f32_f32_f32:
    case xnn_fingerprint_id_convolution2d_nhwc_qd8_f16_qc8w_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_qd8_f16_qc8w_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_qd8_f16_qc8w:
    case xnn_fingerprint_id_convolution2d_nhwc_qdu8_f16_qc8w_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_qdu8_f16_qc8w_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_qdu8_f16_qc8w:
    case xnn_fingerprint_id_convolution2d_nhwc_qd8_f32_qc8w_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_qd8_f32_qc8w_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_qd8_f32_qc8w_inline_lhs_packing:
    case xnn_fingerprint_id_convolution2d_nhwc_qd8_f32_qc8w:
    case xnn_fingerprint_id_convolution2d_nhwc_qdu8_f32_qc8w_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_qdu8_f32_qc8w_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_qdu8_f32_qc8w:
    case xnn_fingerprint_id_convolution2d_nhwc_qu8_qu8_qu8_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_qu8_qu8_qu8_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_qu8_qu8_qu8:
    case xnn_fingerprint_id_convolution2d_nhwc_qs8_qs8_qs8_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_qs8_qs8_qs8_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_qs8_qs8_qs8:
    case xnn_fingerprint_id_convolution2d_nhwc_qc8_qc8_qc8_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_qc8_qc8_qc8_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_qc8_qc8_qc8:
    case xnn_fingerprint_id_convolution2d_nhwc_pqs8_qs8_qc8w_vmulcaddc:
    case xnn_fingerprint_id_convolution2d_nhwc_pqs8_qs8_qc8w_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_pqs8_qs8_qc8w:
    case xnn_fingerprint_id_convolution2d_nhwc_pf32_pf32_pf32:
    case xnn_fingerprint_id_convolution2d_nhwc_bf16_f32_bf16_dwconv:
    case xnn_fingerprint_id_convolution2d_nhwc_bf16_f32_bf16:
      return xnn_fingerprint_convolution2d_nhwc(fingerprint_id);
    case xnn_fingerprint_id_deconvolution2d_nhwc_f16_f16_f16:
    case xnn_fingerprint_id_deconvolution2d_nhwc_f16_f16_f16_subconv2d:
    case xnn_fingerprint_id_deconvolution2d_nhwc_f32_f32_f32:
    case xnn_fingerprint_id_deconvolution2d_nhwc_f32_f32_f32_nr2:
    case xnn_fingerprint_id_deconvolution2d_nhwc_f32_f32_f32_subconv2d:
    case xnn_fingerprint_id_deconvolution2d_nhwc_f32_f32_f32_subconv2d_nr2:
    case xnn_fingerprint_id_deconvolution2d_nhwc_pqs8_qs8_qc8w:
    case xnn_fingerprint_id_deconvolution2d_nhwc_pqs8_qs8_qc8w_subconv2d:
    case xnn_fingerprint_id_deconvolution2d_nhwc_pqs8_qs8_qs8:
    case xnn_fingerprint_id_deconvolution2d_nhwc_pqs8_qs8_qs8_subconv2d:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qd8_f32_qc8w:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qd8_f32_qc8w_subconv2d:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qdu8_f32_qc8w:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qdu8_f32_qc8w_subconv2d:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qs8_qs8_qc8w:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qs8_qs8_qc8w_subconv2d:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qs8_qs8_qs8:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qs8_qs8_qs8_subconv2d:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qu8_qu8_qu8:
    case xnn_fingerprint_id_deconvolution2d_nhwc_qu8_qu8_qu8_subconv2d:
      return xnn_fingerprint_deconvolution2d_nhwc(fingerprint_id);
    case xnn_fingerprint_id_unknown:
    case xnn_fingerprint_id_no_fingerprint:
      return xnn_status_unsupported_parameter;
  }
  // LINT.ThenChange(../operators/fingerprint_id.h.inc:fingerprint_id)
  xnn_log_error(
      "Fingerprint id (%x) is unknown, cannot check its validity.",
      fingerprint_id);
  return xnn_status_unsupported_parameter;
}

enum xnn_status xnn_check_fingerprint(
    const struct xnn_fingerprint fingerprint) {
  const struct xnn_fingerprint* reference_fingerprint =
      xnn_get_fingerprint(fingerprint.id);
  if (!reference_fingerprint) {
    XNN_RETURN_IF_ERROR(compute_fingerprint(fingerprint.id));
    reference_fingerprint = xnn_get_fingerprint(fingerprint.id);
  }
  if (reference_fingerprint &&
      reference_fingerprint->value == fingerprint.value) {
    return xnn_status_success;
  }
  return xnn_status_invalid_parameter;
}
