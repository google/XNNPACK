// Copyright (c) Facebook, Inc. and its affiliates.
// All rights reserved.
//
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "include/xnnpack.h"
#include "src/operators/fingerprint_id.h"
#include "src/operators/fingerprint_cache.h"
#include "src/xnnpack/allocator.h"
#include "src/xnnpack/cache.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/compute.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/indirection.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microkernel-type.h"
#include "src/xnnpack/microkernel-utils.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/operator-type.h"
#include "src/xnnpack/operator-utils.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/params.h"
#include <pthreadpool.h>

struct deconv2d_context {
  // Parameters.
  uint32_t output_padding_top;
  uint32_t output_padding_right;
  uint32_t output_padding_bottom;
  uint32_t output_padding_left;
  uint32_t kernel_height;
  uint32_t kernel_width;
  uint32_t stride_height;
  uint32_t stride_width;
  uint32_t dilation_height;
  uint32_t dilation_width;
  uint32_t groups;
  size_t group_input_channels;
  size_t group_output_channels;
  size_t input_pixel_stride;
  size_t output_pixel_stride;
  int8_t input_zero_point;
  float input_scale;
  uint8_t kernel_zero_point;
  const float* kernel_scale;
  float kernel_scale_value;  // When kernel scale is per tensor.
  const void* kernel;
  const void* bias;
  int8_t output_zero_point;
  float output_scale;
  float output_min;
  float output_max;
  uint32_t flags;
  xnn_pack_conv_goki_w_fn pack_conv_goki_w;
  xnn_pack_deconv_goki_w_fn pack_deconv_goki_w;
  const void* packing_params;
  int input_padding_byte;
  size_t extra_weights_bytes;
  xnn_init_qs8_qc8w_scale_params_fn init_scale_params;
  const float* scale_params;
  xnn_init_qs8_qc8w_scale_params_fn init_kernel_scale_params;
  const float* kernel_scale_params;
  const void* params;
  size_t params_size;
  const struct gemm_fused_ukernels* gemm_ukernels;
  enum xnn_operator_type operator_type;
  xnn_weights_cache_t weights_cache;
  xnn_operator_t* deconvolution_op_out;

  // State.
  const struct xnn_gemm_config* gemm_config;
  union {
    union xnn_qs8_qc8w_conv_minmax_params qs8_qc8w;
    union xnn_qu8_conv_minmax_params qu8;
    struct xnn_f16_minmax_params f16;
    struct xnn_f32_minmax_params f32;
  } params_;
  union {
    struct xnn_qs8_packing_params qs8;
    struct xnn_qu8_packing_params qu8;
  } packing_params_;
  float requantization_scale_value;
  enum xnn_fingerprint_id fingerprint_id;
  enum xnn_fingerprint_id_helper fingerprint_id_nr2;
  enum xnn_fingerprint_id_helper fingerprint_id_subconv;
  bool should_fingerprint;

  void* scale_params_for_cleanup;
  void* kernel_scale_for_cleanup;
  void* fingerprint_data_for_cleanup;
};

static bool is_subconv2d(struct deconv2d_context* context) {
  return max(context->stride_height, context->stride_width) > 1 &&
         max(context->dilation_height, context->dilation_width) == 1 &&
         context->stride_width <= context->kernel_width &&
         context->stride_height <= context->kernel_height &&
         !(context->flags & XNN_FLAG_INLINE_LHS_PACKING);
}

static enum xnn_status create_deconvolution2d_nhwc(
    struct deconv2d_context* context) {
  const uint32_t output_padding_top = context->output_padding_top;
  const uint32_t output_padding_right = context->output_padding_right;
  const uint32_t output_padding_bottom = context->output_padding_bottom;
  const uint32_t output_padding_left = context->output_padding_left;
  const uint32_t kernel_height = context->kernel_height;
  const uint32_t kernel_width = context->kernel_width;
  const uint32_t stride_height = context->stride_height;
  const uint32_t stride_width = context->stride_width;
  const uint32_t dilation_height = context->dilation_height;
  const uint32_t dilation_width = context->dilation_width;
  const uint32_t groups = context->groups;
  const size_t group_input_channels = context->group_input_channels;
  const size_t group_output_channels = context->group_output_channels;
  const size_t input_pixel_stride = context->input_pixel_stride;
  const size_t output_pixel_stride = context->output_pixel_stride;
  const void* kernel = context->kernel;
  const void* bias = context->bias;
  const uint32_t flags = context->flags;
  const uint32_t log2_input_element_size = context->gemm_config->log2_input_element_size;
  const uint32_t log2_filter_element_size = context->gemm_config->log2_filter_element_size;
  const uint32_t bias_element_size = context->gemm_config->bias_element_size;
  const xnn_pack_conv_goki_w_fn pack_conv_goki_w = context->pack_conv_goki_w;
  const xnn_pack_deconv_goki_w_fn pack_deconv_goki_w = context->pack_deconv_goki_w;
  const void* packing_params = context->packing_params;
  const int input_padding_byte = context->input_padding_byte;
  const size_t extra_weights_bytes = context->extra_weights_bytes;
  const xnn_init_qs8_qc8w_scale_params_fn init_scale_params = context->init_scale_params;
  const float* scale_params = context->scale_params;
  const xnn_init_qs8_qc8w_scale_params_fn init_kernel_scale_params = context->init_kernel_scale_params;
  const float* kernel_scale_params = context->kernel_scale_params;
  const void* params = context->params;
  const size_t params_size = context->params_size;
  const struct xnn_gemm_config* gemm_config = context->gemm_config;
  const struct gemm_fused_ukernels* gemm_ukernels = context->gemm_ukernels;
  enum xnn_operator_type operator_type = context->operator_type;
  xnn_weights_cache_t weights_cache = context->weights_cache;
  xnn_operator_t* const deconvolution_op_out = context->deconvolution_op_out;

  xnn_operator_t deconvolution_op = NULL;
  enum xnn_status status = xnn_status_uninitialized;

  if ((xnn_params.init_flags & XNN_INIT_FLAG_XNNPACK) == 0) {
    xnn_log_error("failed to create %s operator: XNNPACK is not initialized",
                  xnn_operator_type_to_string(operator_type));
    goto error;
  }

  status = xnn_status_invalid_parameter;

  if (kernel_width == 0 || kernel_height == 0) {
    xnn_log_error("failed to create %s operator with %" PRIu32 "x%" PRIu32
                  " kernel: kernel dimensions must be non-zero",
                  xnn_operator_type_to_string(operator_type), kernel_width,
                  kernel_height);
    goto error;
  }

  if (stride_width == 0 || stride_height == 0) {
    xnn_log_error("failed to create %s operator with %" PRIu32 "x%" PRIu32
                  " stride: stride dimensions must be non-zero",
                  xnn_operator_type_to_string(operator_type), stride_width,
                  stride_height);
    goto error;
  }

  if (dilation_width == 0 || dilation_height == 0) {
    xnn_log_error("failed to create %s operator with %" PRIu32 "x%" PRIu32
                  " dilation: dilation dimensions must be non-zero",
                  xnn_operator_type_to_string(operator_type), dilation_width,
                  dilation_height);
    goto error;
  }

  if (groups == 0) {
    xnn_log_error("failed to create %s operator with %" PRIu32
                  " groups: number of groups must be non-zero",
                  xnn_operator_type_to_string(operator_type), groups);
    goto error;
  }

  if (group_input_channels == 0) {
    xnn_log_error(
        "failed to create %s operator with %zu input channels per group: "
        "number of channels must be non-zero",
        xnn_operator_type_to_string(operator_type), group_input_channels);
    goto error;
  }

  if (group_output_channels == 0) {
    xnn_log_error(
        "failed to create %s operator with %zu output channels per group: "
        "number of channels must be non-zero",
        xnn_operator_type_to_string(operator_type), group_output_channels);
    goto error;
  }

  size_t input_channels = 0;
  if (!xnn_safe_mul(groups, group_input_channels, &input_channels)) {
    xnn_log_error(
        "failed to create %s operator: "
        "number of input channels overflows size_t",
        xnn_operator_type_to_string(operator_type));
    goto error;
  }
  if (input_pixel_stride < input_channels) {
    xnn_log_error(
        "failed to create %s operator with input pixel stride of %zu: stride "
        "must be at least as large as the number of input channels (%" PRIu32
        "x%zu)",
        xnn_operator_type_to_string(operator_type), input_pixel_stride, groups,
        group_input_channels);
    goto error;
  }

  size_t output_channels = 0;
  if (!xnn_safe_mul(groups, group_output_channels, &output_channels)) {
    xnn_log_error(
        "failed to create %s operator: "
        "number of output channels overflows size_t",
        xnn_operator_type_to_string(operator_type));
    goto error;
  }
  if (output_pixel_stride < output_channels) {
    xnn_log_error(
        "failed to create %s operator with output pixel stride of %zu: stride "
        "must be at least as large as the number of output channels (%" PRIu32
        "x%zu)",
        xnn_operator_type_to_string(operator_type), output_pixel_stride, groups,
        group_output_channels);
    goto error;
  }

  status = xnn_status_out_of_memory;

  deconvolution_op = xnn_allocate_zero_simd_memory(sizeof(struct xnn_operator));
  if (deconvolution_op == NULL) {
    xnn_log_error("failed to allocate %zu bytes for %s operator descriptor",
                  sizeof(struct xnn_operator),
                  xnn_operator_type_to_string(operator_type));
    goto error;
  }
  const int num_compute_invocations = 3;
  deconvolution_op->compute = xnn_allocate_zero_memory(
      num_compute_invocations * sizeof(struct compute_parameters));
  if (deconvolution_op->compute == NULL) {
    xnn_log_error("failed to allocate %zu bytes for %s operator descriptor",
                  sizeof(struct compute_parameters),
                  xnn_operator_type_to_string(operator_type));
    goto error;
  }
  deconvolution_op->num_compute_invocations = num_compute_invocations;

  deconvolution_op->ukernel.igemm =
      xnn_allocate_zero_simd_memory(sizeof(struct xnn_ukernel_igemm));
  if (deconvolution_op->ukernel.igemm == NULL) {
    xnn_log_error("failed to allocate %zu bytes for %s operator descriptor",
                  sizeof(struct xnn_ukernel_igemm),
                  xnn_operator_type_to_string(operator_type));
    goto error;
  }
  deconvolution_op->convolution_op =
      xnn_allocate_zero_memory(sizeof(struct xnn_convolution_operator));
  if (deconvolution_op->convolution_op == NULL) {
    xnn_log_error("failed to allocate %zu bytes for %s operator descriptor",
                  sizeof(struct xnn_convolution_operator),
                  xnn_operator_type_to_string(operator_type));
    goto error;
  }

  deconvolution_op->weights_cache = weights_cache;

  const uint32_t mr = gemm_config->mr;
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const uint32_t mr_packed =
      gemm_config->mr_packed ? gemm_config->mr_packed : mr;

  const size_t n_stride = round_up(group_output_channels, nr);
  const size_t k_stride = round_up_po2(group_input_channels, kr * sr);
  size_t kernel_size;
  if (!xnn_safe_mul(kernel_height, kernel_width, &kernel_size)) {
    return xnn_status_out_of_memory;
  }
  enum xnn_microkernel_type ukernel_type = xnn_microkernel_type_igemm;
  size_t packed_group_weights_size =
      ((kernel_size * k_stride << log2_filter_element_size) +
       bias_element_size + extra_weights_bytes) *
      n_stride;
  if (is_subconv2d(context)) {
    ukernel_type = xnn_microkernel_type_subconv2d;
    const size_t subkernels = stride_height * stride_width;
    packed_group_weights_size =
        n_stride * (((kernel_size * k_stride) << log2_filter_element_size) +
                    (bias_element_size + extra_weights_bytes) * subkernels);
    const size_t subconvolution_buffer_size =
        sizeof(struct subconvolution_params) * subkernels;
    deconvolution_op->convolution_op->subconvolution_buffer =
        xnn_allocate_zero_memory(subconvolution_buffer_size);
    if (deconvolution_op->convolution_op->subconvolution_buffer == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for %s operator subconvolution buffer",
          subconvolution_buffer_size,
          xnn_operator_type_to_string(operator_type));
      goto error;
    }
    deconvolution_op->dynamic_context.subconv =
        xnn_allocate_zero_simd_memory(sizeof(struct subconv_op_context));
    if (deconvolution_op->dynamic_context.subconv == NULL) {
      xnn_log_error("failed to allocate %zu bytes for %s operator descriptor",
                    sizeof(struct subconv_op_context),
                    xnn_operator_type_to_string(operator_type));
      goto error;
    }
  } else {
    deconvolution_op->dynamic_context.igemm =
        xnn_allocate_zero_simd_memory(sizeof(struct igemm_op_context));
    if (deconvolution_op->dynamic_context.igemm == NULL) {
      xnn_log_error("failed to allocate %zu bytes for %s operator descriptor",
                    sizeof(struct igemm_op_context),
                    xnn_operator_type_to_string(operator_type));
      goto error;
    }
  }
  const size_t aligned_total_weights_size = round_up_po2(
      packed_group_weights_size * groups, XNN_ALLOCATION_ALIGNMENT);

  struct xnn_weights_cache_look_up_key cache_key;
  cache_key.seed = groups ^ group_input_channels ^ group_output_channels ^
                   kernel_size ^ nr ^ kr ^ sr ^ ukernel_type;
  cache_key.kernel = kernel;
  cache_key.bias = bias;
  cache_key.fingerprint_id = context->fingerprint_id;
  size_t cache_offset = XNN_CACHE_NOT_FOUND;
  if (use_weights_cache(deconvolution_op)) {
    cache_offset =
        xnn_weights_cache_look_up(deconvolution_op->weights_cache, &cache_key);
  }
  const bool weights_already_cached = cache_offset != XNN_CACHE_NOT_FOUND;

  if (ukernel_type == xnn_microkernel_type_subconv2d) {
    struct subconvolution_params* subconvolution_params =
        deconvolution_op->convolution_op->subconvolution_buffer;
    // On a cache hit, the weights are offsets from the start of the packed
    // weights until reshape rebases them onto the cached weights.
    uintptr_t subkernel_weights_offset = 0;
    for (size_t offset_y = 0; offset_y < stride_height; offset_y++) {
      for (size_t offset_x = 0; offset_x < stride_width; offset_x++) {
        const size_t subkernel_height =
            divide_round_up(kernel_height - offset_y, stride_height);
        const size_t subkernel_width =
            divide_round_up(kernel_width - offset_x, stride_width);
        size_t subkernel_size;
        if (!xnn_safe_mul(subkernel_height, subkernel_width, &subkernel_size)) {
          return xnn_status_invalid_parameter;
        }

        subconvolution_params->indirection_x_stride =
            sizeof(void*) * subkernel_size;
        subconvolution_params->w_stride =
            extra_weights_bytes + bias_element_size +
            ((k_stride * subkernel_size) << log2_filter_element_size);
        if (weights_already_cached) {
          subconvolution_params->weights = (void*)subkernel_weights_offset;
          subkernel_weights_offset +=
              n_stride * subconvolution_params->w_stride;
        }
        subconvolution_params++;
      }
    }
  }

  if (weights_already_cached) {
    deconvolution_op->packed_weights.offset = cache_offset;
  } else {
    void* weights_ptr = xnn_get_pointer_to_write_weights(
        deconvolution_op, aligned_total_weights_size);
    if (weights_ptr == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for %s operator packed weights",
          aligned_total_weights_size,
          xnn_operator_type_to_string(operator_type));
      goto error;
    }
    xnn_log_debug("allocated %zu bytes for packed weights in %s operator",
                  aligned_total_weights_size,
                  xnn_operator_type_to_string(operator_type));
    if (extra_weights_bytes > 0) {
      // TODO(b/402602597): We shouldn't need this initialization.
      memset(weights_ptr, 0, aligned_total_weights_size);
    }
    switch (ukernel_type) {
      case xnn_microkernel_type_igemm:
        pack_conv_goki_w(groups, group_output_channels, kernel_size,
                         group_input_channels, nr, kr, sr, kernel, bias,
                         /*scale=*/scale_params, weights_ptr,
                         nr * extra_weights_bytes, packing_params);
        break;
      case xnn_microkernel_type_subconv2d:
        pack_deconv_goki_w(
            groups, group_output_channels, kernel_height, kernel_width,
            group_input_channels, stride_height, stride_width, nr, kr, sr,
            kernel, bias, /*scale=*/scale_params, weights_ptr,
            nr * extra_weights_bytes,
            deconvolution_op->convolution_op->subconvolution_buffer,
            packing_params);
        // We assume that the first subconvolution param weights point to the
        // start of the weights, this is used to check if the weights cache has
        // moved.
        assert(
            deconvolution_op->convolution_op->subconvolution_buffer->weights ==
            weights_ptr);
        break;
      default:
        XNN_UNREACHABLE;
    }

    if (ukernel_type == xnn_microkernel_type_subconv2d) {
      if (kernel_scale_params != NULL) {
        assert(init_kernel_scale_params != NULL);

        const float* kernel_scale_params_ptr = kernel_scale_params;
        for (uint32_t group = 0; group < groups; group++) {
          struct subconvolution_params* subconvolution_params =
              deconvolution_op->convolution_op->subconvolution_buffer;
          for (size_t sh = 0; sh < stride_height; sh++) {
            for (size_t sw = 0; sw < stride_width; sw++) {
              void* group_weights =
                  (void*)((uintptr_t)subconvolution_params->weights +
                          group * packed_group_weights_size +
                          bias_element_size * gemm_config->nr);
              const size_t subkernel_height =
                  divide_round_up(kernel_height - sh, stride_height);
              const size_t subkernel_width =
                  divide_round_up(kernel_width - sw, stride_width);
              size_t subkernel_size;
              if (!xnn_safe_mul(subkernel_height, subkernel_width,
                                &subkernel_size)) {
                return xnn_status_invalid_parameter;
              }
              group_weights =
                  (void*)((uintptr_t)group_weights +
                          gemm_config->nr * ((subkernel_size * k_stride
                                              << log2_filter_element_size)));
              const size_t weights_stride =
                  (subkernel_size * k_stride << log2_filter_element_size) +
                  bias_element_size + extra_weights_bytes;
              init_kernel_scale_params(group_output_channels, gemm_config->nr,
                                       gemm_config->nr * weights_stride,
                                       kernel_scale_params_ptr, group_weights);
              subconvolution_params++;
            }
          }
          kernel_scale_params_ptr += group_output_channels;
        }
      }

      if (scale_params != NULL) {
        assert(init_scale_params != NULL);

        const float* scale_params_ptr = scale_params;
        for (uint32_t group = 0; group < groups; group++) {
          struct subconvolution_params* subconvolution_params =
              deconvolution_op->convolution_op->subconvolution_buffer;
          for (size_t sh = 0; sh < stride_height; sh++) {
            for (size_t sw = 0; sw < stride_width; sw++) {
              void* group_weights =
                  (void*)((uintptr_t)subconvolution_params->weights +
                          group * packed_group_weights_size +
                          bias_element_size * gemm_config->nr);
              const size_t subkernel_height =
                  divide_round_up(kernel_height - sh, stride_height);
              const size_t subkernel_width =
                  divide_round_up(kernel_width - sw, stride_width);
              size_t subkernel_size;
              if (!xnn_safe_mul(subkernel_height, subkernel_width,
                                &subkernel_size)) {
                return xnn_status_invalid_parameter;
              }
              group_weights =
                  (void*)((uintptr_t)group_weights +
                          gemm_config->nr * ((subkernel_size * k_stride
                                              << log2_filter_element_size)));
              if (kernel_scale_params != NULL) {
                group_weights = (void*)((uintptr_t)group_weights +
                                        gemm_config->nr * sizeof(float));
              }
              const size_t weights_stride =
                  (subkernel_size * k_stride << log2_filter_element_size) +
                  bias_element_size + extra_weights_bytes;
              init_scale_params(group_output_channels, gemm_config->nr,
                                gemm_config->nr * weights_stride,
                                scale_params_ptr, group_weights);
              subconvolution_params++;
            }
          }
          scale_params_ptr += group_output_channels;
        }
      }
    } else {
      if (kernel_scale_params != NULL) {
        assert(init_kernel_scale_params != NULL);

        void* group_weights =
            (void*)((uintptr_t)weights_ptr +
                    gemm_config->nr *
                        ((kernel_size * k_stride << log2_filter_element_size) +
                         bias_element_size));
        const size_t weights_stride =
            (kernel_size * k_stride << log2_filter_element_size) +
            bias_element_size + extra_weights_bytes;
        for (uint32_t group = 0; group < groups; group++) {
          init_kernel_scale_params(group_output_channels, gemm_config->nr,
                                   gemm_config->nr * weights_stride,
                                   kernel_scale_params, group_weights);
          kernel_scale_params += group_output_channels;
          group_weights =
              (void*)((uintptr_t)group_weights + n_stride * weights_stride);
        }
      }

      if (scale_params != NULL) {
        assert(init_scale_params != NULL);

        void* group_weights =
            (void*)((uintptr_t)weights_ptr +
                    gemm_config->nr *
                        ((kernel_size * k_stride << log2_filter_element_size) +
                         bias_element_size));
        if (kernel_scale_params != NULL) {
          group_weights = (void*)((uintptr_t)group_weights +
                                  gemm_config->nr * sizeof(float));
        }
        const size_t weights_stride =
            (kernel_size * k_stride << log2_filter_element_size) +
            bias_element_size + extra_weights_bytes;
        for (uint32_t group = 0; group < groups; group++) {
          init_scale_params(group_output_channels, gemm_config->nr,
                            gemm_config->nr * weights_stride, scale_params,
                            group_weights);
          scale_params += group_output_channels;
          group_weights =
              (void*)((uintptr_t)group_weights + n_stride * weights_stride);
        }
      }
    }

    if (use_weights_cache(deconvolution_op)) {
      deconvolution_op->packed_weights.offset =
          xnn_look_up_or_insert_weights_cache(deconvolution_op->weights_cache,
                                              &cache_key, weights_ptr,
                                              aligned_total_weights_size);
    }
  }

  const size_t zero_size =
      (k_stride << log2_input_element_size) + XNN_EXTRA_BYTES;
  deconvolution_op->convolution_op->zero_size = zero_size;
  deconvolution_op->zero_buffer = xnn_allocate_simd_memory(zero_size);
  if (deconvolution_op->zero_buffer == NULL) {
    xnn_log_error("failed to allocate %zu bytes for %s operator zero padding",
                  zero_size, xnn_operator_type_to_string(operator_type));
    goto error;
  }
  memset(deconvolution_op->zero_buffer, input_padding_byte, zero_size);

  deconvolution_op->convolution_op->padding_top = output_padding_top;
  deconvolution_op->convolution_op->padding_right = output_padding_right;
  deconvolution_op->convolution_op->padding_bottom = output_padding_bottom;
  deconvolution_op->convolution_op->padding_left = output_padding_left;

  deconvolution_op->convolution_op->kernel_height = kernel_height;
  deconvolution_op->convolution_op->kernel_width = kernel_width;
  deconvolution_op->convolution_op->stride_height = stride_height;
  deconvolution_op->convolution_op->stride_width = stride_width;
  deconvolution_op->convolution_op->dilation_height = dilation_height;
  deconvolution_op->convolution_op->dilation_width = dilation_width;
  deconvolution_op->convolution_op->groups = groups;
  deconvolution_op->convolution_op->group_input_channels = group_input_channels;
  deconvolution_op->convolution_op->group_output_channels =
      group_output_channels;
  deconvolution_op->input_pixel_stride = input_pixel_stride;
  deconvolution_op->output_pixel_stride = output_pixel_stride;

  memcpy(&deconvolution_op->params, params, params_size);
  deconvolution_op->type = operator_type;
  deconvolution_op->ukernel.type = ukernel_type;
  deconvolution_op->ukernel.igemm->mr = mr;
  deconvolution_op->ukernel.igemm->nr = nr;
  deconvolution_op->ukernel.igemm->kr = kr;
  deconvolution_op->ukernel.igemm->sr = sr;
  deconvolution_op->ukernel.igemm->mr_packed = mr_packed;
  deconvolution_op->flags = flags;

  assert(XNN_MAX_MR >= mr);
  for (size_t i = 0; i < mr; i++) {
    deconvolution_op->ukernel.igemm->gemm_cases[i] = gemm_ukernels->gemm[i];
    deconvolution_op->ukernel.igemm->igemm_cases[i] = gemm_ukernels->igemm[i];
  }

  deconvolution_op->state = xnn_run_state_invalid;

  *deconvolution_op_out = deconvolution_op;
  return xnn_status_success;

error:
  xnn_delete_operator(deconvolution_op);
  return status;
}

struct deconv2d_variant;
typedef enum xnn_status (*deconv2d_setup_function)(
    const struct deconv2d_variant* variant, struct deconv2d_context* context);

static enum xnn_status check_input_scale(const struct deconv2d_variant* variant,
                                         struct deconv2d_context* context) {
  if (context->input_scale <= 0.0f || !isnormal(context->input_scale)) {
    xnn_log_error(
        "failed to create %s operator with %.7g input scale: scale must be "
        "finite, normalized, and positive",
        xnn_operator_type_to_string(context->operator_type), context->input_scale);
    return xnn_status_invalid_parameter;
  }
  return xnn_status_success;
}

// Allocates an array for the scale params and computes them.
//
// The array is assigned to `context->scale_params`.
static enum xnn_status compute_scale_params_qs8_qc8w(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  size_t output_channels = 0;
  size_t output_channels_bytes = 0;
  if (!xnn_safe_mul(context->groups, context->group_output_channels,
                    &output_channels) ||
      !xnn_safe_mul(output_channels, sizeof(float), &output_channels_bytes)) {
    xnn_log_error(
        "failed to create %s operator: scale parameter size overflows size_t",
        xnn_operator_type_to_string(context->operator_type));
    return xnn_status_invalid_parameter;
  }
  // This buffer is released in the `cleanup` function.
  context->scale_params_for_cleanup =
      xnn_allocate_simd_memory(output_channels_bytes);
  float* const scale_params = context->scale_params_for_cleanup;
  if (scale_params == NULL) {
    xnn_log_error(
        "failed to allocate %zu bytes for %s operator packed weights",
        output_channels_bytes,
        xnn_operator_type_to_string(context->operator_type));
    return xnn_status_out_of_memory;
  }

  if (!context->kernel_scale) {
    // This buffer is released in the `cleanup` function.
    context->kernel_scale_for_cleanup = xnn_allocate_simd_memory(
      output_channels_bytes);
    if (context->kernel_scale_for_cleanup == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for %s operator packed weights",
          output_channels_bytes,
          xnn_operator_type_to_string(context->operator_type));
      return xnn_status_out_of_memory;
    }
    context->kernel_scale = context->kernel_scale_for_cleanup;
    float* const kernel_scale = context->kernel_scale_for_cleanup;
    for (size_t output_channel = 0; output_channel < output_channels; ++output_channel) {
      kernel_scale[output_channel] = context->kernel_scale_value;
    }
  }

  for (size_t output_channel = 0; output_channel < output_channels;
       output_channel++) {
    scale_params[output_channel] = context->input_scale *
                                   context->kernel_scale[output_channel] /
                                   context->output_scale;
    if (scale_params[output_channel] >= 256.0f) {
      xnn_log_error(
          "failed to create %s operator with %.7g input scale, %.7g kernel "
          "scale, and %.7g output scale in output channel #%zu: requantization "
          "scale %.7g is greater or equal to 256.0",
          xnn_operator_type_to_string(context->operator_type),
          context->input_scale, context->kernel_scale[output_channel],
          context->output_scale, output_channel, scale_params[output_channel]);
      return xnn_status_unsupported_parameter;
    }
  }

  context->scale_params = scale_params;
  context->init_scale_params = xnn_init_qs8_qc8w_scale_fp32_params;
  context->input_padding_byte = context->input_zero_point;

  return xnn_status_success;
}

// Computes a single scale parameter and stores it in
// `context->kernel_scale_value`.
static enum xnn_status compute_scale_params_value(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  context->requantization_scale_value = context->input_scale *
                                context->kernel_scale_value /
                                context->output_scale;
  if (context->requantization_scale_value >= 256.0f) {
    xnn_log_error(
        "failed to create %s operator with %.7g input scale, %.7g kernel "
        "scale, and %.7g output scale: requantization scale %.7g is greater or "
        "equal to 256.0",
        xnn_operator_type_to_string(xnn_operator_type_deconvolution_nhwc_qu8),
        context->input_scale, context->kernel_scale_value,
        context->output_scale, context->requantization_scale_value);
    return xnn_status_unsupported_parameter;
  }

  context->input_padding_byte = context->input_zero_point;

  return xnn_status_success;
}

static enum xnn_status compute_scale_params_qx8_f32(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  context->init_scale_params = xnn_init_qs8_qc8w_scale_fp32_params;
  context->init_kernel_scale_params = xnn_init_qs8_qc8w_scale_fp32_params;
  context->scale_params = context->bias;
  context->bias = NULL;
  context->kernel_scale_params = context->kernel_scale;
  return xnn_status_success;
}

static enum xnn_status check_kernel_scale_value(const struct deconv2d_variant* variant,
                                         struct deconv2d_context* context) {
  if (context->kernel_scale_value <= 0.0f || !isnormal(context->kernel_scale_value)) {
    xnn_log_error(
        "failed to create %s operator with %.7g kernel scale: scale must be "
        "finite, normalized, and positive",
        xnn_operator_type_to_string(context->operator_type), context->kernel_scale_value);
    return xnn_status_invalid_parameter;
  }
  return xnn_status_success;
}

static enum xnn_status check_output_scale(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  if (context->output_scale <= 0.0f || !isnormal(context->output_scale)) {
    xnn_log_error(
        "failed to create %s operator with %.7g output scale: scale must be "
        "finite, normalized, and positive",
        xnn_operator_type_to_string(context->operator_type),
        context->output_scale);
    return xnn_status_invalid_parameter;
  }
  return xnn_status_success;
}

static enum xnn_status check_output_bounds(const struct deconv2d_variant* variant, struct deconv2d_context* context) {
    if (isnan(context->output_min)) {
    xnn_log_error(
        "failed to create %s operator with NaN output lower bound: lower bound "
        "must be non-NaN",
        xnn_operator_type_to_string(context->operator_type));
    return xnn_status_invalid_parameter;
  }

  if (isnan(context->output_max)) {
    xnn_log_error(
        "failed to create %s operator with NaN output upper bound: upper bound "
        "must be non-NaN",
        xnn_operator_type_to_string(context->operator_type));
    return xnn_status_invalid_parameter;
  }
  if (context->output_min > context->output_max) {
    xnn_log_error(
        "failed to create %s operator with [%f, %f] output range: lower bound "
        "must be less than or equal to upper bound",
        xnn_operator_type_to_string(context->operator_type),
        context->output_min, context->output_max);
    return xnn_status_invalid_parameter;
  }
  return xnn_status_success;
}

static enum xnn_status broadcast_kernel_scale(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  if (context->kernel_scale != NULL) {
    return xnn_status_success;
  } else if (context->kernel_scale_value == 0) {
    xnn_log_error(
        "kernel scale was not specified for %s operatot packed weights",
        xnn_operator_type_to_string(context->operator_type));
    return xnn_status_invalid_parameter;
  }

  float* broadcast_kernel_scale = xnn_allocate_simd_memory(
      context->groups * context->group_output_channels * sizeof(float));
  // This is released in `cleanup`.
  context->kernel_scale_for_cleanup = broadcast_kernel_scale;
  if (broadcast_kernel_scale == NULL) {
    xnn_log_error(
        "failed to allocate %zu bytes for %s operator packed weights",
        context->groups * context->group_output_channels * sizeof(float),
        xnn_operator_type_to_string(context->operator_type));
    return xnn_status_out_of_memory;
  }
  for (size_t output_channel = 0;
       output_channel < context->groups * context->group_output_channels;
       output_channel++) {
    broadcast_kernel_scale[output_channel] = context->kernel_scale_value;
  }
  context->kernel_scale = broadcast_kernel_scale;
  return xnn_status_success;
}

static enum xnn_status setup_linear_gemm_ukernels(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  const bool linear_activation = (context->output_max == INFINITY) &&
                                 (context->output_min == -context->output_max);
  if (linear_activation &&
      context->gemm_config->linear.gemm[context->gemm_config->mr - 1]
              .function[XNN_UARCH_DEFAULT] != NULL) {
    context->gemm_ukernels = &context->gemm_config->linear;
  }
  return xnn_status_success;
}

static enum xnn_status setup_params_qs8_qc8w(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  if XNN_LIKELY (context->gemm_config->init.qs8_qc8w != NULL) {
    context->gemm_config->init.qs8_qc8w(
        &context->params_.qs8_qc8w, context->output_zero_point,
        (int8_t)context->output_min, (int8_t)context->output_max);
  }
  context->params = &context->params_.qs8_qc8w;
  context->params_size = sizeof(context->params_.qs8_qc8w);
  return xnn_status_success;
}

static enum xnn_status setup_params_qu8(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  if XNN_LIKELY (context->gemm_config->init.qu8 != NULL) {
    context->gemm_config->init.qu8(
        &context->params_.qu8, context->kernel_zero_point,
        context->requantization_scale_value, context->output_zero_point,
        (uint8_t)context->output_min, (uint8_t)context->output_max);
  }
  context->params = &context->params_.qu8;
  context->params_size = sizeof(context->params_.qu8);
  return xnn_status_success;
}

static enum xnn_status setup_params_f16(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  if XNN_LIKELY (context->gemm_config->init.f16 != NULL) {
    const xnn_float16 output_min_as_half =
        xnn_float16_from_float(context->output_min);
    const xnn_float16 output_max_as_half =
        xnn_float16_from_float(context->output_max);
    context->gemm_config->init.f16(&context->params_.f16, output_min_as_half,
                                   output_max_as_half);
  }
  context->params = &context->params_.f16;
  context->params_size = sizeof(context->params_.f16);
  return xnn_status_success;
}

static enum xnn_status setup_params_f32(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  if XNN_LIKELY (context->gemm_config->init.f32 != NULL) {
    context->gemm_config->init.f32(&context->params_.f32, context->output_min,
                                   context->output_max);
  }
  context->params = &context->params_.f32;
  context->params_size = sizeof(context->params_.f32);
  return xnn_status_success;
}

static enum xnn_status setup_packing_params_qx8_qc8w(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  context->packing_params_.qs8 = (struct xnn_qs8_packing_params){
      .input_zero_point = context->input_zero_point,
  };
  context->packing_params = &context->packing_params_;
  context->pack_conv_goki_w = context->gemm_config->pack_igemm_goki;
  context->pack_deconv_goki_w = context->gemm_config->pack_deconv_goki;
  context->extra_weights_bytes = sizeof(float);
  return xnn_status_success;
}

static enum xnn_status setup_packing_params_qu8(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  context->packing_params_.qu8 = (struct xnn_qu8_packing_params){
      .input_zero_point = context->input_zero_point,
      .kernel_zero_point = context->kernel_zero_point,
  };
  context->packing_params = &context->packing_params_;
  context->pack_conv_goki_w = xnn_pack_qu8_conv_goki_w;
  context->pack_deconv_goki_w =
      xnn_pack_qu8_deconv_goki_w;
  return xnn_status_success;
}

static enum xnn_status setup_packing_params_f16(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  context->pack_conv_goki_w = xnn_pack_f16_conv_goki_w;
  context->pack_deconv_goki_w =
      xnn_pack_f16_deconv_goki_w;
  if (context->flags & XNN_FLAG_FP32_STATIC_WEIGHTS) {
    context->pack_conv_goki_w =
        xnn_pack_f32_to_f16_conv_goki_w;
    context->pack_deconv_goki_w =
        xnn_pack_f32_to_f16_deconv_goki_w;
  }
  return xnn_status_success;
}

static enum xnn_status setup_packing_params_f32(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  context->pack_conv_goki_w = xnn_pack_f32_conv_goki_w;
  context->pack_deconv_goki_w =
      xnn_pack_f32_deconv_goki_w;
  return xnn_status_success;
}

static enum xnn_status setup_packing_params_qx8_f32_qc8w(
    const struct deconv2d_variant* variant, struct deconv2d_context* context) {
  context->packing_params_.qs8 = (struct xnn_qs8_packing_params){
      .input_zero_point = 1,
  };
  context->packing_params = &context->packing_params_;
  context->pack_conv_goki_w = xnn_pack_qs8_conv_goki_w;
  context->pack_deconv_goki_w =
      xnn_pack_qs8_deconv_goki_w;
  context->extra_weights_bytes = sizeof(float) * 2;
  return xnn_status_success;
}

static enum xnn_status cleanup_context(const struct deconv2d_variant* variant,
                               struct deconv2d_context* context) {
  xnn_release_simd_memory(context->scale_params_for_cleanup);
  context->scale_params_for_cleanup = NULL;
  xnn_release_simd_memory(context->kernel_scale_for_cleanup);
  context->kernel_scale_for_cleanup = NULL;
  xnn_release_simd_memory(context->fingerprint_data_for_cleanup);
  context->fingerprint_data_for_cleanup = NULL;
  return xnn_status_success;
}

static enum xnn_status UNUSED(const struct deconv2d_variant* variant,
                              struct deconv2d_context* context) {
  return xnn_status_success;
}

struct deconv2d_variant {
  deconv2d_setup_function check_input_scale;
  deconv2d_setup_function compute_scale_params;
  deconv2d_setup_function check_kernel_scale;
  deconv2d_setup_function check_output_scale;
  deconv2d_setup_function check_output_bounds;
  deconv2d_setup_function broadcast_kernel_scale;
  deconv2d_setup_function setup_gemm_ukernels;
  deconv2d_setup_function setup_params;
  deconv2d_setup_function setup_packing_params;

  // Variant constants
  bool dynamic_quantization;
};

static const struct deconv2d_variant qx8_qc8w_variant = {
    .check_input_scale = check_input_scale,
    .compute_scale_params = compute_scale_params_qs8_qc8w,
    .check_kernel_scale = UNUSED,
    .check_output_scale = check_output_scale,
    .check_output_bounds = check_output_bounds,
    .broadcast_kernel_scale = broadcast_kernel_scale,
    .setup_gemm_ukernels = UNUSED,
    .setup_params = setup_params_qs8_qc8w,
    .setup_packing_params = setup_packing_params_qx8_qc8w,
    .dynamic_quantization = false,
};

static const struct deconv2d_variant qu8_variant = {
    .check_input_scale = check_input_scale,
    .compute_scale_params = compute_scale_params_value,
    .check_kernel_scale = check_kernel_scale_value,
    .check_output_scale = check_output_scale,
    .check_output_bounds = check_output_bounds,
    .broadcast_kernel_scale = UNUSED,
    .setup_gemm_ukernels = UNUSED,
    .setup_params = setup_params_qu8,
    .setup_packing_params = setup_packing_params_qu8,
    .dynamic_quantization = false,
};

static const struct deconv2d_variant f16_variant = {
    .check_input_scale = UNUSED,
    .compute_scale_params = UNUSED,
    .check_kernel_scale = UNUSED,
    .check_output_scale = UNUSED,
    .check_output_bounds = check_output_bounds,
    .broadcast_kernel_scale = UNUSED,
    .setup_gemm_ukernels = setup_linear_gemm_ukernels,
    .setup_params = setup_params_f16,
    .setup_packing_params = setup_packing_params_f16,
    .dynamic_quantization = false,
};

static const struct deconv2d_variant f32_variant = {
    .check_input_scale = UNUSED,
    .compute_scale_params = UNUSED,
    .check_kernel_scale = UNUSED,
    .check_output_scale = UNUSED,
    .check_output_bounds = check_output_bounds,
    .broadcast_kernel_scale = UNUSED,
    .setup_gemm_ukernels = setup_linear_gemm_ukernels,
    .setup_params = setup_params_f32,
    .setup_packing_params = setup_packing_params_f32,
    .dynamic_quantization = false,
};

static const struct deconv2d_variant qx8_f32_qc8w_variant = {
    .check_input_scale = UNUSED,
    .compute_scale_params = compute_scale_params_qx8_f32,
    .check_kernel_scale = UNUSED,
    .check_output_scale = UNUSED,
    .check_output_bounds = check_output_bounds,
    .broadcast_kernel_scale = UNUSED,
    .setup_gemm_ukernels = UNUSED,
    .setup_params = setup_params_f32,
    .setup_packing_params = setup_packing_params_qx8_f32_qc8w,
    .dynamic_quantization = true,
};

static enum xnn_status setup_variant_and_gemm_config(
    const struct deconv2d_variant** variant, struct deconv2d_context* context) {
  const struct deconv2d_variant* variant_tmp = NULL;
  switch (context->operator_type) {
    case xnn_operator_type_deconvolution_nhwc_f16:
      context->gemm_config = xnn_init_f16_gemm_config(context->flags);
      variant_tmp = &f16_variant;
      break;
    case xnn_operator_type_deconvolution_nhwc_f32: {
      context->gemm_config = xnn_init_f32_igemm_config();
      variant_tmp = &f32_variant;
      const struct xnn_gemm_config* gemm_nr2_config =
          xnn_init_f32_gemm_nr2_config(context->flags);
      if (context->gemm_config == NULL || gemm_nr2_config == NULL) {
        context->gemm_config = NULL;
        break;
      }
      if (context->gemm_config->nr > context->group_output_channels) {
        // Default micro-kernel is suboptimal. Try to find a better
        // micro-kernel.
        if (gemm_nr2_config->minmax.igemm[gemm_nr2_config->mr - 1]
                .function[XNN_UARCH_DEFAULT] != NULL) {
          context->gemm_config = gemm_nr2_config;
          context->fingerprint_id_nr2 = xnn_fingerprint_id_helper_nr2;
        }
      }
      break;
    }
    case xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w:
      context->gemm_config = xnn_init_pqs8_qc8w_gemm_config();
      variant_tmp = &qx8_qc8w_variant;
      break;
    case xnn_operator_type_deconvolution_nhwc_qd8_f32_qc8w:
      context->gemm_config = xnn_init_qd8_f32_qc8w_gemm_config();
      variant_tmp = &qx8_f32_qc8w_variant;
      break;
    case xnn_operator_type_deconvolution_nhwc_qdu8_f32_qc8w:
      context->gemm_config = xnn_init_qdu8_f32_qc8w_igemm_config();
      variant_tmp = &qx8_f32_qc8w_variant;
      break;
    case xnn_operator_type_deconvolution_nhwc_qs8_qc8w:
      context->gemm_config = xnn_init_qs8_qc8w_gemm_config();
      variant_tmp = &qx8_qc8w_variant;
      break;
    case xnn_operator_type_deconvolution_nhwc_qs8:
      context->gemm_config = xnn_init_qs8_qc8w_gemm_config();
      variant_tmp = &qx8_qc8w_variant;
      break;
    case xnn_operator_type_deconvolution_nhwc_qu8:
      context->gemm_config = xnn_init_qu8_gemm_config();
      variant_tmp = &qu8_variant;
      break;
    default:
      xnn_log_error(
          "Could not select gemm config for operator %s: unhandled operator "
          "type",
          xnn_operator_type_to_string(context->operator_type));
      return xnn_status_invalid_state;
  }
  if (context->gemm_config == NULL) {
    xnn_log_error(
        "failed to setup gemm config for %s operator: unsupported hardware configuration",
        xnn_operator_type_to_string(context->operator_type));
    return xnn_status_unsupported_hardware;
  }
  if (variant) {
    if (!variant_tmp) {
      xnn_log_error(
          "failed to select variant for %s operator: unsupported hardware configuration",
          xnn_operator_type_to_string(context->operator_type));
      return xnn_status_unsupported_hardware;
    }
    *variant = variant_tmp;
  }
  return xnn_status_success;
}

static enum xnn_status setup_fingerprint_id(
    struct deconv2d_context* context, bool* should_fingerprint) {
  // This avoids an infinite recursion. We only attempt to fingerprint a
  // function if this is true.
  context->should_fingerprint = context->fingerprint_id == 0;
  switch (context->operator_type) {
    case xnn_operator_type_deconvolution_nhwc_f16:
      context->fingerprint_id = xnn_fingerprint_id_deconvolution2d_nhwc_f16_f16_f16;
      break;
    case xnn_operator_type_deconvolution_nhwc_f32:
      context->fingerprint_id = xnn_fingerprint_id_deconvolution2d_nhwc_f32_f32_f32;
      break;
    case xnn_operator_type_deconvolution_nhwc_qs8:
      context->fingerprint_id = xnn_fingerprint_id_deconvolution2d_nhwc_qs8_qs8_qs8;
      break;
    case xnn_operator_type_deconvolution_nhwc_qs8_qc8w:
      context->fingerprint_id = xnn_fingerprint_id_deconvolution2d_nhwc_qs8_qs8_qc8w;
      break;
    case xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w:
      context->fingerprint_id = xnn_fingerprint_id_deconvolution2d_nhwc_pqs8_qs8_qc8w;
      break;
    case xnn_operator_type_deconvolution_nhwc_qd8_f32_qc8w:
      context->fingerprint_id = xnn_fingerprint_id_deconvolution2d_nhwc_qd8_f32_qc8w;
      break;
    case xnn_operator_type_deconvolution_nhwc_qdu8_f32_qc8w:
      context->fingerprint_id = xnn_fingerprint_id_deconvolution2d_nhwc_qdu8_f32_qc8w;
      break;
    case xnn_operator_type_deconvolution_nhwc_qu8:
      context->fingerprint_id = xnn_fingerprint_id_deconvolution2d_nhwc_qu8_qu8_qu8;
      break;
    default:
      xnn_log_error(
          "Unhandled fingerprint id (%s) when generating deconvolution fingerprint data",
          xnn_operator_type_to_string(context->operator_type));
      return xnn_status_invalid_parameter;
  }
  context->fingerprint_id =
      context->fingerprint_id | context->fingerprint_id_nr2 |
      (is_subconv2d(context) ? xnn_fingerprint_id_helper_subconv2d : 0);
  return xnn_status_success;
}

static enum xnn_status create_deconvolution2d_nhwc_helper(
    struct deconv2d_context* context) {
  const struct deconv2d_variant* variant;
  enum xnn_status status = xnn_status_uninitialized;
  bool should_fingerprint = false;
  XNN_IF_ERROR_GOTO(error, setup_variant_and_gemm_config(&variant, context));
  XNN_IF_ERROR_GOTO(error, setup_fingerprint_id(context, &should_fingerprint));
  if (context->should_fingerprint) {
    XNN_IF_ERROR_GOTO(error, xnn_fingerprint_deconvolution2d_nhwc(context->fingerprint_id));
  }
  XNN_IF_ERROR_GOTO(error, variant->check_input_scale(variant, context));
  XNN_IF_ERROR_GOTO(error, variant->compute_scale_params(variant, context));
  XNN_IF_ERROR_GOTO(error, variant->check_kernel_scale(variant, context));
  XNN_IF_ERROR_GOTO(error, variant->check_output_scale(variant, context));
  XNN_IF_ERROR_GOTO(error, variant->check_output_bounds(variant, context));
  XNN_IF_ERROR_GOTO(error, variant->broadcast_kernel_scale(variant, context));
  context->gemm_ukernels = &context->gemm_config->minmax;
  XNN_IF_ERROR_GOTO(error, variant->setup_gemm_ukernels(variant, context));
  XNN_IF_ERROR_GOTO(error, variant->setup_params(variant, context));
  XNN_IF_ERROR_GOTO(error, variant->setup_packing_params(variant, context));
  XNN_IF_ERROR_GOTO(error, create_deconvolution2d_nhwc(context));
error:
  cleanup_context(variant, context);
  return status;
}

// Returns the given `buffer` pointer, then advances it by `bytes` bytes,
// rounded up to `XNN_ALLOCATION_ALIGNMENT`.
static void* get_and_advance_simd_buffer(uint8_t** buffer, size_t bytes) {
  uint8_t* const res = *buffer;
  *buffer += bytes + (XNN_ALLOCATION_ALIGNMENT - (bytes % XNN_ALLOCATION_ALIGNMENT));
  return res;
};

static enum xnn_status generate_fingerprint_parameters(struct deconv2d_context* context) {
  // Common parameters.
  context->output_padding_top = 1;
  context->output_padding_right = 1;
  context->output_padding_bottom = 1;
  context->output_padding_left = 1;
  context->kernel_height = 3;
  context->kernel_width = 3;
  context->stride_height = 1;
  context->stride_width = 1;
  context->dilation_height = 1;
  context->dilation_width = 1;
  context->groups = 2;
  context->group_input_channels = 23;
  context->group_output_channels = 48;
  context->input_pixel_stride = context->groups * context->group_input_channels;
  context->output_pixel_stride = context->groups * context->group_output_channels;

  // Variant specific parameters.
  switch (context->fingerprint_id & ~xnn_fingerprint_id_helper_flag_mask) {
    case xnn_fingerprint_id_deconvolution2d_nhwc_f16_f16_f16:
      context->output_min = FLT_MIN;
      context->output_max = FLT_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_f16;
      break;
    case xnn_fingerprint_id_deconvolution2d_nhwc_f32_f32_f32:
      context->output_min = FLT_MIN;
      context->output_max = FLT_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_f32;
      break;
    case xnn_fingerprint_id_deconvolution2d_nhwc_pqs8_qs8_qc8w:
      context->input_zero_point = 0;
      context->input_scale = 1;
      // `context->kernel_scale` is set below.
      context->output_zero_point = 0;
      context->output_scale = 1;
      context->output_min = INT8_MIN;
      context->output_max = INT8_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w;
      break;
    case xnn_fingerprint_id_deconvolution2d_nhwc_pqs8_qs8_qs8:
      context->input_zero_point = 0;
      context->input_scale = 1;
      context->kernel_scale_value = 1;
      context->output_zero_point = 0;
      context->output_scale = 1;
      context->output_min = INT8_MIN;
      context->output_max = INT8_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w;
      break;
    case xnn_fingerprint_id_deconvolution2d_nhwc_qd8_f32_qc8w:
      // `context->kernel_scale` is set below.
      context->output_min = FLT_MIN;
      context->output_max = FLT_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_qd8_f32_qc8w;
      break;
    case xnn_fingerprint_id_deconvolution2d_nhwc_qdu8_f32_qc8w:
      // `context->kernel_scale` is set below.
      context->output_min = FLT_MIN;
      context->output_max = FLT_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_qdu8_f32_qc8w;
      break;
    case xnn_fingerprint_id_deconvolution2d_nhwc_qs8_qs8_qc8w:
      context->input_zero_point = 0;
      context->input_scale = 1;
      // `context->kernel_scale` is set below.
      context->output_zero_point = 0;
      context->output_scale = 1;
      context->output_min = INT8_MIN;
      context->output_max = INT8_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_qs8_qc8w;
      break;
    case xnn_fingerprint_id_deconvolution2d_nhwc_qs8_qs8_qs8:
      context->input_zero_point = 0;
      context->input_scale = 1;
      // `context->kernel_scale` is set below.
      context->output_zero_point = 0;
      context->output_scale = 1;
      context->output_min = INT8_MIN;
      context->output_max = INT8_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_qs8;
      break;
    case xnn_fingerprint_id_deconvolution2d_nhwc_qu8_qu8_qu8:
      context->input_zero_point = 0;
      context->input_scale = 1;
      context->kernel_scale_value = 1;
      context->output_zero_point = 0;
      context->output_scale = 1;
      context->output_min = 0;
      context->output_max = UINT8_MAX;
      context->operator_type = xnn_operator_type_deconvolution_nhwc_qu8;
      break;
    default:
      xnn_log_error(
          "Unhandled fingerprint id (%s) when generating deconvolution fingerprint data",
          xnn_fingerprint_id_to_string(context->fingerprint_id));
      return xnn_status_invalid_parameter;
  }

  XNN_RETURN_IF_ERROR(setup_variant_and_gemm_config(/*variant=*/NULL, context));

  // Adjust the context depending on given flags.
  if (context->fingerprint_id & xnn_fingerprint_id_helper_subconv2d) {
    context->stride_height = 2;
    context->stride_width = 2;
  }
  if (context->fingerprint_id & xnn_fingerprint_id_helper_nr2) {
    context->group_output_channels = context->gemm_config->nr - 1;
    context->output_pixel_stride = context->groups * context->group_output_channels;
    // Redo the gemm config setup to pick-up the other gemm config.
    XNN_RETURN_IF_ERROR(setup_variant_and_gemm_config(/*variant=*/NULL, context));
  }

  // Set `context->kernel_scale` when needed.
  if (context->input_scale && !context->kernel_scale_value) {
    const size_t kernel_scale_size = context->groups * context->group_output_channels;
    const size_t kernel_scale_size_bytes = kernel_scale_size * sizeof(float);
    float* kernel_scale = xnn_allocate_simd_memory(kernel_scale_size_bytes);
    context->kernel_scale_for_cleanup = kernel_scale;
    context->kernel_scale = kernel_scale;
  }

  {  // Generate kernel data.
    size_t kernel_bytes;
    if (!xnn_safe_mul(context->groups, context->group_output_channels, &kernel_bytes) ||
        !xnn_safe_mul(kernel_bytes, context->kernel_height, &kernel_bytes) ||
        !xnn_safe_mul(kernel_bytes, context->kernel_width, &kernel_bytes) ||
        !xnn_safe_mul(kernel_bytes, context->group_input_channels, &kernel_bytes) ||
        !xnn_safe_mul(kernel_bytes,
                       (size_t) 1 << context->gemm_config->log2_filter_element_size,
                       &kernel_bytes)) {
      xnn_log_error(
          "failed to create %s operator: kernel size overflows size_t",
          xnn_operator_type_to_string(context->operator_type));
      return xnn_status_invalid_parameter;
    }
    const size_t bias_bytes = context->groups * context->group_output_channels *
                              context->gemm_config->bias_element_size;

    const bool set_kernel_scale =
        context->input_scale && !context->kernel_scale_value;
    const size_t kernel_scale_size =
        set_kernel_scale ? context->groups * context->group_output_channels : 0;
    const size_t kernel_scale_bytes = kernel_scale_size * sizeof(float);
    const size_t bytes = kernel_bytes + bias_bytes + kernel_scale_bytes +
                         XNN_ALLOCATION_ALIGNMENT * 2;
    uint8_t* buffer = xnn_allocate_simd_memory(bytes);
    if (!buffer) {
      xnn_log_error(
          "Could not allocate %zu bytes when generating deconvolution "
          "fingerprint (%s) data",
          bytes, xnn_fingerprint_id_to_string(context->fingerprint_id));
      return xnn_status_out_of_memory;
    }
    fill_fingerprint_buffer(buffer, bytes);
    context->fingerprint_data_for_cleanup = buffer;
    context->kernel = get_and_advance_simd_buffer(&buffer, kernel_bytes);
    context->bias = get_and_advance_simd_buffer(&buffer, bias_bytes);
    if (set_kernel_scale) {
      float* kernel_scale =
          get_and_advance_simd_buffer(&buffer, kernel_scale_bytes);
      context->kernel_scale = kernel_scale;
      for (size_t i = 0; i < kernel_scale_size; ++i) {
        kernel_scale[i] = 1;
      }
    }
  }
  return xnn_status_success;
}


enum xnn_status xnn_fingerprint_deconvolution2d_nhwc(
    const enum xnn_fingerprint_id fingerprint_id) {
  struct fingerprint_context f_context =
      create_fingerprint_context(fingerprint_id);
  if (f_context.status != xnn_status_uninitialized) {
    // The fingerprint either already exists or an error was returned.
    if (f_context.status != xnn_status_success) {
      xnn_log_error("Error creating fingerprint context for %s",
                    xnn_fingerprint_id_to_string(fingerprint_id));
    }
    return f_context.status;
  }
  enum xnn_status status = f_context.status;
  struct deconv2d_context context = {.fingerprint_id = fingerprint_id,
                                     .weights_cache = &f_context.cache,
                                     .deconvolution_op_out = &f_context.op};
  XNN_IF_ERROR_GOTO(error, generate_fingerprint_parameters(&context));
  XNN_IF_ERROR_GOTO(error, create_deconvolution2d_nhwc_helper(&context));
error:
  finalize_fingerprint_context(&f_context);
  return status;
}

enum xnn_status xnn_create_deconvolution2d_nhwc_qs8_qc8w(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride,
    int8_t input_zero_point, float input_scale, const float* kernel_scale,
    const int8_t* kernel, const int32_t* bias, int8_t output_zero_point,
    float output_scale, int8_t output_min, int8_t output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_qs8_qc8w,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .input_zero_point = input_zero_point,
      .input_scale = input_scale,
      .kernel_scale = kernel_scale,
      .kernel = kernel,
      .bias = bias,
      .output_zero_point = output_zero_point,
      .output_scale = output_scale,
      .output_min = output_min,
      .output_max = output_max,
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_pqs8_qs8_qc8w(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride,
    int8_t input_zero_point, float input_scale, const float* kernel_scale,
    const int8_t* kernel, const int32_t* bias, int8_t output_zero_point,
    float output_scale, int8_t output_min, int8_t output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .input_zero_point = input_zero_point,
      .input_scale = input_scale,
      .kernel_scale = kernel_scale,
      .kernel = kernel,
      .bias = bias,
      .output_zero_point = output_zero_point,
      .output_scale = output_scale,
      .output_min = output_min,
      .output_max = output_max,
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_qs8(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride,
    int8_t input_zero_point, float input_scale, float kernel_scale,
    const int8_t* kernel, const int32_t* bias, int8_t output_zero_point,
    float output_scale, int8_t output_min, int8_t output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_qs8,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .input_zero_point = input_zero_point,
      .input_scale = input_scale,
      .kernel_scale_value = kernel_scale,
      .kernel = kernel,
      .bias = bias,
      .output_zero_point = output_zero_point,
      .output_scale = output_scale,
      .output_min = output_min,
      .output_max = output_max,
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_pqs8_qs8_qs8(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride,
    int8_t input_zero_point, float input_scale, float kernel_scale,
    const int8_t* kernel, const int32_t* bias, int8_t output_zero_point,
    float output_scale, int8_t output_min, int8_t output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .input_zero_point = input_zero_point,
      .input_scale = input_scale,
      .kernel_scale_value = kernel_scale,
      .kernel = kernel,
      .bias = bias,
      .output_zero_point = output_zero_point,
      .output_scale = output_scale,
      .output_min = output_min,
      .output_max = output_max,
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_qu8(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride,
    uint8_t input_zero_point, float input_scale, uint8_t kernel_zero_point,
    float kernel_scale, const uint8_t* kernel, const int32_t* bias,
    uint8_t output_zero_point, float output_scale, uint8_t output_min,
    uint8_t output_max, uint32_t flags, xnn_weights_cache_t weights_cache,
    xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_qu8,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .input_zero_point = input_zero_point,
      .input_scale = input_scale,
      .kernel_zero_point = kernel_zero_point,
      .kernel_scale_value = kernel_scale,
      .kernel = kernel,
      .bias = bias,
      .output_zero_point = output_zero_point,
      .output_scale = output_scale,
      .output_min = output_min,
      .output_max = output_max,
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_f16(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride, const void* kernel,
    const void* bias, float output_min, float output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_f16,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .kernel = kernel,
      .bias = bias,
      .output_min = output_min,
      .output_max = output_max,
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_qd8_f32_qc8w(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride,
    const float* kernel_scale, const int8_t* kernel, const float* bias,
    float output_min, float output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_qd8_f32_qc8w,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .kernel_scale = kernel_scale,
      .kernel = kernel,
      .bias = bias,
      .output_min = output_min,
      .output_max = output_max,
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_qdu8_f32_qc8w(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride,
    const float* kernel_scale, const int8_t* kernel, const float* bias,
    float output_min, float output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_qdu8_f32_qc8w,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .kernel_scale = kernel_scale,
      .kernel = kernel,
      .bias = bias,
      .output_min = output_min,
      .output_max = output_max,
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_f32(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride, const float* kernel,
    const float* bias, float output_min, float output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  struct deconv2d_context context = {
      .operator_type = xnn_operator_type_deconvolution_nhwc_f32,
      .output_padding_top = output_padding_top,
      .output_padding_right = output_padding_right,
      .output_padding_bottom = output_padding_bottom,
      .output_padding_left = output_padding_left,
      .kernel_height = kernel_height,
      .kernel_width = kernel_width,
      .stride_height = stride_height,
      .stride_width = stride_width,
      .dilation_height = dilation_height,
      .dilation_width = dilation_width,
      .groups = groups,
      .group_input_channels = group_input_channels,
      .group_output_channels = group_output_channels,
      .input_pixel_stride = input_pixel_stride,
      .output_pixel_stride = output_pixel_stride,
      .kernel = kernel,
      .bias = bias,
      .output_min = output_min,
      .output_max = output_max,
      .gemm_config = xnn_init_f32_igemm_config(),
      .flags = flags,
      .weights_cache = weights_cache,
      .deconvolution_op_out = deconvolution_op_out,
  };
  return create_deconvolution2d_nhwc_helper(&context);
}

enum xnn_status xnn_create_deconvolution2d_nhwc_f32_f16(
    uint32_t output_padding_top, uint32_t output_padding_right,
    uint32_t output_padding_bottom, uint32_t output_padding_left,
    uint32_t kernel_height, uint32_t kernel_width, uint32_t stride_height,
    uint32_t stride_width, uint32_t dilation_height, uint32_t dilation_width,
    uint32_t groups, size_t group_input_channels, size_t group_output_channels,
    size_t input_pixel_stride, size_t output_pixel_stride, const void* kernel,
    const void* bias, float output_min, float output_max, uint32_t flags,
    xnn_weights_cache_t weights_cache, xnn_operator_t* deconvolution_op_out) {
  // Convert the `f16` kernel and bias to `f32` in temporary buffers.
  size_t num_kernel_entries;
  size_t kernel_bytes;
  if (!xnn_safe_mul(groups, group_input_channels, &num_kernel_entries) ||
      !xnn_safe_mul(num_kernel_entries, group_output_channels,
                    &num_kernel_entries) ||
      !xnn_safe_mul(num_kernel_entries, kernel_width, &num_kernel_entries) ||
      !xnn_safe_mul(num_kernel_entries, kernel_height, &num_kernel_entries) ||
      !xnn_safe_mul(num_kernel_entries, sizeof(float), &kernel_bytes)) {
    xnn_log_error(
        "failed to create %s operator: kernel size overflows size_t",
        xnn_operator_type_to_string(xnn_operator_type_deconvolution_nhwc_f32));
    return xnn_status_invalid_parameter;
  }
  float* fp32_kernel_buffer = (float*)xnn_allocate_memory(kernel_bytes);
  if (fp32_kernel_buffer == NULL) {
    return xnn_status_out_of_memory;
  }
  float* fp32_bias_buffer = NULL;
  const xnn_float16* f16_kernel = (const xnn_float16*)kernel;
  const xnn_float16* f16_bias = (const xnn_float16*)bias;
  for (size_t i = 0; i < num_kernel_entries; ++i) {
    fp32_kernel_buffer[i] = xnn_float16_to_float(f16_kernel[i]);
  }
  if (bias && !(flags & XNN_FLAG_FP32_STATIC_BIASES)) {
    size_t bias_size;
    size_t bias_bytes;
    if (!xnn_safe_mul(groups, group_output_channels, &bias_size) ||
        !xnn_safe_mul(bias_size, sizeof(float), &bias_bytes)) {
      xnn_log_error("failed to create %s operator: bias size overflows size_t",
                    xnn_operator_type_to_string(
                        xnn_operator_type_deconvolution_nhwc_f32));
      xnn_release_memory(fp32_kernel_buffer);
      return xnn_status_invalid_parameter;
    }
    fp32_bias_buffer = (float*)xnn_allocate_memory(bias_bytes);
    if (fp32_bias_buffer == NULL) {
      xnn_release_memory(fp32_kernel_buffer);
      return xnn_status_out_of_memory;
    }
    for (size_t i = 0; i < bias_size; ++i) {
      fp32_bias_buffer[i] = xnn_float16_to_float(f16_bias[i]);
    }
    bias = fp32_bias_buffer;
  }

  // Delegate creation to the `f32` operator.
  enum xnn_status status = xnn_create_deconvolution2d_nhwc_f32(
      output_padding_top, output_padding_right, output_padding_bottom,
      output_padding_left, kernel_height, kernel_width, stride_height,
      stride_width, dilation_height, dilation_width, groups,
      group_input_channels, group_output_channels, input_pixel_stride,
      output_pixel_stride, fp32_kernel_buffer, bias, output_min, output_max,
      flags, weights_cache, deconvolution_op_out);

  // Release temporary `f32` buffers.
  xnn_release_memory(fp32_kernel_buffer);
  xnn_release_memory(fp32_bias_buffer);

  return status;
}

static enum xnn_status reshape_igemm_path(
    xnn_operator_t deconvolution_op, size_t batch_size,
    uint32_t log2_input_element_size, uint32_t log2_filter_element_size,
    uint32_t extra_weights_element_size, uint32_t log2_output_element_size,
    bool dynamic_quantization, const void* params, size_t params_size,
    size_t* workspace_size, size_t num_threads) {
  assert(deconvolution_op->ukernel.type == xnn_microkernel_type_igemm);

  const size_t input_height = deconvolution_op->convolution_op->input_height;
  const size_t input_width = deconvolution_op->convolution_op->input_width;
  const size_t output_height = deconvolution_op->convolution_op->output_height;
  const size_t output_width = deconvolution_op->convolution_op->output_width;
  const size_t kernel_height = deconvolution_op->convolution_op->kernel_height;
  const size_t kernel_width = deconvolution_op->convolution_op->kernel_width;
  size_t kernel_size;
  if (!xnn_safe_mul(kernel_height, kernel_width, &kernel_size)) {
    return xnn_status_invalid_parameter;
  }

  const size_t groups = deconvolution_op->convolution_op->groups;
  size_t output_size = 0;
  if (!xnn_safe_mul(output_height, output_width, &output_size)) {
    xnn_log_error(
        "failed to reshape %s operator: output size overflows size_t",
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_out_of_memory;
  }
  size_t mr = deconvolution_op->ukernel.igemm->mr;
  const uint32_t nr = deconvolution_op->ukernel.igemm->nr;
  const uint32_t mr_packed = deconvolution_op->ukernel.igemm->mr_packed;
  const uint32_t kr = deconvolution_op->ukernel.igemm->kr;
  const uint32_t sr = deconvolution_op->ukernel.igemm->sr;

  struct xnn_hmp_igemm_ukernel* igemm_cases =
      deconvolution_op->ukernel.igemm->igemm_cases;
  mr = xnn_get_heuristic_mr_igemm(output_size, mr, nr, igemm_cases);

  struct xnn_hmp_igemm_ukernel igemm_ukernel = igemm_cases[mr - 1];

  const size_t tiled_output_size = round_up(output_size, mr);
  size_t indirection_buffer_size = 0;
  if (!xnn_safe_mul(kernel_size, tiled_output_size, &indirection_buffer_size) ||
      !xnn_safe_mul(indirection_buffer_size, sizeof(void*),
                    &indirection_buffer_size)) {
    xnn_log_error(
        "failed to reshape %s operator: indirection buffer size overflows for "
        "kernel size %zu and tiled output size %zu",
        xnn_operator_type_to_string_v2(deconvolution_op), kernel_size,
        tiled_output_size);
    return xnn_status_out_of_memory;
  }

  struct compute_parameters* igemm_compute = &deconvolution_op->compute[0];
  if (deconvolution_op->flags & XNN_FLAG_TRANSIENT_INDIRECTION_BUFFER) {
    assert(workspace_size != NULL);
    *workspace_size = indirection_buffer_size;

    struct compute_parameters* indirection_compute = igemm_compute++;
    deconvolution_op->dynamic_context.igemm->conv2d_igemm_indirection_init =
        (struct conv2d_igemm_indirection_init_context){
            .zero_buffer = deconvolution_op->zero_buffer,
            .input_pixel_stride =
                deconvolution_op->input_pixel_stride << log2_input_element_size,
            .input_height = input_height,
            .input_width = input_width,
            .output_height = output_height,
            .output_width = output_width,
            .kernel_height = kernel_height,
            .kernel_width = kernel_width,
            .stride_height = deconvolution_op->convolution_op->stride_height,
            .stride_width = deconvolution_op->convolution_op->stride_width,
            .dilation_height =
                deconvolution_op->convolution_op->dilation_height,
            .dilation_width = deconvolution_op->convolution_op->dilation_width,
            .input_padding_top = deconvolution_op->convolution_op->padding_top,
            .input_padding_left =
                deconvolution_op->convolution_op->padding_left,
            .mr = mr,
        };

    indirection_compute->type = xnn_parallelization_type_1d_tile_1d_dynamic;
    indirection_compute->context_offset =
        offsetof(struct igemm_op_context, conv2d_igemm_indirection_init);
    indirection_compute->task_1d_tile_1d_dynamic =
        (pthreadpool_task_1d_tile_1d_dynamic_t)
            xnn_compute_deconv2d_igemm_indirection;
    indirection_compute->range[0] = tiled_output_size;
    indirection_compute->tile[0] = mr;
  } else {
    if (workspace_size != NULL) {
      *workspace_size = 0;
    }

    if (input_height != deconvolution_op->convolution_op->last_input_height ||
        input_width != deconvolution_op->convolution_op->last_input_width ||
        output_height != deconvolution_op->convolution_op->last_output_height ||
        output_width != deconvolution_op->convolution_op->last_output_width ||
        mr != deconvolution_op->convolution_op->last_mr) {
      const void** indirection_buffer = (const void**)xnn_reallocate_memory(
          deconvolution_op->convolution_op->indirection_buffer,
          indirection_buffer_size);
      if (indirection_buffer == NULL) {
        xnn_log_error(
            "failed to allocate %zu bytes for %s operator indirection buffer",
            indirection_buffer_size,
            xnn_operator_type_to_string_v2(deconvolution_op));
        return xnn_status_out_of_memory;
      }
      deconvolution_op->convolution_op->indirection_buffer = indirection_buffer;
      xnn_log_debug("allocated %zu bytes for indirection buffer in %s operator",
                    indirection_buffer_size,
                    xnn_operator_type_to_string_v2(deconvolution_op));

      // Set a dummy input first, the actual input offset is calculated in setup
      // when we have the input pointer. This offset must be aligned properly
      // because inputs and input offsets need to be aligned.
      deconvolution_op->convolution_op->input =
          (void*)((uintptr_t)deconvolution_op->zero_buffer +
                  XNN_ALLOCATION_ALIGNMENT);
      deconvolution_op->convolution_op->last_input =
          deconvolution_op->convolution_op->input;
      deconvolution_op->convolution_op->last_input_height = input_height;
      deconvolution_op->convolution_op->last_input_width = input_width;
      deconvolution_op->convolution_op->last_output_height = output_height;
      deconvolution_op->convolution_op->last_output_width = output_width;
      deconvolution_op->convolution_op->last_mr = mr;

      xnn_indirection_init_deconv2d(
          mr, /*output_start=*/0, /*output_end=*/tiled_output_size,
          deconvolution_op->convolution_op->indirection_buffer,
          deconvolution_op->convolution_op->input,
          deconvolution_op->input_pixel_stride << log2_input_element_size,
          deconvolution_op->zero_buffer,
          deconvolution_op->convolution_op->input_height,
          deconvolution_op->convolution_op->input_width,
          deconvolution_op->convolution_op->output_height,
          deconvolution_op->convolution_op->output_width,
          deconvolution_op->convolution_op->kernel_height,
          deconvolution_op->convolution_op->kernel_width,
          deconvolution_op->convolution_op->stride_height,
          deconvolution_op->convolution_op->stride_width,
          deconvolution_op->convolution_op->dilation_height,
          deconvolution_op->convolution_op->dilation_width,
          deconvolution_op->convolution_op->padding_top,
          deconvolution_op->convolution_op->padding_left);
    }
  }

  const size_t group_input_channels =
      deconvolution_op->convolution_op->group_input_channels;
  const size_t group_output_channels =
      deconvolution_op->convolution_op->group_output_channels;
  const size_t w_stride =
      extra_weights_element_size +
      (round_up_po2(group_input_channels,
                    deconvolution_op->ukernel.igemm->kr *
                        deconvolution_op->ukernel.igemm->sr) *
           kernel_size
       << log2_filter_element_size);

  const struct xnn_pack_lh_config* packed_lh_config = NULL;
  bool inline_lhs_packing =
      deconvolution_op->flags & XNN_FLAG_INLINE_LHS_PACKING;
  switch (deconvolution_op->type) {
    case xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w:
      if (inline_lhs_packing) {
        packed_lh_config = xnn_init_x8_igemm_pack_lh_config();
      }
      break;
    default:
      break;
  }

  // If we are packing the LHS, provide a per-thread workspace to do so inline.
  size_t workspace_offset = 0;
  size_t per_thread_workspace_size = 0;
  if (packed_lh_config) {
    if (inline_lhs_packing) {
      assert(workspace_size);
      per_thread_workspace_size = packed_lh_config->size_for_igemm_fn(
          mr, /*kc=*/group_input_channels
                  << packed_lh_config->log2_packed_element_size,
          /*ks=*/kernel_size, mr_packed, kr, sr);
      xnn_log_debug("Inlining LHS packing for %s.",
                    xnn_operator_type_to_string(deconvolution_op->type));
      // We need a buffer for `mr` packed rows for each thread for inlined
      // LHS packing.
      workspace_offset =
          round_up_po2(*workspace_size, XNN_ALLOCATION_ALIGNMENT);
      *workspace_size =
          workspace_offset + num_threads * per_thread_workspace_size;
      log2_input_element_size = packed_lh_config->log2_input_element_size;
      xnn_log_debug(
          "Requesting workspace of size %zu x %zu bytes for LHS packing.",
          num_threads, *workspace_size);
    } else {
      log2_input_element_size = packed_lh_config->log2_packed_element_size;
    }
  }

  size_t input_pixel_stride_bytes = 0;
  size_t output_pixel_stride_bytes = 0;
  size_t input_size = 0;
  size_t ba_stride = 0;
  size_t bc_stride = 0;
  size_t total_input_bytes = 0;
  size_t total_output_bytes = 0;
  size_t input_width_stride_bytes = 0;
  size_t kernel_size_bytes = 0;
  size_t m_stride = 0;
  size_t groups_batch_size = 0;

  if (!xnn_safe_mul(deconvolution_op->input_pixel_stride,
                    (size_t) 1u << log2_input_element_size,
                    &input_pixel_stride_bytes) ||
      !xnn_safe_mul(deconvolution_op->output_pixel_stride,
                    (size_t) 1u << log2_output_element_size,
                    &output_pixel_stride_bytes) ||
      !xnn_safe_mul(input_height, input_width, &input_size) ||
      !xnn_safe_mul(input_size, input_pixel_stride_bytes, &ba_stride) ||
      !xnn_safe_mul(output_size, output_pixel_stride_bytes, &bc_stride) ||
      !xnn_safe_mul(batch_size, ba_stride, &total_input_bytes) ||
      !xnn_safe_mul(batch_size, bc_stride, &total_output_bytes) ||
      !xnn_safe_mul(input_width, input_pixel_stride_bytes,
                    &input_width_stride_bytes) ||
      !xnn_safe_mul(kernel_size, sizeof(void*), &kernel_size_bytes) ||
      !xnn_safe_add(kernel_size_bytes, input_width_stride_bytes, &m_stride) ||
      !xnn_safe_mul(groups, batch_size, &groups_batch_size)) {
    xnn_log_error(
        "failed to reshape %s operator: "
        "integer overflow in stride calculations",
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_out_of_memory;
  }

  deconvolution_op->dynamic_context.igemm->igemm = (struct igemm_context){
      .ks = kernel_size,
      .ks_scaled = kernel_size * mr * sizeof(void*),
      .kc = group_input_channels << log2_input_element_size,
      .w_stride = w_stride,
      .indirect_a = deconvolution_op->convolution_op->indirection_buffer,
      .zero = deconvolution_op->zero_buffer,
      .packed_w = packed_weights(deconvolution_op),
      .cm_stride = output_pixel_stride_bytes,
      .cn_stride = nr << log2_output_element_size,
      .ga_stride = group_input_channels << log2_input_element_size,
      .gw_stride = w_stride * round_up(group_output_channels, nr),
      .gc_stride = group_output_channels << log2_output_element_size,
      .ba_stride = ba_stride,
      .bc_stride = bc_stride,
      .log2_csize = log2_output_element_size,
      .ukernel = igemm_ukernel,
      .mr = mr,
      .nc = group_output_channels,
      .kr = kr,
      .sr = sr,
      .packed_lh_config = packed_lh_config,
      .workspace_offset = workspace_offset,
      .per_thread_workspace_size = per_thread_workspace_size,
      .mr_packed = mr_packed,
  };
  memcpy(&deconvolution_op->dynamic_context.igemm->igemm.params, params,
         params_size);

  // Compute the optimal tile size for this iGEMM.
  const size_t nc =
      (packed_lh_config && inline_lhs_packing)
          ? group_output_channels
          : xnn_gemm_best_tile_size(
                groups_batch_size, /*m=*/output_size,
                /*n=*/group_output_channels,
                /*m_stride=*/m_stride,
                /*n_stride=*/
                deconvolution_op->dynamic_context.igemm->igemm.w_stride,
                /*cn_stride=*/1 << log2_output_element_size, mr, nr,
                num_threads);

  if (dynamic_quantization) {
    struct compute_parameters* dq_zero_buffer_compute = igemm_compute++;
    dq_zero_buffer_compute->type = xnn_parallelization_type_1d;
    dq_zero_buffer_compute->task_1d =
        (pthreadpool_task_1d_t)xnn_compute_dq_zero_buffer_igemm;
    dq_zero_buffer_compute->range[0] = batch_size;
  }

#if XNN_MAX_UARCH_TYPES > 1
  if (xnn_is_hmp_igemm_ukernel(igemm_ukernel)) {
    if (packed_lh_config && inline_lhs_packing) {
      igemm_compute->type =
          xnn_parallelization_type_3d_tile_1d_dynamic_with_uarch_with_thread;
      igemm_compute->task_3d_tile_1d_dynamic_with_id_with_thread =
          (pthreadpool_task_3d_tile_1d_dynamic_with_id_with_thread_t)
              xnn_compute_hmp_inline_packed_igemm;
    } else {
      igemm_compute->type =
          xnn_parallelization_type_4d_tile_2d_dynamic_with_uarch;
      if (dynamic_quantization) {
        igemm_compute->task_4d_tile_2d_dynamic_with_id =
            (pthreadpool_task_4d_tile_2d_dynamic_with_id_t)
                xnn_compute_hmp_dqigemm;
      } else {
        igemm_compute->task_4d_tile_2d_dynamic_with_id =
            (pthreadpool_task_4d_tile_2d_dynamic_with_id_t)
                xnn_compute_hmp_igemm;
      }
    }
  } else
#endif  // XNN_MAX_UARCH_TYPES > 1
    if (packed_lh_config && inline_lhs_packing) {
      igemm_compute->type =
          xnn_parallelization_type_3d_tile_1d_dynamic_with_thread;
      igemm_compute->task_3d_tile_1d_dynamic_with_id =
          (pthreadpool_task_3d_tile_1d_dynamic_with_id_t)
              xnn_compute_inline_packed_igemm;
    } else {
      igemm_compute->type = xnn_parallelization_type_4d_tile_2d_dynamic;
      if (dynamic_quantization) {
        igemm_compute->task_4d_tile_2d_dynamic =
            (pthreadpool_task_4d_tile_2d_dynamic_t)xnn_compute_dqigemm;
      } else {
        igemm_compute->task_4d_tile_2d_dynamic =
            (pthreadpool_task_4d_tile_2d_dynamic_t)xnn_compute_igemm;
      }
    }

  if (packed_lh_config && inline_lhs_packing) {
    igemm_compute->range[0] = batch_size;
    igemm_compute->range[1] = groups;
    igemm_compute->range[2] = output_size;
    igemm_compute->tile[0] = mr;
  } else {
    igemm_compute->range[0] = batch_size;
    igemm_compute->range[1] = groups;
    igemm_compute->range[2] = group_output_channels;
    igemm_compute->range[3] = output_size;
    igemm_compute->tile[0] = nc;
    igemm_compute->tile[1] = mr;
  }

  deconvolution_op->state = xnn_run_state_needs_setup;
  return xnn_status_success;
}

static enum xnn_status reshape_subconv2d_path(
    xnn_operator_t deconvolution_op, size_t batch_size,
    uint32_t log2_input_element_size, uint32_t log2_filter_element_size,
    uint32_t extra_weights_element_size, uint32_t log2_output_element_size,
    bool dynamic_quantization, const void* params, size_t params_size,
    size_t* workspace_size, size_t num_threads) {
  assert(deconvolution_op->ukernel.type == xnn_microkernel_type_subconv2d);

  const size_t input_height = deconvolution_op->convolution_op->input_height;
  const size_t input_width = deconvolution_op->convolution_op->input_width;
  const size_t output_height = deconvolution_op->convolution_op->output_height;
  const size_t output_width = deconvolution_op->convolution_op->output_width;
  const size_t kernel_height = deconvolution_op->convolution_op->kernel_height;
  const size_t kernel_width = deconvolution_op->convolution_op->kernel_width;
  size_t kernel_size;
  if (!xnn_safe_mul(kernel_height, kernel_width, &kernel_size)) {
    return xnn_status_invalid_parameter;
  }
  const size_t stride_height = deconvolution_op->convolution_op->stride_height;
  const size_t stride_width = deconvolution_op->convolution_op->stride_width;
  const size_t output_height_positions =
      divide_round_up(output_height, stride_height);
  const size_t output_width_positions =
      divide_round_up(output_width, stride_width);

  const size_t groups = deconvolution_op->convolution_op->groups;
  size_t output_size = 0;
  if (!xnn_safe_mul(output_height, output_width, &output_size)) {
    xnn_log_error(
        "failed to reshape %s operator: output size overflows size_t",
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_out_of_memory;
  }
  const uint32_t nr = deconvolution_op->ukernel.igemm->nr;
  const uint32_t mr = xnn_get_heuristic_mr_igemm(
      batch_size, deconvolution_op->ukernel.igemm->mr, nr,
      deconvolution_op->ukernel.igemm->igemm_cases);

  size_t input_pixel_stride = 0;
  size_t output_pixel_stride = 0;
  size_t cx_stride = 0;
  size_t stride_height_output_width = 0;
  size_t cy_stride = 0;
  size_t input_size = 0;
  size_t ba_stride = 0;
  size_t bc_stride = 0;
  size_t total_input_bytes = 0;
  size_t total_output_bytes = 0;

  if (!xnn_safe_mul(deconvolution_op->input_pixel_stride,
                    (size_t) 1u << log2_input_element_size,
                    &input_pixel_stride) ||
      !xnn_safe_mul(deconvolution_op->output_pixel_stride,
                    (size_t) 1u << log2_output_element_size,
                    &output_pixel_stride) ||
      !xnn_safe_mul(stride_width, output_pixel_stride, &cx_stride) ||
      !xnn_safe_mul(stride_height, output_width,
                    &stride_height_output_width) ||
      !xnn_safe_mul(stride_height_output_width, output_pixel_stride,
                    &cy_stride) ||
      !xnn_safe_mul(input_height, input_width, &input_size) ||
      !xnn_safe_mul(input_size, input_pixel_stride, &ba_stride) ||
      !xnn_safe_mul(output_size, output_pixel_stride, &bc_stride) ||
      !xnn_safe_mul(batch_size, ba_stride, &total_input_bytes) ||
      !xnn_safe_mul(batch_size, bc_stride, &total_output_bytes)) {
    xnn_log_error(
        "failed to reshape %s operator: "
        "integer overflow in stride calculations",
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_out_of_memory;
  }

  const bool any_size_change =
      input_height != deconvolution_op->convolution_op->last_input_height ||
      input_width != deconvolution_op->convolution_op->last_input_width ||
      output_height != deconvolution_op->convolution_op->last_output_height ||
      output_width != deconvolution_op->convolution_op->last_output_width ||
      mr != deconvolution_op->convolution_op->last_mr;

  if (deconvolution_op->weights_cache != NULL) {
    void* packed_weights_ptr = packed_weights(deconvolution_op);
    struct subconvolution_params* subconvolution_params =
        deconvolution_op->convolution_op->subconvolution_buffer;
    if (packed_weights_ptr != subconvolution_params->weights) {
      // Weights cache moved, update all weights pointer.
      const ptrdiff_t diff = (uintptr_t)packed_weights_ptr -
                             (uintptr_t)subconvolution_params->weights;
      for (size_t offset_y = 0; offset_y < stride_height; offset_y++) {
        for (size_t offset_x = 0; offset_x < stride_width; offset_x++) {
          subconvolution_params->weights =
              (void*)((uintptr_t)subconvolution_params->weights + diff);
          ++subconvolution_params;
        }
      }
    }
  }

  if (any_size_change) {
    // Use dummy output pointer for now, it will be set during setup.
    void* output = NULL;
    // Initialize subconvolution parameters which depend on output dimensions or
    // MR.
    struct subconvolution_params* subconvolution_params =
        deconvolution_op->convolution_op->subconvolution_buffer;
    const size_t modulo_padding_top =
        deconvolution_op->convolution_op->padding_top % stride_height;
    const size_t modulo_padding_left =
        deconvolution_op->convolution_op->padding_left % stride_width;
    for (size_t offset_y = 0; offset_y < stride_height; offset_y++) {
      for (size_t offset_x = 0; offset_x < stride_width; offset_x++) {
        const size_t output_x_start =
            subtract_modulo(offset_x, modulo_padding_left, stride_width);
        const size_t output_y_start =
            subtract_modulo(offset_y, modulo_padding_top, stride_height);
        subconvolution_params->scaled_kernel_size =
            mr * subconvolution_params->indirection_x_stride;
        subconvolution_params->slice_width =
            divide_round_up(doz(output_width, output_x_start), stride_width);
        subconvolution_params->slice_height =
            divide_round_up(doz(output_height, output_y_start), stride_height);
        subconvolution_params->indirection_y_stride =
            subconvolution_params->indirection_x_stride *
            round_up(subconvolution_params->slice_width, mr);
        subconvolution_params->output =
            (void*)((uintptr_t)output +
                    ((output_y_start * output_width + output_x_start) *
                     output_pixel_stride));
        ++subconvolution_params;
      }
    }
    deconvolution_op->convolution_op->last_output = output;
  }

  // Subconvolutions can have different slice dimensions when padding is not a
  // multiple of stride.
  size_t indirection_buffer_size = 0;
  const struct subconvolution_params* subconvolution_params =
      deconvolution_op->convolution_op->subconvolution_buffer;
  for (size_t offset_y = 0; offset_y < stride_height; offset_y++) {
    for (size_t offset_x = 0; offset_x < stride_width; offset_x++) {
      size_t subconvolution_indirection_size = 0;
      if (!xnn_safe_mul(subconvolution_params->slice_height,
                        subconvolution_params->indirection_y_stride,
                        &subconvolution_indirection_size) ||
          !xnn_safe_add(indirection_buffer_size,
                        subconvolution_indirection_size,
                        &indirection_buffer_size)) {
        xnn_log_error(
            "failed to reshape %s operator: indirection buffer size overflows",
            xnn_operator_type_to_string_v2(deconvolution_op));
        return xnn_status_out_of_memory;
      }
      ++subconvolution_params;
    }
  }

  struct compute_parameters* subconv_compute = &deconvolution_op->compute[0];
  if (deconvolution_op->flags & XNN_FLAG_TRANSIENT_INDIRECTION_BUFFER) {
    assert(workspace_size != NULL);
    *workspace_size = indirection_buffer_size;

    // Update last_* so subsequent reshapes with unchanged dimensions skip
    // recomputing subconvolution_params.
    deconvolution_op->convolution_op->last_input_height = input_height;
    deconvolution_op->convolution_op->last_input_width = input_width;
    deconvolution_op->convolution_op->last_output_height = output_height;
    deconvolution_op->convolution_op->last_output_width = output_width;
    deconvolution_op->convolution_op->last_mr = mr;

    struct compute_parameters* indirection_compute = subconv_compute++;
    deconvolution_op->dynamic_context.subconv->subconv2d_indirection_init =
        (struct subconv2d_indirection_init_context){
            .subconvolution_params =
                deconvolution_op->convolution_op->subconvolution_buffer,
            .zero_buffer = deconvolution_op->zero_buffer,
            .input_pixel_stride = input_pixel_stride,
            .input_height = input_height,
            .input_width = input_width,
            .kernel_height = kernel_height,
            .kernel_width = kernel_width,
            .stride_height = stride_height,
            .stride_width = stride_width,
            .padding_top = deconvolution_op->convolution_op->padding_top,
            .padding_left = deconvolution_op->convolution_op->padding_left,
            .mr = mr,
        };
    indirection_compute->type = xnn_parallelization_type_1d_tile_1d_dynamic;
    indirection_compute->context_offset =
        offsetof(struct subconv_op_context, subconv2d_indirection_init);
    indirection_compute->task_1d_tile_1d_dynamic =
        (pthreadpool_task_1d_tile_1d_dynamic_t)xnn_compute_subconv2d_indirection;
    indirection_compute->range[0] = output_height_positions;
    indirection_compute->tile[0] = 1;
  } else {
    if (workspace_size != NULL) {
      *workspace_size = 0;
    }

    if (any_size_change) {
      const void** indirection_buffer = (const void**)xnn_reallocate_memory(
          deconvolution_op->convolution_op->indirection_buffer,
          indirection_buffer_size);
      if (indirection_buffer == NULL) {
        xnn_log_error(
            "failed to allocate %zu bytes for %s operator indirection buffer",
            indirection_buffer_size,
            xnn_operator_type_to_string_v2(deconvolution_op));
        return xnn_status_out_of_memory;
      }
      deconvolution_op->convolution_op->indirection_buffer = indirection_buffer;
      xnn_log_debug("allocated %zu bytes for indirection buffer in %s operator",
                    indirection_buffer_size,
                    xnn_operator_type_to_string_v2(deconvolution_op));

      struct subconvolution_params* subconvolution_params =
          deconvolution_op->convolution_op->subconvolution_buffer;
      for (size_t offset_y = 0; offset_y < stride_height; offset_y++) {
        for (size_t offset_x = 0; offset_x < stride_width; offset_x++) {
          subconvolution_params->indirection_buffer = indirection_buffer;
          indirection_buffer =
              (const void**)((uintptr_t)indirection_buffer +
                             subconvolution_params->slice_height *
                                 subconvolution_params->indirection_y_stride);
          ++subconvolution_params;
        }
      }

      // Set a dummy input first, the actual input offset is calculated in setup
      // when we have the input pointer. This offset must be aligned properly
      // because inputs and input offsets need to be aligned.
      deconvolution_op->convolution_op->input =
          (void*)((uintptr_t)deconvolution_op->zero_buffer +
                  XNN_ALLOCATION_ALIGNMENT);
      xnn_indirection_init_subconv2d(
          mr, /*output_y_start=*/0, /*output_y_end=*/output_height_positions,
          deconvolution_op->convolution_op->subconvolution_buffer,
          deconvolution_op->convolution_op->input, input_pixel_stride,
          deconvolution_op->zero_buffer,
          deconvolution_op->convolution_op->input_height,
          deconvolution_op->convolution_op->input_width,
          deconvolution_op->convolution_op->kernel_height,
          deconvolution_op->convolution_op->kernel_width,
          deconvolution_op->convolution_op->stride_height,
          deconvolution_op->convolution_op->stride_width,
          deconvolution_op->convolution_op->padding_top,
          deconvolution_op->convolution_op->padding_left);

      deconvolution_op->convolution_op->last_input =
          deconvolution_op->convolution_op->input;
      deconvolution_op->convolution_op->last_input_height = input_height;
      deconvolution_op->convolution_op->last_input_width = input_width;
      deconvolution_op->convolution_op->last_output_height = output_height;
      deconvolution_op->convolution_op->last_output_width = output_width;
      deconvolution_op->convolution_op->last_mr = mr;
    }
  }

  const size_t group_input_channels =
      deconvolution_op->convolution_op->group_input_channels;
  const size_t group_output_channels =
      deconvolution_op->convolution_op->group_output_channels;
  const uint32_t kr = deconvolution_op->ukernel.igemm->kr;
  const uint32_t sr = deconvolution_op->ukernel.igemm->sr;
  const size_t w_stride =
      stride_height * stride_width * extra_weights_element_size +
      (round_up_po2(group_input_channels, kr * sr) * kernel_size
       << log2_filter_element_size);
  struct xnn_hmp_igemm_ukernel* igemm_cases =
      deconvolution_op->ukernel.igemm->igemm_cases;
  deconvolution_op->dynamic_context.subconv->subconv = (struct subconv_context){
      .subconvolution_params =
          deconvolution_op->convolution_op->subconvolution_buffer,
      .kc = group_input_channels << log2_input_element_size,
      .zero = deconvolution_op->zero_buffer,
      .cx_stride = cx_stride,
      .cy_stride = cy_stride,
      .cn_stride = nr << log2_output_element_size,
      .ga_stride = group_input_channels << log2_input_element_size,
      .gw_stride = w_stride * round_up(group_output_channels, nr),
      .gc_stride = group_output_channels << log2_output_element_size,
      .ba_stride = ba_stride,
      .bc_stride = bc_stride,
      .log2_csize = log2_output_element_size,
      .ukernel = igemm_cases[mr - 1],
  };
  memcpy(&deconvolution_op->dynamic_context.subconv->subconv.params, params,
         params_size);

  size_t nc = group_output_channels;
  if (num_threads > 1) {
    const size_t num_other_tiles = groups * stride_height * stride_width *
                                   output_height_positions *
                                   divide_round_up(output_width_positions, mr);
    const size_t target_tiles_per_thread = 5;
    const size_t max_nc =
        divide_round_up(group_output_channels * num_other_tiles,
                        num_threads * target_tiles_per_thread);
    if (max_nc < nc) {
      nc = min(nc, divide_round_up(nc, max_nc * nr) * nr);
    }
  }

  if (dynamic_quantization) {
    struct compute_parameters* dq_zero_buffer_compute = subconv_compute++;
    dq_zero_buffer_compute->type = xnn_parallelization_type_1d_tile_1d_dynamic;
    dq_zero_buffer_compute->task_1d_tile_1d_dynamic =
        (pthreadpool_task_1d_tile_1d_dynamic_t)xnn_compute_dq_zero_buffer_subconv;
    dq_zero_buffer_compute->range[0] = batch_size;
    dq_zero_buffer_compute->tile[0] = 1;
  }

  subconv_compute->type = xnn_parallelization_type_6d_tile_2d;
  if (dynamic_quantization) {
    subconv_compute->task_6d_tile_2d =
        (pthreadpool_task_6d_tile_2d_t)xnn_compute_dqsubconv2d;
  } else {
    subconv_compute->task_6d_tile_2d =
        (pthreadpool_task_6d_tile_2d_t)xnn_compute_subconv2d;
  }
  subconv_compute->range[0] = batch_size;
  subconv_compute->range[1] = groups;
  subconv_compute->range[2] = stride_height * stride_width;
  subconv_compute->range[3] = output_height_positions;
  subconv_compute->range[4] = output_width_positions;
  subconv_compute->range[5] = group_output_channels;
  subconv_compute->tile[0] = mr;
  subconv_compute->tile[1] = nc;

  deconvolution_op->state = xnn_run_state_needs_setup;
  return xnn_status_success;
}

static enum xnn_status reshape_deconvolution2d_nhwc(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    uint32_t log2_input_element_size, uint32_t log2_filter_element_size,
    uint32_t extra_weights_element_size, uint32_t log2_output_element_size,
    bool dynamic_quantization, const void* params, size_t params_size,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  deconvolution_op->state = xnn_run_state_invalid;

  if ((xnn_params.init_flags & XNN_INIT_FLAG_XNNPACK) == 0) {
    xnn_log_error("failed to reshape %s operator: XNNPACK is not initialized",
                  xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_uninitialized;
  }

  if (input_width == 0 || input_height == 0) {
    xnn_log_error(
        "failed to reshape %s operator with %zux%zu input: input dimensions "
        "must be non-zero",
        xnn_operator_type_to_string_v2(deconvolution_op), input_width,
        input_height);
    return xnn_status_invalid_parameter;
  }

  if (adjustment_height >= deconvolution_op->convolution_op->stride_height) {
    xnn_log_error("failed to reshape %s operator with %" PRIu32
                  " height adjustment: height adjustment must be smaller than "
                  "height stride (%" PRIu32 ")",
                  xnn_operator_type_to_string_v2(deconvolution_op),
                  adjustment_height,
                  deconvolution_op->convolution_op->stride_height);
    return xnn_status_invalid_parameter;
  }

  if (adjustment_width >= deconvolution_op->convolution_op->stride_width) {
    xnn_log_error("failed to reshape %s operator with %" PRIu32
                  " width adjustment: width adjustment must be smaller than "
                  "width stride (%" PRIu32 ")",
                  xnn_operator_type_to_string_v2(deconvolution_op),
                  adjustment_width,
                  deconvolution_op->convolution_op->stride_width);
    return xnn_status_invalid_parameter;
  }

  deconvolution_op->batch_size = batch_size;
  deconvolution_op->convolution_op->input_height = input_height;
  deconvolution_op->convolution_op->input_width = input_width;

  deconvolution_op->convolution_op->output_height =
      xnn_compute_deconvolution_output_dimension(
          input_height,
          deconvolution_op->convolution_op->padding_top +
              deconvolution_op->convolution_op->padding_bottom,
          adjustment_height, deconvolution_op->convolution_op->kernel_height,
          deconvolution_op->convolution_op->dilation_height,
          deconvolution_op->convolution_op->stride_height);
  deconvolution_op->convolution_op->output_width =
      xnn_compute_deconvolution_output_dimension(
          input_width,
          deconvolution_op->convolution_op->padding_left +
              deconvolution_op->convolution_op->padding_right,
          adjustment_width, deconvolution_op->convolution_op->kernel_width,
          deconvolution_op->convolution_op->dilation_width,
          deconvolution_op->convolution_op->stride_width);

  if (deconvolution_op->convolution_op->output_height == 0 ||
      deconvolution_op->convolution_op->output_width == 0) {
    xnn_log_error(
        "failed to reshape %s operator: computed output dimensions %zux%zu, "
        "dimensions must be non-zero",
        xnn_operator_type_to_string_v2(deconvolution_op),
        deconvolution_op->convolution_op->output_height,
        deconvolution_op->convolution_op->output_width);
    return xnn_status_invalid_parameter;
  }

  if (output_height_out != NULL) {
    *output_height_out = deconvolution_op->convolution_op->output_height;
  }
  if (output_width_out != NULL) {
    *output_width_out = deconvolution_op->convolution_op->output_width;
  }

  if (batch_size == 0) {
    if (workspace_size != NULL) {
      *workspace_size = 0;
    }
    deconvolution_op->state = xnn_run_state_skip;
    return xnn_status_success;
  }

  const size_t num_threads = pthreadpool_get_threads_count(threadpool);
  switch (deconvolution_op->ukernel.type) {
    case xnn_microkernel_type_igemm:
      return reshape_igemm_path(
          deconvolution_op, batch_size, log2_input_element_size,
          log2_filter_element_size, extra_weights_element_size,
          log2_output_element_size, dynamic_quantization, params, params_size,
          workspace_size, num_threads);
    case xnn_microkernel_type_subconv2d:
      return reshape_subconv2d_path(
          deconvolution_op, batch_size, log2_input_element_size,
          log2_filter_element_size, extra_weights_element_size,
          log2_output_element_size, dynamic_quantization, params, params_size,
          workspace_size, num_threads);
    default:
      XNN_UNREACHABLE;
  }
}

enum xnn_status xnn_reshape_deconvolution2d_nhwc_qs8(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  if (deconvolution_op->type != xnn_operator_type_deconvolution_nhwc_qs8) {
    xnn_log_error(
        "failed to reshape operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(xnn_operator_type_deconvolution_nhwc_qs8),
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_invalid_parameter;
  }

  return reshape_deconvolution2d_nhwc(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width,
      /*log2_input_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*log2_filter_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*extra_weights_element_size=*/sizeof(int32_t) + sizeof(float),
      /*log2_output_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*dynamic_quantization=*/false,
      &deconvolution_op->params.qs8_qc8w_conv_minmax,
      sizeof(deconvolution_op->params.qs8_qc8w_conv_minmax), output_height_out,
      output_width_out, workspace_size, threadpool);
}

enum xnn_status xnn_reshape_deconvolution2d_nhwc_qs8_qc8w(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  if (deconvolution_op->type != xnn_operator_type_deconvolution_nhwc_qs8_qc8w) {
    xnn_log_error(
        "failed to reshape operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(
            xnn_operator_type_deconvolution_nhwc_qs8_qc8w),
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_invalid_parameter;
  }

  return reshape_deconvolution2d_nhwc(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width,
      /*log2_input_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*log2_filter_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*extra_weights_element_size=*/sizeof(int32_t) + sizeof(float),
      /*log2_output_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*dynamic_quantization=*/false,
      &deconvolution_op->params.qs8_qc8w_conv_minmax,
      sizeof(deconvolution_op->params.qs8_qc8w_conv_minmax), output_height_out,
      output_width_out, workspace_size, threadpool);
}

enum xnn_status xnn_reshape_deconvolution2d_nhwc_pqs8_qs8_qc8w(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  if (deconvolution_op->type !=
      xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w) {
    xnn_log_error(
        "failed to reshape operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(
            xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w),
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_invalid_parameter;
  }

  return reshape_deconvolution2d_nhwc(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width,
      /*log2_input_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*log2_filter_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*extra_weights_element_size=*/sizeof(int32_t) + sizeof(float),
      /*log2_output_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*dynamic_quantization=*/false,
      &deconvolution_op->params.qs8_qc8w_conv_minmax,
      sizeof(deconvolution_op->params.qs8_qc8w_conv_minmax), output_height_out,
      output_width_out, workspace_size, threadpool);
}

enum xnn_status xnn_reshape_deconvolution2d_nhwc_qu8(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  if (deconvolution_op->type != xnn_operator_type_deconvolution_nhwc_qu8) {
    xnn_log_error(
        "failed to reshape operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(xnn_operator_type_deconvolution_nhwc_qu8),
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_invalid_parameter;
  }

  return reshape_deconvolution2d_nhwc(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width,
      /*log2_input_element_size=*/XNN_LOG2_SIZEOF_UINT8_T,
      /*log2_filter_element_size=*/XNN_LOG2_SIZEOF_UINT8_T,
      /*extra_weights_element_size=*/sizeof(int32_t),
      /*log2_output_element_size=*/XNN_LOG2_SIZEOF_UINT8_T,
      /*dynamic_quantization=*/false, &deconvolution_op->params.qu8_conv_minmax,
      sizeof(deconvolution_op->params.qu8_conv_minmax), output_height_out,
      output_width_out, workspace_size, threadpool);
}

enum xnn_status xnn_reshape_deconvolution2d_nhwc_f16(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  if (deconvolution_op->type != xnn_operator_type_deconvolution_nhwc_f16) {
    xnn_log_error(
        "failed to reshape operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(xnn_operator_type_deconvolution_nhwc_f16),
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_invalid_parameter;
  }

  return reshape_deconvolution2d_nhwc(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width,
      /*log2_input_element_size=*/XNN_LOG2_SIZEOF_FLOAT16,
      /*log2_filter_element_size=*/XNN_LOG2_SIZEOF_FLOAT16,
      /*extra_weights_element_size=*/sizeof(uint16_t),
      /*log2_output_element_size=*/XNN_LOG2_SIZEOF_FLOAT16,
      /*dynamic_quantization=*/false, &deconvolution_op->params.f16_minmax,
      sizeof(deconvolution_op->params.f16_minmax), output_height_out,
      output_width_out, workspace_size, threadpool);
}

enum xnn_status reshape_deconvolution2d_nhwc_qx8_f32_qc8w(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    enum xnn_operator_type expected_operator_type, pthreadpool_t threadpool) {
  if (deconvolution_op->type != expected_operator_type) {
    xnn_log_error(
        "failed to reshape operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(expected_operator_type),
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_invalid_parameter;
  }

  if (deconvolution_op->convolution_op->valid_batch_size != batch_size) {
    if (deconvolution_op->convolution_op->zero_buffers) {
      for (size_t i = 1; i < deconvolution_op->convolution_op->valid_batch_size;
           ++i) {
        xnn_release_simd_memory(
            deconvolution_op->convolution_op->zero_buffers[i]);
      }
    }

    void** new_zero_buffers = xnn_reallocate_memory(
        deconvolution_op->convolution_op->zero_buffers,
        batch_size * sizeof(void*));
    if (new_zero_buffers == NULL) {
      xnn_log_error(
          "failed to reallocate %zu bytes for zero_buffers",
          batch_size * sizeof(void*));
      return xnn_status_out_of_memory;
    }
    deconvolution_op->convolution_op->zero_buffers = new_zero_buffers;
    deconvolution_op->convolution_op->zero_buffers[0] =
        deconvolution_op->zero_buffer;
    for (size_t i = 1; i < batch_size; ++i) {
      deconvolution_op->convolution_op->zero_buffers[i] =
          xnn_allocate_simd_memory(deconvolution_op->convolution_op->zero_size);
      if (deconvolution_op->convolution_op->zero_buffers[i] == NULL) {
        xnn_log_error(
            "failed to allocate %zu bytes for zero buffer for batch %zu",
            deconvolution_op->convolution_op->zero_size, i);
        return xnn_status_out_of_memory;
      }
    }
    deconvolution_op->convolution_op->valid_batch_size = batch_size;
  }

  return reshape_deconvolution2d_nhwc(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width,
      /*log2_input_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*log2_filter_element_size=*/XNN_LOG2_SIZEOF_INT8_T,
      /*extra_weights_element_size=*/sizeof(int32_t) + sizeof(float) * 2,
      /*log2_output_element_size=*/XNN_LOG2_SIZEOF_FLOAT,
      /*dynamic_quantization=*/true, &deconvolution_op->params.f32_minmax,
      sizeof(deconvolution_op->params.f32_minmax), output_height_out,
      output_width_out, workspace_size, threadpool);
}

enum xnn_status xnn_reshape_deconvolution2d_nhwc_qd8_f32_qc8w(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  return reshape_deconvolution2d_nhwc_qx8_f32_qc8w(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width, output_height_out, output_width_out,
      workspace_size, xnn_operator_type_deconvolution_nhwc_qd8_f32_qc8w,
      threadpool);
}

enum xnn_status xnn_reshape_deconvolution2d_nhwc_qdu8_f32_qc8w(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  return reshape_deconvolution2d_nhwc_qx8_f32_qc8w(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width, output_height_out, output_width_out,
      workspace_size, xnn_operator_type_deconvolution_nhwc_qdu8_f32_qc8w,
      threadpool);
}

enum xnn_status xnn_reshape_deconvolution2d_nhwc_f32(
    xnn_operator_t deconvolution_op, size_t batch_size, size_t input_height,
    size_t input_width, uint32_t adjustment_height, uint32_t adjustment_width,
    size_t* output_height_out, size_t* output_width_out, size_t* workspace_size,
    pthreadpool_t threadpool) {
  if (deconvolution_op->type != xnn_operator_type_deconvolution_nhwc_f32) {
    xnn_log_error(
        "failed to reshape operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(xnn_operator_type_deconvolution_nhwc_f32),
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_invalid_parameter;
  }

  return reshape_deconvolution2d_nhwc(
      deconvolution_op, batch_size, input_height, input_width,
      adjustment_height, adjustment_width,
      /*log2_input_element_size=*/XNN_LOG2_SIZEOF_FLOAT,
      /*log2_filter_element_size=*/XNN_LOG2_SIZEOF_FLOAT,
      /*extra_weights_element_size=*/sizeof(float),
      /*log2_output_element_size=*/XNN_LOG2_SIZEOF_FLOAT,
      /*dynamic_quantization=*/false, &deconvolution_op->params.f32_minmax,
      sizeof(deconvolution_op->params.f32_minmax), output_height_out,
      output_width_out, workspace_size, threadpool);
}

static enum xnn_status setup_igemm_path(xnn_operator_t deconvolution_op,
                                        const void* input, void* workspace) {
  assert(deconvolution_op->ukernel.type == xnn_microkernel_type_igemm);

  struct igemm_op_context* igemm_context =
      deconvolution_op->dynamic_context.igemm;
  if (deconvolution_op->flags & XNN_FLAG_TRANSIENT_INDIRECTION_BUFFER) {
    assert(workspace != NULL);
    igemm_context->igemm.a_offset = 0;
    igemm_context->igemm.indirect_a = (const void**)workspace;
    igemm_context->conv2d_igemm_indirection_init.indirection_buffer =
        (const void**)workspace;
    igemm_context->conv2d_igemm_indirection_init.input = input;
  } else {
    igemm_context->igemm.a_offset =
        (size_t)((uintptr_t)input -
                 (uintptr_t)deconvolution_op->convolution_op->last_input);
  }
  igemm_context->igemm.c = deconvolution_op->convolution_op->output;
  igemm_context->igemm.zero_size = deconvolution_op->convolution_op->zero_size;
  igemm_context->igemm.zero_buffers =
      deconvolution_op->convolution_op->zero_buffers;
  igemm_context->igemm.quantization_params =
      deconvolution_op->quantization_params;
  igemm_context->igemm.workspace = workspace;

  deconvolution_op->state = xnn_run_state_ready;
  return xnn_status_success;
}

static enum xnn_status setup_subconv2d_path(xnn_operator_t deconvolution_op,
                                            const void* input, void* output,
                                            void* workspace) {
  assert(deconvolution_op->ukernel.type == xnn_microkernel_type_subconv2d);

  const size_t stride_height = deconvolution_op->convolution_op->stride_height;
  const size_t stride_width = deconvolution_op->convolution_op->stride_width;

  if (output != deconvolution_op->convolution_op->last_output) {
    struct subconvolution_params* subconvolution_params =
        deconvolution_op->convolution_op->subconvolution_buffer;
    for (size_t offset_y = 0; offset_y < stride_height; offset_y++) {
      for (size_t offset_x = 0; offset_x < stride_width; offset_x++) {
        subconvolution_params->output =
            (void*)((uintptr_t)subconvolution_params->output +
                    ((uintptr_t)output -
                     (uintptr_t)deconvolution_op->convolution_op->last_output));
        ++subconvolution_params;
      }
    }
    deconvolution_op->convolution_op->last_output = output;
  }

  struct subconv_op_context* subconv_context =
      deconvolution_op->dynamic_context.subconv;
  if (deconvolution_op->flags & XNN_FLAG_TRANSIENT_INDIRECTION_BUFFER) {
    assert(workspace != NULL);
    const void** indirection_buffer = (const void**)workspace;
    struct subconvolution_params* subconvolution_params =
        deconvolution_op->convolution_op->subconvolution_buffer;
    for (size_t offset_y = 0; offset_y < stride_height; offset_y++) {
      for (size_t offset_x = 0; offset_x < stride_width; offset_x++) {
        subconvolution_params->indirection_buffer = indirection_buffer;
        indirection_buffer =
            (const void**)((uintptr_t)indirection_buffer +
                           subconvolution_params->slice_height *
                               subconvolution_params->indirection_y_stride);
        ++subconvolution_params;
      }
    }
    subconv_context->subconv2d_indirection_init.input = input;
    subconv_context->subconv.a_offset = 0;
  } else {
    subconv_context->subconv.a_offset =
        (size_t)((uintptr_t)input -
                 (uintptr_t)deconvolution_op->convolution_op->last_input);
  }
  subconv_context->subconv.zero_size =
      deconvolution_op->convolution_op->zero_size;
  subconv_context->subconv.zero_buffers =
      deconvolution_op->convolution_op->zero_buffers;
  subconv_context->subconv.quantization_params =
      deconvolution_op->quantization_params;

  deconvolution_op->state = xnn_run_state_ready;
  return xnn_status_success;
}

static enum xnn_status setup_deconvolution2d_nhwc(
    xnn_operator_t deconvolution_op,
    enum xnn_operator_type expected_operator_type, const void* input,
    const void* quantization_params, void* output, void* workspace) {
  if (deconvolution_op->type != expected_operator_type) {
    xnn_log_error(
        "failed to setup operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(expected_operator_type),
        xnn_operator_type_to_string_v2(deconvolution_op));
    return xnn_status_invalid_parameter;
  }

  if (deconvolution_op->weights_cache != NULL &&
      !xnn_weights_cache_is_finalized(deconvolution_op->weights_cache)) {
    xnn_log_error("failed to setup %s operator: weights cache is not finalized",
                  xnn_operator_type_to_string(expected_operator_type));
    return xnn_status_invalid_state;
  }

  switch (deconvolution_op->state) {
    case xnn_run_state_skip:
      return xnn_status_success;
    case xnn_run_state_invalid:
      xnn_log_error(
          "failed to setup %s operator: operator has not been reshaped yet",
          xnn_operator_type_to_string_v2(deconvolution_op));
      return xnn_status_invalid_state;
    case xnn_run_state_needs_setup:
      // Operator has been reshaped, but not setup, continue with setup.
    case xnn_run_state_ready:
      // Operator has been reshaped, and we are setting up with different
      // pointers.
      break;
  }

  deconvolution_op->convolution_op->input = input;
  deconvolution_op->convolution_op->output = output;
  deconvolution_op->quantization_params = quantization_params;

  switch (deconvolution_op->ukernel.type) {
    case xnn_microkernel_type_igemm:
      return setup_igemm_path(deconvolution_op, input, workspace);
    case xnn_microkernel_type_subconv2d:
      return setup_subconv2d_path(deconvolution_op, input, output, workspace);
    default:
      XNN_UNREACHABLE;
  }
}

enum xnn_status xnn_setup_deconvolution2d_nhwc_qs8(
    xnn_operator_t deconvolution_op, const int8_t* input, int8_t* output,
    void* workspace) {
  return setup_deconvolution2d_nhwc(
      deconvolution_op, xnn_operator_type_deconvolution_nhwc_qs8, input,
      /*quantization_params=*/NULL, output, workspace);
}

enum xnn_status xnn_setup_deconvolution2d_nhwc_qs8_qc8w(
    xnn_operator_t deconvolution_op, const int8_t* input, int8_t* output,
    void* workspace) {
  return setup_deconvolution2d_nhwc(
      deconvolution_op, xnn_operator_type_deconvolution_nhwc_qs8_qc8w, input,
      /*quantization_params=*/NULL, output, workspace);
}

enum xnn_status xnn_setup_deconvolution2d_nhwc_pqs8_qs8_qc8w(
    xnn_operator_t deconvolution_op, const int8_t* input, int8_t* output,
    void* workspace) {
  return setup_deconvolution2d_nhwc(
      deconvolution_op, xnn_operator_type_deconvolution_nhwc_pqs8_qs8_qc8w,
      input,
      /*quantization_params=*/NULL, output, workspace);
}

enum xnn_status xnn_setup_deconvolution2d_nhwc_qu8(
    xnn_operator_t deconvolution_op, const uint8_t* input, uint8_t* output,
    void* workspace) {
  return setup_deconvolution2d_nhwc(
      deconvolution_op, xnn_operator_type_deconvolution_nhwc_qu8, input,
      /*quantization_params=*/NULL, output, workspace);
}

enum xnn_status xnn_setup_deconvolution2d_nhwc_f16(
    xnn_operator_t deconvolution_op, const void* input, void* output,
    void* workspace) {
  return setup_deconvolution2d_nhwc(
      deconvolution_op, xnn_operator_type_deconvolution_nhwc_f16, input,
      /*quantization_params=*/NULL, output, workspace);
}

enum xnn_status xnn_setup_deconvolution2d_nhwc_qd8_f32_qc8w(
    xnn_operator_t deconvolution_op, const int8_t* input, float* output,
    const struct xnn_quantization_params* quantization_params,
    void* workspace) {
  return setup_deconvolution2d_nhwc(
      deconvolution_op, xnn_operator_type_deconvolution_nhwc_qd8_f32_qc8w,
      input, quantization_params, output, workspace);
}

enum xnn_status xnn_setup_deconvolution2d_nhwc_qdu8_f32_qc8w(
    xnn_operator_t deconvolution_op, const int8_t* input, float* output,
    const struct xnn_quantization_params* quantization_params,
    void* workspace) {
  return setup_deconvolution2d_nhwc(
      deconvolution_op, xnn_operator_type_deconvolution_nhwc_qdu8_f32_qc8w,
      input, quantization_params, output, workspace);
}

enum xnn_status xnn_setup_deconvolution2d_nhwc_f32(
    xnn_operator_t deconvolution_op, const float* input, float* output,
    void* workspace) {
  return setup_deconvolution2d_nhwc(
      deconvolution_op, xnn_operator_type_deconvolution_nhwc_f32, input,
      /*quantization_params=*/NULL, output, workspace);
}
