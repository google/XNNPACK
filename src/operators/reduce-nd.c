// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "include/xnnpack.h"
#include "src/xnnpack/allocator.h"
#include "src/xnnpack/compute.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microkernel-type.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/normalization.h"
#include "src/xnnpack/operator-type.h"
#include "src/xnnpack/operator-utils.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/params.h"
#include "src/xnnpack/reference-config.h"
#include <pthreadpool.h>

static enum xnn_status create_reduce_nd(
    uint32_t flags,
    uint32_t log2_data_element_size,
    uint32_t log2_accumulator_element_size,
    enum xnn_operator_type operator_type,
    const struct xnn_reduce_config* reduce_config,
    const struct xnn_xx_fill_config* fill_config,
    const struct xnn_unary_elementwise_config* cvt_config,
    const void* params,
    size_t params_size,
    const void* cvt_params,
    size_t cvt_params_size,
    xnn_operator_t* reduce_op_out)
{
  xnn_operator_t reduce_op = NULL;
  enum xnn_status status = xnn_status_uninitialized;

  if (reduce_op_out == NULL) {
    xnn_log_error(
        "failed to create %s operator: reduce_op_out must be non-NULL",
        xnn_operator_type_to_string(operator_type));
    return xnn_status_invalid_parameter;
  }

  if ((params_size != 0 && params == NULL) ||
      (cvt_params_size != 0 && cvt_params == NULL)) {
    xnn_log_error(
        "failed to create %s operator: params and cvt_params must be non-NULL",
        xnn_operator_type_to_string(operator_type));
    return xnn_status_invalid_parameter;
  }

  if ((xnn_params.init_flags & XNN_INIT_FLAG_XNNPACK) == 0) {
    xnn_log_error("failed to create %s operator: XNNPACK is not initialized",
      xnn_operator_type_to_string(operator_type));
    goto error;
  }

  status = xnn_status_out_of_memory;

  reduce_op = xnn_allocate_zero_simd_memory(sizeof(struct xnn_operator));
  if (reduce_op == NULL) {
    xnn_log_error(
      "failed to allocate %zu bytes for %s operator descriptor",
      sizeof(struct xnn_operator), xnn_operator_type_to_string(operator_type));
    goto error;
  }
  reduce_op->dynamic_context.reduce = xnn_allocate_zero_simd_memory(sizeof(struct reduce_context));
  if (reduce_op->dynamic_context.reduce == NULL) {
    xnn_log_error(
      "failed to allocate %zu bytes for %s operator descriptor",
      sizeof(struct reduce_context), xnn_operator_type_to_string(operator_type));
    goto error;
  }
  reduce_op->compute = xnn_allocate_zero_memory(sizeof(struct compute_parameters));
  if (reduce_op->compute == NULL) {
    xnn_log_error("failed to allocate %zu bytes for %s operator descriptor",
                  sizeof(struct compute_parameters),
                  xnn_operator_type_to_string(operator_type));
    goto error;
  }
  reduce_op->num_compute_invocations = 1;
  xnn_allocate_extra_params(reduce_op, /*num_extra_params=*/1);

  reduce_op->type = operator_type;
  reduce_op->flags = flags;
  reduce_op->reduce_config = reduce_config;
  reduce_op->cvt_config = cvt_config;
  reduce_op->fill_config = fill_config;
  reduce_op->reduce.log2_data_element_size = log2_data_element_size;
  reduce_op->reduce.log2_accumulator_element_size = log2_accumulator_element_size;
  reduce_op->reduce.identity_value =
      reduce_op->reduce_config->identity_value;

  if (params_size != 0) {
    memcpy(&reduce_op->params, params, params_size);
  }
  if (cvt_params_size != 0) {
    memcpy(reduce_op->extra_params, cvt_params, cvt_params_size);
  }

  reduce_op->state = xnn_run_state_invalid;

  *reduce_op_out = reduce_op;
  return xnn_status_success;

error:
  xnn_delete_operator(reduce_op);
  return status;
}

static int cmp_value_size_t(const void* a_ptr, const void* b_ptr) {
  const size_t a = *((const size_t*)a_ptr);
  const size_t b = *((const size_t*)b_ptr);
  return (b < a) - (b > a);
}

static uint32_t get_identity_value(xnn_operator_t reduce_op, size_t num_reduction_elements) {
  uint32_t identity_value = reduce_op->reduce.identity_value;
  if (num_reduction_elements == 0) {
    if (reduce_op->type == xnn_operator_type_mean_nd ||
        reduce_op->type == xnn_operator_type_mean_squared_nd) {
      // The identity value here really should be 0, and not need a special
      // case. However, because we handle mean by scaling inside the kernel, and
      // we don't call the kernel if the reduction is empty, we need to hack the
      // identity value to produce the mean instead. Since the mean of an empty
      // set would be 0/0 = NaN.
      identity_value = float_as_uint32(NAN);
    }
  }
  return identity_value;
}

// Tile the innermost output dimension so that each task reduces at least this
// many input elements and small reductions don't wake the thread pool. Outer
// output dimensions are not tiled.
#define XNN_MIN_REDUCE_ELEMENTS_PER_TASK 4096

static size_t reduce_tile(size_t reduction_elements, size_t granularity) {
  return round_up(divide_round_up(XNN_MIN_REDUCE_ELEMENTS_PER_TASK,
                                  max(reduction_elements, 1)),
                  granularity);
}

static enum xnn_status reshape_reduce_nd(
    xnn_operator_t reduce_op, size_t num_reduction_axes,
    const int64_t* reduction_axes, size_t num_input_dims,
    const size_t* input_shape, size_t* workspace_size,
    enum xnn_operator_type expected_operator_type, pthreadpool_t threadpool) {
  if (reduce_op->type != expected_operator_type) {
    xnn_log_error(
        "failed to reshape operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(expected_operator_type),
        xnn_operator_type_to_string_v2(reduce_op));
    return xnn_status_invalid_parameter;
  }
  reduce_op->state = xnn_run_state_invalid;

  if ((xnn_params.init_flags & XNN_INIT_FLAG_XNNPACK) == 0) {
    xnn_log_error("failed to reshape %s operator: XNNPACK is not initialized",
                  xnn_operator_type_to_string_v2(reduce_op));
    return xnn_status_uninitialized;
  }

  if (num_input_dims == 0) {
    xnn_log_error(
        "failed to reshape %s operator with %zu input dimensions: "
        "num_input_dims must be non-zero",
        xnn_operator_type_to_string_v2(reduce_op), num_input_dims);
    return xnn_status_invalid_parameter;
  }

  if (input_shape == NULL) {
    xnn_log_error(
        "failed to reshape %s operator: input_shape must be non-NULL",
        xnn_operator_type_to_string_v2(reduce_op));
    return xnn_status_invalid_parameter;
  }

  if (num_input_dims > XNN_MAX_TENSOR_DIMS) {
    xnn_log_error(
        "failed to reshape %s operator with %zu input dimensions: "
        "the number of input dimensions must not exceed %d",
        xnn_operator_type_to_string_v2(reduce_op), num_input_dims,
        XNN_MAX_TENSOR_DIMS);
    return xnn_status_unsupported_parameter;
  }

  if (num_reduction_axes == 0) {
    xnn_log_error(
        "failed to reshape %s operator with %zu reduction axes: the number of "
        "valid reduction axes must be non-zero",
        xnn_operator_type_to_string_v2(reduce_op), num_reduction_axes);
    return xnn_status_invalid_parameter;
  }

  if (reduction_axes == NULL) {
    xnn_log_error(
        "failed to reshape %s operator: reduction_axes must be non-NULL",
        xnn_operator_type_to_string_v2(reduce_op));
    return xnn_status_invalid_parameter;
  }

  if (num_reduction_axes > XNN_MAX_TENSOR_DIMS) {
    xnn_log_error(
        "failed to reshape %s operator with %zu reduction axes: the number of "
        "reduction axes must not exceed %d",
        xnn_operator_type_to_string_v2(reduce_op), num_reduction_axes,
        XNN_MAX_TENSOR_DIMS);
    return xnn_status_invalid_parameter;
  }

  for (size_t i = 0; i < num_reduction_axes; i++) {
    if (reduction_axes[i] < -(int64_t) num_input_dims ||
        reduction_axes[i] >= (int64_t) num_input_dims) {
      xnn_log_error(
          "failed to reshape %s operator with %" PRId64 " reduction axis: "
          "axis must be in [-%zu, %zu)",
          xnn_operator_type_to_string_v2(reduce_op), reduction_axes[i],
          num_input_dims, num_input_dims);
      return xnn_status_invalid_parameter;
    }
  }

  size_t normalized_reduction_axes[XNN_MAX_TENSOR_DIMS];
  assert(num_reduction_axes <= XNN_MAX_TENSOR_DIMS);
  for (int i = 0; i < num_reduction_axes; i++) {
    normalized_reduction_axes[i] = 0 <= reduction_axes[i]
                                       ? reduction_axes[i]
                                       : num_input_dims + reduction_axes[i];
  }
  qsort(normalized_reduction_axes, num_reduction_axes, sizeof(size_t),
        cmp_value_size_t);

  if (num_reduction_axes == 0 || normalized_reduction_axes[0] >= num_input_dims) {
    xnn_log_error(
        "failed to reshape %s operator with %zu reduction axes: the number of "
        "valid reduction axes must be non-zero",
        xnn_operator_type_to_string_v2(reduce_op), num_reduction_axes);
    return xnn_status_invalid_parameter;
  }

  // Remove duplicate reduction axes.
  int i = 0;
  // The array is sorted, we're done when an axis is bigger than num_input_dims.
  for (int j = 1;
       j < num_reduction_axes && normalized_reduction_axes[j] < num_input_dims;
       ++j) {
    // Shift non-duplicate elements forward.
    if (normalized_reduction_axes[i] != normalized_reduction_axes[j]) {
      normalized_reduction_axes[++i] = normalized_reduction_axes[j];
    }
  }
  num_reduction_axes = i + 1;

  assert(num_reduction_axes <= num_input_dims);

  size_t normalized_input_shape[XNN_MAX_TENSOR_DIMS];
  assert(num_input_dims <= XNN_MAX_TENSOR_DIMS);
  memcpy(normalized_input_shape, input_shape, num_input_dims * sizeof(size_t));

  xnn_normalize_reduction(
    &num_reduction_axes, normalized_reduction_axes,
    &num_input_dims, normalized_input_shape);

  size_t num_output_elements = 1;
  size_t reduction_axis_index = 0;
  for (size_t i = 0; i < num_input_dims; i++) {
    if (reduction_axis_index < num_reduction_axes &&
        normalized_reduction_axes[reduction_axis_index] == i) {
      reduction_axis_index++;
    } else {
      if (!xnn_safe_mul(num_output_elements, normalized_input_shape[i],
                        &num_output_elements)) {
        xnn_log_error("failed to reshape %s operator: output size overflow",
                      xnn_operator_type_to_string_v2(reduce_op));
        return xnn_status_out_of_memory;
      }
    }
  }

  if (num_output_elements == 0) {
    reduce_op->state = xnn_run_state_skip;
    return xnn_status_success;
  }

  memmove(&normalized_input_shape[XNN_MAX_TENSOR_DIMS - num_input_dims], &normalized_input_shape[0], sizeof(size_t) * num_input_dims);
  for (int i = 0; i < XNN_MAX_TENSOR_DIMS - num_input_dims; ++i) {
    normalized_input_shape[i] = 1;
  }
  const uint32_t log2_data_element_size = reduce_op->reduce.log2_data_element_size;
  const uint32_t log2_accumulator_element_size =
      reduce_op->reduce.log2_accumulator_element_size;
  const uint32_t log2_output_element_size =
      reduce_op->cvt_config != NULL ? log2_data_element_size
                                    : log2_accumulator_element_size;
  const bool is_old_reduce =
      reduce_op->ukernel.type != xnn_microkernel_type_reduce2;
  reduce_op->ukernel.type = is_old_reduce
      ? xnn_microkernel_type_reduce
      : xnn_microkernel_type_reduce2;
  // Reduction along the innermost dimension.

  size_t num_reduction_elements;
  if (normalized_reduction_axes[num_reduction_axes - 1] == num_input_dims - 1) {
    if (workspace_size != NULL) {
      size_t num_output_elements;
      size_t raw_workspace_size;
      if (!xnn_safe_mul(normalized_input_shape[0], normalized_input_shape[2],
                        &num_output_elements) ||
          !xnn_safe_mul(num_output_elements, normalized_input_shape[4],
                        &num_output_elements) ||
          !xnn_safe_mul(num_output_elements,
                        (size_t) 1 << log2_accumulator_element_size,
                        &raw_workspace_size) ||
          !xnn_safe_add(raw_workspace_size, XNN_EXTRA_BYTES, workspace_size)) {
        xnn_log_error("failed to reshape %s operator: workspace size overflow",
                      xnn_operator_type_to_string_v2(reduce_op));
        return xnn_status_out_of_memory;
      }
    }
    if (!xnn_safe_mul(normalized_input_shape[1], normalized_input_shape[3],
                      &num_reduction_elements) ||
        !xnn_safe_mul(num_reduction_elements, normalized_input_shape[5],
                      &num_reduction_elements)) {
      xnn_log_error(
          "failed to reshape %s operator: reduction elements overflow",
          xnn_operator_type_to_string_v2(reduce_op));
      return xnn_status_out_of_memory;
    }
    const size_t axis_dim = normalized_input_shape[5];

    if (reduce_op->reduce_config->update != NULL) {
      float scale = 1.0f;
      if (reduce_op->type == xnn_operator_type_mean_nd ||
          reduce_op->type == xnn_operator_type_mean_squared_nd) {
        scale = 1.0f / num_reduction_elements;
      }
      reduce_op->reduce_config->update(&reduce_op->params.reduce, scale);
    }

    uint32_t identity_value = get_identity_value(reduce_op, num_reduction_elements);
    *reduce_op->dynamic_context.reduce = (struct reduce_context) {
      .channels = axis_dim << log2_data_element_size,
      .accumulation_element_size = UINT32_C(1) << log2_accumulator_element_size,
      .output_element_size = UINT32_C(1) << log2_output_element_size,
      .identity_value = identity_value,
      .ukernel.contiguous_reduce = reduce_op->reduce_config->ukernel,
      .is_old_reduce = is_old_reduce,
    };

    reduce_op->dynamic_context.reduce->fill_ukernel = reduce_op->fill_config->ukernel;

    reduce_op->compute[0].type = xnn_parallelization_type_3d_tile_1d_dynamic;
    reduce_op->compute[0].task_3d_tile_1d_dynamic =
        (pthreadpool_task_3d_tile_1d_dynamic_t)xnn_compute_contiguous_reduce;
    reduce_op->compute[0].range[0] = normalized_input_shape[0];
    reduce_op->compute[0].range[1] = normalized_input_shape[2];
    reduce_op->compute[0].range[2] = normalized_input_shape[4];
    reduce_op->compute[0].tile[0] = reduce_tile(num_reduction_elements, 1);
    reduce_op->dynamic_context.reduce->output_stride[XNN_MAX_TENSOR_DIMS / 2 - 1] = 1;
    for (int i = XNN_MAX_TENSOR_DIMS / 2 -  2; i >= 0; --i) {
      reduce_op->dynamic_context.reduce->output_stride[i] = (reduce_op->dynamic_context.reduce->output_stride[i + 1] * normalized_input_shape[(i + 1) * 2]);
    }
  } else {
    // Reduction along the non-innermost dimension
    const size_t channel_like_dim = normalized_input_shape[XNN_MAX_TENSOR_DIMS - 1];
    if (workspace_size != NULL) {
      size_t num_output_elements;
      size_t raw_workspace_size;
      if (!xnn_safe_mul(normalized_input_shape[1], normalized_input_shape[3],
                        &num_output_elements) ||
          !xnn_safe_mul(num_output_elements, normalized_input_shape[5],
                        &num_output_elements) ||
          !xnn_safe_mul(num_output_elements,
                        (size_t) 1 << log2_accumulator_element_size,
                        &raw_workspace_size) ||
          !xnn_safe_add(raw_workspace_size, XNN_EXTRA_BYTES, workspace_size)) {
        xnn_log_error("failed to reshape %s operator: workspace size overflow",
                      xnn_operator_type_to_string_v2(reduce_op));
        return xnn_status_out_of_memory;
      }
    }
    if (!xnn_safe_mul(normalized_input_shape[0], normalized_input_shape[2],
                      &num_reduction_elements) ||
        !xnn_safe_mul(num_reduction_elements, normalized_input_shape[4],
                      &num_reduction_elements)) {
      xnn_log_error(
          "failed to reshape %s operator: reduction elements overflow",
          xnn_operator_type_to_string_v2(reduce_op));
      return xnn_status_out_of_memory;
    }
    const size_t axis_dim = normalized_input_shape[4];

    if (reduce_op->reduce_config->update != NULL) {
      float scale = 1.0f;
      if (reduce_op->type == xnn_operator_type_mean_nd ||
          reduce_op->type == xnn_operator_type_mean_squared_nd) {
        scale = 1.0f / num_reduction_elements;
      }
      reduce_op->reduce_config->update(&reduce_op->params.reduce, scale);
    }
    if (reduce_op->channels != channel_like_dim) {
      size_t raw_zero_size;
      size_t zero_size;
      if (!xnn_safe_mul(channel_like_dim,
                        (size_t) 1 << log2_data_element_size,
                        &raw_zero_size) ||
          !xnn_safe_add(raw_zero_size, XNN_EXTRA_BYTES, &zero_size)) {
        xnn_log_error(
            "failed to reshape %s operator: zero size overflows size_t",
            xnn_operator_type_to_string_v2(reduce_op));
        return xnn_status_out_of_memory;
      }
      // Note: zero buffer must be SIMD-aligned, so we can't use xnn_reallocate_memory
      xnn_release_simd_memory(reduce_op->zero_buffer);
      reduce_op->zero_buffer = xnn_allocate_zero_simd_memory(zero_size);
      if (reduce_op->zero_buffer == NULL) {
        xnn_log_error(
            "failed to allocate %zu bytes for %s operator zero padding",
            zero_size, xnn_operator_type_to_string_v2(reduce_op));
        return xnn_status_out_of_memory;
      }
      reduce_op->channels = channel_like_dim;
    }

    uint32_t identity_value = get_identity_value(reduce_op, num_reduction_elements);
    if (is_old_reduce) {
      *reduce_op->dynamic_context.reduce = (struct reduce_context) {
        .zero = reduce_op->zero_buffer,
        .channels = axis_dim,
        .ukernel.discontiguous_reduce = reduce_op->reduce_config->rd_ukernel,
        .accumulation_element_size = UINT32_C(1) << log2_accumulator_element_size,
        .output_element_size = UINT32_C(1) << log2_output_element_size,
        .identity_value = identity_value,
        .is_old_reduce = true,
      };
    } else {
      *reduce_op->dynamic_context.reduce = (struct reduce_context) {
        .zero = reduce_op->zero_buffer,
        .channels = axis_dim,
        .ukernel.discontiguous_reduce2 = reduce_op->reduce_config->rd_ukernel2,
        .accumulation_element_size = UINT32_C(1) << log2_accumulator_element_size,
        .output_element_size = UINT32_C(1) << log2_output_element_size,
        .identity_value = identity_value,
        .is_old_reduce = false,
      };
    }


    reduce_op->dynamic_context.reduce->fill_ukernel = reduce_op->fill_config->ukernel;

    reduce_op->compute[0].type = xnn_parallelization_type_3d_tile_1d_dynamic;
    reduce_op->compute[0].task_3d_tile_1d_dynamic =
        (pthreadpool_task_3d_tile_1d_dynamic_t)xnn_compute_discontiguous_reduce;
    reduce_op->compute[0].range[0] = normalized_input_shape[1];
    reduce_op->compute[0].range[1] = normalized_input_shape[3];
    reduce_op->compute[0].range[2] = normalized_input_shape[5];
    reduce_op->compute[0].tile[0] = reduce_tile(
        num_reduction_elements, max(reduce_op->reduce_config->rd_width, 1));
    reduce_op->dynamic_context.reduce->output_stride[XNN_MAX_TENSOR_DIMS / 2 - 1] = 1;
    for (int i = XNN_MAX_TENSOR_DIMS / 2 -  2; i >= 0; --i) {
      reduce_op->dynamic_context.reduce->output_stride[i] = (reduce_op->dynamic_context.reduce->output_stride[i + 1] * normalized_input_shape[(i * 2+3)]);
    }
  }
  memcpy(&reduce_op->dynamic_context.reduce->params, &reduce_op->params.reduce, sizeof(reduce_op->params.reduce));
  memcpy(&reduce_op->dynamic_context.reduce->cvt_params,
         &reduce_op->extra_params->unary,
         sizeof(reduce_op->extra_params->unary));
  reduce_op->dynamic_context.reduce->input_stride[XNN_MAX_TENSOR_DIMS - 1] = (1 << log2_data_element_size);
  if (reduce_op->cvt_config) {
    reduce_op->dynamic_context.reduce->cvt_ukernel = reduce_op->cvt_config->ukernel;
    // int32 is not actually a quantized type, so we need to include the input
    // zero point (multiplied by the number of reduction elements) as part of
    // the computation of the output zero point.
    // The conversion normally looks like:
    //
    //   y = (x - x_zero_point) * x_scale * inv_y_scale + y_zero_point
    //
    // Since this conversion ignores x_zero_point and x_scale, rewrite to:
    //
    //   y = x * x_scale * inv_y_scale - x_zero_point * x_scale * inv_y_scale + y_zero_point
    //
    // Now we can say:
    //
    //   inv_y_scale' = x_scale * inv_y_scale
    //   y_zero_point' = y_zero_point - x_zero_point * x_scale * inv_y_scale
    reduce_op->dynamic_context.reduce->cvt_params.reference.inv_y_scale =
        reduce_op->dynamic_context.reduce->params.qs8.scale;
    reduce_op->dynamic_context.reduce->cvt_params.reference.y_zero_point -=
        ((int32_t) num_reduction_elements *
        reduce_op->dynamic_context.reduce->cvt_params.reference.x_zero_point) *
        reduce_op->dynamic_context.reduce->cvt_params.reference.inv_y_scale;
  }
  for (int i = XNN_MAX_TENSOR_DIMS - 2; i >= 0; --i) {
    reduce_op->dynamic_context.reduce->input_stride[i] = (reduce_op->dynamic_context.reduce->input_stride[i + 1] * normalized_input_shape[i + 1]);
  }
  memcpy(reduce_op->dynamic_context.reduce->input_shape, normalized_input_shape, XNN_MAX_TENSOR_DIMS * sizeof(size_t));
  reduce_op->state = xnn_run_state_needs_setup;

  return xnn_status_success;
}

static enum xnn_status setup_reduce_nd(
    xnn_operator_t reduce_op,
    void* workspace,
    const float* input,
    float* output,
    enum xnn_operator_type expected_operator_type)
{
  if (reduce_op->type != expected_operator_type) {
    xnn_log_error(
        "failed to setup operator: operator type mismatch (expected %s, got "
        "%s)",
        xnn_operator_type_to_string(expected_operator_type),
        xnn_operator_type_to_string_v2(reduce_op));
    return xnn_status_invalid_parameter;
  }

  switch (reduce_op->state) {
    case xnn_run_state_skip:
      return xnn_status_success;
    case xnn_run_state_invalid:
      xnn_log_error(
          "failed to setup %s operator: operator has not been reshaped yet",
          xnn_operator_type_to_string_v2(reduce_op));
      return xnn_status_invalid_state;
    case xnn_run_state_needs_setup:
      // Operator has been reshaped, but not setup, continue with setup.
    case xnn_run_state_ready:
      // Operator has been reshaped, and we are setting up with different pointers.
      break;
  }

  reduce_op->dynamic_context.reduce->input = input;
  reduce_op->dynamic_context.reduce->output = output;
  reduce_op->dynamic_context.reduce->workspace = workspace;
  reduce_op->state = xnn_run_state_ready;

  return xnn_status_success;
}

enum xnn_status xnn_create_reduce_nd_v2(
    const enum xnn_reduce_operator reduce_operator_type,
    const enum xnn_datatype input_datatype,
    const enum xnn_datatype output_datatype,
    const struct xnn_quantization_params* input_quantization,
    const struct xnn_quantization_params* output_quantization,
    uint32_t flags,
    xnn_operator_t* reduce_op_out)
{
  enum xnn_operator_type operator_type = xnn_reduce_operator_to_operator_type(reduce_operator_type);

  // The config initialization functions return NULL on error. Because each
  // datatype uses a different combination of functions, we use an `unused`
  // sentinel value (!= NULL) to have one shared check for successful
  // configuration. The unsued pointers must then be reset to NULL before
  // calling `create_reduce_nd`.
  const struct xnn_unary_elementwise_config* cvt_unused = (void*) -1;

  const bool is_minmax = (operator_type == xnn_operator_type_reduce_max_nd ||
                          operator_type == xnn_operator_type_reduce_min_nd);
  const bool is_fp16_to_fp32 = input_datatype == xnn_datatype_fp16 &&
                               output_datatype == xnn_datatype_fp32 &&
                               !is_minmax;
  if (input_datatype != output_datatype && !is_fp16_to_fp32) {
    xnn_log_error(
        "failed to create %s operator: unsupported input (%s) to output (%s) "
        "data type combination",
        xnn_operator_type_to_string(operator_type),
        xnn_datatype_to_string(input_datatype),
        xnn_datatype_to_string(output_datatype));
    return xnn_status_invalid_parameter;
  }

  // Load configs.
  const struct xnn_reduce_config* reduce_config = NULL;
  const struct xnn_unary_elementwise_config* cvt_config = NULL;
  const struct xnn_xx_fill_config* fill_config = xnn_init_xx_fill_config();

  uint32_t log2_data_element_size = xnn_datatype_log2_size_bytes(input_datatype);
  uint32_t log2_accumulator_element_size;
  switch (input_datatype) {
    case xnn_datatype_fp16: {
      switch (operator_type) {
        case xnn_operator_type_sum_nd:
        case xnn_operator_type_mean_nd:
          reduce_config = xnn_init_f16_f32acc_rsum_config(flags);
          break;
        case xnn_operator_type_sum_squared_nd:
        case xnn_operator_type_mean_squared_nd:
          reduce_config = xnn_init_f16_f32acc_rsum2_config(flags);
          break;
        case xnn_operator_type_reduce_min_nd:
          reduce_config = xnn_init_f16_rmin_config();
          break;
        case xnn_operator_type_reduce_max_nd:
          reduce_config = xnn_init_f16_rmax_config();
          break;
        default:
          break;
      }
      if (is_minmax) {
        log2_accumulator_element_size = 1;
        cvt_config = cvt_unused;
      } else if (output_datatype == xnn_datatype_fp32) {
        log2_accumulator_element_size = 2;
        cvt_config = cvt_unused;
      } else {
        log2_accumulator_element_size = 2;
        cvt_config = xnn_init_f32_to_f16_cvt_config();
      }
      break;
    }
    case xnn_datatype_fp32: {
      switch (operator_type) {
        case xnn_operator_type_sum_nd:
        case xnn_operator_type_mean_nd:
          reduce_config = xnn_init_f32_rsum_config();
          break;
        case xnn_operator_type_sum_squared_nd:
        case xnn_operator_type_mean_squared_nd:
          reduce_config = xnn_init_f32_rsum2_config();
          break;
        case xnn_operator_type_reduce_min_nd:
          reduce_config = xnn_init_f32_rmin_config();
          break;
        case xnn_operator_type_reduce_max_nd:
          reduce_config = xnn_init_f32_rmax_config();
          break;
        default:
          break;
      }

      log2_accumulator_element_size = 2;
      cvt_config = cvt_unused;
      break;
    }
    case xnn_datatype_qint8: { // qs8
      switch (operator_type) {
        case xnn_operator_type_sum_nd:
        case xnn_operator_type_mean_nd:
          reduce_config = xnn_init_qs8_rsum_config();
          break;
        case xnn_operator_type_reduce_min_nd:
          reduce_config = xnn_init_s8_rmin_config();
          break;
        case xnn_operator_type_reduce_max_nd:
          reduce_config = xnn_init_s8_rmax_config();
          break;
        default:
          break;
      }
      if (is_minmax) {
        assert(input_quantization->scale == output_quantization->scale);
        assert(
          input_quantization->zero_point == output_quantization->zero_point);
        log2_accumulator_element_size = 0;
        cvt_config = cvt_unused;
      } else {
        log2_accumulator_element_size = 2;
        cvt_config = xnn_init_unary_reference_config(
          xnn_unary_convert, xnn_datatype_int32, xnn_datatype_qint8);
      }
      break;
    }
    case xnn_datatype_quint8: { // qu8
      switch (operator_type) {
        case xnn_operator_type_sum_nd:
        case xnn_operator_type_mean_nd:
          reduce_config = xnn_init_qu8_rsum_config();
          break;
        case xnn_operator_type_reduce_min_nd:
          reduce_config = xnn_init_u8_rmin_config();
          break;
        case xnn_operator_type_reduce_max_nd:
          reduce_config = xnn_init_u8_rmax_config();
          break;
        default:
          break;
      }
      if (is_minmax) {
        assert(input_quantization->scale == output_quantization->scale);
        assert(
          input_quantization->zero_point == output_quantization->zero_point);
        log2_accumulator_element_size = 0;
        cvt_config = cvt_unused;
      } else {
        log2_accumulator_element_size = 2;
        // We just use an int32 -> qu8 conversion. This means we effectively
        // only have a 31-bit accumulator instead of 32-bit, but that seems
        // insignificant.
        cvt_config = xnn_init_unary_reference_config(
          xnn_unary_convert, xnn_datatype_int32, xnn_datatype_quint8);
      }
      break;
    }
    default:
      xnn_log_error("failed to create Sum (ND) operator: unsupported data type: %s",
                  xnn_datatype_to_string(input_datatype));
      return xnn_status_invalid_parameter;
  };

  // Check configs and restore unused pointers to NULL.
  if (reduce_config == NULL || cvt_config == NULL) {
    xnn_log_error(
        "failed to create %s (%s) operator: unsupported hardware configuration",
        xnn_operator_type_to_string(operator_type), xnn_datatype_to_string(input_datatype));
    return xnn_status_unsupported_hardware;
  } else {
    cvt_config = cvt_config == cvt_unused ? NULL : cvt_config;
  }

  struct xnn_reduce_params params;
  size_t params_size = 0;
  // Setup parameters
  if (reduce_config->init.reduce) {
    params_size = reduce_config->init.reduce(&params, input_quantization,
                                             output_quantization);
  }
  union xnn_unary_uparams cvt_params;
  size_t cvt_params_size = 0;
  if (cvt_config && cvt_config->init) {
    cvt_params_size = cvt_config->init(&cvt_params, NULL, input_quantization, output_quantization);
  }

  // TODO(b/405244706): once all the datatypes and reductions are supported,
  // turn back to just return `create_reduce_nd` result.
  enum xnn_status status = xnn_status_invalid_state;
  status = create_reduce_nd(
      flags, log2_data_element_size, log2_accumulator_element_size,
      operator_type, reduce_config, fill_config, cvt_config, &params,
      params_size, &cvt_params, cvt_params_size, reduce_op_out);
  if (status != xnn_status_success) {
    return status;
  }

  if ((input_datatype == xnn_datatype_fp16 || input_datatype == xnn_datatype_fp32) &&
      (reduce_operator_type == xnn_reduce_sum ||
       reduce_operator_type == xnn_reduce_sum_squared ||
       reduce_operator_type == xnn_reduce_mean ||
       reduce_operator_type == xnn_reduce_mean_squared)) {
    (*reduce_op_out)->ukernel.type = xnn_microkernel_type_reduce2;
  }
  return xnn_status_success;
}

enum xnn_status xnn_create_reduce_nd(
    const enum xnn_reduce_operator reduce_operator_type,
    const enum xnn_datatype datatype,
    const struct xnn_quantization_params* input_quantization,
    const struct xnn_quantization_params* output_quantization,
    uint32_t flags,
    xnn_operator_t* reduce_op_out)
{
  return xnn_create_reduce_nd_v2(
      reduce_operator_type, datatype, datatype, input_quantization,
      output_quantization, flags, reduce_op_out);
}

enum xnn_status xnn_reshape_reduce_nd(
    xnn_operator_t reduce_op,
    size_t num_reduction_axes, const int64_t* reduction_axes,
    size_t num_input_dims, const size_t* input_shape, size_t* workspace_size,
    pthreadpool_t threadpool) {
  return reshape_reduce_nd(
      reduce_op, num_reduction_axes, reduction_axes, num_input_dims, input_shape,
      workspace_size,
      reduce_op->type,
      threadpool);
}

enum xnn_status xnn_setup_reduce_nd(
    xnn_operator_t reduce_op,
    void* workspace,
    const void* input,
    void* output)
{
  return setup_reduce_nd(
    reduce_op,
    workspace, input, output,
    reduce_op->type);
}
