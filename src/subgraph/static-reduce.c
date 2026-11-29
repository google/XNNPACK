// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "include/xnnpack.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/subgraph-validation.h"
#include "src/xnnpack/subgraph.h"
#include <pthreadpool.h>

static const size_t NCHW_AXES_MAPPING[4] = {0, 2, 3, 1};
static const size_t INVERSE_NCHW_AXES_MAPPING[4] = {0, 3, 2, 1};

static enum xnn_status rewrite_reduction_axes_for_nchw(
    size_t num_reduction_axes, int64_t* reduction_axes) {
  if (num_reduction_axes > 4) {
    xnn_log_error(
        "failed to rewrite reduction axes for NCHW: num_reduction_axes %zu "
        "exceeds 4",
        num_reduction_axes);
    return xnn_status_invalid_parameter;
  }
  bool mask[4] = {false};
  int64_t original_reduction_axes[4];
  memcpy(original_reduction_axes, reduction_axes,
         num_reduction_axes * sizeof(int64_t));

  for (size_t idx = 0; idx < num_reduction_axes; ++idx) {
    reduction_axes[idx] = NCHW_AXES_MAPPING[original_reduction_axes[idx]];
    mask[reduction_axes[idx]] = true;
  }

  size_t counter = 0;
  for (size_t idx = 0; idx < num_reduction_axes; ++idx) {
    while (mask[counter]) {
      reduction_axes[counter++] = idx;
      mask[idx] = false;
    }
  }
  return xnn_status_success;
}

static enum xnn_status create_reduce_operator(
  const struct xnn_node* node,
  const struct xnn_runtime_value* values,
  size_t num_values,
  struct xnn_operator_data* opdata,
  xnn_weights_cache_t weights_cache)
{
  assert(node->num_inputs == 1);
  assert(node->num_outputs == 1);

  enum xnn_status status;
  const uint32_t input_id = node->inputs[0];
  assert(input_id != XNN_INVALID_VALUE_ID);
  assert(input_id < num_values);
  const struct xnn_runtime_value *input_value = &values[input_id];

  assert(node->num_outputs == 1);
  const uint32_t output_id = node->outputs[0];
  assert(output_id != XNN_INVALID_VALUE_ID);
  assert(output_id < num_values);
  const struct xnn_runtime_value *output_value = &values[output_id];

  struct xnn_quantization_params input_quantization;
  struct xnn_quantization_params output_quantization;

  switch (input_value->datatype) {
    case xnn_datatype_qint8:
    case xnn_datatype_quint8:
      input_quantization.zero_point = values[input_id].quantization.zero_point;
      input_quantization.scale = values[input_id].quantization.scale;
      output_quantization.zero_point = values[output_id].quantization.zero_point;
      output_quantization.scale = values[output_id].quantization.scale;
      break;
    default:
      break;
  }

  status = xnn_create_reduce_nd_v2(
    xnn_node_type_to_reduce_operator(node->type),
    input_value->datatype, output_value->datatype,
    &input_quantization, &output_quantization,
    node->flags,
    &opdata->operator_objects[0]);
  if (status == xnn_status_success) {
    const size_t num_reduction_axes = node->params.reduce.num_reduction_axes;
    opdata->num_reduction_axes = num_reduction_axes;
    memcpy(opdata->reduction_axes, node->params.reduce.reduction_axes,
           num_reduction_axes * sizeof(int64_t));
  }
  return status;
}

static enum xnn_status reshape_reduce_operator(
  struct xnn_operator_data* opdata,
  struct xnn_runtime_value* values,
  size_t num_values,
  pthreadpool_t threadpool)
{
  const uint32_t input_id = opdata->inputs[0];
  assert(input_id != XNN_INVALID_VALUE_ID);
  assert(input_id < num_values);

  const struct xnn_runtime_value* input_value = values + input_id;
  assert(input_value->type == xnn_value_type_dense_tensor);

  const uint32_t output_id = opdata->outputs[0];
  assert(output_id != XNN_INVALID_VALUE_ID);
  assert(output_id < num_values);

  struct xnn_runtime_value* output_value = values + output_id;
  void* workspace_size = &opdata->workspace_size;

  if (output_value->datatype == xnn_datatype_fp32) {
    workspace_size = NULL;
  }

  enum xnn_status status = xnn_status_invalid_state;

  size_t num_reduction_axes = opdata->num_reduction_axes;
  size_t input_num_dims = input_value->shape.num_dims;

  // This is the case when NHWC was rewritten to NCHW.
  int64_t reduction_axes[XNN_MAX_TENSOR_DIMS];
  for (int i = 0; i < num_reduction_axes; i++) {
    reduction_axes[i] = 0 <= opdata->reduction_axes[i]
                            ? opdata->reduction_axes[i]
                            : input_num_dims + opdata->reduction_axes[i];
    if (reduction_axes[i] < 0 || reduction_axes[i] >= (int64_t) input_num_dims) {
      xnn_log_error(
          "failed to reshape Reduce operator with input ID #%" PRIu32
          ": reduction axis #%d (%" PRId64
          ") is out of bounds for a %zu-dimensional input",
          input_id, i, reduction_axes[i], input_num_dims);
      return xnn_status_invalid_parameter;
    }
  }
  size_t input_dims[XNN_MAX_TENSOR_DIMS];
  memcpy(input_dims, input_value->shape.dim, input_num_dims * sizeof(size_t));
  if (input_value->shape.num_dims == 4 && input_value->flags & XNN_VALUE_FLAG_LAYOUT_NCHW) {
    status = rewrite_reduction_axes_for_nchw(num_reduction_axes, reduction_axes);
    if (status != xnn_status_success) {
      return status;
    }

    for (size_t idx = 0; idx < input_num_dims; ++idx) {
      input_dims[idx] = input_value->shape.dim[INVERSE_NCHW_AXES_MAPPING[idx]];
    }
  }

  status = xnn_reshape_reduce_nd(
      opdata->operator_objects[0],
      num_reduction_axes,
      reduction_axes,
      input_num_dims,
      input_dims,
      workspace_size,
      threadpool);

  if (opdata->operator_objects[0]->flags & XNN_FLAG_KEEP_DIMS) {
    output_value->shape.num_dims = input_num_dims;
    for (size_t input_idx = 0; input_idx < input_num_dims; ++input_idx) {
      bool is_axis = false;
      size_t mapped_input_idx = input_idx;
      size_t mapped_output_idx = input_idx;
      if (input_value->flags & XNN_VALUE_FLAG_LAYOUT_NCHW) {
        mapped_input_idx = INVERSE_NCHW_AXES_MAPPING[input_idx];
      }
      if (output_value->flags & XNN_VALUE_FLAG_LAYOUT_NCHW) {
        mapped_output_idx = NCHW_AXES_MAPPING[mapped_input_idx];
      }

      for (size_t axis_idx = 0; axis_idx < num_reduction_axes; ++axis_idx) {
        size_t reduction_axis = reduction_axes[axis_idx];
        if (output_value->flags & XNN_VALUE_FLAG_LAYOUT_NCHW) {
          reduction_axis = NCHW_AXES_MAPPING[reduction_axis];
        }

        if (reduction_axis == mapped_output_idx) {
          is_axis = true;
          break;
        }
      }

      if (is_axis) {
        output_value->shape.dim[input_idx] = 1;
      } else {
        output_value->shape.dim[input_idx] = input_dims[input_idx];
      }
    }
  } else {
    size_t num_skip_axis = 0;
    for (size_t input_idx = 0; input_idx < input_num_dims; ++input_idx) {
      bool is_axis = false;
      size_t mapped_input_idx = input_idx;
      size_t mapped_output_idx = input_idx;
      if (input_value->flags & XNN_VALUE_FLAG_LAYOUT_NCHW) {
        mapped_input_idx = INVERSE_NCHW_AXES_MAPPING[input_idx];
      }
      if (output_value->flags & XNN_VALUE_FLAG_LAYOUT_NCHW) {
        mapped_output_idx = NCHW_AXES_MAPPING[mapped_input_idx];
      }

      for (size_t axis_idx = 0; axis_idx < num_reduction_axes; ++axis_idx) {
        if (reduction_axes[axis_idx] == mapped_output_idx) {
          ++num_skip_axis;
          is_axis = true;
          break;
        }
      }
      if (!is_axis) {
        output_value->shape.dim[input_idx - num_skip_axis] = input_dims[input_idx];
      }
    }
    output_value->shape.num_dims = input_num_dims - num_skip_axis;
  }
  const size_t new_size = xnn_runtime_tensor_get_size(output_value);
  if (new_size > output_value->size) {
    output_value->size = new_size;
    return xnn_status_reallocation_required;
  }
  return status;
}

static enum xnn_status setup_reduce_operator(
  const struct xnn_operator_data* opdata,
  const struct xnn_runtime_value* values,
  size_t num_values,
  pthreadpool_t threadpool)
{
  const uint32_t input_id = opdata->inputs[0];
  assert(input_id != XNN_INVALID_VALUE_ID);
  assert(input_id < num_values);

  const uint32_t output_id = opdata->outputs[0];
  assert(output_id != XNN_INVALID_VALUE_ID);
  assert(output_id < num_values);

  const struct xnn_runtime_value* input_value = values + input_id;
  assert(input_value->type == xnn_value_type_dense_tensor);
  const void* input_data = input_value->data;
  assert(input_data != NULL);

  const struct xnn_runtime_value* output_value = values + output_id;
  assert(output_value->type == xnn_value_type_dense_tensor);
  void* output_data = output_value->data;
  assert(output_data != NULL);

  const bool is_minmax = (opdata->type == xnn_node_type_static_reduce_min ||
                          opdata->type == xnn_node_type_static_reduce_max);
  void* workspace =
      (output_value->datatype != xnn_datatype_fp32 && !is_minmax)
      ? opdata->workspace : NULL;

  return xnn_setup_reduce_nd(opdata->operator_objects[0], workspace, input_data, output_data);
}

enum xnn_status xnn_define_static_reduce(
  xnn_subgraph_t subgraph,
  enum xnn_reduce_operator reduce_operator,
  size_t num_reduction_axes,
  const size_t* reduction_axes,
  uint32_t input_id,
  uint32_t output_id,
  uint32_t flags)
{
  if (num_reduction_axes > XNN_MAX_TENSOR_DIMS) {
    xnn_log_error(
        "failed to define reduce operator with %zu reduction axes: "
        "the number of reduction axes must not exceed %zu",
        num_reduction_axes, (size_t) XNN_MAX_TENSOR_DIMS);
    return xnn_status_unsupported_parameter;
  }
  int64_t signed_reduction_axes[XNN_MAX_TENSOR_DIMS];
  for (int i = 0; i < num_reduction_axes; i++) {
    signed_reduction_axes[i] = reduction_axes[i];
  }
  return xnn_define_static_reduce_v2(subgraph, reduce_operator,
                                     num_reduction_axes, signed_reduction_axes,
                                     input_id, output_id, flags);
}

enum xnn_status xnn_define_static_reduce_v2(
    xnn_subgraph_t subgraph, enum xnn_reduce_operator reduce_operator,
    size_t num_reduction_axes, const int64_t* reduction_axes, uint32_t input_id,
    uint32_t output_id, uint32_t flags) {
  const enum xnn_node_type node_type = xnn_reduce_operator_to_node_type(reduce_operator);
  if(node_type == xnn_node_type_invalid) {
    xnn_log_error("failed to define reduce operator: invalid operation %d.", reduce_operator);
    return xnn_status_invalid_parameter;
  }

  enum xnn_status status;
  if ((status = xnn_subgraph_check_xnnpack_initialized(node_type)) != xnn_status_success) {
    return status;
  }

  status = xnn_subgraph_check_nth_input_node_id(node_type, input_id, subgraph->num_values, 1);
  if (status != xnn_status_success) {
    return status;
  }

  const struct xnn_value* input_value = &subgraph->values[input_id];
  status = xnn_subgraph_check_nth_input_type_dense(node_type, input_id, input_value, 1);
  if (status != xnn_status_success) {
    return status;
  }

  switch (input_value->datatype) {
    case xnn_datatype_bf16:
      if (reduce_operator != xnn_reduce_sum_squared &&
          reduce_operator != xnn_reduce_mean_squared) {
        xnn_log_error(
            "failed to define %s operator with the first input ID #%" PRIu32
            ": unsupported Value datatype %s (%d)",
            xnn_node_type_to_string(node_type), input_id,
            xnn_datatype_to_string(input_value->datatype),
            input_value->datatype);
        return xnn_status_unsupported_parameter;
      }
      break;
    case xnn_datatype_fp16:
    case xnn_datatype_fp32:
      break;
    case xnn_datatype_qint8:
    case xnn_datatype_quint8:
      if (reduce_operator == xnn_reduce_sum_squared ||
          reduce_operator == xnn_reduce_mean_squared) {
        xnn_log_error(
            "failed to define %s operator with the first input ID #%" PRIu32
            ": unsupported Value datatype %s (%d)",
            xnn_node_type_to_string(node_type), input_id,
            xnn_datatype_to_string(input_value->datatype),
            input_value->datatype);
        return xnn_status_unsupported_parameter;
      }
      break;
    default:
      xnn_log_error(
        "failed to define %s operator with the first input ID #%" PRIu32 ": unsupported Value datatype %s (%d)",
        xnn_node_type_to_string(node_type), input_id,
        xnn_datatype_to_string(input_value->datatype), input_value->datatype);
      return xnn_status_unsupported_parameter;
  }

  status = xnn_subgraph_check_output_node_id(node_type, output_id, subgraph->num_values);
  if (status != xnn_status_success) {
    return status;
  }

  const struct xnn_value* output_value = &subgraph->values[output_id];
  status = xnn_subgraph_check_output_type_dense(node_type, output_id, output_value);
  if (status != xnn_status_success) {
    return status;
  }

  const bool is_minmax = reduce_operator == xnn_reduce_min ||
                         reduce_operator == xnn_reduce_max;
  const bool is_fp16_to_fp32 = input_value->datatype == xnn_datatype_fp16 &&
                               output_value->datatype == xnn_datatype_fp32 &&
                               !is_minmax;
  const bool is_bf16_to_fp32 =
      input_value->datatype == xnn_datatype_bf16 &&
      output_value->datatype == xnn_datatype_fp32 &&
      (reduce_operator == xnn_reduce_sum_squared ||
       reduce_operator == xnn_reduce_mean_squared);
  if (input_value->datatype != output_value->datatype && !is_fp16_to_fp32 &&
      !is_bf16_to_fp32) {
    xnn_log_error(
        "failed to define %s operator with input ID #%" PRIu32
        " and output ID #%" PRIu32
        ": mismatching datatypes across input (%s) and output (%s)",
        xnn_node_type_to_string(node_type), input_id, output_id,
        xnn_datatype_to_string(input_value->datatype),
        xnn_datatype_to_string(output_value->datatype));
    return xnn_status_invalid_parameter;
  }
  const bool is_quantized = input_value->datatype == xnn_datatype_qint8 ||
                            input_value->datatype == xnn_datatype_quint8;
  if (is_minmax && is_quantized &&
      (input_value->quantization.zero_point !=
           output_value->quantization.zero_point ||
       input_value->quantization.scale != output_value->quantization.scale)) {
    xnn_log_error(
        "failed to define %s operator with input ID #%" PRIu32
        " and output ID #%" PRIu32
        ": requantization is not supported, input (zero point %" PRId32
        ", scale %.7g) and output (zero point %" PRId32
        ", scale %.7g) quantization parameters must match",
        xnn_node_type_to_string(node_type), input_id, output_id,
        input_value->quantization.zero_point, input_value->quantization.scale,
        output_value->quantization.zero_point,
        output_value->quantization.scale);
    return xnn_status_unsupported_parameter;
  }

  if (num_reduction_axes == 0) {
    xnn_log_error(
      "failed to define %s operator with %zu reduction axes: the number of reduction axes must be non-zero",
      xnn_node_type_to_string(node_type), num_reduction_axes);
    return xnn_status_invalid_parameter;
  }

  if (num_reduction_axes > XNN_MAX_TENSOR_DIMS) {
    xnn_log_error(
      "failed to define %s operator with %zu reduction axes: the number of reduction axes must not exceed %zu",
      xnn_node_type_to_string(node_type), num_reduction_axes, (size_t) XNN_MAX_TENSOR_DIMS);
    return xnn_status_unsupported_parameter;
  }

  struct xnn_node* node = xnn_subgraph_new_node(subgraph);
  if (node == NULL) {
    return xnn_status_out_of_memory;
  }

  node->type = node_type;
  node->params.reduce.num_reduction_axes = num_reduction_axes;
  memcpy(node->params.reduce.reduction_axes, reduction_axes,
         num_reduction_axes * sizeof(int64_t));
  node->num_inputs = 1;
  node->inputs[0] = input_id;
  node->num_outputs = 1;
  node->outputs[0] = output_id;
  node->flags = flags;

  node->create = create_reduce_operator;
  node->reshape = reshape_reduce_operator;
  node->setup = setup_reduce_operator;

  return xnn_status_success;
}
