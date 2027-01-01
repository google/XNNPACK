// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/operator-type.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/subgraph-validation.h"
#include "src/xnnpack/subgraph.h"
#include <pthreadpool.h>

static enum xnn_status create_slice_operator(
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
  switch (xnn_datatype_size_bits(input_value->datatype)) {
    case 8:
      status = xnn_create_slice_nd_x8(/*flags=*/0, &opdata->operator_objects[0]);
      break;
    case 16:
      status = xnn_create_slice_nd_x16(/*flags=*/0, &opdata->operator_objects[0]);
      break;
    case 32:
      status = xnn_create_slice_nd_x32(/*flags=*/0, &opdata->operator_objects[0]);
      break;
    default:
      XNN_UNREACHABLE;
  }

  if (status == xnn_status_success) {
    const int num_dims = node->params.slice.num_dims;
    memcpy(opdata->begins, node->params.slice.begins, num_dims * sizeof(int64_t));
    memcpy(opdata->ends, node->params.slice.ends, num_dims * sizeof(int64_t));
  }

  return status;
}

static enum xnn_status reshape_slice_operator(
    struct xnn_operator_data* opdata,
    struct xnn_runtime_value* values,
    size_t num_values,
    pthreadpool_t threadpool)
{
  const uint32_t input_id = opdata->inputs[0];
  const uint32_t output_id = opdata->outputs[0];
  assert(input_id < num_values);
  assert(output_id < num_values);
  struct xnn_runtime_value* output_value = values + output_id;
  struct xnn_runtime_value* input_value = values + input_id;
  const size_t num_dims = input_value->shape.num_dims;
  const size_t num_input_elements =
      xnn_shape_multiply_all_dims(&input_value->shape);
  if (num_input_elements == SIZE_MAX) {
    xnn_log_error(
      "failed to reshape %s operator with input ID #%" PRIu32
      ": input shape overflows size_t",
      xnn_node_type_to_string(xnn_node_type_static_slice), input_id);
    return xnn_status_invalid_parameter;
  }
  enum xnn_status status = xnn_status_invalid_state;
  const size_t old_workspace_size = opdata->workspace_size;
  size_t offsets[XNN_MAX_TENSOR_DIMS], sizes[XNN_MAX_TENSOR_DIMS];
  output_value->shape.num_dims = num_dims;
  for (size_t i = 0; i < num_dims; ++i) {
    if (opdata->begins[i] < 0) {
      offsets[i] = doz(input_value->shape.dim[i],
                       (size_t) (-(uint64_t) opdata->begins[i]));
    } else {
      offsets[i] = (size_t) opdata->begins[i];
    }
    if (opdata->ends[i] <= 0) {
      sizes[i] = doz(doz(input_value->shape.dim[i],
                         (size_t) (-(uint64_t) opdata->ends[i])),
                     offsets[i]);
    } else {
      sizes[i] = doz((size_t) opdata->ends[i], offsets[i]);
    }
    offsets[i] = max(min(offsets[i], input_value->shape.dim[i]), 0);
    sizes[i] = max(min(sizes[i], doz(input_value->shape.dim[i], offsets[i])), 0);
    output_value->shape.dim[i] = sizes[i];
  }
  switch (opdata->operator_objects[0]->type) {
    case xnn_operator_type_slice_nd_x8:
      status = xnn_reshape_slice_nd_x8(
          opdata->operator_objects[0], num_dims,
          input_value->shape.dim, offsets, sizes,
          threadpool);
      break;
    case xnn_operator_type_slice_nd_x16:
      status = xnn_reshape_slice_nd_x16(
          opdata->operator_objects[0], num_dims,
          input_value->shape.dim, offsets, sizes,
          threadpool);
      break;
    case xnn_operator_type_slice_nd_x32:
      status = xnn_reshape_slice_nd_x32(
          opdata->operator_objects[0], num_dims,
          input_value->shape.dim, offsets, sizes,
          threadpool);
      break;
    default:
      XNN_UNREACHABLE;
  }
  if (status != xnn_status_success) {
    return status;
  }
  const size_t new_size = xnn_runtime_tensor_get_size(output_value);
  if (new_size == SIZE_MAX) {
    xnn_log_error(
      "failed to reshape %s operator with output ID #%" PRIu32
      ": output tensor size overflows size_t",
      xnn_node_type_to_string(xnn_node_type_static_slice), output_id);
    return xnn_status_out_of_memory;
  }
  if (new_size > output_value->size || opdata->workspace_size > old_workspace_size) {
    output_value->size = new_size;
    return xnn_status_reallocation_required;
  }
  return xnn_status_success;
}

static enum xnn_status setup_slice_operator(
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
  const void* input_data = input_value->data;
  assert(input_data != NULL);

  const struct xnn_runtime_value* output_value = values + output_id;
  void* output_data = output_value->data;
  assert(output_data != NULL);

  switch (opdata->operator_objects[0]->type) {
    case xnn_operator_type_slice_nd_x8:
      return xnn_setup_slice_nd_x8(
          opdata->operator_objects[0],
          input_data, output_data);
      break;
    case xnn_operator_type_slice_nd_x16:
      return xnn_setup_slice_nd_x16(
          opdata->operator_objects[0],
          input_data, output_data);
      break;
    case xnn_operator_type_slice_nd_x32:
      return xnn_setup_slice_nd_x32(
          opdata->operator_objects[0],
          input_data, output_data);
      break;
    default:
      XNN_UNREACHABLE;
  }
}

enum xnn_status xnn_define_static_slice_v3(xnn_subgraph_t subgraph,
                                           size_t num_dims,
                                           const int64_t* begins,
                                           const int64_t* ends,
                                           const int64_t* strides,
                                           uint32_t input_id,
                                           uint32_t output_id,
                                           uint32_t flags) {
  enum xnn_status status = xnn_subgraph_check_xnnpack_initialized(xnn_node_type_static_slice);
  if (status != xnn_status_success) {
    return status;
  }

  if (num_dims == 0) {
    xnn_log_error(
      "failed to define %s operator with 0 dimensions: "
      "the number of dimensions must be greater than 0",
      xnn_node_type_to_string(xnn_node_type_static_slice));
    return xnn_status_invalid_parameter;
  }

  if (num_dims > XNN_MAX_TENSOR_DIMS) {
    xnn_log_error(
      "failed to define %s operator with %zu dimensions: "
      "the number of dimensions must not exceed %d",
      xnn_node_type_to_string(xnn_node_type_static_slice),
      num_dims, XNN_MAX_TENSOR_DIMS);
    return xnn_status_unsupported_parameter;
  }

  if (begins == NULL || ends == NULL) {
    xnn_log_error(
      "failed to define %s operator: begins and ends cannot be NULL",
      xnn_node_type_to_string(xnn_node_type_static_slice));
    return xnn_status_invalid_parameter;
  }

  status = xnn_subgraph_check_input_node_id(xnn_node_type_static_slice, input_id, subgraph->num_values);
  if (status != xnn_status_success) {
    return status;
  }

  const struct xnn_value* input_value = &subgraph->values[input_id];
  status = xnn_subgraph_check_input_type_dense(xnn_node_type_static_slice, input_id, input_value);
  if (status != xnn_status_success) {
    return status;
  }

  if (num_dims != input_value->shape.num_dims) {
    xnn_log_error(
      "failed to define %s operator with input ID #%" PRIu32
      ": number of slice dimensions (%zu) does not match the input rank (%zu)",
      xnn_node_type_to_string(xnn_node_type_static_slice), input_id, num_dims,
      input_value->shape.num_dims);
    return xnn_status_invalid_parameter;
  }

  if (strides != NULL) {
    for (size_t i = 0; i < num_dims; i++) {
      if (strides[i] == 0) {
        xnn_log_error(
          "failed to define %s operator with input ID #%" PRIu32 ": Illegal stride value %" PRIi64 " in dimension #%zu",
          xnn_node_type_to_string(xnn_node_type_static_slice), input_id,
          strides[i], i);
        return xnn_status_invalid_parameter;
      }
    }
  }

  status = xnn_subgraph_check_output_node_id(xnn_node_type_static_slice, output_id, subgraph->num_values);
  if (status != xnn_status_success) {
    return status;
  }

  const struct xnn_value* output_value = &subgraph->values[output_id];
  status = xnn_subgraph_check_output_type_dense(xnn_node_type_static_slice, output_id, output_value);
  if (status != xnn_status_success) {
    return status;
  }

  status =
    xnn_subgraph_check_datatype_matches(xnn_node_type_static_slice, input_id, input_value, output_id, output_value);
  if (status != xnn_status_success) {
    return status;
  }

  status = xnn_subgraph_check_quantization_parameter_matches(
      xnn_node_type_static_slice, input_id, input_value, output_id, output_value);
  if (status != xnn_status_success) {
    return status;
  }

  if (!xnn_datatype_is_byte_addressable(input_value->datatype)) {
    xnn_log_error(
      "failed to define %s operator with input ID #%" PRIu32 ": unsupported Value datatype %s (%d)",
      xnn_node_type_to_string(xnn_node_type_static_slice), input_id,
      xnn_datatype_to_string(input_value->datatype), input_value->datatype);
    return xnn_status_unsupported_parameter;
  }

  if (strides != NULL) {
    for (size_t i = 0; i < num_dims; i++) {
      if (strides[i] != 1) {
        xnn_log_error(
          "failed to define %s operator with input ID #%" PRIu32 ": unsupported stride value %" PRIi64 " in dimension #%zu",
          xnn_node_type_to_string(xnn_node_type_static_slice), input_id,
          strides[i], i);
        return xnn_status_unsupported_parameter;
      }
    }
  }

  struct xnn_node* node = xnn_subgraph_new_node(subgraph);
  if (node == NULL) {
    return xnn_status_out_of_memory;
  }

  node->type = xnn_node_type_static_slice;
  node->num_inputs = 1;
  node->inputs[0] = input_id;
  node->num_outputs = 1;
  node->outputs[0] = output_id;
  node->flags = flags;
  node->params.slice.num_dims = num_dims;
  memcpy(node->params.slice.begins, begins, num_dims * sizeof(int64_t));
  memcpy(node->params.slice.ends, ends, num_dims * sizeof(int64_t));

  node->create = create_slice_operator;
  node->reshape = reshape_slice_operator;
  node->setup = setup_slice_operator;

  return xnn_status_success;
}

enum xnn_status xnn_define_static_slice(
    xnn_subgraph_t subgraph,
    size_t num_dims,
    const size_t* offsets,
    const size_t* sizes,
    uint32_t input_id,
    uint32_t output_id,
    uint32_t flags) {
  if (num_dims == 0) {
    xnn_log_error(
      "failed to define %s operator with 0 dimensions: "
      "the number of dimensions must be greater than 0",
      xnn_node_type_to_string(xnn_node_type_static_slice));
    return xnn_status_invalid_parameter;
  }
  if (num_dims > XNN_MAX_TENSOR_DIMS) {
    xnn_log_error(
      "failed to define %s operator with %zu dimensions: "
      "the number of dimensions must not exceed %d",
      xnn_node_type_to_string(xnn_node_type_static_slice),
      num_dims, XNN_MAX_TENSOR_DIMS);
    return xnn_status_unsupported_parameter;
  }
  if (offsets == NULL || sizes == NULL) {
    xnn_log_error(
      "failed to define %s operator: offsets and sizes cannot be NULL",
      xnn_node_type_to_string(xnn_node_type_static_slice));
    return xnn_status_invalid_parameter;
  }
  int64_t signed_offsets[XNN_MAX_TENSOR_DIMS];
  for (int i = 0; i < num_dims; i++) {
    if (offsets[i] > (size_t) INT64_MAX) {
      xnn_log_error(
        "failed to define %s operator: offset in dim %d overflows int64",
        xnn_node_type_to_string(xnn_node_type_static_slice), i);
      return xnn_status_invalid_parameter;
    }
    signed_offsets[i] = (int64_t) offsets[i];
  }
  return xnn_define_static_slice_v2(subgraph, num_dims, signed_offsets, sizes,
                                    input_id, output_id, flags);
}

enum xnn_status xnn_define_static_slice_v2(xnn_subgraph_t subgraph,
                                           size_t num_dims,
                                           const int64_t* offsets,
                                           const size_t* sizes,
                                           uint32_t input_id,
                                           uint32_t output_id, uint32_t flags) {
  if (num_dims == 0) {
    xnn_log_error(
      "failed to define %s operator with 0 dimensions: "
      "the number of dimensions must be greater than 0",
      xnn_node_type_to_string(xnn_node_type_static_slice));
    return xnn_status_invalid_parameter;
  }
  if (num_dims > XNN_MAX_TENSOR_DIMS) {
    xnn_log_error(
      "failed to define %s operator with %zu dimensions: "
      "the number of dimensions must not exceed %d",
      xnn_node_type_to_string(xnn_node_type_static_slice),
      num_dims, XNN_MAX_TENSOR_DIMS);
    return xnn_status_unsupported_parameter;
  }
  if (offsets == NULL || sizes == NULL) {
    xnn_log_error(
      "failed to define %s operator: offsets and sizes cannot be NULL",
      xnn_node_type_to_string(xnn_node_type_static_slice));
    return xnn_status_invalid_parameter;
  }
  int64_t ends[XNN_MAX_TENSOR_DIMS];
  for (int i = 0; i < num_dims; i++) {
    if (sizes[i] > (size_t) INT64_MAX ||
        (offsets[i] > 0 && (int64_t) sizes[i] > INT64_MAX - offsets[i])) {
      xnn_log_error(
        "failed to define %s operator: "
        "offset + size in dim %d overflows int64",
        xnn_node_type_to_string(xnn_node_type_static_slice), i);
      return xnn_status_invalid_parameter;
    }
    ends[i] = offsets[i] + (int64_t) sizes[i];
  }
  return xnn_define_static_slice_v3(
      subgraph, num_dims, offsets, ends, /*strides*/NULL,
      input_id, output_id, flags);
}
