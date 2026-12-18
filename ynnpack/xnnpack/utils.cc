// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/xnnpack/utils.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>

#include "include/xnnpack.h"
#include "ynnpack/base/type.h"
#include "ynnpack/composites/composites.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/subgraph/subgraph.h"

namespace ynn {

ynn_status define_tensor_value_like(xnn_subgraph_t subgraph, uint32_t type_id,
                                    size_t rank, uint32_t* id_out) {
  const ynn_value& type_value = subgraph->ynn->value(type_id);
  assert(*id_out == YNN_INVALID_VALUE_ID);
  ynn_status status = ynn_define_tensor(subgraph->ynn, type_value.type, rank,
                                        /*dims=*/nullptr, /*data=*/nullptr,
                                        /*flags=*/0, id_out);
  if (status != ynn_status_success) {
    return status;
  }

  uint32_t zp_id = get_zero_point_id(subgraph, type_id);
  if (zp_id != YNN_INVALID_VALUE_ID) {
    subgraph->zero_point_ids[*id_out] = zp_id;
  }
  uint32_t scale_id = get_scale_id(subgraph, type_id);
  if (scale_id != YNN_INVALID_VALUE_ID) {
    subgraph->scale_ids[*id_out] = scale_id;
  }
  return ynn_status_success;
}

ynn_status define_tensor_value_like(xnn_subgraph_t subgraph, uint32_t id,
                                    uint32_t* id_out) {
  return define_tensor_value_like(subgraph, id, rank_of_value(subgraph, id),
                                  id_out);
}

ynn_status define_scalar_value_like(xnn_subgraph_t subgraph, uint32_t id,
                                    float value_fp32, uint32_t* id_out) {
  assert(*id_out == YNN_INVALID_VALUE_ID);
  const ynn_value& id_value = subgraph->ynn->value(id);
  if (is_value_quantized(subgraph, id)) {
    // Quantized scalar: define as float and then quantize.
    uint32_t float_scalar_id =
        subgraph->ynn->get_scalar_value_id(ynn_type_fp32, value_fp32);
    ynn_status status =
        ynn_define_quantize(subgraph->ynn, float_scalar_id, id_value.type,
                            get_zero_point_id(subgraph, id),
                            get_scale_id(subgraph, id), id_out, /*flags=*/0);
    if (status != ynn_status_success) return status;
    // Register the new quantized scalar in the maps
    subgraph->zero_point_ids[*id_out] = get_zero_point_id(subgraph, id);
    subgraph->scale_ids[*id_out] = get_scale_id(subgraph, id);
    return ynn_status_success;
  } else {
    // Non-quantized scalar:
    if (id_value.type == ynn_type_int32) {
      int32_t val = static_cast<int32_t>(value_fp32);
      return ynn_define_tensor(subgraph->ynn, ynn_type_int32, 0, nullptr, &val,
                               YNN_VALUE_FLAG_COPY_DATA, id_out);
    } else {
      *id_out = subgraph->ynn->get_scalar_value_id(id_value.type, value_fp32);
      return ynn_status_success;
    }
  }
}

namespace {

bool type_promotes_to_float(ynn_type type) {
  switch (type) {
    case ynn_type_fp32:
    case ynn_type_fp16:
    case ynn_type_bf16:
      return true;
    default:
      return false;
  }
}

ynn_type product_type(ynn_type a, ynn_type b) {
  if (type_promotes_to_float(a) || type_promotes_to_float(b)) {
    return ynn_type_fp32;
  } else {
    return ynn_type_int32;
  }
}

// Computes output = output - dot(a, b), assuming that a is a broadcast of a
// scalar in the k-dims, so it is implemented as slice(a)*sum(b). The dot would
// be more general (it would handle blockwise quantization), but it's harder for
// the subgraph optimization to see that sum(b) is a constant and can be
// constant folded in that case.

ynn_status convert_to(xnn_subgraph_t subgraph, uint32_t* value_id,
                      ynn_type type) {
  if (*value_id == YNN_INVALID_VALUE_ID ||
      type_of_value(subgraph, *value_id) == type) {
    return ynn_status_success;
  }

  uint32_t converted_id = YNN_INVALID_VALUE_ID;
  ynn_status status = ynn_define_convert(subgraph->ynn, *value_id, type,
                                         &converted_id, /*flags=*/0);
  if (status == ynn_status_success) {
    *value_id = converted_id;
  }
  return status;
}

ynn_status define_xnn_dot_float(xnn_subgraph_t subgraph, size_t num_k_dims,
                                uint32_t a_id, uint32_t b_id, uint32_t bias_id,
                                uint32_t output_id) {
  // 1. Convert input types to match.

  // XNNPACK allows a mix of fp16 and fp32 inputs, and it always converts the
  // weights and bias to the same type as the input.
  ynn_type a_type = type_of_value(subgraph, a_id);
  assert(!type_is_integral(a_type));

  // TODO(dsharlet): XNNPACK also supports fp input, quantized weights, but
  // that support is questionably correct/useful, so leaving it for later.
  assert(!type_is_integral(type_of_value(subgraph, b_id)));

  ynn_status status = convert_to(subgraph, &b_id, a_type);
  if (status != ynn_status_success) return status;

  // We need biases to be fp32, so we can initialize the accumulators, which
  // are always fp32 for floating point inputs.
  if (bias_id != YNN_INVALID_VALUE_ID) {
    status = convert_to(subgraph, &bias_id, ynn_type_fp32);
    if (status != ynn_status_success) return status;
  }

  // 2. Define the dot product.

  // If `output_id` is not fp32, we need to create an accumulator as fp32 and
  // convert the result to the output type. Otherwise, we can reuse `output_id`
  // as the accumulator and avoid the conversion.
  if (type_of_value(subgraph, output_id) != ynn_type_fp32) {
    uint32_t accumulator_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_dot(subgraph->ynn, num_k_dims, a_id, b_id, bias_id,
                            &accumulator_id, /*flags=*/0);
    if (status != ynn_status_success) return status;

    status = ynn_define_unary(subgraph->ynn, ynn_unary_convert, accumulator_id,
                              &output_id, /*flags=*/0);
    if (status != ynn_status_success) return status;
  } else {
    status = ynn_define_dot(subgraph->ynn, num_k_dims, a_id, b_id, bias_id,
                            &output_id, /*flags=*/0);
    if (status != ynn_status_success) return status;
  }
  return ynn_status_success;
}

ynn_status define_convert_uint8_to_int8(xnn_subgraph_t subgraph,
                                        uint32_t* input_id) {
  assert(type_of_value(subgraph, *input_id) == ynn_type_uint8);
  ynn_status status;

  uint32_t zero_point_id = YNN_INVALID_VALUE_ID;
  if (get_zero_point_id(subgraph, *input_id) != YNN_INVALID_VALUE_ID) {
    status = ynn::define_binary_scalar_b(subgraph, ynn_binary_subtract,
                                         get_zero_point_id(subgraph, *input_id),
                                         128.0f, &zero_point_id);
    if (status != ynn_status_success) return status;
  } else {
    zero_point_id = subgraph->ynn->get_scalar_value_id<int32_t>(-128);
  }

  // Explicit requantization:
  // 1. Dequantize uint8 to float
  uint32_t float_id = YNN_INVALID_VALUE_ID;
  status = ynn_define_dequantize(
      subgraph->ynn, *input_id, get_zero_point_id(subgraph, *input_id),
      get_scale_id(subgraph, *input_id), ynn_type_fp32, &float_id, /*flags=*/0);
  if (status != ynn_status_success) return status;

  // 2. Quantize float to int8
  uint32_t input_int8_id = YNN_INVALID_VALUE_ID;
  status = ynn_define_quantize(subgraph->ynn, float_id, ynn_type_int8,
                               zero_point_id, get_scale_id(subgraph, *input_id),
                               &input_int8_id, /*flags=*/0);
  if (status != ynn_status_success) return status;

  // 3. Register the new int8 tensor in the shim's maps
  subgraph->zero_point_ids[input_int8_id] = zero_point_id;
  subgraph->scale_ids[input_int8_id] = get_scale_id(subgraph, *input_id);

  *input_id = input_int8_id;
  return ynn_status_success;
}

}  // namespace

ynn_type accumulator_for_type(ynn_type type) {
  if (type_promotes_to_float(type)) {
    return ynn_type_fp32;
  } else {
    return ynn_type_int32;
  }
}

namespace {

ynn_status define_xnn_dot_quantized(xnn_subgraph_t subgraph, size_t num_k_dims,
                                    uint32_t a_id, uint32_t b_id,
                                    uint32_t bias_id, uint32_t output_id) {
  // 1. Convert input types to match.
  if (type_is_floating_point(type_of_value(subgraph, a_id))) {
    ynn_status status = convert_to(subgraph, &a_id, ynn_type_fp32);
    if (status != ynn_status_success) return status;
  }
  if (type_of_value(subgraph, b_id) == ynn_type_uint8) {
    ynn_status status = define_convert_uint8_to_int8(subgraph, &b_id);
    if (status != ynn_status_success) return status;
  }

  // 2. Define the dot product.

  uint32_t a_zp_id = get_zero_point_id(subgraph, a_id);
  uint32_t b_zp_id = get_zero_point_id(subgraph, b_id);
  // If either zero point is floating-point (e.g., channelwise zero points), we
  // cannot initialize the integer dot-product accumulator with it without
  // losing precision. Instead, we defer adding the initialization terms until
  // after the raw integer dot product is completed and converted back to
  // floating-point.
  bool defer_init =
      (a_zp_id != YNN_INVALID_VALUE_ID &&
       type_promotes_to_float(type_of_value(subgraph, a_zp_id))) ||
      (b_zp_id != YNN_INVALID_VALUE_ID &&
       type_promotes_to_float(type_of_value(subgraph, b_zp_id)));

  ynn_type accumulator_type = accumulator_for_type(product_type(
      type_of_value(subgraph, a_id), type_of_value(subgraph, b_id)));

  uint32_t a_zp_term_id = YNN_INVALID_VALUE_ID;
  uint32_t b_zp_term_id = YNN_INVALID_VALUE_ID;
  uint32_t dot_scale_id = YNN_INVALID_VALUE_ID;
  ynn_status status = ynn::define_dot_quantization(
      subgraph->ynn, num_k_dims, a_id, a_zp_id, get_scale_id(subgraph, a_id),
      b_id, b_zp_id, get_scale_id(subgraph, b_id), a_zp_term_id, b_zp_term_id,
      dot_scale_id);
  if (status != ynn_status_success) return status;

  // Fold a matching-type zero-point term into `dot`'s C input when possible:
  // `a_zp * sum(b)` or `b_zp * sum(a)` if `a_zp` is absent.
  uint32_t dot_init_id = YNN_INVALID_VALUE_ID;
  if (a_zp_term_id != YNN_INVALID_VALUE_ID &&
      type_of_value(subgraph, a_zp_term_id) == accumulator_type) {
    status = ynn_define_unary(subgraph->ynn, ynn_unary_negate, a_zp_term_id,
                              &dot_init_id, 0);
    if (status != ynn_status_success) return status;
    a_zp_term_id = YNN_INVALID_VALUE_ID;
  } else if (a_zp_term_id == YNN_INVALID_VALUE_ID &&
             b_zp_term_id != YNN_INVALID_VALUE_ID &&
             type_of_value(subgraph, b_zp_term_id) == accumulator_type) {
    status = ynn_define_unary(subgraph->ynn, ynn_unary_negate, b_zp_term_id,
                              &dot_init_id, 0);
    if (status != ynn_status_success) return status;
    b_zp_term_id = YNN_INVALID_VALUE_ID;
  }

  bool has_post_dot_zp = (a_zp_term_id != YNN_INVALID_VALUE_ID) ||
                         (b_zp_term_id != YNN_INVALID_VALUE_ID);
  // We can reuse the `output_id` as the accumulator to the dot if there is no
  // bias, scale, or post-dot zero-point adjustment and the output type matches.
  bool allow_reuse = bias_id == YNN_INVALID_VALUE_ID && !defer_init &&
                     dot_scale_id == YNN_INVALID_VALUE_ID &&
                     !has_post_dot_zp &&
                     type_of_value(subgraph, output_id) == accumulator_type;

  uint32_t accumulator_id = allow_reuse ? output_id : YNN_INVALID_VALUE_ID;
  if (!allow_reuse) {
    status = ynn_define_tensor(subgraph->ynn, accumulator_type, /*rank=*/0,
                               /*dims=*/nullptr, /*data=*/nullptr,
                               /*flags=*/0, &accumulator_id);
    if (status != ynn_status_success) return status;
    subgraph->scale_ids[accumulator_id] = dot_scale_id;
  }

  status = ynn_define_dot(subgraph->ynn, num_k_dims, a_id, b_id, dot_init_id,
                          &accumulator_id, /*flags=*/0);
  if (status != ynn_status_success) return status;

  for (uint32_t term_id : {a_zp_term_id, b_zp_term_id}) {
    if (term_id != YNN_INVALID_VALUE_ID) {
      uint32_t adjusted_id = YNN_INVALID_VALUE_ID;
      status = define_binary_with_broadcasting(
          subgraph, ynn_binary_subtract, accumulator_id, term_id, &adjusted_id,
          /*flags=*/0);
      if (status != ynn_status_success) return status;
      subgraph->scale_ids[adjusted_id] = get_scale_id(subgraph, accumulator_id);
      accumulator_id = adjusted_id;
    }
  }

  // 3. Handle the bias and floating-point scaling, if present.
  if (bias_id != YNN_INVALID_VALUE_ID || defer_init ||
      (!type_is_integral(accumulator_type) &&
       dot_scale_id != YNN_INVALID_VALUE_ID)) {
    // XNNPACK semantics: output = scale * (dot_result) + bias.
    // We perform this in fp32 to support arbitrary bias scales and fusing.

    uint32_t dot_result_as_float_id = accumulator_id;

    // If the accumulator is integral (quantized), we must convert it to float.
    // This conversion implicitly applies the scale_id attached to
    // accumulator_id.
    if (type_is_integral(type_of_value(subgraph, accumulator_id))) {
      uint32_t float_val_id = YNN_INVALID_VALUE_ID;
      status =
          ynn_define_dequantize(subgraph->ynn, accumulator_id,
                                get_zero_point_id(subgraph, accumulator_id),
                                get_scale_id(subgraph, accumulator_id),
                                ynn_type_fp32, &float_val_id, /*flags=*/0);
      if (status != ynn_status_success) return status;

      dot_result_as_float_id = float_val_id;
    } else if (get_scale_id(subgraph, accumulator_id) != YNN_INVALID_VALUE_ID) {
      uint32_t float_val_id =
          (bias_id == YNN_INVALID_VALUE_ID &&
           type_of_value(subgraph, output_id) == ynn_type_fp32)
              ? output_id
              : YNN_INVALID_VALUE_ID;
      status = define_binary_with_broadcasting(
          subgraph, ynn_binary_multiply, accumulator_id,
          get_scale_id(subgraph, accumulator_id), &float_val_id, /*flags=*/0);
      if (status != ynn_status_success) return status;

      dot_result_as_float_id = float_val_id;
    }

    if (bias_id != YNN_INVALID_VALUE_ID) {
      // Ensure bias is also fp32 for the addition.
      if (type_is_integral(type_of_value(subgraph, bias_id)) &&
          (get_scale_id(subgraph, bias_id) != YNN_INVALID_VALUE_ID ||
           get_zero_point_id(subgraph, bias_id) != YNN_INVALID_VALUE_ID)) {
        uint32_t dequantized_bias_id = YNN_INVALID_VALUE_ID;
        status = ynn_define_dequantize(
            subgraph->ynn, bias_id, get_zero_point_id(subgraph, bias_id),
            get_scale_id(subgraph, bias_id), ynn_type_fp32,
            &dequantized_bias_id, /*flags=*/0);
        if (status != ynn_status_success) return status;
        bias_id = dequantized_bias_id;
      } else {
        status = convert_to(subgraph, &bias_id, ynn_type_fp32);
        if (status != ynn_status_success) return status;
      }

      // If the output is fp32, we can compute the add directly into the output.
      // Otherwise, compute into an intermediate, and convert after.
      uint32_t output_unconverted_id =
          type_of_value(subgraph, output_id) == ynn_type_fp32
              ? output_id
              : YNN_INVALID_VALUE_ID;
      status = define_binary_with_broadcasting(
          subgraph, ynn_binary_add, dot_result_as_float_id, bias_id,
          &output_unconverted_id, /*flags=*/0);
      if (status != ynn_status_success) return status;

      if (output_unconverted_id != output_id) {
        status = ynn_define_quantize(subgraph->ynn, output_unconverted_id,
                                     type_of_value(subgraph, output_id),
                                     get_zero_point_id(subgraph, output_id),
                                     get_scale_id(subgraph, output_id),
                                     &output_id, /*flags=*/0);
        if (status != ynn_status_success) return status;
      }
    } else if (dot_result_as_float_id != output_id) {
      status = ynn_define_quantize(subgraph->ynn, dot_result_as_float_id,
                                   type_of_value(subgraph, output_id),
                                   get_zero_point_id(subgraph, output_id),
                                   get_scale_id(subgraph, output_id),
                                   &output_id, /*flags=*/0);
      if (status != ynn_status_success) return status;
    }
  } else if (accumulator_id != output_id) {
    uint32_t float_val_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_dequantize(subgraph->ynn, accumulator_id,
                                   get_zero_point_id(subgraph, accumulator_id),
                                   get_scale_id(subgraph, accumulator_id),
                                   ynn_type_fp32, &float_val_id, /*flags=*/0);
    if (status != ynn_status_success) return status;

    status = ynn_define_quantize(
        subgraph->ynn, float_val_id, type_of_value(subgraph, output_id),
        get_zero_point_id(subgraph, output_id),
        get_scale_id(subgraph, output_id), &output_id, /*flags=*/0);
    if (status != ynn_status_success) return status;
  }

  return ynn_status_success;
}

ynn_status define_xnn_dot_blockwise(xnn_subgraph_t subgraph, size_t num_k_dims,
                                    uint32_t a_id, uint32_t b_id,
                                    uint32_t bias_id, uint32_t output_id,
                                    size_t block_size) {
  uint32_t a_zp_id = get_zero_point_id(subgraph, a_id);
  uint32_t a_scale_id = get_scale_id(subgraph, a_id);
  uint32_t b_zp_id = get_zero_point_id(subgraph, b_id);
  uint32_t b_scale_id = get_scale_id(subgraph, b_id);

  if (bias_id != YNN_INVALID_VALUE_ID) {
    if (type_is_integral(type_of_value(subgraph, bias_id)) &&
        get_scale_id(subgraph, bias_id) != YNN_INVALID_VALUE_ID) {
      uint32_t dequant_bias_id = YNN_INVALID_VALUE_ID;
      ynn_status status = ynn_define_dequantize(
          subgraph->ynn, bias_id, get_zero_point_id(subgraph, bias_id),
          get_scale_id(subgraph, bias_id), ynn_type_fp32, &dequant_bias_id, 0);
      if (status != ynn_status_success) return status;
      bias_id = dequant_bias_id;
    }
  }

  uint32_t dot_output_id = YNN_INVALID_VALUE_ID;
  ynn_status status = ynn::define_blockwise_dot(
      subgraph->ynn, a_id, a_zp_id, a_scale_id, b_id, b_zp_id, b_scale_id,
      block_size, bias_id, ynn_type_fp32, dot_output_id, /*flags=*/0);
  if (status != ynn_status_success) return status;

  if (output_id != YNN_INVALID_VALUE_ID && dot_output_id != output_id) {
    if (type_is_integral(type_of_value(subgraph, output_id))) {
      status = ynn_define_quantize(
          subgraph->ynn, dot_output_id, type_of_value(subgraph, output_id),
          get_zero_point_id(subgraph, output_id),
          get_scale_id(subgraph, output_id), &output_id, /*flags=*/0);
    } else {
      status = ynn_define_convert(subgraph->ynn, dot_output_id,
                                  type_of_value(subgraph, output_id),
                                  &output_id, /*flags=*/0);
    }
    if (status != ynn_status_success) return status;
  }
  return ynn_status_success;
}

}  // namespace

ynn_status define_xnn_dot(xnn_subgraph_t subgraph, size_t num_k_dims,
                          uint32_t a_id, uint32_t b_id, uint32_t bias_id,
                          uint32_t output_id) {
  size_t block_size = get_block_size(subgraph, b_id);
  if (block_size > 0) {
    return define_xnn_dot_blockwise(subgraph, num_k_dims, a_id, b_id, bias_id,
                                    output_id, block_size);
  }
  if (type_is_integral(type_of_value(subgraph, a_id)) ||
      (type_is_floating_point(type_of_value(subgraph, a_id)) &&
       type_of_value(subgraph, b_id) == ynn_type_int8)) {
    return define_xnn_dot_quantized(subgraph, num_k_dims, a_id, b_id, bias_id,
                                    output_id);
  } else {
    return define_xnn_dot_float(subgraph, num_k_dims, a_id, b_id, bias_id,
                                output_id);
  }
}

ynn_status define_binary_scalar_a(xnn_subgraph_t subgraph,
                                  ynn_binary_operator op, float scalar_a,
                                  uint32_t input_b_id, uint32_t* output_id) {
  uint32_t scalar_a_id = YNN_INVALID_VALUE_ID;
  ynn_status status = ynn::define_scalar_value_like(subgraph, input_b_id,
                                                    scalar_a, &scalar_a_id);
  if (status != ynn_status_success) {
    return status;
  }

  return ynn_define_binary(subgraph->ynn, op, scalar_a_id, input_b_id,
                           output_id,
                           /*flags=*/0);
}

ynn_status define_binary_scalar_b(xnn_subgraph_t subgraph,
                                  ynn_binary_operator op, uint32_t input_a_id,
                                  float scalar_b, uint32_t* output_id) {
  uint32_t scalar_b_id = YNN_INVALID_VALUE_ID;
  ynn_status status = ynn::define_scalar_value_like(subgraph, input_a_id,
                                                    scalar_b, &scalar_b_id);
  if (status != ynn_status_success) {
    return status;
  }

  return ynn_define_binary(subgraph->ynn, op, input_a_id, scalar_b_id,
                           output_id,
                           /*flags=*/0);
}

ynn_status implement_xnn_broadcasting(xnn_subgraph_t subgraph,
                                      uint32_t* input_a_id,
                                      uint32_t* input_b_id, uint32_t flags,
                                      size_t exclude_a, size_t exclude_b) {
  if (flags & XNN_FLAG_NO_BROADCAST) {
    // XNNPACK promises that no broadcasting is required in this case.
    return ynn_status_success;
  }
  const size_t rank_a = rank_of_value(subgraph, *input_a_id);
  const size_t rank_b = rank_of_value(subgraph, *input_b_id);

  ynn_status status;

  std::array<int32_t, YNN_MAX_TENSOR_RANK> all_axes;
  std::iota(all_axes.begin(), all_axes.end(), 0);

  uint32_t input_a_broadcasted_id = *input_a_id;
  if (rank_a > exclude_a) {
    input_a_broadcasted_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_broadcast_like(
        subgraph->ynn, /*num_axes=*/rank_a - exclude_a,
        /*axes=*/all_axes.data(), *input_a_id, *input_b_id,
        &input_a_broadcasted_id, /*flags=*/0);
    if (status != ynn_status_success) {
      return status;
    }
    if (input_a_broadcasted_id != *input_a_id) {
      copy_quantization(subgraph, *input_a_id, input_a_broadcasted_id);
    }
  }

  uint32_t input_b_broadcasted_id = *input_b_id;
  if (rank_b > exclude_b) {
    input_b_broadcasted_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_broadcast_like(
        subgraph->ynn, /*num_axes=*/rank_b - exclude_b,
        /*axes=*/all_axes.data(), *input_b_id, *input_a_id,
        &input_b_broadcasted_id, /*flags=*/0);
    if (status != ynn_status_success) {
      return status;
    }
    if (input_b_broadcasted_id != *input_b_id) {
      copy_quantization(subgraph, *input_b_id, input_b_broadcasted_id);
    }
  }

  *input_a_id = input_a_broadcasted_id;
  *input_b_id = input_b_broadcasted_id;

  return ynn_status_success;
}

ynn_status define_binary_with_broadcasting(
    xnn_subgraph_t subgraph, ynn_binary_operator op, uint32_t input_a_id,
    uint32_t input_b_id, uint32_t* output_id, uint32_t /*flags*/) {
  ynn_status status =
      implement_xnn_broadcasting(subgraph, &input_a_id, &input_b_id);
  if (status != ynn_status_success) {
    return status;
  }
  return ynn_define_binary(subgraph->ynn, op, input_a_id, input_b_id, output_id,
                           /*flags=*/0);
}

ynn_status define_clamp(xnn_subgraph_t subgraph, float min, float max,
                        uint32_t input_id, uint32_t* output_id) {
  ynn_status status;

  const bool is_quantized = is_value_quantized(subgraph, input_id);

  uint32_t input_float_id = input_id;
  if (is_quantized) {
    input_float_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_dequantize(
        subgraph->ynn, input_id, get_zero_point_id(subgraph, input_id),
        get_scale_id(subgraph, input_id), ynn_type_fp32, &input_float_id,
        /*flags=*/0);
    if (status != ynn_status_success) return status;
  }

  ynn_type type = subgraph->ynn->value(input_float_id).type;

  uint32_t min_id = YNN_INVALID_VALUE_ID;
  uint32_t max_id = YNN_INVALID_VALUE_ID;

  if (type == ynn_type_int32) {
    int32_t min_val = static_cast<int32_t>(min);
    status = ynn_define_tensor(subgraph->ynn, ynn_type_int32, 0, nullptr,
                               &min_val, YNN_VALUE_FLAG_COPY_DATA, &min_id);
    if (status != ynn_status_success) return status;

    int32_t max_val = static_cast<int32_t>(max);
    status = ynn_define_tensor(subgraph->ynn, ynn_type_int32, 0, nullptr,
                               &max_val, YNN_VALUE_FLAG_COPY_DATA, &max_id);
    if (status != ynn_status_success) return status;
  } else {
    min_id = subgraph->ynn->get_scalar_value_id(ynn_type_fp32, min);
    max_id = subgraph->ynn->get_scalar_value_id(ynn_type_fp32, max);
  }

  // Do max/min.
  uint32_t maxed_float_id = YNN_INVALID_VALUE_ID;
  status = ynn_define_binary(subgraph->ynn, ynn_binary_max, input_float_id,
                             min_id, &maxed_float_id, /*flags=*/0);
  if (status != ynn_status_success) return status;

  uint32_t clamped_float_id = *output_id;
  if (is_quantized) {
    clamped_float_id = YNN_INVALID_VALUE_ID;
  }
  status = ynn_define_binary(subgraph->ynn, ynn_binary_min, maxed_float_id,
                             max_id, &clamped_float_id, /*flags=*/0);
  if (status != ynn_status_success) return status;

  if (is_quantized) {
    // Quantize back to output.
    status = ynn_define_quantize(
        subgraph->ynn, clamped_float_id, type_of_value(subgraph, *output_id),
        get_zero_point_id(subgraph, *output_id),
        get_scale_id(subgraph, *output_id), output_id, /*flags=*/0);
    if (status != ynn_status_success) return status;
  } else {
    *output_id = clamped_float_id;
  }

  return ynn_status_success;
}

ynn_status implement_clamp(xnn_subgraph_t subgraph, float min, float max,
                           uint32_t output_id) {
  if (min == -INFINITY && max == INFINITY) {
    return ynn_status_success;
  }

  uint32_t clamped_id = YNN_INVALID_VALUE_ID;
  ynn_status status =
      define_tensor_value_like(subgraph, output_id, &clamped_id);
  if (status != ynn_status_success) {
    return status;
  }
  status = define_clamp(subgraph, min, max, output_id, &clamped_id);
  if (status != ynn_status_success) {
    return status;
  }

  // Now we need to swap the output_id and clamped_id values in the graph. This
  // is a bit of a hack: we want subsequent uses of output_id to use the clamped
  // value, but those don't exist yet, so we can't do something like
  // `replace_uses_of_with`.
  for (ynn_node& node : subgraph->ynn->nodes) {
    for (uint32_t& i : node.inputs) {
      if (i == output_id) {
        i = clamped_id;
      } else if (i == clamped_id) {
        i = output_id;
      }
    }
    for (uint32_t& i : node.outputs) {
      if (i == output_id) {
        i = clamped_id;
      } else if (i == clamped_id) {
        i = output_id;
      }
    }
  }
  return ynn_status_success;
}

namespace {

bool compute_same_padding(uint32_t kernel_size, uint32_t stride,
                          uint32_t dilation, uint32_t& padding_min,
                          uint32_t& padding_max) {
  assert(kernel_size > 0);
  assert(dilation > 0);
  assert(stride > 0);
  int dilated_kernel_size = (kernel_size - 1) * dilation + 1;

  // int output_extent = ceil_div(input_extent, stride);
  // int unpadded_extent = (output_extent - 1) * stride + dilated_kernel_size;
  // padding_min = max(unpadded_extent - input_extent, 0) / 2;

  if (stride != 1) {
    return false;
  }

  padding_min = (dilated_kernel_size - 1) / 2;
  padding_max = dilated_kernel_size - 1 - padding_min;
  return true;
}

}  // namespace

ynn_status define_xnn_stencil(
    xnn_subgraph_t subgraph, uint32_t input_padding_top,
    uint32_t input_padding_right, uint32_t input_padding_bottom,
    uint32_t input_padding_left, float padding_value, uint32_t pooling_height,
    uint32_t pooling_width, uint32_t stride_height, uint32_t stride_width,
    uint32_t dilation_height, uint32_t dilation_width, uint32_t input_id,
    uint32_t* stencil_id, uint32_t flags) {
  uint32_t original_input_id = input_id;
  bool same_padding = false;
  if (flags & XNN_FLAG_TENSORFLOW_SAME_PADDING) {
    if (compute_same_padding(pooling_width, stride_width, dilation_width,
                             input_padding_left, input_padding_right) &&
        compute_same_padding(pooling_height, stride_height, dilation_height,
                             input_padding_top, input_padding_bottom)) {
    } else {
      input_padding_left = 0;
      input_padding_right = 0;
      input_padding_top = 0;
      input_padding_bottom = 0;
      same_padding = true;
    }
  }

  int32_t input_rank = rank_of_value(subgraph, input_id);
  uint32_t padding_id = YNN_INVALID_VALUE_ID;
  if (input_padding_top || input_padding_right || input_padding_bottom ||
      input_padding_left || same_padding) {
    // The padding should just be the zero point of the input, converted to the
    // same type as the input.
    ynn_status status = define_scalar_value_like(subgraph, input_id,
                                                 padding_value, &padding_id);
    if (status != ynn_status_success) {
      return status;
    }
    if (get_zero_point_id(subgraph, input_id) != YNN_INVALID_VALUE_ID) {
      // Assume this is a dynamically quantized convolution, and broadcast
      // the non-batch dimensions.
      uint32_t padding_broadcast_id = YNN_INVALID_VALUE_ID;
      const int32_t nonbatch_axes[YNN_MAX_TENSOR_RANK] = {-1, -2, -3, -4,
                                                          -5, -6, -7, -8};
      status = ynn_define_broadcast(subgraph->ynn, /*num_axes=*/input_rank - 1,
                                    nonbatch_axes, padding_id,
                                    &padding_broadcast_id, /*flags=*/0);

      if (status != ynn_status_success) {
        return status;
      }

      padding_id = padding_broadcast_id;
    }

    if (!same_padding) {
      uint32_t padded_id = YNN_INVALID_VALUE_ID;
      const int32_t padding_axes[2] = {1, 2};
      const int64_t pre_paddings[2] = {input_padding_top, input_padding_left};
      const int64_t post_paddings[2] = {input_padding_bottom,
                                        input_padding_right};
      ynn_status status = ynn_define_static_pad(
          subgraph->ynn, /*num_axes=*/2, padding_axes, pre_paddings,
          post_paddings, input_id, padding_id, &padded_id, /*flags=*/0);
      if (status != ynn_status_success) {
        return status;
      }
      input_id = padded_id;
      padding_id = YNN_INVALID_VALUE_ID;
    }
  }

  // (n, y, x, c) -> (n, y, x, dy, dx, c)
  const int32_t stencil_axes[] = {1, 2};
  const int32_t new_axes[] = {-3, -2};
  const size_t stencil_dims[] = {pooling_height, pooling_width};
  const size_t stencil_strides[] = {stride_height, stride_width};
  const size_t stencil_dilations[] = {dilation_height, dilation_width};

  ynn_status status = ynn_define_stencil_copy(
      subgraph->ynn, /*num_stencils=*/2, stencil_axes, new_axes, stencil_dims,
      stencil_strides, stencil_dilations, input_id, padding_id, stencil_id,
      /*flags=*/0);
  if (status == ynn_status_success) {
    copy_quantization(subgraph, original_input_id, *stencil_id);
  }
  return status;
}

ynn_type type_of_value(xnn_subgraph_t subgraph, uint32_t id) {
  return subgraph->ynn->value(id).type;
}

size_t rank_of_value(xnn_subgraph_t subgraph, uint32_t id) {
  return subgraph->ynn->value(id).rank();
}

bool is_value_quantized(xnn_subgraph_t subgraph, uint32_t id) {
  return subgraph->scale_ids.count(id) > 0 ||
         subgraph->zero_point_ids.count(id) > 0;
}

uint32_t get_zero_point_id(xnn_subgraph_t subgraph, uint32_t id) {
  auto it = subgraph->zero_point_ids.find(id);
  if (it != subgraph->zero_point_ids.end()) {
    return it->second;
  }
  return YNN_INVALID_VALUE_ID;
}

uint32_t get_scale_id(xnn_subgraph_t subgraph, uint32_t id) {
  auto it = subgraph->scale_ids.find(id);
  if (it != subgraph->scale_ids.end()) {
    return it->second;
  }
  return YNN_INVALID_VALUE_ID;
}

size_t get_block_size(xnn_subgraph_t subgraph, uint32_t id) {
  auto it = subgraph->block_sizes.find(id);
  if (it != subgraph->block_sizes.end()) {
    return it->second;
  }
  return 0;
}

void copy_quantization(xnn_subgraph_t subgraph, uint32_t from_id,
                       uint32_t to_id) {
  if (subgraph->zero_point_ids.count(from_id)) {
    subgraph->zero_point_ids[to_id] = subgraph->zero_point_ids[from_id];
  }
  if (subgraph->scale_ids.count(from_id)) {
    subgraph->scale_ids[to_id] = subgraph->scale_ids[from_id];
  }
  if (subgraph->block_sizes.count(from_id)) {
    subgraph->block_sizes[to_id] = subgraph->block_sizes[from_id];
  }
}

xnn_status xnn_status_from_ynn(ynn_status status) {
  switch (status) {
    case ynn_status_success:
      return xnn_status_success;
    case ynn_status_error:
      return xnn_status_invalid_state;
    case ynn_status_invalid_parameter:
      return xnn_status_invalid_parameter;
    case ynn_status_unsupported_parameter:
      return xnn_status_unsupported_parameter;
    case ynn_status_deprecated:
      return xnn_status_deprecated;
    default:
      return xnn_status_unsupported_parameter;
  }
}

ynn_binary_operator binary_operator_from_xnn(xnn_binary_operator op) {
  switch (op) {
    case xnn_binary_add:
      return ynn_binary_add;
    case xnn_binary_subtract:
      return ynn_binary_subtract;
    case xnn_binary_multiply:
      return ynn_binary_multiply;
    case xnn_binary_divide:
      return ynn_binary_divide;
    case xnn_binary_maximum:
      return ynn_binary_max;
    case xnn_binary_minimum:
      return ynn_binary_min;
    case xnn_binary_copysign:
      return ynn_binary_copysign;
    case xnn_binary_squared_difference:
      return ynn_binary_squared_difference;
    case xnn_binary_prelu:
      return ynn_binary_leaky_relu;
    case xnn_binary_pow:
      return ynn_binary_pow;
    case xnn_binary_invalid:
    case xnn_binary_modulus:
    case xnn_binary_atan2:
    case xnn_binary_bitwise_and:
    case xnn_binary_bitwise_or:
    case xnn_binary_bitwise_xor:
    case xnn_binary_shift_left:
    case xnn_binary_shift_right_logical:
    case xnn_binary_shift_right_arithmetic:
      break;
  }
  return ynn_binary_invalid;
}

ynn_unary_operator unary_operator_from_xnn(xnn_unary_operator op) {
  switch (op) {
    case xnn_unary_abs:
      return ynn_unary_abs;
    case xnn_unary_floor:
      return ynn_unary_floor;
    case xnn_unary_ceiling:
      return ynn_unary_ceil;
    case xnn_unary_bankers_rounding:
      return ynn_unary_round;
    case xnn_unary_negate:
      return ynn_unary_negate;
    case xnn_unary_square:
      return ynn_unary_square;
    case xnn_unary_square_root:
      return ynn_unary_sqrt;
    case xnn_unary_cube_root:
      return ynn_unary_cbrt;
    case xnn_unary_reciprocal_square_root:
      return ynn_unary_rsqrt;
    case xnn_unary_log:
      return ynn_unary_log;
    case xnn_unary_exp:
      return ynn_unary_exp;
    case xnn_unary_tanh:
      return ynn_unary_tanh;
    case xnn_unary_convert:
      return ynn_unary_convert;
    case xnn_unary_sign:
      return ynn_unary_sign;
    case xnn_unary_cosine:
      return ynn_unary_cos;
    case xnn_unary_sigmoid:
      return ynn_unary_sigmoid;
    case xnn_unary_sine:
      return ynn_unary_sin;
    case xnn_unary_invalid:
    case xnn_unary_approxgelu:
    case xnn_unary_clamp:
    case xnn_unary_elu:
    case xnn_unary_gelu:
    case xnn_unary_hardswish:
    case xnn_unary_leaky_relu:
    case xnn_unary_bitwise_not:
    case xnn_unary_count_leading_zeros:
    case xnn_unary_popcount:
      break;
  }
  return ynn_unary_invalid;
}

ynn_reduce_operator reduce_operator_from_xnn(xnn_reduce_operator op) {
  switch (op) {
    case xnn_reduce_sum:
      return ynn_reduce_sum;
    case xnn_reduce_sum_squared:
      return ynn_reduce_sum_squared;
    case xnn_reduce_max:
      return ynn_reduce_max;
    case xnn_reduce_min:
      return ynn_reduce_min;
    case xnn_reduce_mean:
    case xnn_reduce_mean_squared:
    case xnn_reduce_invalid:
      break;
  }
  return ynn_reduce_invalid;
}

ynn_type type_from_xnn(xnn_datatype type) {
  switch (type) {
    case xnn_datatype_fp32:
      return ynn_type_fp32;
    case xnn_datatype_fp16:
      return ynn_type_fp16;
    case xnn_datatype_qint8:
      return ynn_type_int8;
    case xnn_datatype_quint8:
      return ynn_type_uint8;
    case xnn_datatype_qint32:
      return ynn_type_int32;
    case xnn_datatype_qcint8:
      return ynn_type_int8;
    case xnn_datatype_qcint32:
      return ynn_type_int32;
    case xnn_datatype_qint4:
    case xnn_datatype_qcint4:
      return ynn_type_int4;
    case xnn_datatype_qint2:
    case xnn_datatype_qcint2:
      return ynn_type_int2;
    case xnn_datatype_qdint8:
      return ynn_type_int8;
    case xnn_datatype_int32:
      return ynn_type_int32;
    case xnn_datatype_qbint4:
      return ynn_type_int4;
    case xnn_datatype_bf16:
      return ynn_type_bf16;
    case xnn_datatype_qduint8:
      return ynn_type_uint8;
    case xnn_datatype_qpint8:
    case xnn_datatype_pfp32:
    case xnn_datatype_pfp16:
    case xnn_datatype_pqint8:
    case xnn_datatype_invalid:
      break;
  }
  return ynn_type_invalid;
}

xnn_datatype xnn_datatype_from_ynn(ynn_type type) {
  // YNNPACK quantization schemes are not part of the datatype, so we just need
  // to guess.
  switch (type) {
    case ynn_type_fp32:
      return xnn_datatype_fp32;
    case ynn_type_fp16:
      return xnn_datatype_fp16;
    case ynn_type_int8:
      return xnn_datatype_qint8;
    case ynn_type_uint8:
      return xnn_datatype_quint8;
    case ynn_type_int32:
      return xnn_datatype_qint32;
    case ynn_type_int4:
    case ynn_type_uint4:
      return xnn_datatype_qcint4;
    case ynn_type_int2:
    case ynn_type_uint2:
      return xnn_datatype_qcint2;
    case ynn_type_bf16:
      return xnn_datatype_bf16;
    case ynn_type_fp64:
    case ynn_type_fp8_e5m2:
    case ynn_type_fp8_e4m3:
    case ynn_type_invalid:
      break;
  }
  return xnn_datatype_invalid;
}

}  // namespace ynn
