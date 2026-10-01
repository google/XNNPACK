// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/operator-utils.h"
#include "src/xnnpack/reference-utils.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/subgraph-tester.h"

using ::testing::Combine;
using ::testing::ValuesIn;

namespace xnnpack {

// Generate random inputs that when used as inputs to a binary elementwise
// operation, the result is `output_shape`, where the inputs have rank `a_rank`
// and `b_rank`.
template <typename Rng>
std::pair<std::vector<size_t>, std::vector<size_t>> random_broadcasted_inputs(
    Rng& rng, std::vector<size_t> output_shape, size_t a_rank, size_t b_rank) {
  // The logic here is simpler if the innermost dimension is first.
  std::reverse(output_shape.begin(), output_shape.end());
  std::vector<size_t> a_shape = output_shape;
  std::vector<size_t> b_shape = output_shape;
  std::bernoulli_distribution broadcast_dist(0.25);
  for (size_t i = 0; i < output_shape.size(); i++) {
    // We only want to broadcast one of the two inputs in this dimension,
    // including broadcasting due to smaller rank.
    if (broadcast_dist(rng) && i < b_rank) {
      a_shape[i] = 1;
    } else if (broadcast_dist(rng) && i < a_rank) {
      b_shape[i] = 1;
    }
  }
  a_shape.resize(a_rank);
  b_shape.resize(b_rank);
  std::reverse(a_shape.begin(), a_shape.end());
  std::reverse(b_shape.begin(), b_shape.end());
  return {a_shape, b_shape};
}

float compute_float(xnn_binary_operator op, float a, float b) {
  switch (op) {
    case xnn_binary_add:
      return a + b;
    case xnn_binary_copysign:
      return std::copysign(a, b);
    case xnn_binary_divide:
      return a / b;
    case xnn_binary_maximum:
      return std::max(a, b);
    case xnn_binary_minimum:
      return std::min(a, b);
    case xnn_binary_multiply:
      return a * b;
    case xnn_binary_subtract:
      return a - b;
    case xnn_binary_squared_difference:
      return (a - b) * (a - b);
    case xnn_binary_prelu:
      return a < 0 ? a * b : a;
    case xnn_binary_modulus:
      return std::fmod(a, b);
    case xnn_binary_atan2:
      return std::atan2(a, b);
    case xnn_binary_pow:
      return std::pow(a, b);
    case xnn_binary_bitwise_and:
    case xnn_binary_bitwise_or:
    case xnn_binary_bitwise_xor:
    case xnn_binary_shift_left:
    case xnn_binary_shift_right_logical:
    case xnn_binary_shift_right_arithmetic:
    case xnn_binary_invalid:
      break;
  }
  XNN_UNREACHABLE;
  return 0.0;
}

int32_t compute_integral(xnn_binary_operator op, int32_t a, int32_t b) {
  switch (op) {
    case xnn_binary_add:
      return widen(a) + widen(b);
    case xnn_binary_copysign:
      return std::copysign(a, b);
    case xnn_binary_divide:
      return euclidean_div(a, b);
    case xnn_binary_maximum:
      return std::max(a, b);
    case xnn_binary_minimum:
      return std::min(a, b);
    case xnn_binary_multiply:
      return widen(a) * widen(b);
    case xnn_binary_subtract:
      return widen(a) - widen(b);
    case xnn_binary_modulus:
      return euclidean_mod(a, b);
    case xnn_binary_pow:
      return integer_pow(a, b);
    case xnn_binary_bitwise_and:
      return a & b;
    case xnn_binary_bitwise_or:
      return a | b;
    case xnn_binary_bitwise_xor:
      return a ^ b;
    case xnn_binary_shift_left:
      return static_cast<int32_t>(
          static_cast<uint32_t>(a) << (b & 31));
    case xnn_binary_shift_right_logical:
      return static_cast<uint32_t>(a) >> (b & 31);
    case xnn_binary_shift_right_arithmetic:
      return a >> (b & 31);
    case xnn_binary_squared_difference:
    case xnn_binary_atan2:
    case xnn_binary_prelu:
    case xnn_binary_invalid:
      break;
  }
  XNN_UNREACHABLE;
  return 0;
}

float compute_tolerance(xnn_datatype datatype, float output_ref) {
  return (std::abs(output_ref) + 1.0f) * 3.0f * epsilon(datatype);
}

struct Param {
  using TupleT = std::tuple<xnn_datatype, xnn_binary_operator, int>;
  explicit Param(TupleT p)
      : datatype(std::get<0>(p)), op(std::get<1>(p)), rank(std::get<2>(p)) {}

  std::string Name() const {
    std::stringstream sstr;
    sstr << xnn_datatype_to_string(datatype) << "_"
         << xnn_binary_operator_to_string(op) << "_rank" << rank;
    return sstr.str();
  }

  xnn_datatype datatype;
  xnn_binary_operator op;
  size_t rank;
};

template <typename T>
void TestImpl(const Param& p) {
  ReplicableRandomDevice rng;

  // We want the total number of elements to be reasonable, so choose max_dim
  // such that a random shape of rank `p.rank` produces this max size.
  constexpr size_t max_size = 1024;
  const size_t max_dim = static_cast<size_t>(std::ceil(
      std::pow(static_cast<double>(max_size),
               1.0 / static_cast<double>(std::max<size_t>(1, p.rank)))));
  for (size_t input_rank = 0; input_rank <= p.rank; input_rank++) {
    for (std::pair<size_t, size_t> input_ranks :
         {std::make_pair(input_rank, p.rank),
          std::make_pair(p.rank, input_rank)}) {
      xnn_quantization_params a_quantization =
          random_quantization(p.datatype, rng);
      xnn_quantization_params b_quantization =
          random_quantization(p.datatype, rng);
      xnn_quantization_params output_quantization =
          random_quantization(p.datatype, rng);

      DatatypeGenerator<T> output_gen(output_quantization);
      xnn_binary_params params = {
          dequantize(output_gen(rng), output_quantization),
          dequantize(output_gen(rng), output_quantization),
      };
      if (params.output_min > params.output_max) {
        std::swap(params.output_min, params.output_max);
      }

      SubgraphTester subgraph(3);
      subgraph.AddInputTensor(input_ranks.first, p.datatype, a_quantization, 0)
          .AddInputTensor(input_ranks.second, p.datatype, b_quantization, 1)
          .AddOutputTensor(p.rank, p.datatype, output_quantization, 2)
          .AddBinary(p.op, &params, 0, 1, 2);
      xnn_status status = subgraph.CreateRuntime();
      ASSERT_EQ(status, xnn_status_success);

      for (int reshape = 0; reshape < 2; ++reshape) {
        std::vector<size_t> output_shape =
            random_shape(rng, p.rank, 1, max_dim);
        std::vector<size_t> a_shape, b_shape;
        std::tie(a_shape, b_shape) = random_broadcasted_inputs(
            rng, output_shape, input_ranks.first, input_ranks.second);

        Tensor<T> a(a_shape, XnnExtraBytes);
        Tensor<T> b(b_shape, XnnExtraBytes);
        Tensor<T> output(output_shape);

        DatatypeGenerator<T> a_gen(a_quantization);
        DatatypeGenerator<T> b_gen(b_quantization);
        a.generate([&]() { return a_gen(rng); });
        b.generate([&]() { return b_gen(rng); });

        subgraph.ReshapeExternalTensor(a_shape, a.data(), 0)
            .ReshapeExternalTensor(b_shape, b.data(), 1)
            .ReshapeRuntime();

        ASSERT_EQ(subgraph.GetExternalTensorShape(2), output_shape);

        subgraph.SetupExternalTensor(output.data(), 2)
            .SetupRuntime()
            .InvokeRuntime();

        broadcast_extent_1(a);
        broadcast_extent_1(b);
        for (const auto& i : EnumerateIndices(output.extents())) {
          if (std::is_integral<T>::value) {
            const int32_t expected = std::min<int32_t>(
                std::max<int32_t>(compute_integral(p.op, a(i), b(i)),
                                  params.output_min),
                params.output_max);
            ASSERT_EQ(expected, output(i))
                << "i = " << index_to_string(i)
                << ", a_shape=" << index_to_string(a_shape)
                << ", b_shape=" << index_to_string(b_shape)
                << ", a(i) = " << static_cast<int32_t>(a(i))
                << ", b(i) = " << static_cast<int32_t>(b(i));
          } else if (is_quantized<T>()) {
            const float a_i = dequantize(a(i), a_quantization);
            const float b_i = dequantize(b(i), b_quantization);
            float expected = compute_float(p.op, a_i, b_i);
            if (std::isnan(expected)) {
              // We don't know how to represent NaN for quantized datatypes.
            } else {
              expected = std::max<float>(expected, params.output_min);
              expected = std::min<float>(expected, params.output_max);
              expected = fake_quantize(expected, output_quantization);
              expected = std::max<float>(expected, NumericLimits<T>::min());
              expected = std::min<float>(expected, NumericLimits<T>::max());
              ASSERT_NEAR(expected, output(i), 1)
                  << "i = " << index_to_string(i)
                  << ", a_shape=" << index_to_string(a_shape)
                  << ", b_shape=" << index_to_string(b_shape)
                  << ", a(i) = " << a_i << " (" << static_cast<int32_t>(a(i))
                  << ")"
                  << ", b(i) = " << b_i << " (" << static_cast<int32_t>(b(i))
                  << ")"
                  << ", output(i) = " << static_cast<int32_t>(output(i));
            }
          } else {
            float expected = static_cast<T>(compute_float(p.op, a(i), b(i)));
            expected = std::max<float>(expected, params.output_min);
            expected = std::min<float>(expected, params.output_max);
            if (std::isnan(expected)) {
              // Checking the output is NaN could make sense, but it fails in
              // a variety of cases.
            } else {
              ASSERT_NEAR(expected, output(i),
                          compute_tolerance(p.datatype, expected))
                  << "i = " << index_to_string(i)
                  << ", a_shape=" << index_to_string(a_shape)
                  << ", b_shape=" << index_to_string(b_shape)
                  << ", a(i) = " << static_cast<float>(a(i))
                  << ", b(i) = " << static_cast<float>(b(i));
            }
          }
        }
      }
    }
  }
}

class IntegerOps : public testing::TestWithParam<Param> {};
class RealOps : public testing::TestWithParam<Param> {};

TEST_P(IntegerOps, test) {
  switch (GetParam().datatype) {
    case xnn_datatype_int32:
      TestImpl<int>(GetParam());
      break;
    default:
      XNN_UNREACHABLE;
  }
}

TEST_P(RealOps, test) {
  switch (GetParam().datatype) {
    case xnn_datatype_qint8:
      TestImpl<quantized<int8_t>>(GetParam());
      break;
    case xnn_datatype_quint8:
      TestImpl<quantized<uint8_t>>(GetParam());
      break;
    case xnn_datatype_fp16:
      TestImpl<xnn_float16>(GetParam());
      break;
    case xnn_datatype_bf16:
      TestImpl<xnn_bfloat16>(GetParam());
      break;
    case xnn_datatype_fp32:
      TestImpl<float>(GetParam());
      break;
    default:
      XNN_UNREACHABLE;
  }
}

// clang-format off
const xnn_datatype all_integer_datatypes[] = {
    xnn_datatype_int32,
};

const xnn_datatype all_real_datatypes[] = {
    xnn_datatype_quint8,
    xnn_datatype_qint8,
#ifndef XNN_EXCLUDE_F16_TESTS
    xnn_datatype_fp16,
#endif
    xnn_datatype_bf16,
    xnn_datatype_fp32,
};

const xnn_binary_operator all_integer_ops[] = {
    xnn_binary_add,
    xnn_binary_copysign,
    xnn_binary_divide,
    xnn_binary_maximum,
    xnn_binary_minimum,
    xnn_binary_multiply,
    xnn_binary_subtract,
#ifndef XNNPACK_USE_YNNPACK
    xnn_binary_modulus,
#endif
    xnn_binary_pow,
#ifndef XNNPACK_USE_YNNPACK
    xnn_binary_bitwise_and,
    xnn_binary_bitwise_or,
    xnn_binary_bitwise_xor,
    xnn_binary_shift_left,
    xnn_binary_shift_right_logical,
    xnn_binary_shift_right_arithmetic,
#endif
};

const xnn_binary_operator all_real_ops[] = {
    xnn_binary_add,
#ifndef XNNPACK_USE_YNNPACK
    xnn_binary_atan2,
#endif
    xnn_binary_copysign,
    xnn_binary_divide,
    xnn_binary_maximum,
    xnn_binary_minimum,
#ifndef XNNPACK_USE_YNNPACK
    xnn_binary_modulus,
#endif
    xnn_binary_multiply,
    xnn_binary_pow,
    xnn_binary_prelu,
    xnn_binary_squared_difference,
    xnn_binary_subtract,
};
// clang-format on

#ifndef XNNPACK_USE_YNNPACK
auto all_ranks = testing::Range(0, XNN_MAX_TENSOR_DIMS);
#else
// TODO(b/501469601): Avoid excessive slow testing in YNNPACK. YNNPACK does not
// have any special case code for rank >= 2 anyways.
auto all_ranks = testing::Range(0, 3);
#endif

INSTANTIATE_TEST_SUITE_P(BinaryTest, IntegerOps,
                         testing::ConvertGenerator<Param::TupleT>(
                             Combine(ValuesIn(all_integer_datatypes),
                                     ValuesIn(all_integer_ops), all_ranks)),
                         [](const auto& info) { return info.param.Name(); });

INSTANTIATE_TEST_SUITE_P(BinaryTest, RealOps,
                         testing::ConvertGenerator<Param::TupleT>(
                             Combine(ValuesIn(all_real_datatypes),
                                     ValuesIn(all_real_ops), all_ranks)),
                         [](const auto& info) { return info.param.Name(); });

#ifndef XNNPACK_USE_YNNPACK
TEST(Binary, ReshapeOverflowInput1Elements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input1_id = XNN_INVALID_VALUE_ID;
  const size_t input1_dims[2] = {1, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, input1_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input1_id));

  uint32_t input2_id = XNN_INVALID_VALUE_ID;
  const size_t input2_dims[2] = {1, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, input2_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input2_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[2] = {1, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_binary(
          subgraph, xnn_binary_add, nullptr, input1_id, input2_id, output_id,
          0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input1_id].shape.num_dims = 2;
  runtime->values[input1_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input1_id].shape.dim[1] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(Binary, ReshapeOverflowInput2Elements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input1_id = XNN_INVALID_VALUE_ID;
  const size_t input1_dims[2] = {1, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, input1_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input1_id));

  uint32_t input2_id = XNN_INVALID_VALUE_ID;
  const size_t input2_dims[2] = {1, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, input2_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input2_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[2] = {1, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_binary(
          subgraph, xnn_binary_add, nullptr, input1_id, input2_id, output_id,
          0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input2_id].shape.num_dims = 2;
  runtime->values[input2_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input2_id].shape.dim[1] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

// Returns the status of defining a binary node whose inputs and output are
// all `datatype` values.
xnn_status DefineBinary(xnn_binary_operator op, xnn_datatype datatype) {
  SubgraphTester tester(/*external_value_ids=*/0);
  uint32_t input1_id, input2_id, output_id;
  tester.AddInternalDynamicTensor({2, 3}, datatype, &input1_id)
      .AddInternalDynamicTensor({2, 3}, datatype, &input2_id)
      .AddInternalDynamicTensor({2, 3}, datatype, &output_id);
  return xnn_define_binary(tester.Subgraph(), op, nullptr, input1_id, input2_id,
                           output_id, /*flags=*/0);
}

TEST(Binary, DefineInvalidOperator) {
  EXPECT_EQ(DefineBinary(xnn_binary_invalid, xnn_datatype_fp32),
            xnn_status_invalid_parameter);
  EXPECT_EQ(DefineBinary(static_cast<xnn_binary_operator>(
                             xnn_binary_shift_right_arithmetic + 1),
                         xnn_datatype_fp32),
            xnn_status_invalid_parameter);
}

TEST(Binary, DefineUnsupportedDatatype) {
  EXPECT_EQ(DefineBinary(xnn_binary_bitwise_and, xnn_datatype_fp32),
            xnn_status_unsupported_parameter);
  EXPECT_EQ(DefineBinary(xnn_binary_atan2, xnn_datatype_int32),
            xnn_status_unsupported_parameter);
}

TEST(Binary, DefineSupportedDatatype) {
  EXPECT_EQ(DefineBinary(xnn_binary_bitwise_and, xnn_datatype_int32),
            xnn_status_success);
  EXPECT_EQ(DefineBinary(xnn_binary_atan2, xnn_datatype_fp32),
            xnn_status_success);
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack