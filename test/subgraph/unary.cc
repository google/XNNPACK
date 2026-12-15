// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/operator-utils.h"
#include "src/xnnpack/reference-utils.h"
#include "src/xnnpack/subgraph.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/runtime-flags.h"
#include "test/subgraph/subgraph-tester.h"
#include "test/unary-ops.h"

using ::testing::Combine;
using ::testing::ValuesIn;

namespace xnnpack {

struct Param {
  using TupleT = std::tuple<xnn_datatype, xnn_unary_operator, int>;
  explicit Param(TupleT p)
      : datatype(std::get<0>(p)), op(std::get<1>(p)), rank(std::get<2>(p)) {}

  std::string Name() const {
    std::stringstream sstr;
    sstr << xnn_datatype_to_string(datatype) << "_"
         << xnn_unary_operator_to_string(op) << "_rank" << rank;
    return sstr.str();
  }

  xnn_datatype datatype;
  xnn_unary_operator op;
  size_t rank;
};

struct ConvertParam {
  using TupleT = std::tuple<xnn_datatype, xnn_datatype, int>;
  explicit ConvertParam(TupleT p)
      : in(std::get<0>(p)), out(std::get<1>(p)), rank(std::get<2>(p)) {}

  std::string Name() const {
    std::stringstream sstr;
    sstr << xnn_datatype_to_string(in) << "_to_" << xnn_datatype_to_string(out)
         << "_rank" << rank;
    return sstr.str();
  }

  xnn_datatype in;
  xnn_datatype out;
  size_t rank;
};

template <typename In, typename Out = In>
void TestImpl(size_t rank, xnn_unary_operator op) {
  const xnn_datatype datatype_in = xnn_datatype_of<In>();
  const xnn_datatype datatype_out = xnn_datatype_of<Out>();

  ReplicableRandomDevice rng;
  std::bernoulli_distribution flag_dist(0.5);

  // We want the total number of elements to be reasonable, so choose max_dim
  // such that a random shape of rank `rank` produces this max size.
  constexpr size_t max_size = 1024;
  const size_t max_dim = static_cast<size_t>(std::ceil(
      std::pow(static_cast<double>(max_size),
               1.0 / static_cast<double>(std::max<size_t>(1, rank)))));

  const UnaryOpInfo* op_info = GetUnaryOpInfo(op);
  ASSERT_NE(op_info, nullptr);

  xnn_quantization_params input_quantization =
      op_info->InputQuantizationParams(datatype_in);
  xnn_quantization_params output_quantization =
      op_info->OutputQuantizationParams(datatype_out);
  const uint32_t flags =
      flag_dist(rng) ? XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC : 0;

  Interval domain = op_info->Domain(datatype_in);
  xnn_unary_params params = op_info->DefaultParams();

  SubgraphTester subgraph(3);
  subgraph.AddInputTensor(rank, datatype_in, input_quantization, 0)
      .AddOutputTensor(rank, datatype_out, output_quantization, 1)
      .AddUnary(op, &params, 0, 1, flags);
  xnn_status status = subgraph.CreateRuntime();
  ASSERT_EQ(status, xnn_status_success);

  for (int reshape = 0; reshape < 2; ++reshape) {
    std::vector<size_t> shape = random_shape(rng, rank, 1, max_dim);

    Tensor<In> input(shape, XnnExtraBytes);
    Tensor<Out> output(shape);

    DatatypeGenerator<In> gen(domain.min, domain.max, input_quantization);
    input.generate([&]() { return gen(rng); });

    subgraph.ReshapeExternalTensor(shape, input.data(), 0).ReshapeRuntime();

    ASSERT_EQ(subgraph.GetExternalTensorShape(1), shape);

    subgraph.SetupExternalTensor(output.data(), 1)
        .SetupRuntime()
        .InvokeRuntime();

    for (const auto& i : EnumerateIndices(output.extents())) {
      if (std::is_integral<Out>::value) {
        if (std::is_integral<In>::value) {
          const int32_t expected =
              op_info->ReferenceImpl(static_cast<int32_t>(input(i)), params);
          ASSERT_EQ(expected, output(i))
              << "i = " << index_to_string(i)
              << ", input(i) = " << static_cast<int32_t>(input(i));
        } else {
          // Integral output, non-integral input. We need to potentially
          // dequantize the input, and avoid UB when converting to int.
          const float input_i = dequantize(input(i), input_quantization);
          const int32_t expected =
              round_float_to_int<Out>(op_info->ReferenceImpl(input_i, params));
          ASSERT_EQ(expected, output(i))
              << "i = " << index_to_string(i) << ", input(i) = " << input_i
              << " (" << static_cast<float>(input(i)) << ")";
        }
      } else if (is_quantized<Out>()) {
        const float input_i = dequantize(input(i), input_quantization);
        float expected = op_info->ReferenceImpl(input_i, params);
        expected = fake_quantize(expected, output_quantization);
        expected = std::max<float>(expected, NumericLimits<Out>::min());
        expected = std::min<float>(expected, NumericLimits<Out>::max());
        if (std::isnan(expected)) {
          // This is expected to overflow.
        } else {
          ASSERT_NEAR(expected, output(i), 1)
              << "i = " << index_to_string(i) << ", input(i) = " << input_i
              << " (" << static_cast<float>(input(i)) << ")"
              << ", output(i) = " << static_cast<int32_t>(output(i));
        }
      } else {
        const float input_i = dequantize(input(i), input_quantization);
        float expected = op_info->ReferenceImpl(input_i, params);
        // Force overflow to infinity if that is what should happen.
        expected = static_cast<float>(static_cast<Out>(expected));
        if (std::abs(expected) < NumericLimits<Out>::smallest_normal()) {
          // Flush denormals to 0
          expected = 0.0f;
        }
        if (op_info->IsInSupportedRange(expected)) {
          if (std::isnan(static_cast<float>(expected))) {
            ASSERT_TRUE(std::isnan(static_cast<float>(output(i))));
          } else {
            ASSERT_NEAR(expected, output(i),
                        op_info->Tolerance(expected, datatype_out))
                << "i = " << index_to_string(i) << ", input(i) = " << input_i
                << " (" << static_cast<float>(input(i)) << ")";
          }
        }
      }
    }
  }
}

using qcint8 = quantized<int8_t, channelwise>;

template <>
void TestImpl<quantized<int8_t>, qcint8>(size_t rank, xnn_unary_operator op) {
  if (op != xnn_unary_convert) {
    GTEST_SKIP() << "TestImpl<qint8, qcint8> is only supported for convert";
  }
  if (rank == 0) {
    GTEST_SKIP() << " QCINT8 requires a channel dimension";
  }
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);

  ReplicableRandomDevice rng;

  constexpr size_t max_size = 1024;
  const size_t max_dim = static_cast<size_t>(std::ceil(
      std::pow(static_cast<double>(max_size),
               1.0 / static_cast<double>(std::max<size_t>(1, rank)))));
  const std::vector<size_t> shape = random_shape(rng, rank, 1, max_dim);
  size_t num_elements = 1;
  for (size_t d : shape) {
    num_elements *= d;
  }
  const size_t num_channels = shape.back();
  const float scale = 0.125f;

  std::uniform_int_distribution<int32_t> i8dist(
      std::numeric_limits<int8_t>::min(),
      std::numeric_limits<int8_t>::max());
  Buffer<int8_t> input(num_elements, XnnExtraBytes);
  std::generate(input.begin(), input.end(),
                [&]() { return static_cast<int8_t>(i8dist(rng)); });
  Buffer<int8_t> output(num_elements);
  std::fill(output.begin(), output.end(), static_cast<int8_t>(0x7E));

  std::vector<float> channelwise_scale(num_channels, 1.0f);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0,
                                &subgraph),
            xnn_status_success);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_quantized_tensor_value(
                subgraph, xnn_datatype_qint8, /*zero_point=*/0, scale,
                shape.size(), shape.data(), /*data=*/nullptr,
                /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_channelwise_quantized_tensor_value(
                subgraph, xnn_datatype_qcint8, channelwise_scale.data(),
                shape.size(),
                /*channel_dim=*/shape.size() - 1, shape.data(),
                /*data=*/nullptr, /*external_id=*/1,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_convert,
                             /*params=*/nullptr, input_id, output_id,
                             /*flags=*/0),
            xnn_status_success);

  xnn_runtime_t runtime_raw = nullptr;
  ASSERT_EQ(xnn_create_runtime_v2(subgraph, /*threadpool=*/nullptr,
                                  xnn_test_runtime_flags(), &runtime_raw),
            xnn_status_success);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> runtime(
      runtime_raw, xnn_delete_runtime);
  ASSERT_EQ(xnn_reshape_runtime(runtime.get()), xnn_status_success);

  std::array<xnn_external_value, 2> external = {{
      {input_id, input.data()},
      {output_id, output.data()},
  }};
  ASSERT_EQ(
      xnn_setup_runtime_v2(runtime.get(), external.size(), external.data()),
      xnn_status_success);
  ASSERT_EQ(xnn_invoke_runtime(runtime.get()), xnn_status_success);

  for (size_t i = 0; i < num_elements; ++i) {
    ASSERT_EQ(input[i], output[i])
        << "data mismatch at element " << i;
  }

  ASSERT_LT(output_id, runtime->num_values);
  const xnn_runtime_value& output_value = runtime->values[output_id];
  ASSERT_NE(output_value.quantization.channelwise_scale, nullptr)
      << "channelwise_scale was not populated";
  for (size_t c = 0; c < num_channels; ++c) {
    ASSERT_FLOAT_EQ(output_value.quantization.channelwise_scale[c], scale)
        << "channelwise_scale[" << c << "] did not match the broadcast input "
        << "scale (" << scale << ")";
  }
}

TEST(UnaryTest, QuantizedLeakyReLUScaleRange) {
  const struct {
    float ratio;
    float negative_slope;
  } scale_params[] = {
      {128.0f, 0.5f}, {129.0f, 0.5f}, {200.0f, 0.5f}, {255.0f, 0.5f},
      {0x1.0p-8f, 0.5f}, {0x1.0p-9f, 0.5f}, {1.0f, 0.0f},
      {1.0f, 128.0f}, {1.0f, 129.0f}, {1.0f, -0x1.FFFC00p+6f},
      {1.0f, -128.0f},
  };
  const UnaryOpInfo* op_info = GetUnaryOpInfo(xnn_unary_leaky_relu);
  for (xnn_datatype datatype : {xnn_datatype_qint8, xnn_datatype_quint8}) {
    const bool is_signed = datatype == xnn_datatype_qint8;
    const int32_t zero_point = is_signed ? 0 : 128;
    Buffer<uint8_t> input(256, XnnExtraBytes);
    Buffer<uint8_t> output(256);
    for (size_t i = 0; i < input.size(); ++i) {
      input[i] = static_cast<uint8_t>(i);
    }
    for (const auto& p : scale_params) {
      SCOPED_TRACE(testing::Message()
                   << "datatype=" << datatype << ", ratio=" << p.ratio
                   << ", slope=" << p.negative_slope);
      xnn_unary_params params = {};
      params.leaky_relu.negative_slope = p.negative_slope;
      const xnn_quantization_params input_quantization = {zero_point, 1.0f};
      const xnn_quantization_params output_quantization = {zero_point,
                                                          1.0f / p.ratio};
      SubgraphTester subgraph(2);
      subgraph.AddInputTensor({256}, datatype, input_quantization, 0)
          .AddOutputTensor({256}, datatype, output_quantization, 1)
          .AddUnary(xnn_unary_leaky_relu, &params, 0, 1);
      ASSERT_EQ(subgraph.CreateRuntime(), xnn_status_success);
      subgraph.ReshapeRuntime()
          .SetupExternalTensor(input.data(), 0)
          .SetupExternalTensor(output.data(), 1)
          .SetupRuntime();
      ASSERT_EQ(subgraph.InvokeRuntime(), xnn_status_success);
      for (size_t i = 0; i < input.size(); ++i) {
        const int32_t x = is_signed ? static_cast<int8_t>(input[i]) : input[i];
        const float y = op_info->ReferenceImpl(
            static_cast<float>(x - zero_point), params);
        float expected = std::nearbyint(
            y / output_quantization.scale + output_quantization.zero_point);
        expected = std::max<float>(expected, is_signed ? -128 : 0);
        expected = std::min<float>(expected, is_signed ? 127 : 255);
        const int32_t actual =
            is_signed ? static_cast<int8_t>(output[i]) : output[i];
        ASSERT_NEAR(expected, actual, 1) << "input=" << x;
      }
    }
  }
}

class IntegerOps : public testing::TestWithParam<Param> {};
class RealOps : public testing::TestWithParam<Param> {};
class Convert : public testing::TestWithParam<ConvertParam> {};

TEST_P(IntegerOps, test) {
  switch (GetParam().datatype) {
    case xnn_datatype_int32:
      TestImpl<int>(GetParam().rank, GetParam().op);
      break;
    default:
      XNN_UNREACHABLE;
  }
}

TEST_P(RealOps, test) {
  switch (GetParam().datatype) {
    case xnn_datatype_qint8:
      TestImpl<quantized<int8_t>>(GetParam().rank, GetParam().op);
      break;
    case xnn_datatype_quint8:
      TestImpl<quantized<uint8_t>>(GetParam().rank, GetParam().op);
      break;
    case xnn_datatype_fp16:
      TestImpl<xnn_float16>(GetParam().rank, GetParam().op);
      break;
    case xnn_datatype_bf16:
      TestImpl<xnn_bfloat16>(GetParam().rank, GetParam().op);
      break;
    case xnn_datatype_fp32:
      TestImpl<float>(GetParam().rank, GetParam().op);
      break;
    default:
      XNN_UNREACHABLE;
  }
}

template <typename Out>
void ConvertImpl(size_t rank, xnn_datatype in) {
  switch (in) {
    case xnn_datatype_int32:
      TestImpl<int32_t, Out>(rank, xnn_unary_convert);
      break;
    case xnn_datatype_qint8:
      TestImpl<quantized<int8_t>, Out>(rank, xnn_unary_convert);
      break;
    case xnn_datatype_quint8:
      TestImpl<quantized<uint8_t>, Out>(rank, xnn_unary_convert);
      break;
    case xnn_datatype_qcint8:
      TestImpl<qcint8, Out>(rank, xnn_unary_convert);
      break;
    case xnn_datatype_fp16:
      TestImpl<xnn_float16, Out>(rank, xnn_unary_convert);
      break;
    case xnn_datatype_bf16:
      TestImpl<xnn_bfloat16, Out>(rank, xnn_unary_convert);
      break;
    case xnn_datatype_fp32:
      TestImpl<float, Out>(rank, xnn_unary_convert);
      break;
    default:
      XNN_UNREACHABLE;
  }
}

TEST_P(Convert, test) {
  switch (GetParam().out) {
    case xnn_datatype_int32:
#ifndef XNNPACK_USE_YNNPACK
      ConvertImpl<int32_t>(GetParam().rank, GetParam().in);
#else
      GTEST_SKIP() << "This is a little buggy in XNNPACK.";
#endif
      break;
    case xnn_datatype_qint8:
      ConvertImpl<quantized<int8_t>>(GetParam().rank, GetParam().in);
      break;
    case xnn_datatype_quint8:
      ConvertImpl<quantized<uint8_t>>(GetParam().rank, GetParam().in);
      break;
    case xnn_datatype_qcint8:
      ConvertImpl<qcint8>(GetParam().rank, GetParam().in);
      break;
    case xnn_datatype_fp16:
      ConvertImpl<xnn_float16>(GetParam().rank, GetParam().in);
      break;
    case xnn_datatype_bf16:
      ConvertImpl<xnn_bfloat16>(GetParam().rank, GetParam().in);
      break;
    case xnn_datatype_fp32:
      ConvertImpl<float>(GetParam().rank, GetParam().in);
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

const xnn_datatype all_datatypes[] = {
    xnn_datatype_int32,
    xnn_datatype_quint8,
    xnn_datatype_qint8,
#ifndef XNN_EXCLUDE_F16_TESTS
    xnn_datatype_fp16,
#endif
    xnn_datatype_bf16,
    xnn_datatype_fp32,
};

const xnn_unary_operator all_integer_ops[] = {
    xnn_unary_clamp,
    xnn_unary_abs,
    xnn_unary_negate,
    xnn_unary_square,
#ifndef XNNPACK_USE_YNNPACK
    xnn_unary_count_leading_zeros,
    xnn_unary_bitwise_not,
    xnn_unary_popcount,
#endif
    xnn_unary_sign,
};

const xnn_unary_operator all_real_ops[] = {
    xnn_unary_clamp,
    xnn_unary_abs,
    xnn_unary_bankers_rounding,
    xnn_unary_ceiling,
    xnn_unary_elu,
    xnn_unary_exp,
    xnn_unary_floor,
    xnn_unary_gelu,
    xnn_unary_approxgelu,
    xnn_unary_hardswish,
    xnn_unary_leaky_relu,
    xnn_unary_log,
    xnn_unary_negate,
    xnn_unary_sigmoid,
    xnn_unary_square,
    xnn_unary_square_root,
    xnn_unary_reciprocal_square_root,
    xnn_unary_tanh,
    xnn_unary_cube_root,
    xnn_unary_cosine,
    xnn_unary_sine,
    xnn_unary_sign,
};
// clang-format on

auto all_ranks = testing::Range(0, XNN_MAX_TENSOR_DIMS);

INSTANTIATE_TEST_SUITE_P(UnaryTest, IntegerOps,
                         testing::ConvertGenerator<Param::TupleT>(
                             Combine(ValuesIn(all_integer_datatypes),
                                     ValuesIn(all_integer_ops), all_ranks)),
                         [](const auto& info) { return info.param.Name(); });

INSTANTIATE_TEST_SUITE_P(UnaryTest, RealOps,
                         testing::ConvertGenerator<Param::TupleT>(
                             Combine(ValuesIn(all_real_datatypes),
                                     ValuesIn(all_real_ops), all_ranks)),
                         [](const auto& info) { return info.param.Name(); });

INSTANTIATE_TEST_SUITE_P(UnaryTest, Convert,
                         testing::ConvertGenerator<ConvertParam::TupleT>(
                             Combine(ValuesIn(all_datatypes),
                                     ValuesIn(all_datatypes), all_ranks)),
                         [](const auto& info) { return info.param.Name(); });

#ifndef XNNPACK_USE_YNNPACK
INSTANTIATE_TEST_SUITE_P(UnaryTestQint8ToQcint8, Convert,
                         testing::ConvertGenerator<ConvertParam::TupleT>(
                             Combine(ValuesIn({xnn_datatype_qint8}),
                                     ValuesIn({xnn_datatype_qcint8}),
                                     testing::Range(1, XNN_MAX_TENSOR_DIMS))),
                         [](const auto& info) { return info.param.Name(); });
#endif

#ifndef XNNPACK_USE_YNNPACK
// Defines an internal {2, 3} value of the given datatype.
uint32_t DefineTensor(SubgraphTester& tester, xnn_datatype datatype) {
  static const float channelwise_scale[3] = {1.0f, 1.0f, 1.0f};
  uint32_t id = XNN_INVALID_VALUE_ID;
  switch (datatype) {
    case xnn_datatype_qcint4:
    case xnn_datatype_qcint8:
      tester.AddInternalChannelwiseQuantizedTensor(
          {2, 3}, /*channel_dim=*/1, datatype, /*zero_point=*/0,
          channelwise_scale, /*channelwise_zero_points=*/nullptr, &id);
      break;
    default:
      tester.AddInternalDynamicTensor({2, 3}, datatype,
                                      {/*zero_point=*/0, /*scale=*/1.0f}, &id);
      break;
  }
  return id;
}

// Returns the status of defining a unary node from an `input_datatype` value
// to an `output_datatype` value.
xnn_status DefineUnary(xnn_unary_operator op, xnn_datatype input_datatype,
                       xnn_datatype output_datatype) {
  SubgraphTester tester(/*external_value_ids=*/0);
  const uint32_t input_id = DefineTensor(tester, input_datatype);
  const uint32_t output_id = DefineTensor(tester, output_datatype);
  xnn_unary_params params = {};
  return xnn_define_unary(tester.Subgraph(), op, &params, input_id, output_id,
                          /*flags=*/0);
}

TEST(UnaryDefine, InvalidOperator) {
  EXPECT_EQ(
      DefineUnary(xnn_unary_invalid, xnn_datatype_fp32, xnn_datatype_fp32),
      xnn_status_invalid_parameter);
  EXPECT_EQ(DefineUnary(static_cast<xnn_unary_operator>(xnn_unary_sign + 1),
                        xnn_datatype_fp32, xnn_datatype_fp32),
            xnn_status_invalid_parameter);
}

TEST(UnaryDefine, MismatchingDatatypes) {
  EXPECT_EQ(DefineUnary(xnn_unary_abs, xnn_datatype_fp32, xnn_datatype_int32),
            xnn_status_invalid_parameter);
}

TEST(UnaryDefine, UnsupportedDatatype) {
  EXPECT_EQ(
      DefineUnary(xnn_unary_bitwise_not, xnn_datatype_fp32, xnn_datatype_fp32),
      xnn_status_unsupported_parameter);
  EXPECT_EQ(DefineUnary(xnn_unary_sine, xnn_datatype_int32, xnn_datatype_int32),
            xnn_status_unsupported_parameter);
}

TEST(UnaryDefine, UnsupportedConvert) {
  EXPECT_EQ(
      DefineUnary(xnn_unary_convert, xnn_datatype_qcint4, xnn_datatype_fp32),
      xnn_status_unsupported_parameter);
  EXPECT_EQ(
      DefineUnary(xnn_unary_convert, xnn_datatype_qcint8, xnn_datatype_fp32),
      xnn_status_unsupported_parameter);
}

TEST(UnaryDefine, SupportedConvert) {
  EXPECT_EQ(
      DefineUnary(xnn_unary_convert, xnn_datatype_fp32, xnn_datatype_int32),
      xnn_status_success);
  EXPECT_EQ(
      DefineUnary(xnn_unary_convert, xnn_datatype_qint8, xnn_datatype_qcint8),
      xnn_status_success);
}

class UnarySubgraphTester : public SubgraphTester {
 public:
  using SubgraphTester::SubgraphTester;
  xnn_runtime_t Runtime() const { return runtime_.get(); }
};

template <typename In, typename Out>
void TestChainedDynamicConvertZeroBatchImpl(xnn_datatype out_datatype,
                                            const char* expected_op_name) {
  const xnn_hardware_config* hw = xnn_init_hardware_config();
  if (std::is_same<In, xnn_float16>::value &&
      (hw == nullptr || !xnn_is_f16_compatible_config(hw))) {
    GTEST_SKIP() << "No FP16 support detected.";
  }

  const std::vector<std::vector<size_t>> sequence = {
      {0, 4}, {2, 4}, {0, 8}, {3, 4}};
  const xnn_datatype in_dt = xnn_datatype_of<In>();
  uint32_t mid_id = XNN_INVALID_VALUE_ID;
  UnarySubgraphTester subgraph(2);
  subgraph.AddInputTensor(sequence.front(), in_dt, 0)
      .AddInternalDynamicTensor(sequence.front(), in_dt, &mid_id)
      .AddDynamicallyQuantizedTensor(sequence.front(), 1);
  xnn_value* out = subgraph.MutableValue(1);
  out->datatype = out_datatype;
  out->flags |= XNN_VALUE_FLAG_EXTERNAL_OUTPUT;
  out->allocation_type = xnn_allocation_type_external;
  subgraph.AddUnary(xnn_unary_abs, /*params=*/nullptr, 0, mid_id)
      .AddConvert(mid_id, 1);

  const xnn_status status = subgraph.CreateRuntime();
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(status, xnn_status_success);

  xnn_runtime_t runtime = subgraph.Runtime();
  ASSERT_EQ(runtime->num_ops, 2u);
  const xnn_operator_t convert_op = runtime->opdata[1].operator_objects[0];
  ASSERT_NE(convert_op, nullptr);
  ASSERT_STREQ(xnn_operator_type_to_string_v2(convert_op), expected_op_name);

  constexpr std::array<float, 8> kValues = {-4.0f, -2.0f, 0.0f,  2.0f,
                                            -1.0f, 3.0f,  -5.0f, 7.0f};
  for (size_t step = 0; step < sequence.size(); ++step) {
    const std::vector<size_t>& shape = sequence[step];
    const bool empty = shape[0] == 0;
    Tensor<In> input(shape, XnnExtraBytes);
    size_t idx = 0;
    for (const auto& i : EnumerateIndices(input.extents())) {
      input(i) = static_cast<In>(kValues[idx++ % kValues.size()]);
    }
    subgraph.ReshapeExternalTensor(shape, empty ? nullptr : input.base(), 0)
        .ReshapeRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);
    EXPECT_EQ(subgraph.GetExternalTensorShape(1), shape);
    if (step == 0) {
      EXPECT_EQ(runtime->values[mid_id].data, nullptr);
    }

    Tensor<Out> output(shape);
    std::vector<xnn_quantization_params> qparams(
        empty ? 0 : shape[0] + XNN_EXTRA_QUANTIZATION_PARAMS, {0, 0.0f});
    std::vector<float> row_sum(qparams.size(), 0.0f);
    runtime->values[1].quantization.dynamic_params =
        empty ? nullptr : qparams.data();
    runtime->values[1].quantization.row_sum = empty ? nullptr : row_sum.data();
    subgraph.SetupExternalTensor(empty ? nullptr : output.base(), 1)
        .SetupRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);
    const xnn_status invoke_status = subgraph.InvokeRuntime();
    runtime->values[1].quantization.dynamic_params = nullptr;
    runtime->values[1].quantization.row_sum = nullptr;
    ASSERT_EQ(invoke_status, xnn_status_success);

    for (size_t b = 0; b < shape[0]; ++b) {
      float rmax = 0.0f;
      for (size_t c = 0; c < shape[1]; ++c) {
        rmax = std::max(rmax, std::abs(static_cast<float>(input(b, c))));
      }
      const float tol =
          (std::is_same<In, xnn_float16>::value ? 0.8f : 0.5001f) * rmax /
          255.0f;
      for (size_t c = 0; c < shape[1]; ++c) {
        const float deq =
            static_cast<float>(static_cast<int32_t>(output(b, c)) -
                               qparams[b].zero_point) *
            qparams[b].scale;
        ASSERT_NEAR(deq, std::abs(static_cast<float>(input(b, c))), tol)
            << "b=" << b << ", c=" << c;
      }
    }
  }
}

TEST(UnaryDynamicConvertZeroBatch, f32_to_qdint8) {
  TestChainedDynamicConvertZeroBatchImpl<float, int8_t>(
      xnn_datatype_qdint8, "Convert (NC, F32, QD8)");
}
TEST(UnaryDynamicConvertZeroBatch, f32_to_qduint8) {
  TestChainedDynamicConvertZeroBatchImpl<float, uint8_t>(
      xnn_datatype_qduint8, "Convert (NC, F32, QDU8)");
}
#ifndef XNN_EXCLUDE_F16_TESTS
TEST(UnaryDynamicConvertZeroBatch, f16_to_qdint8) {
  TestChainedDynamicConvertZeroBatchImpl<xnn_float16, int8_t>(
      xnn_datatype_qdint8, "Convert (NC, F16, QD8)");
}
TEST(UnaryDynamicConvertZeroBatch, f16_to_qduint8) {
  TestChainedDynamicConvertZeroBatchImpl<xnn_float16, uint8_t>(
      xnn_datatype_qduint8, "Convert (NC, F16, QDU8)");
}
#endif  // XNN_EXCLUDE_F16_TESTS

// Regression test: `resize_unary_elementwise_output_tensor` must measure the
// previous dynamic quantization parameter size before it overwrites the output
// rank with the input rank. Measuring it afterwards mixes the new rank with the
// stale trailing dimensions, which hides the growth of the parameter buffer on
// a rank-increasing reshape and leaves it sized for the previous batch.
TEST(UnaryDynamicConvert, reshape_to_higher_rank_replans_quant_params) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  const size_t input_channels = 4;
  const size_t output_channels = 2;
  const uint32_t input_id = 0, filter_id = 1, output_id = 2;

  UnarySubgraphTester subgraph(3);
  uint32_t converted_id = XNN_INVALID_VALUE_ID;
  subgraph.AddInputTensor({16, input_channels}, xnn_datatype_fp32, input_id)
      .AddInternalDynamicallyQuantizedTensor({64, input_channels},
                                             xnn_datatype_qdint8,
                                             /*num_nonbatch_dims=*/1,
                                             &converted_id)
      .AddConvert(input_id, converted_id);

  Tensor<int8_t> filter({output_channels, input_channels}, XnnExtraBytes);
  filter.fill(0);
  Tensor<float> filter_scale({output_channels});
  filter_scale.fill(1.0f);
  subgraph
      .AddStaticChannelwiseQuantizedTensor(
          {output_channels, input_channels}, /*channel_dim=*/0,
          xnn_datatype_qcint8, filter_scale.base(), filter_id, /*flags=*/0,
          filter.base())
      .AddOutputTensor({64, output_channels}, xnn_datatype_fp32, output_id)
      .AddFullyConnected(-std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::infinity(), converted_id,
                         filter_id, XNN_INVALID_VALUE_ID, output_id);

  const xnn_status create_status = subgraph.CreateRuntime();
  if (create_status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, create_status);
  const xnn_runtime_t runtime = subgraph.Runtime();
  ASSERT_EQ(xnn_datatype_qdint8, runtime->values[converted_id].datatype);

  Tensor<float> input({16, input_channels, input_channels}, XnnExtraBytes);
  input.fill(0.0f);
  Tensor<float> output({16, input_channels, output_channels});

  // 16 rows of quantization parameters.
  subgraph.ReshapeExternalTensor({16, input_channels}, input.base(), input_id)
      .ReshapeRuntime();
  ASSERT_EQ(xnn_status_success, subgraph.Status());
  ASSERT_GE(reinterpret_cast<uintptr_t>(
                runtime->values[converted_id].quantization.row_sum) -
                reinterpret_cast<uintptr_t>(
                    runtime->values[converted_id].quantization.dynamic_params),
            runtime->values[converted_id].quantization.dynamic_params_size);

  // Same element count at rank 3, but 64 rows of quantization parameters.
  subgraph
      .ReshapeExternalTensor({16, input_channels, input_channels},
                             input.base(), input_id)
      .ReshapeRuntime();
  ASSERT_EQ(xnn_status_success, subgraph.Status());
  ASSERT_GE(reinterpret_cast<uintptr_t>(
                runtime->values[converted_id].quantization.row_sum) -
                reinterpret_cast<uintptr_t>(
                    runtime->values[converted_id].quantization.dynamic_params),
            runtime->values[converted_id].quantization.dynamic_params_size);

  subgraph.SetupExternalTensor(output.base(), output_id).SetupRuntime();
  ASSERT_EQ(xnn_status_success, subgraph.Status());
  ASSERT_EQ(xnn_status_success, subgraph.InvokeRuntime());
}
#endif  // XNNPACK_USE_YNNPACK

template <typename T>
void TestChainedUnaryZeroBatchImpl() {
  const std::vector<std::vector<size_t>> sequence = {
      {0, 5}, {2, 5}, {0, 7}, {2, 5}};
  const xnn_datatype datatype = xnn_datatype_of<T>();
  SubgraphTester subgraph(2);
  uint32_t t1 = XNN_INVALID_VALUE_ID;
  subgraph.AddInputTensor(sequence.front(), datatype, 0)
      .AddInternalDynamicTensor(sequence.front(), datatype, &t1)
      .AddOutputTensor(sequence.front(), datatype, 1)
      .AddUnary(xnn_unary_abs, /*params=*/nullptr, 0, t1)
      .AddUnary(xnn_unary_negate, /*params=*/nullptr, t1, 1);

  const xnn_status status = subgraph.CreateRuntime();
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(status, xnn_status_success);

  constexpr std::array<float, 8> kValues = {-2.0f, -1.5f, -0.5f, 0.0f,
                                            0.5f,  1.0f,  1.5f,  2.0f};
  for (const std::vector<size_t>& shape : sequence) {
    Tensor<T> input(shape, XnnExtraBytes);
    size_t idx = 0;
    for (const auto& i : EnumerateIndices(input.extents())) {
      input(i) = static_cast<T>(kValues[idx++ % kValues.size()]);
    }
    subgraph.ReshapeExternalTensor(shape, input.base(), 0).ReshapeRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);
    EXPECT_EQ(subgraph.GetExternalTensorShape(1), shape);

    Tensor<T> output(shape);
    subgraph.SetupExternalTensor(output.base(), 1).SetupRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);
    ASSERT_EQ(subgraph.InvokeRuntime(), xnn_status_success);

    for (const auto& i : EnumerateIndices(output.extents())) {
      EXPECT_EQ(static_cast<float>(output(i)),
                -std::abs(static_cast<float>(input(i))));
    }
  }
}

TEST(UnaryF32, chained_zero_batch) { TestChainedUnaryZeroBatchImpl<float>(); }
#ifndef XNN_EXCLUDE_F16_TESTS
TEST(UnaryF16, chained_zero_batch) {
  TestChainedUnaryZeroBatchImpl<xnn_float16>();
}
#endif  // XNN_EXCLUDE_F16_TESTS

}  // namespace xnnpack
