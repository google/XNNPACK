// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/params.h"
#include "src/xnnpack/subgraph.h"
#include "test/subgraph/runtime-tester.h"
#include "test/subgraph/subgraph-tester.h"
#include "test/unary-ops.h"

namespace xnnpack {

TEST(FP32_SILU, fuse_both_multiply_orders) {
  const TensorShape shape = {1, 3, 11};
  for (bool swap : {false, true}) {
    RuntimeTester tester(3);
    tester.AddInputTensorF32(shape, 0)
        .AddDynamicTensorF32(shape, 1)
        .AddOutputTensorF32(shape, 2)
        .AddUnary(xnn_unary_sigmoid, nullptr, 0, 1)
        .AddMultiply(swap ? 1 : 0, swap ? 0 : 1, 2);
    float* input = tester.GetExternalTensorDataF32(0);
    std::iota(input, input + shape.NumElements(), -16.0f);
    const auto expected = tester.RunWithoutFusion<float>();
    ASSERT_EQ(tester.NumOperators(), 2);
    const auto actual = tester.RunWithFusion<float>();
#if XNN_ARCH_ARM64
    ASSERT_EQ(tester.NumOperators(), 1);
    EXPECT_EQ(tester.Node(0)->type, xnn_node_type_silu);
#else
    ASSERT_EQ(tester.NumOperators(), 2);
#endif
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      const float ulp = std::nextafter(expected[i], INFINITY) - expected[i];
      EXPECT_NEAR(actual[i], expected[i], 8 * ulp) << "input " << input[i];
    }
  }
}

TEST(FP16_SILU, fuse_both_multiply_orders) {
  constexpr size_t count = 1 << 16;
  Buffer<xnn_float16> input(count, XnnExtraBytes);
  for (size_t i = 0; i < count; ++i) {
    input[i] = xnn_float16_from_bits(static_cast<uint16_t>(i));
  }
  for (bool swap : {false, true}) {
    SCOPED_TRACE(swap);
    auto define_graph = [&](RuntimeTester& tester) {
      tester.AddInputTensor({count}, input.data(), 0)
          .AddDynamicTensor({count}, 1, xnn_datatype_fp16)
          .AddOutputTensor({count}, xnn_datatype_fp16, 2)
          .AddUnary(xnn_unary_sigmoid, nullptr, 0, 1)
          .AddMultiply(swap ? 1 : 0, swap ? 0 : 1, 2);
    };
    // Runtime creation rewrites the graph, including precision fallback.
    RuntimeTester control(3), candidate(3);
    define_graph(control);
    define_graph(candidate);
    const auto expected = control.RunWithoutFusion<xnn_float16>();
    const auto actual = candidate.RunWithFusion<xnn_float16>();
    if (XNN_ARCH_ARM64 &&
        xnn_is_f16_compatible_config(xnn_init_hardware_config())) {
      ASSERT_EQ(control.NumOperators(), 2);
      ASSERT_EQ(candidate.NumOperators(), 1);
      ASSERT_EQ(candidate.Node(0)->type, xnn_node_type_silu);
      EXPECT_EQ(candidate.Value(candidate.Node(0)->inputs[0])->datatype,
                xnn_datatype_fp16);

      candidate.CreateRuntime(XNN_FLAG_NO_OPERATOR_FUSION);
      ASSERT_EQ(candidate.NumOperators(), 2);
      EXPECT_EQ(candidate.Value(candidate.Node(0)->outputs[0])->datatype,
                xnn_datatype_fp16);
    } else {
      EXPECT_EQ(candidate.NumOperators(), control.NumOperators());
    }
    for (size_t i = 0; i < count; ++i) {
      const float ref = xnn_float16_to_float(expected[i]);
      const float result = xnn_float16_to_float(actual[i]);
      if (std::isnan(ref)) {
        ASSERT_TRUE(std::isnan(result)) << i;
      } else if (std::isinf(ref) || xnn_float16_to_float(input[i]) == 0.0f) {
        ASSERT_EQ(xnn_float16_to_bits(actual[i]),
                  xnn_float16_to_bits(expected[i]))
            << i;
      } else {
        ASSERT_NEAR(result, ref, SiLU().Tolerance(ref, xnn_datatype_fp16)) << i;
      }
    }
  }
}

#if XNN_ARCH_ARM64
TEST(FP32_SILU, recompile_for_fp16) {
  if (!xnn_is_f16_compatible_config(xnn_init_hardware_config())) {
    GTEST_SKIP() << "FP16 inference requires FP16 arithmetic.";
  }
  RuntimeTester tester(3);
  tester.AddInputTensorF32({31}, 0)
      .AddDynamicTensorF32({31}, 1)
      .AddOutputTensorF32({31}, 2)
      .AddUnary(xnn_unary_sigmoid, nullptr, 0, 1)
      .AddMultiply(1, 0, 2);
  tester.CreateRuntime(0);
  ASSERT_EQ(tester.Node(0)->type, xnn_node_type_silu);
  tester.CreateRuntime(XNN_FLAG_FORCE_FP16_INFERENCE);
  ASSERT_EQ(tester.NumOperators(), 3);
  ASSERT_EQ(tester.Node(1)->type, xnn_node_type_silu);
  EXPECT_EQ(tester.Value(tester.Node(1)->inputs[0])->datatype,
            xnn_datatype_fp16);
}
#endif

TEST(FP32_SILU, keep_shared_sigmoid) {
  RuntimeTester tester(4);
  tester.AddInputTensorF32({31}, 0)
      .AddDynamicTensorF32({31}, 1)
      .AddDynamicTensorF32({31}, 2)
      .AddOutputTensorF32({31}, 3)
      .AddUnary(xnn_unary_sigmoid, nullptr, 0, 1)
      .AddMultiply(0, 1, 2)
      .AddBinary(xnn_binary_add, nullptr, 1, 2, 3);
  const auto expected = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.RunWithFusion<float>(), expected);
  EXPECT_EQ(tester.NumOperators(), 3);
}

TEST(FP32_SILU, keep_different_multiply_input) {
  RuntimeTester tester(4);
  tester.AddInputTensorF32({31}, 0)
      .AddInputTensorF32({31}, 1)
      .AddDynamicTensorF32({31}, 2)
      .AddOutputTensorF32({31}, 3)
      .AddUnary(xnn_unary_sigmoid, nullptr, 0, 2)
      .AddMultiply(1, 2, 3);
  const auto expected = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.RunWithFusion<float>(), expected);
  EXPECT_EQ(tester.NumOperators(), 2);
}

TEST(FP32_SILU, keep_externally_visible_sigmoid) {
  RuntimeTester tester(3);
  tester.AddInputTensorF32({31}, 0)
      .AddOutputTensorF32({31}, 1)
      .AddOutputTensorF32({31}, 2)
      .AddUnary(xnn_unary_sigmoid, nullptr, 0, 1)
      .AddMultiply(0, 1, 2);
  const auto expected = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.RunWithFusion<float>(), expected);
  EXPECT_EQ(tester.NumOperators(), 2);
}

TEST(AVERAGE_POOLING_2D_THEN_CLAMP, fusion) {
  RuntimeTester tester(3);
  float output_min = 0.5f;
  float output_max = 1.5f;
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t output_id = 2;
  tester.AddInputTensorF32({1, 8, 8, 3}, input_id)
      .AddDynamicTensorF32({1, 9, 9, 3}, intermediate_id)
      .AddOutputTensorF32({1, 9, 9, 3}, output_id)
      .AddAveragePooling2D(1, 1, 1, 1, 2, 2, 1, 1, input_id, intermediate_id)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(0)->params.pooling_2d.padding_top, 1);
  ASSERT_EQ(tester.Node(0)->params.pooling_2d.padding_right, 1);
  ASSERT_EQ(tester.Node(0)->params.pooling_2d.padding_bottom, 1);
  ASSERT_EQ(tester.Node(0)->params.pooling_2d.padding_left, 1);
  ASSERT_EQ(tester.Node(0)->activation.output_min, output_min);
  ASSERT_EQ(tester.Node(0)->activation.output_max, output_max);
  ASSERT_EQ(tester.Node(0)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(CLAMP_THEN_CLAMP, fusion) {
  RuntimeTester tester(3);
  float output_min = -0.5f;
  float output_max = 0.5f;
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t output_id = 2;
  tester.AddInputTensorF32({1, 10, 10, 3}, input_id)
      .AddDynamicTensorF32({1, 10, 10, 3}, intermediate_id)
      .AddOutputTensorF32({1, 10, 10, 3}, output_id)
      .AddClamp(-std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), input_id,
                intermediate_id)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(0)->activation.output_min, output_min);
  ASSERT_EQ(tester.Node(0)->activation.output_max, output_max);
  ASSERT_EQ(tester.Node(0)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(CLAMP_THEN_CLAMP_THEN_NOOP_CLAMP, fusion) {
  RuntimeTester tester(4);
  const float inf = std::numeric_limits<float>::infinity();
  uint32_t input_id = 0;
  uint32_t intermediate_id1 = 1;
  uint32_t intermediate_id2 = 2;
  uint32_t output_id = 3;
  tester.AddInputTensorF32({1, 10, 10, 3}, input_id)
      .AddDynamicTensorF32({1, 10, 10, 3}, intermediate_id1)
      .AddDynamicTensorF32({1, 10, 10, 3}, intermediate_id2)
      .AddOutputTensorF32({1, 10, 10, 3}, output_id)
      .AddClamp(0.0f, inf, input_id, intermediate_id1)
      .AddClamp(-0.5f, 0.5f, intermediate_id1, intermediate_id2)
      .AddClamp(-inf, inf, intermediate_id2, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 3);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(0)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(CONVOLUTION_2D_THEN_CLAMP, fusion) {
  RuntimeTester tester(5);
  float output_min = -0.5f;
  float output_max = 0.5f;
  uint32_t input_id = 0;
  uint32_t filter_id = 1;
  uint32_t bias_id = 2;
  uint32_t intermediate_id = 3;
  uint32_t output_id = 4;
  tester.AddInputTensorF32({1, 256, 256, 3}, input_id)
      .AddStaticTensorF32({32, 3, 3, 3}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({32}, TensorType::kDense, bias_id)
      .AddDynamicTensorF32({1, 128, 128, 32}, intermediate_id)
      .AddOutputTensorF32({1, 128, 128, 32}, output_id)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{1, 1, 1, 1},
              Kernel{3, 3},
              Subsampling{2, 2},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/3,
              /*group_output_channels=*/32,
          },
          input_id, filter_id, bias_id, intermediate_id)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(0)->activation.output_min, output_min);
  ASSERT_EQ(tester.Node(0)->activation.output_max, output_max);
  ASSERT_EQ(tester.Node(0)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(DECONVOLUTION_2D_THEN_CLAMP, fusion) {
  RuntimeTester tester(5);
  float output_min = -0.5f;
  float output_max = 0.5f;
  uint32_t input_id = 0;
  uint32_t filter_id = 1;
  uint32_t bias_id = 2;
  uint32_t intermediate_id = 3;
  uint32_t output_id = 4;
  tester.AddInputTensorF32({1, 128, 128, 3}, input_id)
      .AddStaticTensorF32({32, 3, 3, 3}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({32}, TensorType::kDense, bias_id)
      .AddDynamicTensorF32({1, 255, 255, 32}, intermediate_id)
      .AddOutputTensorF32({1, 255, 255, 32}, output_id)
      .AddDeconvolution2D(
          DeconvolutionParams{Padding{1, 1, 1, 1}, Adjustment{0, 0},
                              Kernel{3, 3}, Upsampling{2, 2}, Dilation{1, 1},
                              /*groups=*/1,
                              /*group_input_channels=*/3,
                              /*groups_output_channels=*/32},
          input_id, filter_id, bias_id, intermediate_id)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(0)->activation.output_min, output_min);
  ASSERT_EQ(tester.Node(0)->activation.output_max, output_max);
  ASSERT_EQ(tester.Node(0)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(DEPTHWISE_CONVOLUTION_2D_THEN_CLAMP, fusion) {
  RuntimeTester tester(5);
  float output_min = -0.5f;
  float output_max = 0.5f;
  uint32_t input_id = 0;
  uint32_t filter_id = 1;
  uint32_t bias_id = 2;
  uint32_t intermediate_id = 3;
  uint32_t output_id = 4;
  tester.AddInputTensorF32({1, 128, 128, 4}, input_id)
      .AddStaticTensorF32({1, 3, 3, 4}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({4}, TensorType::kDense, bias_id)
      .AddDynamicTensorF32({1, 128, 128, 4}, intermediate_id)
      .AddOutputTensorF32({1, 128, 128, 4}, output_id)
      .AddDepthwiseConvolution2D(
          DepthwiseConvolutionParams{Padding{1, 1, 1, 1}, Kernel{3, 3},
                                     Subsampling{1, 1}, Dilation{1, 1},
                                     /*depth_multiplier=*/1,
                                     /*input_channels=*/4},
          input_id, filter_id, bias_id, intermediate_id)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(0)->activation.output_min, output_min);
  ASSERT_EQ(tester.Node(0)->activation.output_max, output_max);
  ASSERT_EQ(tester.Node(0)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(FULLY_CONNECTED_2D_THEN_CLAMP, fusion) {
  RuntimeTester tester(5);
  float output_min = -0.5f;
  float output_max = 0.5f;
  uint32_t input_id = 0;
  uint32_t filter_id = 1;
  uint32_t bias_id = 2;
  uint32_t intermediate_id = 3;
  uint32_t output_id = 4;
  tester.AddInputTensorF32({5, 3}, input_id)
      .AddStaticTensorF32({7, 3}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({7}, TensorType::kDense, bias_id)
      .AddDynamicTensorF32({5, 7}, intermediate_id)
      .AddOutputTensorF32({5, 7}, output_id)
      .AddFullyConnected(input_id, filter_id, bias_id, intermediate_id)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  switch (tester.NumOperators()) {
    case 2:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_unary_elementwise);
      break;
    case 3:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_pack_lh);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_unary_elementwise);
      break;
    default:
      GTEST_FAIL() << "Unexpected number of operators ("
                   << tester.NumOperators() << ") in subgraph.";
  }

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  const struct xnn_node* fc_node = nullptr;
  switch (tester.NumOperators()) {
    case 1:
      fc_node = tester.Node(0);
      break;
    case 2:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_pack_lh);
      fc_node = tester.Node(1);
      break;
    default:
      GTEST_FAIL() << "Unexpected number of operators ("
                   << tester.NumOperators() << ") in subgraph.";
  }
  ASSERT_EQ(fc_node->activation.output_min, output_min);
  ASSERT_EQ(fc_node->activation.output_max, output_max);
  ASSERT_EQ(fc_node->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(FULLY_CONNECTED_2D_THEN_COPY_THEN_FULLY_CONNECTED, fusion) {
  RuntimeTester tester(11);
  uint32_t fc1_input_id = 0;
  uint32_t fc1_filter_id = 1;
  uint32_t fc1_bias_id = 2;
  uint32_t fc1_output_id = 4;
  uint32_t reshape_output_id = 5;
  uint32_t fc2_filter_id = 7;
  uint32_t fc2_bias_id = 8;
  uint32_t output_id = 9;
  tester.AddInputTensorF32({5, 3}, fc1_input_id)
      .AddStaticTensorF32({7, 3}, TensorType::kDense, fc1_filter_id)
      .AddStaticTensorF32({7}, TensorType::kDense, fc1_bias_id)
      .AddDynamicTensorF32({5, 7}, fc1_output_id)
      .AddDynamicTensorF32({5, 7}, reshape_output_id)
      .AddStaticTensorF32({9, 7}, TensorType::kDense, fc2_filter_id)
      .AddStaticTensorF32({9}, TensorType::kDense, fc2_bias_id)
      .AddOutputTensorF32({5, 9}, output_id)
      .AddFullyConnected(fc1_input_id, fc1_filter_id, fc1_bias_id,
                         fc1_output_id)
      .AddCopy(fc1_output_id, reshape_output_id)
      .AddFullyConnected(reshape_output_id, fc2_filter_id, fc2_bias_id,
                         output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  switch (tester.NumOperators()) {
    case 3:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_copy);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_fully_connected);
      break;
    case 5:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_pack_lh);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_copy);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_pack_lh);
      ASSERT_EQ(tester.Node(4)->type, xnn_node_type_fully_connected);
      break;
    default:
      GTEST_FAIL() << "Unexpected number of operators ("
                   << tester.NumOperators() << ") in subgraph.";
  }

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  const struct xnn_node* fc_node = nullptr;
  switch (tester.NumOperators()) {
    case 2:
      fc_node = tester.Node(0);
      break;
    case 4:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_pack_lh);
      fc_node = tester.Node(1);
      break;
    default:
      GTEST_FAIL() << "Unexpected number of operators ("
                   << tester.NumOperators() << ") in subgraph.";
  }
  // Copy is optimized away.
  ASSERT_EQ(fc_node->outputs[0], reshape_output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(MAX_POOLING_THEN_CLAMP, fusion) {
  RuntimeTester tester(3);
  float output_min = -0.5f;
  float output_max = 0.5f;
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t output_id = 2;
  tester.AddInputTensorF32({1, 10, 10, 3}, input_id)
      .AddDynamicTensorF32({1, 9, 9, 3}, intermediate_id)
      .AddOutputTensorF32({1, 9, 9, 3}, output_id)
      .AddMaxPooling2D(0, 0, 0, 0, 2, 2, 1, 1, 1, 1, input_id, intermediate_id)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(0)->activation.output_min, output_min);
  ASSERT_EQ(tester.Node(0)->activation.output_max, output_max);
  ASSERT_EQ(tester.Node(0)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, fusion) {
  RuntimeTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  std::vector<size_t> pre_paddings = {0, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 0.0f;

  tester.AddInputTensorF32({1, 254, 254, 3}, input_id)
      .AddDynamicTensorF32({1, 262, 266, 3}, intermediate_id)
      .AddStaticTensorF32({32, 3, 3, 3}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({32}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({1, 131, 133, 32}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{0, 0, 0, 0},
              Kernel{3, 3},
              Subsampling{2, 2},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/3,
              /*group_output_channels=*/32,
          },
          intermediate_id, filter_id, bias_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(1)->params.convolution_2d.input_padding_top, 2);
  ASSERT_EQ(tester.Node(1)->params.convolution_2d.input_padding_left, 4);
  ASSERT_EQ(tester.Node(1)->params.convolution_2d.input_padding_right, 8);
  ASSERT_EQ(tester.Node(1)->params.convolution_2d.input_padding_bottom, 6);
  ASSERT_EQ(tester.Node(1)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, fusion_quantized_int8) {
  RuntimeTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  std::vector<size_t> pre_paddings = {0, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 0.0f;
  using qint8 = xnnpack::quantized<int8_t>;
  using qint32 = xnnpack::quantized<int32_t>;
  xnn_quantization_params input_quantization = {-128, 0.003921568859368563f};
  xnn_quantization_params output_quantization = {-17, 0.06731567531824112f};
  const TensorShape filter_dims = {32, 3, 3, 3};
  xnnpack::Buffer<qint8> filter_data(filter_dims.NumElements(), 54);
  xnn_quantization_params filter_quantization = {0, 0.005239306949079037f};
  const TensorShape bias_dims = {32};
  xnnpack::Buffer<qint32> bias_data(bias_dims.NumElements(), 21);
  xnn_quantization_params bias_quantization = {0, 0.000020546303858282045};
  const TensorShape input_dims = {1, 254, 254, 3};
  xnnpack::Buffer<qint8> input_data(input_dims.NumElements(), 127,
                                    XnnExtraBytes);

  tester.AddInputTensor<qint8>({1, 254, 254, 3}, input_data.data(), input_quantization, input_id)
      .AddDynamicTensor<qint8>({1, 262, 266, 3}, intermediate_id, input_quantization)
      .AddStaticTensor<qint8>(filter_dims, filter_id, filter_data.data(), filter_quantization)
      .AddStaticTensor<qint32>(bias_dims, bias_id, bias_data.data(), bias_quantization)
      .AddOutputTensor<qint8>({1, 131, 133, 32}, output_quantization, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{0, 0, 0, 0},
              Kernel{3, 3},
              Subsampling{2, 2},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/3,
              /*group_output_channels=*/32,
          },
          intermediate_id, filter_id, bias_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(1)->params.convolution_2d.input_padding_top, 2);
  ASSERT_EQ(tester.Node(1)->params.convolution_2d.input_padding_left, 4);
  ASSERT_EQ(tester.Node(1)->params.convolution_2d.input_padding_right, 8);
  ASSERT_EQ(tester.Node(1)->params.convolution_2d.input_padding_bottom, 6);
  ASSERT_EQ(tester.Node(1)->outputs[0], output_id);

  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION,
     not_fused_due_to_non_zero_padding_in_n_dimension) {
  RuntimeTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  // Non-zero pre-padding in the N or C dimension.
  std::vector<size_t> pre_paddings = {1, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 0.0f;

  tester.AddInputTensorF32({1, 254, 254, 3}, input_id)
      .AddDynamicTensorF32({2, 262, 266, 3}, intermediate_id)
      .AddStaticTensorF32({32, 3, 3, 3}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({32}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({2, 131, 133, 32}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{0, 0, 0, 0},
              Kernel{3, 3},
              Subsampling{2, 2},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/3,
              /*group_output_channels=*/32,
          },
          intermediate_id, filter_id, bias_id, output_id)
      .Optimize();
  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, not_fused_due_to_padding_value_not_zero) {
  RuntimeTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  std::vector<size_t> pre_paddings = {1, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 1.0f;

  tester.AddInputTensorF32({1, 254, 254, 3}, input_id)
      .AddDynamicTensorF32({2, 262, 266, 3}, intermediate_id)
      .AddStaticTensorF32({32, 3, 3, 3}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({32}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({2, 131, 133, 32}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{0, 0, 0, 0},
              Kernel{3, 3},
              Subsampling{2, 2},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/3,
              /*group_output_channels=*/32,
          },
          intermediate_id, filter_id, bias_id, output_id)
      .Optimize();
  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
}

static std::vector<const xnn_node*> NodesOfType(const SubgraphTester& tester,
                                                xnn_node_type type) {
  std::vector<const xnn_node*> nodes;
  for (uint32_t i = 0; i < tester.NumNodes(); ++i) {
    const xnn_node* node = tester.Node(i);
    if (node->type == type) {
      nodes.push_back(node);
    }
  }
  return nodes;
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, fusion_fp16) {
  SubgraphTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  std::vector<size_t> pre_paddings = {0, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 0.0f;
  xnnpack::Buffer<xnn_float16> filter_data(32 * 3 * 3 * 3, xnn_float16(0.0f));
  xnnpack::Buffer<xnn_float16> bias_data(32, xnn_float16(0.0f));

  xnnpack::Buffer<xnn_float16> input_data(1 * 6 * 6 * 3, xnn_float16(0.0f));
  tester.AddStaticTensor({1, 6, 6, 3}, input_id, input_data.data())
      .AddDynamicTensor({1, 14, 18, 3}, intermediate_id, xnn_datatype_fp16)
      .AddStaticTensorF16({32, 3, 3, 3}, filter_id, filter_data.data())
      .AddStaticTensorF16({32}, bias_id, bias_data.data())
      .AddOutputTensor<xnn_float16>({1, 6, 8, 32}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{0, 0, 0, 0},
              Kernel{3, 3},
              Subsampling{2, 2},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/3,
              /*group_output_channels=*/32,
          },
          intermediate_id, filter_id, bias_id, output_id)
      .Optimize();

  EXPECT_TRUE(NodesOfType(tester, xnn_node_type_static_constant_pad).empty());
  const auto conv_nodes = NodesOfType(tester, xnn_node_type_convolution_2d);
  ASSERT_EQ(conv_nodes.size(), 1u);
  const auto& params = conv_nodes.front()->params.convolution_2d;
  EXPECT_EQ(params.input_padding_top, 2);
  EXPECT_EQ(params.input_padding_left, 4);
  EXPECT_EQ(params.input_padding_right, 8);
  EXPECT_EQ(params.input_padding_bottom, 6);
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION,
     not_fused_due_to_fp16_padding_value_not_zero) {
  SubgraphTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  std::vector<size_t> pre_paddings = {0, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 1.0f;
  xnnpack::Buffer<xnn_float16> filter_data(32 * 3 * 3 * 3, xnn_float16(0.0f));
  xnnpack::Buffer<xnn_float16> bias_data(32, xnn_float16(0.0f));

  xnnpack::Buffer<xnn_float16> input_data(1 * 6 * 6 * 3, xnn_float16(0.0f));
  tester.AddStaticTensor({1, 6, 6, 3}, input_id, input_data.data())
      .AddDynamicTensor({1, 14, 18, 3}, intermediate_id, xnn_datatype_fp16)
      .AddStaticTensorF16({32, 3, 3, 3}, filter_id, filter_data.data())
      .AddStaticTensorF16({32}, bias_id, bias_data.data())
      .AddOutputTensor<xnn_float16>({1, 6, 8, 32}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{0, 0, 0, 0},
              Kernel{3, 3},
              Subsampling{2, 2},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/3,
              /*group_output_channels=*/32,
          },
          intermediate_id, filter_id, bias_id, output_id)
      .Optimize();

  EXPECT_EQ(NodesOfType(tester, xnn_node_type_static_constant_pad).size(), 1u);
  const auto conv_nodes = NodesOfType(tester, xnn_node_type_convolution_2d);
  ASSERT_EQ(conv_nodes.size(), 1u);
  const auto& params = conv_nodes.front()->params.convolution_2d;
  EXPECT_EQ(params.input_padding_top, 0);
  EXPECT_EQ(params.input_padding_left, 0);
  EXPECT_EQ(params.input_padding_right, 0);
  EXPECT_EQ(params.input_padding_bottom, 0);
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, fp16_combined_padding_exceeds_uint32) {
  SubgraphTester tester(4);
  xnnpack::Buffer<xnn_float16> input(1, xnn_float16(0.0f),
                                     xnnpack::XnnExtraBytes);
  xnnpack::Buffer<xnn_float16> filter(1, xnn_float16(0.0f),
                                      xnnpack::XnnExtraBytes);
  tester.AddStaticTensor({1, 1, 1, 1}, 0, input.data())
      .AddDynamicTensor({1, 2, 1, 1}, 1, xnn_datatype_fp16)
      .AddStaticTensor({1, 1, 1, 1}, 2, filter.data())
      .AddOutputTensor<xnn_float16>({1, 2, 1, 1}, 3)
      .AddConstantPad({0, 1, 0, 0}, {0, 0, 0, 0}, 0.0f, 0, 1)
      .AddConvolution2D(
          ConvolutionParams{Padding{UINT32_MAX, 0, 0, 0}, Kernel{1, 1},
                            Subsampling{UINT32_MAX, 1}, Dilation{1, 1}, 1, 1,
                            1},
          1, 2, XNN_INVALID_VALUE_ID, 3)
      .Optimize();

  EXPECT_EQ(NodesOfType(tester, xnn_node_type_static_constant_pad).size(), 1u);
  const auto conv_nodes = NodesOfType(tester, xnn_node_type_convolution_2d);
  ASSERT_EQ(conv_nodes.size(), 1u);
  EXPECT_EQ(conv_nodes.front()->params.convolution_2d.input_padding_top,
            UINT32_MAX);
}

template <typename T, typename Y>
static void TestFusedPadAfterReshape(bool depthwise) {
  SubgraphTester tester(5);
  xnnpack::Buffer<T> input(9, T(1.0f), xnnpack::XnnExtraBytes);
  xnnpack::Buffer<T> filter(9, T(1.0f), xnnpack::XnnExtraBytes);
  xnnpack::Buffer<Y> output(9);
  tester.AddInputTensor({9}, input.data(), 0)
      .AddDynamicTensor({1, 3, 3, 1}, 1, xnn_datatype_of<T>())
      .AddDynamicTensor({1, 5, 5, 1}, 2, xnn_datatype_of<T>())
      .AddStaticTensor({1, 3, 3, 1}, 3, filter.data())
      .AddOutputTensor({1, 3, 3, 1}, output.data(), 4);
  const size_t shape[] = {0, 3, 3, 1};
  ASSERT_EQ(xnn_define_static_reshape(tester.Subgraph(), 4, shape, 0, 1, 0),
            xnn_status_success);
  tester.AddConstantPad({0, 1, 1, 0}, {0, 1, 1, 0}, 0.0f, 1, 2);
  if (depthwise) {
    tester.AddDepthwiseConvolution2D(
        DepthwiseConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3},
                                   Subsampling{1, 1}, Dilation{1, 1}, 1, 1},
        2, 3, XNN_INVALID_VALUE_ID, 4);
  } else {
    tester.AddConvolution2D(
        ConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3}, Subsampling{1, 1},
                          Dilation{1, 1}, 1, 1, 1},
        2, 3, XNN_INVALID_VALUE_ID, 4);
  }
  const xnn_status status = tester.CreateRuntime();
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(status, xnn_status_success);
  for (size_t i = 0; i < tester.NumNodes(); ++i) {
    EXPECT_NE(tester.Node(i)->type, xnn_node_type_static_constant_pad);
  }
  ASSERT_EQ(tester.ReshapeRuntime().SetupRuntime().InvokeRuntime(),
            xnn_status_success);
  const float expected[] = {4, 6, 4, 6, 9, 6, 4, 6, 4};
  for (size_t i = 0; i < 9; ++i) {
    EXPECT_EQ(float(output[i]), expected[i]) << i;
  }
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, fusion_fp16_after_static_reshape) {
  TestFusedPadAfterReshape<xnn_float16, xnn_float16>(false);
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, fusion_bf16_after_static_reshape) {
  TestFusedPadAfterReshape<xnn_bfloat16, float>(false);
}

TEST(CONSTANT_PAD_THEN_DEPTHWISE_CONVOLUTION,
     fusion_fp16_after_static_reshape) {
  TestFusedPadAfterReshape<xnn_float16, xnn_float16>(true);
}

template <typename T, typename Y>
static void TestPadThenConvEmptyHeight() {
  for (uint32_t flags : {0u, XNN_FLAG_NO_OPERATOR_FUSION}) {
    SubgraphTester tester(4);
    xnnpack::Buffer<T> input(3, T(0.0f), xnnpack::XnnExtraBytes);
    xnnpack::Buffer<T> filter(9, T(1.0f), xnnpack::XnnExtraBytes);
    xnnpack::Buffer<Y> output(2);
    tester.AddInputTensor({1, 1, 3, 1}, input.data(), 0)
        .AddDynamicTensor({1, 4, 3, 1}, 1, xnn_datatype_of<T>())
        .AddStaticTensor({1, 3, 3, 1}, 2, filter.data())
        .AddOutputTensor({1, 2, 1, 1}, output.data(), 3)
        .AddConstantPad({0, 1, 0, 0}, {0, 2, 0, 0}, 0.0f, 0, 1)
        .AddConvolution2D(
            ConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3},
                              Subsampling{1, 1}, Dilation{1, 1}, 1, 1, 1},
            1, 2, XNN_INVALID_VALUE_ID, 3);
    const xnn_status status = tester.CreateRuntime(nullptr, flags);
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
    }
    ASSERT_EQ(status, xnn_status_success);
    ASSERT_EQ(tester.ReshapeRuntime().Status(), xnn_status_success);
    output[0] = Y(1.0f);
    tester.ReshapeExternalTensor({1, 0, 3, 1}, input.data(), 0);
    ASSERT_EQ(tester.ReshapeRuntime().SetupRuntime().InvokeRuntime(),
              xnn_status_success);
    EXPECT_EQ(tester.GetExternalTensorShape(3),
              (std::vector<size_t>{1, 1, 1, 1}));
    EXPECT_EQ(float(output[0]), 0.0f);
  }
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, fp16_reshape_to_empty_height) {
  TestPadThenConvEmptyHeight<xnn_float16, xnn_float16>();
}

TEST(CONSTANT_PAD_THEN_CONVOLUTION, bf16_reshape_to_empty_height) {
  TestPadThenConvEmptyHeight<xnn_bfloat16, float>();
}

TEST(CONSTANT_PAD_THEN_DEPTHWISE_CONVOLUTION, fusion) {
  RuntimeTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  std::vector<size_t> pre_paddings = {0, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 0.0f;
  tester.AddInputTensorF32({1, 128, 128, 4}, input_id)
      .AddDynamicTensorF32({1, 136, 140, 4}, intermediate_id)
      .AddStaticTensorF32({1, 3, 3, 4}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({4}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({1, 134, 140, 4}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddDepthwiseConvolution2D(
          DepthwiseConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3},
                                     Subsampling{1, 1}, Dilation{1, 1},
                                     /*depth_multiplier=*/1,
                                     /*input_channels=*/4},
          intermediate_id, filter_id, bias_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();

  ASSERT_EQ(tester.NumOperators(), 1);
  ASSERT_EQ(tester.Node(1)->params.depthwise_convolution_2d.input_padding_top,
            2);
  ASSERT_EQ(tester.Node(1)->params.depthwise_convolution_2d.input_padding_left,
            4);
  ASSERT_EQ(tester.Node(1)->params.depthwise_convolution_2d.input_padding_right,
            8);
  ASSERT_EQ(
      tester.Node(1)->params.depthwise_convolution_2d.input_padding_bottom, 6);
  ASSERT_EQ(tester.Node(1)->outputs[0], output_id);
  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(CONSTANT_PAD_THEN_DEPTHWISE_CONVOLUTION, fusion_fp16) {
  SubgraphTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  std::vector<size_t> pre_paddings = {0, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 0.0f;
  xnnpack::Buffer<xnn_float16> filter_data(1 * 3 * 3 * 4, xnn_float16(0.0f));
  xnnpack::Buffer<xnn_float16> bias_data(4, xnn_float16(0.0f));

  xnnpack::Buffer<xnn_float16> input_data(1 * 6 * 6 * 4, xnn_float16(0.0f));
  tester.AddStaticTensor({1, 6, 6, 4}, input_id, input_data.data())
      .AddDynamicTensor({1, 14, 18, 4}, intermediate_id, xnn_datatype_fp16)
      .AddStaticTensorF16({1, 3, 3, 4}, filter_id, filter_data.data())
      .AddStaticTensorF16({4}, bias_id, bias_data.data())
      .AddOutputTensor<xnn_float16>({1, 12, 16, 4}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddDepthwiseConvolution2D(
          DepthwiseConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3},
                                     Subsampling{1, 1}, Dilation{1, 1},
                                     /*depth_multiplier=*/1,
                                     /*input_channels=*/4},
          intermediate_id, filter_id, bias_id, output_id)
      .Optimize();

  EXPECT_TRUE(NodesOfType(tester, xnn_node_type_static_constant_pad).empty());
  const auto conv_nodes =
      NodesOfType(tester, xnn_node_type_depthwise_convolution_2d);
  ASSERT_EQ(conv_nodes.size(), 1u);
  const auto& params = conv_nodes.front()->params.depthwise_convolution_2d;
  EXPECT_EQ(params.input_padding_top, 2);
  EXPECT_EQ(params.input_padding_left, 4);
  EXPECT_EQ(params.input_padding_right, 8);
  EXPECT_EQ(params.input_padding_bottom, 6);
}

TEST(CONSTANT_PAD_THEN_DEPTHWISE_CONVOLUTION,
     not_fused_due_to_non_zero_padding_in_n_dimension) {
  RuntimeTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  // Non-zero pre-padding in the N or C dimension.
  std::vector<size_t> pre_paddings = {1, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 0.0f;
  tester.AddInputTensorF32({1, 128, 128, 4}, input_id)
      .AddDynamicTensorF32({2, 136, 140, 4}, intermediate_id)
      .AddStaticTensorF32({1, 3, 3, 4}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({4}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({2, 134, 140, 4}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddDepthwiseConvolution2D(
          DepthwiseConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3},
                                     Subsampling{1, 1}, Dilation{1, 1},
                                     /*depth_multiplier=*/1,
                                     /*input_channels=*/4},
          intermediate_id, filter_id, bias_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(CONSTANT_PAD_THEN_DEPTHWISE_CONVOLUTION,
     not_fused_due_to_padding_value_not_zero) {
  RuntimeTester tester(5);
  uint32_t input_id = 0;
  uint32_t intermediate_id = 1;
  uint32_t filter_id = 2;
  uint32_t bias_id = 3;
  uint32_t output_id = 4;
  std::vector<size_t> pre_paddings = {0, 2, 4, 0};
  std::vector<size_t> post_paddings = {0, 6, 8, 0};
  float padding_value = 1.0f;
  tester.AddInputTensorF32({1, 128, 128, 4}, input_id)
      .AddDynamicTensorF32({1, 136, 140, 4}, intermediate_id)
      .AddStaticTensorF32({1, 3, 3, 4}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({4}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({1, 134, 140, 4}, output_id)
      .AddConstantPad(pre_paddings, post_paddings, padding_value, input_id,
                      intermediate_id)
      .AddDepthwiseConvolution2D(
          DepthwiseConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3},
                                     Subsampling{1, 1}, Dilation{1, 1},
                                     /*depth_multiplier=*/1,
                                     /*input_channels=*/4},
          intermediate_id, filter_id, bias_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(COPY, fused_downstream) {
  // ---input--> (Copy) ---intermediate--> (Clamp) ---output-->
  const uint32_t input_id = 0;
  const uint32_t intermediate_id = 1;
  const uint32_t output_id = 2;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  RuntimeTester tester(3);
  tester.AddInputTensorF32(dims, input_id)
      .AddDynamicTensorF32(dims, intermediate_id)
      .AddOutputTensorF32(dims, output_id)
      .AddCopy(input_id, intermediate_id)
      .AddClamp(-0.5f, 0.5f, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 1);
  EXPECT_EQ(unoptimized_output, optimized_output);
  const xnn_node* clamp_node = tester.Node(1);
  ASSERT_EQ(clamp_node->type, xnn_node_type_unary_elementwise);
  ASSERT_EQ(clamp_node->unary_operator, xnn_unary_clamp);
  EXPECT_EQ(clamp_node->inputs[0], input_id);
  EXPECT_EQ(clamp_node->outputs[0], output_id);
}

TEST(COPY, fused_downstream_node_with_multiple_inputs) {
  // ---static data---------------------------\
  // ---input--> (Copy) ---intermediate--> (Add) ---output-->
  const uint32_t input_id = 0;
  const uint32_t copy_out_id = 1;
  const uint32_t output_id = 2;
  const uint32_t static_id = 3;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  RuntimeTester tester(4);
  tester.AddInputTensorF32(dims, input_id)
      .AddDynamicTensorF32(dims, copy_out_id)
      .AddOutputTensorF32(dims, output_id)
      .AddStaticTensorF32(dims, TensorType::kDense, static_id)
      .AddCopy(input_id, copy_out_id)
      .AddAddition(static_id, copy_out_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 1);
  EXPECT_EQ(unoptimized_output, optimized_output);
  const xnn_node* addition_node = tester.Node(1);
  ASSERT_EQ(addition_node->type, xnn_node_type_binary_elementwise);
  ASSERT_EQ(addition_node->binary_operator, xnn_binary_add);
  ASSERT_EQ(addition_node->num_inputs, 2);
  EXPECT_EQ(addition_node->inputs[0], static_id);
  EXPECT_EQ(addition_node->inputs[1], input_id);
}

TEST(COPY, not_fused_downstream_due_to_persistent_tensor) {
  // ---input--> (Copy) ---persistent--> (Clamp) ---output-->
  // We cannot fuse Copy downstream because we need to write to the persistent
  // tensor.
  const uint32_t input_id = 0;
  const uint32_t intermediate_id = 1;
  const uint32_t output_id = 2;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  RuntimeTester tester(3);
  tester.AddInputTensorF32(dims, input_id)
      .AddInputOutputTensorF32(dims, intermediate_id)
      .AddOutputTensorF32(dims, output_id)
      .AddCopy(input_id, intermediate_id)
      .AddClamp(-0.5f, 0.5f, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);
}

TEST(COPY, fused_upstream) {
  // ---input--> (Clamp) ---intermediate--> (Copy) ---output-->
  const uint32_t input_id = 0;
  const uint32_t intermediate_id = 1;
  const uint32_t output_id = 2;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  RuntimeTester tester(3);
  tester.AddInputTensorF32(dims, input_id)
      .AddDynamicTensorF32(dims, intermediate_id)
      .AddOutputTensorF32(dims, output_id)
      .AddClamp(-0.5f, 0.5f, input_id, intermediate_id)
      .AddCopy(intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 1);
  EXPECT_EQ(unoptimized_output, optimized_output);

  const xnn_node* clamp_node = tester.Node(0);
  ASSERT_EQ(clamp_node->type, xnn_node_type_unary_elementwise);
  ASSERT_EQ(clamp_node->unary_operator, xnn_unary_clamp);
  EXPECT_EQ(clamp_node->inputs[0], input_id);
  EXPECT_EQ(clamp_node->outputs[0], output_id);
}

TEST(COPY, fused_upstream_with_multiple_outputs) {
  // ---input--> (Split) ---split_out1--> (Copy) ---copy_out1--> (Concat)
  // ---output-->
  //                \-------split_out2--> (Copy) ---copy_out2---/
  const uint32_t input_id = 0;
  const uint32_t split_out1 = 1;
  const uint32_t split_out2 = 2;
  const uint32_t copy_out1 = 3;
  const uint32_t copy_out2 = 4;
  const uint32_t output_id = 5;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  const size_t axis = 1;
  const std::vector<size_t> split_dims = {1, 1, 3, 4};

  RuntimeTester tester(6);
  tester.AddInputTensorF32(dims, input_id)
      .AddDynamicTensorF32(split_dims, split_out1)
      .AddDynamicTensorF32(split_dims, split_out2)
      .AddDynamicTensorF32(split_dims, copy_out1)
      .AddDynamicTensorF32(split_dims, copy_out2)
      .AddOutputTensorF32(dims, output_id)
      .AddEvenSplit(axis, input_id, {split_out1, split_out2})
      .AddCopy(split_out1, copy_out1)
      .AddCopy(split_out2, copy_out2)
      .AddConcatenate(axis, {copy_out1, copy_out2}, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 4);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);
  EXPECT_EQ(unoptimized_output, optimized_output);

  const xnn_node* split_node = tester.Node(0);
  ASSERT_EQ(split_node->type, xnn_node_type_even_split);
  EXPECT_EQ(split_node->inputs[0], input_id);
  ASSERT_EQ(split_node->num_outputs, 2);
  EXPECT_EQ(split_node->outputs[0], copy_out1);
  EXPECT_EQ(split_node->outputs[1], copy_out2);

  const xnn_node* concat_node = tester.Node(3);
  ASSERT_EQ(concat_node->type, xnn_node_type_concatenate);
  ASSERT_EQ(concat_node->num_inputs, 2);
  EXPECT_EQ(concat_node->inputs[0], copy_out1);
  EXPECT_EQ(concat_node->inputs[1], copy_out2);
  EXPECT_EQ(concat_node->outputs[0], output_id);
}

TEST(COPY, not_fused_upstream_due_to_persistent_tensor) {
  // ---input--> (Clamp) ---persistent tensor--> (Copy) ---output-->
  // Clamp needs to write to persistent tensor, so we cannot fuse Copy upstream.
  // However, Copy can potentially be fused downstream, we verify that in
  // another test.
  const uint32_t input_id = 0;
  const uint32_t persistent_id = 1;
  const uint32_t output_id = 2;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  RuntimeTester tester(3);
  tester.AddInputTensorF32(dims, input_id)
      .AddInputOutputTensorF32(dims, persistent_id)
      .AddOutputTensorF32(dims, output_id)
      .AddClamp(-0.5f, 0.5f, input_id, persistent_id)
      .AddCopy(persistent_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);
  EXPECT_EQ(unoptimized_output, optimized_output);

  const xnn_node* clamp_node = tester.Node(0);
  ASSERT_EQ(clamp_node->type, xnn_node_type_unary_elementwise);
  ASSERT_EQ(clamp_node->unary_operator, xnn_unary_clamp);
  EXPECT_EQ(clamp_node->outputs[0], persistent_id);
}

TEST(COPY,
     not_fused_upstream_due_to_persistent_tensor_but_can_be_fused_downstream) {
  // ---input--> (Clamp) ---persistent tensor--> (Copy) ---copy_out-->
  // (HardSwish) ---output--> We cannot fuse Copy upstream, but later on we can
  // fuse it downstream.
  const uint32_t input_id = 0;
  const uint32_t persistent_id = 1;
  const uint32_t copy_out_id = 2;
  const uint32_t output_id = 3;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  RuntimeTester tester(4);
  tester.AddInputTensorF32(dims, input_id)
      .AddInputOutputTensorF32(dims, persistent_id)
      .AddDynamicTensorF32(dims, copy_out_id)
      .AddOutputTensorF32(dims, output_id)
      .AddClamp(-0.5f, 0.5f, input_id, persistent_id)
      .AddCopy(persistent_id, copy_out_id)
      .AddHardSwish(copy_out_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 3);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(COPY, not_fused_upstream_or_downstream_2) {
  // input -> (Clamp) -> internal
  // persistent -> (HardSwish) -> output
  // internal -> (Copy) -> persistent
  // We cannot fuse Copy because it would write the persistent value
  // before it is read by HardSwish instead of after.
  const uint32_t input_id = 0;
  const uint32_t persistent_id = 1;
  const uint32_t internal_id = 2;
  const uint32_t output_id = 3;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  RuntimeTester tester(4);
  tester.AddInputTensorF32(dims, input_id)
      .AddInputOutputTensorF32(dims, persistent_id)
      .AddDynamicTensorF32(dims, internal_id)
      .AddOutputTensorF32(dims, output_id)
      .AddClamp(-0.5f, 0.5f, input_id, internal_id)
      .AddHardSwish(persistent_id, output_id)
      .AddCopy(internal_id, persistent_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 3);

  xnnpack::Buffer<float> optimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 3);
}

TEST(COPY, fused_chain_of_copies) {
  // ---input--> (Copy) ---copy_out1--> (Copy) ---copy_out2--> (Copy)
  // ---output-->
  const uint32_t input_id = 0;
  const uint32_t copy_out1 = 1;
  const uint32_t copy_out2 = 2;
  const uint32_t output_id = 3;
  const std::vector<size_t> dims = {1, 2, 3, 4};
  RuntimeTester tester(4);
  tester.AddInputTensorF32(dims, input_id)
      .AddDynamicTensorF32(dims, copy_out1)
      .AddDynamicTensorF32(dims, copy_out2)
      .AddOutputTensorF32(dims, output_id)
      .AddCopy(input_id, copy_out1)
      .AddCopy(copy_out1, copy_out2)
      .AddCopy(copy_out2, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 3);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 1);
  EXPECT_EQ(unoptimized_output, optimized_output);

  const xnn_node* copy_node = tester.Node(0);
  ASSERT_EQ(copy_node->type, xnn_node_type_copy);
  EXPECT_EQ(copy_node->inputs[0], input_id);
  EXPECT_EQ(copy_node->outputs[0], output_id);
}

TEST(UNARY_QUANTIZED_TO_LUT, negate_abs) {
  // Create the subgraph -|x|, quantized.
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  const uint32_t abs_input_id = 2;
  const TensorShape dims = {2, 4, 32};  // 256 elements.
  RuntimeTester tester(3);
  using quint8 = xnnpack::quantized<uint8_t>;
  xnn_quantization_params quantization = {128, 1.0f};
  xnn_quantization_params abs_quantization = {0, 1.0f};
  xnnpack::Buffer<quint8> input_data(dims.NumElements());
  std::iota(input_data.begin(), input_data.end(), 0);
  tester
      .AddInputTensor<quint8>(dims, input_data.data(), quantization,
                              input_id)
      .AddOutputTensor<quint8>(dims, quantization,
                               output_id)
      .AddDynamicTensor<quint8>(dims, abs_input_id, abs_quantization)
      .AddUnary(xnn_unary_abs, nullptr, input_id, abs_input_id)
      .AddUnary(xnn_unary_negate, nullptr, abs_input_id, output_id);

  xnnpack::Buffer<quint8> unoptimized_output =
      tester.RunWithoutFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<quint8> optimized_output = tester.RunWithFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 1);

  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(unoptimized_output[i] - 128, -std::abs(i - 128));
    EXPECT_EQ(optimized_output[i] - 128, -std::abs(i - 128));
  }
}

TEST(UNARY_QUANTIZED_TO_LUT, cant_fuse_input) {
  // Create the subgraph -|x| with a float -> quantized conversion of the input.
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  const uint32_t quantized_input_id = 2;
  const uint32_t abs_input_id = 3;
  const TensorShape dims = {2, 4, 32};  // 256 elements.
  RuntimeTester tester(4);
  using quint8 = xnnpack::quantized<uint8_t>;
  xnn_quantization_params quantization = {128, 1.0f};
  xnn_quantization_params abs_quantization = {0, 1.0f};
  xnnpack::Buffer<float> input_data(dims.NumElements());
  std::iota(input_data.begin(), input_data.end(), -128.0f);
  tester.AddInputTensor<float>(dims, input_data.data(), input_id)
      .AddOutputTensor<quint8>(dims, quantization, output_id)
      .AddDynamicTensor<quint8>(dims, quantized_input_id, quantization)
      .AddDynamicTensor<quint8>(dims, abs_input_id, abs_quantization)
      .AddUnary(xnn_unary_convert, nullptr, input_id, quantized_input_id)
      .AddUnary(xnn_unary_abs, nullptr, quantized_input_id, abs_input_id)
      .AddUnary(xnn_unary_negate, nullptr, abs_input_id, output_id);

  xnnpack::Buffer<quint8> unoptimized_output =
      tester.RunWithoutFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 3);

  xnnpack::Buffer<quint8> optimized_output = tester.RunWithFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 2);

  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(unoptimized_output[i] - 128, -std::abs(i - 128));
    EXPECT_EQ(optimized_output[i] - 128, -std::abs(i - 128));
  }
}

TEST(UNARY_QUANTIZED_TO_LUT, cant_fuse_output) {
  // Create the subgraph -|x| with a quantized -> float conversion of the
  // output.
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  const uint32_t abs_input_id = 2;
  const uint32_t quantized_output_id = 3;
  const TensorShape dims = {2, 4, 32};  // 256 elements.
  RuntimeTester tester(4);
  using quint8 = xnnpack::quantized<uint8_t>;
  xnn_quantization_params quantization = {128, 1.0f};
  xnn_quantization_params abs_quantization = {0, 1.0f};
  xnnpack::Buffer<quint8> input_data(dims.NumElements());
  std::iota(input_data.begin(), input_data.end(), 0);
  tester.AddInputTensor<quint8>(dims, input_data.data(), quantization, input_id)
      .AddOutputTensor<float>(dims, output_id)
      .AddDynamicTensor<quint8>(dims, abs_input_id, abs_quantization)
      .AddDynamicTensor<quint8>(dims, quantized_output_id, quantization)
      .AddUnary(xnn_unary_abs, nullptr, input_id, abs_input_id)
      .AddUnary(xnn_unary_negate, nullptr, abs_input_id, quantized_output_id)
      .AddUnary(xnn_unary_convert, nullptr, quantized_output_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 3);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  EXPECT_EQ(tester.NumOperators(), 2);

  for (int i = 0; i < 256; ++i) {
    EXPECT_EQ(unoptimized_output[i], -std::abs(i - 128));
    EXPECT_EQ(optimized_output[i], -std::abs(i - 128));
  }
}

TEST(UNARY_QUANTIZED_TO_LUT, softsign) {
  // Create the subgraph x/(1 + |x|), quantized.
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  const uint32_t one_id = 2;
  const uint32_t abs_input_id = 3;
  const uint32_t abs_input_plus_one_id = 4;
  const TensorShape dims = {2, 4, 32};  // 256 elements.
  RuntimeTester tester(5);
  using quint8 = xnnpack::quantized<uint8_t>;
  quint8 one = {255};
  xnn_quantization_params input_quantization = {128, 1.0f};
  xnn_quantization_params output_quantization = {0, 1.0f / 256.0f};
  xnnpack::Buffer<quint8> input_data(dims.NumElements());
  std::iota(input_data.begin(), input_data.end(), 0);
  tester
      .AddInputTensor<quint8>(dims, input_data.data(), input_quantization,
                              input_id)
      .AddOutputTensor<quint8>(dims, output_quantization, output_id)
      .AddStaticTensor<quint8>({1}, one_id, &one, output_quantization)
      .AddDynamicTensor<quint8>(dims, abs_input_id, input_quantization)
      .AddDynamicTensor<quint8>(dims, abs_input_plus_one_id, input_quantization)
      .AddUnary(xnn_unary_abs, nullptr, input_id, abs_input_id)
      .AddBinary(xnn_binary_add, nullptr, abs_input_id, one_id,
                 abs_input_plus_one_id)
      .AddBinary(xnn_binary_divide, nullptr, input_id, abs_input_plus_one_id,
                 output_id);

  xnnpack::Buffer<quint8> unoptimized_output =
      tester.RunWithoutFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 3);

  xnnpack::Buffer<quint8> optimized_output = tester.RunWithFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 1);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(UNARY_QUANTIZED_TO_LUT, softplus) {
  // Create the subgraph log(1 + exp(x)), where the input and output are
  // quantized, but the computation is performed in floats.
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  const uint32_t one_id = 2;
  const uint32_t input_float = 3;
  const uint32_t output_float = 4;
  const uint32_t exp_input = 5;
  const uint32_t one_plus_exp_input = 6;
  const TensorShape dims = {2, 4, 32};  // 256 elements.
  RuntimeTester tester(7);
  using quint8 = xnnpack::quantized<uint8_t>;
  float one = {1.0f};
  xnn_quantization_params input_quantization = {128, 1.0f};
  xnn_quantization_params output_quantization = {0, 1.0f / 256.0f};
  xnnpack::Buffer<quint8> input_data(dims.NumElements());
  std::iota(input_data.begin(), input_data.end(), 0);
  tester
      .AddInputTensor<quint8>(dims, input_data.data(), input_quantization,
                              input_id)
      .AddOutputTensor<quint8>(dims, output_quantization,
                               output_id)
      .AddStaticTensor<float>({1}, one_id, &one, output_quantization)
      .AddDynamicTensor<float>(dims, input_float, input_quantization)
      .AddDynamicTensor<float>(dims, output_float, output_quantization)
      .AddDynamicTensor<float>(dims, exp_input, output_quantization)
      .AddDynamicTensor<float>(dims, one_plus_exp_input, output_quantization)
      .AddUnary(xnn_unary_convert, nullptr, input_id, input_float)
      .AddUnary(xnn_unary_exp, nullptr, input_float, exp_input)
      .AddBinary(xnn_binary_add, nullptr, exp_input, one_id, one_plus_exp_input)
      .AddUnary(xnn_unary_log, nullptr, one_plus_exp_input, output_float)
      .AddUnary(xnn_unary_convert, nullptr, output_float, output_id);

  xnnpack::Buffer<quint8> unoptimized_output =
      tester.RunWithoutFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 5);

  xnnpack::Buffer<quint8> optimized_output = tester.RunWithFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 1);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(UNARY_QUANTIZED_TO_LUT, binary_first) {
  // Create the subgraph |x - 1|, quantized.
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  const uint32_t one_id = 2;
  const uint32_t sub_id = 3;
  const TensorShape dims = {2, 4, 32};  // 256 elements.
  RuntimeTester tester(4);
  using quint8 = xnnpack::quantized<uint8_t>;
  quint8 one = {255};
  xnn_quantization_params input_quantization = {128, 1.0f};
  xnn_quantization_params output_quantization = {0, 1.0f / 256.0f};
  xnnpack::Buffer<quint8> input_data(dims.NumElements());
  std::iota(input_data.begin(), input_data.end(), 0);
  tester
      .AddInputTensor<quint8>(dims, input_data.data(), input_quantization,
                              input_id)
      .AddOutputTensor<quint8>(dims, output_quantization,
                               output_id)
      .AddStaticTensor<quint8>({1}, one_id, &one, output_quantization)
      .AddDynamicTensor<quint8>(dims, sub_id, input_quantization)
      .AddBinary(xnn_binary_add, nullptr, input_id, one_id, sub_id)
      .AddUnary(xnn_unary_abs, nullptr, sub_id, output_id);

  xnnpack::Buffer<quint8> unoptimized_output =
      tester.RunWithoutFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<quint8> optimized_output = tester.RunWithFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 1);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(COPY_THEN_BINARY_WITH_REPEATED_INPUT, fusion) {
  // add(y, y) with y = copy(x): the Copy is fused downstream and both inputs
  // of the add have to be rewritten to x, since the Copy's output value is
  // cleared.
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  const uint32_t copy_output_id = 2;
  const TensorShape dims = {2, 4};
  RuntimeTester tester(3);
  tester.AddInputTensorF32(dims, input_id)
      .AddDynamicTensorF32(dims, copy_output_id)
      .AddOutputTensorF32(dims, output_id)
      .AddCopy(input_id, copy_output_id)
      .AddBinary(xnn_binary_add, nullptr, copy_output_id, copy_output_id,
                 output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 1);
  const xnn_node* add_node = nullptr;
  for (size_t i = 0; i < tester.NumNodes(); i++) {
    if (tester.Node(i)->type == xnn_node_type_binary_elementwise) {
      add_node = tester.Node(i);
    }
  }
  ASSERT_NE(add_node, nullptr);
  ASSERT_EQ(add_node->inputs[0], input_id);
  ASSERT_EQ(add_node->inputs[1], input_id);
  ASSERT_EQ(unoptimized_output, optimized_output);
}

TEST(UNARY_QUANTIZED_TO_LUT, binary_not_unary) {
  // Create the subgraph x + max(x, y)
  const uint32_t x_id = 0;
  const uint32_t y_id = 1;
  const uint32_t output_id = 2;
  const uint32_t max_id = 3;
  const TensorShape dims = {2, 4, 32};  // 256 elements.
  RuntimeTester tester(4);
  using quint8 = xnnpack::quantized<uint8_t>;
  xnn_quantization_params input_quantization = {128, 1.0f};
  xnn_quantization_params output_quantization = {128, 1.0f};
  xnnpack::Buffer<quint8> x_data(dims.NumElements());
  xnnpack::Buffer<quint8> y_data(dims.NumElements());
  std::iota(x_data.begin(), x_data.end(), 0);
  std::iota(y_data.begin(), y_data.end(), 3);
  tester.AddInputTensor<quint8>(dims, x_data.data(), input_quantization, x_id)
      .AddInputTensor<quint8>(dims, y_data.data(), input_quantization, y_id)
      .AddOutputTensor<quint8>(dims, output_quantization, output_id)
      .AddDynamicTensor<quint8>(dims, max_id, input_quantization)
      .AddBinary(xnn_binary_maximum, nullptr, x_id, y_id, max_id)
      .AddBinary(xnn_binary_add, nullptr, x_id, max_id, output_id);

  xnnpack::Buffer<quint8> unoptimized_output =
      tester.RunWithoutFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<quint8> optimized_output = tester.RunWithFusion<quint8>();
  EXPECT_EQ(tester.NumOperators(), 2);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(SUBGRAPH_CLEAN_UP, oom_returns_error) {
  struct FailOnSizeAllocatorGuard {
    explicit FailOnSizeAllocatorGuard(size_t fail_size)
        : fail_size_(fail_size), saved_allocator_(xnn_params.allocator) {
      xnn_params.allocator.context = this;
      xnn_params.allocator.allocate = &Allocate;
      xnn_params.allocator.reallocate = &Reallocate;
      xnn_params.allocator.deallocate = &Deallocate;
      xnn_params.allocator.aligned_allocate = &AlignedAllocate;
      xnn_params.allocator.aligned_deallocate = &AlignedDeallocate;
    }
    ~FailOnSizeAllocatorGuard() { xnn_params.allocator = saved_allocator_; }
    FailOnSizeAllocatorGuard(const FailOnSizeAllocatorGuard&) = delete;
    FailOnSizeAllocatorGuard& operator=(const FailOnSizeAllocatorGuard&) =
        delete;
    FailOnSizeAllocatorGuard(FailOnSizeAllocatorGuard&&) = delete;
    FailOnSizeAllocatorGuard& operator=(FailOnSizeAllocatorGuard&&) = delete;

    static void* Allocate(void* context, size_t size) {
      auto* self = static_cast<FailOnSizeAllocatorGuard*>(context);
      if (size == self->fail_size_) {
        self->failed_ = true;
        return nullptr;
      }
      return self->saved_allocator_.allocate(self->saved_allocator_.context,
                                             size);
    }
    static void* Reallocate(void* context, void* pointer, size_t size) {
      auto* self = static_cast<FailOnSizeAllocatorGuard*>(context);
      return self->saved_allocator_.reallocate(self->saved_allocator_.context,
                                               pointer, size);
    }
    static void Deallocate(void* context, void* pointer) {
      auto* self = static_cast<FailOnSizeAllocatorGuard*>(context);
      self->saved_allocator_.deallocate(self->saved_allocator_.context,
                                        pointer);
    }
    static void* AlignedAllocate(void* context, size_t alignment, size_t size) {
      auto* self = static_cast<FailOnSizeAllocatorGuard*>(context);
      return self->saved_allocator_.aligned_allocate(
          self->saved_allocator_.context, alignment, size);
    }
    static void AlignedDeallocate(void* context, void* pointer) {
      auto* self = static_cast<FailOnSizeAllocatorGuard*>(context);
      self->saved_allocator_.aligned_deallocate(self->saved_allocator_.context,
                                                pointer);
    }

    size_t fail_size_;
    bool failed_ = false;
    struct xnn_allocator saved_allocator_;
  };

  SubgraphTester empty_tester(0);
  EXPECT_EQ(xnn_subgraph_clean_up(empty_tester.Subgraph()), xnn_status_success);

  SubgraphTester tester(3);
  tester.AddInputTensorF32({1, 16, 16, 4}, 0)
      .AddDynamicTensorF32({1, 16, 16, 4}, 1)
      .AddOutputTensorF32({1, 16, 16, 4}, 2)
      .AddMaxPooling2D(0, 0, 0, 0, 3, 3, 1, 1, 1, 1, 0, 1,
                       XNN_FLAG_TENSORFLOW_SAME_PADDING)
      .AddUnary(xnn_unary_abs, nullptr, 1, 2);

  // xnn_subgraph_clean_up allocates scratch for 2 nodes and 3 values.
  const size_t cleanup_scratch_size = 2 * sizeof(uint32_t) + 3 * sizeof(bool);
  {
    FailOnSizeAllocatorGuard guard(cleanup_scratch_size);
    EXPECT_EQ(xnn_subgraph_clean_up(tester.Subgraph()),
              xnn_status_out_of_memory);
    EXPECT_TRUE(guard.failed_);

    guard.failed_ = false;
    EXPECT_EQ(xnn_subgraph_optimize(tester.Subgraph(), /*flags=*/0),
              xnn_status_out_of_memory);
    EXPECT_TRUE(guard.failed_);
  }
  EXPECT_EQ(xnn_subgraph_optimize(tester.Subgraph(), /*flags=*/0),
            xnn_status_success);
}

TEST(SEPARABLE_MAX_POOLING_2D, large_kernel_horizontal_first) {
  RuntimeTester tester(2);
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  tester.AddInputTensorF32({1, 16, 16, 7}, input_id)
      .AddOutputTensorF32({1, 11, 11, 7}, output_id)
      .AddMaxPooling2D(/*input_padding_top=*/1, /*input_padding_right=*/3,
                       /*input_padding_bottom=*/2, /*input_padding_left=*/0,
                       /*pooling_height=*/5, /*pooling_width=*/5,
                       /*stride_height=*/1, /*stride_width=*/1,
                       /*dilation_height=*/2, /*dilation_width=*/2, input_id,
                       output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 1);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  ASSERT_EQ(tester.Node(0)->type, xnn_node_type_max_pooling_2d);
  ASSERT_EQ(tester.Node(1)->type, xnn_node_type_max_pooling_2d);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.pooling_height, 1);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.pooling_width, 5);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.padding_top, 0);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.padding_right, 3);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.padding_bottom, 0);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.padding_left, 0);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.dilation_height, 1);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.dilation_width, 2);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.pooling_height, 5);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.pooling_width, 1);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.padding_top, 1);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.padding_right, 0);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.padding_bottom, 2);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.padding_left, 0);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.dilation_height, 2);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.dilation_width, 1);
  EXPECT_EQ(tester.Node(0)->outputs[0], tester.Node(1)->inputs[0]);
  EXPECT_EQ(tester.Node(1)->outputs[0], output_id);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(SEPARABLE_MAX_POOLING_2D, vertical_first_when_stride_h_gt_stride_w) {
  RuntimeTester tester(2);
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  tester.AddInputTensorF32({1, 20, 16, 5}, input_id)
      .AddOutputTensorF32({1, 10, 16, 5}, output_id)
      .AddMaxPooling2D(/*input_padding_top=*/0, /*input_padding_right=*/0,
                       /*input_padding_bottom=*/0, /*input_padding_left=*/0,
                       /*pooling_height=*/5, /*pooling_width=*/5,
                       /*stride_height=*/2, /*stride_width=*/1,
                       /*dilation_height=*/1, /*dilation_width=*/2, input_id,
                       output_id, XNN_FLAG_TENSORFLOW_SAME_PADDING);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 1);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.pooling_height, 5);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.pooling_width, 1);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.stride_height, 2);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.stride_width, 1);
  EXPECT_EQ(tester.Node(0)->flags, XNN_FLAG_TENSORFLOW_SAME_PADDING);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.pooling_height, 1);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.pooling_width, 5);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.stride_height, 1);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.stride_width, 1);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.dilation_width, 2);
  EXPECT_EQ(tester.Node(1)->flags, XNN_FLAG_TENSORFLOW_SAME_PADDING);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(SEPARABLE_MAX_POOLING_2D, small_kernel_not_decomposed) {
  for (uint32_t k : {3u, 4u}) {
    RuntimeTester tester(2);
    tester.AddInputTensorF32({1, 12, 12, 4}, 0)
        .AddOutputTensorF32({1, 12, 12, 4}, 1)
        .AddMaxPooling2D(0, 0, 0, 0, k, k, 1, 1, 1, 1, 0, 1,
                         XNN_FLAG_TENSORFLOW_SAME_PADDING);
    tester.RunWithFusion<float>();
    EXPECT_EQ(tester.NumOperators(), 1);
  }
}

TEST(SEPARABLE_POOLING_2D, high_stride_ratio_not_decomposed) {
  for (uint32_t stride : {2u, 5u}) {
    RuntimeTester max_tester(2);
    max_tester.AddInputTensorF32({1, 20, 20, 4}, 0)
        .AddOutputTensorF32({1, 20 / stride, 20 / stride, 4}, 1)
        .AddMaxPooling2D(0, 0, 0, 0, 5, 5, stride, stride, 1, 1, 0, 1,
                         XNN_FLAG_TENSORFLOW_SAME_PADDING);
    max_tester.RunWithFusion<float>();
    EXPECT_EQ(max_tester.NumOperators(), 1);

    RuntimeTester avg_tester(2);
    avg_tester.AddInputTensorF32({1, 20, 20, 4}, 0)
        .AddOutputTensorF32({1, 20 / stride, 20 / stride, 4}, 1)
        .AddAveragePooling2D(0, 0, 0, 0, 5, 5, stride, stride, 0, 1,
                             XNN_FLAG_TENSORFLOW_SAME_PADDING);
    avg_tester.RunWithFusion<float>();
    EXPECT_EQ(avg_tester.NumOperators(), 1);
  }

  RuntimeTester large_stride_win(2);
  large_stride_win.AddInputTensorF32({1, 20, 20, 4}, 0)
      .AddOutputTensorF32({1, 10, 10, 4}, 1)
      .AddMaxPooling2D(0, 0, 0, 0, 7, 7, 2, 2, 1, 1, 0, 1,
                       XNN_FLAG_TENSORFLOW_SAME_PADDING);
  xnnpack::Buffer<float> unopt = large_stride_win.RunWithoutFusion<float>();
  ASSERT_EQ(large_stride_win.NumOperators(), 1);
  xnnpack::Buffer<float> opt = large_stride_win.RunWithFusion<float>();
  EXPECT_EQ(large_stride_win.NumOperators(), 2);
  EXPECT_EQ(unopt, opt);
}

TEST(SEPARABLE_MAX_POOLING_2D_THEN_CLAMP, clamp_only_on_second_pass) {
  RuntimeTester tester(3);
  const float output_min = -0.25f;
  const float output_max = 0.25f;
  const uint32_t input_id = 0;
  const uint32_t intermediate_id = 1;
  const uint32_t output_id = 2;
  tester.AddInputTensorF32({1, 18, 18, 5}, input_id)
      .AddDynamicTensorF32({1, 18, 18, 5}, intermediate_id)
      .AddOutputTensorF32({1, 18, 18, 5}, output_id)
      .AddMaxPooling2D(0, 0, 0, 0, 9, 9, 1, 1, 1, 1, input_id, intermediate_id,
                       XNN_FLAG_TENSORFLOW_SAME_PADDING)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  EXPECT_EQ(tester.Node(0)->type, xnn_node_type_max_pooling_2d);
  EXPECT_EQ(tester.Node(1)->type, xnn_node_type_max_pooling_2d);
  EXPECT_EQ(tester.Node(0)->activation.output_min,
            -std::numeric_limits<float>::infinity());
  EXPECT_EQ(tester.Node(0)->activation.output_max,
            std::numeric_limits<float>::infinity());
  EXPECT_EQ(tester.Node(1)->activation.output_min, output_min);
  EXPECT_EQ(tester.Node(1)->activation.output_max, output_max);
  EXPECT_EQ(tester.Node(1)->outputs[0], output_id);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(SEPARABLE_MAX_POOLING_2D, quantized_qs8_and_qu8) {
  {
    using qint8 = xnnpack::quantized<int8_t>;
    RuntimeTester tester(2);
    const TensorShape dims = {1, 16, 16, 11};
    xnn_quantization_params quantization = {0, 0.5f};
    xnnpack::Buffer<qint8> input_data(dims.NumElements());
    for (size_t i = 0; i < input_data.size(); ++i) {
      input_data[i] = static_cast<int8_t>((i * 37) % 251 - 125);
    }
    tester.AddInputTensor<qint8>(dims, input_data.data(), quantization, 0)
        .AddOutputTensor<qint8>(dims, quantization, 1)
        .AddMaxPooling2D(0, 0, 0, 0, 9, 9, 1, 1, 1, 1, 0, 1,
                         XNN_FLAG_TENSORFLOW_SAME_PADDING);

    xnnpack::Buffer<qint8> unoptimized = tester.RunWithoutFusion<qint8>();
    ASSERT_EQ(tester.NumOperators(), 1);
    xnnpack::Buffer<qint8> optimized = tester.RunWithFusion<qint8>();
    ASSERT_EQ(tester.NumOperators(), 2);
    EXPECT_EQ(unoptimized, optimized);
  }
  {
    using quint8 = xnnpack::quantized<uint8_t>;
    RuntimeTester tester(2);
    const TensorShape dims = {1, 16, 16, 11};
    xnn_quantization_params quantization = {128, 0.5f};
    xnnpack::Buffer<quint8> input_data(dims.NumElements());
    for (size_t i = 0; i < input_data.size(); ++i) {
      input_data[i] = static_cast<uint8_t>((i * 53) % 256);
    }
    tester.AddInputTensor<quint8>(dims, input_data.data(), quantization, 0)
        .AddOutputTensor<quint8>(dims, quantization, 1)
        .AddMaxPooling2D(0, 0, 0, 0, 9, 9, 1, 1, 1, 1, 0, 1,
                         XNN_FLAG_TENSORFLOW_SAME_PADDING);

    xnnpack::Buffer<quint8> unoptimized = tester.RunWithoutFusion<quint8>();
    ASSERT_EQ(tester.NumOperators(), 1);
    xnnpack::Buffer<quint8> optimized = tester.RunWithFusion<quint8>();
    ASSERT_EQ(tester.NumOperators(), 2);
    EXPECT_EQ(unoptimized, optimized);
  }
}

TEST(SEPARABLE_AVERAGE_POOLING_2D_THEN_CLAMP, clamp_only_on_second_pass) {
  RuntimeTester tester(3);
  const float output_min = -0.1f;
  const float output_max = 0.2f;
  const uint32_t input_id = 0;
  const uint32_t intermediate_id = 1;
  const uint32_t output_id = 2;
  tester.AddInputTensorF32({1, 18, 18, 7}, input_id)
      .AddDynamicTensorF32({1, 18, 18, 7}, intermediate_id)
      .AddOutputTensorF32({1, 18, 18, 7}, output_id)
      .AddAveragePooling2D(0, 0, 0, 0, 7, 7, 1, 1, input_id, intermediate_id,
                           XNN_FLAG_TENSORFLOW_SAME_PADDING)
      .AddClamp(output_min, output_max, intermediate_id, output_id);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);

  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  EXPECT_EQ(tester.Node(0)->type, xnn_node_type_average_pooling_2d);
  EXPECT_EQ(tester.Node(1)->type, xnn_node_type_average_pooling_2d);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.pooling_height, 1);
  EXPECT_EQ(tester.Node(0)->params.pooling_2d.pooling_width, 7);
  EXPECT_EQ(tester.Node(0)->activation.output_min,
            -std::numeric_limits<float>::infinity());
  EXPECT_EQ(tester.Node(0)->activation.output_max,
            std::numeric_limits<float>::infinity());
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.pooling_height, 7);
  EXPECT_EQ(tester.Node(1)->params.pooling_2d.pooling_width, 1);
  EXPECT_EQ(tester.Node(1)->activation.output_min, output_min);
  EXPECT_EQ(tester.Node(1)->activation.output_max, output_max);
  EXPECT_EQ(tester.Node(1)->outputs[0], output_id);
  ASSERT_EQ(unoptimized_output.size(), optimized_output.size());
  for (size_t i = 0; i < unoptimized_output.size(); ++i) {
    EXPECT_NEAR(unoptimized_output[i], optimized_output[i], 1e-5f);
  }
}

TEST(SEPARABLE_AVERAGE_POOLING_2D, slow_consistent_arithmetic_disables) {
  RuntimeTester tester(2);
  tester.AddInputTensorF32({1, 16, 16, 4}, 0)
      .AddOutputTensorF32({1, 16, 16, 4}, 1)
      .AddAveragePooling2D(0, 0, 0, 0, 5, 5, 1, 1, 0, 1,
                           XNN_FLAG_TENSORFLOW_SAME_PADDING);
  tester.CreateRuntime(XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC);
  EXPECT_EQ(tester.NumOperators(), 1);
}

TEST(SEPARABLE_AVERAGE_POOLING_2D, quantized_not_decomposed) {
  {
    using qint8 = xnnpack::quantized<int8_t>;
    RuntimeTester tester(2);
    const TensorShape dims = {1, 16, 16, 7};
    xnn_quantization_params quantization = {0, 0.5f};
    xnnpack::Buffer<qint8> input_data(dims.NumElements());
    std::iota(input_data.begin(), input_data.end(), -64);
    tester.AddInputTensor<qint8>(dims, input_data.data(), quantization, 0)
        .AddOutputTensor<qint8>(dims, quantization, 1)
        .AddAveragePooling2D(0, 0, 0, 0, 9, 9, 1, 1, 0, 1,
                             XNN_FLAG_TENSORFLOW_SAME_PADDING);
    tester.RunWithFusion<qint8>();
    EXPECT_EQ(tester.NumOperators(), 1);
  }
  {
    using quint8 = xnnpack::quantized<uint8_t>;
    RuntimeTester tester(2);
    const TensorShape dims = {1, 16, 16, 7};
    xnn_quantization_params quantization = {128, 0.5f};
    xnnpack::Buffer<quint8> input_data(dims.NumElements());
    std::iota(input_data.begin(), input_data.end(), 0);
    tester.AddInputTensor<quint8>(dims, input_data.data(), quantization, 0)
        .AddOutputTensor<quint8>(dims, quantization, 1)
        .AddAveragePooling2D(0, 0, 0, 0, 9, 9, 1, 1, 0, 1,
                             XNN_FLAG_TENSORFLOW_SAME_PADDING);
    tester.RunWithFusion<quint8>();
    EXPECT_EQ(tester.NumOperators(), 1);
  }
}

TEST(SEPARABLE_AVERAGE_POOLING_2D, one_axis_padding_not_decomposed) {
  RuntimeTester tester(2);
  tester.AddInputTensorF32({1, 3, 3, 4}, 0)
      .AddOutputTensorF32({1, 3, 1, 4}, 1)
      .AddAveragePooling2D(/*input_padding_top=*/2, /*input_padding_right=*/0,
                           /*input_padding_bottom=*/2, /*input_padding_left=*/0,
                           /*pooling_height=*/5, /*pooling_width=*/5,
                           /*stride_height=*/1, /*stride_width=*/1, 0, 1);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 1);
  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 1);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(SEPARABLE_MAX_POOLING_2D, padding_ge_kernel_size_matches_2d) {
  RuntimeTester tester(2);
  tester.AddInputTensorF32({1, 6, 6, 4}, 0)
      .AddOutputTensorF32({1, 12, 12, 4}, 1)
      .AddMaxPooling2D(/*input_padding_top=*/5, /*input_padding_right=*/5,
                       /*input_padding_bottom=*/5, /*input_padding_left=*/5,
                       /*pooling_height=*/5, /*pooling_width=*/5,
                       /*stride_height=*/1, /*stride_width=*/1,
                       /*dilation_height=*/1, /*dilation_width=*/1, 0, 1);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 1);
  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  EXPECT_EQ(unoptimized_output, optimized_output);
}

TEST(SEPARABLE_AVERAGE_POOLING_2D, padding_ge_kernel_size_matches_2d) {
  RuntimeTester tester(2);
  tester.AddInputTensorF32({1, 6, 6, 4}, 0)
      .AddOutputTensorF32({1, 12, 12, 4}, 1)
      .AddAveragePooling2D(/*input_padding_top=*/5, /*input_padding_right=*/5,
                           /*input_padding_bottom=*/5, /*input_padding_left=*/5,
                           /*pooling_height=*/5, /*pooling_width=*/5,
                           /*stride_height=*/1, /*stride_width=*/1, 0, 1);

  xnnpack::Buffer<float> unoptimized_output = tester.RunWithoutFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 1);
  xnnpack::Buffer<float> optimized_output = tester.RunWithFusion<float>();
  ASSERT_EQ(tester.NumOperators(), 2);
  ASSERT_EQ(unoptimized_output.size(), optimized_output.size());
  for (size_t i = 0; i < unoptimized_output.size(); ++i) {
    if (std::isnan(unoptimized_output[i])) {
      EXPECT_TRUE(std::isnan(optimized_output[i])) << "at index " << i;
    } else {
      EXPECT_NEAR(unoptimized_output[i], optimized_output[i], 1e-5f)
          << "at index " << i;
    }
  }
}

TEST(SEPARABLE_AVERAGE_POOLING_2D, global_and_small_output_not_decomposed) {
  // MobileNet v1 global average pooling: {1, 7, 7, 16}, 7x7 stride 2 VALID
  // (1 * 49 direct taps vs 7 * 7 + 1 * 7 = 56 separable taps).
  {
    RuntimeTester tester(2);
    tester.AddInputTensorF32({1, 7, 7, 16}, 0)
        .AddOutputTensorF32({1, 1, 1, 16}, 1)
        .AddAveragePooling2D(0, 0, 0, 0, 7, 7, 2, 2, 0, 1);
    xnnpack::Buffer<float> unopt = tester.RunWithoutFusion<float>();
    ASSERT_EQ(tester.NumOperators(), 1);
    xnnpack::Buffer<float> opt = tester.RunWithFusion<float>();
    EXPECT_EQ(tester.NumOperators(), 1);
    EXPECT_EQ(unopt, opt);
  }
  // MobileNet v3 large global average pooling: {1, 28, 28, 8}, 28x28 stride 1
  // VALID (1 * 784 direct taps vs 28 * 28 + 1 * 28 = 812 separable taps).
  {
    RuntimeTester tester(2);
    tester.AddInputTensorF32({1, 28, 28, 8}, 0)
        .AddOutputTensorF32({1, 1, 1, 8}, 1)
        .AddAveragePooling2D(0, 0, 0, 0, 28, 28, 1, 1, 0, 1);
    xnnpack::Buffer<float> unopt = tester.RunWithoutFusion<float>();
    ASSERT_EQ(tester.NumOperators(), 1);
    xnnpack::Buffer<float> opt = tester.RunWithFusion<float>();
    EXPECT_EQ(tester.NumOperators(), 1);
    EXPECT_EQ(unopt, opt);
  }
  // Small VALID output: {1, 9, 9, 8}, 5x5 stride 1 VALID -> 5x5 output
  // (5 * 25 = 125 direct taps vs 9 * 5 + 5 * 5 = 70 separable taps, < 2x).
  {
    RuntimeTester tester(2);
    tester.AddInputTensorF32({1, 9, 9, 8}, 0)
        .AddOutputTensorF32({1, 5, 5, 8}, 1)
        .AddAveragePooling2D(0, 0, 0, 0, 5, 5, 1, 1, 0, 1);
    tester.RunWithFusion<float>();
    EXPECT_EQ(tester.NumOperators(), 1);
  }
  // Larger VALID output: {1, 13, 13, 8}, 5x5 stride 1 VALID -> 9x9 output
  // (9 * 25 = 225 direct taps vs 13 * 5 + 9 * 5 = 110 separable taps, >= 2x).
  {
    RuntimeTester tester(2);
    tester.AddInputTensorF32({1, 13, 13, 8}, 0)
        .AddOutputTensorF32({1, 9, 9, 8}, 1)
        .AddAveragePooling2D(0, 0, 0, 0, 5, 5, 1, 1, 0, 1);
    xnnpack::Buffer<float> unopt = tester.RunWithoutFusion<float>();
    ASSERT_EQ(tester.NumOperators(), 1);
    xnnpack::Buffer<float> opt = tester.RunWithFusion<float>();
    EXPECT_EQ(tester.NumOperators(), 2);
    ASSERT_EQ(unopt.size(), opt.size());
    for (size_t i = 0; i < unopt.size(); ++i) {
      EXPECT_NEAR(unopt[i], opt[i], 1e-5f);
    }
  }
}

TEST(SEPARABLE_MAX_POOLING_2D, global_skipped_and_dynamic_spatial_decomposed) {
  // Static global max pooling: {1, 7, 7, 8}, 7x7 stride 1 VALID -> not
  // decomposed.
  {
    RuntimeTester tester(2);
    tester.AddInputTensorF32({1, 7, 7, 8}, 0)
        .AddOutputTensorF32({1, 1, 1, 8}, 1)
        .AddMaxPooling2D(0, 0, 0, 0, 7, 7, 1, 1, 1, 1, 0, 1);
    xnnpack::Buffer<float> unopt = tester.RunWithoutFusion<float>();
    ASSERT_EQ(tester.NumOperators(), 1);
    xnnpack::Buffer<float> opt = tester.RunWithFusion<float>();
    EXPECT_EQ(tester.NumOperators(), 1);
    EXPECT_EQ(unopt, opt);
  }
  // Dynamic spatial dimensions fall back to the stride-based tap estimate.
  {
    SubgraphTester tester(2);
    tester.AddInputTensorF32({1, 0, 0, 8}, 0)
        .AddOutputTensorF32({1, 0, 0, 8}, 1)
        .AddMaxPooling2D(0, 0, 0, 0, 5, 5, 1, 1, 1, 1, 0, 1,
                         XNN_FLAG_TENSORFLOW_SAME_PADDING);
    ASSERT_EQ(xnn_subgraph_optimize(tester.Subgraph(), /*flags=*/0),
              xnn_status_success);
    EXPECT_EQ(tester.Subgraph()->num_nodes, 2);
  }
}

}  // namespace xnnpack
