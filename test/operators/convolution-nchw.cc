// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/internal.h"
#include "test/operators/convolution-operator-tester.h"

#if XNN_PLATFORM_LINUX && XNN_HAS_MMAP
#include <sys/mman.h>
#endif

/**************************** Input validation ****************************/

TEST(CONVOLUTION_NCHW, conversion_buffer_size_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr size_t group_input_channels =
      std::numeric_limits<size_t>::max() / sizeof(float) + 17;
  constexpr size_t group_output_channels = 1;
  const std::array<uint16_t, 17> kernel{};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32_f16(
          0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, group_input_channels,
          group_output_channels, group_input_channels, group_output_channels,
          kernel.data(), nullptr, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW, kernel_element_count_overflow_at_groups) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr uint32_t groups = std::numeric_limits<uint32_t>::max();
  constexpr size_t group_input_channels =
      std::numeric_limits<size_t>::max() / groups + 1;
  const std::array<uint16_t, 1> kernel{{0x3c00}};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32_f16(
          0, 0, 0, 0, 1, 1, 1, 1, 1, 1, groups, group_input_channels, 1,
          group_input_channels, 1, kernel.data(), nullptr,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW, kernel_element_count_overflow_at_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr size_t group_input_channels =
      std::numeric_limits<size_t>::max() / 2 + 1;
  const std::array<uint16_t, 1> kernel{};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32_f16(
          0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, group_input_channels, 2,
          group_input_channels, 2, kernel.data(), nullptr,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW, kernel_element_count_overflow_at_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr size_t group_input_channels =
      std::numeric_limits<size_t>::max() / 2 + 1;
  const std::array<uint16_t, 1> kernel{};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32_f16(
          0, 0, 0, 0, 1, 2, 1, 1, 1, 1, 1, group_input_channels, 1,
          group_input_channels, 1, kernel.data(), nullptr,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW, kernel_element_count_overflow_at_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr size_t group_input_channels =
      std::numeric_limits<size_t>::max() / 2 + 1;
  const std::array<uint16_t, 1> kernel{};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32_f16(
          0, 0, 0, 0, 2, 1, 1, 1, 1, 1, 1, group_input_channels, 1,
          group_input_channels, 1, kernel.data(), nullptr,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW, bias_element_count_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr uint32_t groups = std::numeric_limits<uint32_t>::max();
  constexpr size_t group_output_channels =
      std::numeric_limits<size_t>::max() / groups + 1;
  const std::array<uint16_t, 1> kernel{};
  const std::array<uint16_t, 1> bias{};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32_f16(
          0, 0, 0, 0, 1, 0, 1, 1, 1, 1, groups, 0,
          group_output_channels, 0, group_output_channels, kernel.data(),
          bias.data(), -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW, bias_conversion) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const std::array<uint16_t, 1> kernel{{0x3c00}};
  const std::array<uint16_t, 1> bias{{0x3c00}};
  const std::array<float, 1> input{{2.0f}};
  std::array<float, 1> output{{0.0f}};
  xnn_operator_t convolution_op = nullptr;

  const xnn_status status = xnn_create_convolution2d_nchw_f32_f16(
      0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, kernel.data(),
      bias.data(), -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(), 0, nullptr, &convolution_op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  EXPECT_EQ(xnn_status_success, status);
  ASSERT_NE(nullptr, convolution_op);
  size_t output_height = 0;
  size_t output_width = 0;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_convolution2d_nchw_f32(
                convolution_op, 1, 1, 1, &output_height, &output_width,
                nullptr));
  ASSERT_EQ(xnn_status_success,
            xnn_setup_convolution2d_nchw_f32(convolution_op, input.data(),
                                              output.data()));
  ASSERT_EQ(xnn_status_success,
            xnn_run_operator(convolution_op, nullptr /* threadpool */));
  EXPECT_FLOAT_EQ(3.0f, output[0]);
  xnn_delete_operator(convolution_op);
}

TEST(CONVOLUTION_NCHW, bias_conversion_size_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr size_t group_input_channels = 1;
  constexpr size_t group_output_channels =
      std::numeric_limits<size_t>::max() / sizeof(float) + 17;
  const std::array<uint16_t, 1> kernel{};
  const std::array<uint16_t, 17> bias{};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32_f16(
          0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, group_input_channels,
          group_output_channels, group_input_channels, group_output_channels,
          kernel.data(), bias.data(), -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW_F16, fp32_static_biases_invalid_zero_groups) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const std::array<uint16_t, 1> kernel{{0x3c00}};
  const std::array<float, 1> bias{{1.0f}};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f16(
          0, 0, 0, 0, 1, 1, 1, 1, 1, 1, /*groups=*/0, 1, 1, 1, 1, kernel.data(),
          bias.data(), -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), XNN_FLAG_FP32_STATIC_BIASES,
          nullptr, &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW_F16, fp32_static_biases) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const std::array<uint16_t, 1> kernel{{0x3c00}};  // 1.0
  const std::array<float, 1> bias{{1.5f}};
  const std::array<uint16_t, 1> input{{0x4000}};  // 2.0
  std::array<uint16_t, 1> output{{0}};
  xnn_operator_t convolution_op = nullptr;

  const xnn_status status = xnn_create_convolution2d_nchw_f16(
      0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, kernel.data(), bias.data(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(), XNN_FLAG_FP32_STATIC_BIASES,
      nullptr, &convolution_op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  ASSERT_NE(nullptr, convolution_op);
  size_t output_height = 0;
  size_t output_width = 0;
  ASSERT_EQ(xnn_status_success, xnn_reshape_convolution2d_nchw_f16(
                                    convolution_op, 1, 1, 1, &output_height,
                                    &output_width, nullptr));
  ASSERT_EQ(xnn_status_success,
            xnn_setup_convolution2d_nchw_f16(convolution_op, input.data(),
                                             output.data()));
  ASSERT_EQ(xnn_status_success,
            xnn_run_operator(convolution_op, nullptr /* threadpool */));
  EXPECT_EQ(0x4300, output[0]);  // 3.5 in fp16
  xnn_delete_operator(convolution_op);
}

/**************************** SPMM path ****************************/

TEST(CONVOLUTION_NCHW_F16, kernel_1x1) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, kernel_1x1_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, kernel_1x1_zero_weights_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, kernel_1x1_varying_input_height_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
        .input_size(input_height, 37)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, kernel_1x1_varying_input_width_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
        .input_size(27, input_width)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16,
     kernel_1x1_varying_input_channels_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_channels = 1; input_channels <= 16; input_channels *= 4) {
    ConvolutionOperatorTester()
        .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
        .input_size(27, 37)
        .kernel_size(1, 1)
        .group_input_channels(input_channels)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16,
     kernel_1x1_varying_output_channels_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t output_channels = 1; output_channels < 19; output_channels *= 2) {
    ConvolutionOperatorTester()
        .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
        .input_size(27, 37)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(output_channels)
        .sparsity(0.5f)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, kernel_1x1_with_qmin_with_fp32_weights) {
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, kernel_1x1_with_qmax_with_fp32_weights) {
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, kernel_1x1_without_bias_with_fp32_weights) {
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF16();
}

// Weights cache is not supported for SPMM microkernel, add a test here, but
// skip the assertions.
TEST(CONVOLUTION_NCHW_F16, weights_cache_1x1_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .use_weights_cache(true)
      .TestNCHWxF16();
}

/**************************** SPMM path, batched ****************************/

TEST(CONVOLUTION_NCHW_F16, batched_1x1_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_1x1_zero_weights_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_1x1_varying_input_height_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_1x1_varying_input_width_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16,
     batched_1x1_varying_input_channels_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_channels = 1; input_channels <= 16; input_channels *= 4) {
    ConvolutionOperatorTester()
        .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(1, 1)
        .group_input_channels(input_channels)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16,
     batched_1x1_varying_output_channels_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t output_channels = 1; output_channels < 19; output_channels *= 2) {
    ConvolutionOperatorTester()
        .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(output_channels)
        .sparsity(0.5f)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_1x1_with_input_stride_with_fp32_weights) {
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .input_channel_stride(25)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_1x1_with_output_stride_with_fp32_weights) {
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .output_channel_stride(21)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_1x1_with_qmin_with_fp32_weights) {
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_1x1_with_qmax_with_fp32_weights) {
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_1x1_without_bias_with_fp32_weights) {
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF16();
}

/**************************** DConv 3x3c3s2 HWC->CHW path
 * ****************************/

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, kernel_3x3c3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, kernel_3x3c3s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, kernel_3x3c3s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(19)
        .force_nhwc_input(true)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, kernel_3x3c3s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(19)
        .force_nhwc_input(true)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, kernel_3x3c3s2_varying_output_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t output_channels = 1; output_channels < 19; output_channels *= 2) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(output_channels)
        .force_nhwc_input(true)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, kernel_3x3c3s2_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, kernel_3x3c3s2_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, kernel_3x3c3s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, weights_cache_3x3c3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .use_weights_cache(true)
      .TestNCHWxF16();
}

/**************************** DConv 3x3c3s2 HWC->CHW path, batched
 * ****************************/

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(19)
        .force_nhwc_input(true)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(19)
        .force_nhwc_input(true)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2_varying_output_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t output_channels = 1; output_channels < 19; output_channels *= 2) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(output_channels)
        .force_nhwc_input(true)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .output_channel_stride(21)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, batched_3x3c3s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F16, weights_cache_batched_3x3c3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .use_weights_cache(true)
      .TestNCHWxF16();
}

/**************************** DWCONV 3x3 path ****************************/

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(3, 3)
        .padding(1)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, weights_cache_depthwise_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .use_weights_cache(true)
      .TestNCHWxF16();
}

/**************************** DWCONV 3x3 path, batched
 * ****************************/

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(3, 3)
        .padding(1)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .input_channel_stride(21)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .output_channel_stride(23)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, weights_cache_batched_depthwise_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .use_weights_cache(true)
      .TestNCHWxF16();
}

/**************************** DWCONV 3x3 stride-2 path
 * ****************************/

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_3x3s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 3x3 stride-2 path, batched
 * ****************************/

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)  // input_width)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .input_channel_stride(21)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .output_channel_stride(23)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_3x3s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 5x5 path ****************************/

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(5, 5)
        .padding(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 5x5 path, batched
 * ****************************/

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(5, 5)
        .padding(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .input_channel_stride(21)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .output_channel_stride(23)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 5x5 stride-2 path
 * ****************************/

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, depthwise_5x5s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 5x5 stride-2 path, batched
 * ****************************/

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .input_channel_stride(21)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .output_channel_stride(23)
      .groups(19)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF16();
}

TEST(CONVOLUTION_NCHW_F16, batched_depthwise_5x5s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 3x3 path ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_3x3_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_3x3_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_3x3_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, weights_cache_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .use_weights_cache(true)
      .TestNCHWxF16();
}

/**************************** DWCONV 3x3 path, batched
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_3x3_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_3x3_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_3x3_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, weights_cache_batched_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .use_weights_cache(true)
      .TestNCHWxF16();
}

/**************************** DWCONV 3x3 stride-2 path
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_3x3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_3x3s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_3x3s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_3x3s2_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 3x3 stride-2 path, batched
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_3x3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_3x3s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_3x3s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_3x3s2_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 5x5 path ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_5x5) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_5x5_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_5x5_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_5x5_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 5x5 path, batched
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_5x5) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_5x5_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_5x5_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_5x5_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 5x5 stride-2 path
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_5x5s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_5x5s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_5x5s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, kernel_5x5s2_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** DWCONV 5x5 stride-2 path, batched
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_5x5s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_5x5s2_with_fp32_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .weights_type(ConvolutionOperatorTester::WeightsType::FP32)
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_5x5s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF16();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F16, batched_5x5s2_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF16();
}

/**************************** SPMM path ****************************/

TEST(CONVOLUTION_NCHW_F32, kernel_1x1) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, kernel_1x1_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, kernel_1x1_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, kernel_1x1_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, kernel_1x1_varying_input_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_channels = 1; input_channels <= 16; input_channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(1, 1)
        .group_input_channels(input_channels)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, kernel_1x1_varying_output_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t output_channels = 1; output_channels < 19; output_channels *= 2) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(output_channels)
        .sparsity(0.5f)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, kernel_1x1_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, kernel_1x1_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, kernel_1x1_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF32();
}

// Weights cache is not supported for SPMM microkernel, add a test here, but
// skip the assertions.
TEST(CONVOLUTION_NCHW_F32, weights_cache_1x1) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .use_weights_cache(true)
      .TestNCHWxF32();
}

/**************************** SPMM path, batched ****************************/

TEST(CONVOLUTION_NCHW_F32, batched_1x1) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_varying_input_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_channels = 1; input_channels <= 16; input_channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(1, 1)
        .group_input_channels(input_channels)
        .group_output_channels(19)
        .sparsity(0.5f)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_varying_output_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t output_channels = 1; output_channels < 19; output_channels *= 2) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(1, 1)
        .group_input_channels(23)
        .group_output_channels(output_channels)
        .sparsity(0.5f)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .input_channel_stride(25)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .output_channel_stride(21)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_1x1_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(1, 1)
      .group_input_channels(23)
      .group_output_channels(19)
      .sparsity(0.5f)
      .TestNCHWxF32();
}

/**************************** DConv 3x3c3s2 HWC->CHW path
 * ****************************/

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, kernel_3x3c3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, kernel_3x3c3s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(19)
        .force_nhwc_input(true)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, kernel_3x3c3s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(19)
        .force_nhwc_input(true)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, kernel_3x3c3s2_varying_output_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t output_channels = 1; output_channels < 19; output_channels *= 2) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(output_channels)
        .force_nhwc_input(true)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, kernel_3x3c3s2_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, kernel_3x3c3s2_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, kernel_3x3c3s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, weights_cache_3x3c3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .use_weights_cache(true)
      .TestNCHWxF32();
}

/**************************** DConv 3x3c3s2 HWC->CHW path, batched
 * ****************************/

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, batched_3x3c3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, batched_3x3c3s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(19)
        .force_nhwc_input(true)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, batched_3x3c3s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(19)
        .force_nhwc_input(true)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, batched_3x3c3s2_varying_output_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t output_channels = 1; output_channels < 19; output_channels *= 2) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .padding(1)
        .kernel_size(3, 3)
        .subsampling(2)
        .group_input_channels(3)
        .group_output_channels(output_channels)
        .force_nhwc_input(true)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, batched_3x3c3s2_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .output_channel_stride(21)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, batched_3x3c3s2_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, batched_3x3c3s2_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, batched_3x3c3s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NHWC2NCHW_OP_F32, weights_cache_batched_3x3c3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .padding(1)
      .kernel_size(3, 3)
      .subsampling(2)
      .group_input_channels(3)
      .group_output_channels(19)
      .force_nhwc_input(true)
      .use_weights_cache(true)
      .TestNCHWxF32();
}

/**************************** DWCONV 3x3 path ****************************/

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(3, 3)
        .padding(1)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, weights_cache_depthwise_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .use_weights_cache(true)
      .TestNCHWxF32();
}

/**************************** DWCONV 3x3 path, batched
 * ****************************/

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(3, 3)
        .padding(1)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .input_channel_stride(21)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .output_channel_stride(23)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, weights_cache_batched_depthwise_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .use_weights_cache(true)
      .TestNCHWxF32();
}

/**************************** DWCONV 3x3 stride-2 path
 * ****************************/

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3s2_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3s2_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3s2_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_3x3s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 3x3 stride-2 path, batched
 * ****************************/

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .input_channel_stride(21)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .output_channel_stride(23)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_3x3s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 5x5 path ****************************/

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(5, 5)
        .padding(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 5x5 path, batched
 * ****************************/

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(5, 5)
        .padding(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .input_channel_stride(21)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .output_channel_stride(23)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 5x5 stride-2 path
 * ****************************/

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5s2_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .input_size(input_height, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .input_size(27, input_width)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5s2_with_qmin) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5s2_with_qmax) {
  ConvolutionOperatorTester()
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, depthwise_5x5s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 5x5 stride-2 path, batched
 * ****************************/

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_zero_weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .sparsity(1.0f)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_varying_input_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_height = 25; input_height <= 31; input_height++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(input_height, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_varying_input_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t input_width = 27; input_width <= 37; input_width++) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, input_width)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(19)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_with_input_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .input_channel_stride(21)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_with_output_stride) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .output_channel_stride(23)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_with_qmin) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .qmin(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_with_qmax) {
  ConvolutionOperatorTester()
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .qmax(128)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, batched_depthwise_5x5s2_without_bias) {
  ConvolutionOperatorTester()
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 3x3 path ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_3x3_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_3x3_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, weights_cache_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .use_weights_cache(true)
      .TestNCHWxF32();
}

/**************************** DWCONV 3x3 path, batched
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_3x3_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_3x3_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, weights_cache_batched_3x3) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .groups(19)
      .use_weights_cache(true)
      .TestNCHWxF32();
}

/**************************** DWCONV 3x3 stride-2 path
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_3x3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_3x3s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_3x3s2_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 3x3 stride-2 path, batched
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_3x3s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_3x3s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(3, 3)
        .padding(1)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_3x3s2_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(3, 3)
      .padding(1)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 5x5 path ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_5x5) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_5x5_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_5x5_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 5x5 path, batched
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_5x5) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_5x5_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_5x5_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 5x5 stride-2 path
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_5x5s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_5x5s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, kernel_5x5s2_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

/**************************** DWCONV 5x5 stride-2 path, batched
 * ****************************/

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_5x5s2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_5x5s2_varying_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 16; channels *= 4) {
    ConvolutionOperatorTester()
        .depthwise_layout(true)
        .batch_size(2)
        .input_size(27, 37)
        .kernel_size(5, 5)
        .padding(2)
        .subsampling(2)
        .groups(channels)
        .TestNCHWxF32();
  }
}

TEST(DEPTHWISE_CONVOLUTION_NCHW_F32, batched_5x5s2_without_bias) {
  ConvolutionOperatorTester()
      .depthwise_layout(true)
      .has_bias(false)
      .batch_size(2)
      .input_size(27, 37)
      .kernel_size(5, 5)
      .padding(2)
      .subsampling(2)
      .groups(19)
      .TestNCHWxF32();
}

TEST(CONVOLUTION_NCHW_F32, input_channels_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr uint32_t groups = std::numeric_limits<uint32_t>::max();
  constexpr size_t group_input_channels =
      std::numeric_limits<size_t>::max() / groups + 1;
  const std::array<float, 1> kernel{};
  const std::array<float, 1> bias{};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32(
          0, 0, 0, 0, 1, 1, 1, 1, 1, 1, groups, group_input_channels, 1,
          group_input_channels, 1, kernel.data(), bias.data(),
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW_F32, output_channels_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr uint32_t groups = std::numeric_limits<uint32_t>::max();
  constexpr size_t group_output_channels =
      std::numeric_limits<size_t>::max() / groups + 1;
  const std::array<float, 1> kernel{};
  const std::array<float, 1> bias{};
  xnn_operator_t convolution_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_convolution2d_nchw_f32(
          0, 0, 0, 0, 1, 1, 1, 1, 1, 1, groups, 1, group_output_channels,
          1, group_output_channels, kernel.data(), bias.data(),
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), 0, nullptr,
          &convolution_op));
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW_F32, unsupported_grouped_1x1) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  // Grouped 1x1 convolution: no NCHW microkernel supports these parameters.
  constexpr uint32_t groups = 2;
  constexpr size_t group_input_channels = 1;
  constexpr size_t group_output_channels = 2;
  const std::array<float, groups * group_input_channels * group_output_channels>
      kernel{};
  const std::array<float, groups * group_output_channels> bias{};
  xnn_operator_t convolution_op = nullptr;

  const xnn_status status = xnn_create_convolution2d_nchw_f32(
      0, 0, 0, 0, 1, 1, 1, 1, 1, 1, groups, group_input_channels,
      group_output_channels, groups * group_input_channels,
      groups * group_output_channels, kernel.data(), bias.data(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(), 0, nullptr, &convolution_op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  EXPECT_EQ(xnn_status_unsupported_parameter, status);
  EXPECT_EQ(nullptr, convolution_op);
}

TEST(CONVOLUTION_NCHW_F32, batch_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const std::array<float, 1> kernel{{1.0f}};
  const std::array<float, 1> bias{{0.0f}};
  xnn_operator_t convolution_op = nullptr;

  const xnn_status status = xnn_create_convolution2d_nchw_f32(
      0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      kernel.data(), bias.data(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(), 0, nullptr,
      &convolution_op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      convolution_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_batch = (SIZE_MAX / 4) + 1;
  EXPECT_EQ(
      xnn_status_out_of_memory,
      xnn_reshape_convolution2d_nchw_f32(
          convolution_op, overflow_batch, 1, 1, &output_height,
          &output_width, nullptr));
}

#if XNN_PLATFORM_LINUX && XNN_HAS_MMAP
TEST(CONVOLUTION_NCHW_F32, spmm_input_channel_diff_overflow) {
#if XNN_COMPILER_HAS_FEATURE(thread_sanitizer)
  GTEST_SKIP() << "Scanning 2 GiB mmap buffer commits too much TSan shadow RAM";
#endif
  if (sizeof(size_t) < 8) {
    GTEST_SKIP() << "Requires 64-bit address space";
  }
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

#if XNN_ARCH_X86 || XNN_ARCH_X86_64
#if !XNN_ENABLE_SSE
  GTEST_SKIP() << "Requires SSE support on x86";
#endif
  // CHW/SPMM configs are disabled when AVX is present; emulate an SSE2-only
  // x86 CPU so create_spmm_path is exercised.
  xnn_hardware_config mock_config{};
  mock_config.arch_flags = xnn_arch_x86_sse | xnn_arch_x86_sse2;
  xnn_set_hardware_config(&mock_config);
  struct HardwareConfigGuard {
    ~HardwareConfigGuard() { xnn_reset_hardware_config(); }
  } hw_guard;
#endif

  constexpr size_t group_input_channels = (size_t{1} << 29) + 1;
  constexpr size_t group_output_channels = 1;
  const size_t kernel_bytes = group_input_channels * sizeof(float);
  void* kernel_map = mmap(nullptr, kernel_bytes, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  ASSERT_NE(MAP_FAILED, kernel_map);
  struct MmapGuard {
    void* ptr;
    size_t size;
    ~MmapGuard() { munmap(ptr, size); }
  } guard{kernel_map, kernel_bytes};

  float* kernel = static_cast<float*>(kernel_map);
  kernel[0] = 1.0f;
  kernel[group_input_channels - 1] = 1.0f;
  const std::array<float, 1> bias{{0.0f}};
  xnn_operator_t convolution_op = nullptr;

  const xnn_status status = xnn_create_convolution2d_nchw_f32(
      0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, group_input_channels,
      group_output_channels, group_input_channels, group_output_channels,
      kernel, bias.data(), -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(), 0, nullptr, &convolution_op);
  EXPECT_EQ(xnn_status_unsupported_parameter, status);
  EXPECT_EQ(nullptr, convolution_op);
}
#endif  // XNN_PLATFORM_LINUX && XNN_HAS_MMAP

TEST(CONVOLUTION_NCHW_F32, reshape_zero_batch_writes_output_dims) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  const std::array<float, 2 * 2> kernel = {};
  const std::array<float, 2> bias = {};
  xnn_operator_t convolution_op = nullptr;
  const xnn_status status = xnn_create_convolution2d_nchw_f32(
      /*input_padding_top=*/0, /*input_padding_right=*/0,
      /*input_padding_bottom=*/0, /*input_padding_left=*/0,
      /*kernel_height=*/1, /*kernel_width=*/1, /*subsampling_height=*/1,
      /*subsampling_width=*/1, /*dilation_height=*/1, /*dilation_width=*/1,
      /*groups=*/1, /*group_input_channels=*/2, /*group_output_channels=*/2,
      /*input_channel_stride=*/2, /*output_channel_stride=*/2, kernel.data(),
      bias.data(), -std::numeric_limits<float>::infinity(),
      +std::numeric_limits<float>::infinity(), /*flags=*/0,
      /*weights_cache=*/nullptr, &convolution_op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      convolution_op, xnn_delete_operator);

  size_t output_height = SIZE_MAX;
  size_t output_width = SIZE_MAX;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_convolution2d_nchw_f32(
                convolution_op, /*batch_size=*/0, /*input_height=*/5,
                /*input_width=*/6, &output_height, &output_width,
                /*threadpool=*/nullptr));
  EXPECT_EQ(output_height, 5u);
  EXPECT_EQ(output_width, 6u);
}
