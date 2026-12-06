// Copyright (c) Facebook, Inc. and its affiliates.
// All rights reserved.
//
// Copyright 2019 Google LLC
//
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include <pthreadpool.h>
#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/compute.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/operator.h"
#include "test/operators/fully-connected-operator-tester.h"

TEST(FULLY_CONNECTED_NC_QS8, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, unit_batch_with_input_zero_point) {
  for (int32_t input_zero_point = 0; input_zero_point <= 255;
       input_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .input_zero_point(uint8_t(input_zero_point))
        .TestQS8();
  }
}

TEST(FULLY_CONNECTED_NC_QS8, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8, weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQS8();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(17)
      .input_channels(32)
      .output_channels(29)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, unit_batch_with_input_zero_point) {
  for (int32_t input_zero_point = 0; input_zero_point <= 255;
       input_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .input_zero_point(static_cast<uint8_t>(input_zero_point))
        .kernel_zero_point(0)
        .TestQS8QC2W();
  }
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, unit_batch_with_output_zero_point) {
  for (int32_t output_zero_point = 0; output_zero_point <= 255;
       output_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .output_zero_point(static_cast<uint8_t>(output_zero_point))
        .kernel_zero_point(0)
        .TestQS8QC2W();
  }
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC2W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .kernel_zero_point(0)
      .TestQS8QC2W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(17)
      .input_channels(32)
      .output_channels(29)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, unit_batch_with_input_zero_point) {
  for (int32_t input_zero_point = 0; input_zero_point <= 255;
       input_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .input_zero_point(uint8_t(input_zero_point))
        .kernel_zero_point(8)
        .TestQS8QC4W();
  }
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, unit_batch_with_output_zero_point) {
  for (int32_t output_zero_point = 0; output_zero_point <= 255;
       output_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .output_zero_point(uint8_t(output_zero_point))
        .kernel_zero_point(8)
        .TestQS8QC4W();
  }
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC4W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .kernel_zero_point(8)
      .TestQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_PQS8_QC4W, unsigned_weights_with_bias) {
  FullyConnectedOperatorTester()
      .batch_size(17)
      .input_channels(32)
      .output_channels(29)
      .kernel_zero_point(8)
      .TestPQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_PQS8_QC4W, unsigned_weights_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(17)
      .input_channels(32)
      .output_channels(29)
      .kernel_zero_point(8)
      .TestPQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_PQS8_QC4W, signed_weights_with_bias) {
  FullyConnectedOperatorTester()
      .batch_size(17)
      .input_channels(32)
      .output_channels(29)
      .kernel_zero_point(0)
      .TestPQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_PQS8_QC4W, signed_weights_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(17)
      .input_channels(32)
      .output_channels(29)
      .kernel_zero_point(0)
      .TestPQS8QC4W();
}

TEST(FULLY_CONNECTED_NC_PQS8_QC4W, invalid_kernel_zero_point) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);

  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  uint8_t kernel[output_channels * ((input_channels + 1) / 2)] = {};
  float kernel_scale[output_channels];
  int32_t bias[output_channels] = {};
  std::fill_n(kernel_scale, output_channels, 1.0f);

  for (const uint8_t kernel_zero_point : {1, 7, 9, 255}) {
    xnn_operator_t fully_connected_op = nullptr;
    EXPECT_EQ(
        xnn_create_fully_connected_nc_pqs8_qc4w(
            input_channels, output_channels, input_channels, output_channels,
            /*input_zero_point=*/0, /*input_scale=*/1.0f, kernel_zero_point,
            kernel_scale, kernel, bias, /*output_zero_point=*/0,
            /*output_scale=*/1.0f, /*output_min=*/-128, /*output_max=*/127,
            /*flags=*/0, /*weights_cache=*/nullptr, &fully_connected_op),
        xnn_status_invalid_parameter);
    EXPECT_EQ(fully_connected_op, nullptr);
  }
}

TEST(FULLY_CONNECTED_NC_PQS8_QC4W, transpose_weights_unsupported) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);

  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  uint8_t kernel[input_channels * ((output_channels + 1) / 2)] = {};
  float kernel_scale[output_channels] = {};
  int32_t bias[output_channels] = {};
  for (size_t i = 0; i < output_channels; i++) {
    kernel_scale[i] = 1.0f;
  }

  xnn_operator_t fully_connected_op = nullptr;
  EXPECT_EQ(
      xnn_create_fully_connected_nc_pqs8_qc4w(
          input_channels, output_channels, input_channels, output_channels,
          /*input_zero_point=*/0, /*input_scale=*/1.0f,
          /*kernel_zero_point=*/8, kernel_scale, kernel, bias,
          /*output_zero_point=*/0, /*output_scale=*/1.0f,
          /*output_min=*/-128, /*output_max=*/127, XNN_FLAG_TRANSPOSE_WEIGHTS,
          /*weights_cache=*/nullptr, &fully_connected_op),
      xnn_status_unsupported_parameter);
  EXPECT_EQ(fully_connected_op, nullptr);
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch_with_input_zero_point) {
  for (int32_t input_zero_point = 0; input_zero_point <= 255;
       input_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .input_zero_point(uint8_t(input_zero_point))
        .TestQS8QC8W();
  }
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch_with_output_zero_point) {
  for (int32_t output_zero_point = 0; output_zero_point <= 255;
       output_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .output_zero_point(uint8_t(output_zero_point))
        .TestQS8QC8W();
  }
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QS8_QC8W, weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQS8QC8W();
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch_with_input_zero_point) {
  for (int32_t input_zero_point = 0; input_zero_point <= 255;
       input_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .input_zero_point(uint8_t(input_zero_point))
        .TestQU8();
  }
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch_with_kernel_zero_point) {
  for (int32_t kernel_zero_point = 1; kernel_zero_point <= 255;
       kernel_zero_point += 51) {
    FullyConnectedOperatorTester()
        .batch_size(1)
        .input_channels(22)
        .output_channels(19)
        .kernel_zero_point(uint8_t(kernel_zero_point))
        .TestQU8();
  }
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_QU8, weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQU8();
}

TEST(FULLY_CONNECTED_NC_F32, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32, weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestF32();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, unit_batch_with_kernel_zero_point) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(15)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, small_batch_with_kernel_zero_point) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(15)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC4W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .kernel_zero_point(0)
      .TestF32QC4W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F32_QC8W, weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestF32QC8W();
}

TEST(FULLY_CONNECTED_NC_F16, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, small_batch_fp32_weights) {
  FullyConnectedOperatorTester()
      .weights_type(FullyConnectedOperatorTester::WeightsType::FP32)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, small_batch_transpose_fp32_weights) {
  FullyConnectedOperatorTester()
      .weights_type(FullyConnectedOperatorTester::WeightsType::FP32)
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_F16, weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestF16();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmin(128)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmax(128)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .output_stride(29)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy requires even number
      .kernel_zero_point(0)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmin(128)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmax(128)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(29)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .output_stride(29)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(0)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .use_weights_cache(true)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC2W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(0)
      .use_weights_cache(true)
      .TestQD8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy requires even number
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(29)
      .output_channels(19)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F16_QC2W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .use_weights_cache(true)
      .TestQDU8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy requires even number
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmin(128)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmax(128)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(29)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .output_stride(29)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(0)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .use_weights_cache(true)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QDU8_F32_QC2W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(0)
      .use_weights_cache(true)
      .TestQDU8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmin(128)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmax(128)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .output_stride(29)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy requires even number
      .kernel_zero_point(0)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmin(128)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .qmax(128)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(29)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .output_stride(29)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(0)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .use_weights_cache(true)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC4W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(0)
      .use_weights_cache(true)
      .TestQD8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QB4W, bl) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs = bs * 2) {
      FullyConnectedOperatorTester()
          .batch_size(12)
          .output_channels(18)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(8)
          .TestQD8F32QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QB4W, bl_no_bias) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs = bs * 2) {
      FullyConnectedOperatorTester()
          .has_bias(false)
          .batch_size(12)
          .output_channels(18)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(8)
          .TestQD8F32QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QB4W, unsupported_block_size) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  const size_t input_channels = 64;
  const size_t output_channels = 4;
  const size_t block_size = XNN_MIN_BLOCKSIZE / 2;
  std::vector<uint8_t> kernel(output_channels * input_channels / 2);
  // 1.0 in bf16.
  std::vector<uint16_t> kernel_scale(
      output_channels * input_channels / block_size, 0x3F80);
  xnn_operator_t op = nullptr;
  const xnn_status status = xnn_create_fully_connected_nc_qd8_f32_qb4w(
      input_channels, output_channels, /*input_stride=*/input_channels,
      /*output_stride=*/output_channels, block_size, /*kernel_zero_point=*/8,
      kernel_scale.data(), kernel.data(), /*bias=*/nullptr,
      -std::numeric_limits<float>::infinity(),
      +std::numeric_limits<float>::infinity(), /*flags=*/0,
      /*weights_cache=*/nullptr, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  EXPECT_EQ(status, xnn_status_unsupported_parameter);
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(8)
      .output_channels(4)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(4)
      .input_channels(1)
      .output_channels(16)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(11)
      .input_channels(22)
      .output_channels(19)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQD8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(8)
      .output_channels(4)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(4)
      .input_channels(1)
      .output_channels(16)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(11)
      .input_channels(22)
      .output_channels(19)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQD8F16QC8W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(8)
      .output_channels(4)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(4)
      .input_channels(2)
      .output_channels(16)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(11)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC4W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)
      .use_weights_cache(true)
      .kernel_zero_point(0)
      .TestQD8F16QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .output_channels(19)
      .TestQP8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(64)
      .output_channels(19)
      .qmin(128)
      .TestQP8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(64)
      .output_channels(19)
      .qmax(128)
      .TestQP8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .input_stride(40)
      .output_channels(19)
      .TestQP8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .output_channels(19)
      .output_stride(29)
      .TestQP8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(32)
      .output_channels(19)
      .TestQP8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(64)
      .output_channels(19)
      .TestQP8F32QC2W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQP8F32QC2W();
}

#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI && XNN_ENABLE_ARM_SME2
TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, config_registers_all_batch_kernels) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const struct xnn_gemm_config* gemm_config =
      xnn_init_qp8_f32_qc2w_gemm_config();
  ASSERT_NE(nullptr, gemm_config);
  ASSERT_GT(gemm_config->mr, 1);
  EXPECT_NE(nullptr, gemm_config->minmax.qp8gemm[0].function[0]);
  EXPECT_NE(nullptr,
            gemm_config->minmax.qp8gemm[gemm_config->mr - 1].function[0]);
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI && XNN_ENABLE_ARM_SME2

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, transpose_weights_unsupported) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));

  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  uint8_t kernel[output_channels * input_channels / 4] = {};
  float kernel_scale[output_channels];
  float kernel_zero_point[output_channels] = {};
  for (size_t i = 0; i < output_channels; i++) {
    kernel_scale[i] = 1.0f;
  }

  xnn_operator_t fully_connected_op = nullptr;
  EXPECT_EQ(
      xnn_status_unsupported_parameter,
      xnn_create_fully_connected_nc_qp8_f32_qc2w(
          input_channels, output_channels, input_channels, output_channels,
          kernel_zero_point, kernel_scale, kernel, /*bias=*/nullptr,
          /*output_min=*/-1.0f, /*output_max=*/1.0f,
          XNN_FLAG_TRANSPOSE_WEIGHTS, /*weights_cache=*/nullptr,
          &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W,
     input_channels_must_be_multiple_of_32) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));

  constexpr size_t output_channels = 16;
  constexpr size_t max_input_channels = 33;
  uint8_t kernel[output_channels * ((max_input_channels + 3) / 4)] = {};
  float kernel_scale[output_channels];
  float kernel_zero_point[output_channels] = {};
  for (size_t i = 0; i < output_channels; i++) {
    kernel_scale[i] = 1.0f;
  }

  for (const size_t input_channels : {31, 33}) {
    xnn_operator_t fully_connected_op = nullptr;
    EXPECT_EQ(
        xnn_status_unsupported_parameter,
        xnn_create_fully_connected_nc_qp8_f32_qc2w(
            input_channels, output_channels, input_channels, output_channels,
            kernel_zero_point, kernel_scale, kernel, /*bias=*/nullptr,
            /*output_min=*/-1.0f, /*output_max=*/1.0f, /*flags=*/0,
            /*weights_cache=*/nullptr, &fully_connected_op));
    EXPECT_EQ(nullptr, fully_connected_op);
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, static_kernel_required) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));

  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  float kernel_scale[output_channels];
  float kernel_zero_point[output_channels] = {};
  for (size_t i = 0; i < output_channels; i++) {
    kernel_scale[i] = 1.0f;
  }

  xnn_operator_t fully_connected_op = nullptr;
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_qp8_f32_qc2w(
          input_channels, output_channels, input_channels, output_channels,
          kernel_zero_point, kernel_scale, /*kernel=*/nullptr, /*bias=*/nullptr,
          /*output_min=*/-1.0f, /*output_max=*/1.0f, /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, kernel_scale_required) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));

  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  uint8_t kernel[output_channels * input_channels / 4] = {};
  float kernel_zero_point[output_channels] = {};

  xnn_operator_t fully_connected_op = nullptr;
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_qp8_f32_qc2w(
          input_channels, output_channels, input_channels, output_channels,
          kernel_zero_point, /*kernel_scale=*/nullptr, kernel, /*bias=*/nullptr,
          /*output_min=*/-1.0f, /*output_max=*/1.0f, /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W, null_kernel_zero_points) {
  if (xnn_init_qp8_f32_qc2w_gemm_config() == nullptr) {
    GTEST_SKIP() << "QP8 F32 QC2W is not available";
  }
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));

  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  uint8_t kernel[output_channels * input_channels / 4] = {};
  float kernel_scale[output_channels];
  std::fill_n(kernel_scale, output_channels, 1.0f);

  xnn_operator_t fully_connected_op = nullptr;
  ASSERT_EQ(
      xnn_status_success,
      xnn_create_fully_connected_nc_qp8_f32_qc2w(
          input_channels, output_channels, input_channels, output_channels,
          /*kernel_zero_point=*/nullptr, kernel_scale, kernel,
          /*bias=*/nullptr, /*output_min=*/-1.0f, /*output_max=*/1.0f,
          /*flags=*/0, /*weights_cache=*/nullptr, &fully_connected_op));
  ASSERT_NE(nullptr, fully_connected_op);
  xnn_delete_operator(fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC2W,
     nonzero_kernel_zero_point_unsupported) {
  if (xnn_init_qp8_f32_qc2w_gemm_config() == nullptr) {
    GTEST_SKIP() << "QP8 F32 QC2W is not available";
  }
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));

  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  uint8_t kernel[output_channels * input_channels / 4] = {};
  float kernel_scale[output_channels];
  float kernel_zero_point[output_channels] = {};
  for (size_t i = 0; i < output_channels; i++) {
    kernel_scale[i] = 1.0f;
  }
  kernel_zero_point[output_channels / 2] = 1.0f;

  xnn_operator_t fully_connected_op = nullptr;
  EXPECT_EQ(
      xnn_status_unsupported_parameter,
      xnn_create_fully_connected_nc_qp8_f32_qc2w(
          input_channels, output_channels, input_channels, output_channels,
          kernel_zero_point, kernel_scale, kernel, /*bias=*/nullptr,
          /*output_min=*/-1.0f, /*output_max=*/1.0f, /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmin(128)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmax(128)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .output_stride(29)
      .TestQP8F32QC4W();
}

// TODO(b/355416339): Re-enable once we can handle strides again
TEST(DISABLED_FULLY_CONNECTED_NC_QP8_F32_QC4W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy requires even number
      .kernel_zero_point(8)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmin(128)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmax(128)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(29)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .output_stride(29)
      .TestQP8F32QC4W();
}

// TODO(b/355416339): Re-enable once we can handle strides again
TEST(DISABLED_FULLY_CONNECTED_NC_QP8_F32_QC4W, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(8)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC4W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .use_weights_cache(true)
      .TestQP8F32QC4W();
}

// TODO(b/355416339): Re-enable once we can handle strides again
TEST(DISABLED_FULLY_CONNECTED_NC_QP8_F32_QC4W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(8)
      .use_weights_cache(true)
      .TestQP8F32QC4W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QB4W, bl) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs = bs * 2) {
      FullyConnectedOperatorTester()
          .batch_size(12)
          .output_channels(18)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(8)
          .TestQD8F16QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QB4W_F16_SCALES, scale_buffer_size_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  constexpr size_t input_channels = 32;
  constexpr size_t block_size = 32;
  constexpr size_t num_scale_elements = 33;
  // The byte-size multiplication wraps to a 64-byte allocation, while the
  // conversion loop still attempts to process output_channels scale values.
  constexpr size_t output_channels =
      std::numeric_limits<size_t>::max() / sizeof(xnn_bfloat16) +
      num_scale_elements;
  const std::array<uint16_t, num_scale_elements> f16_scales{};
  const std::array<xnn_float16, num_scale_elements> typed_f16_scales{};
  const uint8_t kernel = 0;
  xnn_operator_t fully_connected_op = nullptr;

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_qd8_f16_qb4w_f16_scales(
          input_channels, output_channels, input_channels, output_channels,
          block_size, /*kernel_zero_point=*/8, f16_scales.data(), &kernel,
          /*bias=*/nullptr, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_qp8_f32_qb4w_f16_scales(
          input_channels, output_channels, input_channels, output_channels,
          block_size, /*kernel_zero_point=*/8, f16_scales.data(), &kernel,
          /*bias=*/nullptr, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_qd8_f32_qb4w_f16_scales(
          input_channels, output_channels, input_channels, output_channels,
          block_size, /*kernel_zero_point=*/8, typed_f16_scales.data(), &kernel,
          /*bias=*/nullptr, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_qdu8_f32_qb4w_f16_scales(
          input_channels, output_channels, input_channels, output_channels,
          block_size, /*kernel_zero_point=*/8, typed_f16_scales.data(), &kernel,
          /*bias=*/nullptr, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_F16, static_bias_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t fully_connected_op = nullptr;
  const uint16_t kernel = 0;
  const float bias = 0.0f;
  const size_t overflow_channels = (SIZE_MAX / sizeof(uint16_t)) + 1;
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_f16(
          /*input_channels=*/1, /*output_channels=*/overflow_channels,
          /*input_stride=*/1, /*output_stride=*/1, &kernel, &bias,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(),
          XNN_FLAG_FP32_STATIC_BIASES,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_PF16, static_bias_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t fully_connected_op = nullptr;
  const uint16_t kernel = 0;
  const float bias = 0.0f;
  const size_t overflow_channels = (SIZE_MAX / sizeof(uint16_t)) + 1;
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_pf16(
          /*input_channels=*/1, /*output_channels=*/overflow_channels,
          /*input_stride=*/1, /*output_stride=*/1, &kernel, &bias,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(),
          XNN_FLAG_FP32_STATIC_BIASES,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_F32_F16, static_bias_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t fully_connected_op = nullptr;
  const uint16_t kernel = 0;
  const uint16_t bias = 0;
  const size_t overflow_channels = (SIZE_MAX / sizeof(float)) + 1;
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_f32_f16(
          /*input_channels=*/0, /*output_channels=*/overflow_channels,
          /*input_stride=*/1, /*output_stride=*/1, &kernel, &bias,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(),
          /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_PF32_F16, static_bias_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t fully_connected_op = nullptr;
  const uint16_t kernel = 0;
  const uint16_t bias = 0;
  const size_t overflow_channels = (SIZE_MAX / sizeof(float)) + 1;
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_create_fully_connected_nc_pf32_f16(
          /*input_channels=*/0, /*output_channels=*/overflow_channels,
          /*input_stride=*/1, /*output_stride=*/1, &kernel, &bias,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(),
          /*flags=*/0,
          /*weights_cache=*/nullptr, &fully_connected_op));
  EXPECT_EQ(nullptr, fully_connected_op);
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(8)
      .output_channels(4)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(4)
      .input_channels(2)
      .output_channels(16)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(11)
      .input_channels(22)
      .output_channels(19)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC2W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)
      .use_weights_cache(true)
      .TestQD8F16QC2W();
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QB4W, bl_no_bias) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs = bs * 2) {
      FullyConnectedOperatorTester()
          .has_bias(false)
          .batch_size(12)
          .output_channels(18)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(8)
          .TestQD8F16QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, BL_BIAS) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs = bs * 2) {
      FullyConnectedOperatorTester()
          .has_bias(true)
          .batch_size(1)
          .output_channels(16)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(8)
          .TestQP8F32QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, BL_NO_BIAS) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs = bs * 2) {
      FullyConnectedOperatorTester()
          .has_bias(false)
          .batch_size(1)
          .output_channels(16)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(8)
          .TestQP8F32QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, BL_BIAS_TRANSPOSE_W) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs = bs * 2) {
      FullyConnectedOperatorTester()
          .transpose_weights(true)
          .has_bias(true)
          .batch_size(1)
          .output_channels(16)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(8)
          .TestQP8F32QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, BL_NO_BIAS_TRANSPOSE_W) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs = bs * 2) {
      FullyConnectedOperatorTester()
          .transpose_weights(true)
          .has_bias(false)
          .batch_size(1)
          .output_channels(16)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(8)
          .TestQP8F32QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .output_channels(19)
      .block_size(32)
      .kernel_zero_point(8)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .output_channels(19)
      .block_size(32)
      .kernel_zero_point(8)
      .qmin(128)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .output_channels(19)
      .block_size(32)
      .kernel_zero_point(8)
      .qmax(128)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .block_size(32)
      .input_stride(38)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(32)
      .block_size(32)
      .output_channels(19)
      .kernel_zero_point(8)
      .output_stride(29)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(32)
      .block_size(32)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(32)
      .block_size(32)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmin(128)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(32)
      .block_size(32)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmax(128)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(32)
      .block_size(32)
      .input_stride(38)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(32)
      .block_size(32)
      .output_channels(19)
      .kernel_zero_point(8)
      .output_stride(29)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmin(128)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmax(128)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .output_stride(29)
      .TestQP8F32QC8W();
}

// TODO(b/355416339): Re-enable once we can handle strides again
TEST(DISABLED_FULLY_CONNECTED_NC_QP8_F32_QC8W, unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy requires even number
      .kernel_zero_point(8)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmin(128)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .qmax(128)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(29)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .output_stride(29)
      .TestQP8F32QC8W();
}

// TODO(b/355416339): Re-enable once we can handle strides again
TEST(DISABLED_FULLY_CONNECTED_NC_QP8_F32_QC8W, small_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(8)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .kernel_zero_point(8)
      .use_weights_cache(true)
      .TestQP8F32QC8W();
}

// TODO(b/355416339): Re-enable once we can handle strides again
TEST(DISABLED_FULLY_CONNECTED_NC_QP8_F32_QC8W,
     weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(20)  // legacy doesn't support odd nc
      .kernel_zero_point(8)
      .use_weights_cache(true)
      .TestQP8F32QC8W();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, unit_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, unit_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, unit_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, unit_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, DISABLED_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, unit_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, small_batch) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, small_batch_fp32_weights) {
  FullyConnectedOperatorTester()
      .weights_type(FullyConnectedOperatorTester::WeightsType::FP32)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, small_batch_with_qmin) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmin(128)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, small_batch_with_qmax) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .qmax(128)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, small_batch_with_input_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .input_stride(28)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, small_batch_with_output_stride) {
  FullyConnectedOperatorTester()
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .output_stride(29)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, DISABLED_small_batch_transpose_fp32_weights) {
  FullyConnectedOperatorTester()
      .weights_type(FullyConnectedOperatorTester::WeightsType::FP32)
      .transpose_weights(true)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, small_batch_without_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(12)
      .input_channels(22)
      .output_channels(19)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32, weights_cache_unit_batch) {
  FullyConnectedOperatorTester()
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_BF16_F32,
     DISABLED_weights_cache_unit_batch_transpose_weights) {
  FullyConnectedOperatorTester()
      .transpose_weights(true)
      .batch_size(1)
      .input_channels(22)
      .output_channels(19)
      .use_weights_cache(true)
      .TestBF16F32();
}

TEST(FULLY_CONNECTED_NC_F32, overflow_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t op = nullptr;
  std::vector<float> kernel(100);
  std::vector<float> bias(10);
  ASSERT_EQ(xnn_status_success,
            xnn_create_fully_connected_nc_f32(
                /*input_channels=*/10, /*output_channels=*/10,
                /*input_stride=*/SIZE_MAX / 2, /*output_stride=*/10,
                kernel.data(), bias.data(),
                -std::numeric_limits<float>::infinity(),
                +std::numeric_limits<float>::infinity(),
                /*flags=*/0, /*weights_cache=*/nullptr, &op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_fully_connected_nc_f32(
                op, /*batch_size=*/1, /*threadpool=*/nullptr));
}

TEST(FULLY_CONNECTED_NC_F32, overflow_output_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t op = nullptr;
  std::vector<float> kernel(100);
  std::vector<float> bias(10);
  ASSERT_EQ(xnn_status_success,
            xnn_create_fully_connected_nc_f32(
                /*input_channels=*/10, /*output_channels=*/10,
                /*input_stride=*/10, /*output_stride=*/SIZE_MAX / 2,
                kernel.data(), bias.data(),
                -std::numeric_limits<float>::infinity(),
                +std::numeric_limits<float>::infinity(),
                /*flags=*/0, /*weights_cache=*/nullptr, &op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_fully_connected_nc_f32(
                op, /*batch_size=*/1, /*threadpool=*/nullptr));
}

TEST(FULLY_CONNECTED_NC_F32, overflow_batch_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t op = nullptr;
  std::vector<float> kernel(100);
  std::vector<float> bias(10);
  ASSERT_EQ(xnn_status_success,
            xnn_create_fully_connected_nc_f32(
                /*input_channels=*/10, /*output_channels=*/10,
                /*input_stride=*/100, /*output_stride=*/100,
                kernel.data(), bias.data(),
                -std::numeric_limits<float>::infinity(),
                +std::numeric_limits<float>::infinity(),
                /*flags=*/0, /*weights_cache=*/nullptr, &op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_fully_connected_nc_f32(
                op, /*batch_size=*/SIZE_MAX / 50, /*threadpool=*/nullptr));
}

TEST(FULLY_CONNECTED_NC_F32, overflow_create_weights_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t op = nullptr;
  std::vector<float> kernel(10);
  std::vector<float> bias(10);
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_create_fully_connected_nc_f32(
                /*input_channels=*/SIZE_MAX / 2, /*output_channels=*/10,
                /*input_stride=*/SIZE_MAX / 2, /*output_stride=*/10,
                kernel.data(), bias.data(),
                -std::numeric_limits<float>::infinity(),
                +std::numeric_limits<float>::infinity(),
                /*flags=*/0, /*weights_cache=*/nullptr, &op));
}

TEST(FULLY_CONNECTED_NC_PF32, gemv_noop_zeroes_workspace_and_parallelizes_n) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kK = 37;
  constexpr size_t kN = 257;
  std::vector<float> input(kK);
  for (size_t k = 0; k < kK; ++k) {
    input[k] = static_cast<float>((k % 5) + 1);
  }
  std::vector<float> kernel(kN * kK);
  std::vector<float> bias(kN);
  for (size_t n = 0; n < kN; ++n) {
    bias[n] = static_cast<float>(n);
    const float w = static_cast<float>((n % 7) + 1);
    for (size_t k = 0; k < kK; ++k) {
      kernel[n * kK + k] = w;
    }
  }

  xnn_operator_t op = nullptr;
  const xnn_status status = xnn_create_fully_connected_nc_pf32(
      kK, kN, /*input_stride=*/kK, /*output_stride=*/kN, kernel.data(),
      bias.data(), -std::numeric_limits<float>::infinity(),
      +std::numeric_limits<float>::infinity(), XNN_FLAG_INLINE_LHS_PACKING,
      /*weights_cache=*/nullptr, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "PF32 GEMM is unavailable on this target";
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)> threadpool(
      pthreadpool_create(4), pthreadpool_destroy);
  ASSERT_NE(threadpool, nullptr);

  size_t workspace_size = 12345;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_pf32(op, /*batch_size=*/1,
                                                &workspace_size,
                                                threadpool.get()));
  EXPECT_EQ(workspace_size, 0u);
  EXPECT_EQ(op->num_compute_invocations, 1u);
#if XNN_MAX_UARCH_TYPES > 1
  EXPECT_TRUE(
      op->compute[0].type == xnn_parallelization_type_2d_tile_2d_dynamic ||
      op->compute[0].type ==
          xnn_parallelization_type_2d_tile_2d_dynamic_with_uarch);
#else
  EXPECT_EQ(op->compute[0].type, xnn_parallelization_type_2d_tile_2d_dynamic);
#endif
  EXPECT_EQ(op->compute[0].range[0], kN);
  EXPECT_EQ(op->compute[0].range[1], 1u);

  // Reshaping from a larger batch down to batch_size=1 must also reset
  // workspace_size to 0.
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_pf32(op, /*batch_size=*/33,
                                                &workspace_size,
                                                threadpool.get()));
  ASSERT_GT(workspace_size, 0u);
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_pf32(op, /*batch_size=*/1,
                                                &workspace_size,
                                                threadpool.get()));
  EXPECT_EQ(workspace_size, 0u);
  EXPECT_EQ(op->num_compute_invocations, 1u);

  std::vector<float> output(kN, 0.0f);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_fully_connected_nc_pf32(op, input.data(), output.data(),
                                              /*workspace=*/nullptr));
  ASSERT_EQ(xnn_status_success, xnn_run_operator(op, threadpool.get()));

  float input_sum = 0.0f;
  for (float v : input) {
    input_sum += v;
  }
  for (size_t n = 0; n < kN; ++n) {
    const float expected =
        input_sum * static_cast<float>((n % 7) + 1) + bias[n];
    EXPECT_EQ(output[n], expected) << "at n=" << n;
  }
}

