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
#include "src/xnnpack/cache.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/compute.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/pack-lh.h"
#include "src/xnnpack/params.h"
#include "test/operators/fully-connected-operator-tester.h"
#include <pthreadpool.h>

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

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, signed_weights_bl_bias) {
  for (size_t ic = 32; ic <= 256; ic *= 2) {
    for (size_t bs = 32; bs <= ic; bs *= 2) {
      FullyConnectedOperatorTester()
          .has_bias(true)
          .batch_size(1)
          .output_channels(19)
          .input_channels(ic)
          .block_size(bs)
          .kernel_zero_point(0)
          .TestQP8F32QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, signed_weights_multi_tile_no_bias) {
  FullyConnectedOperatorTester()
      .has_bias(false)
      .batch_size(19)
      .output_channels(133)
      .input_channels(64)
      .block_size(32)
      .kernel_zero_point(0)
      .TestQP8F32QB4W();
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, signed_weights_transpose_w) {
  for (bool has_bias : {false, true}) {
    FullyConnectedOperatorTester()
        .transpose_weights(true)
        .has_bias(has_bias)
        .batch_size(12)
        .output_channels(70)
        .input_channels(64)
        .block_size(32)
        .kernel_zero_point(0)
        .TestQP8F32QB4W();
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, transpose_w_tail_sizes) {
  for (uint8_t kernel_zero_point : {uint8_t{0}, uint8_t{8}}) {
    for (size_t output_channels : {1, 16, 63, 64, 65, 70}) {
      FullyConnectedOperatorTester()
          .transpose_weights(true)
          .has_bias(true)
          .batch_size(4)
          .output_channels(output_channels)
          .input_channels(64)
          .block_size(32)
          .kernel_zero_point(kernel_zero_point)
          .TestQP8F32QB4W();
    }
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, packing_scratch_oom) {
  class FailingAllocateGuard {
   public:
    explicit FailingAllocateGuard(size_t fail_at)
        : fail_at_(fail_at), saved_allocator_(xnn_params.allocator) {
      xnn_params.allocator.context = this;
      xnn_params.allocator.allocate = Allocate;
      xnn_params.allocator.reallocate = Reallocate;
      xnn_params.allocator.deallocate = Deallocate;
      xnn_params.allocator.aligned_allocate = AlignedAllocate;
      xnn_params.allocator.aligned_deallocate = AlignedDeallocate;
    }
    ~FailingAllocateGuard() { xnn_params.allocator = saved_allocator_; }

    FailingAllocateGuard(const FailingAllocateGuard&) = delete;
    FailingAllocateGuard& operator=(const FailingAllocateGuard&) = delete;

    size_t live_allocations() const { return live_allocations_; }
    size_t live_aligned_allocations() const {
      return live_aligned_allocations_;
    }

   private:
    static void* Allocate(void* context, size_t size) {
      auto* self = static_cast<FailingAllocateGuard*>(context);
      if (self->allocate_count_++ == self->fail_at_) {
        return nullptr;
      }
      void* ptr =
          self->saved_allocator_.allocate(self->saved_allocator_.context, size);
      if (ptr != nullptr) {
        self->live_allocations_++;
      }
      return ptr;
    }
    static void* Reallocate(void* context, void* ptr, size_t size) {
      auto* self = static_cast<FailingAllocateGuard*>(context);
      void* new_ptr = self->saved_allocator_.reallocate(
          self->saved_allocator_.context, ptr, size);
      if (ptr == nullptr && new_ptr != nullptr) {
        self->live_allocations_++;
      }
      return new_ptr;
    }
    static void Deallocate(void* context, void* ptr) {
      auto* self = static_cast<FailingAllocateGuard*>(context);
      if (ptr != nullptr) {
        self->live_allocations_--;
      }
      self->saved_allocator_.deallocate(self->saved_allocator_.context, ptr);
    }
    static void* AlignedAllocate(void* context, size_t alignment, size_t size) {
      auto* self = static_cast<FailingAllocateGuard*>(context);
      void* ptr = self->saved_allocator_.aligned_allocate(
          self->saved_allocator_.context, alignment, size);
      if (ptr != nullptr) {
        self->live_aligned_allocations_++;
      }
      return ptr;
    }
    static void AlignedDeallocate(void* context, void* ptr) {
      auto* self = static_cast<FailingAllocateGuard*>(context);
      if (ptr != nullptr) {
        self->live_aligned_allocations_--;
      }
      self->saved_allocator_.aligned_deallocate(self->saved_allocator_.context,
                                                ptr);
    }

    const size_t fail_at_;
    size_t allocate_count_ = 0;
    size_t live_allocations_ = 0;
    size_t live_aligned_allocations_ = 0;
    const struct xnn_allocator saved_allocator_;
  };

  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  if (xnn_init_qp8_f32_qb4w_gemm_config() == nullptr) {
    GTEST_SKIP();
  }

  constexpr size_t kInputChannels = 64;
  constexpr size_t kOutputChannels = 70;
  constexpr size_t kBlockSize = 32;
  constexpr size_t kNumBlocks = kInputChannels / kBlockSize;
  const std::vector<uint8_t> kernel(
      kInputChannels * ((kOutputChannels + 1) / 2), 0x88);
  const std::vector<uint16_t> scales(kOutputChannels * kNumBlocks,
                                     math_cvt_bf16_fp32(1.0f));
  const std::vector<float> bias(kOutputChannels, 0.0f);

  // Warm up fingerprint cache so allocation counts reflect operator creation.
  {
    xnn_operator_t warmup_op = nullptr;
    ASSERT_EQ(
        xnn_status_success,
        xnn_create_fully_connected_nc_qp8_f32_qb4w(
            kInputChannels, kOutputChannels, kInputChannels, kOutputChannels,
            kBlockSize, /*kernel_zero_point=*/8, scales.data(), kernel.data(),
            bias.data(), -std::numeric_limits<float>::infinity(),
            +std::numeric_limits<float>::infinity(), /*flags=*/0,
            /*weights_cache=*/nullptr, &warmup_op));
    ASSERT_EQ(xnn_status_success, xnn_delete_operator(warmup_op));
  }

  struct Case {
    uint8_t kernel_zero_point;
    uint32_t flags;
  };
  for (const Case test_case : {Case{0, 0}, Case{0, XNN_FLAG_TRANSPOSE_WEIGHTS},
                               Case{8, XNN_FLAG_TRANSPOSE_WEIGHTS}}) {
    size_t fail_idx = 0;
    for (; fail_idx < 16; ++fail_idx) {
      xnn_weights_cache_t weights_cache = nullptr;
      ASSERT_EQ(xnn_status_success, xnn_create_weights_cache(&weights_cache));
      std::unique_ptr<xnn_weights_cache_provider,
                      decltype(&xnn_delete_weights_cache)>
          auto_cache(weights_cache, xnn_delete_weights_cache);
      auto* internal_cache = static_cast<struct xnn_internal_weights_cache*>(
          weights_cache->context);

      xnn_operator_t op = nullptr;
      xnn_status status = xnn_status_invalid_state;
      size_t live_allocs = 0;
      size_t live_aligned = 0;
      {
        FailingAllocateGuard guard(fail_idx);
        status = xnn_create_fully_connected_nc_qp8_f32_qb4w(
            kInputChannels, kOutputChannels, kInputChannels, kOutputChannels,
            kBlockSize, test_case.kernel_zero_point, scales.data(),
            kernel.data(), bias.data(), -std::numeric_limits<float>::infinity(),
            +std::numeric_limits<float>::infinity(), test_case.flags,
            weights_cache, &op);
        if (status == xnn_status_success) {
          ASSERT_EQ(xnn_status_success, xnn_delete_operator(op));
        }
        live_allocs = guard.live_allocations();
        live_aligned = guard.live_aligned_allocations();
      }

      if (status == xnn_status_success) {
        EXPECT_EQ(internal_cache->cache.num_entries, 1u);
        break;
      }
      ASSERT_EQ(status, xnn_status_out_of_memory);
      EXPECT_EQ(op, nullptr);
      EXPECT_EQ(internal_cache->cache.num_entries, 0u);
      EXPECT_EQ(internal_cache->cache.weights.size, 0u);
      EXPECT_EQ(live_allocs, 0u);
      EXPECT_EQ(live_aligned, 0u);
    }
    // compute and convolution_op always allocate; transposed weights (and
    // packers without native signed NxK support) also allocate qb4_scratch.
    const size_t min_allocs =
        (test_case.flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0 ? 3u : 2u;
    EXPECT_GE(fail_idx, min_allocs);
    EXPECT_LT(fail_idx, 16u);
  }
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, overflow_create_weights_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  const struct xnn_gemm_config* gemm_config =
      xnn_init_qp8_f32_qb4w_gemm_config();
  if (gemm_config == nullptr || gemm_config->nr < 16 || sizeof(size_t) != 8) {
    GTEST_SKIP();
  }
  const size_t k =
      static_cast<size_t>(UINT64_C(1) << 63) / (gemm_config->nr / 4);
  const uint16_t scale = math_cvt_bf16_fp32(1.0f);
  const uint8_t kernel = 0x88;
  const float bias = 0.0f;
  xnn_operator_t op = nullptr;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_create_fully_connected_nc_qp8_f32_qb4w(
                /*input_channels=*/k, /*output_channels=*/1, /*input_stride=*/k,
                /*output_stride=*/1, /*block_size=*/k, /*kernel_zero_point=*/8,
                &scale, &kernel, &bias, -std::numeric_limits<float>::infinity(),
                +std::numeric_limits<float>::infinity(), /*flags=*/0,
                /*weights_cache=*/nullptr, &op));
  EXPECT_EQ(op, nullptr);
}

TEST(FULLY_CONNECTED_NC_QP8_F32_QB4W, weights_cache_seed_includes_zero_point) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  if (xnn_init_qp8_f32_qb4w_gemm_config() == nullptr) {
    GTEST_SKIP();
  }
  xnn_weights_cache_t base_cache = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_weights_cache(&base_cache));
  std::unique_ptr<xnn_weights_cache_provider,
                  decltype(&xnn_delete_weights_cache)>
      auto_cache(base_cache, xnn_delete_weights_cache);

  struct RecordingCache {
    xnn_weights_cache_t base;
    std::vector<uint32_t> lookup_seeds;
    std::vector<uint32_t> insert_seeds;
  } recording{base_cache, {}, {}};

  xnn_weights_cache_provider provider{};
  provider.context = &recording;
  provider.look_up = [](void* ctx,
                        const struct xnn_weights_cache_look_up_key* key) {
    auto* rec = static_cast<RecordingCache*>(ctx);
    rec->lookup_seeds.push_back(key->seed);
    return rec->base->look_up(rec->base->context, key);
  };
  provider.reserve_space = [](void* ctx, size_t n) {
    auto* rec = static_cast<RecordingCache*>(ctx);
    return rec->base->reserve_space(rec->base->context, n);
  };
  provider.look_up_or_insert =
      [](void* ctx, const struct xnn_weights_cache_look_up_key* key, void* ptr,
         size_t size) {
        auto* rec = static_cast<RecordingCache*>(ctx);
        rec->insert_seeds.push_back(key->seed);
        return rec->base->look_up_or_insert(rec->base->context, key, ptr, size);
      };
  provider.is_finalized = [](void* ctx) {
    auto* rec = static_cast<RecordingCache*>(ctx);
    return rec->base->is_finalized(rec->base->context);
  };
  provider.offset_to_addr = [](void* ctx, size_t offset) {
    auto* rec = static_cast<RecordingCache*>(ctx);
    return rec->base->offset_to_addr(rec->base->context, offset);
  };
  provider.delete_cache = [](void* ctx) {
    auto* rec = static_cast<RecordingCache*>(ctx);
    return rec->base->delete_cache(rec->base->context);
  };

  constexpr size_t kInputChannels = 64;
  constexpr size_t kOutputChannels = 16;
  constexpr size_t kBlockSize = 32;
  const std::vector<uint8_t> kernel(kInputChannels * kOutputChannels / 2, 0x12);
  const std::vector<uint16_t> scales(
      kOutputChannels * (kInputChannels / kBlockSize),
      math_cvt_bf16_fp32(1.0f));
  const std::vector<float> bias(kOutputChannels, 0.0f);

  for (const uint32_t flags :
       {uint32_t{0}, uint32_t{XNN_FLAG_TRANSPOSE_WEIGHTS}}) {
    for (const uint8_t zp : {uint8_t{8}, uint8_t{0}}) {
      xnn_operator_t op = nullptr;
      ASSERT_EQ(
          xnn_status_success,
          xnn_create_fully_connected_nc_qp8_f32_qb4w(
              kInputChannels, kOutputChannels, kInputChannels, kOutputChannels,
              kBlockSize, zp, scales.data(), kernel.data(), bias.data(),
              -std::numeric_limits<float>::infinity(),
              +std::numeric_limits<float>::infinity(), flags, &provider, &op));
      ASSERT_EQ(xnn_status_success, xnn_delete_operator(op));
    }
  }

  ASSERT_EQ(recording.lookup_seeds.size(), 4u);
  EXPECT_EQ(recording.lookup_seeds, recording.insert_seeds);
  for (size_t i = 0; i < recording.lookup_seeds.size(); ++i) {
    for (size_t j = i + 1; j < recording.lookup_seeds.size(); ++j) {
      EXPECT_NE(recording.lookup_seeds[i], recording.lookup_seeds[j]);
    }
  }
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

TEST(FULLY_CONNECTED_NC_QP8_F32_QC8W, prepack_lhs_with_input_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));

  constexpr size_t batch_size = 4;
  constexpr size_t input_channels = 22;
  constexpr size_t input_stride = 29;
  constexpr size_t output_channels = 19;

  xnnpack::Buffer<float> input_contiguous(batch_size * input_channels,
                                          xnnpack::XnnExtraBytes);
  xnnpack::Buffer<float> input_strided(
      (batch_size - 1) * input_stride + input_channels, xnnpack::XnnExtraBytes);
  std::fill(input_strided.begin(), input_strided.end(), 100.0f);
  for (size_t i = 0; i < batch_size; ++i) {
    for (size_t k = 0; k < input_channels; ++k) {
      const float val =
          static_cast<float>(static_cast<int>((i * 7 + k) % 13) - 6) * 0.25f;
      input_contiguous[i * input_channels + k] = val;
      input_strided[i * input_stride + k] = val;
    }
  }

  xnnpack::Buffer<int8_t> kernel(output_channels * input_channels);
  for (size_t n = 0; n < output_channels; ++n) {
    for (size_t k = 0; k < input_channels; ++k) {
      kernel[n * input_channels + k] =
          static_cast<int8_t>(static_cast<int>((n * 5 + k) % 21) - 10);
    }
  }
  xnnpack::Buffer<float> kernel_scale(output_channels, 0.5f);
  xnnpack::Buffer<float> bias(output_channels, 0.25f);

  std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)> threadpool(
      pthreadpool_create(2), pthreadpool_destroy);
  if (pthreadpool_get_threads_count(threadpool.get()) <= 1) {
    GTEST_SKIP();
  }

  auto run_prepacked = [&](size_t stride, const float* input_data,
                           xnnpack::Buffer<float>& output) {
    xnn_operator_t op = nullptr;
    const xnn_status status = xnn_create_fully_connected_nc_qp8_f32_qc8w(
        input_channels, output_channels, stride, output_channels,
        kernel_scale.data(), kernel.data(), bias.data(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(), XNN_FLAG_INLINE_LHS_PACKING,
        /*weights_cache=*/nullptr, &op);
    if (status == xnn_status_unsupported_hardware) {
      return false;
    }
    EXPECT_EQ(xnn_status_success, status);
    std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
        op, xnn_delete_operator);

    size_t workspace_size = 0;
    EXPECT_EQ(xnn_status_success,
              xnn_reshape_fully_connected_nc_qp8_f32_qc8w(
                  op, batch_size, &workspace_size, threadpool.get()));
    EXPECT_EQ(op->num_compute_invocations, 2);

    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> workspace(
        workspace_size);
    EXPECT_EQ(xnn_status_success,
              xnn_setup_fully_connected_nc_qp8_f32_qc8w(
                  op, reinterpret_cast<const int8_t*>(input_data),
                  output.data(), workspace.data()));
    EXPECT_EQ(xnn_status_success, xnn_run_operator(op, threadpool.get()));
    return true;
  };

  xnnpack::Buffer<float> output_ref(batch_size * output_channels, 0.0f);
  xnnpack::Buffer<float> output_strided(batch_size * output_channels, 0.0f);
  if (!run_prepacked(input_channels, input_contiguous.data(), output_ref)) {
    GTEST_SKIP();
  }
  ASSERT_TRUE(
      run_prepacked(input_stride, input_strided.data(), output_strided));
  EXPECT_EQ(output_strided, output_ref);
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

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W, reshape_zeroes_workspace_size) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kK = 16;
  constexpr size_t kN = 16;
  std::vector<float> kernel_scale(kN, 1.0f);
  std::vector<int8_t> kernel(kN * kK, 1);
  std::vector<float> bias(kN, 0.0f);

  xnn_operator_t op = nullptr;
  const xnn_status status = xnn_create_fully_connected_nc_qd8_f32_qc8w(
      kK, kN, /*input_stride=*/kK, /*output_stride=*/kN, kernel_scale.data(),
      kernel.data(), bias.data(), -std::numeric_limits<float>::infinity(),
      +std::numeric_limits<float>::infinity(), /*flags=*/0,
      /*weights_cache=*/nullptr, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "QD8_F32_QC8W GEMM is unavailable on this target";
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  size_t workspace_size = 12345;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_qd8_f32_qc8w(
                op, /*batch_size=*/0, &workspace_size,
                /*threadpool=*/nullptr));
  EXPECT_EQ(workspace_size, 0u);

  workspace_size = 12345;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_qd8_f32_qc8w(
                op, /*batch_size=*/4, &workspace_size,
                /*threadpool=*/nullptr));
  EXPECT_EQ(workspace_size, 0u);
}

TEST(FULLY_CONNECTED_NC_PF32,
     reshape_zeroes_workspace_size_without_inline_packing) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kK = 16;
  constexpr size_t kN = 16;
  std::vector<float> kernel(kN * kK, 1.0f);
  std::vector<float> bias(kN, 0.0f);

  xnn_operator_t op = nullptr;
  const xnn_status status = xnn_create_fully_connected_nc_pf32(
      kK, kN, /*input_stride=*/kK, /*output_stride=*/kN, kernel.data(),
      bias.data(), -std::numeric_limits<float>::infinity(),
      +std::numeric_limits<float>::infinity(), /*flags=*/0,
      /*weights_cache=*/nullptr, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "PF32 GEMM is unavailable on this target";
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  size_t workspace_size = 12345;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_pf32(op, /*batch_size=*/0,
                                                &workspace_size,
                                                /*threadpool=*/nullptr));
  EXPECT_EQ(workspace_size, 0u);

  workspace_size = 12345;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_pf32(op, /*batch_size=*/4,
                                                &workspace_size,
                                                /*threadpool=*/nullptr));
  EXPECT_EQ(workspace_size, 0u);
}

TEST(FULLY_CONNECTED_NC_QD8_F16_QC8W,
     fx_qd8_packed_size_overflow_returns_size_max) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  const struct xnn_pack_lh_config* configs[] = {
      xnn_init_f16_qdint8_pack_lh_config(),
      xnn_init_f16_qdint8_row_sums_pack_lh_config(),
      xnn_init_f32_qdint8_pack_lh_config(),
      xnn_init_f32_qdint8_row_sums_pack_lh_config(),
      xnn_init_bf16_qdint8_pack_lh_config(),
      xnn_init_qp8_pack_lh_config(),
  };
  for (const struct xnn_pack_lh_config* config : configs) {
    ASSERT_NE(config, nullptr);
    ASSERT_NE(config->size_fn, nullptr);
    // Overflow in m * per_row_bytes.
    EXPECT_EQ(config->size_fn(/*m=*/SIZE_MAX / 8, /*k=*/1, /*mr=*/4, /*kr=*/8,
                              /*sr=*/1),
              SIZE_MAX);
    // Overflow in round_up(m, mr).
    EXPECT_EQ(
        config->size_fn(/*m=*/SIZE_MAX, /*k=*/1, /*mr=*/4, /*kr=*/8, /*sr=*/1),
        SIZE_MAX);
    // Overflow in round_up(k, kr * sr).
    EXPECT_EQ(
        config->size_fn(/*m=*/4, /*k=*/SIZE_MAX, /*mr=*/4, /*kr=*/8, /*sr=*/1),
        SIZE_MAX);
    // Overflow in per_row_bytes addition.
    EXPECT_EQ(config->size_fn(/*m=*/4, /*k=*/SIZE_MAX - 7, /*mr=*/4, /*kr=*/8,
                              /*sr=*/1),
              SIZE_MAX);
  }
}

namespace {

xnn_gemm_ukernel_fn g_wrapped_f32_gemv = nullptr;
int g_wrapped_f32_mr2_calls = 0;

void wrapped_f32_gemm_mr2(size_t mr, size_t nc, size_t kc, const void* a,
                          size_t a_stride, const void* w, void* c,
                          size_t cm_stride, size_t cn_stride,
                          const void* params) {
  ++g_wrapped_f32_mr2_calls;
  for (size_t i = 0; i < mr; ++i) {
    g_wrapped_f32_gemv(
        /*mr=*/1, nc, kc,
        reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(a) +
                                      i * a_stride),
        a_stride, w,
        reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(c) + i * cm_stride),
        cm_stride, cn_stride, params);
  }
}

xnn_dqgemm_ukernel_fn g_wrapped_qd8_gemv = nullptr;
int g_wrapped_qd8_mr2_calls = 0;

void wrapped_qd8_gemm_mr2(
    size_t mr, size_t nc, size_t kc, const void* a, size_t a_stride,
    const void* w, void* c, size_t cm_stride, size_t cn_stride,
    const void* params,
    const struct xnn_qd8_quantization_params* quantization_params) {
  ++g_wrapped_qd8_mr2_calls;
  for (size_t i = 0; i < mr; ++i) {
    g_wrapped_qd8_gemv(
        /*mr=*/1, nc, kc,
        reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(a) +
                                      i * a_stride),
        a_stride, w,
        reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(c) + i * cm_stride),
        cm_stride, cn_stride, params, &quantization_params[i]);
  }
}

}  // namespace

TEST(FULLY_CONNECTED_NC_F32, heuristic_mr_selects_intermediate_kernel) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kK = 16;
  constexpr size_t kN = 16;
  std::vector<float> kernel(kN * kK, 1.0f);
  std::vector<float> bias(kN, 0.5f);

  xnn_operator_t op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_fully_connected_nc_f32(
                kK, kN, /*input_stride=*/kK, /*output_stride=*/kN,
                kernel.data(), bias.data(),
                -std::numeric_limits<float>::infinity(),
                +std::numeric_limits<float>::infinity(), /*flags=*/0,
                /*weights_cache=*/nullptr, &op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  struct xnn_ukernel_gemm* gemm = &op->ukernel.gemm_ukernels->gemm;
  if (gemm->mr < 3 ||
      gemm->gemm_cases[0].function[XNN_UARCH_DEFAULT] == nullptr) {
    GTEST_SKIP()
        << "Requires max_mr >= 3 and mr=1 kernel to test intermediate MR";
  }
  g_wrapped_f32_gemv = gemm->gemm_cases[0].function[XNN_UARCH_DEFAULT];
  g_wrapped_f32_mr2_calls = 0;
  gemm->gemm_cases[1] = xnn_init_hmp_gemm_ukernel(wrapped_f32_gemm_mr2);

  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_f32(op, /*batch_size=*/2,
                                               /*threadpool=*/nullptr));
  EXPECT_EQ(op->dynamic_context.gemm->gemm.mr, 2u);

  std::vector<float> input(2 * kK, 1.0f);
  std::vector<float> output(2 * kN, 0.0f);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_fully_connected_nc_f32(op, input.data(), output.data()));
  ASSERT_EQ(xnn_status_success, xnn_run_operator(op, /*threadpool=*/nullptr));
  EXPECT_GT(g_wrapped_f32_mr2_calls, 0);
  for (float v : output) {
    EXPECT_FLOAT_EQ(v, static_cast<float>(kK) + 0.5f);
  }
}

TEST(FULLY_CONNECTED_NC_QD8_F32_QC8W,
     heuristic_mr_updates_mr_packed_for_inline_lhs_packing) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kK = 16;
  constexpr size_t kN = 16;
  std::vector<float> kernel_scale(kN, 1.0f);
  std::vector<int8_t> kernel(kN * kK, 1);
  std::vector<float> bias(kN, 0.0f);

  xnn_operator_t op = nullptr;
  const xnn_status status = xnn_create_fully_connected_nc_qd8_f32_qc8w(
      kK, kN, /*input_stride=*/kK, /*output_stride=*/kN, kernel_scale.data(),
      kernel.data(), bias.data(), -std::numeric_limits<float>::infinity(),
      +std::numeric_limits<float>::infinity(), XNN_FLAG_INLINE_LHS_PACKING,
      /*weights_cache=*/nullptr, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "QD8_F32_QC8W GEMM is unavailable on this target";
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  struct xnn_ukernel_gemm* gemm = &op->ukernel.gemm_ukernels->gemm;
  if (gemm->mr < 3 ||
      gemm->gemm_cases[0].function[XNN_UARCH_DEFAULT] == nullptr) {
    GTEST_SKIP()
        << "Requires max_mr >= 3 and mr=1 kernel to test intermediate MR";
  }
  g_wrapped_qd8_gemv = reinterpret_cast<xnn_dqgemm_ukernel_fn>(
      gemm->gemm_cases[0].function[XNN_UARCH_DEFAULT]);
  g_wrapped_qd8_mr2_calls = 0;
  gemm->gemm_cases[1] = xnn_init_hmp_gemm_ukernel(
      reinterpret_cast<xnn_gemm_ukernel_fn>(wrapped_qd8_gemm_mr2));

  size_t workspace_size = 0;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_qd8_f32_qc8w(
                op, /*batch_size=*/2, &workspace_size,
                /*threadpool=*/nullptr));
  EXPECT_EQ(op->dynamic_context.gemm->gemm.mr, 2u);
  EXPECT_EQ(op->dynamic_context.gemm->gemm.mr_packed, 2u);

  std::vector<float> input(2 * kK, 1.0f);
  std::vector<float> output(2 * kN, 0.0f);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> workspace(workspace_size);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_fully_connected_nc_qd8_f32_qc8w(
                op, reinterpret_cast<const int8_t*>(input.data()),
                output.data(), workspace.data(),
                /*quantization_params=*/nullptr));
  ASSERT_EQ(xnn_status_success, xnn_run_operator(op, /*threadpool=*/nullptr));
  EXPECT_GT(g_wrapped_qd8_mr2_calls, 0);
  for (float v : output) {
    EXPECT_NEAR(v, static_cast<float>(kK), 1e-2f);
  }
}

TEST(FULLY_CONNECTED_NC_PF32,
     heuristic_mr_preserves_mr_packed_for_batch_gt_1) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kK = 16;
  constexpr size_t kN = 16;
  std::vector<float> kernel(kN * kK, 1.0f);
  std::vector<float> bias(kN, 0.0f);

  xnn_operator_t op = nullptr;
  const xnn_status status = xnn_create_fully_connected_nc_pf32(
      kK, kN, /*input_stride=*/kK, /*output_stride=*/kN, kernel.data(),
      bias.data(), -std::numeric_limits<float>::infinity(),
      +std::numeric_limits<float>::infinity(), /*flags=*/0,
      /*weights_cache=*/nullptr, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "PF32 GEMM is unavailable on this target";
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  size_t workspace_size = 0;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_fully_connected_nc_pf32(op, /*batch_size=*/2,
                                                &workspace_size,
                                                /*threadpool=*/nullptr));
  EXPECT_EQ(op->dynamic_context.gemm->gemm.mr,
            op->ukernel.gemm_ukernels->gemm.mr);
  EXPECT_EQ(op->dynamic_context.gemm->gemm.mr_packed,
            op->ukernel.gemm_ukernels->gemm.mr_packed);
}
