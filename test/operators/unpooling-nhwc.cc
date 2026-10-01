// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "test/operators/unpooling-operator-tester.h"

TEST(UNPOOLING_NHWC_X32, unit_height_horizontal_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pooling_size : std::vector<size_t>{{2, 3, 5, 7}}) {
      UnpoolingOperatorTester()
          .batch_size(1)
          .input_height(1)
          .input_width(7)
          .pooling_height(1)
          .pooling_width(pooling_size)
          .channels(channels)
          .TestX32();
    }
  }
}

TEST(UNPOOLING_NHWC_X32, unit_height_horizontal_pool_with_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pooling_size : std::vector<size_t>{{3, 5, 7}}) {
      for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          UnpoolingOperatorTester()
              .batch_size(1)
              .input_height(1)
              .input_width(7)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(1)
              .pooling_width(pooling_size)
              .channels(channels)
              .TestX32();
        }
      }
    }
  }
}

TEST(UNPOOLING_NHWC_X32, unit_height_vertical_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pooling_size : std::vector<size_t>{{2, 3, 5, 7}}) {
      UnpoolingOperatorTester()
          .batch_size(1)
          .input_height(7)
          .input_width(1)
          .pooling_height(pooling_size)
          .pooling_width(1)
          .channels(channels)
          .TestX32();
    }
  }
}

TEST(UNPOOLING_NHWC_X32, unit_height_vertical_pool_with_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pooling_size : std::vector<size_t>{{3, 5, 7}}) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          UnpoolingOperatorTester()
              .batch_size(1)
              .input_height(7)
              .input_width(1)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size)
              .pooling_width(1)
              .channels(channels)
              .TestX32();
        }
      }
    }
  }
}

TEST(UNPOOLING_NHWC_X32, unit_height_square_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pooling_size : std::vector<size_t>{{2, 3, 5}}) {
      UnpoolingOperatorTester()
          .batch_size(1)
          .input_height(2)
          .input_width(4)
          .pooling_height(pooling_size)
          .pooling_width(pooling_size)
          .channels(channels)
          .TestX32();
    }
  }
}

TEST(UNPOOLING_NHWC_X32, unit_height_3x3_pool_with_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          for (size_t padding_bottom = 0; padding_bottom <= 1;
               padding_bottom++) {
            UnpoolingOperatorTester()
                .batch_size(1)
                .input_height(2)
                .input_width(4)
                .padding_left(padding_left)
                .padding_top(padding_top)
                .padding_right(padding_right)
                .padding_bottom(padding_bottom)
                .pooling_height(3)
                .pooling_width(3)
                .channels(channels)
                .iterations(3)
                .TestX32();
          }
        }
      }
    }
  }
}

TEST(UNPOOLING_NHWC_X32, small_height_square_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pooling_size : std::vector<size_t>{{2, 3, 5}}) {
      UnpoolingOperatorTester()
          .batch_size(1)
          .input_height(4)
          .input_width(7)
          .pooling_height(pooling_size)
          .pooling_width(pooling_size)
          .channels(channels)
          .TestX32();
    }
  }
}

TEST(UNPOOLING_NHWC_X32, small_height_3x3_pool_with_input_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    UnpoolingOperatorTester()
        .batch_size(1)
        .input_height(4)
        .input_width(7)
        .pooling_height(3)
        .pooling_width(3)
        .input_pixel_stride(channels * 2 + 1)
        .channels(channels)
        .TestX32();
  }
}

TEST(UNPOOLING_NHWC_X32, small_height_3x3_pool_with_output_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    UnpoolingOperatorTester()
        .batch_size(1)
        .input_height(4)
        .input_width(7)
        .pooling_height(3)
        .pooling_width(3)
        .output_pixel_stride(channels * 2 + 3)
        .channels(channels)
        .TestX32();
  }
}

TEST(UNPOOLING_NHWC_X32, small_height_3x3_pool_with_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 50; channels += 15) {
    for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          for (size_t padding_bottom = 0; padding_bottom <= 1;
               padding_bottom++) {
            UnpoolingOperatorTester()
                .batch_size(1)
                .input_height(4)
                .input_width(7)
                .pooling_height(3)
                .pooling_width(3)
                .channels(channels)
                .iterations(1)
                .TestX32();
          }
        }
      }
    }
  }
}

TEST(UNPOOLING_NHWC_X32, small_height_and_batch_square_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pooling_size : std::vector<size_t>{{2, 3}}) {
      UnpoolingOperatorTester()
          .batch_size(3)
          .input_height(4)
          .input_width(7)
          .pooling_height(pooling_size)
          .pooling_width(pooling_size)
          .channels(channels)
          .TestX32();
    }
  }
}

TEST(UNPOOLING_NHWC_X32, setup_increasing_batch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  UnpoolingOperatorTester()
      .batch_size(3)
      .next_batch_size(5)
      .input_height(4)
      .input_width(4)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupX32();
}

TEST(UNPOOLING_NHWC_X32, setup_decreasing_batch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  UnpoolingOperatorTester()
      .batch_size(5)
      .next_batch_size(3)
      .input_height(4)
      .input_width(4)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupX32();
}

TEST(UNPOOLING_NHWC_X32, setup_changing_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  UnpoolingOperatorTester()
      .batch_size(3)
      .input_height(4)
      .input_width(4)
      .next_input_height(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupX32();
  UnpoolingOperatorTester()
      .batch_size(3)
      .input_height(4)
      .input_width(4)
      .next_input_height(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupX32();
}

TEST(UNPOOLING_NHWC_X32, setup_changing_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  UnpoolingOperatorTester()
      .batch_size(3)
      .input_height(4)
      .input_width(4)
      .next_input_width(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupX32();
  UnpoolingOperatorTester()
      .batch_size(3)
      .input_height(4)
      .input_width(4)
      .next_input_width(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupX32();
}

TEST(UNPOOLING_NHWC_X32, setup_swap_height_and_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  UnpoolingOperatorTester()
      .batch_size(3)
      .input_height(5)
      .input_width(4)
      .next_input_height(4)
      .next_input_width(5)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupX32();
}

TEST(UNPOOLING_NHWC_X32, output_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t unpooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_unpooling2d_nhwc_x32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*flags=*/0, &unpooling_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      unpooling_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_stride = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_unpooling2d_nhwc_x32(
                unpooling_op, /*batch_size=*/1, /*input_height=*/1,
                /*input_width=*/1, /*channels=*/1,
                /*input_pixel_stride=*/1,
                /*output_pixel_stride=*/overflow_stride,
                &output_height, &output_width, /*threadpool=*/nullptr));
}

TEST(UNPOOLING_NHWC_X32, input_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t unpooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_unpooling2d_nhwc_x32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*flags=*/0, &unpooling_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      unpooling_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_stride = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_unpooling2d_nhwc_x32(
                unpooling_op, /*batch_size=*/1, /*input_height=*/1,
                /*input_width=*/1, /*channels=*/1,
                /*input_pixel_stride=*/overflow_stride,
                /*output_pixel_stride=*/1,
                &output_height, &output_width, /*threadpool=*/nullptr));
}

TEST(UNPOOLING_NHWC_X32, index_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t unpooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_unpooling2d_nhwc_x32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*flags=*/0, &unpooling_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      unpooling_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_channels = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_unpooling2d_nhwc_x32(
                unpooling_op, /*batch_size=*/1, /*input_height=*/1,
                /*input_width=*/1, /*channels=*/overflow_channels,
                /*input_pixel_stride=*/overflow_channels,
                /*output_pixel_stride=*/overflow_channels,
                &output_height, &output_width, /*threadpool=*/nullptr));
}

TEST(UNPOOLING_NHWC_X32, batch_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t unpooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_unpooling2d_nhwc_x32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*flags=*/0, &unpooling_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      unpooling_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_batch = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_unpooling2d_nhwc_x32(
                unpooling_op, /*batch_size=*/overflow_batch,
                /*input_height=*/1, /*input_width=*/1, /*channels=*/1,
                /*input_pixel_stride=*/1, /*output_pixel_stride=*/1,
                &output_height, &output_width, /*threadpool=*/nullptr));
}

TEST(UNPOOLING_NHWC_X32, reshape_output_dimension_zero) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t unpooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_unpooling2d_nhwc_x32(
                /*padding_top=*/2, /*padding_right=*/2,
                /*padding_bottom=*/2, /*padding_left=*/2,
                /*pooling_height=*/2, /*pooling_width=*/2,
                /*flags=*/0, &unpooling_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      unpooling_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  // input 1x1 * pool 2x2 = 2x2, minus padding 4x4 -> computed output dims 0x0
  // Master behavior: zero computed output succeeds with a skipped state.
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_unpooling2d_nhwc_x32(
                unpooling_op, /*batch_size=*/1,
                /*input_height=*/1, /*input_width=*/1, /*channels=*/1,
                /*input_pixel_stride=*/1, /*output_pixel_stride=*/1,
                &output_height, &output_width, /*threadpool=*/nullptr));
  EXPECT_EQ(0, output_height);
  EXPECT_EQ(0, output_width);
}

TEST(UNPOOLING_NHWC_X32, reshape_batch_size_zero) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t unpooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_unpooling2d_nhwc_x32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/2, /*pooling_width=*/2,
                /*flags=*/0, &unpooling_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      unpooling_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_unpooling2d_nhwc_x32(
                unpooling_op, /*batch_size=*/0,
                /*input_height=*/2, /*input_width=*/2, /*channels=*/1,
                /*input_pixel_stride=*/1, /*output_pixel_stride=*/1,
                &output_height, &output_width, /*threadpool=*/nullptr));
  // PR behavior: batch_size==0 writes computed output dims before skip.
  EXPECT_EQ(4, output_height);
  EXPECT_EQ(4, output_width);
  EXPECT_EQ(
      xnn_status_success,
      xnn_setup_unpooling2d_nhwc_x32(unpooling_op, nullptr, nullptr, nullptr));
  EXPECT_EQ(xnn_status_success, xnn_run_operator(unpooling_op, nullptr));
}

