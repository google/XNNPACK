// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/config.h"
#include "test/operators/argmax-pooling-operator-tester.h"

constexpr size_t max_pooling_size = 25;

TEST(ARGMAX_POOLING_NHWC_F32, unit_batch_small_1xM_pool) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      ArgmaxPoolingOperatorTester()
          .batch_size(1)
          .input_height(2)
          .input_width(pool_size + 2)
          .pooling_height(1)
          .pooling_width(pool_size)
          .channels(channels)
          .TestF32();
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, unit_batch_small_1xM_pool_with_padding) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 3; pool_size <= max_pooling_size; pool_size++) {
      for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          ArgmaxPoolingOperatorTester()
              .batch_size(1)
              .input_height(2)
              .input_width(pool_size + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(1)
              .pooling_width(pool_size)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, unit_batch_small_1xM_pool_with_tf_same_padding) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 3; pool_size <= max_pooling_size; pool_size++) {
      for (size_t input_width = pool_size + 1; input_width <= pool_size;
           input_width++) {
        ArgmaxPoolingOperatorTester()
            .batch_size(1)
            .input_height(2)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(1)
            .pooling_width(pool_size)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, unit_batch_small_Mx1_pool) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      ArgmaxPoolingOperatorTester()
          .batch_size(1)
          .input_height(pool_size + 1)
          .input_width(3)
          .pooling_height(pool_size)
          .pooling_width(1)
          .channels(channels)
          .TestF32();
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, unit_batch_small_Mx1_pool_with_padding) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          ArgmaxPoolingOperatorTester()
              .batch_size(1)
              .input_height(pool_size + 1)
              .input_width(3)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pool_size)
              .pooling_width(1)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, unit_batch_small_Mx1_pool_with_tf_same_padding) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      for (size_t input_height = pool_size + 1; input_height <= pool_size * 2;
           input_height++) {
        ArgmaxPoolingOperatorTester()
            .batch_size(1)
            .input_height(input_height)
            .input_width(3)
            .padding_tf_same(true)
            .pooling_height(pool_size)
            .pooling_width(1)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, unit_batch_small_pool_with_input_stride) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      ArgmaxPoolingOperatorTester()
          .batch_size(1)
          .input_height(pool_size + 1)
          .input_width(3)
          .pooling_height(pool_size)
          .pooling_width(1)
          .channels(channels)
          .input_pixel_stride(5 * channels)
          .TestF32();
      ArgmaxPoolingOperatorTester()
          .batch_size(1)
          .input_height(2)
          .input_width(pool_size + 2)
          .pooling_height(1)
          .pooling_width(pool_size)
          .channels(channels)
          .input_pixel_stride(5 * channels)
          .TestF32();
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, unit_batch_small_pool_with_output_stride) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      ArgmaxPoolingOperatorTester()
          .batch_size(1)
          .input_height(pool_size + 1)
          .input_width(3)
          .pooling_height(pool_size)
          .pooling_width(1)
          .channels(channels)
          .output_pixel_stride(5 * channels)
          .TestF32();
      ArgmaxPoolingOperatorTester()
          .batch_size(1)
          .input_height(2)
          .input_width(pool_size + 2)
          .pooling_height(1)
          .pooling_width(pool_size)
          .channels(channels)
          .output_pixel_stride(5 * channels)
          .TestF32();
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, small_batch_small_pool) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      ArgmaxPoolingOperatorTester()
          .batch_size(3)
          .input_height(pool_size + 1)
          .input_width(3)
          .pooling_height(pool_size)
          .pooling_width(1)
          .channels(channels)
          .TestF32();
      ArgmaxPoolingOperatorTester()
          .batch_size(3)
          .input_height(2)
          .input_width(pool_size + 2)
          .pooling_height(1)
          .pooling_width(pool_size)
          .channels(channels)
          .TestF32();
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, small_batch_small_pool_with_input_stride) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      ArgmaxPoolingOperatorTester()
          .batch_size(3)
          .input_height(pool_size + 1)
          .input_width(3)
          .pooling_height(pool_size)
          .pooling_width(1)
          .channels(channels)
          .input_pixel_stride(5 * channels)
          .TestF32();
      ArgmaxPoolingOperatorTester()
          .batch_size(3)
          .input_height(2)
          .input_width(pool_size + 2)
          .pooling_height(1)
          .pooling_width(pool_size)
          .channels(channels)
          .input_pixel_stride(5 * channels)
          .TestF32();
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, small_batch_small_pool_with_output_stride) {
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t pool_size = 2; pool_size <= max_pooling_size; pool_size++) {
      ArgmaxPoolingOperatorTester()
          .batch_size(3)
          .input_height(pool_size + 1)
          .input_width(3)
          .pooling_height(pool_size)
          .pooling_width(1)
          .channels(channels)
          .output_pixel_stride(5 * channels)
          .TestF32();
      ArgmaxPoolingOperatorTester()
          .batch_size(3)
          .input_height(2)
          .input_width(pool_size + 2)
          .pooling_height(1)
          .pooling_width(pool_size)
          .channels(channels)
          .output_pixel_stride(5 * channels)
          .TestF32();
    }
  }
}

TEST(ARGMAX_POOLING_NHWC_F32, setup_increasing_batch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ArgmaxPoolingOperatorTester()
      .batch_size(3)
      .next_batch_size(5)
      .input_height(8)
      .input_width(8)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(ARGMAX_POOLING_NHWC_F32, setup_decreasing_batch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ArgmaxPoolingOperatorTester()
      .batch_size(5)
      .next_batch_size(3)
      .input_height(8)
      .input_width(8)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(ARGMAX_POOLING_NHWC_F32, setup_changing_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ArgmaxPoolingOperatorTester()
      .batch_size(3)
      .input_height(8)
      .input_width(8)
      .next_input_height(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
  ArgmaxPoolingOperatorTester()
      .batch_size(3)
      .input_height(8)
      .input_width(8)
      .next_input_height(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(ARGMAX_POOLING_NHWC_F32, setup_changing_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ArgmaxPoolingOperatorTester()
      .batch_size(3)
      .input_height(8)
      .input_width(8)
      .next_input_width(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
  ArgmaxPoolingOperatorTester()
      .batch_size(3)
      .input_height(8)
      .input_width(8)
      .next_input_width(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(ARGMAX_POOLING_NHWC_F32, setup_swap_height_and_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ArgmaxPoolingOperatorTester()
      .batch_size(3)
      .input_height(9)
      .input_width(8)
      .next_input_height(8)
      .next_input_width(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(ARGMAX_POOLING_NHWC_F32, setup_zero_output_dimensions) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  const struct xnn_argmaxpool_config* argmaxpool_config =
      xnn_init_f32_argmaxpool_config();
  ASSERT_NE(argmaxpool_config, nullptr);

  xnn_operator_t argmax_pooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_argmax_pooling2d_nhwc_f32(
                /*input_padding_top=*/0, /*input_padding_right=*/0,
                /*input_padding_bottom=*/0, /*input_padding_left=*/0,
                /*pooling_height=*/4, /*pooling_width=*/4, /*flags=*/0,
                &argmax_pooling_op));
  ASSERT_NE(nullptr, argmax_pooling_op);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)>
      auto_argmax_pooling_op(argmax_pooling_op, xnn_delete_operator);

  xnnpack::Buffer<float> input(8 * 8, 1.0f, xnnpack::XnnExtraBytes);
  xnnpack::Buffer<float> output(2 * 2, 0.0f);
  xnnpack::Buffer<uint32_t> index(2 * 2, 0);

  size_t output_height = 0;
  size_t output_width = 0;

  // Initial reshape with non-zero output allocates indirection_buffer.
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_argmax_pooling2d_nhwc_f32(
                argmax_pooling_op, /*batch_size=*/1, /*input_height=*/4,
                /*input_width=*/4, /*channels=*/1, /*input_pixel_stride=*/1,
                /*output_pixel_stride=*/1, &output_height, &output_width,
                /*threadpool=*/nullptr));
  EXPECT_EQ(output_height, 1);
  EXPECT_EQ(output_width, 1);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_argmax_pooling2d_nhwc_f32(
                argmax_pooling_op, input.data(), output.data(), index.data()));
  ASSERT_EQ(xnn_status_success,
            xnn_run_operator(argmax_pooling_op, /*threadpool=*/nullptr));

  // Subsequent reshape with input_height < pooling_height yields output_height
  // == 0 and must not pass size 0 to realloc (causing a double-free).
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_argmax_pooling2d_nhwc_f32(
                argmax_pooling_op, /*batch_size=*/1, /*input_height=*/1,
                /*input_width=*/4, /*channels=*/1, /*input_pixel_stride=*/1,
                /*output_pixel_stride=*/1, &output_height, &output_width,
                /*threadpool=*/nullptr));
  EXPECT_EQ(output_height, 0);
  EXPECT_EQ(output_width, 1);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_argmax_pooling2d_nhwc_f32(
                argmax_pooling_op, input.data(), output.data(), index.data()));
  ASSERT_EQ(xnn_status_success,
            xnn_run_operator(argmax_pooling_op, /*threadpool=*/nullptr));

  // Subsequent reshape with input_width < pooling_width yields output_width == 0
  // and must not underflow (output_width - 1).
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_argmax_pooling2d_nhwc_f32(
                argmax_pooling_op, /*batch_size=*/1, /*input_height=*/4,
                /*input_width=*/1, /*channels=*/1, /*input_pixel_stride=*/1,
                /*output_pixel_stride=*/1, &output_height, &output_width,
                /*threadpool=*/nullptr));
  EXPECT_EQ(output_height, 1);
  EXPECT_EQ(output_width, 0);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_argmax_pooling2d_nhwc_f32(
                argmax_pooling_op, input.data(), output.data(), index.data()));
  ASSERT_EQ(xnn_status_success,
            xnn_run_operator(argmax_pooling_op, /*threadpool=*/nullptr));

  // Reshaping back to non-zero output dimensions succeeds and runs normally.
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_argmax_pooling2d_nhwc_f32(
                argmax_pooling_op, /*batch_size=*/1, /*input_height=*/8,
                /*input_width=*/8, /*channels=*/1, /*input_pixel_stride=*/1,
                /*output_pixel_stride=*/1, &output_height, &output_width,
                /*threadpool=*/nullptr));
  EXPECT_EQ(output_height, 2);
  EXPECT_EQ(output_width, 2);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_argmax_pooling2d_nhwc_f32(
                argmax_pooling_op, input.data(), output.data(), index.data()));
  ASSERT_EQ(xnn_status_success,
            xnn_run_operator(argmax_pooling_op, /*threadpool=*/nullptr));

  ASSERT_EQ(xnn_status_success,
            xnn_delete_operator(auto_argmax_pooling_op.release()));
}

TEST(ARGMAX_POOLING_NHWC_F32, output_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t argmax_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_argmax_pooling2d_nhwc_f32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*flags=*/0, &argmax_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      argmax_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_stride = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_argmax_pooling2d_nhwc_f32(
                argmax_op, /*batch_size=*/1, /*input_height=*/1,
                /*input_width=*/1, /*channels=*/1,
                /*input_pixel_stride=*/1,
                /*output_pixel_stride=*/overflow_stride,
                &output_height, &output_width, /*threadpool=*/nullptr));
}

TEST(ARGMAX_POOLING_NHWC_F32, input_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t argmax_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_argmax_pooling2d_nhwc_f32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*flags=*/0, &argmax_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      argmax_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_stride = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_argmax_pooling2d_nhwc_f32(
                argmax_op, /*batch_size=*/1, /*input_height=*/1,
                /*input_width=*/1, /*channels=*/1,
                /*input_pixel_stride=*/overflow_stride,
                /*output_pixel_stride=*/1,
                &output_height, &output_width, /*threadpool=*/nullptr));
}

TEST(ARGMAX_POOLING_NHWC_F32, index_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t argmax_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_argmax_pooling2d_nhwc_f32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*flags=*/0, &argmax_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      argmax_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_channels = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_argmax_pooling2d_nhwc_f32(
                argmax_op, /*batch_size=*/1, /*input_height=*/1,
                /*input_width=*/1, /*channels=*/overflow_channels,
                /*input_pixel_stride=*/overflow_channels,
                /*output_pixel_stride=*/overflow_channels,
                &output_height, &output_width, /*threadpool=*/nullptr));
}

TEST(ARGMAX_POOLING_NHWC_F32, batch_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t argmax_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_argmax_pooling2d_nhwc_f32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*flags=*/0, &argmax_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      argmax_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_batch = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_argmax_pooling2d_nhwc_f32(
                argmax_op, /*batch_size=*/overflow_batch,
                /*input_height=*/1, /*input_width=*/1, /*channels=*/1,
                /*input_pixel_stride=*/1, /*output_pixel_stride=*/1,
                &output_height, &output_width, /*threadpool=*/nullptr));
}
