// Copyright (c) Facebook, Inc. and its affiliates.
// All rights reserved.
//
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/config.h"
#include "test/operators/average-pooling-operator-tester.h"

static std::pair<size_t, size_t> SmallPoolSize(size_t max_elements) {
  const size_t small_side = size_t(std::floor(std::sqrt(double(max_elements))));
  const size_t large_side = small_side + 1;
  if (small_side * large_side < max_elements) {
    return std::make_pair(small_side, large_side);
  } else {
    return std::make_pair(small_side - 1, large_side - 1);
  }
}

static std::pair<size_t, size_t> LargePoolSize(size_t min_elements) {
  const size_t small_side = size_t(std::ceil(std::sqrt(double(min_elements))));
  return std::make_pair(small_side, small_side + 1);
}

/**************************** AVGPOOL path, unipass
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, small_pool) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride_width = 1; stride_width <= 2; stride_width++) {
      for (size_t stride_height = 1; stride_height <= 2; stride_height++) {
        if (stride_width == 1 && stride_height == 1) {
          continue;
        }

        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF16();
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          AveragePoolingOperatorTester()
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF16();
          AveragePoolingOperatorTester()
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF16();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          AveragePoolingOperatorTester()
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF16();
          AveragePoolingOperatorTester()
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF16();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_tf_same_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t input_height = pooling_size.first + 3;
           input_height <= pooling_size.first + 4; input_height++) {
        AveragePoolingOperatorTester()
            .input_height(input_height)
            .input_width(pooling_size.second + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_width = pooling_size.second + 2;
           input_width <= pooling_size.second + 3; input_width++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_height = pooling_size.second + 3;
           input_height <= pooling_size.second + 4; input_height++) {
        AveragePoolingOperatorTester()
            .input_height(input_height)
            .input_width(pooling_size.first + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_width = pooling_size.first + 2;
           input_width <= pooling_size.first + 3; input_width++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_tf_same_padding_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .padding_tf_same(true)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_pool_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF16();
  }
}

/**************************** AVGPOOL path, unipass, batched
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool_with_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride_width = 1; stride_width <= 2; stride_width++) {
      for (size_t stride_height = 1; stride_height <= 2; stride_height++) {
        if (stride_width == 1 && stride_height == 1) {
          continue;
        }

        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF16();
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF16();
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF16();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF16();
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF16();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool_with_tf_same_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t input_height = pooling_size.first + 3;
           input_height <= pooling_size.first + 4; input_height++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(input_height)
            .input_width(pooling_size.second + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_width = pooling_size.second + 2;
           input_width <= pooling_size.second + 3; input_width++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.first + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_height = pooling_size.second + 3;
           input_height <= pooling_size.second + 4; input_height++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(input_height)
            .input_width(pooling_size.first + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_width = pooling_size.first + 2;
           input_width <= pooling_size.first + 3; input_width++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.second + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_pool_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF16();
  }
}

/**************************** AVGPOOL path, multipass
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, large_pool) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride_width = 1; stride_width <= 2; stride_width++) {
      for (size_t stride_height = 1; stride_height <= 2; stride_height++) {
        if (stride_width == 1 && stride_height == 1) {
          continue;
        }

        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF16();
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_left = 1; padding_left <= 2; padding_left++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .padding_left(padding_left)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .padding_left(padding_left)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t padding_right = 1; padding_right <= 2; padding_right++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .padding_right(padding_right)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .padding_right(padding_right)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          AveragePoolingOperatorTester()
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF16();
          AveragePoolingOperatorTester()
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF16();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_tf_same_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t input_height = pooling_size.first + 3;
           input_height <= pooling_size.first + 4; input_height++) {
        AveragePoolingOperatorTester()
            .input_height(input_height)
            .input_width(pooling_size.second + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_width = pooling_size.second + 2;
           input_width <= pooling_size.second + 3; input_width++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_height = pooling_size.second + 3;
           input_height <= pooling_size.second + 4; input_height++) {
        AveragePoolingOperatorTester()
            .input_height(input_height)
            .input_width(pooling_size.first + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_width = pooling_size.first + 2;
           input_width <= pooling_size.first + 3; input_width++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_pool_with_tf_same_padding_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile + 1);
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first)
      .input_width(pooling_size.second)
      .padding_tf_same(true)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF16();
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .padding_tf_same(true)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF16();
}

/**************************** AVGPOOL path, multipass, batched
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_with_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride_width = 1; stride_width <= 2; stride_width++) {
      for (size_t stride_height = 1; stride_height <= 2; stride_height++) {
        if (stride_width == 1 && stride_height == 1) {
          continue;
        }

        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF16();
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF16();
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF16();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF16();
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF16();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_with_tf_same_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t input_height = pooling_size.first + 3;
           input_height <= pooling_size.first + 4; input_height++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(input_height)
            .input_width(pooling_size.second + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_width = pooling_size.second + 2;
           input_width <= pooling_size.second + 3; input_width++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.first + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_height = pooling_size.second + 3;
           input_height <= pooling_size.second + 4; input_height++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(input_height)
            .input_width(pooling_size.first + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
      for (size_t input_width = pooling_size.first + 2;
           input_width <= pooling_size.first + 3; input_width++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.second + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF16();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_pool_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f16_avgpool_config();
  if (avgpool_config == nullptr) {
    GTEST_SKIP();  // F16 unsupported.
  }
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  AveragePoolingOperatorTester()
      .batch_size(11)
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF16();
}

/**************************** GAVGPOOL path, unipass
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, small_image) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_image_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    /* With left padding */
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second - 1)
        .padding_left(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first - 1)
        .padding_left(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();

    /* With right padding */
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second - 1)
        .padding_right(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first - 1)
        .padding_right(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_image_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    /* With top padding */
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first - 1)
        .input_width(pooling_size.second)
        .padding_top(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second - 1)
        .input_width(pooling_size.first)
        .padding_top(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();

    /* With bottom padding */
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first - 1)
        .input_width(pooling_size.second)
        .padding_bottom(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second - 1)
        .input_width(pooling_size.first)
        .padding_bottom(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_image_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_image_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_image_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, small_image_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF16();
  }
}

/**************************** GAVGPOOL path, unipass, batched
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_image) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_image_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    /* With left padding */
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second - 1)
        .padding_left(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first - 1)
        .padding_left(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();

    /* With right padding */
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second - 1)
        .padding_right(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first - 1)
        .padding_right(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_image_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    /* With top padding */
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first - 1)
        .input_width(pooling_size.second)
        .padding_top(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second - 1)
        .input_width(pooling_size.first)
        .padding_top(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();

    /* With bottom padding */
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first - 1)
        .input_width(pooling_size.second)
        .padding_bottom(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second - 1)
        .input_width(pooling_size.first)
        .padding_bottom(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_image_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_image_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_image_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_small_image_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF16();
  }
}

/**************************** GAVGPOOL path, multipass
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, large_image) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_image_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_left = 1; padding_left <= 2; padding_left++) {
      AveragePoolingOperatorTester()
          .input_height(pooling_size.first)
          .input_width(pooling_size.second - padding_left)
          .padding_left(padding_left)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF16();
      AveragePoolingOperatorTester()
          .input_height(pooling_size.second)
          .input_width(pooling_size.first - padding_left)
          .padding_left(padding_left)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF16();
    }
    for (size_t padding_right = 1; padding_right <= 2; padding_right++) {
      AveragePoolingOperatorTester()
          .input_height(pooling_size.first)
          .input_width(pooling_size.second - padding_right)
          .padding_right(padding_right)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF16();
      AveragePoolingOperatorTester()
          .input_height(pooling_size.second)
          .input_width(pooling_size.first - padding_right)
          .padding_right(padding_right)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF16();
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_image_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_top = 1; padding_top <= 2; padding_top++) {
      AveragePoolingOperatorTester()
          .input_height(pooling_size.first - padding_top)
          .input_width(pooling_size.second)
          .padding_top(padding_top)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF16();
      AveragePoolingOperatorTester()
          .input_height(pooling_size.second - padding_top)
          .input_width(pooling_size.first)
          .padding_top(padding_top)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF16();
    }
    for (size_t padding_bottom = 1; padding_bottom <= 2; padding_bottom++) {
      AveragePoolingOperatorTester()
          .input_height(pooling_size.first - padding_bottom)
          .input_width(pooling_size.second)
          .padding_bottom(padding_bottom)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF16();
      AveragePoolingOperatorTester()
          .input_height(pooling_size.second - padding_bottom)
          .input_width(pooling_size.first)
          .padding_bottom(padding_bottom)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF16();
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_image_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_image_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_image_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, large_image_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF16();
  }
}

/**************************** GAVGPOOL path, multipass, batched
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_image) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_image_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_left = 1; padding_left <= 2; padding_left++) {
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.first)
          .input_width(pooling_size.second - padding_left)
          .padding_left(padding_left)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF16();
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.second)
          .input_width(pooling_size.first - padding_left)
          .padding_left(padding_left)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF16();
    }
    for (size_t padding_right = 1; padding_right <= 2; padding_right++) {
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.first)
          .input_width(pooling_size.second - padding_right)
          .padding_right(padding_right)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF16();
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.second)
          .input_width(pooling_size.first - padding_right)
          .padding_right(padding_right)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF16();
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_image_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.first - padding_top)
          .input_width(pooling_size.second)
          .padding_top(padding_top)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF16();
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.second - padding_top)
          .input_width(pooling_size.first)
          .padding_top(padding_top)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF16();
    }
    for (size_t padding_bottom = 1; padding_bottom <= 2; padding_bottom++) {
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.first - padding_bottom)
          .input_width(pooling_size.second)
          .padding_bottom(padding_bottom)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF16();
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.second - padding_bottom)
          .input_width(pooling_size.first)
          .padding_bottom(padding_bottom)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF16();
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_image_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_image_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_image_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_image_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF16();
  }
}

TEST(AVERAGE_POOLING_NHWC_F16, batched_large_image_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .multithreaded(true)
        .TestF16();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .multithreaded(true)
        .TestF16();
  }
}

/**************************** AVGPOOL path, setup ****************************/

TEST(AVERAGE_POOLING_NHWC_F16, setup_increasing_batch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .next_batch_size(5)
      .input_height(8)
      .input_width(8)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, setup_decreasing_batch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(5)
      .next_batch_size(2)
      .input_height(8)
      .input_width(8)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, setup_changing_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_input_height(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_input_height(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, setup_changing_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_input_width(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_input_width(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, setup_changing_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_channels(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_channels(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, setup_swap_height_and_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(9)
      .input_width(8)
      .next_input_height(8)
      .next_input_width(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, setup_local_to_global) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(6)
      .input_width(5)
      .next_input_height(5)
      .next_input_width(3)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
}

TEST(AVERAGE_POOLING_NHWC_F16, setup_global_to_local) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(5)
      .input_width(3)
      .next_input_height(6)
      .next_input_width(5)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF16();
}

/**************************** AVGPOOL path, unipass
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, small_pool) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride_width = 1; stride_width <= 2; stride_width++) {
      for (size_t stride_height = 1; stride_height <= 2; stride_height++) {
        if (stride_width == 1 && stride_height == 1) {
          continue;
        }

        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF32();
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          AveragePoolingOperatorTester()
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF32();
          AveragePoolingOperatorTester()
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          AveragePoolingOperatorTester()
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF32();
          AveragePoolingOperatorTester()
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_tf_same_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t input_height = pooling_size.first + 3;
           input_height <= pooling_size.first + 4; input_height++) {
        AveragePoolingOperatorTester()
            .input_height(input_height)
            .input_width(pooling_size.second + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_width = pooling_size.second + 2;
           input_width <= pooling_size.second + 3; input_width++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_height = pooling_size.second + 3;
           input_height <= pooling_size.second + 4; input_height++) {
        AveragePoolingOperatorTester()
            .input_height(input_height)
            .input_width(pooling_size.first + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_width = pooling_size.first + 2;
           input_width <= pooling_size.first + 3; input_width++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_tf_same_padding_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .padding_tf_same(true)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_pool_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF32();
  }
}

/**************************** AVGPOOL path, unipass, batched
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool_with_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride_width = 1; stride_width <= 2; stride_width++) {
      for (size_t stride_height = 1; stride_height <= 2; stride_height++) {
        if (stride_width == 1 && stride_height == 1) {
          continue;
        }

        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF32();
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF32();
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF32();
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool_with_tf_same_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t input_height = pooling_size.first + 3;
           input_height <= pooling_size.first + 4; input_height++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(input_height)
            .input_width(pooling_size.second + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_width = pooling_size.second + 2;
           input_width <= pooling_size.second + 3; input_width++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.first + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_height = pooling_size.second + 3;
           input_height <= pooling_size.second + 4; input_height++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(input_height)
            .input_width(pooling_size.first + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_width = pooling_size.first + 2;
           input_width <= pooling_size.first + 3; input_width++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.second + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_pool_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF32();
  }
}

/**************************** AVGPOOL path, multipass
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, large_pool) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride_width = 1; stride_width <= 2; stride_width++) {
      for (size_t stride_height = 1; stride_height <= 2; stride_height++) {
        if (stride_width == 1 && stride_height == 1) {
          continue;
        }

        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF32();
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_left = 1; padding_left <= 2; padding_left++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .padding_left(padding_left)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .padding_left(padding_left)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t padding_right = 1; padding_right <= 2; padding_right++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .padding_right(padding_right)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .padding_right(padding_right)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          AveragePoolingOperatorTester()
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF32();
          AveragePoolingOperatorTester()
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_tf_same_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t input_height = pooling_size.first + 3;
           input_height <= pooling_size.first + 4; input_height++) {
        AveragePoolingOperatorTester()
            .input_height(input_height)
            .input_width(pooling_size.second + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_width = pooling_size.second + 2;
           input_width <= pooling_size.second + 3; input_width++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.first + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_height = pooling_size.second + 3;
           input_height <= pooling_size.second + 4; input_height++) {
        AveragePoolingOperatorTester()
            .input_height(input_height)
            .input_width(pooling_size.first + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_width = pooling_size.first + 2;
           input_width <= pooling_size.first + 3; input_width++) {
        AveragePoolingOperatorTester()
            .input_height(pooling_size.second + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_pool_with_tf_same_padding_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile + 1);
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first)
      .input_width(pooling_size.second)
      .padding_tf_same(true)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF32();
  AveragePoolingOperatorTester()
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .padding_tf_same(true)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF32();
}

/**************************** AVGPOOL path, multipass, batched
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_with_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride_width = 1; stride_width <= 2; stride_width++) {
      for (size_t stride_height = 1; stride_height <= 2; stride_height++) {
        if (stride_width == 1 && stride_height == 1) {
          continue;
        }

        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.first + 3)
            .input_width(pooling_size.second + 2)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF32();
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.second + 3)
            .input_width(pooling_size.first + 2)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride_height(stride_height)
            .stride_width(stride_width)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_left = 0; padding_left <= 1; padding_left++) {
        for (size_t padding_right = 0; padding_right <= 1; padding_right++) {
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF32();
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_left(padding_left)
              .padding_right(padding_right)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
        for (size_t padding_bottom = 0; padding_bottom <= 1; padding_bottom++) {
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.first + 3)
              .input_width(pooling_size.second + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.first)
              .pooling_width(pooling_size.second)
              .stride(stride)
              .channels(channels)
              .TestF32();
          AveragePoolingOperatorTester()
              .batch_size(2)
              .input_height(pooling_size.second + 3)
              .input_width(pooling_size.first + 2)
              .padding_top(padding_top)
              .padding_bottom(padding_bottom)
              .pooling_height(pooling_size.second)
              .pooling_width(pooling_size.first)
              .stride(stride)
              .channels(channels)
              .TestF32();
        }
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_with_tf_same_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t stride = 1; stride <= 2; stride++) {
      for (size_t input_height = pooling_size.first + 3;
           input_height <= pooling_size.first + 4; input_height++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(input_height)
            .input_width(pooling_size.second + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_width = pooling_size.second + 2;
           input_width <= pooling_size.second + 3; input_width++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.first + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.first)
            .pooling_width(pooling_size.second)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_height = pooling_size.second + 3;
           input_height <= pooling_size.second + 4; input_height++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(input_height)
            .input_width(pooling_size.first + 2)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
      for (size_t input_width = pooling_size.first + 2;
           input_width <= pooling_size.first + 3; input_width++) {
        AveragePoolingOperatorTester()
            .batch_size(2)
            .input_height(pooling_size.second + 3)
            .input_width(input_width)
            .padding_tf_same(true)
            .pooling_height(pooling_size.second)
            .pooling_width(pooling_size.first)
            .stride(stride)
            .channels(channels)
            .TestF32();
      }
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first + 3)
        .input_width(pooling_size.second + 2)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second + 3)
        .input_width(pooling_size.first + 2)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_pool_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(pooling_size.first + 3)
      .input_width(pooling_size.second + 2)
      .pooling_height(pooling_size.first)
      .pooling_width(pooling_size.second)
      .channels(15)
      .multithreaded(true)
      .TestF32();
}

/**************************** GAVGPOOL path, unipass
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, small_image) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_image_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    /* With left padding */
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second - 1)
        .padding_left(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first - 1)
        .padding_left(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();

    /* With right padding */
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second - 1)
        .padding_right(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first - 1)
        .padding_right(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_image_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    /* With top padding */
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first - 1)
        .input_width(pooling_size.second)
        .padding_top(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second - 1)
        .input_width(pooling_size.first)
        .padding_top(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();

    /* With bottom padding */
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first - 1)
        .input_width(pooling_size.second)
        .padding_bottom(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second - 1)
        .input_width(pooling_size.first)
        .padding_bottom(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_image_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_image_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_image_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, small_image_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF32();
  }
}

/**************************** GAVGPOOL path, unipass, batched
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_image) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_image_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    /* With left padding */
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second - 1)
        .padding_left(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first - 1)
        .padding_left(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();

    /* With right padding */
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second - 1)
        .padding_right(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first - 1)
        .padding_right(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_image_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    /* With top padding */
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first - 1)
        .input_width(pooling_size.second)
        .padding_top(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second - 1)
        .input_width(pooling_size.first)
        .padding_top(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();

    /* With bottom padding */
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first - 1)
        .input_width(pooling_size.second)
        .padding_bottom(1)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second - 1)
        .input_width(pooling_size.first)
        .padding_bottom(1)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_image_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_image_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_image_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_small_image_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      SmallPoolSize(avgpool_config->primary_tile);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF32();
  }
}

/**************************** GAVGPOOL path, multipass
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, large_image) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_image_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_left = 1; padding_left <= 2; padding_left++) {
      AveragePoolingOperatorTester()
          .input_height(pooling_size.first)
          .input_width(pooling_size.second - padding_left)
          .padding_left(padding_left)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF32();
      AveragePoolingOperatorTester()
          .input_height(pooling_size.second)
          .input_width(pooling_size.first - padding_left)
          .padding_left(padding_left)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF32();
    }
    for (size_t padding_right = 1; padding_right <= 2; padding_right++) {
      AveragePoolingOperatorTester()
          .input_height(pooling_size.first)
          .input_width(pooling_size.second - padding_right)
          .padding_right(padding_right)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF32();
      AveragePoolingOperatorTester()
          .input_height(pooling_size.second)
          .input_width(pooling_size.first - padding_right)
          .padding_right(padding_right)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF32();
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_image_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_top = 1; padding_top <= 2; padding_top++) {
      AveragePoolingOperatorTester()
          .input_height(pooling_size.first - padding_top)
          .input_width(pooling_size.second)
          .padding_top(padding_top)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF32();
      AveragePoolingOperatorTester()
          .input_height(pooling_size.second - padding_top)
          .input_width(pooling_size.first)
          .padding_top(padding_top)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF32();
    }
    for (size_t padding_bottom = 1; padding_bottom <= 2; padding_bottom++) {
      AveragePoolingOperatorTester()
          .input_height(pooling_size.first - padding_bottom)
          .input_width(pooling_size.second)
          .padding_bottom(padding_bottom)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF32();
      AveragePoolingOperatorTester()
          .input_height(pooling_size.second - padding_bottom)
          .input_width(pooling_size.first)
          .padding_bottom(padding_bottom)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF32();
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_image_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_image_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_image_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, large_image_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF32();
  }
}

/**************************** GAVGPOOL path, multipass, batched
 * ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_image) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_image_with_width_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_left = 1; padding_left <= 2; padding_left++) {
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.first)
          .input_width(pooling_size.second - padding_left)
          .padding_left(padding_left)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF32();
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.second)
          .input_width(pooling_size.first - padding_left)
          .padding_left(padding_left)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF32();
    }
    for (size_t padding_right = 1; padding_right <= 2; padding_right++) {
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.first)
          .input_width(pooling_size.second - padding_right)
          .padding_right(padding_right)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF32();
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.second)
          .input_width(pooling_size.first - padding_right)
          .padding_right(padding_right)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF32();
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_image_with_height_padding) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    for (size_t padding_top = 0; padding_top <= 1; padding_top++) {
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.first - padding_top)
          .input_width(pooling_size.second)
          .padding_top(padding_top)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF32();
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.second - padding_top)
          .input_width(pooling_size.first)
          .padding_top(padding_top)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF32();
    }
    for (size_t padding_bottom = 1; padding_bottom <= 2; padding_bottom++) {
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.first - padding_bottom)
          .input_width(pooling_size.second)
          .padding_bottom(padding_bottom)
          .pooling_height(pooling_size.first)
          .pooling_width(pooling_size.second)
          .channels(channels)
          .TestF32();
      AveragePoolingOperatorTester()
          .batch_size(2)
          .input_height(pooling_size.second - padding_bottom)
          .input_width(pooling_size.first)
          .padding_bottom(padding_bottom)
          .pooling_height(pooling_size.second)
          .pooling_width(pooling_size.first)
          .channels(channels)
          .TestF32();
    }
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_image_with_input_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .input_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_image_with_output_stride) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .output_pixel_stride(2 * channels + 3)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_image_with_qmin) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmin(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmin(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_image_with_qmax) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .TestF32();
  }
}

TEST(AVERAGE_POOLING_NHWC_F32, batched_large_image_multithreaded) {
  const struct xnn_avgpool_config* avgpool_config =
      xnn_init_f32_avgpool_config();
  ASSERT_NE(avgpool_config, nullptr);
  const std::pair<size_t, size_t> pooling_size =
      LargePoolSize(avgpool_config->primary_tile * 2);
  for (size_t channels = 1; channels <= 100; channels += 15) {
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.first)
        .input_width(pooling_size.second)
        .pooling_height(pooling_size.first)
        .pooling_width(pooling_size.second)
        .channels(channels)
        .qmax(128)
        .multithreaded(true)
        .TestF32();
    AveragePoolingOperatorTester()
        .batch_size(2)
        .input_height(pooling_size.second)
        .input_width(pooling_size.first)
        .pooling_height(pooling_size.second)
        .pooling_width(pooling_size.first)
        .channels(channels)
        .qmax(128)
        .multithreaded(true)
        .TestF32();
  }
}

/**************************** AVGPOOL path, setup ****************************/

TEST(AVERAGE_POOLING_NHWC_F32, setup_increasing_batch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .next_batch_size(5)
      .input_height(8)
      .input_width(8)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, setup_decreasing_batch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(5)
      .next_batch_size(2)
      .input_height(8)
      .input_width(8)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, setup_changing_height) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_input_height(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_input_height(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, setup_changing_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_input_width(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_input_width(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, setup_changing_channels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_channels(25)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(8)
      .input_width(8)
      .next_channels(7)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, setup_swap_height_and_width) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(9)
      .input_width(8)
      .next_input_height(8)
      .next_input_width(9)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, setup_local_to_global) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(6)
      .input_width(5)
      .next_input_height(5)
      .next_input_width(3)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, setup_global_to_local) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  AveragePoolingOperatorTester()
      .batch_size(2)
      .input_height(5)
      .input_width(3)
      .next_input_height(6)
      .next_input_width(5)
      .pooling_height(5)
      .pooling_width(3)
      .channels(24)
      .TestSetupF32();
}

TEST(AVERAGE_POOLING_NHWC_F32, reshape_overflow_input_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  xnn_operator_t average_pooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_average_pooling2d_nhwc_f32(
                0, 0, 0, 0, 2, 2, 1, 1,
                -std::numeric_limits<float>::infinity(),
                +std::numeric_limits<float>::infinity(),
                0, &average_pooling_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      average_pooling_op, xnn_delete_operator);

  size_t output_height = 0;
  size_t output_width = 0;
  const size_t large_stride = (SIZE_MAX / sizeof(float)) + 1;
  EXPECT_EQ(
      xnn_status_out_of_memory,
      xnn_reshape_average_pooling2d_nhwc_f32(
          average_pooling_op, 1, 4, 4, 1, large_stride, 1,
          &output_height, &output_width, nullptr));
}

TEST(AVERAGE_POOLING_NHWC_F32, reshape_overflow_output_stride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  xnn_operator_t average_pooling_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_average_pooling2d_nhwc_f32(
                0, 0, 0, 0, 2, 2, 1, 1,
                -std::numeric_limits<float>::infinity(),
                +std::numeric_limits<float>::infinity(),
                0, &average_pooling_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      average_pooling_op, xnn_delete_operator);

  size_t output_height = 0;
  size_t output_width = 0;
  const size_t large_stride = (SIZE_MAX / sizeof(float)) + 1;
  EXPECT_EQ(
      xnn_status_out_of_memory,
      xnn_reshape_average_pooling2d_nhwc_f32(
          average_pooling_op, 1, 4, 4, 1, 1, large_stride,
          &output_height, &output_width, nullptr));
}

TEST(AVERAGE_POOLING_NHWC_F32, create_rejects_inverted_output_range) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  xnn_operator_t average_pooling_op = nullptr;
  EXPECT_EQ(xnn_status_invalid_parameter,
            xnn_create_average_pooling2d_nhwc_f32(
                0, 0, 0, 0, 2, 2, 1, 1,
                /*output_min=*/1.0f, /*output_max=*/0.0f,
                0, &average_pooling_op));
  EXPECT_EQ(nullptr, average_pooling_op);
}

TEST(AVERAGE_POOLING_NHWC_F32, reshape_zero_batch_preserves_zero_buffer) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t avgpool_op = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_average_pooling2d_nhwc_f32(
                                    /*padding_top=*/2, /*padding_right=*/0,
                                    /*padding_bottom=*/2, /*padding_left=*/0,
                                    /*pooling_height=*/5, /*pooling_width=*/1,
                                    /*stride_height=*/1, /*stride_width=*/1,
                                    -std::numeric_limits<float>::infinity(),
                                    +std::numeric_limits<float>::infinity(),
                                    /*flags=*/0, &avgpool_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      avgpool_op, xnn_delete_operator);

  constexpr size_t kHeight = 9;
  constexpr size_t kWidth = 11;
  constexpr size_t kChannels = 16;
  xnnpack::Buffer<float> input(kHeight * kWidth * kChannels, 3.0f,
                               xnnpack::XnnExtraBytes);
  xnnpack::Buffer<float> output(kHeight * kWidth * kChannels, 0.0f);

  size_t output_height = SIZE_MAX;
  size_t output_width = SIZE_MAX;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_average_pooling2d_nhwc_f32(
                avgpool_op, /*batch_size=*/1, kHeight, kWidth, kChannels,
                kChannels, kChannels, &output_height, &output_width, nullptr));
  ASSERT_EQ(output_height, kHeight);
  ASSERT_EQ(output_width, kWidth);
  ASSERT_EQ(xnn_status_success, xnn_setup_average_pooling2d_nhwc_f32(
                                    avgpool_op, input.data(), output.data()));
  ASSERT_EQ(xnn_status_success, xnn_run_operator(avgpool_op, nullptr));

  output_height = SIZE_MAX;
  output_width = SIZE_MAX;
  ASSERT_EQ(xnn_status_success, xnn_reshape_average_pooling2d_nhwc_f32(
                                    avgpool_op, /*batch_size=*/0, kHeight + 4,
                                    kWidth + 4, kChannels, kChannels, kChannels,
                                    &output_height, &output_width, nullptr));
  EXPECT_EQ(output_height, kHeight + 4);
  EXPECT_EQ(output_width, kWidth + 4);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_average_pooling2d_nhwc_f32(avgpool_op, nullptr, nullptr));
  ASSERT_EQ(xnn_status_success, xnn_run_operator(avgpool_op, nullptr));

  std::fill(output.begin(), output.end(), 0.0f);
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_average_pooling2d_nhwc_f32(
                avgpool_op, /*batch_size=*/1, kHeight, kWidth, kChannels,
                kChannels, kChannels, &output_height, &output_width, nullptr));
  ASSERT_EQ(xnn_status_success, xnn_setup_average_pooling2d_nhwc_f32(
                                    avgpool_op, input.data(), output.data()));
  ASSERT_EQ(xnn_status_success, xnn_run_operator(avgpool_op, nullptr));
  for (float v : output) {
    EXPECT_FLOAT_EQ(v, 3.0f);
  }
}

TEST(AVERAGE_POOLING_NHWC_QS8, small_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(3, 3)
        .channels(channels)
        .TestQS8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QS8, small_pool_with_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(3, 3)
        .padding(1, 1)
        .channels(channels)
        .TestQS8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QS8, small_pool_tf_same_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(3, 3)
        .stride(2, 2)
        .padding_tf_same(true)
        .channels(channels)
        .TestQS8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QS8, large_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(5, 5)
        .channels(channels)
        .TestQS8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QS8, large_pool_with_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(5, 5)
        .padding(2, 2)
        .channels(channels)
        .TestQS8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QU8, small_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(3, 3)
        .channels(channels)
        .TestQU8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QU8, small_pool_with_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(3, 3)
        .padding(1, 1)
        .channels(channels)
        .TestQU8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QU8, small_pool_tf_same_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(3, 3)
        .stride(2, 2)
        .padding_tf_same(true)
        .channels(channels)
        .TestQU8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QU8, large_pool) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(5, 5)
        .channels(channels)
        .TestQU8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QU8, large_pool_with_padding) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels = 1; channels < 100; channels += 15) {
    AveragePoolingOperatorTester()
        .input_size(25, 37)
        .pooling_size(5, 5)
        .padding(2, 2)
        .channels(channels)
        .TestQU8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QS8, equal_output_min_max) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels : {size_t{1}, size_t{15}, size_t{24}, size_t{33}}) {
    AveragePoolingOperatorTester()
        .input_size(5, 5)
        .pooling_size(3, 3)
        .channels(channels)
        .qmin(128)
        .qmax(128)
        .TestQS8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QU8, equal_output_min_max) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (size_t channels : {size_t{1}, size_t{15}, size_t{24}, size_t{33}}) {
    AveragePoolingOperatorTester()
        .input_size(5, 5)
        .pooling_size(3, 3)
        .channels(channels)
        .qmin(128)
        .qmax(128)
        .TestQU8();
  }
}

TEST(AVERAGE_POOLING_NHWC_QS8, create_rejects_underflow_requantization_scale) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  xnn_operator_t average_pooling_op = nullptr;
  EXPECT_EQ(xnn_status_unsupported_parameter,
            xnn_create_average_pooling2d_nhwc_qs8(
                0, 0, 0, 0, /*pooling_height=*/3, /*pooling_width=*/3, 1, 1,
                /*input_zero_point=*/0, /*input_scale=*/0x1.0p-32f,
                /*output_zero_point=*/0, /*output_scale=*/1.0f,
                /*output_min=*/-128, /*output_max=*/127, 0,
                &average_pooling_op));
  EXPECT_EQ(nullptr, average_pooling_op);
}

TEST(AVERAGE_POOLING_NHWC_QU8, create_rejects_underflow_requantization_scale) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  xnn_operator_t average_pooling_op = nullptr;
  EXPECT_EQ(xnn_status_unsupported_parameter,
            xnn_create_average_pooling2d_nhwc_qu8(
                0, 0, 0, 0, /*pooling_height=*/3, /*pooling_width=*/3, 1, 1,
                /*input_zero_point=*/128, /*input_scale=*/0x1.0p-32f,
                /*output_zero_point=*/128, /*output_scale=*/1.0f,
                /*output_min=*/0, /*output_max=*/255, 0, &average_pooling_op));
  EXPECT_EQ(nullptr, average_pooling_op);
}

TEST(AVERAGE_POOLING_NHWC_F32, zero_bytes_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t avgpool_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_average_pooling2d_nhwc_f32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*stride_height=*/1, /*stride_width=*/1,
                /*output_min=*/-100.0f, /*output_max=*/100.0f,
                /*flags=*/0, &avgpool_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      avgpool_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_channels = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_average_pooling2d_nhwc_f32(
                avgpool_op, /*batch_size=*/1, /*input_height=*/1,
                /*input_width=*/1, /*channels=*/overflow_channels,
                /*input_pixel_stride=*/overflow_channels,
                /*output_pixel_stride=*/overflow_channels,
                &output_height, &output_width, /*threadpool=*/nullptr));
}

TEST(AVERAGE_POOLING_NHWC_F32, batch_stride_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_operator_t avgpool_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_average_pooling2d_nhwc_f32(
                /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0,
                /*pooling_height=*/1, /*pooling_width=*/1,
                /*stride_height=*/1, /*stride_width=*/1,
                /*output_min=*/-100.0f, /*output_max=*/100.0f,
                /*flags=*/0, &avgpool_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      avgpool_op, xnn_delete_operator);
  size_t output_height = 0;
  size_t output_width = 0;
  const size_t overflow_batch = (SIZE_MAX / 4) + 1;
  ASSERT_EQ(xnn_status_out_of_memory,
            xnn_reshape_average_pooling2d_nhwc_f32(
                avgpool_op, /*batch_size=*/overflow_batch,
                /*input_height=*/1, /*input_width=*/1, /*channels=*/1,
                /*input_pixel_stride=*/1, /*output_pixel_stride=*/1,
                &output_height, &output_width, /*threadpool=*/nullptr));
}
