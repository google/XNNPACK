// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/math.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/runtime-flags.h"
#include "test/subgraph/stencil.h"
#include "test/subgraph/subgraph-tester.h"

namespace xnnpack {

template <typename T>
Tensor<float> ReferenceImpl(Tensor<T> input,
                            const xnn_quantization_params& input_quantization,
                            const StencilParams& kh, const StencilParams& kw) {
  Tensor<float> output({input.extent(0), kh.output_extent(input.extent(1)),
                        kw.output_extent(input.extent(2)), input.extent(3)});

  // Make a buffer to compute the sum of the kernels.
  Tensor<float> ones({input.extent(1), input.extent(2)});
  ones.fill(1.0f);

  // Pad the input and the ones
  input = input.pad(static_cast<T>(input_quantization.zero_point),
                    {0, kh.padding_min, kw.padding_min, 0},
                    {0, kh.padding_max, kw.padding_max, 0});
  ones = ones.pad(0.0f, {kh.padding_min, kw.padding_min},
                  {kh.padding_max, kw.padding_max});

  input = make_stencil_dim(input, 2, kw);
  input = make_stencil_dim(input, 1, kh);
  ones = make_stencil_dim(ones, 1, kw);
  ones = make_stencil_dim(ones, 0, kh);

  for (size_t y = 0; y < output.extent(1); ++y) {
    for (size_t x = 0; x < output.extent(2); ++x) {
      double kernel_sum = 0.0;
      for (size_t dy = 0; dy < kh.size; ++dy) {
        for (size_t dx = 0; dx < kw.size; ++dx) {
          kernel_sum += ones(y, dy, x, dx);
        }
      }
      for (size_t n = 0; n < output.extent(0); ++n) {
        for (size_t c = 0; c < output.extent(3); ++c) {
          double acc = 0.0;
          for (size_t dy = 0; dy < kh.size; ++dy) {
            for (size_t dx = 0; dx < kw.size; ++dx) {
              acc += dequantize(input(n, y, dy, x, dx, c), input_quantization);
            }
          }
          output(n, y, x, c) = static_cast<float>(acc / kernel_sum);
        }
      }
    }
  }

  // Crop off the 1s we padded.
  return output;
}

template <typename T>
void TestImpl() {
  const xnn_datatype datatype = xnn_datatype_of<T>();
  ReplicableRandomDevice rng;
  std::bernoulli_distribution bool_dist(0.5);
  std::uniform_int_distribution<int32_t> i8_dist(
      std::numeric_limits<int8_t>::min(), std::numeric_limits<int8_t>::max());

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  for (auto _ : FuzzTest(std::chrono::milliseconds(1000))) {
    StencilParams kw = random_stencil_params(rng, /*max_dilation=*/1);
    StencilParams kh = random_stencil_params(rng, /*max_dilation=*/1);

    const bool same_padding = bool_dist(rng);

    uint32_t flags = 0;
    if (same_padding) {
      flags |= XNN_FLAG_TENSORFLOW_SAME_PADDING;
      kw.padding_min = kw.padding_max = 0;
      kh.padding_min = kh.padding_max = 0;
    }

    xnn_quantization_params input_quantization =
        random_quantization(datatype, rng);
    xnn_quantization_params output_quantization =
        random_quantization(datatype, rng);
    if (datatype == xnn_datatype_qint8) {
      input_quantization.zero_point = i8_dist(rng);
      output_quantization.zero_point = i8_dist(rng);
    }

    // Define subgraph
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(4, datatype, input_quantization, 0)
        .AddOutputTensor(4, datatype, output_quantization, 1)
        .AddAveragePooling2D(kh.padding_min, kw.padding_max, kh.padding_max,
                             kw.padding_min, kh.size, kw.size, kh.stride,
                             kw.stride, 0, 1, flags);
    xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }

    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> output_shape = random_shape(rng, 4);

      std::vector<size_t> input_shape = {
          output_shape[0],
          kh.input_extent(output_shape[1], same_padding),
          kw.input_extent(output_shape[2], same_padding),
          output_shape[3],
      };

      if (same_padding) {
        kh.compute_tf_same_padding(input_shape[1]);
        kw.compute_tf_same_padding(input_shape[2]);
      }

      // TODO(b/404587443): Fix XNNPACK's pooling implementation so this hack is
      // not necessary.
      if (kh.result_is_identity(input_shape[1], output_shape[1]) ||
          kw.result_is_identity(input_shape[2], output_shape[2])) {
        continue;
      }

      constexpr float kMinInput = -10.0f;
      constexpr float kMaxInput = 20.0f;
      constexpr float kMaxAbsInput =
          -kMinInput > kMaxInput ? -kMinInput : kMaxInput;
      Tensor<T> input(input_shape, XnnExtraBytes);
      DatatypeGenerator<T> gen(kMinInput, kMaxInput, input_quantization);
      input.generate([&]() { return gen(rng); });

      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(1), output_shape)
          << ", input_shape=" << index_to_string(input_shape) << ", kh=" << kh
          << ", kw=" << kw;

      // Run subgraph
      Tensor<T> output(output_shape);
      subgraph.SetupExternalTensor(output.base(), 1)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      Tensor<float> expected = ReferenceImpl(input, input_quantization, kh, kw);
      if (xnn_datatype_is_quantized(datatype)) {
        for (const auto& i : EnumerateIndices(output.extents())) {
          ASSERT_NEAR(output(i), quantize<T>(expected(i), output_quantization),
                      1)
              << "input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", i=" << index_to_string(i) << ", kh=" << kh << ", kw=" << kw;
        }
      } else {
        const float tolerance = xnnpack::epsilon(datatype) *
                                (static_cast<float>(kh.size * kw.size) + 3.0f) *
                                kMaxAbsInput;
        for (const auto& i : EnumerateIndices(output.extents())) {
          ASSERT_NEAR(output(i), expected(i), tolerance)
              << "input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", i=" << index_to_string(i) << ", kh=" << kh << ", kw=" << kw;
        }
      }
    }
  }
}

TEST(AveragePooling2DQS8, test) { TestImpl<quantized<int8_t>>(); }
TEST(AveragePooling2DQU8, test) { TestImpl<quantized<uint8_t>>(); }
TEST(AveragePooling2DF16, test) { TestImpl<xnn_float16>(); }
TEST(AveragePooling2DF32, test) { TestImpl<float>(); }

template <typename T>
void TestChainedZeroBatchSequenceImpl(
    const std::vector<std::vector<size_t>>& sequence) {
  ReplicableRandomDevice rng;
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const xnn_datatype datatype = xnn_datatype_of<T>();
  const xnn_quantization_params quantization =
      datatype == xnn_datatype_quint8
          ? xnn_quantization_params{128, 0.5f}
          : (datatype == xnn_datatype_qint8 ? xnn_quantization_params{0, 0.5f}
                                            : xnn_quantization_params{0, 1.0f});

  struct Case {
    StencilParams kh;
    StencilParams kw;
    bool same_padding;
  };
  const float kInf = std::numeric_limits<float>::infinity();
  const std::vector<Case> cases = {
      {{3, 1, 1, 1, 1}, {3, 1, 1, 1, 1}, false},
      {{3, 1, 1, 0, 0}, {3, 1, 1, 0, 0}, true},
  };

  for (const Case& c : cases) {
    SubgraphTester subgraph(3);
    subgraph.AddInputTensor(sequence.front(), datatype, quantization, 0)
        .AddDynamicTensor(4, 1, datatype, quantization)
        .AddOutputTensor(4, datatype, quantization, 2);
    const uint32_t flags =
        c.same_padding ? XNN_FLAG_TENSORFLOW_SAME_PADDING : 0;
    ASSERT_EQ(xnn_status_success,
              xnn_define_average_pooling_2d(
                  subgraph.Subgraph(), c.kh.padding_min, c.kw.padding_max,
                  c.kh.padding_max, c.kw.padding_min, c.kh.size, c.kw.size,
                  c.kh.stride, c.kw.stride, -kInf, kInf, 0, 1, flags));
    ASSERT_EQ(xnn_status_success,
              xnn_define_average_pooling_2d(
                  subgraph.Subgraph(), c.kh.padding_min, c.kw.padding_max,
                  c.kh.padding_max, c.kw.padding_min, c.kh.size, c.kw.size,
                  c.kh.stride, c.kw.stride, -kInf, kInf, 1, 2, flags));
    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }
    ASSERT_EQ(xnn_status_success, status);

    for (const std::vector<size_t>& input_shape : sequence) {
      StencilParams kh1 = c.kh;
      StencilParams kw1 = c.kw;
      if (c.same_padding) {
        kh1.compute_tf_same_padding(input_shape[1]);
        kw1.compute_tf_same_padding(input_shape[2]);
      }
      const size_t mid_h = kh1.output_extent(input_shape[1], c.same_padding);
      const size_t mid_w = kw1.output_extent(input_shape[2], c.same_padding);
      StencilParams kh2 = c.kh;
      StencilParams kw2 = c.kw;
      if (c.same_padding) {
        kh2.compute_tf_same_padding(mid_h);
        kw2.compute_tf_same_padding(mid_w);
      }
      const std::vector<size_t> output_shape = {
          input_shape[0],
          kh2.output_extent(mid_h, c.same_padding),
          kw2.output_extent(mid_w, c.same_padding),
          input_shape[3],
      };

      Tensor<T> input(input_shape, XnnExtraBytes);
      DatatypeGenerator<T> gen(-10.0f, 20.0f, quantization);
      input.generate([&]() { return gen(rng); });

      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.Status(), xnn_status_success);
      EXPECT_EQ(subgraph.GetExternalTensorShape(2), output_shape);

      Tensor<T> output(output_shape);
      subgraph.SetupExternalTensor(output.base(), 2).SetupRuntime();
      ASSERT_EQ(subgraph.Status(), xnn_status_success);
      ASSERT_EQ(subgraph.InvokeRuntime(), xnn_status_success);

      if (input_shape[0] > 0) {
        Tensor<float> mid_f32 = ReferenceImpl(input, quantization, kh1, kw1);
        Tensor<T> mid(mid_f32.extents());
        for (const auto& i : EnumerateIndices(mid.extents())) {
          mid(i) = xnn_datatype_is_quantized(datatype)
                       ? quantize<T>(mid_f32(i), quantization)
                       : static_cast<T>(mid_f32(i));
        }
        Tensor<float> expected = ReferenceImpl(mid, quantization, kh2, kw2);
        if (xnn_datatype_is_quantized(datatype)) {
          for (const auto& i : EnumerateIndices(output.extents())) {
            ASSERT_NEAR(output(i), quantize<T>(expected(i), quantization), 2)
                << "input_shape=" << index_to_string(input_shape)
                << ", i=" << index_to_string(i) << ", kh=" << kh1
                << ", kw=" << kw1;
          }
        } else {
          const float tolerance = 20.0f * xnnpack::epsilon(datatype);
          for (const auto& i : EnumerateIndices(output.extents())) {
            ASSERT_NEAR(output(i), expected(i),
                        tolerance * (1.0f + std::abs(expected(i))))
                << "input_shape=" << index_to_string(input_shape)
                << ", i=" << index_to_string(i) << ", kh=" << kh1
                << ", kw=" << kw1;
          }
        }
      }
    }
  }
}

TEST(AveragePooling2DQS8, chained_zero_batch) {
  TestChainedZeroBatchSequenceImpl<quantized<int8_t>>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(AveragePooling2DQU8, chained_zero_batch) {
  TestChainedZeroBatchSequenceImpl<quantized<uint8_t>>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(AveragePooling2DF16, chained_zero_batch) {
  TestChainedZeroBatchSequenceImpl<xnn_float16>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(AveragePooling2DF32, chained_zero_batch) {
  TestChainedZeroBatchSequenceImpl<float>({{0, 9, 11, 16}, {1, 9, 11, 16}});
}

TEST(AveragePooling2DQS8, chained_zero_batch_roundtrip) {
  TestChainedZeroBatchSequenceImpl<quantized<int8_t>>({{1, 9, 11, 16},
                                                       {0, 9, 11, 16},
                                                       {1, 9, 11, 16},
                                                       {0, 13, 15, 16},
                                                       {1, 9, 11, 16}});
}
TEST(AveragePooling2DQU8, chained_zero_batch_roundtrip) {
  TestChainedZeroBatchSequenceImpl<quantized<uint8_t>>({{1, 9, 11, 16},
                                                        {0, 9, 11, 16},
                                                        {1, 9, 11, 16},
                                                        {0, 13, 15, 16},
                                                        {1, 9, 11, 16}});
}
TEST(AveragePooling2DF16, chained_zero_batch_roundtrip) {
  TestChainedZeroBatchSequenceImpl<xnn_float16>({{1, 9, 11, 16},
                                                 {0, 9, 11, 16},
                                                 {1, 9, 11, 16},
                                                 {0, 13, 15, 16},
                                                 {1, 9, 11, 16}});
}
TEST(AveragePooling2DF32, chained_zero_batch_roundtrip) {
  TestChainedZeroBatchSequenceImpl<float>({{1, 9, 11, 16},
                                           {0, 9, 11, 16},
                                           {1, 9, 11, 16},
                                           {0, 13, 15, 16},
                                           {1, 9, 11, 16}});
}

template <typename T>
void TestLargeKernelImpl() {
  ReplicableRandomDevice rng;
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const xnn_datatype datatype = xnn_datatype_of<T>();
  const xnn_quantization_params quantization = {0, 1.0f};

  struct Case {
    StencilParams kh;
    StencilParams kw;
    bool same_padding;
    float output_min;
    float output_max;
  };
  const float kInf = std::numeric_limits<float>::infinity();
  const std::vector<Case> cases = {
      {{5, 1, 1, 0, 0}, {5, 1, 1, 0, 0}, false, -kInf, kInf},
      {{5, 1, 2, 1, 2}, {5, 1, 1, 1, 3}, false, -2.0f, 3.0f},
      {{9, 1, 1, 0, 0}, {9, 1, 2, 0, 0}, true, -2.0f, 3.0f},
      {{13, 1, 1, 0, 0}, {13, 1, 1, 0, 0}, true, -kInf, kInf},
  };

  const std::vector<std::vector<size_t>> input_shapes = {
      {1, 14, 15, 19},
      {2, 23, 27, 19},
      {1, 10, 12, 19},
  };

  for (const Case& c : cases) {
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(4, datatype, quantization, 0)
        .AddOutputTensor(4, datatype, quantization, 1);
    const uint32_t flags =
        c.same_padding ? XNN_FLAG_TENSORFLOW_SAME_PADDING : 0;
    ASSERT_EQ(
        xnn_status_success,
        xnn_define_average_pooling_2d(
            subgraph.Subgraph(), c.kh.padding_min, c.kw.padding_max,
            c.kh.padding_max, c.kw.padding_min, c.kh.size, c.kw.size,
            c.kh.stride, c.kw.stride, c.output_min, c.output_max, 0, 1, flags));
    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }
    ASSERT_EQ(xnn_status_success, status);

    for (const std::vector<size_t>& input_shape : input_shapes) {
      StencilParams kh = c.kh;
      StencilParams kw = c.kw;
      if (c.same_padding) {
        kh.compute_tf_same_padding(input_shape[1]);
        kw.compute_tf_same_padding(input_shape[2]);
      }
      const std::vector<size_t> output_shape = {
          input_shape[0],
          kh.output_extent(input_shape[1], c.same_padding),
          kw.output_extent(input_shape[2], c.same_padding),
          input_shape[3],
      };

      Tensor<T> input(input_shape, XnnExtraBytes);
      DatatypeGenerator<T> gen(-10.0f, 20.0f, quantization);
      input.generate([&]() { return gen(rng); });

      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(1), output_shape);

      Tensor<T> output(output_shape);
      subgraph.SetupExternalTensor(output.base(), 1)
          .SetupRuntime()
          .InvokeRuntime();

      Tensor<float> expected = ReferenceImpl(input, quantization, kh, kw);
      const float tolerance = 10.0f * xnnpack::epsilon(datatype);
      for (const auto& i : EnumerateIndices(output.extents())) {
        const float expected_val =
            std::clamp(expected(i), c.output_min, c.output_max);
        ASSERT_NEAR(output(i), expected_val,
                    tolerance * (1.0f + std::abs(expected_val)))
            << "input_shape=" << index_to_string(input_shape)
            << ", i=" << index_to_string(i) << ", kh=" << kh << ", kw=" << kw;
      }
    }
  }
}

TEST(AveragePooling2DF16, large_kernel_separable) {
  TestLargeKernelImpl<xnn_float16>();
}
TEST(AveragePooling2DF32, large_kernel_separable) {
  TestLargeKernelImpl<float>();
}

template <typename T>
void TestLargeKernelZeroBatchSequenceImpl(
    const std::vector<std::vector<size_t>>& sequence) {
  ReplicableRandomDevice rng;
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const xnn_datatype datatype = xnn_datatype_of<T>();
  const xnn_quantization_params quantization = {0, 1.0f};

  struct Case {
    StencilParams kh;
    StencilParams kw;
    bool same_padding;
  };
  const float kInf = std::numeric_limits<float>::infinity();
  const std::vector<Case> cases = {
      {{5, 1, 1, 2, 2}, {5, 1, 1, 2, 2}, false},
      {{5, 1, 1, 0, 0}, {5, 1, 1, 0, 0}, true},
  };

  for (const Case& c : cases) {
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(sequence.front(), datatype, quantization, 0)
        .AddOutputTensor(4, datatype, quantization, 1);
    const uint32_t flags =
        c.same_padding ? XNN_FLAG_TENSORFLOW_SAME_PADDING : 0;
    ASSERT_EQ(xnn_status_success,
              xnn_define_average_pooling_2d(
                  subgraph.Subgraph(), c.kh.padding_min, c.kw.padding_max,
                  c.kh.padding_max, c.kw.padding_min, c.kh.size, c.kw.size,
                  c.kh.stride, c.kw.stride, -kInf, kInf, 0, 1, flags));
    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }
    ASSERT_EQ(xnn_status_success, status);
#ifndef XNNPACK_USE_YNNPACK
    if ((xnn_test_runtime_flags() &
         (XNN_FLAG_NO_OPERATOR_FUSION | XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC)) ==
        0) {
      ASSERT_GE(subgraph.NumNodes(), 2u);
    }
#endif  // XNNPACK_USE_YNNPACK

    for (const std::vector<size_t>& input_shape : sequence) {
      StencilParams kh = c.kh;
      StencilParams kw = c.kw;
      if (c.same_padding) {
        kh.compute_tf_same_padding(input_shape[1]);
        kw.compute_tf_same_padding(input_shape[2]);
      }
      const std::vector<size_t> output_shape = {
          input_shape[0],
          kh.output_extent(input_shape[1], c.same_padding),
          kw.output_extent(input_shape[2], c.same_padding),
          input_shape[3],
      };

      Tensor<T> input(input_shape, XnnExtraBytes);
      DatatypeGenerator<T> gen(-10.0f, 20.0f, quantization);
      input.generate([&]() { return gen(rng); });

      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.Status(), xnn_status_success);
      EXPECT_EQ(subgraph.GetExternalTensorShape(1), output_shape);

      Tensor<T> output(output_shape);
      subgraph.SetupExternalTensor(output.base(), 1).SetupRuntime();
      ASSERT_EQ(subgraph.Status(), xnn_status_success);
      ASSERT_EQ(subgraph.InvokeRuntime(), xnn_status_success);

      if (input_shape[0] > 0) {
        Tensor<float> expected = ReferenceImpl(input, quantization, kh, kw);
        const float tolerance = 10.0f * xnnpack::epsilon(datatype);
        for (const auto& i : EnumerateIndices(output.extents())) {
          ASSERT_NEAR(output(i), expected(i),
                      tolerance * (1.0f + std::abs(expected(i))))
              << "input_shape=" << index_to_string(input_shape)
              << ", i=" << index_to_string(i) << ", kh=" << kh << ", kw=" << kw;
        }
      }
    }
  }
}

TEST(AveragePooling2DF16, large_kernel_separable_zero_batch) {
  TestLargeKernelZeroBatchSequenceImpl<xnn_float16>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(AveragePooling2DF32, large_kernel_separable_zero_batch) {
  TestLargeKernelZeroBatchSequenceImpl<float>({{0, 9, 11, 16}, {1, 9, 11, 16}});
}

TEST(AveragePooling2DF16, large_kernel_separable_zero_batch_roundtrip) {
  TestLargeKernelZeroBatchSequenceImpl<xnn_float16>({{1, 9, 11, 16},
                                                     {0, 9, 11, 16},
                                                     {1, 9, 11, 16},
                                                     {0, 13, 15, 16},
                                                     {1, 9, 11, 16}});
}
TEST(AveragePooling2DF32, large_kernel_separable_zero_batch_roundtrip) {
  TestLargeKernelZeroBatchSequenceImpl<float>({{1, 9, 11, 16},
                                               {0, 9, 11, 16},
                                               {1, 9, 11, 16},
                                               {0, 13, 15, 16},
                                               {1, 9, 11, 16}});
}
TEST(AveragePooling2D, PaddingExceedsInputHeight) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor({1, 3, 4, 32}, xnn_datatype_fp32, 0)
      .AddOutputTensor({1, 3, 4, 32}, xnn_datatype_fp32, 1)
      .AddAveragePooling2D(/*input_padding_top=*/1, /*input_padding_right=*/0,
                           /*input_padding_bottom=*/5, /*input_padding_left=*/0,
                           /*pooling_height=*/7, /*pooling_width=*/1,
                           /*stride_height=*/1, /*stride_width=*/1,
                           /*input_id=*/0, /*output_id=*/1);
  const xnn_status status = subgraph.CreateRuntime();
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  subgraph.ReshapeRuntime();
  Tensor<float> input({1, 3, 4, 32}, XnnExtraBytes);
  for (size_t y = 0; y < 3; ++y) {
    for (size_t x = 0; x < 4; ++x) {
      for (size_t c = 0; c < 32; ++c) {
        input(0, y, x, c) = static_cast<float>(y + 1);
      }
    }
  }
  Tensor<float> output({1, 3, 4, 32});
  subgraph.SetupExternalTensor(input.base(), 0)
      .SetupExternalTensor(output.base(), 1)
      .SetupRuntime()
      .InvokeRuntime();
  for (size_t x = 0; x < 4; ++x) {
    for (size_t c = 0; c < 32; ++c) {
      EXPECT_FLOAT_EQ(output(0, 0, x, c), 2.0f);
      EXPECT_FLOAT_EQ(output(0, 1, x, c), 2.0f);
      EXPECT_FLOAT_EQ(output(0, 2, x, c), 2.5f);
    }
  }
}

#ifndef XNNPACK_USE_YNNPACK

template <typename T>
void TestAveragePoolNaN() {
  for (size_t width : {9, 11}) {
    Tensor<T> input({1, 1, width, 19}, XnnExtraBytes);
    input.fill(1.0f);
    for (size_t c = 0; c < 17; ++c) {
      input(0, 0, c % width, c) = NAN;
    }
    input(0, 0, 0, 17) = INFINITY;
    input(0, 0, width - 1, 17) = -INFINITY;
    input(0, 0, 0, 18) = INFINITY;
    Tensor<T> output({1, 1, 1, 19});
    const float upper = width == 9 ? INFINITY : 1.0f;
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(input.extents(), input.base(), 0)
        .AddOutputTensor(output.extents(), output.base(), 1);
    ASSERT_EQ(
        xnn_define_average_pooling_2d(subgraph.Subgraph(), 0, 0, 0, 0, 1, width,
                                      1, 1, -INFINITY, upper, 0, 1, 0),
        xnn_status_success);
    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
    }
    ASSERT_EQ(status, xnn_status_success);
    ASSERT_EQ(subgraph.ReshapeRuntime().SetupRuntime().InvokeRuntime(),
              xnn_status_success);
    for (size_t c = 0; c < 18; ++c) {
      EXPECT_TRUE(std::isnan(float(output(0, 0, 0, c)))) << c;
    }
    EXPECT_EQ(float(output(0, 0, 0, 18)), upper);
  }
}

TEST(AveragePooling2DF16, PropagatesNaN) { TestAveragePoolNaN<xnn_float16>(); }
TEST(AveragePooling2DF32, PropagatesNaN) { TestAveragePoolNaN<float>(); }

TEST(AveragePooling2DF32, ClampToNegativeZero) {
  Tensor<float> input({1, 1, 2, 19}, XnnExtraBytes);
  input.fill(0.0f);
  Tensor<float> output({1, 1, 1, 19});
  SubgraphTester tester(2);
  tester.AddInputTensor(input.extents(), input.base(), 0)
      .AddOutputTensor(output.extents(), output.base(), 1);
  ASSERT_EQ(xnn_define_average_pooling_2d(tester.Subgraph(), 0, 0, 0, 0, 1, 2,
                                          1, 1, -INFINITY, -0.0f, 0, 1, 0),
            xnn_status_success);
  ASSERT_EQ(tester.CreateRuntime(), xnn_status_success);
  ASSERT_EQ(tester.ReshapeRuntime().SetupRuntime().InvokeRuntime(),
            xnn_status_success);
  for (size_t c = 0; c < 19; ++c) {
    EXPECT_EQ(output(0, 0, 0, c), 0.0f);
    EXPECT_TRUE(std::signbit(output(0, 0, 0, c))) << c;
  }
}

static xnn_status DefineAveragePooling2D(xnn_subgraph_t subgraph) {
  return xnn_define_average_pooling_2d(
      subgraph, /*input_padding_top=*/0, /*input_padding_right=*/0,
      /*input_padding_bottom=*/0, /*input_padding_left=*/0,
      /*pooling_height=*/2, /*pooling_width=*/2, /*stride_height=*/1,
      /*stride_width=*/1, -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(), /*input_id=*/0,
      /*output_id=*/1, /*flags=*/0);
}

TEST(AveragePooling2D, DefineRejectsUnsupportedInputDatatype) {
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor(4, xnn_datatype_int32, 0)
      .AddOutputTensor(4, xnn_datatype_int32, 1);
  EXPECT_EQ(DefineAveragePooling2D(subgraph.Subgraph()),
            xnn_status_unsupported_parameter);
}

TEST(AveragePooling2D, DefineRejectsUnsupportedOutputDatatype) {
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, 0)
      .AddOutputTensor(4, xnn_datatype_int32, 1);
  EXPECT_EQ(DefineAveragePooling2D(subgraph.Subgraph()),
            xnn_status_unsupported_parameter);
}

TEST(AveragePooling2D, DefineRejectsZeroPoolingSize) {
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, 0)
      .AddOutputTensor(4, xnn_datatype_fp32, 1);
  EXPECT_EQ(xnn_define_average_pooling_2d(
                subgraph.Subgraph(), /*input_padding_top=*/0,
                /*input_padding_right=*/0, /*input_padding_bottom=*/0,
                /*input_padding_left=*/0, /*pooling_height=*/0,
                /*pooling_width=*/2, /*stride_height=*/1, /*stride_width=*/1,
                -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), /*input_id=*/0,
                /*output_id=*/1, /*flags=*/0),
            xnn_status_invalid_parameter);
}

TEST(AveragePooling2D, DefineRejectsUnderflowQuantizedScaleForKernelArea) {
  for (xnn_datatype datatype : {xnn_datatype_qint8, xnn_datatype_quint8}) {
    const int32_t zero_point = datatype == xnn_datatype_quint8 ? 128 : 0;
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(4, datatype, {zero_point, 0x1.0p-32f}, 0)
        .AddOutputTensor(4, datatype, {zero_point, 1.0f}, 1);
    EXPECT_EQ(xnn_define_average_pooling_2d(
                  subgraph.Subgraph(), /*input_padding_top=*/0,
                  /*input_padding_right=*/0, /*input_padding_bottom=*/0,
                  /*input_padding_left=*/0, /*pooling_height=*/3,
                  /*pooling_width=*/3, /*stride_height=*/1, /*stride_width=*/1,
                  -std::numeric_limits<float>::infinity(),
                  std::numeric_limits<float>::infinity(), /*input_id=*/0,
                  /*output_id=*/1, /*flags=*/0),
              xnn_status_unsupported_parameter);
  }
}

TEST(AveragePooling2D, QuantizedCollapsedOutputRange) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (xnn_datatype datatype : {xnn_datatype_qint8, xnn_datatype_quint8}) {
    const int32_t zero_point = datatype == xnn_datatype_quint8 ? 128 : 0;
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor({1, 4, 4, 17}, datatype, {zero_point, 1.0f}, 0)
        .AddOutputTensor({1, 2, 2, 17}, datatype, {zero_point, 1.0f}, 1);
    ASSERT_EQ(xnn_status_success,
              xnn_define_average_pooling_2d(
                  subgraph.Subgraph(), /*input_padding_top=*/0,
                  /*input_padding_right=*/0, /*input_padding_bottom=*/0,
                  /*input_padding_left=*/0, /*pooling_height=*/3,
                  /*pooling_width=*/3, /*stride_height=*/1, /*stride_width=*/1,
                  /*output_min=*/0.0f, /*output_max=*/0.1f, /*input_id=*/0,
                  /*output_id=*/1, /*flags=*/0));
    ASSERT_EQ(xnn_status_success, subgraph.CreateRuntime());
    subgraph.ReshapeRuntime();
    std::vector<uint8_t> input(4 * 4 * 17 + XNN_EXTRA_BYTES, 200);
    std::vector<uint8_t> output(2 * 2 * 17, 42);
    subgraph.SetupExternalTensor(input.data(), 0)
        .SetupExternalTensor(output.data(), 1)
        .SetupRuntime()
        .InvokeRuntime();
    for (uint8_t v : output) {
      if (datatype == xnn_datatype_qint8) {
        EXPECT_EQ(static_cast<int8_t>(v), 0);
      } else {
        EXPECT_EQ(v, 128);
      }
    }
  }
}

TEST(AveragePooling2D, ReshapeOverflowInputElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_average_pooling_2d(
          subgraph, 0, 0, 0, 0, 1, 1, 1, 1, -INFINITY, INFINITY,
          input_id, output_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_id].shape.num_dims = 4;
  runtime->values[input_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input_id].shape.dim[1] = 2;
  runtime->values[input_id].shape.dim[2] = 2;
  runtime->values[input_id].shape.dim[3] = 1;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(AveragePooling2D, ReshapeOverflowOutputSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_average_pooling_2d(
          subgraph, 0, 0, 0, 0, 1, 1, 1, 1, -INFINITY, INFINITY,
          input_id, output_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_id].shape.num_dims = 4;
  runtime->values[input_id].shape.dim[0] = (SIZE_MAX / 4) + 1;
  runtime->values[input_id].shape.dim[1] = 1;
  runtime->values[input_id].shape.dim[2] = 1;
  runtime->values[input_id].shape.dim[3] = 1;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_TRUE(reshape_status == xnn_status_out_of_memory ||
              reshape_status == xnn_status_invalid_parameter);
}

TEST(AveragePooling2D, LargeKernelOneAxisPaddingSmallInput) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor({1, 3, 3, 8}, xnn_datatype_fp32, 0)
      .AddOutputTensor({1, 3, 1, 8}, xnn_datatype_fp32, 1)
      .AddAveragePooling2D(/*input_padding_top=*/2, /*input_padding_right=*/0,
                           /*input_padding_bottom=*/2, /*input_padding_left=*/0,
                           /*pooling_height=*/5, /*pooling_width=*/5,
                           /*stride_height=*/1, /*stride_width=*/1,
                           /*input_id=*/0, /*output_id=*/1);
  const xnn_status status = subgraph.CreateRuntime();
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  subgraph.ReshapeRuntime();
  Tensor<float> input({1, 3, 3, 8}, XnnExtraBytes);
  input.fill(9.0f);
  Tensor<float> output({1, 3, 1, 8});
  subgraph.SetupExternalTensor(input.base(), 0)
      .SetupExternalTensor(output.base(), 1)
      .SetupRuntime()
      .InvokeRuntime();
  for (float v : output) {
    EXPECT_FLOAT_EQ(v, 9.0f);
  }
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
