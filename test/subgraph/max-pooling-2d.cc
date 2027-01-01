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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/math.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/runtime-flags.h"
#include "test/subgraph/stencil.h"
#include "test/subgraph/subgraph-tester.h"

using testing::FloatNear;
using testing::Pointwise;

namespace xnnpack {

template <typename T>
Tensor<T> ReferenceImpl(Tensor<T> input, const StencilParams& kh,
                        const StencilParams& kw) {
  Tensor<T> output({input.extent(0), kh.output_extent(input.extent(1)),
                    kw.output_extent(input.extent(2)), input.extent(3)});

  // Pad the input
  size_t h_padding_max =
      std::max(kh.padding_max, kh.dilated_kernel_extent() - 1 - kh.padding_min);
  size_t w_padding_max =
      std::max(kw.padding_max, kw.dilated_kernel_extent() - 1 - kw.padding_min);
  Tensor<T> padded =
      input.pad(NumericLimits<T>::min(), {0, kh.padding_min, kw.padding_min, 0},
                {0, h_padding_max, w_padding_max, 0});

  padded = make_stencil_dim(padded, 2, kw);
  padded = make_stencil_dim(padded, 1, kh);
  for (size_t n = 0; n < output.extent(0); ++n) {
    for (size_t y = 0; y < output.extent(1); ++y) {
      for (size_t x = 0; x < output.extent(2); ++x) {
        for (size_t c = 0; c < output.extent(3); ++c) {
          T& output_nyxc = output(n, y, x, c);
          output_nyxc = NumericLimits<T>::max_identity();
          for (size_t dy = 0; dy < kh.size; ++dy) {
            for (size_t dx = 0; dx < kw.size; ++dx) {
              output_nyxc = std::max(output_nyxc, padded(n, y, dy, x, dx, c));
            }
          }
        }
      }
    }
  }

  return output;
}

template <typename T>
void TestImpl() {
  ReplicableRandomDevice rng;
  std::bernoulli_distribution bool_dist(0.5);

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_quantization_params quantization = {0, 1.0f};

  for (auto _ : FuzzTest(std::chrono::milliseconds(1000))) {
    StencilParams kw = random_stencil_params(rng);
    StencilParams kh = random_stencil_params(rng);

    const bool same_padding = bool_dist(rng);

    uint32_t flags = 0;
    if (same_padding) {
      flags |= XNN_FLAG_TENSORFLOW_SAME_PADDING;
      kw.padding_min = kw.padding_max = 0;
      kh.padding_min = kh.padding_max = 0;
    }

    // Define subgraph
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(4, xnn_datatype_of<T>(), quantization, 0)
        .AddOutputTensor(4, xnn_datatype_of<T>(), quantization, 1)
        .AddMaxPooling2D(kh.padding_min, kw.padding_max, kh.padding_max,
                         kw.padding_min, kh.size, kw.size, kh.stride, kw.stride,
                         kh.dilation, kw.dilation, 0, 1, flags);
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

      Tensor<T> input(input_shape, XnnExtraBytes);
      DatatypeGenerator<T> gen(-100.0f, 100.0f, quantization);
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
      Tensor<T> expected = ReferenceImpl(input, kh, kw);
      // This test should be exact, but it needs a tolerance because kernels
      // that use fp16 arithmetic might flush denormals to 0, but our reference
      // code might not.
      ASSERT_THAT(output,
                  Pointwise(FloatNear(epsilon(xnn_datatype_of<T>())), expected))
          << "output_shape=" << index_to_string(output_shape)
          << ", input_shape=" << index_to_string(input_shape) << ", kh=" << kh
          << ", kw=" << kw;
    }
  }
}

TEST(MaxPooling2DQS8, test) { TestImpl<quantized<int8_t>>(); }
TEST(MaxPooling2DQU8, test) { TestImpl<quantized<uint8_t>>(); }
TEST(MaxPooling2DF16, test) { TestImpl<xnn_float16>(); }
TEST(MaxPooling2DF32, test) { TestImpl<float>(); }

template <typename T>
void TestChainedZeroBatchSequenceImpl(
    const std::vector<std::vector<size_t>>& sequence) {
  ReplicableRandomDevice rng;
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const xnn_datatype datatype = xnn_datatype_of<T>();
  const xnn_quantization_params quantization =
      datatype == xnn_datatype_quint8 ? xnn_quantization_params{128, 0.5f}
                                      : xnn_quantization_params{0, 0.5f};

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
              xnn_define_max_pooling_2d(
                  subgraph.Subgraph(), c.kh.padding_min, c.kw.padding_max,
                  c.kh.padding_max, c.kw.padding_min, c.kh.size, c.kw.size,
                  c.kh.stride, c.kw.stride, c.kh.dilation, c.kw.dilation, -kInf,
                  kInf, 0, 1, flags));
    ASSERT_EQ(xnn_status_success,
              xnn_define_max_pooling_2d(
                  subgraph.Subgraph(), c.kh.padding_min, c.kw.padding_max,
                  c.kh.padding_max, c.kw.padding_min, c.kh.size, c.kw.size,
                  c.kh.stride, c.kw.stride, c.kh.dilation, c.kw.dilation, -kInf,
                  kInf, 1, 2, flags));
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
      DatatypeGenerator<T> gen(-40.0f, 40.0f, quantization);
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
        Tensor<T> mid = ReferenceImpl(input, kh1, kw1);
        Tensor<T> expected = ReferenceImpl(mid, kh2, kw2);
        ASSERT_THAT(output, Pointwise(FloatNear(epsilon(datatype)), expected))
            << "input_shape=" << index_to_string(input_shape) << ", kh=" << kh1
            << ", kw=" << kw1;
      }
    }
  }
}

TEST(MaxPooling2DQS8, chained_zero_batch) {
  TestChainedZeroBatchSequenceImpl<quantized<int8_t>>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(MaxPooling2DQU8, chained_zero_batch) {
  TestChainedZeroBatchSequenceImpl<quantized<uint8_t>>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(MaxPooling2DF16, chained_zero_batch) {
  TestChainedZeroBatchSequenceImpl<xnn_float16>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(MaxPooling2DF32, chained_zero_batch) {
  TestChainedZeroBatchSequenceImpl<float>({{0, 9, 11, 16}, {1, 9, 11, 16}});
}

TEST(MaxPooling2DQS8, chained_zero_batch_roundtrip) {
  TestChainedZeroBatchSequenceImpl<quantized<int8_t>>({{1, 9, 11, 16},
                                                       {0, 9, 11, 16},
                                                       {1, 9, 11, 16},
                                                       {0, 13, 15, 16},
                                                       {1, 9, 11, 16}});
}
TEST(MaxPooling2DQU8, chained_zero_batch_roundtrip) {
  TestChainedZeroBatchSequenceImpl<quantized<uint8_t>>({{1, 9, 11, 16},
                                                        {0, 9, 11, 16},
                                                        {1, 9, 11, 16},
                                                        {0, 13, 15, 16},
                                                        {1, 9, 11, 16}});
}
TEST(MaxPooling2DF16, chained_zero_batch_roundtrip) {
  TestChainedZeroBatchSequenceImpl<xnn_float16>({{1, 9, 11, 16},
                                                 {0, 9, 11, 16},
                                                 {1, 9, 11, 16},
                                                 {0, 13, 15, 16},
                                                 {1, 9, 11, 16}});
}
TEST(MaxPooling2DF32, chained_zero_batch_roundtrip) {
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
  const xnn_quantization_params quantization =
      datatype == xnn_datatype_quint8 ? xnn_quantization_params{128, 0.5f}
                                      : xnn_quantization_params{0, 0.5f};

  struct Case {
    StencilParams kh;
    StencilParams kw;
    bool same_padding;
    float output_min;
    float output_max;
  };
  const float kInf = std::numeric_limits<float>::infinity();
  const std::vector<Case> cases = {
      {{5, 1, 1, 2, 2}, {5, 1, 1, 2, 2}, false, -kInf, kInf},
      {{5, 1, 2, 1, 2}, {5, 2, 1, 0, 3}, false, -10.0f, 10.0f},
      {{9, 2, 1, 0, 0}, {9, 1, 2, 0, 0}, true, -10.0f, 10.0f},
      {{13, 1, 1, 0, 0}, {13, 1, 1, 0, 0}, true, -kInf, kInf},
  };

  const std::vector<std::vector<size_t>> input_shapes = {
      {1, 14, 15, 19},
      {2, 23, 27, 19},
      {1, 11, 13, 19},
  };

  for (const Case& c : cases) {
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(4, datatype, quantization, 0)
        .AddOutputTensor(4, datatype, quantization, 1);
    const uint32_t flags =
        c.same_padding ? XNN_FLAG_TENSORFLOW_SAME_PADDING : 0;
    ASSERT_EQ(xnn_status_success,
              xnn_define_max_pooling_2d(
                  subgraph.Subgraph(), c.kh.padding_min, c.kw.padding_max,
                  c.kh.padding_max, c.kw.padding_min, c.kh.size, c.kw.size,
                  c.kh.stride, c.kw.stride, c.kh.dilation, c.kw.dilation,
                  c.output_min, c.output_max, 0, 1, flags));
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
      DatatypeGenerator<T> gen(-40.0f, 40.0f, quantization);
      input.generate([&]() { return gen(rng); });

      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(1), output_shape);

      Tensor<T> output(output_shape);
      subgraph.SetupExternalTensor(output.base(), 1)
          .SetupRuntime()
          .InvokeRuntime();

      Tensor<T> expected = ReferenceImpl(input, kh, kw);
      if (std::isfinite(c.output_min) || std::isfinite(c.output_max)) {
        const T qmin = xnn_datatype_is_quantized(datatype)
                           ? quantize<T>(c.output_min, quantization)
                           : static_cast<T>(c.output_min);
        const T qmax = xnn_datatype_is_quantized(datatype)
                           ? quantize<T>(c.output_max, quantization)
                           : static_cast<T>(c.output_max);
        for (T& v : expected) {
          v = std::clamp(v, qmin, qmax);
        }
      }
      ASSERT_THAT(output, Pointwise(FloatNear(epsilon(datatype)), expected))
          << "input_shape=" << index_to_string(input_shape) << ", kh=" << kh
          << ", kw=" << kw;
    }
  }
}

TEST(MaxPooling2DQS8, large_kernel_separable) {
  TestLargeKernelImpl<quantized<int8_t>>();
}
TEST(MaxPooling2DQU8, large_kernel_separable) {
  TestLargeKernelImpl<quantized<uint8_t>>();
}
TEST(MaxPooling2DF16, large_kernel_separable) {
  TestLargeKernelImpl<xnn_float16>();
}
TEST(MaxPooling2DF32, large_kernel_separable) { TestLargeKernelImpl<float>(); }

template <typename T>
void TestLargeKernelZeroBatchSequenceImpl(
    const std::vector<std::vector<size_t>>& sequence) {
  ReplicableRandomDevice rng;
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const xnn_datatype datatype = xnn_datatype_of<T>();
  const xnn_quantization_params quantization =
      datatype == xnn_datatype_quint8 ? xnn_quantization_params{128, 0.5f}
                                      : xnn_quantization_params{0, 0.5f};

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
              xnn_define_max_pooling_2d(
                  subgraph.Subgraph(), c.kh.padding_min, c.kw.padding_max,
                  c.kh.padding_max, c.kw.padding_min, c.kh.size, c.kw.size,
                  c.kh.stride, c.kw.stride, c.kh.dilation, c.kw.dilation, -kInf,
                  kInf, 0, 1, flags));
    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }
    ASSERT_EQ(xnn_status_success, status);
#ifndef XNNPACK_USE_YNNPACK
    if ((xnn_test_runtime_flags() & XNN_FLAG_NO_OPERATOR_FUSION) == 0) {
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
      DatatypeGenerator<T> gen(-40.0f, 40.0f, quantization);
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
        Tensor<T> expected = ReferenceImpl(input, kh, kw);
        ASSERT_THAT(output, Pointwise(FloatNear(epsilon(datatype)), expected))
            << "input_shape=" << index_to_string(input_shape) << ", kh=" << kh
            << ", kw=" << kw;
      }
    }
  }
}

TEST(MaxPooling2DQS8, large_kernel_separable_zero_batch) {
  TestLargeKernelZeroBatchSequenceImpl<quantized<int8_t>>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(MaxPooling2DQU8, large_kernel_separable_zero_batch) {
  TestLargeKernelZeroBatchSequenceImpl<quantized<uint8_t>>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(MaxPooling2DF16, large_kernel_separable_zero_batch) {
  TestLargeKernelZeroBatchSequenceImpl<xnn_float16>(
      {{0, 9, 11, 16}, {1, 9, 11, 16}});
}
TEST(MaxPooling2DF32, large_kernel_separable_zero_batch) {
  TestLargeKernelZeroBatchSequenceImpl<float>({{0, 9, 11, 16}, {1, 9, 11, 16}});
}

TEST(MaxPooling2DQS8, large_kernel_separable_zero_batch_roundtrip) {
  TestLargeKernelZeroBatchSequenceImpl<quantized<int8_t>>({{1, 9, 11, 16},
                                                           {0, 9, 11, 16},
                                                           {1, 9, 11, 16},
                                                           {0, 13, 15, 16},
                                                           {1, 9, 11, 16}});
}
TEST(MaxPooling2DQU8, large_kernel_separable_zero_batch_roundtrip) {
  TestLargeKernelZeroBatchSequenceImpl<quantized<uint8_t>>({{1, 9, 11, 16},
                                                            {0, 9, 11, 16},
                                                            {1, 9, 11, 16},
                                                            {0, 13, 15, 16},
                                                            {1, 9, 11, 16}});
}
TEST(MaxPooling2DF16, large_kernel_separable_zero_batch_roundtrip) {
  TestLargeKernelZeroBatchSequenceImpl<xnn_float16>({{1, 9, 11, 16},
                                                     {0, 9, 11, 16},
                                                     {1, 9, 11, 16},
                                                     {0, 13, 15, 16},
                                                     {1, 9, 11, 16}});
}
TEST(MaxPooling2DF32, large_kernel_separable_zero_batch_roundtrip) {
  TestLargeKernelZeroBatchSequenceImpl<float>({{1, 9, 11, 16},
                                               {0, 9, 11, 16},
                                               {1, 9, 11, 16},
                                               {0, 13, 15, 16},
                                               {1, 9, 11, 16}});
}
#ifndef XNNPACK_USE_YNNPACK

template <typename T>
void TestMaxPoolNaN() {
  for (size_t width : {3, 11}) {
    Tensor<T> input({1, 1, width, 19}, XnnExtraBytes);
    input.fill(-2.0f);
    for (size_t c = 0; c < 18; ++c) {
      input(0, 0, c % width, c) = c % 2 ? -NAN : NAN;
    }
    input(0, 0, 1, 18) = INFINITY;
    Tensor<T> output({1, 1, 3, 19});
    const float upper = width == 3 ? INFINITY : 1.0f;
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(input.extents(), input.base(), 0)
        .AddOutputTensor(output.extents(), output.base(), 1);
    ASSERT_EQ(
        xnn_define_max_pooling_2d(subgraph.Subgraph(), 0, 1, 0, 1, 1, width, 1,
                                  1, 1, 1, -INFINITY, upper, 0, 1, 0),
        xnn_status_success);
    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
    }
    ASSERT_EQ(status, xnn_status_success);
    ASSERT_EQ(subgraph.ReshapeRuntime().SetupRuntime().InvokeRuntime(),
              xnn_status_success);
    for (size_t x = 0; x < 3; ++x) {
      for (size_t c = 0; c < 18; ++c) {
        const size_t nan_x = c % width + 1;  // In padded coordinates.
        const float actual = output(0, 0, x, c);
        if (x <= nan_x && nan_x < x + width) {
          EXPECT_TRUE(std::isnan(actual)) << x << ", " << c;
        } else {
          EXPECT_EQ(actual, -2.0f);
        }
      }
      EXPECT_EQ(float(output(0, 0, x, 18)), upper);
    }
  }
}

TEST(MaxPooling2DF16, PropagatesNaN) { TestMaxPoolNaN<xnn_float16>(); }
TEST(MaxPooling2DF32, PropagatesNaN) { TestMaxPoolNaN<float>(); }

static xnn_status DefineMaxPooling2D(xnn_subgraph_t subgraph) {
  return xnn_define_max_pooling_2d(
      subgraph, /*input_padding_top=*/0, /*input_padding_right=*/0,
      /*input_padding_bottom=*/0, /*input_padding_left=*/0,
      /*pooling_height=*/2, /*pooling_width=*/2, /*stride_height=*/1,
      /*stride_width=*/1, /*dilation_height=*/1, /*dilation_width=*/1,
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(), /*input_id=*/0,
      /*output_id=*/1, /*flags=*/0);
}

TEST(MaxPooling2D, DefineRejectsUnsupportedInputDatatype) {
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor(4, xnn_datatype_int32, 0)
      .AddOutputTensor(4, xnn_datatype_int32, 1);
  EXPECT_EQ(DefineMaxPooling2D(subgraph.Subgraph()),
            xnn_status_unsupported_parameter);
}

TEST(MaxPooling2D, DefineRejectsUnsupportedOutputDatatype) {
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, 0)
      .AddOutputTensor(4, xnn_datatype_int32, 1);
  EXPECT_EQ(DefineMaxPooling2D(subgraph.Subgraph()),
            xnn_status_unsupported_parameter);
}

TEST(MaxPooling2D, DefineRejectsInputOutputDatatypeMismatch) {
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, 0)
      .AddOutputTensor(4, xnn_datatype_fp16, 1);
  EXPECT_EQ(DefineMaxPooling2D(subgraph.Subgraph()),
            xnn_status_invalid_parameter);
}

TEST(MaxPooling2D, ReshapeOverflowInputElements) {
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
      xnn_define_max_pooling_2d(
          subgraph, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, -INFINITY, INFINITY,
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

TEST(MaxPooling2D, ReshapeOverflowOutputSize) {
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
      xnn_define_max_pooling_2d(
          subgraph, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, -INFINITY, INFINITY,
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

TEST(MaxPooling2DTest, DefineRejectsZeroPoolingDimension) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t dims[4] = {1, 4, 4, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  // Reject pooling_height == 0.
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_max_pooling_2d(
          subgraph, 0, 0, 0, 0, /*pooling_height=*/0, /*pooling_width=*/1,
          1, 1, 1, 1, -INFINITY, INFINITY, input_id, output_id, 0));

  // Reject pooling_width == 0.
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_max_pooling_2d(
          subgraph, 0, 0, 0, 0, /*pooling_height=*/1, /*pooling_width=*/0,
          1, 1, 1, 1, -INFINITY, INFINITY, input_id, output_id, 0));
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
