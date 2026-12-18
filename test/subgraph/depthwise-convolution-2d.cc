// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/math.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/quantization-helpers.h"
#include "test/subgraph/stencil.h"
#include "test/subgraph/subgraph-tester.h"

#ifndef XNNPACK_USE_YNNPACK
#include "src/xnnpack/common.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/subgraph.h"
#endif  // XNNPACK_USE_YNNPACK

namespace xnnpack {

template <typename Data, typename Filter, typename Bias, typename Scale>
Tensor<float> ReferenceImpl(Tensor<Data> input, Tensor<Filter> filter,
                            Tensor<Bias> bias,
                            const xnn_quantization_params& input_quantization,
                            int filter_zero_point, Tensor<float> filter_scale,
                            int bias_zero_point, Tensor<Scale> bias_scale,
                            int depth_multiplier, const StencilParams& kh,
                            const StencilParams& kw) {
  Tensor<float> output({input.extent(0), kh.output_extent(input.extent(1)),
                        kw.output_extent(input.extent(2)),
                        input.extent(3) * depth_multiplier});

  // Pad the input
  size_t h_padding_max =
      std::max(kh.padding_max, kh.dilated_kernel_extent() - 1 - kh.padding_min);
  size_t w_padding_max =
      std::max(kw.padding_max, kw.dilated_kernel_extent() - 1 - kw.padding_min);
  Tensor<Data> padded = input.pad(input_quantization.zero_point,
                                  {0, kh.padding_min, kw.padding_min, 0},
                                  {0, h_padding_max, w_padding_max, 0});

  padded = make_stencil_dim(padded, 2, kw);
  padded = make_stencil_dim(padded, 1, kh);
  for (size_t n = 0; n < output.extent(0); ++n) {
    for (size_t y = 0; y < output.extent(1); ++y) {
      for (size_t x = 0; x < output.extent(2); ++x) {
        for (size_t c = 0; c < output.extent(3); ++c) {
          xnn_quantization_params filter_quantization = {filter_zero_point,
                                                         filter_scale(c)};
          const size_t ic = c / depth_multiplier;
          double output_nyxc =
              bias.empty()
                  ? 0.0f
                  : dequantize(bias(c), {bias_zero_point, bias_scale(c)});
          for (size_t dy = 0; dy < kh.size; ++dy) {
            for (size_t dx = 0; dx < kw.size; ++dx) {
              float padded_nyxc =
                  dequantize(padded(n, y, dy, x, dx, ic), input_quantization);
              float filter_yxc =
                  dequantize(filter(0, dy, dx, c), filter_quantization);
              output_nyxc += padded_nyxc * filter_yxc;
            }
          }
          output(n, y, x, c) = output_nyxc;
        }
      }
    }
  }

  return output;
}

DepthwiseConvolutionParams StencilToDepthwiseConvolutionParams(
    const StencilParams& kh, const StencilParams& kw) {
  DepthwiseConvolutionParams params;
  params.padding.top = kh.padding_min;
  params.padding.left = kw.padding_min;
  params.padding.bottom = kh.padding_max;
  params.padding.right = kw.padding_max;
  params.kernel.height = kh.size;
  params.kernel.width = kw.size;
  params.subsampling.height = kh.stride;
  params.subsampling.width = kw.stride;
  params.dilation.height = kh.dilation;
  params.dilation.width = kw.dilation;
  return params;
}

template <typename Input, typename Filter, typename Bias, typename Output>
xnn_quantization_params CalculateConvolutionQuantizationParams(
    size_t reduction_size, xnn_quantization_params input_quantization,
    xnn_quantization_params filter_quantization,
    xnn_quantization_params bias_quantization) {
  if (!xnn_datatype_is_quantized(xnn_datatype_of<Output>())) {
    return {0, 1.0f};
  }

  // Get the dequantized input and filter ranges.
  const float input_min =
      dequantize(NumericLimits<Input>::min(), input_quantization);
  const float input_max =
      dequantize(NumericLimits<Input>::max(), input_quantization);
  const float filter_min =
      dequantize(NumericLimits<Filter>::min(), filter_quantization);
  const float filter_max =
      dequantize(NumericLimits<Filter>::max(), filter_quantization);

  const float bias_min = dequantize(-max_abs_bias<Bias>(), bias_quantization);
  const float bias_max = dequantize(max_abs_bias<Bias>(), bias_quantization);

  // Find the range of the product of an input and a filter value.
  std::array<float, 4> corners = {
      input_min * filter_min,
      input_max * filter_min,
      input_min * filter_max,
      input_max * filter_max,
  };
  auto input_filter_minmax =
      std::minmax_element(corners.begin(), corners.end());

  const float output_min =
      *input_filter_minmax.first * reduction_size + bias_min;
  const float output_max =
      *input_filter_minmax.second * reduction_size + bias_max;

  // Now we want the output quantization to hold the range of the output.
  return quantization_for_range<Output>(output_min, output_max);
}

template <typename Data, typename Filter, typename Bias, typename Scale = float>
void TestImpl(bool channelwise_quantization = false) {
  ReplicableRandomDevice rng;

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  auto data_gen = MakeDatatypeGenerator(Data());

  for (auto _ : FuzzTest(std::chrono::milliseconds(1000))) {
    // Generate some random kernel and shape parameters.
    StencilParams kw = random_stencil_params(rng);
    StencilParams kh = random_stencil_params(rng);

    std::bernoulli_distribution bool_dist(0.5);
    const bool same_padding = bool_dist(rng);

    uint32_t flags = 0;
    if (same_padding) {
      flags |= XNN_FLAG_TENSORFLOW_SAME_PADDING;
      kw.padding_min = kw.padding_max = 0;
      kh.padding_min = kh.padding_max = 0;
    }

    DepthwiseConvolutionParams params =
        StencilToDepthwiseConvolutionParams(kh, kw);
    std::uniform_int_distribution<> depth_multiplier_dist(1, 7);
    std::uniform_int_distribution<> input_channels_dist{10, 15};
    params.depth_multiplier = depth_multiplier_dist(rng);
    params.input_channels = input_channels_dist(rng);

    // Make a random filter.
    std::vector<size_t> filter_shape = {
        1,
        params.kernel.height,
        params.kernel.width,
        params.input_channels * params.depth_multiplier,
    };
    DatatypeGenerator<Filter> filter_gen =
        MakeDatatypeGenerator(Filter(), /*symmetric_range=*/true);
    Tensor<Filter> filter(filter_shape, XnnExtraBytes);
    filter.generate([&]() { return filter_gen(rng); });

    // (Maybe) make a random bias.
    Tensor<Bias> bias;
    if (bool_dist(rng)) {
      std::vector<size_t> bias_shape = {params.input_channels *
                                        params.depth_multiplier};
      DatatypeGenerator<Bias> bias_gen = MakeDatatypeGenerator(
          Bias(), -max_abs_bias<Bias>(), max_abs_bias<Bias>());
      bias = Tensor<Bias>(bias_shape, XnnExtraBytes);
      bias.generate([&]() { return bias_gen(rng); });
    }

    xnn_quantization_params input_quantization =
        random_quantization(xnn_datatype_of<Data>(), rng, 0.001f, 2.0f);

    // The filter quantization might have a per-channel scale. We always store
    // the scale in a Tensor, but it might be a broadcast of a single value.
    xnn_quantization_params filter_quantization =
        random_quantization(xnn_datatype_of<Filter>(), rng, 0.001f, 2.0f);
    Tensor<float> filter_scale(
        {channelwise_quantization ? filter.extent(3) : 1});
    if (filter_scale.size() > 1) {
      // Generate random per-channel scales, in the range of the original scale.
      std::uniform_real_distribution<float> filter_scale_dist(
          0.001f, filter_quantization.scale);
      filter_scale.generate([&]() { return filter_scale_dist(rng); });
    } else {
      filter_scale.fill(filter_quantization.scale);
    }
    broadcast_extent_1(filter_scale);

    // The output quantization is computed from the kernel size and input
    // quantization.
    xnn_quantization_params bias_quantization =
        xnn_datatype_is_quantized(datatype_of<Bias>())
            ? xnn_quantization_params{0, input_quantization.scale *
                                             filter_quantization.scale}
            : xnn_quantization_params{0, 1.0f};
    xnn_quantization_params output_quantization =
        CalculateConvolutionQuantizationParams<Data, Filter, Bias, Data>(
            params.kernel.width * params.kernel.height, input_quantization,
            filter_quantization, bias_quantization);

    params.output_min = dequantize(data_gen(rng), output_quantization);
    params.output_max = dequantize(data_gen(rng), output_quantization);
    if (params.output_min >= params.output_max) {
      // ~50% of the time, there is no min/max.
      params.output_min = -std::numeric_limits<float>::infinity();
      params.output_max = std::numeric_limits<float>::infinity();
    }

    int32_t bias_zero_point;
    Tensor<Scale> bias_scale({bias.size()});
    if (xnn_datatype_is_channelwise_quantized(datatype_of<Bias>())) {
      bias_zero_point = filter_quantization.zero_point;
      for (size_t k = 0; k < bias_scale.extent(0); k++) {
        bias_scale(k) = input_quantization.scale * filter_scale(k);
      }
    } else {
      bias_zero_point = bias_quantization.zero_point;
      bias_scale.fill(bias_quantization.scale);
    }

    SubgraphTester subgraph(4);
    const uint32_t input_id = 0;
    const uint32_t filter_id = 1;
    const uint32_t bias_id = bias.empty() ? XNN_INVALID_VALUE_ID : 2;
    const uint32_t output_id = 3;
    subgraph.AddInputTensor(4, xnn_datatype_of<Data>(), input_quantization,
                            input_id);
    if (channelwise_quantization) {
      subgraph.AddStaticTensorQS8(
          filter.extents(), /*channel_dim=*/3, TensorType::kDense,
          filter_scale.data(), filter_id,
          /*flags=*/0, reinterpret_cast<int8_t*>(filter.base()));
    } else {
      subgraph.AddStaticTensor(filter.extents(), filter_id, filter.base(),
                               filter_quantization);
    }
    if (bias_id != XNN_INVALID_VALUE_ID) {
      if (xnn_datatype_is_channelwise_quantized(datatype_of<Bias>())) {
        subgraph.AddStaticChannelwiseQuantizedTensor(
            bias.extents(), /*channel_dim=*/0, datatype_of<Bias>(),
            bias_scale.data(), bias_id, /*flags=*/0, bias.base());
      } else {
        subgraph.AddStaticTensor(bias.extents(), bias_id, bias.base(),
                                 bias_quantization);
      }
    }
    subgraph
        .AddOutputTensor(4, xnn_datatype_of<Data>(), output_quantization,
                         output_id)
        .AddDepthwiseConvolution2D(params, input_id, filter_id, bias_id,
                                   output_id, flags);
    xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }

    // Run the subgraph twice, with a different input/output shape each time.
    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> output_shape = random_shape(rng, 4);
      std::vector<size_t> input_shape = {
          output_shape[0],
          kh.input_extent(output_shape[1], same_padding),
          kw.input_extent(output_shape[2], same_padding),
          params.input_channels,
      };
      output_shape[3] = params.input_channels * params.depth_multiplier;

      if (same_padding) {
        kh.compute_tf_same_padding(input_shape[1]);
        kw.compute_tf_same_padding(input_shape[2]);
      }

      Tensor<Data> input(input_shape, XnnExtraBytes);
      input.generate([&]() { return data_gen(rng); });

      subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(output_id), output_shape)
          << ", input_shape=" << index_to_string(input_shape) << ", kh=" << kh
          << ", kw=" << kw;

      // Run subgraph
      Tensor<Data> output(output_shape);
      subgraph.SetupExternalTensor(output.base(), output_id)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      Tensor<float> expected = ReferenceImpl(
          input, filter, bias, input_quantization,
          filter_quantization.zero_point, filter_scale, bias_zero_point,
          bias_scale, params.depth_multiplier, kh, kw);

      for (const auto& i : EnumerateIndices(output.extents())) {
        expected(i) = std::max(expected(i), params.output_min);
        expected(i) = std::min(expected(i), params.output_max);
        if (xnn_datatype_is_quantized(xnn_datatype_of<Data>())) {
          ASSERT_NEAR(output(i),
                      quantize<Data>(expected(i), output_quantization), 1)
              << "input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", kh=" << kh << ", kw=" << kw;
        } else {
          const float epsilon = xnnpack::epsilon(xnn_datatype_of<Data>());
          float tolerance = (std::abs(expected(i)) + 1.0f) * epsilon * 20.0f;
          ASSERT_NEAR(static_cast<float>(output(i)), expected(i), tolerance)
              << "input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", kh=" << kh << ", kw=" << kw
              << ", bias_empty=" << bias.empty();
        }
      }
    }
  }
}

using quint8 = quantized<uint8_t>;
using qint8 = quantized<int8_t>;
using qint32 = quantized<int32_t>;

TEST(DepthwiseConvolution2DQC8, test) {
  TestImpl<qint8, qint8, qcint32>(/*channelwise_quantization=*/true);
}
TEST(DepthwiseConvolution2DQU8, test) { TestImpl<quint8, quint8, qint32>(); }
TEST(DepthwiseConvolution2DQS8, test) { TestImpl<qint8, qint8, qint32>(); }
TEST(DepthwiseConvolution2DF16, test) {
  TestImpl<xnn_float16, xnn_float16, xnn_float16>();
}
TEST(DepthwiseConvolution2DF16F16F32, test) {
  TestImpl<xnn_float16, xnn_float16, float>();
}
TEST(DepthwiseConvolution2DF16F32, test) {
  TestImpl<xnn_float16, float, float>();
}
TEST(DepthwiseConvolution2DF32, test) { TestImpl<float, float, float>(); }
TEST(DepthwiseConvolution2DBF16, test) {
  TestImpl<xnn_bfloat16, xnn_bfloat16, float>();
}
TEST(DepthwiseConvolution2DBF16BF16BF16, test) {
  TestImpl<xnn_bfloat16, xnn_bfloat16, xnn_bfloat16>();
}

template <typename Data, typename Filter, typename Bias>
void TestSparseNchw(uint32_t extra_runtime_flags = 0) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const std::vector<size_t> input_shape = {1, 8, 8, 3};
  const std::vector<size_t> conv1_filter_shape = {4, 3, 3, 3};
  const std::vector<size_t> conv1_bias_shape = {4};
  const std::vector<size_t> v1_shape = {1, 4, 4, 4};
  const std::vector<size_t> dw_filter_shape = {1, 3, 3, 4};
  const std::vector<size_t> dw_bias_shape = {4};
  const std::vector<size_t> v2_shape = {1, 4, 4, 4};
  const std::vector<size_t> conv2_filter_shape = {4, 1, 1, 4};
  const std::vector<size_t> conv2_bias_shape = {4};
  const std::vector<size_t> v3_shape = {1, 4, 4, 4};
  const std::vector<size_t> output_shape = {1, 4};

  Tensor<Filter> conv1_filter(conv1_filter_shape, XnnExtraBytes);
  conv1_filter.fill(static_cast<Filter>(0.0f));
  for (size_t oc = 0; oc < 4; ++oc) {
    conv1_filter(oc, 1, 1, 0) = static_cast<Filter>(1.0f);
  }
  Tensor<Bias> conv1_bias(conv1_bias_shape, XnnExtraBytes);
  conv1_bias.fill(static_cast<Bias>(0.5f));

  Tensor<Filter> dw_filter(dw_filter_shape, XnnExtraBytes);
  dw_filter.fill(static_cast<Filter>(0.0f));
  for (size_t c = 0; c < 4; ++c) {
    dw_filter(0, 1, 1, c) = static_cast<Filter>(2.0f);
  }
  Tensor<Bias> dw_bias(dw_bias_shape, XnnExtraBytes);
  dw_bias.fill(static_cast<Bias>(0.25f));

  // >= 2/3 zeros in 1x1 conv filter enables NCHW sparse inference rewrite.
  Tensor<Filter> conv2_filter(conv2_filter_shape, XnnExtraBytes);
  conv2_filter.fill(static_cast<Filter>(0.0f));
  for (size_t c = 0; c < 4; ++c) {
    conv2_filter(c, 0, 0, c) = static_cast<Filter>(1.0f);
  }
  Tensor<Bias> conv2_bias(conv2_bias_shape, XnnExtraBytes);
  conv2_bias.fill(static_cast<Bias>(1.0f));

  SubgraphTester subgraph(2);
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  uint32_t conv1_filter_id = XNN_INVALID_VALUE_ID;
  uint32_t conv1_bias_id = XNN_INVALID_VALUE_ID;
  uint32_t v1_id = XNN_INVALID_VALUE_ID;
  uint32_t dw_filter_id = XNN_INVALID_VALUE_ID;
  uint32_t dw_bias_id = XNN_INVALID_VALUE_ID;
  uint32_t v2_id = XNN_INVALID_VALUE_ID;
  uint32_t conv2_filter_id = XNN_INVALID_VALUE_ID;
  uint32_t conv2_bias_id = XNN_INVALID_VALUE_ID;
  uint32_t v3_id = XNN_INVALID_VALUE_ID;

  subgraph.AddInputTensor(input_shape, xnn_datatype_of<Data>(), input_id)
      .AddInternalStaticTensor(conv1_filter_shape, xnn_datatype_of<Filter>(),
                               &conv1_filter_id, conv1_filter.base())
      .AddInternalStaticTensor(conv1_bias_shape, xnn_datatype_of<Bias>(),
                               &conv1_bias_id, conv1_bias.base())
      .AddInternalDynamicTensor(v1_shape, xnn_datatype_of<Data>(), &v1_id)
      .AddInternalStaticTensor(dw_filter_shape, xnn_datatype_of<Filter>(),
                               &dw_filter_id, dw_filter.base())
      .AddInternalStaticTensor(dw_bias_shape, xnn_datatype_of<Bias>(),
                               &dw_bias_id, dw_bias.base())
      .AddInternalDynamicTensor(v2_shape, xnn_datatype_of<Data>(), &v2_id)
      .AddInternalStaticTensor(conv2_filter_shape, xnn_datatype_of<Filter>(),
                               &conv2_filter_id, conv2_filter.base())
      .AddInternalStaticTensor(conv2_bias_shape, xnn_datatype_of<Bias>(),
                               &conv2_bias_id, conv2_bias.base())
      .AddInternalDynamicTensor(v3_shape, xnn_datatype_of<Data>(), &v3_id)
      .AddOutputTensor(output_shape, xnn_datatype_of<Data>(), output_id)
      .AddConvolution2D(
          ConvolutionParams{Padding{1, 1, 1, 1}, Kernel{3, 3},
                            Subsampling{2, 2}, Dilation{1, 1}, /*groups=*/1,
                            /*group_input_channels=*/3,
                            /*group_output_channels=*/4},
          input_id, conv1_filter_id, conv1_bias_id, v1_id)
      .AddDepthwiseConvolution2D(
          DepthwiseConvolutionParams{Padding{1, 1, 1, 1}, Kernel{3, 3},
                                     Subsampling{1, 1}, Dilation{1, 1},
                                     /*depth_multiplier=*/1,
                                     /*input_channels=*/4},
          v1_id, dw_filter_id, dw_bias_id, v2_id)
      .AddConvolution2D(
          ConvolutionParams{Padding{0, 0, 0, 0}, Kernel{1, 1},
                            Subsampling{1, 1}, Dilation{1, 1}, /*groups=*/1,
                            /*group_input_channels=*/4,
                            /*group_output_channels=*/4},
          v2_id, conv2_filter_id, conv2_bias_id, v3_id)
      .AddGlobalAveragePooling(v3_id, output_id);

  xnn_status status = subgraph.CreateRuntime(
      /*threadpool=*/nullptr,
      XNN_FLAG_HINT_SPARSE_INFERENCE | extra_runtime_flags);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(status, xnn_status_success);

  Tensor<Data> input(input_shape, XnnExtraBytes);
  input.fill(static_cast<Data>(1.0f));
  Tensor<Data> output(output_shape);

  subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
      .ReshapeRuntime();
  ASSERT_EQ(subgraph.GetExternalTensorShape(output_id), output_shape);
  subgraph.SetupExternalTensor(output.base(), output_id)
      .SetupRuntime()
      .InvokeRuntime();
  ASSERT_EQ(subgraph.Status(), xnn_status_success);

  for (size_t c = 0; c < 4; ++c) {
    EXPECT_NEAR(static_cast<float>(output(0, c)), 4.25f, 1e-3f);
  }
}

TEST(DepthwiseConvolution2DF16F32, sparse_nchw) {
#ifndef XNNPACK_USE_YNNPACK
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  const xnn_hardware_config* hw = xnn_init_hardware_config();
  if (hw != nullptr && !xnn_is_f16_chw_compatible_config(hw)) {
    struct HardwareConfigGuard {
      explicit HardwareConfigGuard(const xnn_hardware_config& config) {
        xnn_set_hardware_config(&config);
      }
      ~HardwareConfigGuard() { xnn_reset_hardware_config(); }
    };
    xnn_hardware_config mock_hw = *hw;
#if XNN_ARCH_X86 || XNN_ARCH_X86_64
    mock_hw.arch_flags &= ~xnn_arch_x86_avx;
#endif  // XNN_ARCH_X86 || XNN_ARCH_X86_64
    HardwareConfigGuard guard(mock_hw);

    const std::vector<size_t> input_shape = {1, 4, 4, 4};
    const std::vector<size_t> filter_shape = {1, 3, 3, 4};
    const std::vector<size_t> bias_shape = {4};
    const std::vector<size_t> output_shape = {1, 4, 4, 4};

    Tensor<float> filter(filter_shape, XnnExtraBytes);
    filter.fill(1.0f);
    Tensor<float> bias(bias_shape, XnnExtraBytes);
    bias.fill(0.0f);

    xnn_subgraph_t subgraph = nullptr;
    ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
        subgraph, xnn_delete_subgraph);

    uint32_t input_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(
                  subgraph, xnn_datatype_fp16, input_shape.size(),
                  input_shape.data(), nullptr, /*external_id=*/0,
                  XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));
    uint32_t output_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(
                  subgraph, xnn_datatype_fp16, output_shape.size(),
                  output_shape.data(), nullptr, /*external_id=*/1,
                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));
    uint32_t filter_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(
                  subgraph, xnn_datatype_fp32, filter_shape.size(),
                  filter_shape.data(), filter.base(), XNN_INVALID_VALUE_ID, 0,
                  &filter_id));
    uint32_t bias_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(
                  subgraph, xnn_datatype_fp32, bias_shape.size(),
                  bias_shape.data(), bias.base(), XNN_INVALID_VALUE_ID, 0,
                  &bias_id));
    ASSERT_EQ(xnn_status_success,
              xnn_define_depthwise_convolution_2d(
                  subgraph, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 1, 4,
                  -std::numeric_limits<float>::infinity(),
                  std::numeric_limits<float>::infinity(), input_id, filter_id,
                  bias_id, output_id, /*flags=*/0));

    std::vector<xnn_runtime_value> values(subgraph->num_values);
    for (size_t i = 0; i < subgraph->num_values; ++i) {
      xnn_runtime_value_copy(&values[i], &subgraph->values[i]);
      values[i].id = subgraph->values[i].id;
    }
    values[input_id].flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;
    values[output_id].flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;

    xnn_operator_data opdata = {};
    const xnn_node* node = &subgraph->nodes[0];
    const xnn_status status =
        node->create(node, values.data(), values.size(), &opdata, nullptr);
    if (opdata.operator_objects[0] != nullptr) {
      xnn_delete_operator(opdata.operator_objects[0]);
    }
    EXPECT_EQ(status, xnn_status_unsupported_hardware);
    EXPECT_EQ(opdata.operator_objects[0], nullptr);
    return;
  }
#endif  // XNNPACK_USE_YNNPACK
  TestSparseNchw<xnn_float16, float, float>();
}

TEST(DepthwiseConvolution2DF16F16F32, sparse_nchw) {
  TestSparseNchw<xnn_float16, xnn_float16, float>();
}

TEST(DepthwiseConvolution2DF16, sparse_nchw) {
  TestSparseNchw<xnn_float16, xnn_float16, xnn_float16>();
}

TEST(DepthwiseConvolution2DF32, sparse_nchw_force_fp16) {
  TestSparseNchw<float, float, float>(XNN_FLAG_FORCE_FP16_INFERENCE);
}

TEST(DepthwiseConvolution2D, reshape_rejects_input_channel_mismatch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  DepthwiseConvolutionParams params;
  params.padding = {0, 0, 0, 0};
  params.kernel = {3, 3};
  params.subsampling = {1, 1};
  params.dilation = {1, 1};
  params.depth_multiplier = 1;
  params.input_channels = 4;

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;

  Tensor<float> filter(std::vector<size_t>{1, 3, 3, 4});
  filter.fill(0.0f);
  Tensor<float> bias(std::vector<size_t>{4});
  bias.fill(0.0f);

  SubgraphTester subgraph(4);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, input_id)
      .AddStaticTensor(filter.extents(), filter_id, filter.base())
      .AddStaticTensor(bias.extents(), bias_id, bias.base())
      .AddOutputTensor(4, xnn_datatype_fp32, output_id)
      .AddDepthwiseConvolution2D(params, input_id, filter_id, bias_id,
                                 output_id);
  if (subgraph.CreateRuntime() == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }

  // The operator was created for input_channels == 4. A single-channel runtime
  // input must be rejected before the indirection buffer strides past the end
  // of the smaller input.
  std::vector<float> input(1 * 8 * 8 * 1);
  subgraph.ReshapeExternalTensor({1, 8, 8, 1}, input.data(), input_id)
      .ReshapeRuntime();
  EXPECT_EQ(subgraph.Status(), xnn_status_invalid_parameter);
}

#ifndef XNNPACK_USE_YNNPACK
TEST(DepthwiseConvolution2D, reshape_rejects_rank_3_input) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  DepthwiseConvolutionParams params;
  params.padding = {0, 0, 0, 0};
  params.kernel = {3, 3};
  params.subsampling = {1, 1};
  params.dilation = {1, 1};
  params.depth_multiplier = 1;
  params.input_channels = 4;

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;

  Tensor<float> filter(std::vector<size_t>{1, 3, 3, 4});
  filter.fill(0.0f);
  Tensor<float> bias(std::vector<size_t>{4});
  bias.fill(0.0f);

  SubgraphTester subgraph(4);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, input_id)
      .AddStaticTensor(filter.extents(), filter_id, filter.base())
      .AddStaticTensor(bias.extents(), bias_id, bias.base())
      .AddOutputTensor(4, xnn_datatype_fp32, output_id)
      .AddDepthwiseConvolution2D(params, input_id, filter_id, bias_id,
                                 output_id);
  if (subgraph.CreateRuntime() == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }

  std::vector<float> input(1 * 8 * 4);
  subgraph.ReshapeExternalTensor({1, 8, 4}, input.data(), input_id)
      .ReshapeRuntime();
  EXPECT_EQ(subgraph.Status(), xnn_status_invalid_parameter);
}
#endif  // XNNPACK_USE_YNNPACK

#ifndef XNNPACK_USE_YNNPACK
TEST(DepthwiseConvolution2D, ReshapeOverflowInputElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(4, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  const size_t filter_dims[4] = {1, 1, 1, 2};
  const float filter_data[2] = {1.0f, 1.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, filter_dims, filter_data,
          /*external_id=*/XNN_INVALID_VALUE_ID, /*flags=*/0, &filter_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_depthwise_convolution_2d(
          subgraph, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), input_id, filter_id,
          /*bias_id=*/XNN_INVALID_VALUE_ID, output_id, 0));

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
  runtime->values[input_id].shape.dim[3] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(DepthwiseConvolution2D, ReshapeOverflowOutputSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(4, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  const size_t filter_dims[4] = {1, 1, 1, 2};
  const float filter_data[2] = {1.0f, 1.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, filter_dims, filter_data,
          /*external_id=*/XNN_INVALID_VALUE_ID, /*flags=*/0, &filter_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_depthwise_convolution_2d(
          subgraph, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2,
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), input_id, filter_id,
          /*bias_id=*/XNN_INVALID_VALUE_ID, output_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  const size_t large_dim = (SIZE_MAX / (2 * 2 * 2 * sizeof(float))) + 1;
  runtime->values[input_id].shape.num_dims = 4;
  runtime->values[input_id].shape.dim[0] = large_dim;
  runtime->values[input_id].shape.dim[1] = 2;
  runtime->values[input_id].shape.dim[2] = 2;
  runtime->values[input_id].shape.dim[3] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_TRUE(reshape_status == xnn_status_out_of_memory ||
              reshape_status == xnn_status_invalid_parameter);
}

// Checks the status returned by `xnn_define_depthwise_convolution_2d` for a
// 3x3 depthwise convolution with 4 input channels and a depth multiplier of 2.
class DepthwiseConvolution2DDefine : public ::testing::Test {
 protected:
  uint32_t DenseTensor(xnn_datatype datatype, std::vector<size_t> dims,
                       bool is_static = false) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    if (is_static) {
      tester_.AddInternalStaticTensor(dims, datatype, &id, data_.data());
    } else {
      tester_.AddInternalDynamicTensor(dims, datatype, &id);
    }
    return id;
  }

  uint32_t QuantizedTensor(xnn_datatype datatype, int32_t zero_point,
                           std::vector<size_t> dims, bool is_static = false) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    if (is_static) {
      tester_.AddInternalStaticTensor(dims, datatype, {zero_point, 1.0f}, &id,
                                      data_.data());
    } else {
      tester_.AddInternalDynamicTensor(dims, datatype, {zero_point, 1.0f}, &id);
    }
    return id;
  }

  uint32_t ChannelwiseTensor(xnn_datatype datatype, std::vector<size_t> dims,
                             size_t channel_dim,
                             const float* zero_points = nullptr) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    tester_.AddInternalChannelwiseQuantizedTensor(
        dims, channel_dim, datatype, /*zero_point=*/0, scales_.data(),
        zero_points, &id, data_.data());
    return id;
  }

  xnn_status Define(uint32_t input_id, uint32_t filter_id, uint32_t bias_id,
                    uint32_t output_id) {
    return xnn_define_depthwise_convolution_2d(
        tester_.Subgraph(), /*input_padding_top=*/0, /*input_padding_right=*/0,
        /*input_padding_bottom=*/0, /*input_padding_left=*/0,
        /*kernel_height=*/3, /*kernel_width=*/3, /*subsampling_height=*/1,
        /*subsampling_width=*/1, /*dilation_height=*/1, /*dilation_width=*/1,
        /*depth_multiplier=*/2, /*input_channels=*/4, -INFINITY, INFINITY,
        input_id, filter_id, bias_id, output_id, /*flags=*/0);
  }

  const std::vector<size_t> input_dims_ = {1, 5, 5, 4};
  const std::vector<size_t> filter_dims_ = {1, 3, 3, 8};
  const std::vector<size_t> bias_dims_ = {8};
  const std::vector<size_t> output_dims_ = {1, 3, 3, 8};

 private:
  SubgraphTester tester_{/*external_value_ids=*/0};
  std::vector<float> data_ = std::vector<float>(3 * 3 * 8, 0.0f);
  std::vector<float> scales_ = std::vector<float>(8, 1.0f);
};

TEST_F(DepthwiseConvolution2DDefine, UnsupportedInputDatatype) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_int32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedFilterDatatype) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_int32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedBiasDatatype) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_int32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedOutputDatatype) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_int32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedQint8FilterZeroPoint) {
  EXPECT_EQ(Define(QuantizedTensor(xnn_datatype_qint8, 0, input_dims_),
                   QuantizedTensor(xnn_datatype_qint8, /*zero_point=*/1,
                                   filter_dims_, /*is_static=*/true),
                   XNN_INVALID_VALUE_ID,
                   QuantizedTensor(xnn_datatype_qint8, 0, output_dims_)),
            xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedDynamicFilter) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedDynamicBias) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedDatatypeCombinationWithBias) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             QuantizedTensor(xnn_datatype_qint32, 0, bias_dims_,
                             /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine,
       UnsupportedDatatypeCombinationWithoutBias) {
  EXPECT_EQ(Define(DenseTensor(xnn_datatype_fp32, input_dims_),
                   QuantizedTensor(xnn_datatype_qint8, 0, filter_dims_,
                                   /*is_static=*/true),
                   XNN_INVALID_VALUE_ID,
                   DenseTensor(xnn_datatype_fp32, output_dims_)),
            xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedFilterChannelDimension) {
  EXPECT_EQ(Define(QuantizedTensor(xnn_datatype_qint8, 0, input_dims_),
                   ChannelwiseTensor(xnn_datatype_qcint8, filter_dims_,
                                     /*channel_dim=*/0),
                   XNN_INVALID_VALUE_ID,
                   QuantizedTensor(xnn_datatype_qint8, 0, output_dims_)),
            xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, UnsupportedFilterChannelwiseZeroPoint) {
  const std::vector<float> zero_points(8, 1.0f);
  EXPECT_EQ(Define(QuantizedTensor(xnn_datatype_qint8, 0, input_dims_),
                   ChannelwiseTensor(xnn_datatype_qcint8, filter_dims_,
                                     /*channel_dim=*/3, zero_points.data()),
                   XNN_INVALID_VALUE_ID,
                   QuantizedTensor(xnn_datatype_qint8, 0, output_dims_)),
            xnn_status_unsupported_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, InvalidFilterId) {
  EXPECT_EQ(Define(DenseTensor(xnn_datatype_fp32, input_dims_),
                   /*filter_id=*/1000,
                   DenseTensor(xnn_datatype_fp32, bias_dims_,
                               /*is_static=*/true),
                   DenseTensor(xnn_datatype_fp32, output_dims_)),
            xnn_status_invalid_parameter);
}

TEST_F(DepthwiseConvolution2DDefine, ValidQC8) {
  EXPECT_EQ(Define(QuantizedTensor(xnn_datatype_qint8, 0, input_dims_),
                   ChannelwiseTensor(xnn_datatype_qcint8, filter_dims_,
                                     /*channel_dim=*/3),
                   XNN_INVALID_VALUE_ID,
                   QuantizedTensor(xnn_datatype_qint8, 0, output_dims_)),
            xnn_status_success);
}

TEST(DepthwiseConvolution2DF16, NchwNativeAndFp32Weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  DepthwiseConvolutionParams params;
  params.padding = {1, 1, 1, 1};
  params.kernel = {3, 3};
  params.subsampling = {1, 1};
  params.dilation = {1, 1};
  params.depth_multiplier = 1;
  params.input_channels = 2;

  // Native FP16 weights with NCHW layout.
  {
    Tensor<xnn_float16> filter({1, 3, 3, 2}, XnnExtraBytes);
    filter.fill(xnn_float16(0.5f));
    Tensor<float> bias({2}, XnnExtraBytes);
    bias(0) = 1.0f;
    bias(1) = -1.0f;

    SubgraphTester subgraph(4);
    subgraph.AddInputTensor(4, xnn_datatype_fp16, 0)
        .AddStaticTensor(filter.extents(), 1, filter.base())
        .AddStaticTensor(bias.extents(), 2, bias.base())
        .AddOutputTensor(4, xnn_datatype_fp16, 3)
        .AddDepthwiseConvolution2D(params, 0, 1, 2, 3);
    subgraph.MutableValue(0)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;
    subgraph.MutableValue(3)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;

    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_success) {
      Tensor<xnn_float16> input({1, 2, 3, 3}, XnnExtraBytes);
      input.fill(xnn_float16(1.0f));
      Tensor<xnn_float16> output({1, 2, 3, 3});
      subgraph.ReshapeExternalTensor({1, 3, 3, 2}, input.base(), 0)
          .ReshapeRuntime()
          .SetupExternalTensor(output.base(), 3)
          .SetupRuntime()
          .InvokeRuntime();
      // Center pixel sees all 9 weights (9 * 0.5) + bias.
      EXPECT_NEAR(static_cast<float>(output(0, 0, 1, 1)), 5.5f, 1e-2f);
      EXPECT_NEAR(static_cast<float>(output(0, 1, 1, 1)), 3.5f, 1e-2f);
    } else {
      EXPECT_EQ(status, xnn_status_unsupported_hardware);
    }
  }

  // FP32 weights + FP16 output with NCHW layout.
  {
    Tensor<float> filter({1, 3, 3, 2}, XnnExtraBytes);
    filter.fill(0.5f);
    Tensor<float> bias({2}, XnnExtraBytes);
    bias(0) = 1.0f;
    bias(1) = -1.0f;

    SubgraphTester subgraph(4);
    subgraph.AddInputTensor(4, xnn_datatype_fp16, 0)
        .AddStaticTensor(filter.extents(), 1, filter.base())
        .AddStaticTensor(bias.extents(), 2, bias.base())
        .AddOutputTensor(4, xnn_datatype_fp16, 3)
        .AddDepthwiseConvolution2D(params, 0, 1, 2, 3);
    subgraph.MutableValue(0)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;
    subgraph.MutableValue(3)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;

    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_success) {
      Tensor<xnn_float16> input({1, 2, 3, 3}, XnnExtraBytes);
      input.fill(xnn_float16(1.0f));
      Tensor<xnn_float16> output({1, 2, 3, 3});
      subgraph.ReshapeExternalTensor({1, 3, 3, 2}, input.base(), 0)
          .ReshapeRuntime()
          .SetupExternalTensor(output.base(), 3)
          .SetupRuntime()
          .InvokeRuntime();
      EXPECT_NEAR(static_cast<float>(output(0, 0, 1, 1)), 5.5f, 1e-2f);
      EXPECT_NEAR(static_cast<float>(output(0, 1, 1, 1)), 3.5f, 1e-2f);
    } else {
      EXPECT_EQ(status, xnn_status_unsupported_hardware);
    }
  }
}

TEST(DepthwiseConvolution2DF16, WeightsUsedByAnotherNodeWithForceFp16) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  DepthwiseConvolutionParams params;
  params.padding = {0, 0, 0, 0};
  params.kernel = {3, 3};
  params.subsampling = {1, 1};
  params.dilation = {1, 1};
  params.depth_multiplier = 1;
  params.input_channels = 2;

  Tensor<float> filter({1, 3, 3, 2}, XnnExtraBytes);
  filter.fill(1.0f);
  Tensor<float> bias({2}, XnnExtraBytes);
  bias.fill(0.5f);

  SubgraphTester subgraph(6);
  subgraph.AddInputTensorF32({1, 3, 3, 2}, 0)
      .AddStaticTensor(filter.extents(), 1, filter.base())
      .AddStaticTensor(bias.extents(), 2, bias.base())
      .AddOutputTensorF32({1, 1, 1, 2}, 3)
      .AddInputTensorF32({1, 3, 3, 2}, 4)
      .AddOutputTensorF32({1, 3, 3, 2}, 5)
      .AddDepthwiseConvolution2D(params, 0, 1, 2, 3)
      .AddSubtract(1, 4, 5);

  xnn_status status = subgraph.CreateRuntime(nullptr, nullptr, nullptr,
                                             XNN_FLAG_FORCE_FP16_INFERENCE);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(status, xnn_status_success);

  Tensor<float> input({1, 3, 3, 2}, XnnExtraBytes);
  input.fill(2.0f);
  Tensor<float> sub_input({1, 3, 3, 2}, XnnExtraBytes);
  sub_input.fill(0.25f);
  Tensor<float> conv_output({1, 1, 1, 2});
  Tensor<float> sub_output({1, 3, 3, 2});
  subgraph.ReshapeExternalTensor({1, 3, 3, 2}, input.base(), 0)
      .ReshapeExternalTensor({1, 3, 3, 2}, sub_input.base(), 4)
      .ReshapeRuntime()
      .SetupExternalTensor(conv_output.base(), 3)
      .SetupExternalTensor(sub_output.base(), 5)
      .SetupRuntime()
      .InvokeRuntime();

  // Sum of 3*3 * (2.0 * 1.0) + 0.5 = 18.5.
  EXPECT_NEAR(conv_output(0, 0, 0, 0), 18.5f, 0.2f);
  EXPECT_NEAR(conv_output(0, 0, 0, 1), 18.5f, 0.2f);
  EXPECT_NEAR(sub_output(0, 0, 0, 0), 0.75f, 1e-2f);
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
