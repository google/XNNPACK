// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <utility>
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
#include "include/experimental.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/operator-type.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/subgraph.h"
#endif  // XNNPACK_USE_YNNPACK

namespace xnnpack {

template <typename Data, typename Filter, typename Bias, typename Scale>
Tensor<float> ReferenceImpl(Tensor<Data> input, Tensor<Filter> filter,
                            Tensor<Bias> bias,
                            const xnn_quantization_params& input_quantization,
                            int filter_zero_point, Tensor<float> filter_scale,
                            int bias_zero_point, Tensor<Scale> bias_scale,
                            size_t groups, size_t group_input_channels,
                            size_t group_output_channels,
                            const StencilParams& kh, const StencilParams& kw) {
  Tensor<float> output({input.extent(0), kh.output_extent(input.extent(1)),
                        kw.output_extent(input.extent(2)),
                        groups * group_output_channels});

  // Pad the input
  size_t h_padding_max =
      std::max(kh.padding_max, kh.dilated_kernel_extent() - 1 - kh.padding_min);
  size_t w_padding_max =
      std::max(kw.padding_max, kw.dilated_kernel_extent() - 1 - kw.padding_min);
  Tensor<Data> padded = input.pad(input_quantization.zero_point,
                                  {0, kh.padding_min, kw.padding_min, 0},
                                  {0, h_padding_max, w_padding_max, 0});

  padded = padded.split(3, {groups, group_input_channels});
  output = output.split(3, {groups, group_output_channels});
  if (!bias.empty()) {
    bias = bias.split(0, {groups, group_output_channels});
  }
  if (!bias_scale.empty()) {
    bias_scale = bias_scale.split(0, {groups, group_output_channels});
  }
  filter = filter.split(0, {groups, group_output_channels});
  if (!filter_scale.empty()) {
    filter_scale = filter_scale.split(0, {groups, group_output_channels});
  }

  padded = make_stencil_dim(padded, 2, kw);
  padded = make_stencil_dim(padded, 1, kh);
  for (size_t n = 0; n < output.extent(0); ++n) {
    for (size_t y = 0; y < output.extent(1); ++y) {
      for (size_t x = 0; x < output.extent(2); ++x) {
        for (size_t g = 0; g < groups; ++g) {
          for (size_t oc = 0; oc < group_output_channels; ++oc) {
            xnn_quantization_params filter_quantization = {filter_zero_point,
                                                           filter_scale(g, oc)};
            double output_nyxc =
                bias.empty() ? 0.0f
                             : dequantize(bias(g, oc),
                                          {bias_zero_point, bias_scale(g, oc)});
            for (size_t dy = 0; dy < kh.size; ++dy) {
              for (size_t dx = 0; dx < kw.size; ++dx) {
                for (size_t ic = 0; ic < group_input_channels; ++ic) {
                  float padded_nyxc = dequantize(padded(n, y, dy, x, dx, g, ic),
                                                 input_quantization);
                  float filter_yxc = dequantize(filter(g, oc, dy, dx, ic),
                                                filter_quantization);
                  output_nyxc += padded_nyxc * filter_yxc;
                }
              }
            }
            output(n, y, x, g, oc) = output_nyxc;
          }
        }
      }
    }
  }

  return output.fuse({3, 4});
}

ConvolutionParams StencilToConvolutionParams(const StencilParams& kh,
                                             const StencilParams& kw) {
  ConvolutionParams params;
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

template <typename Data, typename Filter, typename Bias, typename Scale = float>
void TestImpl(xnn_datatype convert_to = xnn_datatype_invalid) {
  const bool channelwise_quantization =
      xnn_datatype_is_channelwise_quantized(xnn_datatype_of<Filter>());
  ReplicableRandomDevice rng;
  std::bernoulli_distribution bool_dist(0.5);

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  auto data_gen = MakeDatatypeGenerator(Data());

  for (auto _ : FuzzTest(std::chrono::milliseconds(1000))) {
    // Generate some random kernel and shape parameters.
    StencilParams kw = random_stencil_params(rng);
    StencilParams kh = random_stencil_params(rng);

    const bool same_padding = bool_dist(rng);

    uint32_t flags = 0;
    if (same_padding) {
      flags |= XNN_FLAG_TENSORFLOW_SAME_PADDING;
      kw.padding_min = kw.padding_max = 0;
      kh.padding_min = kh.padding_max = 0;
    }

    ConvolutionParams params = StencilToConvolutionParams(kh, kw);
    std::uniform_int_distribution<> groups_dist{1, 3};
    params.groups = groups_dist(rng);
    // To get coverage of large dimensions without making the test too slow,
    // make one big channel dimension and one small one.
    std::uniform_int_distribution<> big_channels_dist{1, 100};
    std::uniform_int_distribution<> small_channels_dist{1, 10};
    params.group_input_channels = big_channels_dist(rng);
    params.group_output_channels = small_channels_dist(rng);
    if (bool_dist(rng)) {
      std::swap(params.group_input_channels, params.group_output_channels);
    }

    // Make a random filter.
    std::vector<size_t> filter_shape = {
        params.groups * params.group_output_channels,
        params.kernel.height,
        params.kernel.width,
        params.group_input_channels,
    };
    DatatypeGenerator<Filter> filter_gen =
        MakeDatatypeGenerator(Filter(), /*symmetric_range=*/true);
    Tensor<Filter> filter(filter_shape, XnnExtraBytes);
    filter.generate([&]() { return filter_gen(rng); });
    const size_t reduction_size =
        filter.extent(1) * filter.extent(2) * filter.extent(3);

    // (Maybe) make a random bias.
    Tensor<Bias> bias;
    if (bool_dist(rng)) {
      std::vector<size_t> bias_shape = {params.groups *
                                        params.group_output_channels};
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
        {channelwise_quantization ? filter.extent(0) : 1});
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
        CalculateGEMMQuantizationParams<Data, Filter, Data>(
            reduction_size, input_quantization, filter_quantization,
            bias_quantization);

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
    uint32_t conv_input_id = input_id;

    if (convert_to != xnn_datatype_invalid) {
      subgraph.AddInternalDynamicallyQuantizedTensor(
          4, convert_to, /*num_nonbatch_dims=*/3, &conv_input_id);
      subgraph.AddConvert(input_id, conv_input_id);
    }

    if (channelwise_quantization) {
      subgraph.AddStaticTensorQS8(
          filter.extents(), /*channel_dim=*/0, TensorType::kDense,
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
        .AddConvolution2D(params, conv_input_id, filter_id, bias_id, output_id,
                          flags);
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
          params.groups * params.group_input_channels,
      };
      output_shape[3] = params.groups * params.group_output_channels;

      if (same_padding) {
        kh.compute_tf_same_padding(input_shape[1]);
        kw.compute_tf_same_padding(input_shape[2]);
      }

      Tensor<Data> input(input_shape, XnnExtraBytes);
      input.generate([&]() { return data_gen(rng); });
      if (convert_to != xnn_datatype_invalid) {
        assert(convert_to == xnn_datatype_qdint8);
        // If we are dynamically quantizing, preprocess the data to have zero
        // error when it will be quantized, which makes testing the behavior
        // much easier.
        std::vector<size_t> input_batches = input.extents();
        // YNNPACK doesn't have this rewrite.
        #ifndef XNNPACK_USE_YNNPACK
        if (kw.size == 1 && kh.size == 1 && kw.stride == 1 && kh.stride == 1 &&
            kw.padding() == 0 && kh.padding() == 0 && params.groups == 1 &&
            params.group_input_channels + params.group_output_channels > 2) {
          // 1x1 conv gets rewritten to fully connected, which
          // dynamically quantizes at a finer granularity.
          input_batches.resize(3);
        } else
        #endif
        {
          input_batches.resize(1);
        }
        for (const auto& i : EnumerateIndices(input_batches)) {
          FakeDynamicQuantize(input.slice_leading(i), convert_to);
        }
      }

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
          bias_scale, params.groups, params.group_input_channels,
          params.group_output_channels, kh, kw);
      for (float& i : expected) {
        i = std::max(i, params.output_min);
        i = std::min(i, params.output_max);
      }

      ASSERT_EQ(expected.extents(), output.extents());
      for (const auto& i : EnumerateIndices(output.extents())) {
        if (xnn_datatype_is_quantized(xnn_datatype_of<Data>())) {
          ASSERT_NEAR(output(i),
                      quantize<Data>(expected(i), output_quantization), 1)
              << "input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", filter_shape=" << index_to_string(filter_shape)
              << ", kh=" << kh << ", kw=" << kw;
        } else {
          const float max_a = MaxDatatype(Data()) * input_quantization.scale;
          const float max_b = MaxDatatype(Filter()) * filter_quantization.scale;
          const float tolerance = xnnpack::epsilon(xnn_datatype_of<Data>()) *
                                  reduction_size * max_a * max_b * 4.0f;
          ASSERT_NEAR(static_cast<float>(output(i)), expected(i), tolerance)
              << "input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", filter_shape=" << index_to_string(filter_shape)
              << ", kh=" << kh << ", kw=" << kw
              << ", bias_empty=" << bias.empty();
        }
      }
    }
  }
}

using quint8 = quantized<uint8_t>;
using qint8 = quantized<int8_t>;
using qcint8 = quantized<int8_t, channelwise>;
using qint32 = quantized<int32_t>;

TEST(Convolution2DQC8, test) { TestImpl<qint8, qcint8, qcint32>(); }
TEST(Convolution2DQU8, test) { TestImpl<quint8, quint8, qint32>(); }
TEST(Convolution2DQS8, test) { TestImpl<qint8, qint8, qint32>(); }
TEST(Convolution2DF16, test) {
  TestImpl<xnn_float16, xnn_float16, xnn_float16>();
}
TEST(Convolution2DF16F16F32, test) {
  TestImpl<xnn_float16, xnn_float16, float>();
}
TEST(Convolution2DF16F32, test) { TestImpl<xnn_float16, float, float>(); }
TEST(Convolution2DF32, test) { TestImpl<float, float, float>(); }
TEST(Convolution2DBF16, test) { TestImpl<xnn_bfloat16, xnn_bfloat16, float>(); }
TEST(Convolution2DBF16BF16BF16, test) {
  TestImpl<xnn_bfloat16, xnn_bfloat16, xnn_bfloat16>();
}
TEST(Convolution2DF32F16, test) { TestImpl<float, xnn_float16, xnn_float16>(); }
TEST(Convolution2DQD8F16QC8W, test) {
  TestImpl<xnn_float16, qcint8, float>(
      /*convert_to=*/xnn_datatype_qdint8);
}
TEST(Convolution2DQD8F32QC8W, test) {
  TestImpl<float, qcint8, float>(/*convert_to=*/xnn_datatype_qdint8);
}

template <typename Data, typename Filter, typename Bias>
void TestSparseNchw(uint32_t extra_runtime_flags = 0) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const std::vector<size_t> input_shape = {1, 8, 8, 3};
  const std::vector<size_t> conv1_filter_shape = {4, 3, 3, 3};
  const std::vector<size_t> conv1_bias_shape = {4};
  const std::vector<size_t> v1_shape = {1, 4, 4, 4};
  const std::vector<size_t> conv2_filter_shape = {4, 1, 1, 4};
  const std::vector<size_t> conv2_bias_shape = {4};
  const std::vector<size_t> v2_shape = {1, 4, 4, 4};
  const std::vector<size_t> output_shape = {1, 4};

  Tensor<Filter> conv1_filter(conv1_filter_shape, XnnExtraBytes);
  conv1_filter.fill(static_cast<Filter>(0.0f));
  for (size_t oc = 0; oc < 4; ++oc) {
    conv1_filter(oc, 1, 1, 0) = static_cast<Filter>(1.0f);
  }
  Tensor<Bias> conv1_bias(conv1_bias_shape, XnnExtraBytes);
  conv1_bias.fill(static_cast<Bias>(0.5f));

  // >= 2/3 zeros in 1x1 conv filter enables NCHW sparse inference rewrite.
  Tensor<Filter> conv2_filter(conv2_filter_shape, XnnExtraBytes);
  conv2_filter.fill(static_cast<Filter>(0.0f));
  for (size_t c = 0; c < 4; ++c) {
    conv2_filter(c, 0, 0, c) = static_cast<Filter>(2.0f);
  }
  Tensor<Bias> conv2_bias(conv2_bias_shape, XnnExtraBytes);
  conv2_bias.fill(static_cast<Bias>(1.25f));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_of<Data>(), input_shape.size(),
                input_shape.data(), nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_of<Data>(), output_shape.size(),
                output_shape.data(), nullptr, /*external_id=*/1,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  uint32_t conv1_filter_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_of<Filter>(), conv1_filter_shape.size(),
                conv1_filter_shape.data(), conv1_filter.base(),
                XNN_INVALID_VALUE_ID, 0, &conv1_filter_id));
  uint32_t conv1_bias_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_of<Bias>(), conv1_bias_shape.size(),
                conv1_bias_shape.data(), conv1_bias.base(),
                XNN_INVALID_VALUE_ID, 0, &conv1_bias_id));
  uint32_t v1_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_of<Data>(),
                                    v1_shape.size(), v1_shape.data(), nullptr,
                                    XNN_INVALID_VALUE_ID, 0, &v1_id));

  uint32_t conv2_filter_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_of<Filter>(), conv2_filter_shape.size(),
                conv2_filter_shape.data(), conv2_filter.base(),
                XNN_INVALID_VALUE_ID, 0, &conv2_filter_id));
  uint32_t conv2_bias_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_of<Bias>(), conv2_bias_shape.size(),
                conv2_bias_shape.data(), conv2_bias.base(),
                XNN_INVALID_VALUE_ID, 0, &conv2_bias_id));
  uint32_t v2_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_of<Data>(),
                                    v2_shape.size(), v2_shape.data(), nullptr,
                                    XNN_INVALID_VALUE_ID, 0, &v2_id));

  ASSERT_EQ(xnn_status_success,
            xnn_define_convolution_2d(
                subgraph, 1, 1, 1, 1, 3, 3, 2, 2, 1, 1, /*groups=*/1,
                /*group_input_channels=*/3, /*group_output_channels=*/4,
                -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), input_id,
                conv1_filter_id, conv1_bias_id, v1_id, /*flags=*/0));
  ASSERT_EQ(xnn_status_success,
            xnn_define_convolution_2d(
                subgraph, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, /*groups=*/1,
                /*group_input_channels=*/4, /*group_output_channels=*/4,
                -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), v1_id, conv2_filter_id,
                conv2_bias_id, v2_id, /*flags=*/0));
  const size_t reduction_axes[2] = {1, 2};
  ASSERT_EQ(xnn_status_success,
            xnn_define_static_reduce(subgraph, xnn_reduce_mean,
                                     /*num_reduction_axes=*/2, reduction_axes,
                                     v2_id, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status = xnn_create_runtime_v4(
      subgraph, nullptr, nullptr, nullptr,
      XNN_FLAG_HINT_SPARSE_INFERENCE | extra_runtime_flags, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

#ifndef XNNPACK_USE_YNNPACK
  if (xnn_is_f16_chw_compatible_config(xnn_init_hardware_config())) {
    bool saw_nchw_conv = false;
    for (size_t i = 0; i < runtime->num_ops; i++) {
      if (runtime->opdata[i].type == xnn_node_type_convolution_2d ||
          runtime->opdata[i].type == xnn_node_type_fully_connected) {
        ASSERT_NE(runtime->opdata[i].operator_objects[0], nullptr);
        EXPECT_EQ(runtime->opdata[i].operator_objects[0]->type,
                  xnn_operator_type_convolution_nchw_f16);
        saw_nchw_conv = true;
      }
    }
    EXPECT_TRUE(saw_nchw_conv);
  }
#endif  // XNNPACK_USE_YNNPACK

  Tensor<Data> input(input_shape, XnnExtraBytes);
  input.fill(static_cast<Data>(1.0f));
  Tensor<Data> output(output_shape);

  ASSERT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));
  const xnn_external_value external_values[2] = {
      {input_id, input.base()},
      {output_id, output.base()},
  };
  ASSERT_EQ(xnn_status_success,
            xnn_setup_runtime(runtime, 2, external_values));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(runtime));

  for (size_t c = 0; c < 4; ++c) {
    EXPECT_NEAR(static_cast<float>(output(0, c)), 4.25f, 1e-3f);
  }
}

TEST(Convolution2DF16F32, sparse_nchw) {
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
    const std::vector<size_t> filter_shape = {4, 1, 1, 4};
    const std::vector<size_t> bias_shape = {4};
    const std::vector<size_t> output_shape = {1, 4, 4, 4};

    Tensor<float> filter(filter_shape, XnnExtraBytes);
    filter.fill(0.0f);
    for (size_t c = 0; c < 4; ++c) {
      filter(c, 0, 0, c) = 1.0f;
    }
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
              xnn_define_convolution_2d(
                  subgraph, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, /*groups=*/1,
                  /*group_input_channels=*/4, /*group_output_channels=*/4,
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

TEST(Convolution2DF16F16F32, sparse_nchw) {
  TestSparseNchw<xnn_float16, xnn_float16, float>();
}

TEST(Convolution2DF16, sparse_nchw) {
  TestSparseNchw<xnn_float16, xnn_float16, xnn_float16>();
}

TEST(Convolution2DF32, sparse_nchw_force_fp16) {
  TestSparseNchw<float, float, float>(XNN_FLAG_FORCE_FP16_INFERENCE);
}

#ifndef XNNPACK_USE_YNNPACK
// Returns the type of the operator created for the only convolution node of a
// bf16 -> bf16 convolution runtime.
xnn_operator_type Bf16ConvolutionOperatorType(const ConvolutionParams& params) {
  const std::vector<size_t> input_shape = {
      1, 5, 7, params.groups * params.group_input_channels};
  const std::vector<size_t> output_shape = {
      1, 5 - params.kernel.height + 1, 7 - params.kernel.width + 1,
      params.groups * params.group_output_channels};
  const std::vector<size_t> filter_shape = {
      params.groups * params.group_output_channels, params.kernel.height,
      params.kernel.width, params.group_input_channels};
  Tensor<xnn_bfloat16> filter(filter_shape, XnnExtraBytes);
  filter.fill(xnn_bfloat16(0.5f));

  xnn_subgraph_t subgraph = nullptr;
  EXPECT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  EXPECT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(subgraph, xnn_datatype_bf16, input_shape.size(),
                              input_shape.data(), nullptr, 0,
                              XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));
  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  EXPECT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(subgraph, xnn_datatype_bf16, filter_shape.size(),
                              filter_shape.data(), filter.base(),
                              XNN_INVALID_VALUE_ID, 0, &filter_id));
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  EXPECT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(subgraph, xnn_datatype_bf16, output_shape.size(),
                              output_shape.data(), nullptr, 1,
                              XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));
  EXPECT_EQ(
      xnn_status_success,
      xnn_define_convolution_2d(
          subgraph, 0, 0, 0, 0, params.kernel.height, params.kernel.width, 1, 1,
          1, 1, params.groups, params.group_input_channels,
          params.group_output_channels, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), input_id, filter_id,
          XNN_INVALID_VALUE_ID, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  EXPECT_EQ(xnn_status_success,
            xnn_create_runtime_v3(subgraph, nullptr, nullptr, 0, &runtime));
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);
  xnn_operator_type type = xnn_operator_type_invalid;
  for (size_t i = 0; runtime != nullptr && i < runtime->num_ops; i++) {
    if (runtime->opdata[i].type == xnn_node_type_convolution_2d) {
      type = runtime->opdata[i].operator_objects[0]->type;
    }
  }
  return type;
}

static bool PreferNativeBf16Gemm() {
  return !(XNN_PLATFORM_IOS || XNN_PLATFORM_MAC) &&
         xnn_is_bf16_compatible_config(xnn_init_hardware_config());
}

TEST(Convolution2DBF16, depthwise_uses_bf16_f32_operator) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  ConvolutionParams params;
  params.kernel = {1, 4};
  params.groups = 48;
  params.group_input_channels = 1;
  params.group_output_channels = 1;
  EXPECT_EQ(
      Bf16ConvolutionOperatorType(params),
      PreferNativeBf16Gemm() && xnn_init_bf16_f32_dwconv_config() != nullptr
          ? xnn_operator_type_convolution_nhwc_bf16_f32
          : xnn_operator_type_convolution_nhwc_f32);
}

TEST(Convolution2DBF16, uses_bf16_f32_operator) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  ConvolutionParams params;
  params.kernel = {3, 3};
  params.groups = 1;
  params.group_input_channels = 5;
  params.group_output_channels = 17;
  EXPECT_EQ(Bf16ConvolutionOperatorType(params),
            PreferNativeBf16Gemm() && xnn_init_bf16_f32_igemm_config()->mr != 0
                ? xnn_operator_type_convolution_nhwc_bf16_f32
                : xnn_operator_type_convolution_nhwc_f32);
}
#endif  // XNNPACK_USE_YNNPACK

TEST(Convolution2D, reshape_rejects_input_channel_mismatch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  ConvolutionParams params;
  params.padding = {0, 0, 0, 0};
  params.kernel = {3, 3};  // >1 so it is not rewritten to fully-connected.
  params.subsampling = {1, 1};
  params.dilation = {1, 1};
  params.groups = 1;
  params.group_input_channels = 4;
  params.group_output_channels = 8;

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;

  Tensor<float> filter(std::vector<size_t>{8, 3, 3, 4});
  filter.fill(0.0f);
  Tensor<float> bias(std::vector<size_t>{8});
  bias.fill(0.0f);

  SubgraphTester subgraph(4);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, input_id)
      .AddStaticTensor(filter.extents(), filter_id, filter.base())
      .AddStaticTensor(bias.extents(), bias_id, bias.base())
      .AddOutputTensor(4, xnn_datatype_fp32, output_id)
      .AddConvolution2D(params, input_id, filter_id, bias_id, output_id);
  if (subgraph.CreateRuntime() == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }

  // The operator was created for groups*group_input_channels == 4 channels. An
  // external input reshaped to a single channel must be rejected: the
  // indirection buffer strides by the create-time channel count, so a smaller
  // channel dim would read past the end of the input buffer.
  std::vector<float> input(1 * 8 * 8 * 1);
  subgraph.ReshapeExternalTensor({1, 8, 8, 1}, input.data(), input_id)
      .ReshapeRuntime();
  EXPECT_EQ(subgraph.Status(), xnn_status_invalid_parameter);
}

#ifndef XNNPACK_USE_YNNPACK
TEST(Convolution2D, ReshapeOverflowInputElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(4, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  const size_t filter_dims[4] = {1, 1, 1, 1};
  const float filter_data[1] = {1.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, filter_dims, filter_data,
          /*external_id=*/1, /*flags=*/0, &filter_id));

  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  const size_t bias_dims[1] = {1};
  const float bias_data[1] = {0.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 1, bias_dims, bias_data,
          /*external_id=*/2, /*flags=*/0, &bias_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/3, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_convolution_2d(
          subgraph, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, -INFINITY, INFINITY,
          input_id, filter_id, bias_id, output_id, 0));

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

TEST(Convolution2D, ReshapeOverflowOutputSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(4, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  const size_t filter_dims[4] = {1, 1, 1, 1};
  const float filter_data[1] = {1.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, filter_dims, filter_data,
          /*external_id=*/1, /*flags=*/0, &filter_id));

  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  const size_t bias_dims[1] = {1};
  const float bias_data[1] = {0.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 1, bias_dims, bias_data,
          /*external_id=*/2, /*flags=*/0, &bias_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/3, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_convolution_2d(
          subgraph, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, -INFINITY, INFINITY,
          input_id, filter_id, bias_id, output_id, 0));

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

// Checks the status returned by `xnn_define_convolution_2d` for a 3x3
// convolution with 4 input channels and 8 output channels.
class Convolution2DDefine : public ::testing::Test {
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
    return xnn_define_convolution_2d(
        tester_.Subgraph(), /*input_padding_top=*/0, /*input_padding_right=*/0,
        /*input_padding_bottom=*/0, /*input_padding_left=*/0,
        /*kernel_height=*/3, /*kernel_width=*/3, /*subsampling_height=*/1,
        /*subsampling_width=*/1, /*dilation_height=*/1, /*dilation_width=*/1,
        /*groups=*/1, /*group_input_channels=*/4, /*group_output_channels=*/8,
        -INFINITY, INFINITY, input_id, filter_id, bias_id, output_id,
        /*flags=*/0);
  }

  const std::vector<size_t> input_dims_ = {1, 5, 5, 4};
  const std::vector<size_t> filter_dims_ = {8, 3, 3, 4};
  const std::vector<size_t> bias_dims_ = {8};
  const std::vector<size_t> output_dims_ = {1, 3, 3, 8};

 private:
  SubgraphTester tester_{/*external_value_ids=*/0};
  std::vector<float> data_ = std::vector<float>(8 * 3 * 3 * 4, 0.0f);
  std::vector<float> scales_ = std::vector<float>(8, 1.0f);
};

TEST_F(Convolution2DDefine, UnsupportedInputDatatype) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_int32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedFilterDatatype) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_int32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedBiasDatatype) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_int32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedOutputDatatype) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_int32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedQint8FilterZeroPoint) {
  EXPECT_EQ(Define(QuantizedTensor(xnn_datatype_qint8, 0, input_dims_),
                   QuantizedTensor(xnn_datatype_qint8, /*zero_point=*/1,
                                   filter_dims_, /*is_static=*/true),
                   XNN_INVALID_VALUE_ID,
                   QuantizedTensor(xnn_datatype_qint8, 0, output_dims_)),
            xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedDynamicFilter) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedDynamicBias) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedDatatypeCombinationWithBias) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, filter_dims_, /*is_static=*/true),
             QuantizedTensor(xnn_datatype_qint32, 0, bias_dims_,
                             /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedDatatypeCombinationWithoutBias) {
  EXPECT_EQ(Define(DenseTensor(xnn_datatype_fp32, input_dims_),
                   QuantizedTensor(xnn_datatype_qint8, 0, filter_dims_,
                                   /*is_static=*/true),
                   XNN_INVALID_VALUE_ID,
                   DenseTensor(xnn_datatype_fp32, output_dims_)),
            xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedFilterChannelDimension) {
  EXPECT_EQ(Define(QuantizedTensor(xnn_datatype_qint8, 0, input_dims_),
                   ChannelwiseTensor(xnn_datatype_qcint8, filter_dims_,
                                     /*channel_dim=*/3),
                   XNN_INVALID_VALUE_ID,
                   QuantizedTensor(xnn_datatype_qint8, 0, output_dims_)),
            xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, UnsupportedFilterChannelwiseZeroPoint) {
  const std::vector<float> zero_points(8, 1.0f);
  EXPECT_EQ(Define(QuantizedTensor(xnn_datatype_qint8, 0, input_dims_),
                   ChannelwiseTensor(xnn_datatype_qcint8, filter_dims_,
                                     /*channel_dim=*/0, zero_points.data()),
                   XNN_INVALID_VALUE_ID,
                   QuantizedTensor(xnn_datatype_qint8, 0, output_dims_)),
            xnn_status_unsupported_parameter);
}

TEST_F(Convolution2DDefine, InvalidFilterShape) {
  EXPECT_EQ(
      Define(DenseTensor(xnn_datatype_fp32, input_dims_),
             DenseTensor(xnn_datatype_fp32, {4, 3, 3, 4}, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, bias_dims_, /*is_static=*/true),
             DenseTensor(xnn_datatype_fp32, output_dims_)),
      xnn_status_invalid_parameter);
}

TEST_F(Convolution2DDefine, ValidQC8) {
  EXPECT_EQ(Define(QuantizedTensor(xnn_datatype_qint8, 0, input_dims_),
                   ChannelwiseTensor(xnn_datatype_qcint8, filter_dims_,
                                     /*channel_dim=*/0),
                   XNN_INVALID_VALUE_ID,
                   QuantizedTensor(xnn_datatype_qint8, 0, output_dims_)),
            xnn_status_success);
}

TEST(Convolution2DF16, NchwNativeWeightsAndFp32Weights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  // Part A: 1x1 sparse conv with native FP16 weights and FP16 output.
  {
    ConvolutionParams params;
    params.padding = {0, 0, 0, 0};
    params.kernel = {1, 1};
    params.subsampling = {1, 1};
    params.dilation = {1, 1};
    params.groups = 1;
    params.group_input_channels = 8;
    params.group_output_channels = 4;

    Tensor<xnn_float16> filter({4, 1, 1, 8}, XnnExtraBytes);
    filter.fill(xnn_float16(0.0f));
    filter(0, 0, 0, 0) = xnn_float16(1.5f);
    filter(1, 0, 0, 3) = xnn_float16(-2.0f);
    filter(2, 0, 0, 5) = xnn_float16(0.5f);
    filter(3, 0, 0, 7) = xnn_float16(3.0f);

    Tensor<xnn_float16> bias({4}, XnnExtraBytes);
    bias.fill(xnn_float16(0.25f));

    SubgraphTester subgraph(4);
    subgraph.AddInputTensor(4, xnn_datatype_fp16, 0)
        .AddStaticTensor(filter.extents(), 1, filter.base())
        .AddStaticTensor(bias.extents(), 2, bias.base())
        .AddOutputTensor(4, xnn_datatype_fp16, 3)
        .AddConvolution2D(params, 0, 1, 2, 3);
    // Mark tensors NCHW directly via a 3x3->1x1 pattern or RewriteForNchw.
    subgraph.MutableValue(0)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;
    subgraph.MutableValue(3)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;

    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_success) {
      std::vector<size_t> input_shape = {1, 2, 2, 8};
      Tensor<xnn_float16> input(input_shape, XnnExtraBytes);
      input.fill(xnn_float16(1.0f));
      Tensor<xnn_float16> output({1, 4, 2, 2});
      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime()
          .SetupExternalTensor(output.base(), 3)
          .SetupRuntime()
          .InvokeRuntime();
      EXPECT_NEAR(static_cast<float>(output(0, 0, 0, 0)), 1.75f, 1e-2f);
      EXPECT_NEAR(static_cast<float>(output(0, 1, 0, 0)), -1.75f, 1e-2f);
      EXPECT_NEAR(static_cast<float>(output(0, 2, 0, 0)), 0.75f, 1e-2f);
      EXPECT_NEAR(static_cast<float>(output(0, 3, 0, 0)), 3.25f, 1e-2f);
    } else {
      EXPECT_EQ(status, xnn_status_unsupported_hardware);
    }
  }

  // Part B: 3x3 stride-2 NCHW conv with native FP16 weights must not set
  // XNN_FLAG_FP32_STATIC_WEIGHTS (verified via fingerprint ID when FP16
  // execution is supported on the host CPU).
  {
    xnn_clear_fingerprints();
    ConvolutionParams params;
    params.padding = {1, 1, 1, 1};
    params.kernel = {3, 3};
    params.subsampling = {2, 2};
    params.dilation = {1, 1};
    params.groups = 1;
    params.group_input_channels = 3;
    params.group_output_channels = 2;

    Tensor<xnn_float16> filter({2, 3, 3, 3}, XnnExtraBytes);
    filter.fill(xnn_float16(0.5f));
    Tensor<xnn_float16> bias({2}, XnnExtraBytes);
    bias.fill(xnn_float16(0.0f));

    SubgraphTester subgraph(4);
    subgraph.AddInputTensor(4, xnn_datatype_fp16, 0)
        .AddStaticTensor(filter.extents(), 1, filter.base())
        .AddStaticTensor(bias.extents(), 2, bias.base())
        .AddOutputTensor(4, xnn_datatype_fp16, 3)
        .AddConvolution2D(params, 0, 1, 2, 3);
    subgraph.MutableValue(3)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;

    subgraph.CreateRuntime();
    if (xnn_is_f16_compatible_config(xnn_init_hardware_config())) {
      EXPECT_NE(
          xnn_get_fingerprint(
              xnn_fingerprint_id_convolution2d_nchw_f16_f16_f16_conv2d_hwc2chw),
          nullptr);
    }
    EXPECT_EQ(
        xnn_get_fingerprint(
            xnn_fingerprint_id_convolution2d_nchw_f16_f16_f16_conv2d_hwc2chw_fp32_static_weights),
        nullptr);
    xnn_clear_fingerprints();
  }

  // Part C: 3x3 stride-2 -> 1x1 sparse conv -> GlobalAveragePooling2D with
  // FP32 weights and FP16 + sparse inference must rewrite to NCHW and dispatch
  // to nchw_f16 on CHW-compatible FP16 hardware.
  {
    ConvolutionParams conv3x3;
    conv3x3.padding = {1, 1, 1, 1};
    conv3x3.kernel = {3, 3};
    conv3x3.subsampling = {2, 2};
    conv3x3.dilation = {1, 1};
    conv3x3.groups = 1;
    conv3x3.group_input_channels = 3;
    conv3x3.group_output_channels = 8;

    ConvolutionParams conv1x1;
    conv1x1.padding = {0, 0, 0, 0};
    conv1x1.kernel = {1, 1};
    conv1x1.subsampling = {1, 1};
    conv1x1.dilation = {1, 1};
    conv1x1.groups = 1;
    conv1x1.group_input_channels = 8;
    conv1x1.group_output_channels = 4;

    Tensor<float> filter1({8, 3, 3, 3}, XnnExtraBytes);
    filter1.fill(0.5f);
    Tensor<float> bias1({8}, XnnExtraBytes);
    bias1.fill(0.0f);
    Tensor<float> filter2({4, 1, 1, 8}, XnnExtraBytes);
    filter2.fill(0.0f);
    filter2(0, 0, 0, 0) = 1.0f;
    Tensor<float> bias2({4}, XnnExtraBytes);
    bias2.fill(0.25f);

    SubgraphTester subgraph(8);
    subgraph.AddInputTensorF32({1, 8, 8, 3}, 0)
        .AddStaticTensor(filter1.extents(), 1, filter1.base())
        .AddStaticTensor(bias1.extents(), 2, bias1.base())
        .AddDynamicTensorF32({1, 4, 4, 8}, 3)
        .AddStaticTensor(filter2.extents(), 4, filter2.base())
        .AddStaticTensor(bias2.extents(), 5, bias2.base())
        .AddDynamicTensorF32({1, 4, 4, 4}, 6)
        .AddOutputTensorF32({1, 4}, 7)
        .AddConvolution2D(conv3x3, 0, 1, 2, 3)
        .AddConvolution2D(conv1x1, 3, 4, 5, 6)
        .AddGlobalAveragePooling(6, 7);

    xnn_runtime_t runtime = nullptr;
    const xnn_status status = xnn_create_runtime_v4(
        subgraph.Subgraph(), nullptr, nullptr, nullptr,
        XNN_FLAG_FORCE_FP16_INFERENCE | XNN_FLAG_HINT_SPARSE_INFERENCE,
        &runtime);
    if (status == xnn_status_success) {
      std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
          runtime, xnn_delete_runtime);
      const struct xnn_hardware_config* hw = xnn_init_hardware_config();
      if (xnn_is_chw_compatible_config(hw) &&
          xnn_is_f16_chw_compatible_config(hw)) {
        bool found_nchw = false;
        for (size_t i = 0; i < runtime->num_ops; ++i) {
          if (runtime->opdata[i].type == xnn_node_type_convolution_2d ||
              runtime->opdata[i].type == xnn_node_type_fully_connected) {
            EXPECT_EQ(runtime->opdata[i].operator_objects[0]->type,
                      xnn_operator_type_convolution_nchw_f16);
            found_nchw = true;
          }
        }
        EXPECT_TRUE(found_nchw);
      }
    } else {
      EXPECT_EQ(status, xnn_status_unsupported_hardware);
    }
  }

  // Part D: NCHW 1x1 conv with native FP16 weights and FP32 biases.
  {
    ConvolutionParams params;
    params.padding = {0, 0, 0, 0};
    params.kernel = {1, 1};
    params.subsampling = {1, 1};
    params.dilation = {1, 1};
    params.groups = 1;
    params.group_input_channels = 8;
    params.group_output_channels = 4;

    Tensor<xnn_float16> filter({4, 1, 1, 8}, XnnExtraBytes);
    filter.fill(xnn_float16(0.0f));
    filter(0, 0, 0, 0) = xnn_float16(2.0f);
    Tensor<float> bias({4}, XnnExtraBytes);
    bias(0) = 1.5f;
    bias(1) = -0.5f;
    bias(2) = 0.25f;
    bias(3) = 3.0f;

    SubgraphTester subgraph(4);
    subgraph.AddInputTensor(4, xnn_datatype_fp16, 0)
        .AddStaticTensor(filter.extents(), 1, filter.base())
        .AddStaticTensor(bias.extents(), 2, bias.base())
        .AddOutputTensor(4, xnn_datatype_fp16, 3)
        .AddConvolution2D(params, 0, 1, 2, 3);
    subgraph.MutableValue(0)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;
    subgraph.MutableValue(3)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;

    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_success) {
      std::vector<size_t> input_shape = {1, 2, 2, 8};
      Tensor<xnn_float16> input(input_shape, XnnExtraBytes);
      input.fill(xnn_float16(1.0f));
      Tensor<xnn_float16> output({1, 4, 2, 2});
      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime()
          .SetupExternalTensor(output.base(), 3)
          .SetupRuntime()
          .InvokeRuntime();
      EXPECT_NEAR(static_cast<float>(output(0, 0, 0, 0)), 3.5f, 1e-2f);
      EXPECT_NEAR(static_cast<float>(output(0, 1, 0, 0)), -0.5f, 1e-2f);
      EXPECT_NEAR(static_cast<float>(output(0, 2, 0, 0)), 0.25f, 1e-2f);
      EXPECT_NEAR(static_cast<float>(output(0, 3, 0, 0)), 3.0f, 1e-2f);
    } else {
      EXPECT_EQ(status, xnn_status_unsupported_hardware);
    }
  }
}

TEST(Convolution2DF16, WeightsUsedByAnotherNodeWithForceFp16) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  ConvolutionParams params;
  params.padding = {0, 0, 0, 0};
  params.kernel = {3, 3};
  params.subsampling = {1, 1};
  params.dilation = {1, 1};
  params.groups = 1;
  params.group_input_channels = 2;
  params.group_output_channels = 2;

  Tensor<float> filter({2, 3, 3, 2}, XnnExtraBytes);
  filter.fill(1.0f);
  Tensor<float> bias({2}, XnnExtraBytes);
  bias.fill(0.5f);

  SubgraphTester subgraph(6);
  subgraph.AddInputTensorF32({1, 3, 3, 2}, 0)
      .AddStaticTensor(filter.extents(), 1, filter.base())
      .AddStaticTensor(bias.extents(), 2, bias.base())
      .AddOutputTensorF32({1, 1, 1, 2}, 3)
      .AddInputTensorF32({2, 3, 3, 2}, 4)
      .AddOutputTensorF32({2, 3, 3, 2}, 5)
      .AddConvolution2D(params, 0, 1, 2, 3)
      .AddSubtract(1, 4, 5);

  xnn_status status = subgraph.CreateRuntime(nullptr, nullptr, nullptr,
                                             XNN_FLAG_FORCE_FP16_INFERENCE);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(status, xnn_status_success);

  Tensor<float> input({1, 3, 3, 2}, XnnExtraBytes);
  input.fill(2.0f);
  Tensor<float> sub_input({2, 3, 3, 2}, XnnExtraBytes);
  sub_input.fill(0.25f);
  Tensor<float> conv_output({1, 1, 1, 2});
  Tensor<float> sub_output({2, 3, 3, 2});
  subgraph.ReshapeExternalTensor({1, 3, 3, 2}, input.base(), 0)
      .ReshapeExternalTensor({2, 3, 3, 2}, sub_input.base(), 4)
      .ReshapeRuntime()
      .SetupExternalTensor(conv_output.base(), 3)
      .SetupExternalTensor(sub_output.base(), 5)
      .SetupRuntime()
      .InvokeRuntime();

  // Sum of 3*3*2 * (2.0 * 1.0) + 0.5 = 36.5.
  EXPECT_NEAR(conv_output(0, 0, 0, 0), 36.5f, 0.2f);
  EXPECT_NEAR(conv_output(0, 0, 0, 1), 36.5f, 0.2f);
  EXPECT_NEAR(sub_output(0, 0, 0, 0), 0.75f, 1e-2f);
}

TEST(Convolution2DF16, Fp32WeightsWithPackedFp16BiasRejected) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == nullptr ||
      !xnn_is_f16_compatible_config(hardware_config)) {
    GTEST_SKIP();
  }

  ConvolutionParams params;
  params.padding = {0, 0, 0, 0};
  params.kernel = {3, 3};
  params.subsampling = {1, 1};
  params.dilation = {1, 1};
  params.groups = 1;
  params.group_input_channels = 2;
  params.group_output_channels = 2;

  Tensor<float> filter({2, 3, 3, 2}, XnnExtraBytes);
  filter.fill(1.0f);
  Tensor<float> bias({2}, XnnExtraBytes);
  bias.fill(0.5f);

  SubgraphTester subgraph(4);
  subgraph.AddInputTensor(4, xnn_datatype_fp16, 0)
      .AddStaticTensor(filter.extents(), 1, filter.base())
      .AddStaticTensor(bias.extents(), 2, bias.base(),
                       XNN_VALUE_FLAG_PACK_TO_FP16)
      .AddOutputTensor(4, xnn_datatype_fp16, 3)
      .AddConvolution2D(params, 0, 1, 2, 3);

  EXPECT_EQ(subgraph.CreateRuntime(nullptr, nullptr, nullptr, /*flags=*/0),
            xnn_status_unsupported_parameter);
}

TEST(CONVOLUTION_2D, group_channel_product_overflow_is_reported) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(3, 0, &subgraph), xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  const size_t input_dims[4] = {1, 2, 2, 1};
  const size_t filter_dims[4] = {1, 1, 1, 1};
  const size_t output_dims[4] = {1, 2, 2, 1};
  const float filter_data[1] = {0.0f};

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
                /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);
  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, 4, filter_dims, filter_data,
                /*external_id=*/1, /*flags=*/0, &filter_id),
            xnn_status_success);
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
                /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                &output_id),
            xnn_status_success);

  // (SIZE_MAX / 2 + 1) * 2 == SIZE_MAX + 2, which is 1 modulo 2^64, so it
  // matches the filter's single output channel when it wraps.
  const size_t overflowing_group_output_channels = (SIZE_MAX / 2) + 1;
  EXPECT_EQ(xnn_status_out_of_memory,
            xnn_define_convolution_2d(
                subgraph, /*padding_top=*/0, /*padding_right=*/0,
                /*padding_bottom=*/0, /*padding_left=*/0, /*kernel_height=*/1,
                /*kernel_width=*/1, /*subsampling_height=*/1,
                /*subsampling_width=*/1, /*dilation_height=*/1,
                /*dilation_width=*/1, /*groups=*/2, /*group_input_channels=*/1,
                overflowing_group_output_channels, -INFINITY, INFINITY,
                input_id, filter_id, XNN_INVALID_VALUE_ID, output_id, 0));
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
