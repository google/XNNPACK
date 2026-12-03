// Copyright 2022 Google LLC
//
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/subgraph.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/quantization-helpers.h"
#include "test/subgraph/runtime-flags.h"
#include "test/subgraph/subgraph-tester.h"

#ifndef XNNPACK_USE_YNNPACK
#include "src/xnnpack/config.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/operator.h"
#endif  // XNNPACK_USE_YNNPACK

namespace xnnpack {

// Compute output(oc) = bias(oc) + sum(input'(ic) * filter'(oc, ic)), where the
// input, filter, and bias are potentially quantized.
template <typename Input, typename Filter, typename Bias, typename Scale>
void MatrixVectorMultiply(const Input* input, const Tensor<Filter>& filter,
                          Tensor<Bias> bias,
                          const xnn_quantization_params& input_quantization,
                          const float* channelwise_filter_zero_point,
                          int filter_zero_point, Tensor<Scale> filter_scale,
                          size_t filter_ic_block_size, int bias_zero_point,
                          Tensor<Scale> bias_scale, float* output) {
  for (size_t oc = 0; oc < filter.extent(0); ++oc) {
    double output_ic =
        bias.empty() ? 0.0f
                     : dequantize(bias(oc), {bias_zero_point, bias_scale(oc)});
    for (size_t ic = 0; ic < filter.extent(1); ++ic) {
      xnn_quantization_params filter_quantization = {
          filter_zero_point, filter_scale(oc, ic / filter_ic_block_size)};
      float input_ic = dequantize(input[ic], input_quantization);
      float filter_ic = dequantize(filter(oc, ic), filter_quantization);
      output_ic += input_ic * filter_ic;
    }
    output[oc] = output_ic;
  }
}

// It's hard to fit 4 bit types into the above template. We could do it if
// Tensor<T> used strides with a unit of bits instead of bytes...
// As a workaround, this template is equivalent to the above, except it reads
// two values at a time from the filter.
template <typename Input, typename Filter, typename Bias, typename Scale>
void MatrixVectorMultiplyInt4(const Input* input, const Tensor<Filter>& filter,
                              Tensor<Bias> bias,
                              const xnn_quantization_params& input_quantization,
                              int filter_zero_point, Tensor<Scale> filter_scale,
                              size_t filter_ic_block_size, int bias_zero_point,
                              Tensor<Scale> bias_scale, float* output) {
  for (size_t oc = 0; oc < filter.extent(0); ++oc) {
    double output_ic =
        bias.empty() ? 0.0f
                     : dequantize(bias(oc), {bias_zero_point, bias_scale(oc)});
    for (size_t ic = 0; ic < filter.extent(1); ++ic) {
      for (size_t p = 0; p < 2; ++p) {
        xnn_quantization_params filter_quantization = {
            filter_zero_point,
            filter_scale(oc, (ic * 2 + p) / filter_ic_block_size)};
        float input_ic = dequantize(input[ic * 2 + p], input_quantization);
        float filter_ic = dequantize(filter(oc, ic)[p], filter_quantization);
        output_ic += input_ic * filter_ic;
      }
    }
    output[oc] = output_ic;
  }
}

template <typename Input, typename Filter, typename Bias, typename Scale>
void MatrixVectorMultiplyInt2(const Input* input, const Tensor<Filter>& filter,
                              Tensor<Bias> bias,
                              const xnn_quantization_params& input_quantization,
                              const float* filter_zero_point,
                              Tensor<Scale> filter_scale,
                              size_t filter_ic_block_size, int bias_zero_point,
                              Tensor<Scale> bias_scale, float* output) {
  for (size_t oc = 0; oc < filter.extent(0); ++oc) {
    double output_ic =
        bias.empty() ? 0.0f
                     : dequantize(bias(oc), {bias_zero_point, bias_scale(oc)});
    for (size_t ic = 0; ic < filter.extent(1); ++ic) {
      for (size_t p = 0; p < 4; ++p) {
        float input_ic = dequantize(input[ic * 4 + p], input_quantization);
        float filter_ic = dequantize(
            filter(oc, ic)[p],
            filter_scale(oc, (ic * 4 + p) / filter_ic_block_size),
            filter_zero_point == nullptr ? 0 : filter_zero_point[oc]);
        output_ic += input_ic * filter_ic;
      }
    }
    output[oc] = output_ic;
  }
}

template <typename Input, typename Bias, typename Scale>
void MatrixVectorMultiply(const Input* input, const Tensor<qcint2>& filter,
                          Tensor<Bias> bias,
                          const xnn_quantization_params& input_quantization,
                          const float* channelwise_filter_zero_point,
                          int filter_zero_point, Tensor<Scale> filter_scale,
                          size_t filter_ic_block_size, int bias_zero_point,
                          Tensor<Scale> bias_scale, float* output) {
  return MatrixVectorMultiplyInt2(
      input, filter, bias, input_quantization, channelwise_filter_zero_point,
      filter_scale, filter_ic_block_size, bias_zero_point, bias_scale, output);
}

template <typename Input, typename Bias, typename Scale>
void MatrixVectorMultiply(const Input* input, const Tensor<qcint4>& filter,
                          Tensor<Bias> bias,
                          const xnn_quantization_params& input_quantization,
                          const float* channelwise_filter_zero_point,
                          int filter_zero_point, Tensor<Scale> filter_scale,
                          size_t filter_ic_block_size, int bias_zero_point,
                          Tensor<Scale> bias_scale, float* output) {
  return MatrixVectorMultiplyInt4(
      input, filter, bias, input_quantization, filter_zero_point, filter_scale,
      filter_ic_block_size, bias_zero_point, bias_scale, output);
}

template <typename Input, typename Bias, typename Scale>
void MatrixVectorMultiply(const Input* input, const Tensor<qcuint4>& filter,
                          Tensor<Bias> bias,
                          const xnn_quantization_params& input_quantization,
                          const float* channelwise_filter_zero_point,
                          int filter_zero_point, Tensor<Scale> filter_scale,
                          size_t filter_ic_block_size, int bias_zero_point,
                          Tensor<Scale> bias_scale, float* output) {
  return MatrixVectorMultiplyInt4(
      input, filter, bias, input_quantization, filter_zero_point, filter_scale,
      filter_ic_block_size, bias_zero_point, bias_scale, output);
}

template <typename Input, typename Filter, typename Bias, typename Scale>
Tensor<float> ReferenceImpl(Tensor<Input> input, Tensor<Filter> filter,
                            Tensor<Bias> bias,
                            const xnn_quantization_params& input_quantization,
                            const float* channelwise_filter_zero_point,
                            int filter_zero_point,
                            Tensor<Scale> filter_scale,
                            size_t filter_ic_block_size, int bias_zero_point,
                            Tensor<Scale> bias_scale, uint32_t flags) {
  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    filter = filter.transpose({1, 0});
  }

  std::vector<size_t> output_shape = input.shape();
  output_shape.back() = filter.extent(0);
  Tensor<float> output(output_shape);

  Tensor<Input> input_batches = input.slice(input.rank() - 1, 0);
  Tensor<float> output_batches = output.slice(output.rank() - 1, 0);

  for (const auto& i : EnumerateIndices(output_batches.shape())) {
    MatrixVectorMultiply(
        &input_batches(i), filter, bias, input_quantization,
        channelwise_filter_zero_point, filter_zero_point, filter_scale,
        filter_ic_block_size, bias_zero_point, bias_scale, &output_batches(i));
  }

  return output;
}

// Generate 4 values at once with uint8.
DatatypeGenerator<quint8> MakeDatatypeGenerator(qcint2) {
  return DatatypeGenerator<quint8>();
}

// Generate 2 values at once with uint8.
DatatypeGenerator<quint8> MakeDatatypeGenerator(qcint4) {
  return DatatypeGenerator<quint8>();
}
DatatypeGenerator<quint8> MakeDatatypeGenerator(qcuint4) {
  return DatatypeGenerator<quint8>();
}

const size_t no_blockwise = std::numeric_limits<size_t>::max();

enum class StaticBTestConfig {
  kDefault,
  kForceInlineLhsPacking,
  kQp8Qc2w,
  kQp8Qc2wUnitBatch,
};

std::string runtime_flags_to_string(uint32_t runtime_flags) {
  std::string result;
  if (runtime_flags & XNN_FLAG_NO_INLINED_LHS_PACKING) {
    result += "XNN_FLAG_NO_INLINED_LHS_PACKING";
  }
  return result;
}

template <typename Input, typename Filter, typename Bias,
          typename Output = Input, typename Scale = float>
void TestStaticB(xnn_datatype convert_to = xnn_datatype_invalid,
                 size_t block_size = no_blockwise,
                 StaticBTestConfig test_config = StaticBTestConfig::kDefault) {
  const bool require_qp8_qc2w =
      test_config == StaticBTestConfig::kQp8Qc2w ||
      test_config == StaticBTestConfig::kQp8Qc2wUnitBatch;
  const bool force_unit_batch =
      test_config == StaticBTestConfig::kQp8Qc2wUnitBatch;
  const bool force_inline_lhs_packing =
      require_qp8_qc2w ||
      test_config == StaticBTestConfig::kForceInlineLhsPacking;
  const bool channelwise_quantization =
      xnn_datatype_is_channelwise_quantized(datatype_of<Filter>());
  const bool is_qd8_qc2w = (std::is_same<Filter, qcint2>::value &&
                            convert_to == xnn_datatype_qdint8);
  // If the filter datatype is sub-byte, we have more than one filter element
  // per value.
  const size_t filter_channel_factor =
      divide_round_up(8, xnn_datatype_size_bits(datatype_of<Filter>()));

  ReplicableRandomDevice rng;
  std::bernoulli_distribution flag_dist(0.5);

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
#ifndef XNNPACK_USE_YNNPACK
  if (require_qp8_qc2w && xnn_init_qp8_f32_qc2w_gemm_config() == nullptr) {
    GTEST_SKIP() << "QP8 F32 QC2W is not available";
  }
#endif

  auto input_gen = MakeDatatypeGenerator(Input());
  auto output_gen = MakeDatatypeGenerator(Output());
  std::uniform_int_distribution<> channels_dist{1, 100};
  std::uniform_real_distribution<float> zero_point_dist{-1.5f, -0.5f};
  // TODO(b/408280445): The rank should go down to 1, but hits a bug in QP8
  // code paths that assume the LHS has rank >= 2.
  std::uniform_int_distribution<> rank_dist{2, XNN_MAX_TENSOR_DIMS - 1};

  for (auto _ : FuzzTest(std::chrono::milliseconds(500))) {
    size_t rank = rank_dist(rng);
    size_t input_channels =
        force_unit_batch ? 64 : static_cast<size_t>(channels_dist(rng));
    size_t output_channels =
        force_unit_batch ? 64 : static_cast<size_t>(channels_dist(rng));

    if (require_qp8_qc2w) {
      // The SME2 QP8/QC2W kernels require K to be a multiple of 32.
      input_channels = round_up(input_channels, 32);
    } else if (block_size != no_blockwise) {
      // Align the input channels to the block size.
      input_channels = round_up(input_channels, block_size);
    } else {
      // Align the input channels to the number of filter elements per byte.
      input_channels = round_up(input_channels, filter_channel_factor);
    }
#ifdef XNNPACK_USE_YNNPACK
    // In XNNPACK, the weights for sub-byte types are treated as if they are
    // transposed, which means we need to transpose them again to make the
    // weights consistent with other types, which means we need the output
    // channels to be aligned to the number of elements per byte too.
    output_channels = round_up(output_channels, filter_channel_factor);
#endif

    uint32_t flags = 0;
    if (filter_channel_factor > 1) {
      // Sub-byte datatypes don't support transposed weights
    } else if (flag_dist(rng)) {
      flags |= XNN_FLAG_TRANSPOSE_WEIGHTS;
    }
    if (flag_dist(rng)) {
      flags |= XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
    }

    uint32_t runtime_flags = xnn_test_runtime_flags();
    if (force_inline_lhs_packing) {
      runtime_flags &= ~XNN_FLAG_NO_INLINED_LHS_PACKING;
    } else if (flag_dist(rng)) {
      runtime_flags |= XNN_FLAG_NO_INLINED_LHS_PACKING;
    }

    // Make a random filter.
    std::vector<size_t> filter_shape = {output_channels,
                                        input_channels / filter_channel_factor};
    if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
      std::swap(filter_shape[0], filter_shape[1]);
    }
    auto filter_gen = MakeDatatypeGenerator(Filter());
    Tensor<Filter> filter(filter_shape, XnnExtraBytes);
    filter.generate([&]() { return filter_gen(rng); });

    xnn_quantization_params input_quantization =
        random_quantization(datatype_of<Input>(), rng, 0.001f, 2.0f);

    // All quantization schemes can be stored in a tensor with the appropriate
    // broadcasting:
    // - Per-tensor quantization is a scalar broadcasted to the filter shape.
    // - Per-channel quantization is a broadcast of the input channels.
    // - Blockwise is an upsampling by the block size in the input channels.
    xnn_quantization_params filter_quantization =
        random_quantization(datatype_of<Filter>(), rng, 0.001f, 2.0f);
    Tensor<Scale> filter_scale({channelwise_quantization ? output_channels : 1,
                                divide_round_up(input_channels, block_size)});
    // Needed for qd8_qc2w only.
    std::vector<float> channelwise_zero_point(output_channels);
    if (!require_qp8_qc2w) {
      std::generate(channelwise_zero_point.begin(),
                    channelwise_zero_point.end(),
                    [&]() { return zero_point_dist(rng); });
    }

    if (filter_scale.size() > 1) {
      // Generate random per-channel scales, in the range of the original scale.
      std::uniform_real_distribution<float> filter_scale_dist(
          0.001f, filter_quantization.scale);
      filter_scale.generate([&]() { return filter_scale_dist(rng); });
    } else {
      filter_scale.fill(filter_quantization.scale);
    }
    if (block_size != no_blockwise) {
      // blockwise scales must be representable as bfloat16.
      for (Scale& i : filter_scale) {
        i = static_cast<Scale>(static_cast<xnn_bfloat16>(i));
      }
    }
    broadcast_extent_1(filter_scale);

    // (Maybe) make a random bias.
    Tensor<Bias> bias;
    if (!std::is_same<Bias, invalid_type>::value &&
        (force_unit_batch || flag_dist(rng))) {
      std::vector<size_t> bias_shape = {output_channels};
      DatatypeGenerator<Bias> bias_gen = MakeDatatypeGenerator(
          Bias(), -max_abs_bias<Bias>(), max_abs_bias<Bias>());
      bias = Tensor<Bias>(bias_shape, XnnExtraBytes);
      bias.generate([&]() { return bias_gen(rng); });
    }

    // The output quantization is computed from the kernel size and input
    // quantization.
    xnn_quantization_params bias_quantization =
        xnn_datatype_is_quantized(datatype_of<Bias>())
            ? xnn_quantization_params{0, input_quantization.scale *
                                             filter_quantization.scale}
            : xnn_quantization_params{0, 1.0f};
    xnn_quantization_params output_quantization =
        CalculateGEMMQuantizationParams<Input, Filter, Output, Bias>(
            input_channels, input_quantization, filter_quantization,
            bias_quantization);

    float output_min = dequantize(output_gen(rng), output_quantization);
    float output_max = dequantize(output_gen(rng), output_quantization);
    if (output_min >= output_max) {
      // ~50% of the time, there is no min/max.
      output_min = -std::numeric_limits<float>::infinity();
      output_max = std::numeric_limits<float>::infinity();
    }

    SubgraphTester subgraph(4);
    const uint32_t input_id = 0;
    const uint32_t filter_id = 1;
    const uint32_t bias_id = bias.empty() ? XNN_INVALID_VALUE_ID : 2;
    const uint32_t output_id = 3;
    subgraph.AddInputTensor(rank, datatype_of<Input>(), input_quantization,
                            input_id);
    uint32_t fc_input_id = input_id;

    if (convert_to != xnn_datatype_invalid) {
      subgraph.AddInternalDynamicallyQuantizedTensor(
          rank, convert_to, /*num_nonbatch_dims=*/1, &fc_input_id);
      subgraph.AddConvert(input_id, fc_input_id);
    }

    std::vector<size_t> filter_dims = filter.extents();
    filter_dims[1] *= filter_channel_factor;
    if (block_size != no_blockwise) {
      // TODO(b/431767679): This should always be set to 0, and we should be
      // specifying signed vs. unsigned in the datatype instead.
      filter_quantization.zero_point = static_cast<int32_t>(
          (NumericLimits<Filter>::min() + NumericLimits<Filter>::max() + 1) /
          2);
      uint32_t id = XNN_INVALID_VALUE_ID;
      ASSERT_EQ(
          xnn_status_success,
          xnn_define_blockwise_quantized_tensor_value_v2(
              subgraph.Subgraph(), xnn_datatype_qbint4,
              filter_quantization.zero_point,
              reinterpret_cast<const uint16_t*>(filter_scale.data()),
              filter_dims.size(),
              /*channel_dim=*/0, block_size, filter_dims.data(), filter.data(),
              filter_id, /*flags=*/0, datatype_of<Scale>(), &id));
      ASSERT_EQ(id, filter_id);
    } else if (is_qd8_qc2w) {
      uint32_t id = XNN_INVALID_VALUE_ID;
      ASSERT_EQ(
          xnn_status_success,
          xnn_define_channelwise_quantized_tensor_value_v3(
              subgraph.Subgraph(), xnn_datatype_qcint2,
              filter_quantization.zero_point,
              reinterpret_cast<const float*>(filter_scale.data()),
              filter_dims.size(), /*channel_dim=*/0, filter_dims.data(),
              filter.base(), filter_id, /*flags=*/0, &id,
              channelwise_zero_point.data()));
      ASSERT_EQ(id, filter_id);
    } else if (channelwise_quantization) {
      const size_t channel_dim = flags & XNN_FLAG_TRANSPOSE_WEIGHTS ? 1 : 0;
      subgraph.AddStaticChannelwiseQuantizedTensor(
          filter_dims, channel_dim, datatype_of<Filter>(),
          reinterpret_cast<float*>(filter_scale.data()), filter_id,
          /*flags=*/0, filter.base());
    } else {
      subgraph.AddStaticTensor(filter_dims, filter_id, filter.base(),
                               filter_quantization);
    }
    if (bias_id != XNN_INVALID_VALUE_ID) {
      subgraph.AddStaticTensor(bias.extents(), bias_id, bias.base(),
                               bias_quantization);
    }
    subgraph
        .AddOutputTensor(rank, datatype_of<Output>(), output_quantization,
                         output_id)
        .AddFullyConnected(output_min, output_max, fc_input_id, filter_id,
                           bias_id, output_id, flags);
    xnn_status status = subgraph.CreateRuntime(nullptr, runtime_flags);
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }
    // CreateRuntime may also fail with unsupported_parameter for configs that
    // have no available microkernel. Assert success so we never proceed to
    // reshape a null runtime, which segfaults
    ASSERT_EQ(xnn_status_success, status);

    // Run the subgraph twice, with a different input/output shape each time
    // (except for the input/output channels, which are determined by the filter
    // shape).
    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> input_shape =
          force_unit_batch && reshape == 0
              ? std::vector<size_t>(rank, 1)
              : random_shape(rng, rank, 1, 4);
      std::vector<size_t> output_shape = input_shape;
      input_shape.back() = input_channels;
      output_shape.back() = output_channels;

      Tensor<Input> input(input_shape, XnnExtraBytes);
      input.generate([&]() { return input_gen(rng); });
      if (convert_to != xnn_datatype_invalid) {
        // If we are dynamically quantizing, preprocess the data to have zero
        // error when it will be quantized, which allows us to use a much
        // smaller tolerance for error for testing purposes.
        std::vector<size_t> input_batches = input.extents();
        input_batches.pop_back();
        for (const auto& i : EnumerateIndices(input_batches)) {
          FakeDynamicQuantize(input.slice_leading(i), convert_to);
        }
      }

      subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(output_id), output_shape)
          << ", input_shape=" << index_to_string(input_shape)
          << ", runtime_flags=" << runtime_flags_to_string(runtime_flags);

      // Run subgraph
      Tensor<Output> output(output_shape);
      subgraph.SetupExternalTensor(output.base(), output_id)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      int32_t bias_zero_point;
      Tensor<Scale> bias_scale({bias.size()});
      if (xnn_datatype_is_channelwise_quantized(datatype_of<Bias>())) {
        bias_zero_point = filter_quantization.zero_point;
        for (size_t k = 0; k < bias_scale.extent(0); k++) {
          bias_scale(k) = input_quantization.scale * filter_scale(k, 0);
        }
      } else {
        bias_zero_point = bias_quantization.zero_point;
        bias_scale.fill(bias_quantization.scale);
      }
      Tensor<float> expected = ReferenceImpl(
          input, filter, bias, input_quantization,
          is_qd8_qc2w ? channelwise_zero_point.data() : nullptr,
          filter_quantization.zero_point,
          filter_scale, block_size, bias_zero_point, bias_scale, flags);

      for (float& i : expected) {
        i = std::max(i, output_min);
        i = std::min(i, output_max);
      }

      ASSERT_EQ(expected.extents(), output.extents());
      if (xnn_datatype_is_quantized(datatype_of<Output>())) {
        for (const auto& i : EnumerateIndices(output.extents())) {
          ASSERT_NEAR(output(i),
                      quantize<Output>(expected(i), output_quantization), 1)
              << "i=" << index_to_string(i)
              << ", input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", filter_shape=" << index_to_string(filter_shape)
              << ", runtime_flags=" << runtime_flags_to_string(runtime_flags);
        }
      } else {
        const float max_a = MaxDatatype(Input());
        float max_b = MaxDatatype(Filter()) * filter_quantization.scale;
        // For qd8_qc2w the range of channelwise ZP in this test is
        // [-1.5, -0.5], which needs to be accounted for here.
        if (is_qd8_qc2w) {
          max_b += 1.5f * filter_quantization.scale;
        }
        const float max_bias =
            bias.empty() ? 0.0f
                         : max_abs_bias<Bias>() * bias_quantization.scale;
        const float tolerance =
            xnnpack::epsilon(xnn_datatype_of<Output>()) *
                (input_channels * max_a * max_b + max_bias) * 4.0f +
            static_cast<float>(NumericLimits<Output>::smallest_normal());
        for (const auto& i : EnumerateIndices(output.extents())) {
          ASSERT_NEAR(static_cast<float>(output(i)), expected(i), tolerance)
              << "i=" << index_to_string(i)
              << ", input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", filter_shape=" << index_to_string(filter_shape)
              << ", runtime_flags=" << runtime_flags_to_string(runtime_flags);
        }
      }
    }
  }
}

TEST(FullyConnectedQC8, static_b) { TestStaticB<qint8, qcint8, qcint32>(); }
TEST(FullyConnectedQS8, static_b) { TestStaticB<qint8, qint8, qint32>(); }
TEST(FullyConnectedQU8, static_b) { TestStaticB<quint8, quint8, qint32>(); }

TEST(FullyConnectedQS8QC8W, static_b) { TestStaticB<qint8, qcint8, qcint32>(); }
TEST(FullyConnectedQS8QC4W, static_b) { TestStaticB<qint8, qcint4, qcint32>(); }

#ifndef XNNPACK_USE_YNNPACK
static void TestQD8F32QC2WPackingSelection(
    size_t input_channels, uint32_t fully_connected_flags,
    bool nonzero_channelwise_zero_point, bool expect_qp8) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_qp8_f32_qc2w_gemm_config() == nullptr) {
    GTEST_SKIP() << "QP8 F32 QC2W is not available";
  }

  constexpr size_t m = 4;
  constexpr size_t output_channels = 64;
  const bool transpose_weights =
      (fully_connected_flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0;
  // QC2W stores four weights per byte. Use the packed K extent here so this
  // test catches attempts to derive the logical input channels from the
  // filter storage shape.
  const size_t packed_input_channels = divide_round_up(input_channels, 4);
  const std::vector<size_t> filter_shape =
      transpose_weights
          ? std::vector<size_t>{packed_input_channels, output_channels}
          : std::vector<size_t>{output_channels, packed_input_channels};
  const size_t channel_dim = transpose_weights ? 1 : 0;

  std::vector<uint8_t> filter(
      divide_round_up(input_channels * output_channels, 4));
  std::vector<float> filter_scale(output_channels, 1.0f);
  std::vector<float> filter_zero_point(output_channels, 0.0f);
  if (nonzero_channelwise_zero_point) {
    filter_zero_point[output_channels / 2] = -1.0f;
  }

  SubgraphTester subgraph(3);
  constexpr uint32_t input_id = 0;
  constexpr uint32_t filter_id = 1;
  constexpr uint32_t output_id = 2;
  uint32_t dynamically_quantized_input_id = XNN_INVALID_VALUE_ID;
  subgraph
      .AddInputTensor({m, input_channels}, xnn_datatype_fp32, input_id)
      .AddInternalDynamicallyQuantizedTensor(
          {m, input_channels}, xnn_datatype_qdint8,
          /*num_nonbatch_dims=*/1, &dynamically_quantized_input_id)
      .AddConvert(input_id, dynamically_quantized_input_id);

  uint32_t defined_filter_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_channelwise_quantized_tensor_value_v3(
          subgraph.Subgraph(), xnn_datatype_qcint2,
          /*zero_point=*/0, filter_scale.data(), filter_shape.size(),
          channel_dim, filter_shape.data(), filter.data(), filter_id,
          /*flags=*/0, &defined_filter_id, filter_zero_point.data()));
  ASSERT_EQ(defined_filter_id, filter_id);

  subgraph
      .AddOutputTensor({m, output_channels}, xnn_datatype_fp32, output_id)
      .AddFullyConnected(dynamically_quantized_input_id, filter_id,
                         /*bias_id=*/XNN_INVALID_VALUE_ID, output_id,
                         fully_connected_flags)
      .Optimize(/*flags=*/0);

  ASSERT_EQ(subgraph.NumNodes(), 1);
  const struct xnn_node* fully_connected_node = subgraph.Node(0);
  ASSERT_EQ(fully_connected_node->type, xnn_node_type_fully_connected);
  EXPECT_NE(fully_connected_node->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
  if (expect_qp8) {
    EXPECT_EQ(fully_connected_node->packed_input_datatype,
              xnn_datatype_qpint8);
  } else {
    EXPECT_NE(fully_connected_node->packed_input_datatype,
              xnn_datatype_qpint8);
    EXPECT_TRUE(fully_connected_node->packed_input_datatype ==
                    xnn_datatype_qdint8 ||
                fully_connected_node->packed_input_datatype ==
                    xnn_datatype_qduint8);
  }
}

TEST(FullyConnectedQP8F32QC2W, packs_lhs_for_sme2) {
  TestQD8F32QC2WPackingSelection(
      /*input_channels=*/64, /*fully_connected_flags=*/0,
      /*nonzero_channelwise_zero_point=*/false, /*expect_qp8=*/true);
}

TEST(FullyConnectedQP8F32QC2W, minimum_aligned_input_channels_use_sme2) {
  TestQD8F32QC2WPackingSelection(
      /*input_channels=*/32, /*fully_connected_flags=*/0,
      /*nonzero_channelwise_zero_point=*/false, /*expect_qp8=*/true);
}

TEST(FullyConnectedQP8F32QC2W,
     transposed_weights_use_dynamic_quantized_fallback) {
  TestQD8F32QC2WPackingSelection(
      /*input_channels=*/64, XNN_FLAG_TRANSPOSE_WEIGHTS,
      /*nonzero_channelwise_zero_point=*/false, /*expect_qp8=*/false);
}

TEST(FullyConnectedQP8F32QC2W,
     unaligned_input_channels_use_dynamic_quantized_fallback) {
  TestQD8F32QC2WPackingSelection(
      /*input_channels=*/36, /*fully_connected_flags=*/0,
      /*nonzero_channelwise_zero_point=*/false, /*expect_qp8=*/false);
}

TEST(FullyConnectedQP8F32QC2W,
     nonzero_channelwise_zero_point_uses_dynamic_quantized_fallback) {
  TestQD8F32QC2WPackingSelection(
      /*input_channels=*/64, /*fully_connected_flags=*/0,
      /*nonzero_channelwise_zero_point=*/true, /*expect_qp8=*/false);
}

TEST(FullyConnectedQS8QC4W, packs_lhs_for_sme2) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_pqs8_qc4w_gemm_config() == nullptr) {
    GTEST_SKIP() << "PQS8 QC4W is not available";
  }

  constexpr size_t m = 4;
  constexpr size_t k = 64;
  constexpr size_t n = 32;
  std::vector<uint8_t> filter(n * k / 2);
  std::vector<float> filter_scale(n, 1.0f);

  for (const int32_t kernel_zero_point : {0, 8}) {
    SCOPED_TRACE(testing::Message()
                 << "kernel_zero_point=" << kernel_zero_point);
    SubgraphTester subgraph(3);
    subgraph
        .AddInputTensor({m, k}, xnn_datatype_qint8, {0, 1.0f},
                        /*external_id=*/0)
        .AddStaticChannelwiseQuantizedTensor(
            {n, k}, /*channel_dim=*/0, xnn_datatype_qcint4,
            filter_scale.data(), /*external_id=*/1, /*flags=*/0, filter.data())
        .AddOutputTensor({m, n}, xnn_datatype_qint8, {0, 1.0f},
                         /*external_id=*/2)
        .AddFullyConnected(/*input_id=*/0, /*filter_id=*/1,
                           /*bias_id=*/XNN_INVALID_VALUE_ID, /*output_id=*/2);
    subgraph.MutableValue(1)->quantization.zero_point = kernel_zero_point;
    subgraph.Optimize(/*flags=*/0);

    ASSERT_EQ(subgraph.NumNodes(), 1);
    EXPECT_NE(subgraph.Node(0)->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
    EXPECT_EQ(subgraph.Node(0)->packed_input_datatype, xnn_datatype_pqint8);
  }
}

TEST(FullyConnectedQS8QC4W, unsupported_zero_point_uses_unpacked_lhs) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_pqs8_qc4w_gemm_config() == nullptr) {
    GTEST_SKIP() << "PQS8 QC4W is not available";
  }

  constexpr size_t m = 4;
  constexpr size_t k = 64;
  constexpr size_t n = 32;
  std::vector<uint8_t> filter(n * k / 2);
  std::vector<float> filter_scale(n, 1.0f);

  SubgraphTester subgraph(3);
  subgraph
      .AddInputTensor({m, k}, xnn_datatype_qint8, {0, 1.0f}, /*external_id=*/0)
      .AddStaticChannelwiseQuantizedTensor(
          {n, k}, /*channel_dim=*/0, xnn_datatype_qcint4,
          filter_scale.data(), /*external_id=*/1, /*flags=*/0, filter.data())
      .AddOutputTensor({m, n}, xnn_datatype_qint8, {0, 1.0f},
                       /*external_id=*/2)
      .AddFullyConnected(/*input_id=*/0, /*filter_id=*/1,
                         /*bias_id=*/XNN_INVALID_VALUE_ID, /*output_id=*/2);
  // Graph definition rejects unsupported QC4W zero points. Mutate the value to
  // exercise the optimizer's defensive eligibility check.
  subgraph.MutableValue(1)->quantization.zero_point = 7;
  subgraph.Optimize(/*flags=*/0);

  ASSERT_EQ(subgraph.NumNodes(), 1);
  EXPECT_EQ(subgraph.Node(0)->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
  EXPECT_EQ(subgraph.Node(0)->packed_input_datatype, xnn_datatype_invalid);
}

TEST(FullyConnectedQS8QC4W, transposed_weights_use_unpacked_lhs) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_pqs8_qc4w_gemm_config() == nullptr) {
    GTEST_SKIP() << "PQS8 QC4W is not available";
  }

  constexpr size_t m = 4;
  constexpr size_t k = 64;
  constexpr size_t n = 32;
  std::vector<uint8_t> filter(n * k / 2);
  std::vector<float> filter_scale(n, 1.0f);

  SubgraphTester subgraph(3);
  subgraph
      .AddInputTensor({m, k}, xnn_datatype_qint8, {0, 1.0f}, /*external_id=*/0)
      .AddStaticChannelwiseQuantizedTensor(
          {k, n}, /*channel_dim=*/1, xnn_datatype_qcint4,
          filter_scale.data(), /*external_id=*/1, /*flags=*/0, filter.data())
      .AddOutputTensor({m, n}, xnn_datatype_qint8, {0, 1.0f},
                       /*external_id=*/2)
      .AddFullyConnected(/*input_id=*/0, /*filter_id=*/1,
                         /*bias_id=*/XNN_INVALID_VALUE_ID, /*output_id=*/2,
                         XNN_FLAG_TRANSPOSE_WEIGHTS)
      .Optimize(/*flags=*/0);

  ASSERT_EQ(subgraph.NumNodes(), 1);
  EXPECT_EQ(subgraph.Node(0)->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
  EXPECT_EQ(subgraph.Node(0)->packed_input_datatype, xnn_datatype_invalid);
}

// A dynamically quantized input is normally produced by a `convert` node, but
// nothing requires one. The optimizer must not index the node array with the
// missing producer ID.
TEST(FullyConnectedQD8F32QC8W, unproduced_dynamically_quantized_input) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  constexpr size_t m = 4;
  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  std::vector<int8_t> filter(output_channels * input_channels);
  std::vector<float> filter_scale(output_channels, 1.0f);

  SubgraphTester subgraph(2);
  constexpr uint32_t filter_id = 0;
  constexpr uint32_t output_id = 1;
  uint32_t dynamically_quantized_input_id = XNN_INVALID_VALUE_ID;
  subgraph
      .AddInternalDynamicallyQuantizedTensor(
          {m, input_channels}, xnn_datatype_qdint8, /*num_nonbatch_dims=*/1,
          &dynamically_quantized_input_id)
      .AddStaticChannelwiseQuantizedTensor(
          {output_channels, input_channels}, /*channel_dim=*/0,
          xnn_datatype_qcint8, filter_scale.data(), filter_id, /*flags=*/0,
          filter.data())
      .AddOutputTensor({m, output_channels}, xnn_datatype_fp32, output_id)
      .AddFullyConnected(dynamically_quantized_input_id, filter_id,
                         /*bias_id=*/XNN_INVALID_VALUE_ID, output_id);

  EXPECT_EQ(xnn_status_invalid_state,
            subgraph.CreateRuntime(
                /*threadpool=*/nullptr,
                xnn_test_runtime_flags() & ~XNN_FLAG_NO_INLINED_LHS_PACKING));
}

// Same graph, but with inlined LHS packing disabled so that the row-sum
// rewrite is the pass that looks up the producer.
TEST(FullyConnectedQD8F32QC2W, unproduced_dynamically_quantized_input) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  constexpr size_t m = 4;
  constexpr size_t input_channels = 32;
  constexpr size_t output_channels = 16;
  const size_t packed_input_channels = divide_round_up(input_channels, 4);
  std::vector<uint8_t> filter(output_channels * packed_input_channels);
  std::vector<float> filter_scale(output_channels, 1.0f);

  SubgraphTester subgraph(2);
  constexpr uint32_t filter_id = 0;
  constexpr uint32_t output_id = 1;
  uint32_t dynamically_quantized_input_id = XNN_INVALID_VALUE_ID;
  subgraph
      .AddInternalDynamicallyQuantizedTensor(
          {m, input_channels}, xnn_datatype_qdint8, /*num_nonbatch_dims=*/1,
          &dynamically_quantized_input_id)
      .AddStaticChannelwiseQuantizedTensor(
          {output_channels, packed_input_channels}, /*channel_dim=*/0,
          xnn_datatype_qcint2, filter_scale.data(), filter_id, /*flags=*/0,
          filter.data())
      .AddOutputTensor({m, output_channels}, xnn_datatype_fp32, output_id)
      .AddFullyConnected(dynamically_quantized_input_id, filter_id,
                         /*bias_id=*/XNN_INVALID_VALUE_ID, output_id);

  EXPECT_EQ(xnn_status_invalid_state,
            subgraph.CreateRuntime(
                /*threadpool=*/nullptr,
                xnn_test_runtime_flags() | XNN_FLAG_NO_INLINED_LHS_PACKING));
}

TEST(FullyConnectedQD8F32QC2W, shared_convert_with_qc4w_and_unaligned_k) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  ReplicableRandomDevice rng;
  auto input_gen = MakeDatatypeGenerator(float());
  auto filter_qc4w_gen = MakeDatatypeGenerator(qcint4());
  auto filter_qc2w_gen = MakeDatatypeGenerator(qcint2());
  DatatypeGenerator<float> bias_gen =
      MakeDatatypeGenerator(float(), -max_abs_bias<float>(),
                            max_abs_bias<float>());
  std::uniform_real_distribution<float> scale_dist(0.01f, 1.0f);
  std::uniform_real_distribution<float> zero_point_dist(-1.5f, -0.5f);

  constexpr size_t m = 3;
  constexpr size_t input_channels = 36;
  constexpr size_t output_channels = 19;
  const std::vector<size_t> input_shape = {m, input_channels};
  const std::vector<size_t> output_shape = {m, output_channels};

  Tensor<float> input(input_shape, XnnExtraBytes);
  input.generate([&]() { return input_gen(rng); });
  for (size_t row = 0; row < m; ++row) {
    FakeDynamicQuantize(input.slice_leading({row}), xnn_datatype_qdint8);
  }

  Tensor<qcint4> filter_qc4w({output_channels, input_channels / 2},
                             XnnExtraBytes);
  filter_qc4w.generate([&]() { return filter_qc4w_gen(rng); });
  Tensor<float> scale_qc4w({output_channels, 1});
  scale_qc4w.generate([&]() { return scale_dist(rng); });
  broadcast_extent_1(scale_qc4w);
  Tensor<float> bias_qc4w({output_channels}, XnnExtraBytes);
  bias_qc4w.generate([&]() { return bias_gen(rng); });

  Tensor<qcint2> filter_qc2w({output_channels, input_channels / 4},
                             XnnExtraBytes);
  filter_qc2w.generate([&]() { return filter_qc2w_gen(rng); });
  Tensor<float> scale_qc2w({output_channels, 1});
  scale_qc2w.generate([&]() { return scale_dist(rng); });
  broadcast_extent_1(scale_qc2w);
  std::vector<float> zero_point_qc2w(output_channels);
  std::generate(zero_point_qc2w.begin(), zero_point_qc2w.end(),
                [&]() { return zero_point_dist(rng); });
  Tensor<float> bias_qc2w({output_channels}, XnnExtraBytes);
  bias_qc2w.generate([&]() { return bias_gen(rng); });

  const xnn_quantization_params unquantized{0, 1.0f};
  Tensor<float> bias_scale({output_channels});
  bias_scale.fill(1.0f);

  const int32_t qc4w_zero_point =
      random_quantization(datatype_of<qcint4>(), rng, 0.01f, 1.0f).zero_point;
  const int32_t qc2w_zero_point =
      random_quantization(datatype_of<qcint2>(), rng, 0.01f, 1.0f).zero_point;

  Tensor<float> expected_qc4w = ReferenceImpl(
      input, filter_qc4w, bias_qc4w, unquantized,
      /*channelwise_filter_zero_point=*/nullptr, qc4w_zero_point, scale_qc4w,
      no_blockwise, /*bias_zero_point=*/0, bias_scale, /*flags=*/0);
  Tensor<float> expected_qc2w = ReferenceImpl(
      input, filter_qc2w, bias_qc2w, unquantized, zero_point_qc2w.data(),
      qc2w_zero_point, scale_qc2w, no_blockwise, /*bias_zero_point=*/0,
      bias_scale, /*flags=*/0);

  const float max_a = MaxDatatype(float());
  const float max_bias = max_abs_bias<float>();
  const float tol_qc4w =
      xnnpack::epsilon(xnn_datatype_fp32) *
          (input_channels * max_a * MaxDatatype(qcint4()) + max_bias) * 4.0f +
      std::numeric_limits<float>::min();
  const float tol_qc2w =
      xnnpack::epsilon(xnn_datatype_fp32) *
          (input_channels * max_a * (MaxDatatype(qcint2()) + 1.5f) + max_bias) *
          4.0f +
      std::numeric_limits<float>::min();

  const uint32_t base_flags = xnn_test_runtime_flags();
  for (const bool qc4w_first : {true, false}) {
    for (const uint32_t runtime_flags :
         {base_flags & ~XNN_FLAG_NO_INLINED_LHS_PACKING,
          base_flags | XNN_FLAG_NO_INLINED_LHS_PACKING}) {
      SCOPED_TRACE(testing::Message()
                   << "qc4w_first=" << qc4w_first << ", runtime_flags="
                   << runtime_flags_to_string(runtime_flags));

      SubgraphTester subgraph(7);
      constexpr uint32_t input_id = 0;
      constexpr uint32_t filter_qc4w_id = 1;
      constexpr uint32_t bias_qc4w_id = 2;
      constexpr uint32_t output_qc4w_id = 3;
      constexpr uint32_t filter_qc2w_id = 4;
      constexpr uint32_t bias_qc2w_id = 5;
      constexpr uint32_t output_qc2w_id = 6;

      uint32_t qd_input_id = XNN_INVALID_VALUE_ID;
      subgraph
          .AddInputTensor(input_shape, xnn_datatype_fp32, unquantized, input_id)
          .AddInternalDynamicallyQuantizedTensor(
              input_shape, xnn_datatype_qdint8, /*num_nonbatch_dims=*/1,
              &qd_input_id)
          .AddConvert(input_id, qd_input_id);

      const std::vector<size_t> filter_dims = {output_channels, input_channels};
      subgraph.AddStaticChannelwiseQuantizedTensor(
          filter_dims, /*channel_dim=*/0, xnn_datatype_qcint4,
          scale_qc4w.data(), filter_qc4w_id, /*flags=*/0, filter_qc4w.base());
      subgraph.AddStaticTensor(bias_qc4w.extents(), bias_qc4w_id,
                               bias_qc4w.base(), unquantized);
      subgraph.AddOutputTensor(output_shape, xnn_datatype_fp32, unquantized,
                               output_qc4w_id);

      uint32_t defined_qc2w_id = XNN_INVALID_VALUE_ID;
      ASSERT_EQ(
          xnn_status_success,
          xnn_define_channelwise_quantized_tensor_value_v3(
              subgraph.Subgraph(), xnn_datatype_qcint2, qc2w_zero_point,
              scale_qc2w.data(), filter_dims.size(), /*channel_dim=*/0,
              filter_dims.data(), filter_qc2w.base(), filter_qc2w_id,
              /*flags=*/0, &defined_qc2w_id, zero_point_qc2w.data()));
      ASSERT_EQ(defined_qc2w_id, filter_qc2w_id);
      subgraph.AddStaticTensor(bias_qc2w.extents(), bias_qc2w_id,
                               bias_qc2w.base(), unquantized);
      subgraph.AddOutputTensor(output_shape, xnn_datatype_fp32, unquantized,
                               output_qc2w_id);

      if (qc4w_first) {
        subgraph
            .AddFullyConnected(qd_input_id, filter_qc4w_id, bias_qc4w_id,
                               output_qc4w_id)
            .AddFullyConnected(qd_input_id, filter_qc2w_id, bias_qc2w_id,
                               output_qc2w_id);
      } else {
        subgraph
            .AddFullyConnected(qd_input_id, filter_qc2w_id, bias_qc2w_id,
                               output_qc2w_id)
            .AddFullyConnected(qd_input_id, filter_qc4w_id, bias_qc4w_id,
                               output_qc4w_id);
      }

      const xnn_status status = subgraph.CreateRuntime(nullptr, runtime_flags);
      if (status == xnn_status_unsupported_hardware) {
        GTEST_SKIP();
        return;
      }
      ASSERT_EQ(xnn_status_success, status);

      Tensor<float> output_qc4w(output_shape);
      Tensor<float> output_qc2w(output_shape);
      subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
          .ReshapeRuntime();
      ASSERT_EQ(xnn_status_success,
                subgraph.SetupExternalTensor(output_qc4w.base(), output_qc4w_id)
                    .SetupExternalTensor(output_qc2w.base(), output_qc2w_id)
                    .SetupRuntime()
                    .InvokeRuntime());

      for (const auto& i : EnumerateIndices(output_shape)) {
        ASSERT_NEAR(output_qc4w(i), expected_qc4w(i), tol_qc4w)
            << "qc4w i=" << index_to_string(i);
        ASSERT_NEAR(output_qc2w(i), expected_qc2w(i), tol_qc2w)
            << "qc2w i=" << index_to_string(i);
      }
    }
  }
}
#endif  // XNNPACK_USE_YNNPACK

TEST(FullyConnectedQS8QC2W, static_b) { TestStaticB<qint8, qcint2, qcint32>(); }

TEST(FullyConnectedF16F32F16, static_b) {
  TestStaticB<xnn_float16, float, float>();
}
TEST(FullyConnectedF16, static_b) {
  TestStaticB<xnn_float16, xnn_float16, xnn_float16>();
}
TEST(FullyConnectedF16F16F32, static_b) {
  TestStaticB<xnn_float16, xnn_float16, float>();
}
TEST(FullyConnectedF32, static_b) { TestStaticB<float, float, float>(); }
TEST(FullyConnectedF32F16F16, static_b) {
  TestStaticB<float, xnn_float16, xnn_float16>();
}
TEST(FullyConnectedF32F16F32, static_b) {
  TestStaticB<float, xnn_float16, float>();
}

#ifndef XNNPACK_USE_YNNPACK
// TODO(b/407771627): Either add xnn_datatype_qcuint4, or remove F32QC4W.
TEST(FullyConnectedF32QC4W, static_b) {
  // It looks like these kernels want the bias to be `float` and scaled by the
  // inverse channelwise weight scale. Setting `Bias` to `invalid_type` to
  // disable testing with a bias vector until we've figured this out.
  TestStaticB<float, qcuint4, invalid_type>();
}
TEST(FullyConnectedF32QC8W, static_b) {
  // It looks like these kernels want the bias to be `float` and scaled by the
  // inverse channelwise weight scale. Setting `Bias` to `invalid_type` to
  // disable testing with a bias vector until we've figured this out.
  TestStaticB<float, qcint8, invalid_type>();
}
#endif  // XNNPACK_USE_YNNPACK

TEST(FullyConnectedBF16F32, static_b) {
  TestStaticB<xnn_bfloat16, xnn_bfloat16, float, float>();
}

#ifndef XNNPACK_USE_YNNPACK
TEST(FullyConnectedBF16F32, uses_bf16_f32_operator) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const size_t input_shape[] = {3, 37};
  const size_t filter_shape[] = {19, 37};
  const size_t bias_shape[] = {19};
  const size_t output_shape[] = {3, 19};
  Tensor<xnn_bfloat16> filter({filter_shape[0], filter_shape[1]},
                              XnnExtraBytes);
  filter.fill(xnn_bfloat16(0.5f));
  Tensor<float> bias({bias_shape[0]});
  bias.fill(1.0f);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);
  uint32_t input_id, filter_id, bias_id, output_id;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_bf16, 2, input_shape,
                                    nullptr, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                                    &input_id));
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_bf16, 2,
                                    filter_shape, filter.base(),
                                    XNN_INVALID_VALUE_ID, 0, &filter_id));
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, bias_shape,
                              bias.base(), XNN_INVALID_VALUE_ID, 0, &bias_id));
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, 2, output_shape, nullptr, 1,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));
  ASSERT_EQ(xnn_status_success,
            xnn_define_fully_connected(
                subgraph, -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), input_id, filter_id,
                bias_id, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_runtime_v3(subgraph, nullptr, nullptr, 0, &runtime));
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);
  xnn_operator_type type = xnn_operator_type_invalid;
  for (size_t i = 0; i < runtime->num_ops; i++) {
    if (runtime->opdata[i].type == xnn_node_type_fully_connected) {
      type = runtime->opdata[i].operator_objects[0]->type;
    }
  }
  EXPECT_EQ(type,
            !(XNN_PLATFORM_IOS || XNN_PLATFORM_MAC) &&
                    xnn_is_bf16_compatible_config(xnn_init_hardware_config()) &&
                    xnn_init_bf16_f32_gemm_config() != nullptr
                ? xnn_operator_type_fully_connected_nc_bf16_f32
                : xnn_operator_type_fully_connected_nc_f32);
}

TEST(FullyConnectedBF16F32, dynamic_bias_uses_fp32_fallback) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const size_t input_shape[] = {3, 37};
  const size_t filter_shape[] = {19, 37};
  const size_t bias_shape[] = {19};
  const size_t output_shape[] = {3, 19};
  Tensor<xnn_bfloat16> input({input_shape[0], input_shape[1]}, XnnExtraBytes);
  input.fill(xnn_bfloat16(1.0f));
  Tensor<xnn_bfloat16> filter({filter_shape[0], filter_shape[1]},
                              XnnExtraBytes);
  filter.fill(xnn_bfloat16(0.5f));
  Tensor<float> bias({bias_shape[0]}, XnnExtraBytes);
  bias.fill(1.0f);
  Tensor<float> output({output_shape[0], output_shape[1]});

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);
  uint32_t input_id, filter_id, bias_id, output_id;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_bf16, 2, input_shape,
                                    nullptr, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                                    &input_id));
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_bf16, 2,
                                    filter_shape, filter.base(),
                                    XNN_INVALID_VALUE_ID, 0, &filter_id));
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, bias_shape,
                                    nullptr, 1, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                                    &bias_id));
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, 2, output_shape, nullptr, 2,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));
  ASSERT_EQ(xnn_status_success,
            xnn_define_fully_connected(
                subgraph, -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), input_id, filter_id,
                bias_id, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_runtime_v3(subgraph, nullptr, nullptr, 0, &runtime));
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);
  xnn_operator_type type = xnn_operator_type_invalid;
  for (size_t i = 0; i < runtime->num_ops; i++) {
    if (runtime->opdata[i].type == xnn_node_type_fully_connected) {
      type = runtime->opdata[i].operator_objects[0]->type;
    }
  }
  EXPECT_EQ(type, xnn_operator_type_dynamic_fully_connected_nc_f32);

  ASSERT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));
  const xnn_external_value external_values[] = {
      {0, input.base()},
      {1, bias.base()},
      {2, output.base()},
  };
  ASSERT_EQ(xnn_status_success,
            xnn_setup_runtime_v2(runtime, 3, external_values));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(runtime));
  for (const auto& i : EnumerateIndices(output.extents())) {
    EXPECT_FLOAT_EQ(output(i), 0.5f * filter_shape[1] + 1.0f)
        << "i=" << index_to_string(i);
  }
}
#endif  // XNNPACK_USE_YNNPACK

TEST(FullyConnectedQD8F16QC2W, static_b) {
  TestStaticB<xnn_float16, qcint2, float>(/*convert_to=*/xnn_datatype_qdint8);
}

TEST(FullyConnectedQD8F16QC4W, static_b) {
  TestStaticB<xnn_float16, qcint4, float>(/*convert_to=*/xnn_datatype_qdint8);
}

TEST(FullyConnectedQD8F16QC8W, static_b) {
  TestStaticB<xnn_float16, qcint8, float>(/*convert_to=*/xnn_datatype_qdint8);
}
TEST(FullyConnectedQD8F32QC4W, static_b) {
  TestStaticB<float, qcint4, float>(/*convert_to=*/xnn_datatype_qdint8);
}
TEST(FullyConnectedQD8F32QC2W, static_b) {
  TestStaticB<float, qcint2, float>(/*convert_to=*/xnn_datatype_qdint8);
}
TEST(FullyConnectedQP8F32QC2W, static_b) {
  TestStaticB<float, qcint2, float>(/*convert_to=*/xnn_datatype_qdint8,
                                    /*block_size=*/no_blockwise,
                                    /*test_config=*/StaticBTestConfig::kQp8Qc2w);
}

TEST(FullyConnectedQP8F32QC2W, batch_size_1_inline_lhs_packing) {
  TestStaticB<float, qcint2, float>(/*convert_to=*/xnn_datatype_qdint8,
                                    /*block_size=*/no_blockwise,
                                    /*test_config=*/
                                        StaticBTestConfig::kQp8Qc2wUnitBatch);
}
TEST(FullyConnectedQD8F32QC8W, static_b) {
  TestStaticB<float, qcint8, float>(/*convert_to=*/xnn_datatype_qdint8);
}

#ifndef XNNPACK_USE_YNNPACK
TEST(FullyConnectedQD8F16QB4UW_BF16, static_b) {
  TestStaticB<xnn_float16, qcuint4, float, xnn_float16, xnn_bfloat16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}
TEST(FullyConnectedQD8F16QB4UW_F16, static_b) {
  TestStaticB<xnn_float16, qcuint4, float, xnn_float16, xnn_float16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}
#endif  // XNNPACK_USE_YNNPACK
TEST(FullyConnectedQD8F16QB4W_BF16, static_b) {
  TestStaticB<xnn_float16, qcint4, float, xnn_float16, xnn_bfloat16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}

TEST(FullyConnectedQD8F16QB4W_F16, static_b) {
  TestStaticB<xnn_float16, qcint4, float, xnn_float16, xnn_float16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}

#ifndef XNNPACK_USE_YNNPACK
TEST(FullyConnectedQD8F32QB4UW_BF16, static_b) {
  TestStaticB<float, qcuint4, float, float, xnn_bfloat16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}
TEST(FullyConnectedQD8F32QB4UW_F16, static_b) {
  TestStaticB<float, qcuint4, float, float, xnn_float16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}
#endif  // XNNPACK_USE_YNNPACK
TEST(FullyConnectedQD8F32QB4W_BF16, static_b) {
  TestStaticB<float, qcint4, float, float, xnn_bfloat16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}
TEST(FullyConnectedQD8F32QB4W_F16, static_b) {
  TestStaticB<float, qcint4, float, float, xnn_float16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}

TEST(FullyConnectedQD8F32QB4W_F16, zero_and_subnormal_scales) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));

  constexpr size_t kInputChannels = 64;
  constexpr size_t kOutputChannels = 4;
  constexpr size_t kBlockSize = 32;
  constexpr size_t kNumBlocks = kInputChannels / kBlockSize;

  // All weights set to signed +1 (0x11 per byte with zero_point=0).
  std::vector<uint8_t> filter_data(kOutputChannels * kInputChannels / 2, 0x11);
  // Per-(oc, block) FP16 scales covering zero, subnormals, and normal values:
  // oc=0: [0.0, 0.0]
  // oc=1: [0.0, 1.0]
  // oc=2: [2^-24 (min subnormal), 0.0]
  // oc=3: [max subnormal, 1.0]
  const std::vector<uint16_t> fp16_scales = {
      0x0000, 0x0000,
      0x0000, 0x3C00,
      0x0001, 0x0000,
      0x03FF, 0x3C00,
  };
  ASSERT_EQ(fp16_scales.size(), kOutputChannels * kNumBlocks);
  const std::vector<float> bias = {0.5f, -1.25f, 2.0f, -0.75f};

  // Asymmetric input range exercises non-zero dynamic quantization zero_point.
  std::vector<float> input(kInputChannels, 1.0f);
  input[0] = -0.5f;
  std::vector<float> output(kOutputChannels, 0.0f);

  SubgraphTester tester(/*external_value_ids=*/2);
  const size_t input_dims[2] = {1, kInputChannels};
  const size_t filter_dims[2] = {kOutputChannels, kInputChannels};
  const size_t bias_dims[1] = {kOutputChannels};
  const size_t output_dims[2] = {1, kOutputChannels};

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  uint32_t qd_input_id = XNN_INVALID_VALUE_ID;
  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                tester.Subgraph(), xnn_datatype_fp32, 2, input_dims, nullptr,
                /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_dynamically_quantized_tensor_value(
                tester.Subgraph(), xnn_datatype_qdint8, 2,
                /*num_nonbatch_dims=*/1, input_dims, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &qd_input_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_unary(tester.Subgraph(), xnn_unary_convert, nullptr,
                             input_id, qd_input_id, /*flags=*/0),
            xnn_status_success);
  ASSERT_EQ(xnn_define_blockwise_quantized_tensor_value_v2(
                tester.Subgraph(), xnn_datatype_qbint4, /*zero_point=*/0,
                fp16_scales.data(), 2, /*channel_dim=*/0, kBlockSize,
                filter_dims, filter_data.data(), XNN_INVALID_VALUE_ID,
                /*flags=*/0, xnn_datatype_fp16, &filter_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                tester.Subgraph(), xnn_datatype_fp32, 1, bias_dims, bias.data(),
                XNN_INVALID_VALUE_ID, /*flags=*/0, &bias_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                tester.Subgraph(), xnn_datatype_fp32, 2, output_dims, nullptr,
                /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_fully_connected(
                tester.Subgraph(), -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), qd_input_id, filter_id,
                bias_id, output_id, /*flags=*/0),
            xnn_status_success);

  xnn_status status = tester.CreateRuntime();
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(status, xnn_status_success);
  tester.ReshapeRuntime()
      .SetupExternalTensor(input.data(), input_id)
      .SetupExternalTensor(output.data(), output_id)
      .SetupRuntime()
      .InvokeRuntime();

  for (size_t oc = 0; oc < kOutputChannels; ++oc) {
    float expected = bias[oc];
    for (size_t b = 0; b < kNumBlocks; ++b) {
      const float scale = xnn_float16_to_float(
          xnn_float16_from_bits(fp16_scales[oc * kNumBlocks + b]));
      float block_sum = 0.0f;
      for (size_t i = 0; i < kBlockSize; ++i) {
        block_sum += input[b * kBlockSize + i];
      }
      expected += block_sum * scale;
    }
    EXPECT_NEAR(output[oc], expected, 1e-2f + 2e-2f * std::abs(expected))
        << "oc=" << oc;
  }
}
// bf16 output only supports bf16-typed blockwise scales (there is no
// qd8_bf16_qb4w_f16_scales create variant), so no _F16 counterpart here.
TEST(FullyConnectedQD8BF16QB4W_BF16, static_b) {
  TestStaticB<float, qcint4, float, xnn_bfloat16, xnn_bfloat16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32);
}

TEST(FullyConnectedQD8BF16QB4W_BF16Input, static_b) {
  TestStaticB<xnn_bfloat16, qcint4, float, xnn_bfloat16, xnn_bfloat16>(
      /*convert_to=*/xnn_datatype_qdint8, /*block_size=*/32,
      /*test_config=*/StaticBTestConfig::kForceInlineLhsPacking);
}

template <typename Input, typename Filter, typename Bias,
          typename Output = Input>
void TestDynamicB(xnn_datatype convert_to = xnn_datatype_invalid,
                  size_t block_size = no_blockwise) {
  ReplicableRandomDevice rng;
  std::bernoulli_distribution flag_dist(0.5);

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  // There is no quantization in this case.
  xnn_quantization_params filter_quantization = {0, 1.0f};
  xnn_quantization_params input_quantization = {0, 1.0f};
  xnn_quantization_params output_quantization = {0, 1.0f};
  xnn_quantization_params bias_quantization = {0, 1.0f};
  Tensor<float> filter_scale({1, 1});
  filter_scale.fill(1.0f);
  broadcast_extent_1(filter_scale);

  auto input_gen = MakeDatatypeGenerator(Input());
  auto output_gen = MakeDatatypeGenerator(Output());
  std::uniform_int_distribution<> channels_dist{1, 100};
  std::uniform_int_distribution<> rank_dist{1, XNN_MAX_TENSOR_DIMS - 1};

  for (auto _ : FuzzTest(std::chrono::milliseconds(500))) {
    const size_t rank = rank_dist(rng);

    uint32_t flags = 0;
    if (flag_dist(rng)) {
      flags |= XNN_FLAG_TRANSPOSE_WEIGHTS;
    }
    if (flag_dist(rng)) {
      flags |= XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
    }

    uint32_t runtime_flags = xnn_test_runtime_flags();
    if (flag_dist(rng)) {
      runtime_flags |= XNN_FLAG_NO_INLINED_LHS_PACKING;
    }

    float output_min = output_gen(rng);
    float output_max = output_gen(rng);
    if (output_min >= output_max) {
      // ~50% of the time, there is no min/max.
      output_min = -std::numeric_limits<float>::infinity();
      output_max = std::numeric_limits<float>::infinity();
    }

    SubgraphTester subgraph(4);
    const uint32_t input_id = 0;
    const uint32_t filter_id = 1;
    const uint32_t bias_id = rng() & 1 ? XNN_INVALID_VALUE_ID : 2;
    const uint32_t output_id = 3;
    subgraph.AddInputTensor(rank, datatype_of<Input>(), input_id);

    subgraph.AddInputTensor(2, xnn_datatype_of<Filter>(), filter_id);
    if (bias_id != XNN_INVALID_VALUE_ID) {
      subgraph.AddInputTensor(1, xnn_datatype_of<Bias>(), bias_id);
    }
    subgraph.AddOutputTensor(rank, datatype_of<Output>(), output_id)
        .AddFullyConnected(output_min, output_max, input_id, filter_id, bias_id,
                           output_id, flags);
    xnn_status status =
        subgraph.CreateRuntime(/*threadpool=*/nullptr, runtime_flags);
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }
    // CreateRuntime may also fail with unsupported_parameter for configs that
    // have no available microkernel. Assert success so we never proceed to
    // reshape a null runtime, which segfaults
    ASSERT_EQ(xnn_status_success, status);

    // Run the subgraph twice, with a different input/output shape each time.
    for (int reshape = 0; reshape < 2; ++reshape) {
      size_t input_channels = channels_dist(rng);
      size_t output_channels = channels_dist(rng);

      // Make a random filter.
      std::vector<size_t> filter_shape = {output_channels, input_channels};
      if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
        std::swap(filter_shape[0], filter_shape[1]);
      }
      auto filter_gen = MakeDatatypeGenerator(Filter());
      Tensor<Filter> filter(filter_shape, XnnExtraBytes);
      filter.generate([&]() { return filter_gen(rng); });

      std::vector<size_t> input_shape = random_shape(rng, rank, 1, 4);
      std::vector<size_t> output_shape = input_shape;
      input_shape.back() = input_channels;
      output_shape.back() = output_channels;

      Tensor<Input> input(input_shape, XnnExtraBytes);
      input.generate([&]() { return input_gen(rng); });

      subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
          .ReshapeExternalTensor(filter_shape, filter.base(), filter_id);
      Tensor<Bias> bias;
      if (bias_id != XNN_INVALID_VALUE_ID) {
        std::vector<size_t> bias_shape = {output_channels};
        bias = Tensor<Bias>(bias_shape, XnnExtraBytes);
        DatatypeGenerator<Bias> bias_gen = MakeDatatypeGenerator(
            Bias(), -max_abs_bias<Bias>(), max_abs_bias<Bias>());
        bias.generate([&]() { return bias_gen(rng); });
        subgraph.ReshapeExternalTensor(bias_shape, bias.base(), bias_id);
      }
      subgraph.ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(output_id), output_shape)
          << ", input_shape=" << index_to_string(input_shape)
          << ", runtime_flags=" << runtime_flags_to_string(runtime_flags);

      // Run subgraph
      Tensor<Output> output(output_shape);
      subgraph.SetupExternalTensor(output.base(), output_id)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      Tensor<float> bias_scale({bias.size()});
      bias_scale.fill(bias_quantization.scale);
      Tensor<float> expected = ReferenceImpl(
          input, filter, bias, input_quantization,
          /*channelwise_filter_zero_point=*/nullptr,
          filter_quantization.zero_point, filter_scale, block_size,
          bias_quantization.zero_point, bias_scale, flags);
      for (float& i : expected) {
        i = std::max(i, output_min);
        i = std::min(i, output_max);
      }

      ASSERT_EQ(expected.extents(), output.extents());
      if (xnn_datatype_is_quantized(datatype_of<Output>())) {
        for (const auto& i : EnumerateIndices(output.extents())) {
          ASSERT_NEAR(output(i),
                      quantize<Output>(expected(i), output_quantization), 1)
              << "input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", filter_shape=" << index_to_string(filter_shape)
              << ", runtime_flags=" << runtime_flags_to_string(runtime_flags);
        }
      } else {
        const float max_a = MaxDatatype(Input());
        const float max_b = MaxDatatype(Filter()) * filter_quantization.scale;
        const float max_bias =
            bias.empty() ? 0.0f
                         : max_abs_bias<Bias>() * bias_quantization.scale;
        const float tolerance =
            xnnpack::epsilon(xnn_datatype_of<Output>()) *
                (input_channels * max_a * max_b + max_bias) * 4.0f +
            static_cast<float>(NumericLimits<Output>::smallest_normal());
        for (const auto& i : EnumerateIndices(output.extents())) {
          ASSERT_NEAR(static_cast<float>(output(i)), expected(i), tolerance)
              << "input_shape=" << index_to_string(input_shape)
              << ", output_shape=" << index_to_string(output_shape)
              << ", filter_shape=" << index_to_string(filter_shape)
              << ", runtime_flags=" << runtime_flags_to_string(runtime_flags);
        }
      }
    }
  }
}

TEST(FullyConnectedF16, dynamic_b) {
  TestDynamicB<xnn_float16, xnn_float16, xnn_float16, xnn_float16>();
}
TEST(FullyConnectedF32, dynamic_b) {
  TestDynamicB<float, float, float, float>();
}

#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI && !defined(XNNPACK_USE_YNNPACK)
TEST(FullyConnectedQP8F16QC8W, optimize_packed_lhs_inline) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));

  const size_t input_dims[] = {2, 4};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, 2, input_dims, nullptr,
                /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t qd_input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_dynamically_quantized_tensor_value(
                subgraph, xnn_datatype_qdint8, 2, /*num_nonbatch_dims=*/1,
                input_dims, XNN_INVALID_VALUE_ID, /*flags=*/0, &qd_input_id));

  const size_t kernel_dims[] = {3, 4};
  const float kernel_scale[] = {0.5f, 0.75f, 1.0f};
  const int8_t kernel[12] = {};
  uint32_t kernel_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_channelwise_quantized_tensor_value(
                subgraph, xnn_datatype_qcint8, kernel_scale, 2,
                /*channel_dim=*/0, kernel_dims, kernel, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &kernel_id));

  const size_t bias_dims[] = {3};
  const float bias[3] = {};
  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, bias_dims,
                                    bias, XNN_INVALID_VALUE_ID, /*flags=*/0,
                                    &bias_id));

  const size_t output_dims[] = {2, 3};
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, 2, output_dims, nullptr,
                /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(xnn_status_success,
            xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                             input_id, qd_input_id, /*flags=*/0));
  ASSERT_EQ(xnn_status_success,
            xnn_define_fully_connected(subgraph, -1e30f, 1e30f, qd_input_id,
                                       kernel_id, bias_id, output_id,
                                       /*flags=*/0));

  ASSERT_EQ(xnn_status_success, xnn_subgraph_optimize(subgraph, /*flags=*/0));

  const xnn_node* fc_node = nullptr;
  for (size_t i = 0; i < subgraph->num_nodes; i++) {
    if (subgraph->nodes[i].type == xnn_node_type_fully_connected) {
      fc_node = &subgraph->nodes[i];
      break;
    }
  }
  ASSERT_NE(fc_node, nullptr);
  if (fc_node->packed_input_datatype != xnn_datatype_qpint8) {
    xnn_delete_subgraph(subgraph);
    GTEST_SKIP() << "packed-LHS QP8 F16 QC8W rewrite is unavailable";
  }
  EXPECT_NE(fc_node->inputs[0], qd_input_id);
  EXPECT_EQ(fc_node->packed_input_datatype, xnn_datatype_qpint8);
  EXPECT_EQ(subgraph->values[fc_node->inputs[0]].datatype, xnn_datatype_fp16);

  xnn_delete_subgraph(subgraph);
}

TEST(FullyConnectedQP8F16QC8W, optimize_packed_lhs_rejects_fp32_source) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));

  const size_t input_dims[] = {2, 4};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, 2, input_dims, nullptr,
                /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t qd_input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_dynamically_quantized_tensor_value(
                subgraph, xnn_datatype_qdint8, 2, /*num_nonbatch_dims=*/1,
                input_dims, XNN_INVALID_VALUE_ID, /*flags=*/0, &qd_input_id));

  const size_t kernel_dims[] = {3, 4};
  const float kernel_scale[] = {0.5f, 0.75f, 1.0f};
  const int8_t kernel[12] = {};
  uint32_t kernel_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_channelwise_quantized_tensor_value(
                subgraph, xnn_datatype_qcint8, kernel_scale, 2,
                /*channel_dim=*/0, kernel_dims, kernel, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &kernel_id));

  const size_t bias_dims[] = {3};
  const float bias[3] = {};
  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, bias_dims,
                                    bias, XNN_INVALID_VALUE_ID, /*flags=*/0,
                                    &bias_id));

  const size_t output_dims[] = {2, 3};
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, 2, output_dims, nullptr,
                /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(xnn_status_success,
            xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                             input_id, qd_input_id, /*flags=*/0));
  ASSERT_EQ(xnn_status_success,
            xnn_define_fully_connected(subgraph, -1e30f, 1e30f, qd_input_id,
                                       kernel_id, bias_id, output_id,
                                       /*flags=*/0));

  const xnn_status status = xnn_subgraph_optimize(subgraph, /*flags=*/0);
  if (status == xnn_status_unsupported_hardware) {
    xnn_delete_subgraph(subgraph);
    GTEST_SKIP() << "packed-LHS QP8 F16 QC8W path is unavailable";
  }
  ASSERT_EQ(xnn_status_success, status);

  const xnn_node* fc_node = nullptr;
  for (size_t i = 0; i < subgraph->num_nodes; i++) {
    if (subgraph->nodes[i].type == xnn_node_type_fully_connected) {
      fc_node = &subgraph->nodes[i];
      break;
    }
  }
  ASSERT_NE(fc_node, nullptr);
  EXPECT_NE(fc_node->packed_input_datatype, xnn_datatype_qpint8);

  xnn_delete_subgraph(subgraph);
}

TEST(FullyConnectedQP8F16QC8W, optimize_packed_lhs_no_inline) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));

  const size_t input_dims[] = {2, 4};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, 2, input_dims, nullptr,
                /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t qd_input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_dynamically_quantized_tensor_value(
                subgraph, xnn_datatype_qdint8, 2, /*num_nonbatch_dims=*/1,
                input_dims, XNN_INVALID_VALUE_ID, /*flags=*/0, &qd_input_id));

  const size_t kernel_dims[] = {3, 4};
  const float kernel_scale[] = {0.5f, 0.75f, 1.0f};
  const int8_t kernel[12] = {};
  uint32_t kernel_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_channelwise_quantized_tensor_value(
                subgraph, xnn_datatype_qcint8, kernel_scale, 2,
                /*channel_dim=*/0, kernel_dims, kernel, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &kernel_id));

  const size_t bias_dims[] = {3};
  const float bias[3] = {};
  uint32_t bias_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, bias_dims,
                                    bias, XNN_INVALID_VALUE_ID, /*flags=*/0,
                                    &bias_id));

  const size_t output_dims[] = {2, 3};
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, 2, output_dims, nullptr,
                /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(xnn_status_success,
            xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                             input_id, qd_input_id, /*flags=*/0));
  ASSERT_EQ(xnn_status_success,
            xnn_define_fully_connected(subgraph, -1e30f, 1e30f, qd_input_id,
                                       kernel_id, bias_id, output_id,
                                       /*flags=*/0));

  const xnn_status status =
      xnn_subgraph_optimize(subgraph, XNN_FLAG_NO_INLINED_LHS_PACKING);
  if (status == xnn_status_unsupported_hardware) {
    xnn_delete_subgraph(subgraph);
    GTEST_SKIP() << "packed-LHS QP8 F16 QC8W path is unavailable";
  }
  ASSERT_EQ(xnn_status_success, status);

  const xnn_node* fc_node = nullptr;
  for (size_t i = 0; i < subgraph->num_nodes; i++) {
    if (subgraph->nodes[i].type == xnn_node_type_fully_connected) {
      fc_node = &subgraph->nodes[i];
      break;
    }
  }
  ASSERT_NE(fc_node, nullptr);
  if (fc_node->inputs[0] == qd_input_id) {
    xnn_delete_subgraph(subgraph);
    GTEST_SKIP() << "packed-LHS QP8 F16 QC8W rewrite is unavailable";
  }
  if (subgraph->values[fc_node->inputs[0]].datatype != xnn_datatype_qpint8) {
    xnn_delete_subgraph(subgraph);
    GTEST_SKIP() << "packed-LHS QP8 F16 QC8W rewrite is unavailable";
  }
  EXPECT_EQ(subgraph->values[fc_node->inputs[0]].datatype, xnn_datatype_qpint8);
  EXPECT_NE(subgraph->values[fc_node->inputs[0]].gemm_config, nullptr);

  xnn_delete_subgraph(subgraph);
}

TEST(FullyConnectedQP8F16QC4W, optimize_packed_lhs_inline) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  for (int32_t zero_point : {0, 8}) {
    xnn_subgraph_t subgraph = nullptr;
    ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));

    const size_t input_dims[] = {2, 4};
    uint32_t input_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(
                  subgraph, xnn_datatype_fp16, 2, input_dims, nullptr,
                  /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

    uint32_t qd_input_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_dynamically_quantized_tensor_value(
                  subgraph, xnn_datatype_qdint8, 2, /*num_nonbatch_dims=*/1,
                  input_dims, XNN_INVALID_VALUE_ID, /*flags=*/0, &qd_input_id));

    const size_t kernel_dims[] = {3, 4};
    const float kernel_scale[] = {0.5f, 0.75f, 1.0f};
    const uint8_t kernel[6] = {};
    uint32_t kernel_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_channelwise_quantized_tensor_value_v2(
                  subgraph, xnn_datatype_qcint4, zero_point, kernel_scale, 2,
                  /*channel_dim=*/0, kernel_dims, kernel, XNN_INVALID_VALUE_ID,
                  /*flags=*/0, &kernel_id));

    const size_t bias_dims[] = {3};
    const float bias[3] = {};
    uint32_t bias_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(
        xnn_status_success,
        xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, bias_dims, bias,
                                XNN_INVALID_VALUE_ID, /*flags=*/0, &bias_id));

    const size_t output_dims[] = {2, 3};
    uint32_t output_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(
        xnn_status_success,
        xnn_define_tensor_value(subgraph, xnn_datatype_fp16, 2, output_dims,
                                nullptr, /*external_id=*/1,
                                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

    ASSERT_EQ(xnn_status_success,
              xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                               input_id, qd_input_id, /*flags=*/0));
    ASSERT_EQ(xnn_status_success,
              xnn_define_fully_connected(subgraph, -1e30f, 1e30f, qd_input_id,
                                         kernel_id, bias_id, output_id,
                                         /*flags=*/0));

    ASSERT_EQ(xnn_status_success, xnn_subgraph_optimize(subgraph, /*flags=*/0));

    const xnn_node* fc_node = nullptr;
    for (size_t i = 0; i < subgraph->num_nodes; i++) {
      if (subgraph->nodes[i].type == xnn_node_type_fully_connected) {
        fc_node = &subgraph->nodes[i];
        break;
      }
    }
    ASSERT_NE(fc_node, nullptr);
    if (xnn_init_qp8_f16_qc4w_gemm_config() == nullptr) {
      EXPECT_NE(fc_node->packed_input_datatype, xnn_datatype_qpint8);
      xnn_delete_subgraph(subgraph);
      GTEST_SKIP() << "packed-LHS QP8 F16 QC4W rewrite is unavailable";
    }
    EXPECT_NE(fc_node->inputs[0], qd_input_id);
    EXPECT_EQ(fc_node->packed_input_datatype, xnn_datatype_qpint8);
    EXPECT_EQ(subgraph->values[fc_node->inputs[0]].datatype, xnn_datatype_fp16);

    xnn_delete_subgraph(subgraph);
  }
}

TEST(FullyConnectedQP8F16QC4W, optimize_packed_lhs_rejects_unsupported_cases) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  struct Case {
    xnn_datatype src_type;
    size_t input_channels;
    uint32_t fc_flags;
    uint32_t opt_flags;
  };
  const Case cases[] = {
      {xnn_datatype_fp32, /*input_channels=*/4, /*fc_flags=*/0,
       /*opt_flags=*/0},
      {xnn_datatype_fp16, /*input_channels=*/4, /*fc_flags=*/0,
       XNN_FLAG_NO_INLINED_LHS_PACKING},
      {xnn_datatype_fp16, /*input_channels=*/4, XNN_FLAG_TRANSPOSE_WEIGHTS,
       /*opt_flags=*/0},
      {xnn_datatype_fp16, /*input_channels=*/5, /*fc_flags=*/0,
       /*opt_flags=*/0},
  };
  for (const Case& c : cases) {
    xnn_subgraph_t subgraph = nullptr;
    ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));

    const size_t input_dims[] = {2, c.input_channels};
    uint32_t input_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(
                  subgraph, c.src_type, 2, input_dims, nullptr,
                  /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

    uint32_t qd_input_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_status_success,
              xnn_define_dynamically_quantized_tensor_value(
                  subgraph, xnn_datatype_qdint8, 2, /*num_nonbatch_dims=*/1,
                  input_dims, XNN_INVALID_VALUE_ID, /*flags=*/0, &qd_input_id));

    const bool transpose = (c.fc_flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0;
    const size_t kernel_dims[] = {transpose ? c.input_channels : size_t{3},
                                  transpose ? size_t{3} : c.input_channels};
    const float kernel_scale[] = {0.5f, 0.75f, 1.0f};
    const std::vector<uint8_t> kernel(kernel_dims[0] *
                                      ((kernel_dims[1] + 1) / 2));
    uint32_t kernel_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(
        xnn_status_success,
        xnn_define_channelwise_quantized_tensor_value_v2(
            subgraph, xnn_datatype_qcint4, /*zero_point=*/8, kernel_scale, 2,
            /*channel_dim=*/transpose ? 1 : 0, kernel_dims, kernel.data(),
            XNN_INVALID_VALUE_ID, /*flags=*/0, &kernel_id));

    const size_t bias_dims[] = {3};
    const float bias[3] = {};
    uint32_t bias_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(
        xnn_status_success,
        xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, bias_dims, bias,
                                XNN_INVALID_VALUE_ID, /*flags=*/0, &bias_id));

    const size_t output_dims[] = {2, 3};
    uint32_t output_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(
        xnn_status_success,
        xnn_define_tensor_value(subgraph, xnn_datatype_fp16, 2, output_dims,
                                nullptr, /*external_id=*/1,
                                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

    ASSERT_EQ(xnn_status_success,
              xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                               input_id, qd_input_id, /*flags=*/0));
    ASSERT_EQ(
        xnn_status_success,
        xnn_define_fully_connected(subgraph, -1e30f, 1e30f, qd_input_id,
                                   kernel_id, bias_id, output_id, c.fc_flags));

    ASSERT_EQ(xnn_status_success, xnn_subgraph_optimize(subgraph, c.opt_flags));

    const xnn_node* fc_node = nullptr;
    for (size_t i = 0; i < subgraph->num_nodes; i++) {
      if (subgraph->nodes[i].type == xnn_node_type_fully_connected) {
        fc_node = &subgraph->nodes[i];
        break;
      }
    }
    ASSERT_NE(fc_node, nullptr);
    EXPECT_NE(fc_node->packed_input_datatype, xnn_datatype_qpint8);
    EXPECT_NE(subgraph->values[fc_node->inputs[0]].datatype,
              xnn_datatype_qpint8);

    xnn_delete_subgraph(subgraph);
  }
}

TEST(FullyConnectedQP8F16QC4W, runtime_matches_unpacked) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_qp8_f16_qc4w_gemm_config() == nullptr) {
    GTEST_SKIP() << "packed-LHS QP8 F16 QC4W path is unavailable";
  }

  ReplicableRandomDevice rng;
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> sdist(0.05f, 0.25f);
  std::uniform_int_distribution<int> bdist(0, 255);

  for (int32_t zero_point : {0, 8}) {
    for (size_t m : {size_t{1}, size_t{5}, size_t{18}}) {
      for (size_t k : {size_t{32}, size_t{36}}) {
        const size_t n = 70;
        std::vector<xnn_float16> input(m * k);
        for (auto& v : input) v = xnn_float16_from_float(fdist(rng));
        std::vector<uint8_t> kernel(n * (k / 2));
        for (auto& v : kernel) v = static_cast<uint8_t>(bdist(rng));
        std::vector<float> scale(n);
        for (auto& v : scale) v = sdist(rng);
        std::vector<float> bias(n);
        for (auto& v : bias) v = fdist(rng);

        auto run = [&](uint32_t runtime_flags) {
          xnn_subgraph_t subgraph = nullptr;
          EXPECT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
          const size_t in_dims[] = {m, k};
          const size_t k_dims[] = {n, k};
          const size_t b_dims[] = {n};
          const size_t out_dims[] = {m, n};
          uint32_t in_id = 0, qd_id = 0, k_id = 0, b_id = 0, out_id = 0;
          EXPECT_EQ(xnn_status_success,
                    xnn_define_tensor_value(
                        subgraph, xnn_datatype_fp16, 2, in_dims, nullptr, 0,
                        XNN_VALUE_FLAG_EXTERNAL_INPUT, &in_id));
          EXPECT_EQ(xnn_status_success,
                    xnn_define_dynamically_quantized_tensor_value(
                        subgraph, xnn_datatype_qdint8, 2, 1, in_dims,
                        XNN_INVALID_VALUE_ID, 0, &qd_id));
          EXPECT_EQ(
              xnn_status_success,
              xnn_define_channelwise_quantized_tensor_value_v2(
                  subgraph, xnn_datatype_qcint4, zero_point, scale.data(), 2, 0,
                  k_dims, kernel.data(), XNN_INVALID_VALUE_ID, 0, &k_id));
          EXPECT_EQ(xnn_status_success,
                    xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1,
                                            b_dims, bias.data(),
                                            XNN_INVALID_VALUE_ID, 0, &b_id));
          EXPECT_EQ(xnn_status_success,
                    xnn_define_tensor_value(
                        subgraph, xnn_datatype_fp16, 2, out_dims, nullptr, 1,
                        XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out_id));
          EXPECT_EQ(xnn_status_success,
                    xnn_define_unary(subgraph, xnn_unary_convert, nullptr,
                                     in_id, qd_id, 0));
          EXPECT_EQ(xnn_status_success,
                    xnn_define_fully_connected(subgraph, -2.5f, 2.5f, qd_id,
                                               k_id, b_id, out_id, 0));
          xnn_runtime_t runtime = nullptr;
          EXPECT_EQ(xnn_status_success,
                    xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr,
                                          runtime_flags, &runtime));
          xnn_delete_subgraph(subgraph);
          std::vector<xnn_float16> out(m * n);
          xnn_external_value ext[] = {{0, input.data()}, {1, out.data()}};
          EXPECT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));
          EXPECT_EQ(xnn_status_success, xnn_setup_runtime_v2(runtime, 2, ext));
          EXPECT_EQ(xnn_status_success, xnn_invoke_runtime(runtime));
          xnn_delete_runtime(runtime);
          return out;
        };

        const uint32_t base = xnn_test_runtime_flags();
        const auto got = run(base & ~XNN_FLAG_NO_INLINED_LHS_PACKING);
        const auto ref = run(base | XNN_FLAG_NO_INLINED_LHS_PACKING);
        for (size_t i = 0; i < got.size(); ++i) {
          EXPECT_NEAR(xnn_float16_to_float(got[i]),
                      xnn_float16_to_float(ref[i]), 5e-2f)
              << "zp=" << zero_point << " m=" << m << " k=" << k << " i=" << i;
        }
      }
    }
  }
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI &&
        // !defined(XNNPACK_USE_YNNPACK)

#ifndef XNNPACK_USE_YNNPACK
TEST(FullyConnectedQS8, filter_zero_point_must_be_zero) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));

  const size_t input_dims[] = {1, 4};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_quantized_tensor_value(
                subgraph, xnn_datatype_qint8, /*zero_point=*/0,
                /*scale=*/0.75f, /*num_dims=*/2, input_dims,
                /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  const size_t filter_dims[] = {3, 4};
  int8_t filter_data[12] = {};
  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_quantized_tensor_value(
                subgraph, xnn_datatype_qint8, /*zero_point=*/1,
                /*scale=*/0.5f, /*num_dims=*/2, filter_dims, filter_data,
                XNN_INVALID_VALUE_ID, /*flags=*/0, &filter_id));

  const size_t output_dims[] = {1, 3};
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_quantized_tensor_value(
                subgraph, xnn_datatype_qint8, /*zero_point=*/0,
                /*scale=*/0.25f, /*num_dims=*/2, output_dims,
                /*data=*/nullptr, /*external_id=*/1,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_unsupported_parameter,
      xnn_define_fully_connected(subgraph, -128.0f, 127.0f, input_id, filter_id,
                                 XNN_INVALID_VALUE_ID, output_id, /*flags=*/0));

  xnn_delete_subgraph(subgraph);
}

// `xnn_define_fully_connected` returns `xnn_status_unsupported_parameter` for
// well-formed requests that XNNPACK doesn't implement, and
// `xnn_status_invalid_parameter` for malformed ones.
class FullyConnectedDefine : public ::testing::Test {
 protected:
  uint32_t DefineTensor(xnn_datatype datatype, std::vector<size_t> dims,
                        bool is_static) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    if (is_static) {
      tester_.AddInternalStaticTensor(dims, datatype, &id, data_.data());
    } else {
      tester_.AddInternalDynamicTensor(dims, datatype, &id);
    }
    return id;
  }

  uint32_t DefineQuantizedTensor(xnn_datatype datatype, int32_t zero_point,
                                 std::vector<size_t> dims, bool is_static) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    if (is_static) {
      tester_.AddInternalStaticTensor(dims, datatype, {zero_point, 1.0f}, &id,
                                      data_.data());
    } else {
      tester_.AddInternalDynamicTensor(dims, datatype, {zero_point, 1.0f}, &id);
    }
    return id;
  }

  uint32_t DefineChannelwiseTensor(xnn_datatype datatype, int32_t zero_point,
                                   size_t channel_dim, std::vector<size_t> dims,
                                   bool is_static) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    tester_.AddInternalChannelwiseQuantizedTensor(
        dims, channel_dim, datatype, zero_point, scale_.data(),
        /*channelwise_zero_points=*/nullptr, &id,
        is_static ? data_.data() : nullptr);
    return id;
  }

  uint32_t DefineBlockwiseTensor(size_t channel_dim, size_t block_size,
                                 std::vector<size_t> dims) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    tester_.AddInternalBlockwiseQuantizedTensor(
        dims, channel_dim, block_size, xnn_datatype_qbint4, /*zero_point=*/8,
        bf16_scale_.data(), xnn_datatype_bf16, &id, data_.data());
    return id;
  }

  uint32_t DefineDynamicallyQuantizedInput() {
    uint32_t id = XNN_INVALID_VALUE_ID;
    tester_.AddInternalDynamicallyQuantizedTensor(
        kInputDims, xnn_datatype_qdint8, /*num_nonbatch_dims=*/1, &id);
    return id;
  }

  xnn_status DefineFullyConnected(uint32_t input_id, uint32_t filter_id,
                                  uint32_t bias_id, uint32_t output_id,
                                  uint32_t flags = 0) {
    return xnn_define_fully_connected(
        tester_.Subgraph(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(), input_id, filter_id, bias_id,
        output_id, flags);
  }

  static constexpr size_t kInputChannels = 64;
  static constexpr size_t kOutputChannels = 4;
  const std::vector<size_t> kInputDims = {1, kInputChannels};
  const std::vector<size_t> kFilterDims = {kOutputChannels, kInputChannels};
  const std::vector<size_t> kBiasDims = {kOutputChannels};
  const std::vector<size_t> kOutputDims = {1, kOutputChannels};

  SubgraphTester tester_{/*external_value_ids=*/0};
  std::vector<int32_t> data_ = std::vector<int32_t>(1024, 0);
  std::vector<float> scale_ = std::vector<float>(kInputChannels, 1.0f);
  // 1.0 in bf16.
  std::vector<uint16_t> bf16_scale_ =
      std::vector<uint16_t>(kInputChannels, 0x3F80);
};

TEST_F(FullyConnectedDefine, UnsupportedInputDatatype) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_int32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, NonStaticQuantizedFilterIsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id = DefineChannelwiseTensor(
      xnn_datatype_qcint8, /*zero_point=*/0, /*channel_dim=*/0, kFilterDims,
      /*is_static=*/false);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, NonStaticBiasWithChannelwiseFilterIsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id = DefineChannelwiseTensor(
      xnn_datatype_qcint8, /*zero_point=*/0, /*channel_dim=*/0, kFilterDims,
      /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_fp32, kBiasDims, /*is_static=*/false);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, bias_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, NonStaticQuantizedBiasIsUnsupported) {
  const uint32_t input_id = DefineQuantizedTensor(
      xnn_datatype_qint8, /*zero_point=*/0, kInputDims, /*is_static=*/false);
  const uint32_t filter_id = DefineQuantizedTensor(
      xnn_datatype_qint8, /*zero_point=*/0, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id = DefineQuantizedTensor(
      xnn_datatype_qint32, /*zero_point=*/0, kBiasDims, /*is_static=*/false);
  const uint32_t output_id = DefineQuantizedTensor(
      xnn_datatype_qint8, /*zero_point=*/0, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, bias_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, Qcint4FilterZeroPointIsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id = DefineChannelwiseTensor(
      xnn_datatype_qcint4, /*zero_point=*/3, /*channel_dim=*/0, kFilterDims,
      /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, UnsupportedFilterDatatype) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_int32, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, ChannelwiseFilterOnInputChannelsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id = DefineChannelwiseTensor(
      xnn_datatype_qcint8, /*zero_point=*/0, /*channel_dim=*/1, kFilterDims,
      /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, BlockwiseFilterOnInputChannelsUnsupported) {
  const uint32_t input_id = DefineDynamicallyQuantizedInput();
  const uint32_t filter_id = DefineBlockwiseTensor(
      /*channel_dim=*/1, /*block_size=*/32, kFilterDims);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, UnsupportedBiasDatatype) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_bf16, kBiasDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, bias_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, UnsupportedOutputDatatype) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_int32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, UnsupportedDatatypeCombinationWithoutBias) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t output_id = DefineQuantizedTensor(
      xnn_datatype_qint8, /*zero_point=*/0, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, UnsupportedDatatypeCombinationWithBias) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_fp16, kBiasDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, bias_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, InvalidFilterId) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, /*filter_id=*/100,
                                 XNN_INVALID_VALUE_ID, output_id),
            xnn_status_invalid_parameter);
}

TEST_F(FullyConnectedDefine, BlockSizeNotDividingInputChannels) {
  const uint32_t input_id = DefineDynamicallyQuantizedInput();
  const uint32_t filter_id = DefineBlockwiseTensor(
      /*channel_dim=*/0, /*block_size=*/3 * XNN_MIN_BLOCKSIZE, kFilterDims);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_invalid_parameter);
}

TEST_F(FullyConnectedDefine, ZeroBlockSizeIsInvalid) {
  const uint32_t input_id = DefineDynamicallyQuantizedInput();
  const uint32_t filter_id = DefineBlockwiseTensor(
      /*channel_dim=*/0, /*block_size=*/XNN_MIN_BLOCKSIZE, kFilterDims);
  // The blockwise definition rejects a block size of 0, but a qbint4 value
  // defined with the per-tensor definition has one.
  tester_.MutableValue(filter_id)->quantization.block_size = 0;
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_invalid_parameter);
}

TEST_F(FullyConnectedDefine, BlockSizeBelowMinimumIsUnsupported) {
  const uint32_t input_id = DefineDynamicallyQuantizedInput();
  const uint32_t filter_id = DefineBlockwiseTensor(
      /*channel_dim=*/0, /*block_size=*/XNN_MIN_BLOCKSIZE / 2, kFilterDims);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, BlockSizeNotMultipleOfMinIsUnsupported) {
  const size_t block_size = XNN_MIN_BLOCKSIZE * 3 / 2;
  const uint32_t input_id = DefineDynamicallyQuantizedInput();
  const uint32_t filter_id =
      DefineBlockwiseTensor(/*channel_dim=*/0, block_size,
                            {kOutputChannels, /*input_channels=*/block_size});
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, TransposedBlockwiseFilterIsUnsupported) {
  const uint32_t input_id = DefineDynamicallyQuantizedInput();
  const uint32_t filter_id = DefineBlockwiseTensor(
      /*channel_dim=*/1, /*block_size=*/32, {kInputChannels, kOutputChannels});
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id, XNN_FLAG_TRANSPOSE_WEIGHTS),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, NonStaticFP32FilterWithFP16IsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp16, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/false);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp16, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, XNN_INVALID_VALUE_ID,
                                 output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, NonStaticFP32BiasWithFP16IsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp16, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_fp32, kBiasDims, /*is_static=*/false);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp16, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, bias_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedDefine, StaticFP32FilterWithFP16) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp16, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_fp32, kBiasDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp16, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnected(input_id, filter_id, bias_id, output_id),
            xnn_status_success);
}

class FullyConnectedSparseDefine : public FullyConnectedDefine {
 protected:
  xnn_status DefineFullyConnectedSparse(uint32_t input_id, uint32_t filter_id,
                                        uint32_t bias_id, uint32_t output_id) {
    return xnn_define_fully_connected_sparse(
        tester_.Subgraph(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(), input_id, filter_id, bias_id,
        output_id, /*flags=*/0);
  }
};

TEST_F(FullyConnectedSparseDefine, UnsupportedInputDatatype) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_bf16, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id,
                                       XNN_INVALID_VALUE_ID, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, NonStaticFilterIsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/false);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id,
                                       XNN_INVALID_VALUE_ID, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, UnsupportedFilterDatatype) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_bf16, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id,
                                       XNN_INVALID_VALUE_ID, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, NonStaticBiasIsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_fp32, kBiasDims, /*is_static=*/false);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id, bias_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, UnsupportedBiasDatatype) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_bf16, kBiasDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id, bias_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, UnsupportedOutputDatatype) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_bf16, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id,
                                       XNN_INVALID_VALUE_ID, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, UnsupportedDatatypeCombinationWithoutBias) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp16, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id,
                                       XNN_INVALID_VALUE_ID, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, UnsupportedDatatypeCombinationWithBias) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp32, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_fp16, kBiasDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id, bias_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, InvalidFilterId) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, /*filter_id=*/100,
                                       XNN_INVALID_VALUE_ID, output_id),
            xnn_status_invalid_parameter);
}

TEST_F(FullyConnectedSparseDefine, FP16FilterWithFP16IsUnsupported) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp16, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp16, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp16, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id,
                                       XNN_INVALID_VALUE_ID, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(FullyConnectedSparseDefine, FP16FilterWithFP32) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp16, kFilterDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id,
                                       XNN_INVALID_VALUE_ID, output_id),
            xnn_status_success);
}

TEST_F(FullyConnectedSparseDefine, FP16FilterAndBiasWithFP32) {
  const uint32_t input_id =
      DefineTensor(xnn_datatype_fp32, kInputDims, /*is_static=*/false);
  const uint32_t filter_id =
      DefineTensor(xnn_datatype_fp16, kFilterDims, /*is_static=*/true);
  const uint32_t bias_id =
      DefineTensor(xnn_datatype_fp16, kBiasDims, /*is_static=*/true);
  const uint32_t output_id =
      DefineTensor(xnn_datatype_fp32, kOutputDims, /*is_static=*/false);
  EXPECT_EQ(DefineFullyConnectedSparse(input_id, filter_id, bias_id, output_id),
            xnn_status_success);
}
#endif  // XNNPACK_USE_YNNPACK

// Regression test: fully-connected with a zero-dimensional input must not
// cause a heap-buffer-overflow via unsigned underflow on num_dims - 1.
TEST(FullyConnectedF32, zero_dim_input_rejected) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 0, nullptr,
                                   nullptr, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                                   &input_id));

  float filter = 1.0f;
  size_t filter_dims[] = {1, 1};
  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 2,
                                   filter_dims, &filter, XNN_INVALID_VALUE_ID,
                                   0, &filter_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 0, nullptr,
                                   nullptr, 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                                   &output_id));

  ASSERT_EQ(xnn_status_success,
            xnn_define_fully_connected(subgraph, -1e30f, 1e30f, input_id,
                                       filter_id, XNN_INVALID_VALUE_ID,
                                       output_id, 0));

  xnn_runtime_t runtime = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_runtime(subgraph, &runtime));
  ASSERT_NE(nullptr, runtime);

  float in = 0.0f, out = 0.0f;
  struct xnn_external_value ext[] = {{0, &in}, {1, &out}};
  // xnn_setup_runtime (v1) calls xnn_reshape_runtime internally, which must
  // reject num_dims=0 without OOB write.
  xnn_status status = xnn_setup_runtime(runtime, 2, ext);
#ifndef XNNPACK_USE_YNNPACK
  ASSERT_NE(xnn_status_success, status);
#else
  // This is basically just the dot with shapes {} * {1, 1}, which according to
  // our broadcasting rules, should work, and it does in YNNPACK.
  ASSERT_EQ(xnn_status_success, status);
#endif  // XNNPACK_USE_YNNPACK

  xnn_delete_runtime(runtime);
  xnn_delete_subgraph(subgraph);
}

// Regression test: fully-connected reshape must reject an input whose innermost
// dimension does not match the filter input channels. The batch size is derived
// as num_input_elements / input_channels, so a mismatched innermost dimension
// decouples it from the input batch dimensions. The dynamically-quantized
// parameter buffer is sized from the input batch dimensions, so the larger
// batch size over-indexes it at invoke time, reading out of bounds.
TEST(FullyConnectedQD8F32QC8W, reshape_rejects_input_channel_mismatch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  const size_t output_channels = 4;
  const size_t input_channels = 2;
  SubgraphTester subgraph(3);
  const uint32_t input_id = 0, filter_id = 1, output_id = 2;
  subgraph.AddInputTensor(2, xnn_datatype_fp32, input_id);
  uint32_t fc_input_id = input_id;
  subgraph.AddInternalDynamicallyQuantizedTensor(
      2, xnn_datatype_qdint8, /*num_nonbatch_dims=*/1, &fc_input_id);
  subgraph.AddConvert(input_id, fc_input_id);

  Tensor<int8_t> filter({output_channels, input_channels}, XnnExtraBytes);
  filter.fill(0);
  Tensor<float> filter_scale({output_channels});
  filter_scale.fill(1.0f);
  subgraph.AddStaticChannelwiseQuantizedTensor(
      {output_channels, input_channels}, /*channel_dim=*/0,
      xnn_datatype_qcint8, filter_scale.base(), filter_id, /*flags=*/0,
      filter.base());

  subgraph.AddOutputTensor(2, xnn_datatype_fp32, output_id)
      .AddFullyConnected(-std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::infinity(), fc_input_id,
                         filter_id, XNN_INVALID_VALUE_ID, output_id);
  const xnn_status create_status = subgraph.CreateRuntime();
  if (create_status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, create_status);

  // Innermost input dimension (8) is a multiple of input_channels (2) but does
  // not equal it, so the old divisibility check passed this shape through.
  Tensor<float> input({1, 8}, XnnExtraBytes);
  input.fill(0.0f);
  subgraph.ReshapeExternalTensor({1, 8}, input.base(), input_id)
      .ReshapeRuntime();
  ASSERT_NE(xnn_status_success, subgraph.Status());
}

#ifndef XNNPACK_USE_YNNPACK
TEST(FullyConnectedSparse, ReshapeOverflowInputElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[2] = {1, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  const size_t filter_dims[2] = {2, 2};
  const float filter_data[4] = {1.0f, 0.0f, 0.0f, 1.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, filter_dims, filter_data,
          /*external_id=*/XNN_INVALID_VALUE_ID, /*flags=*/0, &filter_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[2] = {1, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_fully_connected_sparse(
          subgraph, -std::numeric_limits<float>::infinity(),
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

  runtime->values[input_id].shape.num_dims = 2;
  runtime->values[input_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input_id].shape.dim[1] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(FullyConnected, ReshapeOverflowInputElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[2] = {2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  const size_t filter_dims[2] = {2, 2};
  const float filter_data[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, filter_dims, filter_data,
          /*external_id=*/XNN_INVALID_VALUE_ID, /*flags=*/0, &filter_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[2] = {2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_fully_connected(
          subgraph, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), input_id, filter_id,
          /*bias_id=*/XNN_INVALID_VALUE_ID, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  const size_t large_dim = (size_t)1 << (sizeof(size_t) * 4);
  runtime->values[input_id].shape.num_dims = 2;
  runtime->values[input_id].shape.dim[0] = large_dim;
  runtime->values[input_id].shape.dim[1] = large_dim;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_invalid_parameter);
}

TEST(FullyConnected, ReshapeOverflowOutputSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[2] = {2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  const size_t filter_dims[2] = {2, 2};
  const float filter_data[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, filter_dims, filter_data,
          /*external_id=*/XNN_INVALID_VALUE_ID, /*flags=*/0, &filter_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[2] = {2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_fully_connected(
          subgraph, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::infinity(), input_id, filter_id,
          /*bias_id=*/XNN_INVALID_VALUE_ID, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_id].shape.num_dims = 2;
  runtime->values[input_id].shape.dim[0] = SIZE_MAX / 3;
  runtime->values[input_id].shape.dim[1] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_TRUE(reshape_status == xnn_status_out_of_memory ||
              reshape_status == xnn_status_invalid_parameter);
}

TEST(FullyConnectedF16, NchwNativeAndSparseWeights) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  // Native FP16 weights with NCHW layout on 4D tensor.
  {
    Tensor<xnn_float16> filter({4, 8}, XnnExtraBytes);
    filter.fill(xnn_float16(0.0f));
    filter(0, 0) = xnn_float16(1.5f);
    filter(1, 3) = xnn_float16(-2.0f);
    filter(2, 5) = xnn_float16(0.5f);
    filter(3, 7) = xnn_float16(3.0f);
    Tensor<float> bias({4}, XnnExtraBytes);
    bias.fill(0.25f);

    SubgraphTester subgraph(4);
    subgraph.AddInputTensor(4, xnn_datatype_fp16, 0)
        .AddStaticTensor(filter.extents(), 1, filter.base())
        .AddStaticTensor(bias.extents(), 2, bias.base())
        .AddOutputTensor(4, xnn_datatype_fp16, 3)
        .AddFullyConnected(0, 1, 2, 3);
    subgraph.MutableValue(0)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;
    subgraph.MutableValue(3)->flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;

    const xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_success) {
      Tensor<xnn_float16> input({1, 2, 2, 8}, XnnExtraBytes);
      input.fill(xnn_float16(1.0f));
      Tensor<xnn_float16> output({1, 4, 2, 2});
      subgraph.ReshapeExternalTensor({1, 2, 2, 8}, input.base(), 0)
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

  // Sparse fully-connected rejects native FP16 filter with FP16 output.
  {
    xnn_subgraph_t subgraph = nullptr;
    ASSERT_EQ(xnn_status_success, xnn_create_subgraph(4, 0, &subgraph));
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
        subgraph, xnn_delete_subgraph);

    uint32_t input_id = XNN_INVALID_VALUE_ID;
    const size_t input_dims[2] = {1, 4};
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(
                  subgraph, xnn_datatype_fp16, 2, input_dims, nullptr, 0,
                  XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));
    uint32_t filter_id = XNN_INVALID_VALUE_ID;
    const size_t filter_dims[2] = {2, 4};
    Tensor<xnn_float16> filter({2, 4}, XnnExtraBytes);
    filter.fill(xnn_float16(0.0f));
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(subgraph, xnn_datatype_fp16, 2,
                                      filter_dims, filter.base(),
                                      XNN_INVALID_VALUE_ID, 0, &filter_id));
    uint32_t output_id = XNN_INVALID_VALUE_ID;
    const size_t output_dims[2] = {1, 2};
    ASSERT_EQ(xnn_status_success,
              xnn_define_tensor_value(
                  subgraph, xnn_datatype_fp16, 2, output_dims, nullptr, 1,
                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));
    EXPECT_EQ(xnn_status_unsupported_parameter,
              xnn_define_fully_connected_sparse(
                  subgraph, -std::numeric_limits<float>::infinity(),
                  std::numeric_limits<float>::infinity(), input_id, filter_id,
                  XNN_INVALID_VALUE_ID, output_id, /*flags=*/0));
  }
}

TEST(FullyConnectedF16, WeightsUsedByAnotherNodeWithForceFp16) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  Tensor<float> filter({2, 4}, XnnExtraBytes);
  filter.fill(1.0f);
  Tensor<float> bias({2}, XnnExtraBytes);
  bias.fill(0.5f);

  SubgraphTester subgraph(6);
  subgraph.AddInputTensorF32({1, 4}, 0)
      .AddStaticTensor(filter.extents(), 1, filter.base())
      .AddStaticTensor(bias.extents(), 2, bias.base())
      .AddOutputTensorF32({1, 2}, 3)
      .AddInputTensorF32({2, 4}, 4)
      .AddOutputTensorF32({2, 4}, 5)
      .AddFullyConnected(0, 1, 2, 3)
      .AddSubtract(1, 4, 5);

  xnn_status status = subgraph.CreateRuntime(nullptr, nullptr, nullptr,
                                             XNN_FLAG_FORCE_FP16_INFERENCE);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(status, xnn_status_success);

  Tensor<float> input({1, 4}, XnnExtraBytes);
  input.fill(2.0f);
  Tensor<float> sub_input({2, 4}, XnnExtraBytes);
  sub_input.fill(0.25f);
  Tensor<float> fc_output({1, 2});
  Tensor<float> sub_output({2, 4});
  subgraph.ReshapeExternalTensor({1, 4}, input.base(), 0)
      .ReshapeExternalTensor({2, 4}, sub_input.base(), 4)
      .ReshapeRuntime()
      .SetupExternalTensor(fc_output.base(), 3)
      .SetupExternalTensor(sub_output.base(), 5)
      .SetupRuntime()
      .InvokeRuntime();

  EXPECT_NEAR(fc_output(0, 0), 8.5f, 0.1f);
  EXPECT_NEAR(fc_output(0, 1), 8.5f, 0.1f);
  EXPECT_NEAR(sub_output(0, 0), 0.75f, 1e-2f);
}

TEST(FullyConnectedF16, Fp32WeightsWithPackedFp16BiasRejected) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == nullptr ||
      !xnn_is_f16_compatible_config(hardware_config)) {
    GTEST_SKIP();
  }

  Tensor<float> filter({2, 4}, XnnExtraBytes);
  filter.fill(1.0f);
  Tensor<float> bias({2}, XnnExtraBytes);
  bias.fill(0.5f);

  SubgraphTester subgraph(4);
  subgraph.AddInputTensor(2, xnn_datatype_fp16, 0)
      .AddStaticTensor(filter.extents(), 1, filter.base())
      .AddStaticTensor(bias.extents(), 2, bias.base(),
                       XNN_VALUE_FLAG_PACK_TO_FP16)
      .AddOutputTensor(2, xnn_datatype_fp16, 3)
      .AddFullyConnected(0, 1, 2, 3);

  EXPECT_EQ(subgraph.CreateRuntime(nullptr, nullptr, nullptr, /*flags=*/0),
            xnn_status_unsupported_parameter);
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
