// Copyright 2023 Google LLC
//
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/reference-utils.h"
#include "src/xnnpack/quantization.h"
#include "src/xnnpack/subgraph.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/quantization-helpers.h"
#include "test/subgraph/runtime-flags.h"
#include "test/subgraph/subgraph-tester.h"

namespace xnnpack {

using qcint8 = quantized<int8_t, channelwise>;

static constexpr size_t kQP8F32QC8WBMMOnSME2MThreshold = 32;

static bool UseQP8F32QC8WBMMOnSME2(uint64_t runtime_flags, size_t m) {
#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  return m > kQP8F32QC8WBMMOnSME2MThreshold &&
         (runtime_flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) == 0 &&
         (runtime_flags & XNN_FLAG_NO_INLINED_LHS_PACKING) == 0 &&
         hardware_config != nullptr &&
         (hardware_config->arch_flags & xnn_arch_arm_sme2) != 0 &&
         xnn_init_qp8_f32_qc8w_gemm_config() != nullptr;
#else
  (void)runtime_flags;
  (void)m;
  return false;
#endif
}

// Make input matrices of the given ranks, with random broadcasting, such that
// the result of batch matrix multiply of the two operands is `output_shape`.
template <typename Rng>
std::pair<std::vector<size_t>, std::vector<size_t>> random_broadcasted_inputs(
    Rng& rng, std::vector<size_t> output_shape, size_t a_rank, size_t b_rank) {
  // The logic here is a lot easier if the innermost dimension is first.
  std::reverse(output_shape.begin(), output_shape.end());
  std::vector<size_t> a_shape = output_shape;
  std::vector<size_t> b_shape = output_shape;
  std::bernoulli_distribution broadcast_dist(0.25);
  for (size_t i = 0; i + 2 < output_shape.size(); i++) {
    // We only want to broadcast one of the two inputs in this dimension,
    // which includes broadcasting due to smaller rank.
    if (broadcast_dist(rng) && i < b_rank) {
      a_shape[i] = 1;
    } else if (broadcast_dist(rng) && i < a_rank) {
      b_shape[i] = 1;
    }
  }
  a_shape.resize(a_rank);
  b_shape.resize(b_rank);
  std::reverse(a_shape.begin(), a_shape.end());
  std::reverse(b_shape.begin(), b_shape.end());
  return {a_shape, b_shape};
}

// Remove the leading `at` dimensions of `tensor`, leaving behind a rank 2
// tensor.
template <typename T>
Tensor<T> slice_batches(Tensor<T> tensor, std::vector<size_t> at) {
  const size_t num_batch_dims = tensor.rank() >= 2 ? tensor.rank() - 2 : 0;
  if (at.size() > num_batch_dims) {
    at.erase(at.begin(), at.begin() + (at.size() - num_batch_dims));
  }

  for (size_t idx : at) {
    const size_t i = tensor.extent(0) == 1 ? 0 : idx;
    tensor = tensor.slice(0, i, i + 1);
    std::vector<size_t> shape = tensor.shape();
    std::vector<size_t> strides = tensor.strides();
    shape.erase(shape.begin());
    strides.erase(strides.begin());
    tensor.set_shape(shape, strides);
  }
  return tensor;
}

template <typename InputA, typename InputB>
void ReferenceImpl(Tensor<InputA> input_a, Tensor<InputB> input_b,
                   const xnn_quantization_params& input_a_quantization,
                   int32_t input_b_zero_point, Tensor<float> input_b_scale,
                   Tensor<float> output) {
  assert(input_a.rank() == 2);
  assert(input_b.rank() == 2);
  assert(output.rank() == 2);
  assert(input_a.extent(0) == output.extent(0));
  assert(input_b.extent(1) == output.extent(1));
  assert(input_a.extent(1) == input_b.extent(0));

  for (size_t i = 0; i < output.extent(0); ++i) {
    for (size_t j = 0; j < output.extent(1); ++j) {
      double output_ij = 0.0;
      for (size_t k = 0; k < input_a.extent(1); ++k) {
        float a = dequantize(input_a(i, k), input_a_quantization);
        float b = dequantize(input_b(k, j), input_b_scale(k, j),
                             input_b_zero_point);
        output_ij += a * b;
      }
      output(i, j) = output_ij;
    }
  }
}



template <typename InputA, typename InputB>
Tensor<float> ReferenceImpl(Tensor<InputA> input_a, Tensor<InputB> input_b,
                            const xnn_quantization_params& input_a_quantization,
                            int32_t input_b_zero_point,
                            Tensor<float> input_b_scale, uint32_t flags) {
  if (flags & XNN_FLAG_TRANSPOSE_B) {
    input_b = input_b.transpose({input_b.rank() - 1, input_b.rank() - 2});
  }

  size_t a_m = input_a.extent(input_a.rank() - 2);
  size_t b_n = input_b.extent(input_b.rank() - 1);

  std::vector<size_t> a_shape = input_a.shape();
  std::vector<size_t> b_shape = input_b.shape();
  std::reverse(a_shape.begin(), a_shape.end());
  std::reverse(b_shape.begin(), b_shape.end());

  size_t output_rank = std::max(input_a.rank(), input_b.rank());
  std::vector<size_t> output_shape(output_rank);
  for (size_t i = 0; i < output_rank; i++) {
    output_shape[i] = std::max(i < a_shape.size() ? a_shape[i] : 1,
                               i < b_shape.size() ? b_shape[i] : 1);
  }
  std::reverse(output_shape.begin(), output_shape.end());
  output_shape[output_rank - 2] = a_m;
  output_shape[output_rank - 1] = b_n;
  Tensor<float> output(output_shape);
  std::vector<size_t> output_batches = output.shape();
  output_batches.pop_back();
  output_batches.pop_back();

  for (const auto& i : EnumerateIndices(output_batches)) {
    Tensor<InputA> a_i = slice_batches(input_a, i);
    Tensor<InputB> b_i = slice_batches(input_b, i);
    Tensor<float> b_scales_i = slice_batches(input_b_scale, i);
    Tensor<float> output_i = slice_batches(output, i);
    ReferenceImpl(a_i, b_i, input_a_quantization, input_b_zero_point,
                  b_scales_i, output_i);
  }

  return output;
}

template <typename InputA, typename InputB = InputA, typename Output = InputA>
void TestDynamicB(xnn_datatype convert_to = xnn_datatype_invalid,
                  uint64_t runtime_flags = xnn_test_runtime_flags()) {
  ReplicableRandomDevice rng;
  std::bernoulli_distribution flag_dist(0.5);
  std::bernoulli_distribution k_big_dist(0.33);
  std::uniform_int_distribution<> rank_dist{2, XNN_MAX_TENSOR_DIMS - 1};

  // To get good coverage without excessive cost, pick one of the M, N, K
  // dimensions to make very large.
  std::uniform_int_distribution<size_t> dim_dist{1, 10};
  std::uniform_int_distribution<size_t> big_dim_dist{1, 1000};

  const bool is_k_big = k_big_dist(rng);
  const size_t k = is_k_big ? big_dim_dist(rng) : dim_dist(rng);

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_quantization_params input_a_quantization = {0, 1.0f};
  xnn_quantization_params input_b_quantization = {0, 1.0f};
  xnn_quantization_params output_quantization = {0, 1.0f};

  const bool is_qs8_qs8 =
      std::is_same<InputA, InputB>::value &&
      std::is_same<InputA, xnnpack::quantized<int8_t>>::value;

  if (is_qs8_qs8) {
    input_a_quantization =
        random_quantization(xnn_datatype_of<InputA>(), rng, 0.001f, 2.0f);
    input_b_quantization =
        random_quantization(xnn_datatype_of<InputB>(), rng, 0.001f, 2.0f);
    // The output quantization is computed from the kernel size and input
    // quantization.
    output_quantization =
        CalculateGEMMQuantizationParams<InputA, InputB, Output>(
            k, input_a_quantization, input_b_quantization,
            /*bias_quantization=*/{0, 1.0f});
  }

  for (auto _ : FuzzTest(std::chrono::milliseconds(1000))) {
    size_t input_a_rank = rank_dist(rng);
    size_t input_b_rank = rank_dist(rng);
    size_t output_rank = std::max(input_a_rank, input_b_rank);

    uint32_t flags = 0;
    if (flag_dist(rng) &&
        !xnn_datatype_is_channelwise_quantized(xnn_datatype_of<InputB>())) {
      flags |= XNN_FLAG_TRANSPOSE_B;
    }
    if (flag_dist(rng)) {
      flags |= XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
    }

    SubgraphTester subgraph(3, runtime_flags);
    const uint32_t input_a_id = 0;
    const uint32_t input_b_id = 1;
    const uint32_t output_id = 2;
    uint32_t bmm_input_a_id = input_a_id;

    subgraph.AddInputTensor(input_a_rank, xnn_datatype_of<InputA>(),
                            input_a_quantization, input_a_id);

    if (convert_to != xnn_datatype_invalid) {
      subgraph.AddInternalDynamicallyQuantizedTensor(
          input_a_rank, convert_to, /*num_nonbatch_dims=*/1, &bmm_input_a_id);
      subgraph.AddConvert(input_a_id, bmm_input_a_id);
    }

    Tensor<float> b_scales;
    Tensor<InputB> input_b;
    std::vector<size_t> channelwise_b_shape;
    bool is_channelwise_n_big = false;
    if (xnn_datatype_is_channelwise_quantized(xnn_datatype_of<InputB>())) {
      channelwise_b_shape = random_shape(rng, input_b_rank, 1, 4);
      channelwise_b_shape[input_b_rank - 2] = k;
      is_channelwise_n_big = !is_k_big && (rng() % 2 == 1);
      channelwise_b_shape[input_b_rank - 1] =
          is_channelwise_n_big ? big_dim_dist(rng) : dim_dist(rng);  // n

      // Add enough broadcast dimensions to b.
      for (size_t i = 0; i + 2 < output_rank; ++i) {
        if (i >= input_b_rank) {
          channelwise_b_shape.insert(channelwise_b_shape.begin(), 1);
          input_b_rank++;
        }
      }

      if (flags & XNN_FLAG_TRANSPOSE_B) {
        std::swap(channelwise_b_shape[input_b_rank - 1],
                  channelwise_b_shape[input_b_rank - 2]);
      }

      input_b = Tensor<InputB>({channelwise_b_shape});
      auto input_b_gen =
          MakeDatatypeGenerator(InputB(), /*symmetric_range=*/true);
      input_b.generate([&]() { return input_b_gen(rng); });

      std::vector<size_t> scales_shape = input_b.shape();
      scales_shape[input_b.rank() - 2] = 1;
      std::uniform_real_distribution<float> b_scale_dist(
          0.001f, input_b_quantization.scale);
      b_scales = Tensor<float>({scales_shape});
      b_scales.generate([&]() { return b_scale_dist(rng); });
    } else {
      b_scales = Tensor<float>({1, 1});
      b_scales.fill(input_b_quantization.scale);
    }
    broadcast_extent_1(b_scales);

    if (xnn_datatype_is_channelwise_quantized(xnn_datatype_of<InputB>())) {
      subgraph.AddDynamicChannelwiseQuantizedTensor(
          input_b.shape(), input_b.shape().size() - 1,
          xnn_datatype_of<InputB>(), b_scales.data(), input_b_id,
          /*data=*/nullptr);
    } else {
      subgraph.AddInputTensor(input_b_rank, xnn_datatype_of<InputB>(),
                              input_b_quantization, input_b_id);
    }

    subgraph.AddOutputTensor(output_rank, xnn_datatype_of<Output>(),
                             output_quantization, output_id)
            .AddBatchMatrixMultiply(bmm_input_a_id, input_b_id, output_id,
                                    flags);

    xnn_status status =
        subgraph.CreateRuntime(/*threadpool=*/nullptr, runtime_flags);
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }

    // Run the subgraph twice, with a different input/output shape each time.
    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> output_shape = random_shape(rng, output_rank, 1, 4);
      std::vector<size_t> a_shape, b_shape;
      std::tie(a_shape, b_shape) = random_broadcasted_inputs(
          rng, output_shape, input_a_rank, input_b_rank);

      if (xnn_datatype_is_channelwise_quantized(xnn_datatype_of<InputB>())) {
        b_shape = channelwise_b_shape;
        a_shape = random_shape(rng, input_a_rank, 1, 4);
        a_shape[input_a_rank - 2] = (!is_k_big && !is_channelwise_n_big)
                                        ? big_dim_dist(rng)
                                        : dim_dist(rng);

        // Copy the batch dimensions from right to left.
        const size_t num_batch_dims =
            std::min(a_shape.size(), b_shape.size()) - 2;
        std::copy_n(b_shape.rbegin() + 2, num_batch_dims, a_shape.rbegin() + 2);
      } else {
        size_t mn[] = {dim_dist(rng), dim_dist(rng)};
        if (!is_k_big) {
          mn[rng() % 2] = big_dim_dist(rng);
        }

        a_shape[input_a_rank - 2] = mn[0];
        b_shape[input_b_rank - 2] = k;
        b_shape[input_b_rank - 1] = mn[1];

        if (flags & XNN_FLAG_TRANSPOSE_B) {
          std::swap(b_shape[input_b_rank - 1], b_shape[input_b_rank - 2]);
        }

        input_b = Tensor<InputB>({b_shape});
        auto input_b_gen =
            MakeDatatypeGenerator(InputB(), /*symmetric_range=*/true);
        input_b.generate([&]() { return input_b_gen(rng); });
      }

      a_shape[input_a_rank - 1] = k;
      Tensor<InputA> input_a(a_shape, XnnExtraBytes);
      auto input_a_gen = MakeDatatypeGenerator(InputA());
      input_a.generate([&]() { return input_a_gen(rng); });

      if (convert_to != xnn_datatype_invalid) {
        std::vector<size_t> input_batches = input_a.shape();
        input_batches.pop_back();
        for (const auto& i : EnumerateIndices(input_batches)) {
          FakeDynamicQuantize(input_a.slice_leading(i), convert_to);
        }
      }
      broadcast_extent_1(input_a);
      broadcast_extent_1(input_b);

      Tensor<float> expected = ReferenceImpl(
          input_a, input_b, input_a_quantization,
          input_b_quantization.zero_point, b_scales, flags);

      subgraph.ReshapeExternalTensor(a_shape, input_a.base(), input_a_id)
          .ReshapeExternalTensor(b_shape, input_b.base(), input_b_id)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(output_id), expected.shape())
          << "a_shape=" << index_to_string(a_shape)
          << ", b_shape=" << index_to_string(b_shape);

      // Run subgraph
      Tensor<Output> output(expected.shape());
      subgraph.SetupExternalTensor(output.base(), output_id)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      ASSERT_EQ(expected.shape(), output.shape());
      if (xnn_datatype_is_quantized(xnn_datatype_of<Output>())) {
        const float tolerance = 1.0f;
        for (const auto& i : EnumerateIndices(output.shape())) {
          ASSERT_NEAR(
              quantize<Output>(expected(i), output_quantization), output(i),
              tolerance)
              << "i=" << index_to_string(i)
              << ", a_shape=" << index_to_string(a_shape)
              << ", b_shape=" << index_to_string(b_shape)
              << ", output_shape=" << index_to_string(expected.shape());
        }
      } else {
        const float max_a = MaxDatatype(InputA());
        const float max_b = MaxDatatype(InputB()) * input_b_quantization.scale;
        const float tolerance = xnnpack::epsilon(xnn_datatype_of<Output>()) *
                                k * max_a * max_b * 4.0f;

        for (const auto& i : EnumerateIndices(output.shape())) {
          ASSERT_NEAR(
              static_cast<float>(output(i)), expected(i), tolerance)
              << "i=" << index_to_string(i)
              << ", a_shape=" << index_to_string(a_shape)
              << ", b_shape=" << index_to_string(b_shape)
              << ", output_shape=" << index_to_string(expected.shape());
        }
      }
    }
  }
}

TEST(BatchMatrixMultiplyF16, dynamic_b) { TestDynamicB<xnn_float16>(); }
TEST(BatchMatrixMultiplyF32, dynamic_b) { TestDynamicB<float>(); }
TEST(BatchMatrixMultiplyBF16F32, dynamic_b) {
  TestDynamicB<xnn_bfloat16, xnn_bfloat16, float>();
}
TEST(BatchMatrixMultiplyQS8, dynamic_b) {
  TestDynamicB<xnnpack::quantized<int8_t>>();
}

TEST(BatchMatrixMultiplyQD8F32, dynamic_b) {
  TestDynamicB<float, qcint8>(/*convert_to=*/xnn_datatype_qdint8);
}

TEST(BatchMatrixMultiplyQD8F32, dont_inline_lhs_dynamic_b) {
  TestDynamicB<float, qcint8>(/*convert_to=*/xnn_datatype_qdint8,
                              /*runtime_flags=*/xnn_test_runtime_flags() |
                                XNN_FLAG_NO_INLINED_LHS_PACKING);
}

#ifndef XNNPACK_USE_YNNPACK
TEST(BatchMatrixMultiplyF32QC8W, dynamic_b) {
  TestDynamicB<float, qcint8>();
}

TEST(BatchMatrixMultiplyF32QC8W, dont_inline_lhs_dynamic_b) {
  TestDynamicB<float, qcint8>(/*convert_to=*/xnn_datatype_invalid,
                              /*runtime_flags=*/xnn_test_runtime_flags() |
                                XNN_FLAG_NO_INLINED_LHS_PACKING);
}

static void TestQP8F32QC8WBMMSelection(size_t m, uint32_t optimization_flags,
                                       bool expect_qp8,
                                       bool transpose_a = false) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (expect_qp8 &&
      !UseQP8F32QC8WBMMOnSME2(optimization_flags, m)) {
    GTEST_SKIP() << "QP8 F32 QC8W SME2 BMM is not available";
  }

  constexpr uint32_t input_a_id = 0;
  constexpr uint32_t input_b_id = 1;
  constexpr uint32_t output_id = 2;
  constexpr size_t k = 64;
  constexpr size_t n = 32;
  std::vector<float> input_b_scale(n, 1.0f);
  const std::vector<size_t> input_a_shape =
      transpose_a ? std::vector<size_t>{1, k, m}
                  : std::vector<size_t>{1, m, k};
  const uint32_t flags = transpose_a ? XNN_FLAG_TRANSPOSE_A : 0;

  SubgraphTester subgraph(/*external_value_ids=*/3);
  subgraph
      .AddInputTensorF32(input_a_shape, input_a_id)
      .AddStaticTensorQS8({1, k, n}, /*channel_dim=*/2,
                          TensorType::kDense, input_b_scale.data(), input_b_id)
      .AddOutputTensor({1, m, n}, xnn_datatype_fp32, output_id)
      .AddBatchMatrixMultiply(input_a_id, input_b_id, output_id, flags)
      .Optimize(optimization_flags);

  ASSERT_EQ(subgraph.NumNodes(), 1);
  const struct xnn_node* bmm_node = subgraph.Node(0);
  ASSERT_EQ(bmm_node->type, xnn_node_type_batch_matrix_multiply);
  if (expect_qp8) {
    EXPECT_EQ(bmm_node->packed_input_datatype, xnn_datatype_qpint8);
    EXPECT_NE(bmm_node->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
  } else {
    EXPECT_EQ(bmm_node->packed_input_datatype, xnn_datatype_invalid);
    EXPECT_EQ(bmm_node->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
  }
}

TEST(BatchMatrixMultiplyQP8F32QC8W,
     default_uses_f32_fallback_at_m_threshold) {
  TestQP8F32QC8WBMMSelection(
      /*m=*/kQP8F32QC8WBMMOnSME2MThreshold,
      /*optimization_flags=*/0,
      /*expect_qp8=*/false);
}

TEST(BatchMatrixMultiplyQP8F32QC8W,
     default_selects_sme2_above_m_threshold_when_available) {
  constexpr size_t m = kQP8F32QC8WBMMOnSME2MThreshold + 1;
  TestQP8F32QC8WBMMSelection(
      m, /*optimization_flags=*/0,
      /*expect_qp8=*/UseQP8F32QC8WBMMOnSME2(/*runtime_flags=*/0, m));
}

TEST(BatchMatrixMultiplyQP8F32QC8W,
     transposed_a_uses_f32_fallback_at_m_threshold) {
  TestQP8F32QC8WBMMSelection(
      /*m=*/kQP8F32QC8WBMMOnSME2MThreshold,
      /*optimization_flags=*/0, /*expect_qp8=*/false,
      /*transpose_a=*/true);
}

TEST(BatchMatrixMultiplyQP8F32QC8W,
     transposed_a_selects_sme2_above_m_threshold_when_available) {
  constexpr size_t m = kQP8F32QC8WBMMOnSME2MThreshold + 1;
  TestQP8F32QC8WBMMSelection(
      m, /*optimization_flags=*/0,
      /*expect_qp8=*/UseQP8F32QC8WBMMOnSME2(/*runtime_flags=*/0, m),
      /*transpose_a=*/true);
}

TEST(BatchMatrixMultiplyQP8F32QC8W, no_inline_lhs_packing_uses_f32_fallback) {
  TestQP8F32QC8WBMMSelection(
      /*m=*/kQP8F32QC8WBMMOnSME2MThreshold + 1,
      /*optimization_flags=*/XNN_FLAG_NO_INLINED_LHS_PACKING,
      /*expect_qp8=*/false);
}

TEST(BatchMatrixMultiplyQP8F32QC8W,
     slow_consistent_arithmetic_uses_f32_fallback) {
  TestQP8F32QC8WBMMSelection(
      /*m=*/kQP8F32QC8WBMMOnSME2MThreshold + 1,
      /*optimization_flags=*/XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC,
      /*expect_qp8=*/false);
}

TEST(BatchMatrixMultiplyQP8F32QC8W, non_prequantized_fp32_lhs_accuracy) {
  constexpr uint32_t input_a_id = 0;
  constexpr uint32_t input_b_id = 1;
  constexpr uint32_t output_id = 2;
  constexpr size_t batch = 1;
  constexpr size_t m = 64;
  constexpr size_t k = 256;
  constexpr size_t n = 64;
  constexpr uint32_t runtime_flags = 0;

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (!UseQP8F32QC8WBMMOnSME2(runtime_flags, m)) {
    GTEST_SKIP() << "QP8 F32 QC8W SME2 BMM is not available";
  }

  ReplicableRandomDevice rng;
  std::normal_distribution<float> input_dist(0.0f, 1.0f);
  std::uniform_real_distribution<float> scale_dist(0.001f, 0.05f);
  Tensor<float> input_a({batch, m, k}, XnnExtraBytes);
  input_a.generate([&]() { return input_dist(rng); });
  Tensor<qcint8> input_b({batch, k, n}, XnnExtraBytes);
  auto input_b_gen =
      MakeDatatypeGenerator(qcint8(), /*symmetric_range=*/true);
  input_b.generate([&]() { return input_b_gen(rng); });
  Tensor<float> input_b_scales({batch, 1, n});
  input_b_scales.generate([&]() { return scale_dist(rng); });

  const std::vector<size_t> output_shape = {batch, m, n};
  Tensor<float> fallback_output(output_shape);
  Tensor<float> sme2_output(output_shape);
  const auto run_bmm = [&](uint32_t flags, Tensor<float>& output) {
    SubgraphTester subgraph(/*external_value_ids=*/3);
    subgraph
        .AddInputTensor(input_a.shape(), input_a.base(), input_a_id)
        .AddStaticTensorQS8(
            input_b.shape(), /*channel_dim=*/2, TensorType::kDense,
            input_b_scales.base(), input_b_id, /*flags=*/0,
            reinterpret_cast<int8_t*>(input_b.data()))
        .AddOutputTensor(output.shape(), output.base(), output_id)
        .AddBatchMatrixMultiply(input_a_id, input_b_id, output_id);

    const xnn_status status =
        subgraph.CreateRuntime(/*threadpool=*/nullptr, flags);
    if (status != xnn_status_success) {
      return status;
    }
    return subgraph.ReshapeRuntime().SetupRuntime().InvokeRuntime();
  };

  ASSERT_EQ(xnn_status_success,
            run_bmm(/*flags=*/XNN_FLAG_NO_INLINED_LHS_PACKING,
                    fallback_output));
  ASSERT_EQ(xnn_status_success, run_bmm(runtime_flags, sme2_output));

  double squared_error = 0.0;
  double squared_reference = 0.0;
  for (const auto& i : EnumerateIndices(output_shape)) {
    const double reference_value = fallback_output(i);
    const double error = static_cast<double>(sme2_output(i)) - reference_value;
    squared_error += error * error;
    squared_reference += reference_value * reference_value;
  }
  ASSERT_GT(squared_reference, 0.0);
  EXPECT_LT(std::sqrt(squared_error / squared_reference), 0.02);
}
#endif  // XNNPACK_USE_YNNPACK

TEST(BatchMatrixMultiplyF16, dont_inline_lhs_dynamic_b) {
  TestDynamicB<xnn_float16>(
      /*convert_to=*/xnn_datatype_invalid,
      /*runtime_flags=*/xnn_test_runtime_flags() |
      XNN_FLAG_NO_INLINED_LHS_PACKING);
}
TEST(BatchMatrixMultiplyF32, dont_inline_lhs_dynamic_b) {
  TestDynamicB<float>(
      /*convert_to=*/xnn_datatype_invalid,
      /*runtime_flags=*/xnn_test_runtime_flags() |
                             XNN_FLAG_NO_INLINED_LHS_PACKING);
}
TEST(BatchMatrixMultiplyBF16F32, dont_inline_lhs_dynamic_b) {
  TestDynamicB<xnn_bfloat16, xnn_bfloat16, float>(
      /*convert_to=*/xnn_datatype_invalid,
      /*runtime_flags=*/xnn_test_runtime_flags() |
      XNN_FLAG_NO_INLINED_LHS_PACKING);
}

template <typename InputA, typename InputB, typename Output = InputA>
void TestStaticB(xnn_datatype convert_to = xnn_datatype_invalid,
                 uint64_t runtime_flags = xnn_test_runtime_flags()) {
  ReplicableRandomDevice rng;
  std::bernoulli_distribution flag_dist(0.5);
  std::uniform_int_distribution<> dim_dist{1, 100};
  std::uniform_int_distribution<> rank_dist{2, XNN_MAX_TENSOR_DIMS - 1};

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  for (auto _ : FuzzTest(std::chrono::milliseconds(1000))) {
    size_t input_a_rank = rank_dist(rng);
    size_t input_b_rank = rank_dist(rng);
    size_t output_rank = std::max(input_a_rank, input_b_rank);

    uint32_t flags = 0;
    if (flag_dist(rng)) {
      flags |= XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
    }

    const bool is_qs8_qs8 =
        std::is_same<InputA, InputB>::value &&
        std::is_same<InputA, xnnpack::quantized<int8_t>>::value;

    const uint32_t input_a_id = 0;
    const uint32_t input_b_id = 1;
    const uint32_t output_id = 2;
    uint32_t bmm_input_a_id = input_a_id;

    std::vector<size_t> b_shape = random_shape(rng, input_b_rank, 1, 4);
    b_shape[input_b_rank - 2] = dim_dist(rng);
    b_shape[input_b_rank - 1] = dim_dist(rng);
    Tensor<InputB> input_b(b_shape, XnnExtraBytes);
    auto input_b_gen =
        MakeDatatypeGenerator(InputB(), /*symmetric_range=*/true);
    input_b.generate([&]() { return input_b_gen(rng); });
    broadcast_extent_1(input_b);
    size_t k = input_b.extent(input_b_rank - 2);

    xnn_quantization_params input_a_quantization = {0, 1.0f};
    xnn_quantization_params input_b_quantization = {0, 1.0f};
    xnn_quantization_params output_quantization = {0, 1.0f};
    if (is_qs8_qs8) {
      input_a_quantization =
          random_quantization(xnn_datatype_of<InputA>(), rng, 0.001f, 2.0f);
      input_b_quantization =
          random_quantization(xnn_datatype_of<InputB>(), rng, 0.001f, 2.0f);
      // The output quantization is computed from the kernel size and input
      // quantization.
      output_quantization =
          CalculateGEMMQuantizationParams<InputA, InputB, Output>(
              k, input_a_quantization, input_b_quantization,
              /*bias_quantization=*/{0, 1.0f});
    }

    SubgraphTester subgraph(3);
    subgraph.AddInputTensor(input_a_rank, xnn_datatype_of<InputA>(),
                            input_a_quantization, input_a_id);

    if (convert_to != xnn_datatype_invalid) {
      subgraph.AddInternalDynamicallyQuantizedTensor(
          input_a_rank, convert_to, /*num_nonbatch_dims=*/1, &bmm_input_a_id);
      subgraph.AddConvert(input_a_id, bmm_input_a_id);
    }

    Tensor<float> b_scales;
    if (xnn_datatype_is_channelwise_quantized(xnn_datatype_of<InputB>())) {
      std::vector<size_t> scales_shape = input_b.shape();
      scales_shape[input_b.rank() - 2] = 1;
      std::uniform_real_distribution<float> b_scale_dist(
          0.001f, input_b_quantization.scale);
      b_scales = Tensor<float>({scales_shape});
      b_scales.generate([&]() { return b_scale_dist(rng); });
      subgraph.AddStaticTensorQS8(input_b.shape(), input_b.rank() - 1,
                                  TensorType::kDense, b_scales.base(),
                                  input_b_id, /*flags=*/0,
                                  reinterpret_cast<int8_t*>(input_b.data()));
    } else if (is_qs8_qs8) {
      b_scales = Tensor<float>({1, 1});
      b_scales.fill(input_b_quantization.scale);
      subgraph.AddStaticTensor(input_b.shape(), input_b_id, input_b.base(),
                               input_b_quantization);
    } else {
      b_scales = Tensor<float>({1, 1});
      b_scales.fill(1.0f);
      subgraph.AddStaticTensor(input_b.shape(), input_b_id, input_b.base());
    }
    broadcast_extent_1(b_scales);

    subgraph.AddOutputTensor(output_rank, xnn_datatype_of<Output>(),
                             output_quantization, output_id)
        .AddBatchMatrixMultiply(bmm_input_a_id, input_b_id, output_id, flags);
    xnn_status status =
        subgraph.CreateRuntime(/*threadpool=*/nullptr, runtime_flags);
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }

    // Run the subgraph twice, with a different input/output shape each time.
    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> output_shape = random_shape(rng, output_rank, 1, 4);
      std::copy(b_shape.begin(), b_shape.end(),
                output_shape.begin() + (output_shape.size() - b_shape.size()));
      std::vector<size_t> a_shape, dummy;
      std::tie(a_shape, dummy) = random_broadcasted_inputs(
          rng, output_shape, input_a_rank, input_b_rank);
      size_t m = dim_dist(rng);
      a_shape[input_a_rank - 2] = m;
      a_shape[input_a_rank - 1] = k;

      Tensor<InputA> input_a(a_shape, XnnExtraBytes);
      auto input_a_gen = MakeDatatypeGenerator(InputA());
      input_a.generate([&]() { return input_a_gen(rng); });
      if (convert_to != xnn_datatype_invalid) {
        // If we are dynamically quantizing, preprocess the data to have zero
        // error when it will be quantized, which allows us to use a much
        // smaller tolerance for error for testing purposes.
        std::vector<size_t> input_batches = input_a.shape();
        input_batches.pop_back();
        for (const auto& i : EnumerateIndices(input_batches)) {
          FakeDynamicQuantize(input_a.slice_leading(i), convert_to);
        }
      }
      broadcast_extent_1(input_a);

      Tensor<float> expected = ReferenceImpl(
          input_a, input_b, input_a_quantization,
          input_b_quantization.zero_point, b_scales, flags);

      subgraph.ReshapeExternalTensor(a_shape, input_a.base(), input_a_id)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(output_id), expected.shape())
          << "a_shape=" << index_to_string(a_shape)
          << ", b_shape=" << index_to_string(input_b.shape());

      // Run subgraph
      Tensor<Output> output(expected.shape());
      subgraph.SetupExternalTensor(output.base(), output_id)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      ASSERT_EQ(expected.shape(), output.shape());
      if (xnn_datatype_is_quantized(xnn_datatype_of<Output>())) {
        const float tolerance = 1.0f;

        for (const auto& i : EnumerateIndices(output.shape())) {
          ASSERT_NEAR(quantize<Output>(expected(i), output_quantization),
                      output(i), tolerance)
              << "i=" << index_to_string(i)
              << ", a_shape=" << index_to_string(a_shape)
              << ", b_shape=" << index_to_string(input_b.shape())
              << ", output_shape=" << index_to_string(expected.shape());
        }
      } else {
        const float max_a = MaxDatatype(InputA());
        const float max_b = MaxDatatype(InputB()) * input_b_quantization.scale;
        const float tolerance = xnnpack::epsilon(xnn_datatype_of<Output>()) *
                                k * max_a * max_b * 4.0f;

        for (const auto& i : EnumerateIndices(output.shape())) {
          ASSERT_NEAR(output(i), expected(i), tolerance)
              << "i=" << index_to_string(i)
              << ", a_shape=" << index_to_string(a_shape)
              << ", b_shape=" << index_to_string(input_b.shape())
              << ", output_shape=" << index_to_string(expected.shape());
        }
      }
    }
  }
}

TEST(BatchMatrixMultiplyF16, static_b) {
  TestStaticB<xnn_float16, xnn_float16>();
}
TEST(BatchMatrixMultiplyF32, static_b) { TestStaticB<float, float>(); }
TEST(BatchMatrixMultiplyBF16F32, static_b) {
  TestStaticB<xnn_bfloat16, xnn_bfloat16, float>();
}
TEST(BatchMatrixMultiplyQS8, static_b) {
  TestStaticB<xnnpack::quantized<int8_t>, xnnpack::quantized<int8_t>>();
}

TEST(BatchMatrixMultiplyF16, dont_inline_lhs_static_b) {
  TestStaticB<xnn_float16, xnn_float16>(
      /*convert_to=*/xnn_datatype_invalid,
      /*runtime_flags=*/xnn_test_runtime_flags() |
          XNN_FLAG_NO_INLINED_LHS_PACKING);
}
TEST(BatchMatrixMultiplyF32, dont_inline_lhs_static_b) {
  TestStaticB<float, float>(
      /*convert_to=*/xnn_datatype_invalid,
      /*runtime_flags=*/xnn_test_runtime_flags() |
          XNN_FLAG_NO_INLINED_LHS_PACKING);
}
TEST(BatchMatrixMultiplyBF16F32, dont_inline_lhs_static_b) {
  TestStaticB<xnn_bfloat16, xnn_bfloat16, float>(
      /*convert_to=*/xnn_datatype_invalid,
      /*runtime_flags=*/xnn_test_runtime_flags() |
          XNN_FLAG_NO_INLINED_LHS_PACKING);
}

TEST(BatchMatrixMultiplyQD8F32, static_b) {
  TestStaticB<float, qcint8>(/*convert_to=*/xnn_datatype_qdint8);
}

TEST(BatchMatrixMultiplyQD8F32, dont_inline_lhs_static_b) {
  TestStaticB<float, qcint8>(/*convert_to=*/xnn_datatype_qdint8,
                             /*runtime_flags=*/xnn_test_runtime_flags() |
                                XNN_FLAG_NO_INLINED_LHS_PACKING);
}

#ifndef XNNPACK_USE_YNNPACK
TEST(BatchMatrixMultiplyF32QC8W, static_b) {
  TestStaticB<float, qcint8>();
}

TEST(BatchMatrixMultiplyF32QC8W, dont_inline_lhs_static_b) {
  TestStaticB<float, qcint8>(/*convert_to=*/xnn_datatype_invalid,
                             /*runtime_flags=*/xnn_test_runtime_flags() |
                                XNN_FLAG_NO_INLINED_LHS_PACKING);
}
#endif  // XNNPACK_USE_YNNPACK

#ifndef XNNPACK_USE_YNNPACK
// Verifies the `bmm(a:f32, dequant(b:qint8):f32)` -> `bmm(a:f32, b:qcint8)`
// rewrite at the subgraph level.
TEST(BatchMatrixMultiplyDequantBmmRewrite, dynamic_b) {
  const uint32_t external_input_a = 0;
  const uint32_t external_input_b = 1;
  const uint32_t external_output = 2;
  uint32_t internal_b_f32 = XNN_INVALID_VALUE_ID;
  const uint32_t flags =
      xnn_test_runtime_flags() | XNN_FLAG_NO_INLINED_LHS_PACKING;
  SubgraphTester tester(/*external_value_ids=*/3, flags);
  tester.AddInputTensorF32({2, 3, 4}, external_input_a)
      .AddInputTensorQS8(/*zero_point=*/0, /*scale=*/0.125f, {2, 4, 5},
                         external_input_b)
      .AddInternalDynamicTensorF32({2, 4, 5}, &internal_b_f32)
      .AddOutputTensor({2, 3, 5}, xnn_datatype_fp32, external_output)
      .AddConvert(external_input_b, internal_b_f32)
      .AddBatchMatrixMultiply(external_input_a, internal_b_f32, external_output)
      .Optimize(flags);

  const xnn_node* bmm_node = nullptr;
  for (size_t i = 0; i < tester.NumNodes(); i++) {
    const xnn_node* n = tester.Node(i);
    if (n->type == xnn_node_type_batch_matrix_multiply) {
      bmm_node = n;
      break;
    }
  }
  ASSERT_NE(bmm_node, nullptr) << "bmm node missing after rewrite";
  const enum xnn_datatype a_dt = tester.Value(bmm_node->inputs[0])->datatype;
  ASSERT_EQ(a_dt, xnn_datatype_fp32)
      << "bmm input A should remain fp32, got " << a_dt;
  const xnn_value* b_qcint8 = tester.Value(bmm_node->inputs[1]);
  ASSERT_EQ(b_qcint8->datatype, xnn_datatype_qcint8)
      << "bmm input B should be rewritten to qcint8";
  // Channel dimension is set structurally by the rewrite; the per-channel
  // scale array is materialized later by the convert operator at reshape.
  ASSERT_EQ(b_qcint8->quantization.channel_dimension,
            b_qcint8->shape.num_dims - 1)
      << "qcint8 channel_dimension should track the bmm output dim";

  // The original dequant convert (qint8 -> f32) should be gone.
  for (size_t i = 0; i < tester.NumNodes(); i++) {
    const xnn_node* n = tester.Node(i);
    if (n->type == xnn_node_type_unary_elementwise &&
        n->unary_operator == xnn_unary_convert) {
      const xnn_value* in = tester.Value(n->inputs[0]);
      const xnn_value* out = tester.Value(n->outputs[0]);
      EXPECT_FALSE(in->datatype == xnn_datatype_qint8 &&
                   out->datatype == xnn_datatype_fp32)
          << "stale dequant(qint8 -> f32) survived rewrite";
    }
  }
}

TEST(BatchMatrixMultiplyDequantBmmRewrite,
     dynamic_b_large_m_uses_f32_without_packed_lhs) {
  const uint32_t external_input_a = 0;
  const uint32_t external_input_b = 1;
  const uint32_t external_output = 2;
  uint32_t internal_b_f32 = XNN_INVALID_VALUE_ID;
  const uint32_t flags =
      xnn_test_runtime_flags() | XNN_FLAG_NO_INLINED_LHS_PACKING;
  SubgraphTester tester(/*external_value_ids=*/3, flags);
  tester.AddInputTensorF32({2, 64, 4}, external_input_a)
      .AddInputTensorQS8(/*zero_point=*/0, /*scale=*/0.125f, {2, 4, 5},
                         external_input_b)
      .AddInternalDynamicTensorF32({2, 4, 5}, &internal_b_f32)
      .AddOutputTensor({2, 64, 5}, xnn_datatype_fp32, external_output)
      .AddConvert(external_input_b, internal_b_f32)
      .AddBatchMatrixMultiply(external_input_a, internal_b_f32, external_output)
      .Optimize(flags);

  const xnn_node* bmm_node = nullptr;
  for (size_t i = 0; i < tester.NumNodes(); i++) {
    const xnn_node* n = tester.Node(i);
    if (n->type == xnn_node_type_batch_matrix_multiply) {
      bmm_node = n;
      break;
    }
  }
  ASSERT_NE(bmm_node, nullptr) << "bmm node missing";
  const xnn_value* b_val = tester.Value(bmm_node->inputs[1]);
  EXPECT_EQ(b_val->datatype, xnn_datatype_qcint8);
  EXPECT_EQ(tester.Value(bmm_node->inputs[0])->datatype, xnn_datatype_fp32);
  EXPECT_EQ(bmm_node->packed_input_datatype, xnn_datatype_invalid);
}

TEST(BatchMatrixMultiplyDequantBmmRewrite,
     dynamic_b_at_m_threshold_keeps_f32_lhs) {
  const uint32_t external_input_a = 0;
  const uint32_t external_input_b = 1;
  const uint32_t external_output = 2;
  uint32_t internal_b_f32 = XNN_INVALID_VALUE_ID;
  constexpr uint32_t flags = 0;
  SubgraphTester tester(/*external_value_ids=*/3, flags);
  tester
      .AddInputTensorF32(
          {2, kQP8F32QC8WBMMOnSME2MThreshold, 4}, external_input_a)
      .AddInputTensorQS8(/*zero_point=*/0, /*scale=*/0.125f, {2, 4, 5},
                         external_input_b)
      .AddInternalDynamicTensorF32({2, 4, 5}, &internal_b_f32)
      .AddOutputTensor({2, kQP8F32QC8WBMMOnSME2MThreshold, 5},
                       xnn_datatype_fp32, external_output)
      .AddConvert(external_input_b, internal_b_f32)
      .AddBatchMatrixMultiply(external_input_a, internal_b_f32, external_output)
      .Optimize(flags);

  const xnn_node* bmm_node = nullptr;
  for (size_t i = 0; i < tester.NumNodes(); i++) {
    const xnn_node* n = tester.Node(i);
    if (n->type == xnn_node_type_batch_matrix_multiply) {
      bmm_node = n;
      break;
    }
  }
  ASSERT_NE(bmm_node, nullptr) << "bmm node missing";
  EXPECT_EQ(tester.Value(bmm_node->inputs[1])->datatype, xnn_datatype_qcint8);
  EXPECT_EQ(tester.Value(bmm_node->inputs[0])->datatype, xnn_datatype_fp32);
  EXPECT_NE(bmm_node->packed_input_datatype, xnn_datatype_qpint8);
}

TEST(BatchMatrixMultiplyDequantBmmRewrite,
     transposed_a_small_m_keeps_f32_lhs) {
  const uint32_t external_input_a = 0;
  const uint32_t external_input_b = 1;
  const uint32_t external_output = 2;
  uint32_t internal_b_f32 = XNN_INVALID_VALUE_ID;
  constexpr size_t m = 8;
  constexpr size_t k = 64;
  constexpr size_t n = 5;
  constexpr uint32_t flags = XNN_FLAG_TRANSPOSE_A;
  SubgraphTester tester(/*external_value_ids=*/3);
  tester.AddInputTensorF32({2, k, m}, external_input_a)
      .AddInputTensorQS8(/*zero_point=*/0, /*scale=*/0.125f, {2, k, n},
                         external_input_b)
      .AddInternalDynamicTensorF32({2, k, n}, &internal_b_f32)
      .AddOutputTensor({2, m, n}, xnn_datatype_fp32, external_output)
      .AddConvert(external_input_b, internal_b_f32)
      .AddBatchMatrixMultiply(external_input_a, internal_b_f32, external_output,
                              flags)
      .Optimize(/*optimization_flags=*/0);

  const xnn_node* bmm_node = nullptr;
  for (size_t i = 0; i < tester.NumNodes(); i++) {
    const xnn_node* candidate = tester.Node(i);
    if (candidate->type == xnn_node_type_batch_matrix_multiply) {
      bmm_node = candidate;
      break;
    }
  }
  ASSERT_NE(bmm_node, nullptr) << "bmm node missing";
  EXPECT_EQ(tester.Value(bmm_node->inputs[1])->datatype, xnn_datatype_qcint8);
  EXPECT_EQ(tester.Value(bmm_node->inputs[0])->datatype, xnn_datatype_fp32);
  EXPECT_NE(bmm_node->packed_input_datatype, xnn_datatype_qpint8);
}

TEST(BatchMatrixMultiplyDequantBmmRewrite,
     dynamic_b_large_m_rewritten_for_sme2_packed_lhs) {
  const uint32_t external_input_a = 0;
  const uint32_t external_input_b = 1;
  const uint32_t external_output = 2;
  uint32_t internal_b_f32 = XNN_INVALID_VALUE_ID;
  constexpr uint32_t flags = 0;
  SubgraphTester tester(/*external_value_ids=*/3, flags);
  tester.AddInputTensorF32({2, 64, 4}, external_input_a)
      .AddInputTensorQS8(/*zero_point=*/0, /*scale=*/0.125f, {2, 4, 5},
                         external_input_b)
      .AddInternalDynamicTensorF32({2, 4, 5}, &internal_b_f32)
      .AddOutputTensor({2, 64, 5}, xnn_datatype_fp32, external_output)
      .AddConvert(external_input_b, internal_b_f32)
      .AddBatchMatrixMultiply(external_input_a, internal_b_f32, external_output)
      .Optimize(flags);

  const xnn_node* bmm_node = nullptr;
  for (size_t i = 0; i < tester.NumNodes(); i++) {
    const xnn_node* n = tester.Node(i);
    if (n->type == xnn_node_type_batch_matrix_multiply) {
      bmm_node = n;
      break;
    }
  }
  ASSERT_NE(bmm_node, nullptr) << "bmm node missing";
  const xnn_value* b_val = tester.Value(bmm_node->inputs[1]);
  if (UseQP8F32QC8WBMMOnSME2(flags, /*m=*/64)) {
    EXPECT_EQ(b_val->datatype, xnn_datatype_qcint8);
    EXPECT_EQ(bmm_node->packed_input_datatype, xnn_datatype_qpint8);
    EXPECT_NE(bmm_node->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
  } else {
    EXPECT_EQ(b_val->datatype, xnn_datatype_qcint8);
    EXPECT_EQ(bmm_node->packed_input_datatype, xnn_datatype_invalid);
  }
}
#endif  // XNNPACK_USE_YNNPACK

#ifndef XNNPACK_USE_YNNPACK
// `xnn_define_batch_matrix_multiply` returns
// `xnn_status_unsupported_parameter` for well-formed requests that XNNPACK
// doesn't implement, and `xnn_status_invalid_parameter` for malformed ones.
class BatchMatrixMultiplyDefine : public ::testing::Test {
 protected:
  uint32_t DefineTensor(xnn_datatype datatype) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    tester_.AddInternalDynamicTensor({1, 2, 2}, datatype, &id);
    return id;
  }

  xnn_status DefineBatchMatrixMultiply(uint32_t input1_id, uint32_t input2_id,
                                       uint32_t output_id) {
    return xnn_define_batch_matrix_multiply(tester_.Subgraph(), input1_id,
                                            input2_id, output_id, /*flags=*/0);
  }

  SubgraphTester tester_{/*external_value_ids=*/0};
};

TEST_F(BatchMatrixMultiplyDefine, UnsupportedInput1Datatype) {
  const uint32_t input1_id = DefineTensor(xnn_datatype_int32);
  const uint32_t input2_id = DefineTensor(xnn_datatype_fp32);
  const uint32_t output_id = DefineTensor(xnn_datatype_fp32);
  EXPECT_EQ(DefineBatchMatrixMultiply(input1_id, input2_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(BatchMatrixMultiplyDefine, UnsupportedInput2Datatype) {
  const uint32_t input1_id = DefineTensor(xnn_datatype_fp32);
  const uint32_t input2_id = DefineTensor(xnn_datatype_int32);
  const uint32_t output_id = DefineTensor(xnn_datatype_fp32);
  EXPECT_EQ(DefineBatchMatrixMultiply(input1_id, input2_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(BatchMatrixMultiplyDefine, UnsupportedOutputDatatype) {
  const uint32_t input1_id = DefineTensor(xnn_datatype_fp32);
  const uint32_t input2_id = DefineTensor(xnn_datatype_fp32);
  const uint32_t output_id = DefineTensor(xnn_datatype_int32);
  EXPECT_EQ(DefineBatchMatrixMultiply(input1_id, input2_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(BatchMatrixMultiplyDefine, UnsupportedDatatypeCombination) {
  const uint32_t input1_id = DefineTensor(xnn_datatype_fp32);
  const uint32_t input2_id = DefineTensor(xnn_datatype_fp16);
  const uint32_t output_id = DefineTensor(xnn_datatype_fp32);
  EXPECT_EQ(DefineBatchMatrixMultiply(input1_id, input2_id, output_id),
            xnn_status_unsupported_parameter);
}

TEST_F(BatchMatrixMultiplyDefine, InvalidInput2Id) {
  const uint32_t input1_id = DefineTensor(xnn_datatype_fp32);
  const uint32_t output_id = DefineTensor(xnn_datatype_fp32);
  EXPECT_EQ(DefineBatchMatrixMultiply(input1_id, /*input2_id=*/100, output_id),
            xnn_status_invalid_parameter);
}

TEST(BatchMatrixMultiply, ReshapeOverflowInputAElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_a_id = XNN_INVALID_VALUE_ID;
  const size_t input_a_dims[3] = {1, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_a_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_a_id));

  uint32_t input_b_id = XNN_INVALID_VALUE_ID;
  const size_t input_b_dims[3] = {1, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_b_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_b_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[3] = {1, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_batch_matrix_multiply(
          subgraph, input_a_id, input_b_id, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_a_id].shape.num_dims = 3;
  runtime->values[input_a_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input_a_id].shape.dim[1] = 2;
  runtime->values[input_a_id].shape.dim[2] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(BatchMatrixMultiply, ReshapeOverflowInputBElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_a_id = XNN_INVALID_VALUE_ID;
  const size_t input_a_dims[3] = {1, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_a_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_a_id));

  uint32_t input_b_id = XNN_INVALID_VALUE_ID;
  const size_t input_b_dims[3] = {1, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_b_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_b_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[3] = {1, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_batch_matrix_multiply(
          subgraph, input_a_id, input_b_id, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_b_id].shape.num_dims = 3;
  runtime->values[input_b_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input_b_id].shape.dim[1] = 2;
  runtime->values[input_b_id].shape.dim[2] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(BatchMatrixMultiply, ReshapeOverflowOutputSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_a_id = XNN_INVALID_VALUE_ID;
  const size_t input_a_dims[3] = {1, 1, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_a_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_a_id));

  uint32_t input_b_id = XNN_INVALID_VALUE_ID;
  const size_t input_b_dims[3] = {1, 1, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_b_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_b_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[3] = {1, 1, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_batch_matrix_multiply(
          subgraph, input_a_id, input_b_id, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_a_id].shape.num_dims = 3;
  runtime->values[input_a_id].shape.dim[0] = (SIZE_MAX / 4) + 1;
  runtime->values[input_a_id].shape.dim[1] = 1;
  runtime->values[input_a_id].shape.dim[2] = 1;

  runtime->values[input_b_id].shape.num_dims = 3;
  runtime->values[input_b_id].shape.dim[0] = 1;
  runtime->values[input_b_id].shape.dim[1] = 1;
  runtime->values[input_b_id].shape.dim[2] = 1;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_TRUE(reshape_status == xnn_status_out_of_memory ||
              reshape_status == xnn_status_invalid_parameter);
}

TEST(BatchMatrixMultiply, CreateRuntimeConstWeightsAlignedSizeOverflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_a_id = XNN_INVALID_VALUE_ID;
  const size_t input_a_dims[3] = {1, 4, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_a_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_a_id));

  uint32_t input_b_id = XNN_INVALID_VALUE_ID;
  const size_t input_b_dims[3] = {SIZE_MAX / 72, 1, 8};
  const int8_t dummy_b_data = 0;
  float scale_b[8];
  std::fill(std::begin(scale_b), std::end(scale_b), 1.0f);
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_channelwise_quantized_tensor_value(
          subgraph, xnn_datatype_qcint8, scale_b, 3, /*channel_dim=*/2,
          input_b_dims, &dummy_b_data, /*external_id=*/1, /*flags=*/0,
          &input_b_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[3] = {1, 4, 8};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_batch_matrix_multiply(
          subgraph, input_a_id, input_b_id, output_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  EXPECT_EQ(xnn_status_out_of_memory, status);
}
TEST(BatchMatrixMultiplyF32, static_b_reshape_does_not_grow_workspace) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  const uint32_t input_a_id = 0;
  const uint32_t input_b_id = 1;
  const uint32_t output_id = 2;
  const std::vector<size_t> a_shape = {2, 67, 37};
  const std::vector<size_t> b_shape = {37, 19};
  Tensor<float> input_a(a_shape, XnnExtraBytes);
  input_a.fill(1.0f);
  Tensor<float> input_b(b_shape, XnnExtraBytes);
  input_b.fill(1.0f);

  xnn_workspace_t workspace = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_workspace(&workspace));
  std::unique_ptr<xnn_workspace, decltype(&xnn_release_workspace)>
      auto_workspace(workspace, xnn_release_workspace);

  SubgraphTester subgraph(3);
  subgraph
      .AddInputTensor(a_shape.size(), xnn_datatype_fp32,
                      xnn_quantization_params{0, 1.0f}, input_a_id)
      .AddStaticTensor(input_b.shape(), input_b_id, input_b.base())
      .AddOutputTensor(a_shape.size(), xnn_datatype_fp32,
                       xnn_quantization_params{0, 1.0f}, output_id)
      .AddBatchMatrixMultiply(input_a_id, input_b_id, output_id, /*flags=*/0);
  const xnn_status status = subgraph.CreateRuntime(
      /*weights_cache=*/nullptr, workspace, /*threadpool=*/nullptr,
      xnn_test_runtime_flags());
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);

  subgraph.ReshapeExternalTensor(a_shape, input_a.base(), input_a_id)
      .ReshapeRuntime();
  const size_t workspace_size = workspace->size;
  for (int i = 0; i < 4; ++i) {
    subgraph.ReshapeRuntime();
    ASSERT_EQ(workspace->size, workspace_size) << "reshape #" << i;
  }
}

#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
