/* Copyright 2025 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "litert/tensor/runners/xnnpack/runner.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "litert/tensor/arithmetic.h"
#include "litert/tensor/backends/xnnpack/arithmetic.h"
#include "litert/tensor/backends/xnnpack/conversion.h"
#include "litert/tensor/backends/xnnpack/graph.h"
#include "litert/tensor/buffer.h"
#include "litert/tensor/datatypes.h"
#include "litert/tensor/internal/graph.h"
#include "litert/tensor/runners/common_nnpack/runner_test_suite.h"
#include "litert/tensor/tensor.h"
#include "litert/tensor/utils/matchers.h"
#include <pthreadpool.h>

namespace litert::tensor {

struct XnnpackTestTraits {
  using Tag = XnnpackMixinTag;
  using Runner = XnnpackRunner;

  static constexpr uint32_t kFlagExternalInput = XNN_VALUE_FLAG_EXTERNAL_INPUT;
  static constexpr uint32_t kFlagExternalOutput =
      XNN_VALUE_FLAG_EXTERNAL_OUTPUT;

  static constexpr bool kSupportsConv2D = true;
  static constexpr bool kSupportsDepthwiseConv2D = true;
  static constexpr bool kSupportsTransposeConv2D = true;
  static constexpr bool kSupportsResize = true;
  static constexpr bool kSupportsSoftmaxBeta = false;
  // TODO(b/574438217): Enable once the XNNPACK backend is fixed. Its squeeze
  // freezes the dimensions it keeps, so reshaping the input fails in
  // `xnn_reshape_runtime`.
  static constexpr bool kSupportsSqueezeOfReshapedInput = false;
  // TODO(b/574438217): Enable once the XNNPACK backend rejects squeezing a
  // dimension whose extent isn't 1.
  static constexpr bool kRejectsInvalidSqueeze = false;
};

INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, NnpackRunnerTest, XnnpackTestTraits);

TEST(XnnpackRunnerTest, SoftmaxRejectsBetaNotEqualToOne) {
  Tensor<XnnpackMixinTag> input({.name = "input",
                                 .type = Type::kFP32,
                                 .shape = {2},
                                 .buffer = std::vector<float>{0.f, 0.f}});
  Tensor<XnnpackMixinTag> output = Softmax(input, /*beta=*/2.0f);

  auto runner = XnnpackRunner::Create({output});
  EXPECT_TRUE(absl::IsUnimplemented(runner.status()));
}

TEST(XnnpackRunnerTest, SharesWeightsCacheAndWorkspaceAcrossRunners) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  xnn_weights_cache_t raw_weights_cache = nullptr;
  ASSERT_EQ(xnn_create_weights_cache(&raw_weights_cache), xnn_status_success);
  std::unique_ptr<xnn_weights_cache_provider,
                  decltype(&xnn_delete_weights_cache)>
      weights_cache(raw_weights_cache, &xnn_delete_weights_cache);
  xnn_workspace_t raw_workspace = nullptr;
  ASSERT_EQ(xnn_create_workspace(&raw_workspace), xnn_status_success);
  std::unique_ptr<xnn_workspace, decltype(&xnn_release_workspace)> workspace(
      raw_workspace, &xnn_release_workspace);

  std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = weights});

  Tensor<XnnpackMixinTag> x_prefill(
      {.name = "x_prefill", .type = Type::kFP32, .shape = {2, 3}});
  Tensor<XnnpackMixinTag> y_prefill = FullyConnected(x_prefill, w);

  Tensor<XnnpackMixinTag> x_decode(
      {.name = "x_decode", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> y_decode = FullyConnected(x_decode, w);

  auto prefill_runner = XnnpackRunner::Create({y_prefill});
  ASSERT_TRUE(prefill_runner.ok());
  prefill_runner->SetWeightsCache(weights_cache.get());
  prefill_runner->SetWorkspace(workspace.get());
  ASSERT_TRUE(prefill_runner->PrepareRuntime().ok());

  auto decode_runner = XnnpackRunner::Create({y_decode});
  ASSERT_TRUE(decode_runner.ok());
  decode_runner->SetWeightsCache(weights_cache.get());
  decode_runner->SetWorkspace(workspace.get());
  ASSERT_TRUE(decode_runner->PrepareRuntime().ok());
  EXPECT_EQ(decode_runner->workspace(), workspace.get());
  ASSERT_EQ(xnn_finalize_weights_cache(
                weights_cache.get(), xnn_weights_cache_finalization_kind_soft),
            xnn_status_success);

  const std::vector<float> prefill_in = {1.0f, 0.0f, 2.0f, 0.5f, 1.0f, -1.0f};
  ASSERT_TRUE(prefill_runner->SetInput(x_prefill, prefill_in).ok());
  ASSERT_TRUE(prefill_runner->Run().ok());
  auto prefill_out = prefill_runner->ReadOutputAs<float>(y_prefill);
  ASSERT_TRUE(prefill_out.ok());
  ASSERT_EQ(prefill_out->size(), 4u);
  EXPECT_FLOAT_EQ(prefill_out->data()[0], 7.0f);
  EXPECT_FLOAT_EQ(prefill_out->data()[1], 16.0f);
  EXPECT_FLOAT_EQ(prefill_out->data()[2], -0.5f);
  EXPECT_FLOAT_EQ(prefill_out->data()[3], 1.0f);

  const std::vector<float> decode_in = {0.5f, 1.0f, -1.0f};
  ASSERT_TRUE(decode_runner->SetInput(x_decode, decode_in).ok());
  ASSERT_TRUE(decode_runner->Run().ok());
  auto decode_out = decode_runner->ReadOutputAs<float>(y_decode);
  ASSERT_TRUE(decode_out.ok());
  ASSERT_EQ(decode_out->size(), 2u);
  EXPECT_FLOAT_EQ(decode_out->data()[0], -0.5f);
  EXPECT_FLOAT_EQ(decode_out->data()[1], 1.0f);
}

TEST(XnnpackRunnerTest, ParseProfileStepRange) {
  using ::litert::tensor::xnnpack_runner_internal::ParseProfileStepRange;
  using ::litert::tensor::xnnpack_runner_internal::ProfileStepRange;
  constexpr size_t kMax = std::numeric_limits<size_t>::max();

  auto range_is = [](size_t first, size_t last) {
    return ::testing::Optional(::testing::AllOf(
        ::testing::Field(&ProfileStepRange::first, first),
        ::testing::Field(&ProfileStepRange::last, last)));
  };

  EXPECT_THAT(ParseProfileStepRange("1"), range_is(1, 1));
  EXPECT_THAT(ParseProfileStepRange("7"), range_is(7, 7));
  EXPECT_THAT(ParseProfileStepRange(" 2-5 "), range_is(2, 5));
  EXPECT_THAT(ParseProfileStepRange("3-3"), range_is(3, 3));
  EXPECT_THAT(ParseProfileStepRange("10-"), range_is(10, kMax));
  EXPECT_THAT(ParseProfileStepRange("all"), range_is(1, kMax));
  EXPECT_THAT(ParseProfileStepRange("ALL"), range_is(1, kMax));

  EXPECT_EQ(ParseProfileStepRange(""), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("0"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("0-4"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("5-2"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("-3"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("abc"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("2-x"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("1-2-3"), std::nullopt);
}

TEST(XnnpackRunnerTest, SharesNonOwningThreadpoolAndSkipsRedundantSetup) {
  std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)> pool(
      pthreadpool_create(/*threads_count=*/2), &pthreadpool_destroy);
  ASSERT_NE(pool, nullptr);

  const std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = weights});
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);

  auto runner1 = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner1.ok());
  ASSERT_TRUE(runner1->SetThreadpool(pool.get()).ok());
  EXPECT_EQ(runner1->threadpool(), pool.get());

  auto runner2 = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner2.ok());
  ASSERT_TRUE(runner2->SetThreadpool(pool.get()).ok());
  EXPECT_EQ(runner2->threadpool(), pool.get());

  std::vector<float> in1 = {1.0f, 0.0f, 2.0f};
  ASSERT_TRUE(runner1->SetInput(x, in1).ok());
  ASSERT_TRUE(runner1->Run().ok());
  EXPECT_EQ(runner1->setup_count(), 1u);
  auto out1 = runner1->ReadOutputAs<float>(y);
  ASSERT_TRUE(out1.ok());
  EXPECT_FLOAT_EQ(out1->data()[0], 7.0f);
  EXPECT_FLOAT_EQ(out1->data()[1], 16.0f);

  // Updating input data in place keeps pointers and shapes stable, so
  // `xnn_setup_runtime_v2` is skipped while updated values are observed.
  in1 = {0.5f, 1.0f, -1.0f};
  ASSERT_TRUE(runner1->SetInput(x, in1).ok());
  ASSERT_TRUE(runner1->Run().ok());
  EXPECT_EQ(runner1->setup_count(), 1u);
  out1 = runner1->ReadOutputAs<float>(y);
  ASSERT_TRUE(out1.ok());
  EXPECT_FLOAT_EQ(out1->data()[0], -0.5f);
  EXPECT_FLOAT_EQ(out1->data()[1], 1.0f);

  // Switching to a different input buffer pointer triggers re-setup.
  std::vector<float> in2 = {2.0f, 1.0f, 0.0f};
  ASSERT_TRUE(runner1->SetInput(x, in2).ok());
  ASSERT_TRUE(runner1->Run().ok());
  EXPECT_EQ(runner1->setup_count(), 2u);
  out1 = runner1->ReadOutputAs<float>(y);
  ASSERT_TRUE(out1.ok());
  EXPECT_FLOAT_EQ(out1->data()[0], 4.0f);
  EXPECT_FLOAT_EQ(out1->data()[1], 13.0f);

  // Second runner shares the same threadpool safely.
  ASSERT_TRUE(runner2->SetInput(x, in2).ok());
  ASSERT_TRUE(runner2->Run().ok());
}
TEST(XnnpackRunnerTest, ReleasesSubgraphAndPackedFcWeightsAfterCreateRuntime) {
  const std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::vector<float> bias = {0.5f, -0.5f};
  std::shared_ptr<Buffer> weight_buf =
      OwningCpuBuffer::Copy<Type::kFP32>(weights);
  std::weak_ptr<Buffer> weak_weight_buf = weight_buf;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  {
    Tensor<XnnpackMixinTag> w({.name = "w",
                               .type = Type::kFP32,
                               .shape = {2, 3},
                               .buffer = std::move(weight_buf)});
    Tensor<XnnpackMixinTag> b(
        {.name = "b", .type = Type::kFP32, .shape = {2}, .buffer = bias});
    y = Add(FullyConnected(x, w), b);
  }

  auto runner = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner.ok());
  ASSERT_TRUE(runner->PrepareRuntime().ok());
  // Release Tensor IR producers as runtime backends do post-compile.
  y.GetRaw().group->producer.reset();

  const auto& xnn_graph = static_cast<const XnnpackGraph&>(runner->graph());
  EXPECT_EQ(xnn_graph.GetSubgraph(), nullptr);
  EXPECT_TRUE(weak_weight_buf.expired());

  // Repeated invocations still produce exact results using packed weights and
  // retained non-packed constant `bias`.
  const std::vector<float> in = {1.0f, 0.0f, 2.0f};
  ASSERT_TRUE(runner->SetInput(x, in).ok());
  ASSERT_TRUE(runner->Run().ok());
  auto out = runner->ReadOutputAs<float>(y);
  ASSERT_TRUE(out.ok());
  EXPECT_FLOAT_EQ(out->data()[0], 7.5f);
  EXPECT_FLOAT_EQ(out->data()[1], 15.5f);
}

TEST(XnnpackRunnerTest, BlockwiseI4BiasedToZeroPoint8MatchesExplicitU4) {
  XnnpackBuildContext::ScopedForceBiasQb4wForTesting force_bias(true);
  constexpr int kOut = 2;
  constexpr int kIn = 32;
  constexpr int kBlockSize = 32;
  std::vector<int4_t> i4_packed(kOut * kIn / 2);
  std::vector<uint4_t> u4_packed(kOut * kIn / 2);
  // Exercise the full signed 4-bit range [-8, 7].
  for (int r = 0; r < kOut; ++r) {
    for (int c = 0; c < kIn; c += 2) {
      const int8_t q0 = static_cast<int8_t>(((r * 5 + c) % 16) - 8);
      const int8_t q1 = static_cast<int8_t>(((r * 5 + c + 1) % 16) - 8);
      const size_t idx = static_cast<size_t>(r * (kIn / 2) + c / 2);
      i4_packed[idx].a = q0;
      i4_packed[idx].b = q1;
      u4_packed[idx].a = q0 + 8;
      u4_packed[idx].b = q1 + 8;
    }
  }
  const std::vector<float> scales = {0.25f, 0.5f};

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kIn}});
  Tensor<XnnpackMixinTag> w_i4(
      {.name = "w_i4",
       .type = Type::kI4,
       .shape = {kOut, kIn},
       .buffer = i4_packed,
       .quantization = std::make_shared<BlockwiseQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{}, kBlockSize,
           /*quantized_dimension=*/0)});
  Tensor<XnnpackMixinTag> w_u4(
      {.name = "w_u4",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<BlockwiseQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{8}, kBlockSize,
           /*quantized_dimension=*/0)});

  Tensor<XnnpackMixinTag> y_i4 = FullyConnected(x, w_i4);
  Tensor<XnnpackMixinTag> y_u4 = FullyConnected(x, w_u4);

  auto r_i4 = XnnpackRunner::Create({y_i4});
  ASSERT_TRUE(r_i4.ok());
  const auto& g_i4 = static_cast<const XnnpackGraph&>(r_i4->graph());
  EXPECT_EQ(g_i4.biased_qb4w_buffers().size(), 1u);
  EXPECT_EQ(g_i4.weight_aliases().size(), 1u);

  auto r_u4 = XnnpackRunner::Create({y_u4});
  ASSERT_TRUE(r_u4.ok());

  std::vector<float> in(kIn);
  for (int c = 0; c < kIn; ++c) {
    in[c] = static_cast<float>(c - 16) * 0.1f;
  }
  ASSERT_TRUE(r_i4->SetInput(x, in).ok());
  ASSERT_TRUE(r_i4->Run().ok());
  // Biased buffer was released after packing into the runtime.
  EXPECT_TRUE(g_i4.biased_qb4w_buffers().empty());

  ASSERT_TRUE(r_u4->SetInput(x, in).ok());
  ASSERT_TRUE(r_u4->Run().ok());

  auto out_i4 = r_i4->ReadOutputAs<float>(y_i4);
  auto out_u4 = r_u4->ReadOutputAs<float>(y_u4);
  ASSERT_TRUE(out_i4.ok());
  ASSERT_TRUE(out_u4.ok());
  ASSERT_EQ(out_i4->size(), static_cast<size_t>(kOut));
  ASSERT_EQ(out_u4->size(), static_cast<size_t>(kOut));
  for (int r = 0; r < kOut; ++r) {
    EXPECT_NEAR(out_i4->data()[r], out_u4->data()[r], 1e-4f);
  }
}

TEST(XnnpackRunnerTest, PerChannelU4WithZeroPoint8MatchesReference) {
  constexpr int kOut = 2;
  constexpr int kIn = 16;
  std::vector<uint4_t> u4_packed(kOut * kIn / 2);
  std::vector<float> q(kOut * kIn);
  for (int i = 0; i < kOut * kIn; ++i) {
    q[i] = static_cast<float>((i * 7) % 16);  // Full unsigned range [0, 15].
  }
  for (size_t i = 0; i < u4_packed.size(); ++i) {
    u4_packed[i].a = static_cast<uint8_t>(q[2 * i]);
    u4_packed[i].b = static_cast<uint8_t>(q[2 * i + 1]);
  }
  const std::vector<float> scales = {0.25f, 0.5f};
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kIn}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{8},
           /*quantized_dimension=*/0)});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);

  auto runner = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner.ok()) << runner.status();
  std::vector<float> in(kIn);
  for (int c = 0; c < kIn; ++c) {
    in[c] = static_cast<float>(c - 8) * 0.125f;
  }
  ASSERT_TRUE(runner->SetInput(x, in).ok());
  ASSERT_TRUE(runner->Run().ok());
  auto out = runner->ReadOutputAs<float>(y);
  ASSERT_TRUE(out.ok());
  ASSERT_EQ(out->size(), static_cast<size_t>(kOut));
  for (int r = 0; r < kOut; ++r) {
    float expected = 0.0f;
    for (int c = 0; c < kIn; ++c) {
      expected += in[c] * scales[r] * (q[r * kIn + c] - 8.0f);
    }
    EXPECT_NEAR(out->data()[r], expected, 1e-3f) << "row " << r;
  }
}

TEST(XnnpackRunnerTest, PerChannelU4BatchMatMulWithZeroPoint8MatchesReference) {
  constexpr int kBatch = 2;
  constexpr int kOut = 2;
  constexpr int kIn = 16;
  std::vector<uint4_t> u4_packed(kOut * kIn / 2);
  std::vector<float> q(kOut * kIn);
  for (int i = 0; i < kOut * kIn; ++i) {
    q[i] = static_cast<float>((i * 5 + 3) % 16);
  }
  for (size_t i = 0; i < u4_packed.size(); ++i) {
    u4_packed[i].a = static_cast<uint8_t>(q[2 * i]);
    u4_packed[i].b = static_cast<uint8_t>(q[2 * i + 1]);
  }
  const std::vector<float> scales = {0.25f, 0.5f};
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kBatch, kIn}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{8},
           /*quantized_dimension=*/0)});
  Tensor<XnnpackMixinTag> y =
      BatchMatMul(x, w, /*adj_x=*/false, /*adj_y=*/true);

  auto runner = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner.ok()) << runner.status();
  std::vector<float> in(kBatch * kIn);
  for (int i = 0; i < kBatch * kIn; ++i) {
    in[i] = static_cast<float>(i - 16) * 0.125f;
  }
  ASSERT_TRUE(runner->SetInput(x, in).ok());
  ASSERT_TRUE(runner->Run().ok());
  auto out = runner->ReadOutputAs<float>(y);
  ASSERT_TRUE(out.ok());
  ASSERT_EQ(out->size(), static_cast<size_t>(kBatch * kOut));
  for (int b = 0; b < kBatch; ++b) {
    for (int r = 0; r < kOut; ++r) {
      float expected = 0.0f;
      for (int c = 0; c < kIn; ++c) {
        expected += in[b * kIn + c] * scales[r] * (q[r * kIn + c] - 8.0f);
      }
      EXPECT_NEAR(out->data()[b * kOut + r], expected, 2e-2f)
          << "batch " << b << " row " << r;
    }
  }
}

TEST(XnnpackRunnerTest, RejectsU4WeightsWithoutZeroPoint8) {
  constexpr int kOut = 2;
  constexpr int kIn = 32;
  const std::vector<uint4_t> u4_packed(kOut * kIn / 2, uint4_t{.a = 8, .b = 8});
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kIn}});
  Tensor<XnnpackMixinTag> w_pcq(
      {.name = "w_pcq",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{0.25f, 0.5f},
           /*zero_points=*/std::vector<int64_t>{},
           /*quantized_dimension=*/0)});
  Tensor<XnnpackMixinTag> w_bwq(
      {.name = "w_bwq",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.25f, 0.5f},
           /*zero_points=*/std::vector<int64_t>{}, /*block_size=*/32,
           /*quantized_dimension=*/0)});

  EXPECT_EQ(XnnpackRunner::Create({FullyConnected(x, w_pcq)}).status().code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(XnnpackRunner::Create({FullyConnected(x, w_bwq)}).status().code(),
            absl::StatusCode::kUnimplemented);
}

TEST(XnnpackRunnerTest, PrepareRuntimeEvictsPackedWeightsAndDeletesSubgraph) {
  std::weak_ptr<Buffer> weak_w;
  std::weak_ptr<Buffer> weak_b;
  std::weak_ptr<Buffer> weak_add;

  Tensor<XnnpackMixinTag> x({.name = "x", .type = Type::kFP32, .shape = {2, 3}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kFP32>(
        std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    std::shared_ptr<Buffer> b_buf =
        OwningCpuBuffer::Copy<Type::kFP32>(std::vector<float>{0.5f, -0.5f});
    std::shared_ptr<Buffer> add_buf =
        OwningCpuBuffer::Copy<Type::kFP32>(std::vector<float>{10.0f, 20.0f});
    weak_w = w_buf;
    weak_b = b_buf;
    weak_add = add_buf;

    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = w_buf});
    Tensor<XnnpackMixinTag> b(
        {.name = "b", .type = Type::kFP32, .shape = {2}, .buffer = b_buf});
    Tensor<XnnpackMixinTag> add_const({.name = "add_const",
                                       .type = Type::kFP32,
                                       .shape = {2},
                                       .buffer = add_buf});
    y = Add(FullyConnected(x, w, b), add_const);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  // Detach the output handle's IR DAG so only the runner can keep buffers
  // alive.
  y.GetRaw().group->producer.reset();

  EXPECT_EQ(static_cast<const XnnpackGraph&>(runner.graph()).GetSubgraph(),
            nullptr);
  EXPECT_TRUE(weak_w.expired());
  EXPECT_TRUE(weak_b.expired());
  // `add_const` is read directly during `xnn_invoke_runtime` and stays pinned.
  EXPECT_FALSE(weak_add.expired());

  const std::vector<float> in1 = {1.0f, 0.0f, 2.0f, 0.5f, 1.0f, -1.0f};
  ASSERT_THAT(runner.SetInput(x, in1), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(
      runner.ReadOutputAs<float>(y),
      absl_testing::IsOkAndHolds(testing::Pointwise(
          testing::FloatEq(), {17.5f, 35.5f, 10.0f, 20.5f})));

  // Reshape to a larger batch and run again to ensure `xnn_reshape_runtime`
  // (including memory replanning) and `xnn_setup_runtime_v2` never touch
  // evicted weight pointers.
  const std::vector<float> in2 = {0.5f, 1.0f, -1.0f, 1.0f, 0.0f, 2.0f,
                                  0.0f, 1.0f, 0.0f};
  ASSERT_THAT(runner.ReshapeInput(x, {3, 3}), IsOk());
  ASSERT_THAT(runner.SetInput(x, in2), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(),
                  {10.0f, 20.5f, 17.5f, 35.5f, 12.5f, 24.5f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeKeepsWeightSharedWithNonPackingOp) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x({.name = "x", .type = Type::kFP32, .shape = {2, 2}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kFP32>(
        std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 2}, .buffer = w_buf});
    y = Add(FullyConnected(x, w), w);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_FALSE(weak_w.expired());

  const std::vector<float> in = {1.0f, 0.0f, 0.0f, 1.0f};
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(), {2.0f, 5.0f, 5.0f, 8.0f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeKeepsStaticWeightsWithDynamicBias) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> b({.name = "b", .type = Type::kFP32, .shape = {2}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kFP32>(
        std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = w_buf});
    y = FullyConnected(x, w, b);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  // XNNPACK reads the weights at setup time when the bias is dynamic.
  EXPECT_FALSE(weak_w.expired());

  const std::vector<float> x_data = {1.0f, 0.0f, 2.0f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  const std::vector<float> b_data = {0.5f, -0.5f};
  ASSERT_THAT(runner.SetInput(b, b_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(
                  testing::Pointwise(testing::FloatEq(), {7.5f, 15.5f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeKeepsWeightsWithExternalOutputBias) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> b = TensorHandle::Invalid();
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kFP32>(
        std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = w_buf});
    b = Tensor<XnnpackMixinTag>({.name = "b",
                                 .type = Type::kFP32,
                                 .shape = {2},
                                 .buffer = std::vector<float>{0.5f, -0.5f}});
    y = FullyConnected(x, w, b);
    // An external output is defined without data, so XNNPACK sees a dynamic
    // bias and reads the weights at setup time.
    return XnnpackRunner::Create({y, b});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_FALSE(weak_w.expired());
}

TEST(XnnpackRunnerTest, PrepareRuntimeEvictsConv2DFilterAndBias) {
  std::weak_ptr<Buffer> weak_filter;
  std::weak_ptr<Buffer> weak_bias;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2, 2, 1}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> filter_buf =
        OwningCpuBuffer::Copy<Type::kFP32>(std::vector<float>{2.0f, 3.0f});
    std::shared_ptr<Buffer> bias_buf =
        OwningCpuBuffer::Copy<Type::kFP32>(std::vector<float>{1.0f, -1.0f});
    weak_filter = filter_buf;
    weak_bias = bias_buf;
    Tensor<XnnpackMixinTag> filter({.name = "filter",
                                    .type = Type::kFP32,
                                    .shape = {2, 1, 1, 1},
                                    .buffer = filter_buf});
    Tensor<XnnpackMixinTag> bias({.name = "bias",
                                  .type = Type::kFP32,
                                  .shape = {2},
                                  .buffer = bias_buf});
    y = Conv2D(x, filter, bias, /*stride_h=*/1, /*stride_w=*/1,
               /*padding=*/kPaddingValid);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(weak_filter.expired());
  EXPECT_TRUE(weak_bias.expired());

  const std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(),
                  {3.0f, 2.0f, 5.0f, 5.0f, 7.0f, 8.0f, 9.0f, 11.0f})));
}

TEST(XnnpackRunnerTest,
     PrepareRuntimeEvictsBatchMatMulLoweredToFullyConnected) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 4}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    // Channelwise int8 weights with scales 0.5 and 0.25, i.e. all ones.
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kI8>(
        std::vector<int8_t>{2, 2, 2, 2, 4, 4, 4, 4});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w",
         .type = Type::kI8,
         .shape = {2, 4},
         .buffer = w_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f, 0.25f}, ZeroPoints::Int({0, 0}),
             /*quantized_dimension=*/0)});
    y = BatchMatMul(x, w, /*adj_x=*/false, /*adj_y=*/true);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(weak_w.expired());

  const std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  // The input is dynamically quantized to int8, hence the loose tolerance.
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatNear(0.1f), {10.0f, 10.0f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeEvictsDequantizedBuffersOfPackedWeights) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    // Per-tensor int8 weights, defined with a scale vector in
    // `dequantized_buffers()`.
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kI8>(
        std::vector<int8_t>{2, 4, 6, -2, -4, -6});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w",
         .type = Type::kI8,
         .shape = {2, 3},
         .buffer = w_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f}, ZeroPoints::Int({0}),
             /*quantized_dimension=*/0)});
    y = FullyConnected(x, w);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(weak_w.expired());
  EXPECT_THAT(runner.graph().dequantized_buffers(), testing::IsEmpty());

  const std::vector<float> x_data = {1.0f, 0.0f, 2.0f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  // The input is dynamically quantized to int8, hence the loose tolerance.
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(
                  testing::Pointwise(testing::FloatNear(0.1f), {7.0f, -7.0f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeKeepsDequantizedBuffersReadAtRuntime) {
  std::weak_ptr<Buffer> weak_packed_w;
  std::weak_ptr<Buffer> weak_read_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> b({.name = "b", .type = Type::kFP32, .shape = {2}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    // Per-tensor weights, packed: their scale vector is released.
    std::shared_ptr<Buffer> packed_w_buf = OwningCpuBuffer::Copy<Type::kI8>(
        std::vector<int8_t>{2, 4, 6, -2, -4, -6});
    // Per-channel zero points: dequantized to {1, 2, 3, 1, 2, 3} into
    // `dequantized_buffers()` and read at setup time because of the dynamic
    // bias.
    std::shared_ptr<Buffer> read_w_buf = OwningCpuBuffer::Copy<Type::kI8>(
        std::vector<int8_t>{3, 5, 7, 6, 10, 14});
    weak_packed_w = packed_w_buf;
    weak_read_w = read_w_buf;
    Tensor<XnnpackMixinTag> packed_w(
        {.name = "packed_w",
         .type = Type::kI8,
         .shape = {2, 3},
         .buffer = packed_w_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f}, ZeroPoints::Int({0}),
             /*quantized_dimension=*/0)});
    Tensor<XnnpackMixinTag> read_w(
        {.name = "read_w",
         .type = Type::kI8,
         .shape = {2, 3},
         .buffer = read_w_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f, 0.25f}, ZeroPoints::Int({1, 2}),
             /*quantized_dimension=*/0)});
    y = Add(FullyConnected(x, packed_w), FullyConnected(x, read_w, b));
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(weak_packed_w.expired());
  EXPECT_FALSE(weak_read_w.expired());
  EXPECT_THAT(runner.graph().dequantized_buffers(),
              testing::UnorderedElementsAre(
                  testing::IsEmpty(),
                  testing::ElementsAre(1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f)));

  const std::vector<float> x_data = {1.0f, 0.0f, 2.0f};
  const std::vector<float> b_data = {0.5f, -0.5f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  ASSERT_THAT(runner.SetInput(b, b_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  // {7, -7} + {7.5, 6.5}. The input of the per-tensor weights is dynamically
  // quantized to int8, hence the loose tolerance.
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatNear(0.1f), {14.5f, -0.5f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeEvictsBlockwiseWeightsAndQuantization) {
  std::weak_ptr<Buffer> weak_w;
  std::weak_ptr<Quantization> weak_q;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 32}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    // 2 output channels x 32 input channels of signed int4 values = 1.
    std::shared_ptr<Buffer> w_buf =
        OwningCpuBuffer::Copy<Type::kI4>(std::vector<int8_t>(64, 1));
    auto quant = std::make_shared<BlockwiseQuantization>(
        std::vector<float>{0.5f, 0.25f}, ZeroPoints::Int({0}),
        /*block_size=*/32, /*quantized_dimension=*/0);
    weak_w = w_buf;
    weak_q = quant;
    Tensor<XnnpackMixinTag> w({.name = "w",
                               .type = Type::kI4,
                               .shape = {2, 32},
                               .buffer = w_buf,
                               .quantization = quant});
    y = FullyConnected(x, w);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(runner.graph().fp16_buffers().empty());
  EXPECT_TRUE(weak_w.expired());
  EXPECT_TRUE(weak_q.expired());

  const std::vector<float> in(32, 1.0f);
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatNear(1e-2f), {16.0f, 8.0f})));
}

namespace {

// Minimal in-memory `xnn_weights_cache_provider` keyed on logical buffer IDs
// (mirroring `MMapWeightCacheProvider`'s address -> ID + alias_data model).
class FakeWeightsCache {
 public:
  FakeWeightsCache() {
    provider_.context = this;
    provider_.look_up = &LookUp;
    provider_.reserve_space = &ReserveSpace;
    provider_.look_up_or_insert = &LookUpOrInsert;
    provider_.is_finalized = &IsFinalized;
    provider_.offset_to_addr = &OffsetToAddr;
    provider_.delete_cache = &DeleteCache;
    provider_.alias_data = &AliasData;
  }

  // Not copyable or movable: `provider_.context` points to this object.
  FakeWeightsCache(const FakeWeightsCache&) = delete;
  FakeWeightsCache& operator=(const FakeWeightsCache&) = delete;

  void MapAddress(const void* addr, uint64_t id) { addr_to_id_[addr] = id; }
  xnn_weights_cache_t provider() { return &provider_; }

  // XNNPACK packs into `reserve_space` buffers and reads packed weights with
  // aligned SIMD accesses (`XNN_ALLOCATION_ALIGNMENT`, 64 bytes on x86), so
  // align every buffer like `MMapWeightCacheProvider` does.
  static constexpr size_t kAlignment = 128;

 private:
  struct AlignedDelete {
    void operator()(std::byte* ptr) const {
      ::operator delete[](ptr, std::align_val_t{kAlignment});
    }
  };
  using AlignedBytes = std::unique_ptr<std::byte[], AlignedDelete>;

  static AlignedBytes AllocateAligned(size_t size) {
    return AlignedBytes(static_cast<std::byte*>(::operator new[](
        std::max<size_t>(size, 1), std::align_val_t{kAlignment})));
  }

  struct Key {
    uint32_t seed;
    uint64_t kernel_id;
    uint64_t bias_id;
    uint32_t fingerprint_id;
    bool operator==(const Key& other) const = default;
    template <typename H>
    friend H AbslHashValue(H h, const Key& k) {
      return H::combine(std::move(h), k.seed, k.kernel_id, k.bias_id,
                        k.fingerprint_id);
    }
  };

  uint64_t ResolveId(const void* ptr) const {
    if (ptr == nullptr) return 0;
    const void* cur = ptr;
    for (int depth = 0; depth < 8; ++depth) {
      if (auto it = addr_to_id_.find(cur); it != addr_to_id_.end()) {
        return it->second;
      }
      auto alias_it = aliases_.find(cur);
      if (alias_it == aliases_.end()) break;
      cur = alias_it->second;
    }
    return UINT64_MAX;
  }

  static size_t LookUp(void* context,
                       const xnn_weights_cache_look_up_key* key) {
    auto* self = static_cast<FakeWeightsCache*>(context);
    if (key == nullptr) return SIZE_MAX;
    const uint64_t k_id = self->ResolveId(key->kernel);
    const uint64_t b_id = self->ResolveId(key->bias);
    if (k_id == UINT64_MAX || b_id == UINT64_MAX) return SIZE_MAX;
    auto it = self->entries_.find(Key{key->seed, k_id, b_id, key->fingerprint_id});
    return it == self->entries_.end() ? SIZE_MAX : it->second;
  }

  static void* ReserveSpace(void* context, size_t n) {
    auto* self = static_cast<FakeWeightsCache*>(context);
    self->pending_ = AllocateAligned(n);
    return self->pending_.get();
  }

  static size_t LookUpOrInsert(void* context,
                               const xnn_weights_cache_look_up_key* key,
                               void* ptr, size_t size) {
    auto* self = static_cast<FakeWeightsCache*>(context);
    const Key k{key->seed, self->ResolveId(key->kernel),
                self->ResolveId(key->bias), key->fingerprint_id};
    if (auto it = self->entries_.find(k); it != self->entries_.end()) {
      return it->second;
    }
    const size_t offset = self->storage_.size();
    AlignedBytes buf = AllocateAligned(size);
    std::memcpy(buf.get(), ptr, size);
    self->storage_.push_back(std::move(buf));
    self->entries_.emplace(k, offset);
    return offset;
  }

  static bool IsFinalized(void*) { return true; }

  static void* OffsetToAddr(void* context, size_t offset) {
    auto* self = static_cast<FakeWeightsCache*>(context);
    return self->storage_[offset].get();
  }

  static enum xnn_status DeleteCache(void*) { return xnn_status_success; }

  static enum xnn_status AliasData(void* context, void* alias, void* original) {
    auto* self = static_cast<FakeWeightsCache*>(context);
    self->aliases_[alias] = original;
    return xnn_status_success;
  }

  xnn_weights_cache_provider provider_{};
  absl::flat_hash_map<const void*, uint64_t> addr_to_id_;
  absl::flat_hash_map<const void*, const void*> aliases_;
  absl::flat_hash_map<Key, size_t> entries_;
  AlignedBytes pending_;
  std::vector<AlignedBytes> storage_;
};

}  // namespace

TEST(XnnpackRunnerTest, FakeWeightsCacheBuffersMeetXnnpackAlignment) {
  // Regression test: unaligned buffers made XNNPACK's aligned packing stores
  // and GEMM loads crash intermittently in the lazy weight cache tests.
  FakeWeightsCache cache;
  xnn_weights_cache_t provider = cache.provider();
  constexpr size_t kAlignment = FakeWeightsCache::kAlignment;
  uint32_t seed = 0;
  for (const size_t size : {size_t{1}, size_t{17}, size_t{100}, size_t{4099}}) {
    SCOPED_TRACE(size);
    void* reserved = provider->reserve_space(provider->context, size);
    ASSERT_NE(reserved, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(reserved) % kAlignment, 0);
    std::memset(reserved, 0x5a, size);
    const xnn_weights_cache_look_up_key key{.seed = seed++,
                                            .kernel = nullptr,
                                            .bias = nullptr,
                                            .fingerprint_id = 0};
    const size_t offset =
        provider->look_up_or_insert(provider->context, &key, reserved, size);
    const void* stored = provider->offset_to_addr(provider->context, offset);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(stored) % kAlignment, 0);
    EXPECT_EQ(provider->look_up(provider->context, &key), offset);
  }
}

TEST(XnnpackRunnerTest, WarmCacheHitSkipsLazyWeightMaterialization) {
  FakeWeightsCache cache;
  const std::vector<float> w_data = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> in = {1.0f, 2.0f};

  // Cold build: materializes the lazy weight and inserts it into `cache`.
  std::atomic<int> cold_materializes{0};
  {
    auto lazy_w = std::make_shared<LazyCpuBuffer>(
        w_data.size() * sizeof(float), [&]() {
          cold_materializes.fetch_add(1, std::memory_order_relaxed);
          return OwningCpuBuffer::Copy<Type::kFP32>(w_data);
        });
    cache.MapAddress(lazy_w->IdentityToken(), /*id=*/1001);
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, 2}});
    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 2}, .buffer = lazy_w});
    Tensor<XnnpackMixinTag> y = FullyConnected(x, w);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({y}));
    EXPECT_EQ(cold_materializes.load(std::memory_order_relaxed), 0);
    runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/false);
    ASSERT_THAT(runner.PrepareRuntime(), IsOk());
    EXPECT_EQ(cold_materializes.load(std::memory_order_relaxed), 1);
    ASSERT_THAT(runner.SetInput(x, in), IsOk());
    ASSERT_THAT(runner.Run(), IsOk());
    EXPECT_THAT(runner.ReadOutputAs<float>(y),
                absl_testing::IsOkAndHolds(testing::Pointwise(
                    testing::FloatEq(), {5.0f, 11.0f})));
  }

  // Warm run: fresh unmaterialized `LazyCpuBuffer` mapped to the same ID must
  // never materialize while producing identical results.
  std::atomic<int> warm_materializes{0};
  auto lazy_w2 = std::make_shared<LazyCpuBuffer>(
      w_data.size() * sizeof(float), [&]() {
        warm_materializes.fetch_add(1, std::memory_order_relaxed);
        return OwningCpuBuffer::Copy<Type::kFP32>(w_data);
      });
  cache.MapAddress(lazy_w2->IdentityToken(), /*id=*/1001);
  Tensor<XnnpackMixinTag> x2(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2}});
  Tensor<XnnpackMixinTag> w2(
      {.name = "w", .type = Type::kFP32, .shape = {2, 2}, .buffer = lazy_w2});
  Tensor<XnnpackMixinTag> y2 = FullyConnected(x2, w2);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner warm_runner,
                                  XnnpackRunner::Create({y2}));
  warm_runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/true);
  ASSERT_THAT(warm_runner.PrepareRuntime(), IsOk());
  EXPECT_EQ(warm_materializes.load(std::memory_order_relaxed), 0);
  EXPECT_FALSE(lazy_w2->IsMaterialized());
  ASSERT_THAT(warm_runner.SetInput(x2, in), IsOk());
  ASSERT_THAT(warm_runner.Run(), IsOk());
  EXPECT_EQ(warm_materializes.load(std::memory_order_relaxed), 0);
  EXPECT_THAT(warm_runner.ReadOutputAs<float>(y2),
              absl_testing::IsOkAndHolds(
                  testing::Pointwise(testing::FloatEq(), {5.0f, 11.0f})));
}

TEST(XnnpackRunnerTest, StaleCacheMissMaterializesLazyWeightAndSucceeds) {
  FakeWeightsCache cache;
  const std::vector<float> w_data = {2.0f, 0.0f, 0.0f, 3.0f};
  std::atomic<int> materializes{0};
  auto lazy_w = std::make_shared<LazyCpuBuffer>(
      w_data.size() * sizeof(float), [&]() {
        materializes.fetch_add(1, std::memory_order_relaxed);
        return OwningCpuBuffer::Copy<Type::kFP32>(w_data);
      });
  cache.MapAddress(lazy_w->IdentityToken(), /*id=*/2002);

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 2}, .buffer = lazy_w});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({y}));
  // Claim a warm hit on an empty cache: the proxy must intercept the miss
  // before XNNPACK dereferences `IdentityToken()`, materialize and rebuild.
  runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/true);
  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  EXPECT_EQ(materializes.load(std::memory_order_relaxed), 1);

  const std::vector<float> in = {4.0f, 5.0f};
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(
                  testing::Pointwise(testing::FloatEq(), {8.0f, 15.0f})));
}

TEST(XnnpackRunnerTest, LazyWeightSharedWithNonPackingOpMaterializes) {
  FakeWeightsCache cache;
  const std::vector<float> w_data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::atomic<int> materializes{0};
  auto lazy_w = std::make_shared<LazyCpuBuffer>(
      w_data.size() * sizeof(float), [&]() {
        materializes.fetch_add(1, std::memory_order_relaxed);
        return OwningCpuBuffer::Copy<Type::kFP32>(w_data);
      });
  cache.MapAddress(lazy_w->IdentityToken(), /*id=*/3003);

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {2, 2}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 2}, .buffer = lazy_w});
  Tensor<XnnpackMixinTag> y = Add(FullyConnected(x, w), w);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({y}));
  runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/true);
  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  EXPECT_EQ(materializes.load(std::memory_order_relaxed), 1);

  const std::vector<float> in = {1.0f, 0.0f, 0.0f, 1.0f};
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(), {2.0f, 5.0f, 5.0f, 8.0f})));
}

// XNNPACK's batch matmul reads its static right-hand side without looking it
// up in the weights cache, so it must never get `IdentityToken()`.
TEST(XnnpackRunnerTest, WarmCacheMaterializesLazyStaticRhsOfBatchMatMul) {
  FakeWeightsCache cache;
  const std::vector<float> w_data = {1.0f, 2.0f, 3.0f, 4.0f,
                                     5.0f, 6.0f, 7.0f, 8.0f};
  std::atomic<int> materializes{0};
  auto lazy_w =
      std::make_shared<LazyCpuBuffer>(w_data.size() * sizeof(float), [&]() {
        materializes.fetch_add(1, std::memory_order_relaxed);
        return OwningCpuBuffer::Copy<Type::kFP32>(w_data);
      });
  cache.MapAddress(lazy_w->IdentityToken(), /*id=*/7007);

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {2, 1, 2}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 2, 2}, .buffer = lazy_w});
  Tensor<XnnpackMixinTag> y =
      BatchMatMul(x, w, /*adj_x=*/false, /*adj_y=*/false);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({y}));
  EXPECT_FALSE(
      static_cast<const XnnpackGraph&>(runner.graph()).HasDeferredLazyValues());
  runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/true);
  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  EXPECT_EQ(materializes.load(std::memory_order_relaxed), 1);

  const std::vector<float> in = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(), {7.0f, 10.0f, 43.0f, 50.0f})));
}

// Only fully connected operators opt into deferring lazy packed weights:
// convolutions always get the filter data.
TEST(XnnpackRunnerTest, WarmCacheMaterializesLazyConv2DFilter) {
  FakeWeightsCache cache;
  const std::vector<float> filter_data = {2.0f, 3.0f};
  std::atomic<int> materializes{0};
  auto lazy_filter = std::make_shared<LazyCpuBuffer>(
      filter_data.size() * sizeof(float), [&]() {
        materializes.fetch_add(1, std::memory_order_relaxed);
        return OwningCpuBuffer::Copy<Type::kFP32>(filter_data);
      });
  cache.MapAddress(lazy_filter->IdentityToken(), /*id=*/8008);

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2, 2, 1}});
  Tensor<XnnpackMixinTag> filter({.name = "filter",
                                  .type = Type::kFP32,
                                  .shape = {2, 1, 1, 1},
                                  .buffer = lazy_filter});
  Tensor<XnnpackMixinTag> bias({.name = "bias",
                                .type = Type::kFP32,
                                .shape = {2},
                                .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                                    std::vector<float>{1.0f, -1.0f})});
  Tensor<XnnpackMixinTag> y = Conv2D(x, filter, bias, /*stride_h=*/1,
                                     /*stride_w=*/1, /*padding=*/kPaddingValid);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({y}));
  EXPECT_FALSE(
      static_cast<const XnnpackGraph&>(runner.graph()).HasDeferredLazyValues());
  runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/true);
  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  EXPECT_EQ(materializes.load(std::memory_order_relaxed), 1);

  const std::vector<float> in = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(),
                  {3.0f, 2.0f, 5.0f, 5.0f, 7.0f, 8.0f, 9.0f, 11.0f})));
}

// A batch matmul lowered to a fully connected operator looks up its right-hand
// side in the weights cache, so warm runs never materialize it.
TEST(XnnpackRunnerTest, WarmCacheDefersLazyWeightOfLoweredBatchMatMul) {
  FakeWeightsCache cache;
  // Channelwise int8 weights with scales 0.5 and 0.25, i.e. all ones.
  const std::vector<int8_t> w_data = {2, 2, 2, 2, 4, 4, 4, 4};
  for (const bool expect_cache_hit : {false, true}) {
    SCOPED_TRACE(expect_cache_hit);
    std::atomic<int> materializes{0};
    auto lazy_w = std::make_shared<LazyCpuBuffer>(w_data.size(), [&]() {
      materializes.fetch_add(1, std::memory_order_relaxed);
      return OwningCpuBuffer::Copy<Type::kI8>(w_data);
    });
    cache.MapAddress(lazy_w->IdentityToken(), /*id=*/9009);
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, 4}});
    Tensor<XnnpackMixinTag> w(
        {.name = "w",
         .type = Type::kI8,
         .shape = {2, 4},
         .buffer = lazy_w,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f, 0.25f}, ZeroPoints::Int({0, 0}),
             /*quantized_dimension=*/0)});
    Tensor<XnnpackMixinTag> y =
        BatchMatMul(x, w, /*adj_x=*/false, /*adj_y=*/true);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({y}));
    EXPECT_TRUE(static_cast<const XnnpackGraph&>(runner.graph())
                    .HasDeferredLazyValues());
    runner.SetWeightsCache(cache.provider(), expect_cache_hit);
    ASSERT_THAT(runner.PrepareRuntime(), IsOk());
    EXPECT_EQ(materializes.load(std::memory_order_relaxed),
              expect_cache_hit ? 0 : 1);
    const std::vector<float> in = {1.0f, 2.0f, 3.0f, 4.0f};
    ASSERT_THAT(runner.SetInput(x, in), IsOk());
    ASSERT_THAT(runner.Run(), IsOk());
    // The input is dynamically quantized to int8, hence the loose tolerance.
    EXPECT_THAT(runner.ReadOutputAs<float>(y),
                absl_testing::IsOkAndHolds(testing::Pointwise(
                    testing::FloatNear(0.1f), {10.0f, 10.0f})));
  }
}

TEST(XnnpackRunnerTest, NoCacheMaterializesLazyWeightAndPreservesPreReshape) {
  const std::vector<float> w_data = {1.0f, 2.0f, 3.0f, 4.0f};
  std::atomic<int> materializes{0};
  auto lazy_w = std::make_shared<LazyCpuBuffer>(
      w_data.size() * sizeof(float), [&]() {
        materializes.fetch_add(1, std::memory_order_relaxed);
        return OwningCpuBuffer::Copy<Type::kFP32>(w_data);
      });

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 2}, .buffer = lazy_w});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({y}));
  // Reshape before `Run()` triggers `CreateRuntime()` and the lazy rebuild.
  ASSERT_THAT(runner.ReshapeInput(x, {2, 2}), IsOk());
  const std::vector<float> in = {1.0f, 0.0f, 0.0f, 1.0f};
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_EQ(materializes.load(std::memory_order_relaxed), 1);
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(), {1.0f, 3.0f, 2.0f, 4.0f})));
}

using ThreadpoolPtr = std::unique_ptr<std::remove_pointer_t<pthreadpool_t>,
                                      decltype(&pthreadpool_destroy)>;
using WorkspacePtr = std::unique_ptr<std::remove_pointer_t<xnn_workspace_t>,
                                     decltype(&xnn_release_workspace)>;

TEST(XnnpackRunnerTest, SharedThreadpoolAndWorkspace) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  ThreadpoolPtr pool_owner(pthreadpool_create(4), &pthreadpool_destroy);
  pthreadpool_t pool = pool_owner.get();
  ASSERT_NE(pool, nullptr);
  xnn_workspace_t raw_workspace = nullptr;
  ASSERT_EQ(xnn_create_workspace(&raw_workspace), xnn_status_success);
  WorkspacePtr workspace_owner(raw_workspace, &xnn_release_workspace);
  xnn_workspace_t workspace = workspace_owner.get();
  ASSERT_NE(workspace, nullptr);

  const std::vector<float> w_data = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> in = {1.0f, 2.0f};

  {
    Tensor<XnnpackMixinTag> x_a(
        {.name = "x_a", .type = Type::kFP32, .shape = {1, 2}});
    Tensor<XnnpackMixinTag> w_a(
        {.name = "w_a",
         .type = Type::kFP32,
         .shape = {2, 2},
         .buffer = OwningCpuBuffer::Copy<Type::kFP32>(w_data)});
    Tensor<XnnpackMixinTag> y_a = FullyConnected(x_a, w_a);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner_a,
                                    XnnpackRunner::Create({y_a}));
    // Switching from an owned pool to a borrowed pool must destroy only the
    // owned pool and keep the borrowed pool intact across moves.
    ASSERT_THAT(runner_a.SetNumThreads(2), IsOk());
    ASSERT_THAT(runner_a.SetThreadpool(pool, /*active_threads=*/4), IsOk());
    runner_a.SetWorkspace(workspace);
    XnnpackRunner moved_a = std::move(runner_a);
    EXPECT_EQ(moved_a.threadpool(), pool);
    EXPECT_EQ(moved_a.workspace(), workspace);

    Tensor<XnnpackMixinTag> x_b(
        {.name = "x_b", .type = Type::kFP32, .shape = {1, 2}});
    Tensor<XnnpackMixinTag> w_b(
        {.name = "w_b",
         .type = Type::kFP32,
         .shape = {2, 2},
         .buffer = OwningCpuBuffer::Copy<Type::kFP32>(w_data)});
    Tensor<XnnpackMixinTag> y_b = FullyConnected(x_b, w_b);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner_b,
                                    XnnpackRunner::Create({y_b}));
    ASSERT_THAT(runner_b.SetThreadpool(pool, /*active_threads=*/2), IsOk());
    runner_b.SetWorkspace(workspace);

    ASSERT_THAT(moved_a.SetInput(x_a, in), IsOk());
    ASSERT_THAT(moved_a.Run(), IsOk());
    EXPECT_EQ(pthreadpool_get_threads_count(pool), 4u);
    EXPECT_THAT(moved_a.ReadOutputAs<float>(y_a),
                absl_testing::IsOkAndHolds(
                    testing::Pointwise(testing::FloatEq(), {5.0f, 11.0f})));

    // Calling SetThreadpool after the runtime is prepared fails.
    EXPECT_THAT(moved_a.SetThreadpool(pool, 2),
                absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));

    ASSERT_THAT(runner_b.SetInput(x_b, in), IsOk());
    ASSERT_THAT(runner_b.Run(), IsOk());
    EXPECT_EQ(pthreadpool_get_threads_count(pool), 2u);
    EXPECT_THAT(runner_b.ReadOutputAs<float>(y_b),
                absl_testing::IsOkAndHolds(testing::Pointwise(
                    testing::FloatEq(), {5.0f, 11.0f})));

    // Running `moved_a` again restores its active thread count on `pool`.
    ASSERT_THAT(moved_a.Run(), IsOk());
    EXPECT_EQ(pthreadpool_get_threads_count(pool), 4u);
  }

  // Both runners have been destroyed; `pool` and `workspace` remain valid until
  // the caller releases them.
  EXPECT_EQ(pthreadpool_get_threads_count(pool), 4u);
  EXPECT_EQ(xnn_release_workspace(workspace_owner.release()),
            xnn_status_success);
}

TEST(XnnpackRunnerTest, DefaultSetThreadpoolRestoresCountAfterSharedResize) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  ThreadpoolPtr pool_owner(pthreadpool_create(4), &pthreadpool_destroy);
  pthreadpool_t pool = pool_owner.get();
  ASSERT_NE(pool, nullptr);

  const std::vector<float> w_data = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> in = {1.0f, 2.0f};
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w",
       .type = Type::kFP32,
       .shape = {2, 2},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>(w_data)});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);

  // `full` keeps the pool's current count (4); `reduced` shrinks it to 2.
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner full,
                                  XnnpackRunner::Create({y}));
  ASSERT_THAT(full.SetThreadpool(pool), IsOk());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner reduced,
                                  XnnpackRunner::Create({y}));
  ASSERT_THAT(reduced.SetThreadpool(pool, /*active_threads=*/2), IsOk());

  ASSERT_THAT(full.SetInput(x, in), IsOk());
  ASSERT_THAT(full.Run(), IsOk());
  EXPECT_EQ(pthreadpool_get_threads_count(pool), 4u);
  ASSERT_THAT(reduced.SetInput(x, in), IsOk());
  ASSERT_THAT(reduced.Run(), IsOk());
  EXPECT_EQ(pthreadpool_get_threads_count(pool), 2u);

  // Running `full` again with unchanged shapes restores the count it was
  // reshaped with, keeping XNNPACK's per-thread scratch sized for the pool.
  ASSERT_THAT(full.Run(), IsOk());
  EXPECT_EQ(pthreadpool_get_threads_count(pool), 4u);
  EXPECT_THAT(full.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(
                  testing::Pointwise(testing::FloatEq(), {5.0f, 11.0f})));
}

TEST(XnnpackRunnerTest, BorrowedThreadpoolLifecycleTransitions) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  ThreadpoolPtr pool_owner(pthreadpool_create(3), &pthreadpool_destroy);
  pthreadpool_t pool = pool_owner.get();
  ASSERT_NE(pool, nullptr);

  const std::vector<float> w_data = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> in = {1.0f, 2.0f};
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w",
       .type = Type::kFP32,
       .shape = {2, 2},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>(w_data)});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);
  const auto run_and_check = [&](XnnpackRunner& runner) {
    ASSERT_THAT(runner.SetInput(x, in), IsOk());
    ASSERT_THAT(runner.Run(), IsOk());
    EXPECT_THAT(runner.ReadOutputAs<float>(y),
                absl_testing::IsOkAndHolds(
                    testing::Pointwise(testing::FloatEq(), {5.0f, 11.0f})));
  };

  {
    // Switching from a borrowed pool back to an owned one leaves the borrowed
    // pool alive.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({y}));
    ASSERT_THAT(runner.SetThreadpool(pool, /*active_threads=*/2), IsOk());
    ASSERT_THAT(runner.SetNumThreads(2), IsOk());
    EXPECT_NE(runner.threadpool(), nullptr);
    EXPECT_NE(runner.threadpool(), pool);
    run_and_check(runner);
    EXPECT_EQ(pthreadpool_get_threads_count(pool), 3u);
  }
  {
    // A null pool detaches the owned pool and runs single-threaded.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({y}));
    ASSERT_THAT(runner.SetNumThreads(2), IsOk());
    ASSERT_THAT(runner.SetThreadpool(nullptr, /*active_threads=*/4), IsOk());
    EXPECT_EQ(runner.threadpool(), nullptr);
    run_and_check(runner);
  }
  {
    // The default `active_threads` keeps the pool's current thread count.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({y}));
    ASSERT_THAT(runner.SetThreadpool(pool), IsOk());
    run_and_check(runner);
    EXPECT_EQ(pthreadpool_get_threads_count(pool), 3u);
  }
  {
    // More active threads than the pool has are clamped to its size.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({y}));
    ASSERT_THAT(runner.SetThreadpool(pool, /*active_threads=*/8), IsOk());
    run_and_check(runner);
    EXPECT_EQ(pthreadpool_get_threads_count(pool), 3u);
    run_and_check(runner);
  }
  {
    // Move assignment destroys the owned pool of the target and transfers the
    // borrowed pool without destroying it.
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner owned,
                                    XnnpackRunner::Create({y}));
    ASSERT_THAT(owned.SetNumThreads(2), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner borrowed,
                                    XnnpackRunner::Create({y}));
    ASSERT_THAT(borrowed.SetThreadpool(pool, /*active_threads=*/2), IsOk());
    owned = std::move(borrowed);
    EXPECT_EQ(owned.threadpool(), pool);
    run_and_check(owned);
    EXPECT_EQ(pthreadpool_get_threads_count(pool), 2u);
  }
  // All runners are destroyed and `pool` is still usable.
  EXPECT_EQ(pthreadpool_set_threads_count(pool, 3), 3u);
}

TEST(XnnpackRunnerTest, SharedWorkspaceGrowsAcrossMultiOpRunners) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  xnn_workspace_t raw_workspace = nullptr;
  ASSERT_EQ(xnn_create_workspace(&raw_workspace), xnn_status_success);
  WorkspacePtr workspace(raw_workspace, &xnn_release_workspace);

  // Both graphs have intermediate values, so they need workspace memory; the
  // second needs more and grows the shared workspace.
  Tensor<XnnpackMixinTag> x_small(
      {.name = "x_small", .type = Type::kFP32, .shape = {1, 4}});
  Tensor<XnnpackMixinTag> y_small = Mul(Add(x_small, x_small), x_small);
  Tensor<XnnpackMixinTag> x_large(
      {.name = "x_large", .type = Type::kFP32, .shape = {64, 64}});
  Tensor<XnnpackMixinTag> y_large =
      Add(Mul(Add(x_large, x_large), x_large), x_large);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner small,
                                  XnnpackRunner::Create({y_small}));
  small.SetWorkspace(workspace.get());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner large,
                                  XnnpackRunner::Create({y_large}));
  large.SetWorkspace(workspace.get());

  const std::vector<float> small_in = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> large_in(64 * 64, 2.0f);
  ASSERT_THAT(small.SetInput(x_small, small_in), IsOk());
  ASSERT_THAT(small.Run(), IsOk());
  ASSERT_THAT(large.SetInput(x_large, large_in), IsOk());
  ASSERT_THAT(large.Run(), IsOk());
  // Run the small graph again after the workspace grew.
  ASSERT_THAT(small.Run(), IsOk());

  EXPECT_THAT(small.ReadOutputAs<float>(y_small),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(), {2.0f, 8.0f, 18.0f, 32.0f})));
  EXPECT_THAT(
      large.ReadOutputAs<float>(y_large),
      absl_testing::IsOkAndHolds(testing::Each(testing::FloatEq(10.0f))));
}

namespace {

// Builds `FullyConnected(x, w)` with a fresh `LazyCpuBuffer` holding `w_data`
// as `w`, prepares it against `cache` and returns the number of times `w` was
// materialized. Checks that the output equals `expected` for input `in`.
int PrepareAndRunLazyFullyConnected(FakeWeightsCache& cache, uint64_t w_id,
                                    bool expect_cache_hit,
                                    const std::vector<float>& w_data,
                                    const std::vector<int>& w_shape,
                                    const std::vector<float>& in,
                                    const std::vector<float>& expected) {
  std::atomic<int> materializes{0};
  auto lazy_w = std::make_shared<LazyCpuBuffer>(
      w_data.size() * sizeof(float), [&]() {
        materializes.fetch_add(1, std::memory_order_relaxed);
        return OwningCpuBuffer::Copy<Type::kFP32>(w_data);
      });
  cache.MapAddress(lazy_w->IdentityToken(), w_id);
  Tensor<XnnpackMixinTag> x({.name = "x",
                             .type = Type::kFP32,
                             .shape = {1, static_cast<int>(in.size())}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = w_shape, .buffer = lazy_w});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);
  absl::StatusOr<XnnpackRunner> runner = XnnpackRunner::Create({y});
  EXPECT_THAT(runner, IsOk());
  if (!runner.ok()) return -1;
  runner->SetWeightsCache(cache.provider(), expect_cache_hit);
  EXPECT_THAT(runner->PrepareRuntime(), IsOk());
  EXPECT_THAT(runner->SetInput(x, in), IsOk());
  EXPECT_THAT(runner->Run(), IsOk());
  EXPECT_THAT(runner->ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(
                  testing::Pointwise(testing::FloatEq(), expected)));
  return materializes.load(std::memory_order_relaxed);
}

}  // namespace

TEST(XnnpackRunnerTest, WarmCacheMaterializesSingleElementLazyWeight) {
  // XNNPACK reads single-element static values while optimizing the subgraph,
  // so they must never be defined using `IdentityToken()`.
  FakeWeightsCache cache;
  EXPECT_EQ(PrepareAndRunLazyFullyConnected(
                cache, /*w_id=*/4004, /*expect_cache_hit=*/false, {3.0f},
                {1, 1}, {2.0f}, {6.0f}),
            1);
  EXPECT_EQ(PrepareAndRunLazyFullyConnected(
                cache, /*w_id=*/4004, /*expect_cache_hit=*/true, {3.0f},
                {1, 1}, {2.0f}, {6.0f}),
            1);
  // Multi-element weights are still deferred on a warm hit.
  EXPECT_EQ(PrepareAndRunLazyFullyConnected(
                cache, /*w_id=*/4005, /*expect_cache_hit=*/false,
                {1.0f, 2.0f}, {2, 1}, {2.0f}, {2.0f, 4.0f}),
            1);
  EXPECT_EQ(PrepareAndRunLazyFullyConnected(
                cache, /*w_id=*/4005, /*expect_cache_hit=*/true,
                {1.0f, 2.0f}, {2, 1}, {2.0f}, {2.0f, 4.0f}),
            0);
}

TEST(XnnpackRunnerTest, WarmCacheMaterializesLazyFp32BiasOfFp16FullyConnected) {
  // FP16 fully connected operators convert FP32 static biases before the
  // weight cache lookup, so these biases must never be defined using
  // `IdentityToken()`.
  FakeWeightsCache cache;
  const std::vector<fp16_t> w_data = {1.0f, 0.0f, 0.0f, 1.0f,
                                      1.0f, 1.0f, 2.0f, 0.0f};
  const std::vector<float> b_data = {0.5f, 1.0f, 1.5f, 2.0f};
  const std::vector<fp16_t> in = {2.0f, 3.0f};
  for (const bool expect_cache_hit : {false, true}) {
    SCOPED_TRACE(expect_cache_hit);
    std::atomic<int> bias_materializes{0};
    auto lazy_w = std::make_shared<LazyCpuBuffer>(
        w_data.size() * sizeof(fp16_t),
        [&]() { return OwningCpuBuffer::Copy<Type::kFP16>(w_data); });
    auto lazy_b = std::make_shared<LazyCpuBuffer>(
        b_data.size() * sizeof(float), [&]() {
          bias_materializes.fetch_add(1, std::memory_order_relaxed);
          return OwningCpuBuffer::Copy<Type::kFP32>(b_data);
        });
    cache.MapAddress(lazy_w->IdentityToken(), /*id=*/5005);
    cache.MapAddress(lazy_b->IdentityToken(), /*id=*/5006);
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP16, .shape = {1, 2}});
    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP16, .shape = {4, 2}, .buffer = lazy_w});
    Tensor<XnnpackMixinTag> b(
        {.name = "b", .type = Type::kFP32, .shape = {4}, .buffer = lazy_b});
    Tensor<XnnpackMixinTag> y = FullyConnected(x, w, b);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({y}));
    runner.SetWeightsCache(cache.provider(), expect_cache_hit);
    ASSERT_THAT(runner.PrepareRuntime(), IsOk());
    EXPECT_EQ(bias_materializes.load(std::memory_order_relaxed), 1);
    ASSERT_THAT(runner.SetInput(x, in), IsOk());
    ASSERT_THAT(runner.Run(), IsOk());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const fp16_t> out,
                                    runner.ReadOutputAs<fp16_t>(y));
    EXPECT_THAT(std::vector<float>(out.begin(), out.end()),
                testing::Pointwise(testing::FloatEq(),
                                   {2.5f, 4.0f, 6.5f, 6.0f}));
  }
}

TEST(XnnpackRunnerTest, WarmCacheDefersLazyPerTensorQuantizedWeight) {
  FakeWeightsCache cache;
  const std::vector<int8_t> w_data = {2, 4, 6, 8};
  const std::vector<float> in = {1.0f, 2.0f};
  for (const bool expect_cache_hit : {false, true}) {
    SCOPED_TRACE(expect_cache_hit);
    std::atomic<int> materializes{0};
    auto lazy_w = std::make_shared<LazyCpuBuffer>(w_data.size(), [&]() {
      materializes.fetch_add(1, std::memory_order_relaxed);
      return OwningCpuBuffer::Copy<Type::kI8>(w_data);
    });
    cache.MapAddress(lazy_w->IdentityToken(), /*id=*/6006);
    Tensor<XnnpackMixinTag> x(
        {.name = "x", .type = Type::kFP32, .shape = {1, 2}});
    Tensor<XnnpackMixinTag> w(
        {.name = "w",
         .type = Type::kI8,
         .shape = {2, 2},
         .buffer = lazy_w,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f}, ZeroPoints::Int({0}))});
    Tensor<XnnpackMixinTag> y = FullyConnected(x, w);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({y}));
    runner.SetWeightsCache(cache.provider(), expect_cache_hit);
    ASSERT_THAT(runner.PrepareRuntime(), IsOk());
    EXPECT_EQ(materializes.load(std::memory_order_relaxed),
              expect_cache_hit ? 0 : 1);
    ASSERT_THAT(runner.SetInput(x, in), IsOk());
    ASSERT_THAT(runner.Run(), IsOk());
    EXPECT_THAT(runner.ReadOutputAs<float>(y),
                absl_testing::IsOkAndHolds(testing::Pointwise(
                    testing::FloatNear(0.1f), {5.0f, 11.0f})));
  }
}

TEST(XnnpackRunnerTest, NullLazyMaterializerFailsWithResourceExhausted) {
  auto lazy_w = std::make_shared<LazyCpuBuffer>(4 * sizeof(float),
                                                []() { return nullptr; });
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 2}, .buffer = lazy_w});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({y}));
  EXPECT_THAT(runner.PrepareRuntime(),
              absl_testing::StatusIs(absl::StatusCode::kResourceExhausted));
}

namespace {

constexpr int kLazyBlockwiseOut = 2;
constexpr int kLazyBlockwiseIn = 32;

// Returns `[2, 32]` 4-bit weights covering the 16 levels, as signed `kI4`
// nibbles (`zero_point = 0`) or as unsigned `kU4` nibbles (`zero_point = 8`).
std::vector<std::byte> LazyBlockwiseWeightBytes(const bool unsigned_u4) {
  std::vector<std::byte> bytes(kLazyBlockwiseOut * kLazyBlockwiseIn / 2);
  for (size_t i = 0; i < bytes.size(); ++i) {
    const int q0 = static_cast<int>((2 * i) % 16) - 8;
    const int q1 = static_cast<int>((2 * i + 1) % 16) - 8;
    const int n0 = unsigned_u4 ? q0 + 8 : q0 & 0xf;
    const int n1 = unsigned_u4 ? q1 + 8 : q1 & 0xf;
    bytes[i] = static_cast<std::byte>(n0 | (n1 << 4));
  }
  return bytes;
}

struct LazyBlockwiseFc {
  std::shared_ptr<LazyCpuBuffer> buffer;
  Tensor<XnnpackMixinTag> x = TensorHandle::Invalid();
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
};

// Builds `FullyConnected(x, w)` with blockwise 4-bit weights `w` held by a
// fresh `LazyCpuBuffer`, mapped to `id` in `cache`. Counts its materializations
// in `materializations`.
LazyBlockwiseFc MakeLazyBlockwiseFc(const bool unsigned_u4,
                                    FakeWeightsCache& cache, const uint64_t id,
                                    std::atomic<int>& materializations) {
  const std::vector<std::byte> bytes = LazyBlockwiseWeightBytes(unsigned_u4);
  LazyBlockwiseFc fc;
  fc.buffer = std::make_shared<LazyCpuBuffer>(
      bytes.size(), [bytes, &materializations]() {
        materializations.fetch_add(1, std::memory_order_relaxed);
        return OwningCpuBuffer::Copy(
            reinterpret_cast<const char*>(bytes.data()), bytes.size());
      });
  cache.MapAddress(fc.buffer->IdentityToken(), id);
  fc.x = Tensor<XnnpackMixinTag>(
      {.name = "x", .type = Type::kFP32, .shape = {1, kLazyBlockwiseIn}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w",
       .type = unsigned_u4 ? Type::kU4 : Type::kI4,
       .shape = {kLazyBlockwiseOut, kLazyBlockwiseIn},
       .buffer = fc.buffer,
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.25f, 0.5f},
           unsigned_u4 ? std::vector<int64_t>{8} : std::vector<int64_t>{},
           /*block_size=*/kLazyBlockwiseIn, /*quantized_dimension=*/0)});
  fc.y = FullyConnected(fc.x, w);
  return fc;
}

// Runs `fc` on `kLazyBlockwiseIn` ramp inputs and returns the outputs.
std::vector<float> RunLazyBlockwiseFc(XnnpackRunner& runner,
                                      const LazyBlockwiseFc& fc) {
  std::vector<float> in(kLazyBlockwiseIn);
  for (int c = 0; c < kLazyBlockwiseIn; ++c) {
    in[c] = static_cast<float>(c - 16) * 0.1f;
  }
  EXPECT_THAT(runner.SetInput(fc.x, in), IsOk());
  EXPECT_THAT(runner.Run(), IsOk());
  absl::StatusOr<LockedBufferSpan<const float>> out =
      runner.ReadOutputAs<float>(fc.y);
  EXPECT_THAT(out, IsOk());
  if (!out.ok()) return {};
  return std::vector<float>(out->data(), out->data() + out->size());
}

}  // namespace

// On Arm64, `DefineTensorValue` biases signed blockwise INT4 weights for
// KleidiAI, which reads their data: such lazy weights are never deferred.
TEST(XnnpackRunnerTest, BiasedSignedBlockwiseI4LazyWeightIsNotDeferred) {
  XnnpackBuildContext::ScopedForceBiasQb4wForTesting force_bias(true);
  FakeWeightsCache cache;
  std::vector<float> cold_out;
  {
    std::atomic<int> materializations{0};
    LazyBlockwiseFc fc = MakeLazyBlockwiseFc(/*unsigned_u4=*/false, cache,
                                             /*id=*/2001, materializations);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({fc.y}));
    const auto& graph = static_cast<const XnnpackGraph&>(runner.graph());
    EXPECT_FALSE(graph.HasDeferredLazyValues());
    EXPECT_EQ(materializations.load(std::memory_order_relaxed), 1);
    EXPECT_EQ(graph.biased_qb4w_buffers().size(), 1u);
    runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/false);
    ASSERT_THAT(runner.PrepareRuntime(), IsOk());
    cold_out = RunLazyBlockwiseFc(runner, fc);
  }
  // A warm run resolves the packed weight through the biased copy's alias of
  // the materialized buffer, itself an alias of the identity token.
  std::atomic<int> materializations{0};
  LazyBlockwiseFc fc = MakeLazyBlockwiseFc(/*unsigned_u4=*/false, cache,
                                           /*id=*/2001, materializations);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({fc.y}));
  runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/true);
  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  EXPECT_THAT(RunLazyBlockwiseFc(runner, fc),
              testing::Pointwise(testing::FloatEq(), cold_out));
}

// Unsigned blockwise `kU4` weights (`zero_point = 8`) aren't biased, so they
// stay deferred on Arm64 and warm runs never materialize them.
TEST(XnnpackRunnerTest, UnsignedBlockwiseU4LazyWeightStaysDeferredWhenBiasing) {
  XnnpackBuildContext::ScopedForceBiasQb4wForTesting force_bias(true);
  FakeWeightsCache cache;
  std::vector<float> cold_out;
  {
    std::atomic<int> materializations{0};
    LazyBlockwiseFc fc = MakeLazyBlockwiseFc(/*unsigned_u4=*/true, cache,
                                             /*id=*/2002, materializations);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                    XnnpackRunner::Create({fc.y}));
    const auto& graph = static_cast<const XnnpackGraph&>(runner.graph());
    EXPECT_TRUE(graph.HasDeferredLazyValues());
    EXPECT_TRUE(graph.biased_qb4w_buffers().empty());
    EXPECT_EQ(materializations.load(std::memory_order_relaxed), 0);
    runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/false);
    ASSERT_THAT(runner.PrepareRuntime(), IsOk());
    EXPECT_EQ(materializations.load(std::memory_order_relaxed), 1);
    cold_out = RunLazyBlockwiseFc(runner, fc);
  }
  std::atomic<int> materializations{0};
  LazyBlockwiseFc fc = MakeLazyBlockwiseFc(/*unsigned_u4=*/true, cache,
                                           /*id=*/2002, materializations);
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({fc.y}));
  runner.SetWeightsCache(cache.provider(), /*expect_cache_hit=*/true);
  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  EXPECT_EQ(materializations.load(std::memory_order_relaxed), 0);
  EXPECT_FALSE(fc.buffer->IsMaterialized());
  EXPECT_THAT(RunLazyBlockwiseFc(runner, fc),
              testing::Pointwise(testing::FloatEq(), cold_out));
}
}  // namespace litert::tensor
