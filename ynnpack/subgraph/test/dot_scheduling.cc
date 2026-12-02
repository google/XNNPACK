// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ynnpack/base/bfloat16.h"
#include "ynnpack/base/test/tensor.h"
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/subgraph/dot.h"
#include "ynnpack/subgraph/runtime.h"
#include "ynnpack/subgraph/subgraph.h"
#include "ynnpack/subgraph/test/scheduler.h"
#include "ynnpack/subgraph/test/subgraph_builder.h"
#include "slinky/builder/simplify.h"

namespace ynn {
namespace {

bool contains(const std::string& str, const std::string& substr) {
  return std::search(str.begin(), str.end(), substr.begin(), substr.end()) !=
         str.end();
}

template <typename AT, typename BT>
void VerifyDotLoopOrder(const std::vector<size_t>& a_shape,
                        const std::vector<size_t>& b_shape, bool expect_split_k,
                        uint32_t subgraph_flags = 0) {
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder builder(3, subgraph_flags);
  builder.AddInput(type_of<AT>(), a_shape, a_id)
      .AddInput(type_of<BT>(), b_shape, b_id)
      .AddOutput(type_of<float>(), TensorShape({a_shape[0], b_shape[1]}),
                 out_id)
      .AddDot(1, a_id, b_id, YNN_INVALID_VALUE_ID, out_id);

  TestScheduler scheduler(3);
  Runtime runtime(builder.GetSubgraph(), &scheduler,
                  YNN_FLAG_ENABLE_SLINKY_TRACE);

  std::vector<std::string> trace_events;
  std::mutex trace_mutex;  // NOLINT(build/c++11)
  runtime.get()->eval_config.trace_begin =
      [&](const char* name) -> slinky::index_t {
    std::lock_guard<std::mutex> lock(trace_mutex);  // NOLINT(build/c++11)
    trace_events.push_back(name);
    return 0;
  };

  Tensor<AT> a(a_shape);
  Tensor<BT> b(b_shape);
  Tensor<float> out({a_shape[0], b_shape[1]});
  runtime.ReshapeExternalTensor(a.extents(), a.data(), a_id)
      .ReshapeExternalTensor(b.extents(), b.data(), b_id)
      .ReshapeRuntime()
      .SetupExternalTensor(out.data(), out_id)
      .InvokeRuntime();
  EXPECT_EQ(runtime.Status(), ynn_status_success);

  EXPECT_FALSE(trace_events.empty());
  EXPECT_EQ(trace_events.front(), "pipeline");
  bool found_dot = false;
  std::string first_loop;
  for (const std::string& event : trace_events) {
    if (contains(event, "dot")) found_dot = true;
    if (first_loop.empty() &&
        (contains(event, "loop k") || contains(event, "loop d")) &&
        !contains(event, "iteration")) {
      first_loop = event;
    }
  }
  EXPECT_TRUE(found_dot);
  if (expect_split_k) {
    EXPECT_THAT(first_loop, testing::HasSubstr("loop k"));
  } else {
    EXPECT_THAT(first_loop, testing::Not(testing::HasSubstr("loop k")));
  }
}

TEST(DotSchedulingTest, NoSplitK) {
  VerifyDotLoopOrder<float, float>({300, 100}, {100, 400}, false);
}

TEST(DotSchedulingTest, SplitKTrue) {
  VerifyDotLoopOrder<float, float>({300, 8192}, {8192, 400}, true);
}

TEST(DotSchedulingTest, NarrowTypeNoSplitK) {
  VerifyDotLoopOrder<bfloat16, bfloat16>({300, 8192}, {8192, 400}, false,
                                         YNN_FLAG_CONSISTENT_ARITHMETIC);
}

TEST(DotSchedulingTest, NarrowTypeLargeSplitK) {
  VerifyDotLoopOrder<bfloat16, bfloat16>({300, 16384}, {16384, 400}, true,
                                         YNN_FLAG_CONSISTENT_ARITHMETIC);
}

TEST(DotSchedulingTest, SmallMNoSplitK) {
  VerifyDotLoopOrder<float, float>({1, 8192}, {8192, 400}, false);
  VerifyDotLoopOrder<float, float>({16, 8192}, {8192, 400}, false);
  VerifyDotLoopOrder<float, float>({64, 8192}, {8192, 400}, true);
  VerifyDotLoopOrder<bfloat16, bfloat16>({1, 16384}, {16384, 400}, false);
}

ynn_type GetDotInputAType(const ynn_subgraph& subgraph) {
  for (const ynn_node& node : subgraph.nodes) {
    if (node.is_valid() && std::holds_alternative<ynn_node::dot>(node.op)) {
      return subgraph.value(node.inputs[0]).type;
    }
  }
  return ynn_type_invalid;
}

TEST(DotSchedulingTest, Bf16ComputeBoundRewritesToFp32) {
  const ynn_type expected =
      prefer_fp32_dot_for_bf16() ? ynn_type_fp32 : ynn_type_bf16;
  {
    SubgraphBuilder builder(3);
    builder.AddInput(ynn_type_bf16, {4096, 512}, 0)
        .AddInput(ynn_type_bf16, {512, 2048}, 1)
        .AddOutput(ynn_type_fp32, {4096, 2048}, 2)
        .AddDot(1, 0, 1, YNN_INVALID_VALUE_ID, 2);
    const ynn_subgraph& subgraph = *builder.GetSubgraph();
    EXPECT_EQ(GetDotInputAType(subgraph), expected);
    int convert_count = 0;
    for (const ynn_node& node : subgraph.nodes) {
      if (!node.is_valid()) continue;
      if (const auto* unary =
              std::get_if<ynn_node::unary_elementwise>(&node.op)) {
        if (unary->op == ynn_unary_convert) ++convert_count;
      }
      if (std::holds_alternative<ynn_node::pack_b>(node.op)) {
        EXPECT_EQ(subgraph.value(node.inputs[0]).type, ynn_type_bf16);
        EXPECT_EQ(subgraph.value(node.outputs[0]).type, expected);
      }
    }
    EXPECT_EQ(convert_count, expected == ynn_type_fp32 ? 1 : 0);
  }
  {
    SubgraphBuilder builder(3, YNN_FLAG_CONSISTENT_ARITHMETIC);
    builder.AddInput(ynn_type_bf16, {4096, 512}, 0)
        .AddInput(ynn_type_bf16, {512, 2048}, 1)
        .AddOutput(ynn_type_fp32, {4096, 2048}, 2)
        .AddDot(1, 0, 1, YNN_INVALID_VALUE_ID, 2);
    EXPECT_EQ(GetDotInputAType(*builder.GetSubgraph()), ynn_type_bf16);
  }
  {
    // Broadcast B across batch=128 gives b_reuse = 128 * 16 = 2048.
    SubgraphBuilder builder(3);
    builder.AddInput(ynn_type_bf16, {128, 16, 512}, 0)
        .AddInput(ynn_type_bf16, {512, 1024}, 1)
        .AddOutput(ynn_type_fp32, {128, 16, 1024}, 2)
        .AddDot(1, 0, 1, YNN_INVALID_VALUE_ID, 2);
    EXPECT_EQ(GetDotInputAType(*builder.GetSubgraph()), expected);
  }
}

TEST(DotSchedulingTest, Bf16MemoryBoundOrDynamicStaysBf16) {
  for (const auto& [a_shape, b_shape, out_shape] :
       std::vector<std::tuple<std::vector<size_t>, std::vector<size_t>,
                              std::vector<size_t>>>{
           {{11, 1152}, {1152, 2048}, {11, 2048}},
           {{512, 1152}, {1152, 11}, {512, 11}},
           {{256, 256}, {256, 256}, {256, 256}},
           {{0, 512}, {512, 512}, {0, 512}},
           {{512, 0}, {0, 512}, {512, 512}},
       }) {
    SubgraphBuilder builder(3);
    builder.AddInput(ynn_type_bf16, a_shape, 0)
        .AddInput(ynn_type_bf16, b_shape, 1)
        .AddOutput(ynn_type_fp32, out_shape, 2)
        .AddDot(1, 0, 1, YNN_INVALID_VALUE_ID, 2);
    EXPECT_EQ(GetDotInputAType(*builder.GetSubgraph()), ynn_type_bf16);
  }
}

TEST(DotSchedulingTest, Bf16WideningPackBMatchesReference) {
  constexpr size_t M = 1024;
  constexpr size_t K = 515;
  constexpr size_t N = 1019;
  const ynn_type expected =
      prefer_fp32_dot_for_bf16() ? ynn_type_fp32 : ynn_type_bf16;

  Tensor<bfloat16> a({M, K});
  for (size_t i = 0; i < M; ++i) {
    for (size_t k = 0; k < K; ++k) {
      a(i, k) = static_cast<bfloat16>(static_cast<float>((i + k) % 5) - 2.0f);
    }
  }

  for (bool transpose_b : {false, true}) {
    SubgraphBuilder builder(3);
    builder.AddInput(ynn_type_bf16, {M, K}, 0)
        .AddOutput(ynn_type_fp32, {M, N}, 2);
    if (transpose_b) {
      uint32_t b_t_id = YNN_INVALID_VALUE_ID;
      builder.AddInput(ynn_type_bf16, {N, K}, 1)
          .AddTensor(ynn_type_bf16, 2, b_t_id)
          .AddTranspose({1, 0}, 1, b_t_id)
          .AddDot(1, 0, b_t_id, YNN_INVALID_VALUE_ID, 2);
    } else {
      builder.AddInput(ynn_type_bf16, {K, N}, 1)
          .AddDot(1, 0, 1, YNN_INVALID_VALUE_ID, 2);
    }

    ASSERT_EQ(ynn_optimize_subgraph(builder.GetSubgraph(), nullptr, 0),
              ynn_status_success);
    const ynn_subgraph& subgraph = *builder.GetSubgraph();
    EXPECT_EQ(GetDotInputAType(subgraph), expected);

    bool saw_pack_b = false;
    int convert_count = 0;
    for (const ynn_node& node : subgraph.nodes) {
      if (!node.is_valid()) continue;
      EXPECT_FALSE(std::holds_alternative<ynn_node::static_transpose>(node.op));
      if (const auto* unary =
              std::get_if<ynn_node::unary_elementwise>(&node.op)) {
        if (unary->op == ynn_unary_convert) ++convert_count;
      }
      if (const auto* pack_b = std::get_if<ynn_node::pack_b>(&node.op)) {
        EXPECT_EQ(pack_b->transpose, transpose_b);
        EXPECT_EQ(subgraph.value(node.inputs[0]).type, ynn_type_bf16);
        EXPECT_EQ(subgraph.value(node.outputs[0]).type, expected);
        saw_pack_b = true;
      }
    }
    EXPECT_TRUE(saw_pack_b);
    EXPECT_EQ(convert_count, expected == ynn_type_fp32 ? 1 : 0);

    Tensor<bfloat16> b(transpose_b ? std::vector<size_t>{N, K}
                                   : std::vector<size_t>{K, N});
    for (size_t j = 0; j < N; ++j) {
      for (size_t k = 0; k < K; ++k) {
        const bfloat16 val =
            static_cast<bfloat16>(static_cast<float>((j + 2 * k) % 7) - 3.0f);
        if (transpose_b) {
          b(j, k) = val;
        } else {
          b(k, j) = val;
        }
      }
    }
    Tensor<float> out({M, N});
    Runtime runtime(builder.GetSubgraph(), nullptr, /*flags=*/0,
                    /*optimize=*/false);
    ASSERT_EQ(runtime.Status(), ynn_status_success);
    runtime.ReshapeExternalTensor(a.extents(), a.data(), 0)
        .ReshapeExternalTensor(b.extents(), b.data(), 1)
        .ReshapeRuntime()
        .SetupExternalTensor(out.data(), 2)
        .InvokeRuntime();
    ASSERT_EQ(runtime.Status(), ynn_status_success);
    for (size_t i = 0; i < M; i += 63) {
      for (size_t j = 0; j < N; j += 63) {
        float ref = 0.0f;
        for (size_t k = 0; k < K; ++k) {
          const bfloat16 b_val = transpose_b ? b(j, k) : b(k, j);
          ref += static_cast<float>(a(i, k)) * static_cast<float>(b_val);
        }
        EXPECT_NEAR(out(i, j), ref, 1e-2f);
      }
    }
  }
}

TEST(DotSchedulingTest, Bf16WideningPackBGatherDoesNotHoist) {
  constexpr size_t B = 2;
  constexpr size_t M = 1024;
  constexpr size_t K = 512;
  constexpr size_t N = 1024;
  Tensor<bfloat16> w({B, K, N});
  for (size_t b = 0; b < B; ++b) {
    for (size_t k = 0; k < K; ++k) {
      for (size_t j = 0; j < N; ++j) {
        w(b, k, j) = static_cast<bfloat16>(
            static_cast<float>((b + k + 2 * j) % 7) - 3.0f);
      }
    }
  }
  Tensor<bfloat16> a({1, M, K});
  for (size_t i = 0; i < M; ++i) {
    for (size_t k = 0; k < K; ++k) {
      a(0, i, k) =
          static_cast<bfloat16>(static_cast<float>((i + k) % 5) - 2.0f);
    }
  }
  Tensor<int32_t> idx({1, 1, 1});
  idx(0, 0, 0) = 1;

  SubgraphBuilder builder(4);
  uint32_t gathered_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_bf16, {1, M, K}, 0)
      .AddTensor(w, 1)
      .AddInput(ynn_type_int32, {1, 1, 1}, 2)
      .AddOutput(ynn_type_fp32, {1, M, N}, 3)
      .AddTensor(ynn_type_bf16, {1, K, N}, gathered_id)
      .AddGather({0}, 3, 1, 2, gathered_id)
      .AddDot(1, 0, gathered_id, YNN_INVALID_VALUE_ID, 3);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  subgraph.fusion();
  subgraph.invalidate_dead_values();
  const ynn_type expected =
      prefer_fp32_dot_for_bf16() ? ynn_type_fp32 : ynn_type_bf16;
  EXPECT_EQ(GetDotInputAType(subgraph), expected);

  const ynn_node* dot_node = subgraph.get_producer(3);
  ASSERT_NE(dot_node, nullptr);
  if (expected == ynn_type_fp32) {
    // Widening pack_b is not constant-folded, so it must stay below gather to
    // avoid widening every slice of the constant table at runtime.
    const ynn_node* pack_b_node = subgraph.get_producer(dot_node->inputs[1]);
    ASSERT_NE(pack_b_node, nullptr);
    EXPECT_TRUE(std::holds_alternative<ynn_node::pack_b>(pack_b_node->op));
    EXPECT_EQ(subgraph.value(pack_b_node->inputs[0]).type, ynn_type_bf16);
    EXPECT_EQ(subgraph.value(pack_b_node->outputs[0]).type, ynn_type_fp32);
    const ynn_node* gather_node = subgraph.get_producer(pack_b_node->inputs[0]);
    ASSERT_NE(gather_node, nullptr);
    EXPECT_TRUE(std::holds_alternative<ynn_node::gather>(gather_node->op));
    EXPECT_EQ(gather_node->inputs[0], 1u);
  } else {
    const ynn_node* gather_node = subgraph.get_producer(dot_node->inputs[1]);
    ASSERT_NE(gather_node, nullptr);
    EXPECT_TRUE(std::holds_alternative<ynn_node::gather>(gather_node->op));
    const ynn_node* pack_b_node = subgraph.get_producer(gather_node->inputs[0]);
    ASSERT_NE(pack_b_node, nullptr);
    EXPECT_TRUE(std::holds_alternative<ynn_node::pack_b>(pack_b_node->op));
    EXPECT_EQ(pack_b_node->inputs[0], 1u);
  }

  Tensor<float> out({1, M, N});
  Runtime runtime(builder.GetSubgraph());
  ASSERT_EQ(runtime.Status(), ynn_status_success);
  runtime.ReshapeExternalTensor(a.extents(), a.data(), 0)
      .ReshapeExternalTensor(idx.extents(), idx.data(), 2)
      .ReshapeRuntime()
      .SetupExternalTensor(out.data(), 3)
      .InvokeRuntime();
  ASSERT_EQ(runtime.Status(), ynn_status_success);
  for (size_t i = 0; i < M; i += 128) {
    for (size_t j = 0; j < N; j += 128) {
      float ref = 0.0f;
      for (size_t k = 0; k < K; ++k) {
        ref += static_cast<float>(a(0, i, k)) * static_cast<float>(w(1, k, j));
      }
      EXPECT_NEAR(out(0, i, j), ref, 1e-2f);
    }
  }
}

TEST(DotSchedulingTest, Bf16WideningPackBEdgeCases) {
  auto run_pack = [](size_t k, size_t n, size_t tile_k, size_t block_n,
                     bool transpose, bool broadcast_k, bool broadcast_n) {
    const size_t in_k = broadcast_k ? 1 : k;
    const size_t in_n = broadcast_n ? 1 : n;
    const std::vector<size_t> raw_shape =
        transpose ? std::vector<size_t>{in_n, in_k}
                  : std::vector<size_t>{in_k, in_n};
    const std::vector<size_t> bcast_shape =
        transpose ? std::vector<size_t>{n, k} : std::vector<size_t>{k, n};

    SubgraphBuilder builder(2);
    builder.AddInput(ynn_type_bf16, raw_shape, 0);
    uint32_t pack_in_id = 0;
    if (broadcast_k || broadcast_n) {
      pack_in_id = YNN_INVALID_VALUE_ID;
      builder.AddTensor(ynn_type_bf16, bcast_shape, pack_in_id)
          .AddBroadcast(bcast_shape, 0, pack_in_id);
    }

    dot_kernel fake_kernel = {};
    fake_kernel.tile_k = tile_k;
    fake_kernel.tile_n = block_n;
    fake_kernel.block_n = block_n;
    fake_kernel.max_block_n = block_n;
    const dot_type type = {ynn_type_fp32, ynn_type_fp32, ynn_type_fp32};
    ynn_subgraph& subgraph = *builder.GetSubgraph();
    const uint32_t packed_id =
        define_pack_b(subgraph, type, fake_kernel, /*num_k_dims=*/1, pack_in_id,
                      transpose);
    const auto actual_block_n_opt =
        as_constant(subgraph.value(packed_id).extent(1));
    ASSERT_TRUE(actual_block_n_opt.has_value());
    const size_t actual_block_n = static_cast<size_t>(*actual_block_n_opt);
    const size_t blocks_n = (n + actual_block_n - 1) / actual_block_n;
    const size_t tiles_k = (k + tile_k - 1) / tile_k;
    const std::vector<size_t> out_shape = {blocks_n, tiles_k, actual_block_n,
                                           tile_k};
    builder.AddOutput(ynn_type_fp32, out_shape, 1).AddCopy(packed_id, 1);

    Tensor<bfloat16> input(raw_shape);
    for (size_t i = 0; i < input.size(); ++i) {
      input.data()[i] =
          static_cast<bfloat16>(static_cast<float>((i % 11) - 5) * 0.5f);
    }
    Tensor<float> out(out_shape);
    Runtime runtime(builder.GetSubgraph());
    ASSERT_EQ(runtime.Status(), ynn_status_success);
    runtime.ReshapeExternalTensor(input.extents(), input.data(), 0)
        .ReshapeRuntime()
        .SetupExternalTensor(out.data(), 1)
        .InvokeRuntime();
    ASSERT_EQ(runtime.Status(), ynn_status_success);

    for (size_t no = 0; no < blocks_n; ++no) {
      for (size_t ko = 0; ko < tiles_k; ++ko) {
        for (size_t ni = 0; ni < actual_block_n; ++ni) {
          for (size_t ki = 0; ki < tile_k; ++ki) {
            const size_t j = no * actual_block_n + ni;
            const size_t kk = ko * tile_k + ki;
            float expected_val = 0.0f;
            if (j < n && kk < k) {
              const size_t rj = broadcast_n ? 0 : j;
              const size_t rk = broadcast_k ? 0 : kk;
              const bfloat16 v = transpose ? input(rj, rk) : input(rk, rj);
              expected_val = static_cast<float>(v);
            }
            ASSERT_EQ(out(no, ko, ni, ki), expected_val)
                << "k=" << k << " n=" << n << " tile_k=" << tile_k
                << " block_n=" << block_n << " transpose=" << transpose
                << " bcast_k=" << broadcast_k << " bcast_n=" << broadcast_n
                << " at (" << no << "," << ko << "," << ni << "," << ki << ")";
          }
        }
      }
    }
  };

  // Non-transposed tile_k > 1 (interleave scratch path) with odd tails.
  run_pack(/*k=*/19, /*n=*/23, /*tile_k=*/2, /*block_n=*/16,
           /*transpose=*/false, /*broadcast_k=*/false, /*broadcast_n=*/false);
  // Broadcast along N (stride_n == 0) and along K (stride_k == 0).
  run_pack(/*k=*/19, /*n=*/23, /*tile_k=*/1, /*block_n=*/16,
           /*transpose=*/false, /*broadcast_k=*/false, /*broadcast_n=*/true);
  run_pack(/*k=*/19, /*n=*/23, /*tile_k=*/1, /*block_n=*/16,
           /*transpose=*/false, /*broadcast_k=*/true, /*broadcast_n=*/false);
  // Heap scratch fallback (tile_k * block_n * 2 > 8192).
  run_pack(/*k=*/3, /*n=*/4100, /*tile_k=*/1, /*block_n=*/4112,
           /*transpose=*/true, /*broadcast_k=*/false, /*broadcast_n=*/false);
}

TEST(DotSchedulingTest, Bf16RaggedDotComputeBoundRewrites) {
  constexpr size_t G = 2;
  constexpr size_t M = 2048;
  constexpr size_t K = 512;
  constexpr size_t N = 1024;
  uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  builder.AddInput(ynn_type_bf16, {M, K}, 0)
      .AddInput(ynn_type_bf16, {G, K, N}, 1)
      .AddInput(ynn_type_int32, {M, 1}, 2)
      .AddOutput(ynn_type_fp32, {M, N}, out_id);
  ASSERT_EQ(ynn_define_ragged_dot(builder.GetSubgraph(), /*num_k_dims=*/1, 0, 1,
                                  YNN_INVALID_VALUE_ID, 2, &out_id,
                                  /*flags=*/0),
            ynn_status_success);
  const ynn_type expected =
      prefer_fp32_dot_for_bf16() ? ynn_type_fp32 : ynn_type_bf16;
  EXPECT_EQ(GetDotInputAType(*builder.GetSubgraph()), expected);
}

TEST(DotSchedulingTest, RaggedDotDecodeParallelizesAcrossActiveGroups) {
  constexpr size_t G = 64;
  constexpr size_t M = 8;
  constexpr size_t K = 256;
  constexpr size_t N = 256;

  Tensor<uint8_t> a({M, K});
  Tensor<int8_t> b({G, K, N});
  Tensor<int32_t> rg({M, 1});
  for (size_t i = 0; i < a.size(); ++i) {
    a.data()[i] = static_cast<uint8_t>((i % 7) + 1);
  }
  for (size_t i = 0; i < b.size(); ++i) {
    b.data()[i] = static_cast<int8_t>((i % 5) - 2);
  }
  const int32_t groups[M] = {3, 11, 19, 27, 35, 43, 51, 59};
  for (size_t i = 0; i < M; ++i) {
    rg(i, 0) = groups[i];
  }

  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t rg_id = 2;
  uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  builder.AddInput(ynn_type_uint8, {0, K}, a_id)
      .AddTensor(b, b_id)
      .AddInput(ynn_type_int32, {0, 1}, rg_id)
      .AddOutput(ynn_type_int32, TensorShape(2), out_id);
  ASSERT_EQ(
      ynn_define_ragged_dot(builder.GetSubgraph(), /*num_k_dims=*/1, a_id, b_id,
                            YNN_INVALID_VALUE_ID, rg_id, &out_id, /*flags=*/0),
      ynn_status_success);

  ASSERT_EQ(ynn_optimize_subgraph(builder.GetSubgraph(), nullptr, 0),
            ynn_status_success);
  TestScheduler scheduler(3);
  Runtime runtime(builder.GetSubgraph(), &scheduler, /*flags=*/0,
                  /*optimize=*/false);
  ASSERT_EQ(runtime.Status(), ynn_status_success);

  // Empty batch (M = 0) reshapes and invokes cleanly with a thread pool.
  uint8_t dummy_a = 0;
  int32_t dummy_rg = 0;
  int32_t dummy_out = 0;
  runtime.ReshapeExternalTensor({0, K}, &dummy_a, a_id)
      .ReshapeExternalTensor({0, 1}, &dummy_rg, rg_id)
      .ReshapeRuntime()
      .SetupExternalTensor(&dummy_out, out_id)
      .InvokeRuntime();
  ASSERT_EQ(runtime.Status(), ynn_status_success);

  // Decode batch (M = 8, G = 64): a single [8, 256] x [256, 256] slice would
  // collapse to 1 serial task, but streaming 8 active expert slices must split
  // N across worker threads.
  Tensor<int32_t> out({M, N});
  runtime.ReshapeExternalTensor(a.extents(), a.data(), a_id)
      .ReshapeExternalTensor(rg.extents(), rg.data(), rg_id)
      .ReshapeRuntime()
      .SetupExternalTensor(out.data(), out_id);
  const size_t tasks_before = scheduler.task_count();
  runtime.InvokeRuntime();
  ASSERT_EQ(runtime.Status(), ynn_status_success);
  EXPECT_EQ(scheduler.task_count() - tasks_before, 3u);

  for (size_t row = 0; row < M; ++row) {
    const size_t g = static_cast<size_t>(rg(row, 0));
    for (size_t j = 0; j < N; ++j) {
      int32_t expected = 0;
      for (size_t k = 0; k < K; ++k) {
        expected +=
            static_cast<int32_t>(a(row, k)) * static_cast<int32_t>(b(g, k, j));
      }
      ASSERT_EQ(out(row, j), expected);
    }
  }
}

TEST(DotSchedulingTest, RaggedDotPrefillSplitsOuterM) {
  constexpr size_t G = 8;
  constexpr size_t M = 1024;
  constexpr size_t K = 256;
  constexpr size_t N = 16;

  Tensor<uint8_t> a({M, K});
  Tensor<int8_t> b({G, K, N});
  Tensor<int32_t> rg({M, 1});
  for (size_t i = 0; i < a.size(); ++i) {
    a.data()[i] = static_cast<uint8_t>((i % 7) + 1);
  }
  for (size_t i = 0; i < b.size(); ++i) {
    b.data()[i] = static_cast<int8_t>((i % 5) - 2);
  }
  for (size_t i = 0; i < M; ++i) {
    rg(i, 0) = static_cast<int32_t>((i * G) / M);
  }

  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t rg_id = 2;
  uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  builder.AddInput(ynn_type_uint8, a.extents(), a_id)
      .AddTensor(b, b_id)
      .AddInput(ynn_type_int32, rg.extents(), rg_id)
      .AddOutput(ynn_type_int32, std::vector<size_t>{M, N}, out_id);
  ASSERT_EQ(
      ynn_define_ragged_dot(builder.GetSubgraph(), /*num_k_dims=*/1, a_id, b_id,
                            YNN_INVALID_VALUE_ID, rg_id, &out_id, /*flags=*/0),
      ynn_status_success);

  // N = 16 fits in a single N-block, so parallel tasks can only come from
  // splitting outer M across sorted `row_group` slices.
  ASSERT_EQ(ynn_optimize_subgraph(builder.GetSubgraph(), nullptr, 0),
            ynn_status_success);
  TestScheduler scheduler(3);
  Runtime runtime(builder.GetSubgraph(), &scheduler, /*flags=*/0,
                  /*optimize=*/false);
  ASSERT_EQ(runtime.Status(), ynn_status_success);

  Tensor<int32_t> out({M, N});
  runtime.SetupExternalTensor(a.data(), a_id)
      .SetupExternalTensor(rg.data(), rg_id)
      .SetupExternalTensor(out.data(), out_id)
      .ReshapeRuntime();
  const size_t tasks_before = scheduler.task_count();
  runtime.InvokeRuntime();
  ASSERT_EQ(runtime.Status(), ynn_status_success);
  EXPECT_GT(scheduler.task_count() - tasks_before, 0u);

  for (size_t row = 0; row < M; ++row) {
    const size_t g = static_cast<size_t>(rg(row, 0));
    for (size_t j = 0; j < N; ++j) {
      int32_t expected = 0;
      for (size_t k = 0; k < K; ++k) {
        expected +=
            static_cast<int32_t>(a(row, k)) * static_cast<int32_t>(b(g, k, j));
      }
      ASSERT_EQ(out(row, j), expected);
    }
  }
}

}  // namespace
}  // namespace ynn
