// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/subgraph/subgraph.h"
#include "ynnpack/subgraph/test/subgraph_builder.h"

namespace ynn {

TEST(subgraphs, input_reused) {
  // This subgraph computes x = abs(a) - a.
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  SubgraphBuilder builder(2);
  uint32_t a_sq_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 1, a_id)
      .AddOutput(ynn_type_fp32, 1, x_id)
      .AddTensor(ynn_type_fp32, 1, a_sq_id);
  builder.AddUnary(ynn_unary_abs, a_id, a_sq_id)
      .AddBinary(ynn_binary_subtract, a_sq_id, a_id, x_id);

  Runtime runtime(builder.GetSubgraph());

  const size_t n = 10;
  std::vector<float> a(n);
  std::iota(a.begin(), a.end(), -4);

  // Copy a and use it for both the input and output, which requires that we
  // don't try to alias abs(a) with the output.
  std::vector<float> x(a);

  runtime.ReshapeExternalTensor({n}, x.data(), a_id)
      .ReshapeExternalTensor({n}, x.data(), x_id)
      .ReshapeRuntime()
      .InvokeRuntime();
  ASSERT_EQ(runtime.Status(), ynn_status_success);

  for (size_t i = 0; i < n; ++i) {
    ASSERT_EQ(x[i], std::abs(a[i]) - a[i]);
  }
}

TEST(subgraphs, static_tensor_cache) {
  SubgraphBuilder builder(0);

  uint32_t id1 = YNN_INVALID_VALUE_ID;
  uint32_t id2 = YNN_INVALID_VALUE_ID;
  uint32_t id3 = YNN_INVALID_VALUE_ID;
#ifdef YNN_ENABLE_FP64
  uint32_t id4 = YNN_INVALID_VALUE_ID;
#endif

  static constexpr float data1[] = {1.0f, 2.0f, 3.0f};
  static constexpr float data2[] = {1.0f, 2.0f, 3.0f};
  static constexpr float data3[] = {1.0f, 2.0f, 4.0f};

  builder.AddTensor(ynn_type_fp32, {3}, id1, data1);
  builder.AddTensor(ynn_type_fp32, {3}, id2, data2);
  builder.AddTensor(ynn_type_fp32, {3}, id3, data3);

  EXPECT_EQ(id1, id2);
  EXPECT_NE(id1, id3);

#ifdef YNN_ENABLE_FP64
  static constexpr double data4[] = {1.0f, 2.0f, 3.0f};
  builder.AddTensor(ynn_type_fp64, {3}, id4, data4);
  EXPECT_NE(id1, id4);
#endif

  // Test with dims = nullptr (scalar)
  uint32_t id5 = YNN_INVALID_VALUE_ID;
  uint32_t id6 = YNN_INVALID_VALUE_ID;
  static constexpr float scalar1 = 5.0f;
  static constexpr float scalar2 = 5.0f;
  static constexpr float scalar3 = 6.0f;
  builder.AddTensor(ynn_type_fp32, {}, id5, &scalar1);
  builder.AddTensor(ynn_type_fp32, {}, id6, &scalar2);
  EXPECT_EQ(id5, id6);

  uint32_t id7 = YNN_INVALID_VALUE_ID;
  builder.AddTensor(ynn_type_fp32, {}, id7, &scalar3);
  EXPECT_NE(id5, id7);
}

TEST(subgraphs, topological_sort_reversed_and_cycles) {
  const uint32_t x_id = 0;
  const uint32_t out_id = 1;
  SubgraphBuilder builder(2);
  builder.AddInput(ynn_type_fp32, {4}, x_id)
      .AddOutput(ynn_type_fp32, {4}, out_id);

  constexpr int kChainLen = 8;
  uint32_t prev = x_id;
  std::vector<uint32_t> expected_outputs;
  for (int i = 0; i < kChainLen; ++i) {
    uint32_t next = (i + 1 == kChainLen) ? out_id : YNN_INVALID_VALUE_ID;
    if (next == YNN_INVALID_VALUE_ID) {
      builder.AddTensor(ynn_type_fp32, {4}, next);
    }
    builder.AddUnary(ynn_unary_negate, prev, next);
    expected_outputs.push_back(next);
    prev = next;
  }

  // Add an invalid node and a 2-node cycle, then reverse all nodes.
  ynn_subgraph& subgraph = *builder.GetSubgraph();
  uint32_t c0 = YNN_INVALID_VALUE_ID;
  uint32_t c1 = YNN_INVALID_VALUE_ID;
  builder.AddTensor(ynn_type_fp32, {4}, c0)
      .AddTensor(ynn_type_fp32, {4}, c1);
  builder.AddUnary(ynn_unary_abs, c1, c0);
  builder.AddUnary(ynn_unary_abs, c0, c1);
  subgraph.nodes.emplace_back();
  subgraph.nodes.back().invalidate();
  std::reverse(subgraph.nodes.begin(), subgraph.nodes.end());

  subgraph.topological_sort();

  ASSERT_EQ(subgraph.nodes.size(), expected_outputs.size());
  for (size_t i = 0; i < expected_outputs.size(); ++i) {
    EXPECT_EQ(subgraph.nodes[i].outputs[0], expected_outputs[i]);
  }
}

}  // namespace ynn
