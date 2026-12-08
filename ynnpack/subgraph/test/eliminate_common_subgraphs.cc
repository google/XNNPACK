// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cstddef>
#include <cstdint>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/subgraph/subgraph.h"
#include "ynnpack/subgraph/test/matchers.h"
#include "ynnpack/subgraph/test/subgraph_builder.h"

namespace ynn {

using ::testing::AllOf;
using ::testing::Not;

TEST(eliminate_common_subgraphs, simple_binary) {
  // Graph:
  // input_id + input_id -> temp1_id -> output1_id
  // input_id + input_id -> temp2_id -> output2_id
  //
  // Graph after eliminate_common_subgraphs:
  // input_id + input_id -> temp1_id -> output1_id
  //                                  \ -> output2_id
  const uint32_t input_id = 0;
  const uint32_t output1_id = 1;
  const uint32_t output2_id = 2;
  uint32_t temp1_id = YNN_INVALID_VALUE_ID;
  uint32_t temp2_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(3);
  builder.AddInput(type_of<float>(), 1, input_id)
      .AddOutput(type_of<float>(), 1, output1_id)
      .AddOutput(type_of<float>(), 1, output2_id)
      .AddTensor(type_of<float>(), 1, temp1_id)
      .AddTensor(type_of<float>(), 1, temp2_id);

  // temp1 = input + input.
  builder.AddBinary(ynn_binary_add, input_id, input_id, temp1_id);
  // temp2 = input + input (should be eliminate_common_subgraphs'd).
  builder.AddBinary(ynn_binary_add, input_id, input_id, temp2_id);
  builder.AddCopy(temp1_id, output1_id);
  builder.AddCopy(temp2_id, output2_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ASSERT_THAT(subgraph, HasValidNodeCount(4));  // 2 add, 2 copy.

  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(
      subgraph,
      AllOf(HasValidNodeCount(3),  // 1 add, 2 copy.
            HasValidValueIds(input_id, temp1_id, output1_id, output2_id),
            Not(HasValidValueId(temp2_id))));
  EXPECT_THAT(ProducerOf(output2_id, subgraph), InputsAre(temp1_id));
  EXPECT_THAT(ProducerOf(output1_id, subgraph), InputsAre(temp1_id));
}

TEST(eliminate_common_subgraphs, chained) {
  // Graph:
  // input_id -> (negate) -> b1_id -> (abs) -> c1_id -> (copy) -> output1_id
  //           \ -> (negate) -> b2_id -> (abs) -> c2_id -> (copy) -> output2_id
  //
  // Graph after eliminate_common_subgraphs:
  // input_id -> (negate) -> b1_id -> (abs) c1_id -> (copy) -> output1_id
  //                                               \ -> (copy) -> output2_id
  const uint32_t input_id = 0;
  const uint32_t output1_id = 1;
  const uint32_t output2_id = 2;
  uint32_t b1_id = YNN_INVALID_VALUE_ID;
  uint32_t b2_id = YNN_INVALID_VALUE_ID;
  uint32_t c1_id = YNN_INVALID_VALUE_ID;
  uint32_t c2_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(3);
  builder.AddInput(type_of<float>(), 1, input_id)
      .AddOutput(type_of<float>(), 1, output1_id)
      .AddOutput(type_of<float>(), 1, output2_id)
      .AddTensor(type_of<float>(), 1, b1_id)
      .AddTensor(type_of<float>(), 1, b2_id)
      .AddTensor(type_of<float>(), 1, c1_id)
      .AddTensor(type_of<float>(), 1, c2_id);

  builder.AddUnary(ynn_unary_negate, input_id, b1_id);
  builder.AddUnary(ynn_unary_negate, input_id, b2_id);
  builder.AddUnary(ynn_unary_abs, b1_id, c1_id);
  builder.AddUnary(ynn_unary_abs, b2_id, c2_id);
  builder.AddCopy(c1_id, output1_id);
  builder.AddCopy(c2_id, output2_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ASSERT_THAT(subgraph, HasValidNodeCount(6));  // 2 negate, 2 abs, 2 copy.

  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(4),  // 1 negate, 1 abs, 2 copy.
                              HasValidValueIds(input_id, b1_id, c1_id,
                                               output1_id, output2_id),
                              Not(HasValidValueIds(b2_id, c2_id))));
  EXPECT_THAT(ProducerOf(output1_id, subgraph), InputsAre(c1_id));
  EXPECT_THAT(ProducerOf(output2_id, subgraph), InputsAre(c1_id));
}

TEST(eliminate_common_subgraphs, diamond_reconvergence) {
  // Graph:
  // input_id -> (abs) -> a_id -> (negate) -> b_id
  //                            \ -> (negate) -> c_id
  // b_id + b_id -> d_id -> (copy) -> output1_id
  // c_id + c_id -> e_id -> (copy) -> output2_id
  //
  // Graph after eliminate_common_subgraphs:
  // input_id -> (abs) -> a_id -> (negate) -> b_id
  // b_id + b_id -> d_id -> (copy) -> output1_id
  //                          \ -> (copy) -> output2_id
  const uint32_t input_id = 0;
  const uint32_t output1_id = 1;
  const uint32_t output2_id = 2;
  uint32_t a_id = YNN_INVALID_VALUE_ID;
  uint32_t b_id = YNN_INVALID_VALUE_ID;
  uint32_t c_id = YNN_INVALID_VALUE_ID;
  uint32_t d_id = YNN_INVALID_VALUE_ID;
  uint32_t e_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(3);
  builder.AddInput(type_of<float>(), 1, input_id)
      .AddOutput(type_of<float>(), 1, output1_id)
      .AddOutput(type_of<float>(), 1, output2_id)
      .AddTensor(type_of<float>(), 1, a_id)
      .AddTensor(type_of<float>(), 1, b_id)
      .AddTensor(type_of<float>(), 1, c_id)
      .AddTensor(type_of<float>(), 1, d_id)
      .AddTensor(type_of<float>(), 1, e_id);

  builder.AddUnary(ynn_unary_abs, input_id, a_id);
  builder.AddUnary(ynn_unary_negate, a_id, b_id);
  builder.AddUnary(ynn_unary_negate, a_id, c_id);
  builder.AddBinary(ynn_binary_add, b_id, b_id, d_id);
  builder.AddBinary(ynn_binary_add, c_id, c_id, e_id);
  builder.AddCopy(d_id, output1_id);
  builder.AddCopy(e_id, output2_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  // Nodes: Abs, Negate, Negate, Add, Add, Copy, Copy = 7 nodes.
  ASSERT_THAT(subgraph, HasValidNodeCount(7));

  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  // Expected: Abs, Negate, Add, Copy, Copy = 5 nodes.
  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(5),
                              HasValidValueIds(input_id, a_id, b_id, d_id,
                                               output1_id, output2_id),
                              Not(HasValidValueIds(c_id, e_id))));
  EXPECT_THAT(ProducerOf(output1_id, subgraph), InputsAre(d_id));
  EXPECT_THAT(ProducerOf(output2_id, subgraph), InputsAre(d_id));
}

TEST(eliminate_common_subgraphs, no_merge_different_ops) {
  // Graph:
  // input_id + input_id -> t1_id -> output1_id
  // input_id * input_id -> t2_id -> output2_id
  //
  // Graph after eliminate_common_subgraphs:
  // input_id + input_id -> t1_id -> output1_id
  // input_id * input_id -> t2_id -> output2_id
  const uint32_t input_id = 0;
  const uint32_t output1_id = 1;
  const uint32_t output2_id = 2;
  uint32_t t1_id = YNN_INVALID_VALUE_ID;
  uint32_t t2_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(3);
  builder.AddInput(type_of<float>(), 1, input_id)
      .AddOutput(type_of<float>(), 1, output1_id)
      .AddOutput(type_of<float>(), 1, output2_id)
      .AddTensor(type_of<float>(), 1, t1_id)
      .AddTensor(type_of<float>(), 1, t2_id);

  builder.AddBinary(ynn_binary_add, input_id, input_id, t1_id);
  builder.AddBinary(ynn_binary_multiply, input_id, input_id, t2_id);
  builder.AddCopy(t1_id, output1_id);
  builder.AddCopy(t2_id, output2_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ASSERT_THAT(subgraph, HasValidNodeCount(4));  // Add, Mul, Copy, Copy.

  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  // No change.
  EXPECT_THAT(subgraph, AllOf(HasValidNodeCount(4),
                              HasValidValueIds(input_id, t1_id, t2_id,
                                               output1_id, output2_id)));
}

TEST(eliminate_common_subgraphs, no_merge_different_inputs) {
  // Graph:
  // input1_id + input1_id -> t1_id -> output1_id
  // input1_id + input2_id -> t2_id -> output2_id
  //
  // Graph after eliminate_common_subgraphs:
  // input1_id + input1_id -> t1_id -> output1_id
  // input1_id + input2_id -> t2_id -> output2_id
  const uint32_t input1_id = 0;
  const uint32_t input2_id = 1;
  const uint32_t output1_id = 2;
  const uint32_t output2_id = 3;
  uint32_t t1_id = YNN_INVALID_VALUE_ID;
  uint32_t t2_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(4);
  builder.AddInput(type_of<float>(), 1, input1_id)
      .AddInput(type_of<float>(), 1, input2_id)
      .AddOutput(type_of<float>(), 1, output1_id)
      .AddOutput(type_of<float>(), 1, output2_id)
      .AddTensor(type_of<float>(), 1, t1_id)
      .AddTensor(type_of<float>(), 1, t2_id);

  builder.AddBinary(ynn_binary_add, input1_id, input1_id, t1_id);
  builder.AddBinary(ynn_binary_add, input1_id, input2_id, t2_id);
  builder.AddCopy(t1_id, output1_id);
  builder.AddCopy(t2_id, output2_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ASSERT_THAT(subgraph, HasValidNodeCount(4));  // Add, Add, Copy, Copy.

  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  // No change.
  EXPECT_THAT(subgraph, AllOf(HasValidNodeCount(4),
                              HasValidValueIds(input1_id, input2_id, t1_id,
                                               t2_id, output1_id, output2_id)));
}

TEST(eliminate_common_subgraphs, no_merge_different_output_rank) {
  // Two iota nodes with the same begin/stride inputs but different ranks:
  // iota(begin, stride) -> rank-1 temp1 -> output1
  // iota(begin, stride) -> rank-2 temp2 -> output2
  // Must NOT be merged by CSE.
  const uint32_t begin_id = 0;
  const uint32_t stride_id = 1;
  const uint32_t output1_id = 2;
  const uint32_t output2_id = 3;
  uint32_t temp1_id = YNN_INVALID_VALUE_ID;
  uint32_t temp2_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(4);
  builder.AddInput(type_of<int32_t>(), 0, begin_id)
      .AddInput(type_of<int32_t>(), 0, stride_id)
      .AddOutput(type_of<int32_t>(), 1, output1_id)
      .AddOutput(type_of<int32_t>(), 2, output2_id)
      .AddTensor(type_of<int32_t>(), 1, temp1_id)
      .AddTensor(type_of<int32_t>(), 2, temp2_id);

  builder.AddIota(type_of<int32_t>(), {4}, begin_id, stride_id, temp1_id);
  builder.AddIota(type_of<int32_t>(), {4, 4}, begin_id, stride_id, temp2_id);
  builder.AddCopy(temp1_id, output1_id);
  builder.AddCopy(temp2_id, output2_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ASSERT_THAT(subgraph, HasValidNodeCount(4));  // Iota, Iota, Copy, Copy.

  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  // No merge because output ranks differ.
  EXPECT_THAT(subgraph,
              AllOf(HasValidNodeCount(4),
                    HasValidValueIds(begin_id, stride_id, temp1_id, temp2_id,
                                     output1_id, output2_id)));
}

TEST(eliminate_common_subgraphs, no_merge_different_params) {
  // Graph:
  // input_id -> log1p(input, 1.0) -> t1 \
  //                                       -> add(t1, t2) -> output_id
  // input_id -> log1p(input, -1.0) -> t2 /
  // Must NOT be merged by CSE.
  const uint32_t input_id = 0;
  const uint32_t output_id = 1;
  uint32_t t1_id = YNN_INVALID_VALUE_ID;
  uint32_t t2_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(2);
  builder.AddInput(type_of<float>(), 1, input_id)
      .AddOutput(type_of<float>(), 1, output_id)
      .AddTensor(type_of<float>(), 1, t1_id)
      .AddTensor(type_of<float>(), 1, t2_id);

  builder.AddUnary(ynn_unary_log1p, input_id, t1_id);
  builder.AddUnary(ynn_unary_log1p, input_id, t2_id);
  builder.AddBinary(ynn_binary_add, t1_id, t2_id, output_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ynn_node* producer2 = subgraph.get_producer(t2_id);
  ASSERT_NE(producer2, nullptr);
  std::get<ynn_node::unary_elementwise>(producer2->op)
      .params.log1p.input_multiplier = -1.0f;

  ASSERT_THAT(subgraph, HasValidNodeCount(3));  // log1p, log1p, add.

  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  // Must not be merged because params differ.
  EXPECT_THAT(subgraph,
              AllOf(HasValidNodeCount(3),
                    HasValidValueIds(input_id, t1_id, t2_id, output_id)));
  EXPECT_THAT(ProducerOf(output_id, subgraph), InputsAre(t1_id, t2_id));
}

TEST(eliminate_common_subgraphs, no_merge_dot_symmetric_b) {
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t c_id = 2;
  const uint32_t output_id = 3;
  uint32_t t1_id = YNN_INVALID_VALUE_ID;
  uint32_t t2_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(4);
  builder.AddInput(ynn_type_int8, {4, 16}, a_id)
      .AddInput(ynn_type_int8, {16, 8}, b_id)
      .AddInput(ynn_type_int32, {4, 8}, c_id)
      .AddOutput(ynn_type_int32, {4, 8}, output_id)
      .AddTensor(ynn_type_int32, {4, 8}, t1_id)
      .AddTensor(ynn_type_int32, {4, 8}, t2_id);

  builder.AddDot(1, a_id, b_id, c_id, t1_id, /*flags=*/0);
  builder.AddDot(1, a_id, b_id, c_id, t2_id, YNN_NODE_FLAG_SYMMETRIC_B);
  builder.AddBinary(ynn_binary_add, t1_id, t2_id, output_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  EXPECT_THAT(ProducerOf(output_id, subgraph), InputsAre(t1_id, t2_id));
}

TEST(eliminate_common_subgraphs,
     no_merge_dynamic_quantization_symmetric_and_asymmetric) {
  const uint32_t min_max_id = 0;
  const uint32_t output_id = 1;
  uint32_t scale1_id = YNN_INVALID_VALUE_ID;
  uint32_t scale2_id = YNN_INVALID_VALUE_ID;
  uint32_t zp2_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(2);
  builder.AddInput(ynn_type_fp32, {2, 4}, min_max_id)
      .AddOutput(ynn_type_fp32, {4}, output_id)
      .AddTensor(ynn_type_fp32, {4}, scale1_id)
      .AddTensor(ynn_type_fp32, {4}, scale2_id)
      .AddTensor(ynn_type_int32, {4}, zp2_id);

  ASSERT_EQ(ynn_define_dynamic_quantization(builder.GetSubgraph(), min_max_id,
                                            ynn_type_int8, nullptr, &scale1_id,
                                            /*flags=*/0),
            ynn_status_success);
  ASSERT_EQ(ynn_define_dynamic_quantization(builder.GetSubgraph(), min_max_id,
                                            ynn_type_int8, &zp2_id, &scale2_id,
                                            /*flags=*/0),
            ynn_status_success);
  builder.AddBinary(ynn_binary_add, scale1_id, scale2_id, output_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  EXPECT_THAT(ProducerOf(output_id, subgraph), InputsAre(scale1_id, scale2_id));
}

TEST(eliminate_common_subgraphs, no_merge_pack_b_different_layout) {
  const uint32_t b_id = 0;
  const uint32_t out1_id = 1;
  const uint32_t out2_id = 2;
  const uint32_t out3_id = 3;
  const uint32_t out4_id = 4;

  SubgraphBuilder builder(5);
  builder.AddInput(ynn_type_int8, {16, 32}, b_id)
      .AddOutput(ynn_type_int8, 4, out1_id)
      .AddOutput(ynn_type_int8, 4, out2_id)
      .AddOutput(ynn_type_int8, 4, out3_id)
      .AddOutput(ynn_type_int8, 4, out4_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  auto add_pack_b = [&](size_t tile_k, int block_n) -> uint32_t {
    ynn_value& packed = subgraph.new_internal_value(ynn_type_int8);
    packed.extents = {tile_k, block_n, 4, 2};
    ynn_node node;
    node.inputs = {b_id};
    node.outputs = {packed.id};
    node.op = ynn_node::pack_b{/*transpose=*/false, tile_k, block_n};
    subgraph.add_node(std::move(node));
    return packed.id;
  };

  const uint32_t packed_a1 = add_pack_b(/*tile_k=*/4, /*block_n=*/16);
  const uint32_t packed_a2 = add_pack_b(/*tile_k=*/4, /*block_n=*/16);
  const uint32_t packed_diff_k = add_pack_b(/*tile_k=*/8, /*block_n=*/16);
  const uint32_t packed_diff_n = add_pack_b(/*tile_k=*/4, /*block_n=*/32);

  builder.AddCopy(packed_a1, out1_id)
      .AddCopy(packed_a2, out2_id)
      .AddCopy(packed_diff_k, out3_id)
      .AddCopy(packed_diff_n, out4_id);

  subgraph.eliminate_common_subgraphs();
  subgraph.invalidate_dead_values();

  // Identical pack_b layouts merge; distinct tile_k or block_n stay separate.
  EXPECT_THAT(ProducerOf(out1_id, subgraph), InputsAre(packed_a1));
  EXPECT_THAT(ProducerOf(out2_id, subgraph), InputsAre(packed_a1));
  EXPECT_THAT(ProducerOf(out3_id, subgraph), InputsAre(packed_diff_k));
  EXPECT_THAT(ProducerOf(out4_id, subgraph), InputsAre(packed_diff_n));
}

}  // namespace ynn
