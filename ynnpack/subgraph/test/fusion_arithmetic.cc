// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ynnpack/base/test/tensor.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/kernels/binary/binary.h"
#include "ynnpack/kernels/dequantize_dot/dequantize_dot.h"
#include "ynnpack/kernels/ternary/ternary.h"
#include "ynnpack/subgraph/dot.h"
#include "ynnpack/subgraph/elementwise.h"
#include "ynnpack/subgraph/subgraph.h"
#include "ynnpack/subgraph/test/matchers.h"
#include "ynnpack/subgraph/test/subgraph_builder.h"

namespace ynn {

using ::testing::AllOf;
using ::testing::ElementsAre;

TEST(fusion, multiply_add) {
  // rewrite add(multiply(a, b), c) -> multiply_add(a, b, c)
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t c_id = 2;
  const uint32_t x_id = 3;
  SubgraphBuilder builder(4);
  uint32_t ab_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddInput(ynn_type_fp32, 2, b_id)
      .AddInput(ynn_type_fp32, 2, c_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, ab_id);
  builder.AddBinary(ynn_binary_multiply, a_id, b_id, ab_id)
      .AddBinary(ynn_binary_add, ab_id, c_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsTernary(ternary_op::multiply_add), HasInputCount(3)));
}

TEST(fusion, square_add) {
  // rewrite add(square(a), c) -> multiply_add(a, a, c)
  const uint32_t a_id = 0;
  const uint32_t c_id = 1;
  const uint32_t x_id = 2;
  SubgraphBuilder builder(3);
  uint32_t a2_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddInput(ynn_type_fp32, 2, c_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, a2_id);
  builder.AddUnary(ynn_unary_square, a_id, a2_id)
      .AddBinary(ynn_binary_add, a2_id, c_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(3)));
  EXPECT_THAT(
      ProducerOf(x_id, subgraph),
      AllOf(IsTernary(ternary_op::multiply_add), InputsAre(a_id, a_id, c_id)));
}

TEST(fusion, divide_sqrt) {
  // rewrite x/sqrt(y + 0.5) -> x*rsqrt(y)
  const uint32_t x_id = 0;
  const uint32_t y_id = 1;
  const uint32_t out_id = 2;
  const uint32_t half_id = 3;
  SubgraphBuilder builder(4);
  uint32_t y_plus_half_id = YNN_INVALID_VALUE_ID;
  uint32_t sqrt_y_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddInput(ynn_type_fp32, 2, y_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_plus_half_id)
      .AddTensor(ynn_type_fp32, 2, sqrt_y_id)
      .AddScalar(0.5f, half_id);
  builder
      .AddBinary(ynn_binary_add, y_id, half_id, y_plus_half_id)
      .AddUnary(ynn_unary_sqrt, y_plus_half_id, sqrt_y_id)
      .AddBinary(ynn_binary_divide, x_id, sqrt_y_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2), HasValidValueCount(4)));
  EXPECT_THAT(
      ProducerOf(out_id, subgraph),
      AllOf(IsBinary(ynn_binary_multiply), InputsInclude(x_id, sqrt_y_id)));
  const ynn_node& rsqrt_node = ProducerOf(sqrt_y_id, subgraph);
  EXPECT_THAT(rsqrt_node, AllOf(IsUnary(ynn_unary_rsqrt), InputsAre(y_id)));
  const auto* unary = std::get_if<ynn_node::unary_elementwise>(&rsqrt_node.op);
  ASSERT_NE(unary, nullptr);
  EXPECT_NEAR(unary->params.sqrt.input_multiplier, 1.0f, 1e-6f);
  EXPECT_NEAR(unary->params.sqrt.input_offset, 0.5f, 1e-6f);
}

TEST(fusion, negate_multiply) {
  // negate(mul(a, b)) -> subtract_multiply(0, a, b)
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t x_id = 3;
  SubgraphBuilder builder(4);
  uint32_t ab_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_int32, 2, a_id)
      .AddInput(ynn_type_int32, 2, b_id)
      .AddOutput(ynn_type_int32, 2, x_id)
      .AddTensor(ynn_type_int32, 2, ab_id);
  builder.AddBinary(ynn_binary_multiply, a_id, b_id, ab_id)
      .AddUnary(ynn_unary_negate, ab_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsTernary(ternary_op::subtract_multiply),
                    InputsInclude(a_id, b_id)));
}

TEST(fusion, exp_multiplier) {
  // exp(multiply(a, C)) -> exp(a, multiplier = log2(e) * C)
  const uint32_t a_id = 0;
  const uint32_t c_id = 1;
  const uint32_t x_id = 2;
  SubgraphBuilder builder(3);
  uint32_t ac_id = YNN_INVALID_VALUE_ID;
  float c = 0.5f;
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddScalar(c, c_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, ac_id);
  builder.AddBinary(ynn_binary_multiply, a_id, c_id, ac_id)
      .AddUnary(ynn_unary_exp, ac_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
  const ynn_node& node = ProducerOf(x_id, subgraph);
  EXPECT_THAT(node, IsUnary(ynn_unary_exp));
  const auto& unary = std::get<ynn_node::unary_elementwise>(node.op);
  EXPECT_NEAR(unary.params.exp.input_multiplier, c, 1e-6f);
}

TEST(fusion, exp_negate) {
  // exp(negate(a)) -> exp(a, multiplier = -log2(e))
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  SubgraphBuilder builder(2);
  uint32_t a_negated_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, a_negated_id);
  builder.AddUnary(ynn_unary_negate, a_id, a_negated_id)
      .AddUnary(ynn_unary_exp, a_negated_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
  const ynn_node& node = ProducerOf(x_id, subgraph);
  EXPECT_THAT(node, IsUnary(ynn_unary_exp));
  const auto& unary = std::get<ynn_node::unary_elementwise>(node.op);
  EXPECT_NEAR(unary.params.exp.input_multiplier, -1.0f, 1e-6f);
}

TEST(fusion, exp_subtract) {
  // exp(subtract(a, b)) -> exp_subtract(a, b)
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t x_id = 2;
  SubgraphBuilder builder(3);
  uint32_t ab_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddInput(ynn_type_fp32, 2, b_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, ab_id);
  builder.AddBinary(ynn_binary_subtract, a_id, b_id, ab_id)
      .AddUnary(ynn_unary_exp, ab_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(3)));
  const ynn_node& node = ProducerOf(x_id, subgraph);
  EXPECT_THAT(node, IsBinary(ynn_binary_exp_subtract));
}

TEST(fusion, exp_subtract_consistent_arithmetic) {
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t x_id = 2;
  SubgraphBuilder builder(3, YNN_FLAG_CONSISTENT_ARITHMETIC);
  uint32_t ab_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddInput(ynn_type_fp32, 2, b_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, ab_id);
  builder.AddBinary(ynn_binary_subtract, a_id, b_id, ab_id)
      .AddUnary(ynn_unary_exp, ab_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  if (ynn::get_binary_kernel(ynn_binary_exp_subtract, ynn_type_fp32,
                             ynn_type_fp32, ynn_type_fp32,
                             ynn::binary_flag::consistent_arithmetic)) {
    ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(3)));
    const ynn_node& node = ProducerOf(x_id, subgraph);
    EXPECT_THAT(node, IsBinary(ynn_binary_exp_subtract));
  } else {
    ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2), HasValidValueCount(4)));
  }
}

TEST(fusion, fold_unary_input_mixed_types) {
  // input (bf16) -> multiply (bf16, fp32 -> fp32) -> intermediate (fp32) -> erf
  // (fp32 -> fp32) -> output (fp32) Should fold multiply into erf, and replace
  // multiply with convert (bf16 -> fp32). Result: input (bf16) -> convert (bf16
  // -> fp32) -> intermediate (fp32) -> erf (fp32 -> fp32) (with folded params)
  // -> output (fp32).
  const uint32_t x_id = 0;
  const uint32_t c_id = 1;
  const uint32_t y_id = 2;

  SubgraphBuilder builder(3, YNN_FLAG_FAST_MATH);
  uint32_t xc_id = YNN_INVALID_VALUE_ID;
  float c = 0.707107f;

  builder.AddInput(ynn_type_bf16, 2, x_id)
      .AddScalar(c, c_id)
      .AddOutput(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, xc_id);

  builder.AddBinary(ynn_binary_multiply, x_id, c_id, xc_id)
      .AddUnary(ynn_unary_erf, xc_id, y_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2), HasValidValueCount(3)));

  const ynn_node& erf_node = ProducerOf(y_id, subgraph);
  EXPECT_THAT(erf_node, IsUnary(ynn_unary_approx_erf));
  EXPECT_EQ(erf_node.inputs[0], xc_id);

  const ynn_node& convert_node = ProducerOf(xc_id, subgraph);
  EXPECT_THAT(convert_node, IsUnary(ynn_unary_convert));
  EXPECT_EQ(convert_node.inputs[0], x_id);

  const auto& unary = std::get<ynn_node::unary_elementwise>(erf_node.op);
  EXPECT_NEAR(unary.params.approx_erf.input_multiplier, c, 1e-6f);
}

TEST(fusion, fold_unary_input_mixed_types_external_output) {
  const uint32_t x_id = 0;
  const uint32_t c_id = 1;
  const uint32_t xc_id = 2;
  const uint32_t y_id = 3;

  SubgraphBuilder builder(4, YNN_FLAG_FAST_MATH);
  builder.AddInput(ynn_type_bf16, 2, x_id)
      .AddScalar(0.707107f, c_id)
      .AddOutput(ynn_type_fp32, 2, xc_id)
      .AddOutput(ynn_type_fp32, 2, y_id);

  builder.AddBinary(ynn_binary_multiply, x_id, c_id, xc_id)
      .AddUnary(ynn_unary_erf, xc_id, y_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  subgraph.fusion();
  subgraph.invalidate_dead_values();

  const ynn_node& mul_node = ProducerOf(xc_id, subgraph);
  EXPECT_THAT(mul_node, IsBinary(ynn_binary_multiply));

  const ynn_node& erf_node = ProducerOf(y_id, subgraph);
  EXPECT_THAT(erf_node, IsUnary(ynn_unary_approx_erf));
  EXPECT_EQ(erf_node.inputs[0], xc_id);
  const auto& unary = std::get<ynn_node::unary_elementwise>(erf_node.op);
  EXPECT_NEAR(unary.params.approx_erf.input_multiplier, 1.0f, 1e-6f);
}

TEST(fusion, subtract_multiply) {
  // subtract(a, mul(b, c) -> subtract_multiply(a, b, c)
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t c_id = 2;
  const uint32_t x_id = 3;
  SubgraphBuilder builder(4);
  uint32_t bc_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_int32, 2, a_id)
      .AddInput(ynn_type_int32, 2, b_id)
      .AddInput(ynn_type_int32, 2, c_id)
      .AddOutput(ynn_type_int32, 2, x_id)
      .AddTensor(ynn_type_int32, 2, bc_id);
  builder.AddBinary(ynn_binary_multiply, b_id, c_id, bc_id)
      .AddBinary(ynn_binary_subtract, a_id, bc_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsTernary(ternary_op::subtract_multiply),
                    InputsAre(a_id, b_id, c_id)));
}

TEST(fusion, convert_int32_to_fp32_binary) {
  // convert(a) -> a*scale if a has no zero point.
  const uint32_t a_id = 0;
  const uint32_t scale_id = 1;
  const uint32_t x_id = 2;
  const uint32_t zero_point_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder builder(4);
  builder.AddInput(ynn_type_fp32, 2, scale_id)
      .AddInput(ynn_type_int32, 2, a_id)
      .AddOutput(ynn_type_fp32, 2, x_id);
  builder.AddDequantize(a_id, zero_point_id, scale_id, ynn_type_fp32, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsBinary(ynn_binary_multiply), InputsAre(a_id, scale_id)));
}

TEST(fusion, convert_int32_to_fp32_ternary) {
  // convert(a) -> a*scale1*scale2 if a has no zero point.
  const uint32_t a_id = 0;
  const uint32_t scale1_id = 1;
  const uint32_t scale2_id = 2;
  const uint32_t x_id = 3;
  const uint32_t zero_point_id = YNN_INVALID_VALUE_ID;
  uint32_t scale_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder builder(4);
  builder.AddTensor(ynn_type_fp32, 2, scale_id);
  builder.AddInput(ynn_type_fp32, 2, scale1_id)
      .AddInput(ynn_type_fp32, 2, scale2_id)
      .AddInput(ynn_type_int32, 2, a_id)
      .AddOutput(ynn_type_fp32, 2, x_id);
  builder.AddBinary(ynn_binary_multiply, scale1_id, scale2_id, scale_id)
      .AddDequantize(a_id, zero_point_id, scale_id, ynn_type_fp32, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsTernary(ternary_op::multiply),
                    InputsAre(a_id, scale1_id, scale2_id)));
}

TEST(fusion, convert_fp32_to_int8_ternary) {
  // convert(a) -> quantize(a, scale, zero_point)
  const uint32_t a_id = 0;
  const uint32_t scale_id = 1;
  const uint32_t x_id = 2;
  const uint32_t zero_point_id = 3;
  SubgraphBuilder builder(4);
  builder.AddInput(ynn_type_fp32, 2, scale_id)
      .AddInput(ynn_type_int32, 2, zero_point_id)
      .AddInput(ynn_type_fp32, 2, a_id)
      .AddOutput(ynn_type_int8, 2, x_id);
  builder.AddQuantize(a_id, ynn_type_int8, zero_point_id, scale_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsTernary(ternary_op::quantize_int8),
                    InputsAre(a_id, scale_id, zero_point_id)));
}

TEST(fusion, convert_fp32_to_uint8_ternary) {
  // convert(a) -> quantize(a, scale, zero_point)
  const uint32_t a_id = 0;
  const uint32_t scale_id = 1;
  const uint32_t x_id = 2;
  const uint32_t zero_point_id = 3;
  SubgraphBuilder builder(4);
  builder.AddInput(ynn_type_fp32, 2, scale_id)
      .AddInput(ynn_type_int32, 2, zero_point_id)
      .AddInput(ynn_type_fp32, 2, a_id)
      .AddOutput(ynn_type_uint8, 2, x_id);
  builder.AddQuantize(a_id, ynn_type_uint8, zero_point_id, scale_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsTernary(ternary_op::quantize_uint8),
                    InputsAre(a_id, scale_id, zero_point_id)));
}

TEST(fusion, clamp_min_max) {
  // rewrite min(max(a, b), c)
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t c_id = 2;
  const uint32_t x_id = 3;
  SubgraphBuilder builder(4);
  uint32_t max_ab_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddInput(ynn_type_fp32, 2, b_id)
      .AddInput(ynn_type_fp32, 2, c_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, max_ab_id);
  builder.AddBinary(ynn_binary_max, a_id, b_id, max_ab_id)
      .AddBinary(ynn_binary_min, max_ab_id, c_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsTernary(ternary_op::clamp), InputsAre(a_id, b_id, c_id)));
}

TEST(fusion, binary_convert) {
  // x_bf16 * y_fp32 -> bf16 should be implemented with a single op.
  const uint32_t x_id = 0;
  const uint32_t y_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder builder(3);

  builder.AddInput(ynn_type_bf16, {10}, x_id)
      .AddInput(ynn_type_fp32, {10}, y_id)
      .AddOutput(ynn_type_bf16, {10}, out_id);

  builder.AddBinary(ynn_binary_multiply, x_id, y_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  EXPECT_THAT(subgraph, HasValidNodeCount(1));
  const ynn_node& node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(node,
              AllOf(IsBinary(ynn_binary_multiply), InputsAre(x_id, y_id)));
}

TEST(fusion, dequantize_dot) {
  // rewrite multiply(dot(A, B, subtract_multiply(0, a, b)), c, d) ->
  // dequantize_dot(dot(A, B, YNN_INVALID_VALUE_ID), a, b, c, d, 0)
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t a_offset_id = 2;
  const uint32_t b_offset_id = 3;
  const uint32_t c_id = 4;
  const uint32_t d_id = 5;
  const uint32_t x_id = 6;
  SubgraphBuilder builder(7);

  uint32_t sm_id = YNN_INVALID_VALUE_ID;
  uint32_t dot_output_id = YNN_INVALID_VALUE_ID;
  uint32_t zero_id = builder.DefineScalar(0.0f);

  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddInput(ynn_type_fp32, 2, b_id)
      .AddInput(ynn_type_fp32, {4, 1}, a_offset_id)
      .AddInput(ynn_type_fp32, {1, 8}, b_offset_id)
      .AddInput(ynn_type_fp32, {4, 1}, c_id)
      .AddInput(ynn_type_fp32, {1, 8}, d_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, sm_id)
      .AddTensor(ynn_type_fp32, 2, dot_output_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ynn_node sm_node;
  ynn::define_ternary(
      subgraph, sm_node, zero_id, a_offset_id, b_offset_id, sm_id,
      ternary_op::subtract_multiply,
      get_ternary_kernel(ternary_op::subtract_multiply, ynn_type_fp32,
                         ynn_type_fp32, ynn_type_fp32, ynn_type_fp32));
  subgraph.add_node(std::move(sm_node));

  builder.AddDot(1, a_id, b_id, sm_id, dot_output_id);

  ynn_node mul_node;
  ynn::define_ternary(
      subgraph, mul_node, dot_output_id, c_id, d_id, x_id, ternary_op::multiply,
      get_ternary_kernel(ternary_op::multiply, ynn_type_fp32, ynn_type_fp32,
                         ynn_type_fp32, ynn_type_fp32));
  subgraph.add_node(std::move(mul_node));

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(3), HasValidValueCount(10)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsDequantizeDot(), HasInputCount(6)));
}

TEST(fusion, dequantize_dot_post_subtract_multiply) {
  // rewrite multiply(subtract_multiply(x, a, b), c, d)
  // -> dequantize_dot(x, a, b, c, d, 0)
  const uint32_t x_in_id = 0;
  const uint32_t a_offset_id = 1;
  const uint32_t b_offset_id = 2;
  const uint32_t c_id = 3;
  const uint32_t d_id = 4;
  const uint32_t x_id = 5;
  SubgraphBuilder builder(6);

  uint32_t sm_id = YNN_INVALID_VALUE_ID;

  builder.AddInput(ynn_type_int32, {4, 8}, x_in_id)
      .AddInput(ynn_type_int32, {4, 1}, a_offset_id)
      .AddInput(ynn_type_int32, {1, 8}, b_offset_id)
      .AddInput(ynn_type_fp32, {4, 1}, c_id)
      .AddInput(ynn_type_fp32, {1, 8}, d_id)
      .AddOutput(ynn_type_fp32, {4, 8}, x_id)
      .AddTensor(ynn_type_int32, {4, 8}, sm_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ynn_node sm_node;
  ynn::define_ternary(
      subgraph, sm_node, x_in_id, a_offset_id, b_offset_id, sm_id,
      ternary_op::subtract_multiply,
      get_ternary_kernel(ternary_op::subtract_multiply, ynn_type_int32,
                         ynn_type_int32, ynn_type_int32, ynn_type_int32));
  subgraph.add_node(std::move(sm_node));

  ynn_node mul_node;
  ynn::define_ternary(
      subgraph, mul_node, sm_id, c_id, d_id, x_id, ternary_op::multiply,
      get_ternary_kernel(ternary_op::multiply, ynn_type_int32, ynn_type_fp32,
                         ynn_type_fp32, ynn_type_fp32));
  subgraph.add_node(std::move(mul_node));

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsDequantizeDot(), HasInputCount(6)));
}

TEST(fusion, dequantize_dot_swapped_operands) {
  // rewrite multiply(subtract_multiply(x, b_offset, a_offset), b_scale,
  //                  a_scale)
  // -> dequantize_dot(x, a_offset, b_offset, a_scale, b_scale, 0)
  const uint32_t x_in_id = 0;
  const uint32_t a_offset_id = 1;
  const uint32_t b_offset_id = 2;
  const uint32_t a_scale_id = 3;
  const uint32_t b_scale_id = 4;
  const uint32_t x_id = 5;
  SubgraphBuilder builder(6);

  uint32_t sm_id = YNN_INVALID_VALUE_ID;

  builder.AddInput(ynn_type_int32, {4, 8}, x_in_id)
      .AddInput(ynn_type_int32, {4, 1}, a_offset_id)
      .AddInput(ynn_type_int32, {1, 8}, b_offset_id)
      .AddInput(ynn_type_fp32, {4, 1}, a_scale_id)
      .AddInput(ynn_type_fp32, {1, 8}, b_scale_id)
      .AddOutput(ynn_type_fp32, {4, 8}, x_id)
      .AddTensor(ynn_type_int32, {4, 8}, sm_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ynn_node sm_node;
  ynn::define_ternary(
      subgraph, sm_node, x_in_id, b_offset_id, a_offset_id, sm_id,
      ternary_op::subtract_multiply,
      get_ternary_kernel(ternary_op::subtract_multiply, ynn_type_int32,
                         ynn_type_int32, ynn_type_int32, ynn_type_int32));
  subgraph.add_node(std::move(sm_node));

  ynn_node mul_node;
  ynn::define_ternary(
      subgraph, mul_node, sm_id, b_scale_id, a_scale_id, x_id,
      ternary_op::multiply,
      get_ternary_kernel(ternary_op::multiply, ynn_type_int32, ynn_type_fp32,
                         ynn_type_fp32, ynn_type_fp32));
  subgraph.add_node(std::move(mul_node));

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  const ynn_node& dq = ProducerOf(x_id, subgraph);
  EXPECT_THAT(dq, AllOf(IsDequantizeDot(), HasInputCount(6)));
  EXPECT_EQ(dq.inputs[1], a_offset_id);
  EXPECT_EQ(dq.inputs[2], b_offset_id);
  EXPECT_EQ(dq.inputs[3], a_scale_id);
  EXPECT_EQ(dq.inputs[4], b_scale_id);
}

TEST(fusion, dequantize_dot_non_broadcast_not_fused) {
  const uint32_t x_in_id = 0;
  const uint32_t a_offset_id = 1;
  const uint32_t b_offset_id = 2;
  const uint32_t a_scale_id = 3;
  const uint32_t b_scale_id = 4;
  const uint32_t x_id = 5;
  SubgraphBuilder builder(6);

  uint32_t sm_id = YNN_INVALID_VALUE_ID;

  builder.AddInput(ynn_type_int32, {4, 8}, x_in_id)
      .AddInput(ynn_type_int32, {4, 8}, a_offset_id)
      .AddInput(ynn_type_int32, {1, 8}, b_offset_id)
      .AddInput(ynn_type_fp32, {4, 1}, a_scale_id)
      .AddInput(ynn_type_fp32, {1, 8}, b_scale_id)
      .AddOutput(ynn_type_fp32, {4, 8}, x_id)
      .AddTensor(ynn_type_int32, {4, 8}, sm_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ynn_node sm_node;
  ynn::define_ternary(
      subgraph, sm_node, x_in_id, a_offset_id, b_offset_id, sm_id,
      ternary_op::subtract_multiply,
      get_ternary_kernel(ternary_op::subtract_multiply, ynn_type_int32,
                         ynn_type_int32, ynn_type_int32, ynn_type_int32));
  subgraph.add_node(std::move(sm_node));

  ynn_node mul_node;
  ynn::define_ternary(
      subgraph, mul_node, sm_id, a_scale_id, b_scale_id, x_id,
      ternary_op::multiply,
      get_ternary_kernel(ternary_op::multiply, ynn_type_int32, ynn_type_fp32,
                         ynn_type_fp32, ynn_type_fp32));
  subgraph.add_node(std::move(mul_node));

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  EXPECT_THAT(ProducerOf(x_id, subgraph), testing::Not(IsDequantizeDot()));
}

TEST(fusion, dequantize_dot_add) {
  // rewrite add(dequantize_dot(..., 0), x) -> dequantize_dot(..., x)
  const uint32_t dot_id = 0;
  const uint32_t a_offset_id = 1;
  const uint32_t b_offset_id = 2;
  const uint32_t a_scale_id = 3;
  const uint32_t b_scale_id = 4;
  const uint32_t x_offset_id = 5;
  const uint32_t out_id = 6;
  SubgraphBuilder builder(7);

  uint32_t dequantize_dot_out_id = YNN_INVALID_VALUE_ID;
  uint32_t zero_id = builder.DefineScalar(0.0f);

  builder.AddInput(ynn_type_fp32, 2, dot_id)
      .AddInput(ynn_type_fp32, 1, a_offset_id)
      .AddInput(ynn_type_fp32, 1, b_offset_id)
      .AddInput(ynn_type_fp32, 1, a_scale_id)
      .AddInput(ynn_type_fp32, 1, b_scale_id)
      .AddInput(ynn_type_fp32, 1, x_offset_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, dequantize_dot_out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ynn_node rescale_node;
  ynn::define_dequantize_dot(subgraph, rescale_node, ynn_type_fp32, dot_id,
                             a_offset_id, b_offset_id, a_scale_id, b_scale_id,
                             zero_id, dequantize_dot_out_id,
                             ynn::dequantize_dot_params{});
  subgraph.add_node(std::move(rescale_node));

  builder.AddBinary(ynn_binary_add, dequantize_dot_out_id, x_offset_id, out_id);

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(7)));
  const ynn_node& final_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(final_node, IsDequantizeDot());
  EXPECT_EQ(final_node.inputs[5], x_offset_id);
}

TEST(fusion, dequantize_dot_convert) {
  // rewrite convert(dequantize_dot(...)) -> dequantize_dot(...) with new type
  const uint32_t dot_id = 0;
  const uint32_t a_offset_id = 1;
  const uint32_t b_offset_id = 2;
  const uint32_t a_scale_id = 3;
  const uint32_t b_scale_id = 4;
  const uint32_t offset_id = 5;
  const uint32_t out_id = 6;
  SubgraphBuilder builder(7);

  uint32_t dequantize_dot_out_id = YNN_INVALID_VALUE_ID;

  builder.AddInput(ynn_type_fp32, 2, dot_id)
      .AddInput(ynn_type_fp32, 1, a_offset_id)
      .AddInput(ynn_type_fp32, 1, b_offset_id)
      .AddInput(ynn_type_fp32, 1, a_scale_id)
      .AddInput(ynn_type_fp32, 1, b_scale_id)
      .AddInput(ynn_type_fp32, 2, offset_id)
      .AddOutput(ynn_type_bf16, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, dequantize_dot_out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  ynn_node rescale_node;
  ynn::define_dequantize_dot(subgraph, rescale_node, ynn_type_fp32, dot_id,
                             a_offset_id, b_offset_id, a_scale_id, b_scale_id,
                             offset_id, dequantize_dot_out_id,
                             ynn::dequantize_dot_params{});
  subgraph.add_node(std::move(rescale_node));

  builder.AddUnary(ynn_unary_convert, dequantize_dot_out_id, out_id);

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, HasValidNodeCount(1));
  const ynn_node& final_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(final_node, IsDequantizeDot());

  EXPECT_EQ(subgraph.value(final_node.outputs[0]).type, ynn_type_bf16);
}

TEST(fusion, output_convert_convert) {
  // rewrite convert(float, convert(half, a)).
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  SubgraphBuilder builder(2);
  uint32_t fp16_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddTensor(ynn_type_fp16, 2, fp16_id);
  builder.AddUnary(ynn_unary_convert, a_id, fp16_id)
      .AddUnary(ynn_unary_convert, fp16_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  // We want to rewrite this to be simply `a`, but because a is an input and the
  // result is an output of the graph, we need to copy the input to the output.
  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
  EXPECT_THAT(ProducerOf(x_id, subgraph), AllOf(IsCopy(), InputsAre(a_id)));
}

TEST(fusion, convert_convert) {
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  for (uint32_t flags : {0, YNN_FLAG_NO_EXCESS_PRECISION}) {
    // rewrite convert<fp32>(convert<bf16>(-a_fp32)) to just -a_fp32.
    SubgraphBuilder builder(2, flags);
    uint32_t b_id = YNN_INVALID_VALUE_ID;
    uint32_t bf16_id = YNN_INVALID_VALUE_ID;
    builder.AddInput(ynn_type_fp32, 2, a_id)
        .AddOutput(ynn_type_fp32, 2, x_id)
        .AddTensor(ynn_type_fp32, 2, b_id)
        .AddTensor(ynn_type_bf16, 2, bf16_id);
    builder.AddUnary(ynn_unary_negate, a_id, b_id)
        .AddUnary(ynn_unary_convert, b_id, bf16_id)
        .AddUnary(ynn_unary_convert, bf16_id, x_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    if ((flags & YNN_FLAG_NO_EXCESS_PRECISION) != 0) {
      ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2), HasValidValueCount(3)));
      EXPECT_THAT(ProducerOf(x_id, subgraph),
                  AllOf(IsUnary(ynn_unary_round_to_bf16)));
    } else {
      ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
      EXPECT_THAT(ProducerOf(x_id, subgraph),
                  AllOf(IsUnary(ynn_unary_negate), InputsAre(a_id)));
    }
  }
}

TEST(fusion, binary_convert_convert) {
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t x_id = 2;
  for (uint32_t flags : {0, YNN_FLAG_NO_EXCESS_PRECISION}) {
    // multiply(convert<fp32>(convert<bf16>(a_fp32)), b_fp32) can only be
    // rewritten to multiply(a_fp32, b_fp32) if excess precision is allowed.
    SubgraphBuilder builder(3, flags);
    uint32_t bf16_id = YNN_INVALID_VALUE_ID;
    uint32_t fp32_id = YNN_INVALID_VALUE_ID;
    builder.AddInput(ynn_type_fp32, 2, a_id)
        .AddInput(ynn_type_fp32, 2, b_id)
        .AddOutput(ynn_type_fp32, 2, x_id)
        .AddTensor(ynn_type_bf16, 2, bf16_id)
        .AddTensor(ynn_type_fp32, 2, fp32_id);
    builder.AddUnary(ynn_unary_convert, a_id, bf16_id)
        .AddUnary(ynn_unary_convert, bf16_id, fp32_id)
        .AddBinary(ynn_binary_multiply, fp32_id, b_id, x_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    const ynn_node& multiply = ProducerOf(x_id, subgraph);
    ASSERT_THAT(multiply, IsBinary(ynn_binary_multiply));
    if ((flags & YNN_FLAG_NO_EXCESS_PRECISION) != 0) {
      EXPECT_NE(multiply.inputs[0], a_id);
    } else {
      EXPECT_THAT(multiply, InputsAre(a_id, b_id));
    }
  }
}

TEST(fusion, dequantize_quantize) {
  // rewrite dequantize(quantize(a_fp32)) -> a_fp32.
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  for (uint32_t flags : {0, YNN_FLAG_NO_EXCESS_PRECISION}) {
    SubgraphBuilder builder(2, flags);
    uint32_t b_id = YNN_INVALID_VALUE_ID;
    uint32_t zero_point_id = builder.DefineScalar(5);
    uint32_t scale_id = builder.DefineScalar(0.5f);
    builder.AddInput(ynn_type_fp32, 2, a_id)
        .AddOutput(ynn_type_fp32, 2, x_id)
        .AddTensor(ynn_type_int8, 2, b_id);
    builder.AddQuantize(a_id, ynn_type_int8, zero_point_id, scale_id, b_id)
        .AddDequantize(b_id, zero_point_id, scale_id, ynn_type_fp32, x_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    if ((flags & YNN_FLAG_NO_EXCESS_PRECISION) != 0) {
      ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2), HasValidValueCount(5)));
    } else {
      ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
      EXPECT_THAT(ProducerOf(x_id, subgraph), AllOf(IsCopy(), InputsAre(a_id)));
    }
  }
}

TEST(fusion, convert_dequantize) {
  // rewrite convert(dequantize(x, T1), T2) -> dequantize(x, T2)
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  SubgraphBuilder builder(2);
  uint32_t b_id = YNN_INVALID_VALUE_ID;
  uint32_t zero_point_id = builder.DefineScalar(5);
  uint32_t scale_id = builder.DefineScalar(0.5f);
  builder.AddInput(ynn_type_int8, 2, a_id)
      .AddOutput(ynn_type_bf16, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, b_id);
  builder.AddDequantize(a_id, zero_point_id, scale_id, ynn_type_fp32, b_id)
      .AddConvert(b_id, ynn_type_fp32, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsDequantize(), InputsAre(a_id, zero_point_id, scale_id)));
}

TEST(fusion, quantize_convert) {
  // rewrite quantize(convert(x, T1), T2) -> quantize(x, T2)
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  SubgraphBuilder builder(2);
  uint32_t b_id = YNN_INVALID_VALUE_ID;
  uint32_t zero_point_id = builder.DefineScalar(5);
  uint32_t scale_id = builder.DefineScalar(0.5f);
  builder.AddInput(ynn_type_bf16, 2, a_id)
      .AddOutput(ynn_type_int8, 2, x_id)
      .AddTensor(ynn_type_fp32, 2, b_id);
  builder.AddConvert(a_id, ynn_type_fp32, b_id)
      .AddQuantize(b_id, ynn_type_int8, zero_point_id, scale_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(4)));
  EXPECT_THAT(ProducerOf(x_id, subgraph),
              AllOf(IsQuantize(), InputsAre(a_id, scale_id, zero_point_id)));
}

TEST(fusion, bf16_elementwise) {
  for (bool no_excess_precision : {false, true}) {
    // We don't have bf16 binary elementwise ops, we will insert converts to
    // make this work, and then adjacent elementwise ops can be simplified.
    const uint32_t a_id = 0;
    const uint32_t b_id = 1;
    const uint32_t x_id = 2;
    SubgraphBuilder builder(
        3, no_excess_precision ? YNN_FLAG_NO_EXCESS_PRECISION : 0);
    uint32_t c_id = YNN_INVALID_VALUE_ID;
    builder.AddInput(ynn_type_bf16, 2, a_id)
        .AddInput(ynn_type_bf16, 2, b_id)
        .AddOutput(ynn_type_bf16, 2, x_id)
        .AddTensor(ynn_type_bf16, 2, c_id);
    builder.AddBinary(ynn_binary_squared_difference, a_id, b_id, c_id)
        .AddBinary(ynn_binary_add, a_id, c_id, x_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();

    // The graph should be:
    // c_bf16 = convert<bf16>(convert<fp32>(a_bf16) * convert<fp32>(b_bf16)))
    // x_bf16 = convert<bf16>(convert<fp32>(a_bf16) + convert<fp32>(c_bf16)))
    ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(8)));

    subgraph.fusion();
    subgraph.eliminate_common_subgraphs();
    subgraph.invalidate_dead_values();

    if (no_excess_precision) {
      // The graph should now be:
      // a_fp32 = convert<fp32>(a_bf16)
      // c = round_to_bf16(a_fp32 * convert<fp32>(b_bf16))
      // x_bf16 = convert<bf16>(a_fp32 + c)
      ASSERT_THAT(subgraph, HasValidNodeCount(6));
      EXPECT_FALSE(subgraph.value(c_id).is_valid());
    } else {
      // The graph should now be:
      // a_fp32 = convert<fp32>(a_bf16)
      // c_fp32 = a_fp32 * convert<fp32>(b_bf16)
      // x_bf16 = convert<bf16>(a_fp32 + c_fp32)
      ASSERT_THAT(subgraph, HasValidNodeCount(5));
    }
    EXPECT_THAT(ProducerOf(x_id, subgraph), IsUnary(ynn_unary_convert));
  }
}

TEST(fusion, iota_multiply_add) {
  // rewrite add(multiply(iota, A), B) -> iota(folded)
  const uint32_t begin_id = 0;
  const uint32_t stride_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder builder(3);

  uint32_t iota_out_id = YNN_INVALID_VALUE_ID;
  uint32_t mul_out_id = YNN_INVALID_VALUE_ID;

  float A = 2.0f;
  float B = 3.0f;
  uint32_t A_id = builder.DefineScalar(A);
  uint32_t B_id = builder.DefineScalar(B);

  builder.AddInput(ynn_type_fp32, 1, begin_id)
      .AddInput(ynn_type_fp32, 1, stride_id)
      .AddOutput(ynn_type_fp32, 1, out_id)
      .AddTensor(ynn_type_fp32, 1, iota_out_id)
      .AddTensor(ynn_type_fp32, 1, mul_out_id);

  builder.AddIota(ynn_type_fp32, {10}, begin_id, stride_id, iota_out_id)
      .AddBinary(ynn_binary_multiply, iota_out_id, A_id, mul_out_id)
      .AddBinary(ynn_binary_add, mul_out_id, B_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, HasValidNodeCount(1));
  const ynn_node& final_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(final_node, IsIota());

  const ynn_node::iota* iota_op = std::get_if<ynn_node::iota>(&final_node.op);
  ASSERT_NE(iota_op, nullptr);
  EXPECT_EQ(iota_op->params.scale, A);
  EXPECT_EQ(iota_op->params.offset, B);
}

TEST(fusion, iota_multi_consumer) {
  // iota -> v1
  // v1 -> other_consumer (v1 is an output)
  // v1 -> multiply(A) -> v2

  const uint32_t begin_id = 0;
  const uint32_t stride_id = 1;
  const uint32_t v1_id = 2;
  const uint32_t v2_id = 3;
  SubgraphBuilder builder(4);

  float A = 2.0f;
  uint32_t A_id = builder.DefineScalar(A);

  builder.AddInput(ynn_type_fp32, 1, begin_id)
      .AddInput(ynn_type_fp32, 1, stride_id)
      .AddOutput(ynn_type_fp32, 1, v1_id)
      .AddOutput(ynn_type_fp32, 1, v2_id);

  builder.AddIota(ynn_type_fp32, {10}, begin_id, stride_id, v1_id)
      .AddBinary(ynn_binary_multiply, v1_id, A_id, v2_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, HasValidNodeCount(2));

  const ynn_node& node1 = ProducerOf(v1_id, subgraph);
  EXPECT_THAT(node1, IsIota());
  const ynn_node::iota* iota1 = std::get_if<ynn_node::iota>(&node1.op);
  EXPECT_EQ(iota1->params.scale, 1.0f);
  EXPECT_EQ(iota1->params.offset, 0.0f);

  const ynn_node& node2 = ProducerOf(v2_id, subgraph);
  EXPECT_THAT(node2, IsIota());
  const ynn_node::iota* iota2 = std::get_if<ynn_node::iota>(&node2.op);
  EXPECT_EQ(iota2->params.scale, A);
  EXPECT_EQ(iota2->params.offset, 0.0f);
}

TEST(fusion, fast_math_erf) {
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  SubgraphBuilder builder(2, YNN_FLAG_FAST_MATH);
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddUnary(ynn_unary_erf, a_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
  const ynn_node& node = ProducerOf(x_id, subgraph);
  EXPECT_THAT(node, IsUnary(ynn_unary_approx_erf));
}

TEST(fusion, no_fast_math_tanh) {
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  SubgraphBuilder builder(2, 0);
  builder.AddInput(ynn_type_fp32, 2, a_id)
      .AddOutput(ynn_type_fp32, 2, x_id)
      .AddUnary(ynn_unary_tanh, a_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
  const ynn_node& node = ProducerOf(x_id, subgraph);
  EXPECT_THAT(node, IsUnary(ynn_unary_tanh));
}

#ifdef YNN_ENABLE_FP64
TEST(fusion, fast_math_erf_fp64) {
  const uint32_t a_id = 0;
  const uint32_t x_id = 1;
  SubgraphBuilder builder(2, YNN_FLAG_FAST_MATH);
  builder.AddInput(ynn_type_fp64, 2, a_id)
      .AddOutput(ynn_type_fp64, 2, x_id)
      .AddUnary(ynn_unary_erf, a_id, x_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
  const ynn_node& node = ProducerOf(x_id, subgraph);
  EXPECT_THAT(
      node, IsUnary(ynn_unary_approx_erf));  // Now successfully rewrites to
                                             // approx_erf via standard fallback
}
#endif  // YNN_ENABLE_FP64

TEST(fusion, fast_math_erf_folded) {
  const uint32_t x_id = 0;
  const uint32_t c_id = 1;
  const uint32_t a_id = 2;
  const uint32_t b_id = 3;
  const uint32_t y_id = 4;

  SubgraphBuilder builder(5, YNN_FLAG_FAST_MATH);
  uint32_t xc_id = YNN_INVALID_VALUE_ID;
  uint32_t erf_out_id = YNN_INVALID_VALUE_ID;
  uint32_t mul_out_id = YNN_INVALID_VALUE_ID;

  float c = 0.5f;
  float a = 2.0f;
  float b = 1.5f;

  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(c, c_id)
      .AddScalar(a, a_id)
      .AddScalar(b, b_id)
      .AddOutput(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, xc_id)
      .AddTensor(ynn_type_fp32, 2, erf_out_id)
      .AddTensor(ynn_type_fp32, 2, mul_out_id);

  builder.AddBinary(ynn_binary_multiply, x_id, c_id, xc_id)
      .AddUnary(ynn_unary_erf, xc_id, erf_out_id)
      .AddBinary(ynn_binary_multiply, erf_out_id, a_id, mul_out_id)
      .AddBinary(ynn_binary_add, mul_out_id, b_id, y_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
  const ynn_node& node = ProducerOf(y_id, subgraph);
  EXPECT_THAT(node, IsUnary(ynn_unary_approx_erf));

  const auto& unary = std::get<ynn_node::unary_elementwise>(node.op);
  EXPECT_NEAR(unary.params.approx_erf.input_multiplier, c, 1e-6f);
  EXPECT_NEAR(unary.params.approx_erf.output_multiplier, a, 1e-6f);
  EXPECT_NEAR(unary.params.approx_erf.output_offset, b, 1e-6f);
}

TEST(fusion, fast_math_tanh_folded) {
  const uint32_t x_id = 0;
  const uint32_t a_id = 1;
  const uint32_t b_id = 2;
  const uint32_t y_id = 3;

  SubgraphBuilder builder(4, YNN_FLAG_FAST_MATH);
  uint32_t tanh_out_id = YNN_INVALID_VALUE_ID;
  uint32_t mul_out_id = YNN_INVALID_VALUE_ID;

  float a = 2.0f;
  float b = 1.5f;

  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(a, a_id)
      .AddScalar(b, b_id)
      .AddOutput(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, tanh_out_id)
      .AddTensor(ynn_type_fp32, 2, mul_out_id);

  builder.AddUnary(ynn_unary_tanh, x_id, tanh_out_id)
      .AddBinary(ynn_binary_multiply, tanh_out_id, a_id, mul_out_id)
      .AddBinary(ynn_binary_add, mul_out_id, b_id, y_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
  const ynn_node& node = ProducerOf(y_id, subgraph);
  EXPECT_THAT(node, IsUnary(ynn_unary_approx_tanh));

  const auto& unary = std::get<ynn_node::unary_elementwise>(node.op);
  EXPECT_NEAR(unary.params.approx_tanh.output_multiplier, a, 1e-6f);
  EXPECT_NEAR(unary.params.approx_tanh.output_offset, b, 1e-6f);
}

TEST(fusion, fast_math_expm1) {
  struct TestCase {
    uint32_t flags;
    ynn_type type;
    ynn_unary_operator expected_op;
  };
  constexpr TestCase kCases[] = {
      {YNN_FLAG_FAST_MATH, ynn_type_fp32, ynn_unary_approx_expm1},
      {0, ynn_type_fp32, ynn_unary_expm1},
#ifdef YNN_ENABLE_FP64
      // Falls back to ynn_unary_expm1 in get_unary_kernel for fp64.
      {YNN_FLAG_FAST_MATH, ynn_type_fp64, ynn_unary_approx_expm1},
#endif  // YNN_ENABLE_FP64
  };
  for (const TestCase& test_case : kCases) {
    SCOPED_TRACE(::testing::Message()
                 << "flags=" << test_case.flags << " type=" << test_case.type);
    const uint32_t a_id = 0;
    const uint32_t x_id = 1;
    SubgraphBuilder builder(2, test_case.flags);
    builder.AddInput(test_case.type, 2, a_id)
        .AddOutput(test_case.type, 2, x_id)
        .AddUnary(ynn_unary_expm1, a_id, x_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
    const ynn_node& node = ProducerOf(x_id, subgraph);
    EXPECT_THAT(node, IsUnary(test_case.expected_op));
  }
}

TEST(fusion, fast_math_expm1_folded) {
  // The multiplies fold into expm1 before it is rewritten, and into
  // approx_expm1 directly.
  for (ynn_unary_operator op : {ynn_unary_expm1, ynn_unary_approx_expm1}) {
    const uint32_t x_id = 0;
    const uint32_t c_id = 1;
    const uint32_t a_id = 2;
    const uint32_t y_id = 3;

    SubgraphBuilder builder(4, YNN_FLAG_FAST_MATH);
    uint32_t xc_id = YNN_INVALID_VALUE_ID;
    uint32_t expm1_out_id = YNN_INVALID_VALUE_ID;

    float c = 0.5f;
    float a = 2.0f;

    builder.AddInput(ynn_type_fp32, 2, x_id)
        .AddScalar(c, c_id)
        .AddScalar(a, a_id)
        .AddOutput(ynn_type_fp32, 2, y_id)
        .AddTensor(ynn_type_fp32, 2, xc_id)
        .AddTensor(ynn_type_fp32, 2, expm1_out_id);

    builder.AddBinary(ynn_binary_multiply, x_id, c_id, xc_id)
        .AddUnary(op, xc_id, expm1_out_id)
        .AddBinary(ynn_binary_multiply, expm1_out_id, a_id, y_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(2)));
    const ynn_node& node = ProducerOf(y_id, subgraph);
    EXPECT_THAT(node, IsUnary(ynn_unary_approx_expm1));

    const auto& unary = std::get<ynn_node::unary_elementwise>(node.op);
    EXPECT_NEAR(unary.params.approx_expm1.input_multiplier, c, 1e-6f);
    EXPECT_NEAR(unary.params.approx_expm1.output_multiplier, a, 1e-6f);
  }
}

TEST(fusion, dynamic_quantize_to_uint8) {
  int rewrite_count = 0;
  for (ynn_type rhs_type : {ynn_type_int8, ynn_type_int4, ynn_type_int2}) {
    const uint32_t input_id = 0;
    const uint32_t rhs_id = 1;
    const uint32_t output_id = 2;

    SubgraphBuilder builder(3);

    builder.AddInput(ynn_type_fp32, {8, 16}, input_id)
        .AddInput(rhs_type, {16, 32}, rhs_id)
        .AddOutput(ynn_type_int32, {8, 32}, output_id);

    uint32_t min_max_id = YNN_INVALID_VALUE_ID;
    uint32_t scale_id = YNN_INVALID_VALUE_ID;
    uint32_t zp_id = YNN_INVALID_VALUE_ID;
    uint32_t quantized_id = YNN_INVALID_VALUE_ID;

    builder.AddTensor(ynn_type_fp32, {2, 8, 1}, min_max_id)
        .AddTensor(ynn_type_fp32, {8, 1}, scale_id)
        .AddTensor(ynn_type_int32, {8, 1}, zp_id)
        .AddTensor(ynn_type_int8, {8, 16}, quantized_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();

    int32_t reduce_axes[] = {-1};
    ynn_status status = ynn_define_reduce(
        &subgraph, ynn_reduce_min_max, 1, reduce_axes, input_id,
        YNN_INVALID_VALUE_ID, &min_max_id, YNN_NODE_FLAG_KEEP_DIMS);
    ASSERT_EQ(status, ynn_status_success);

    status = ynn_define_dynamic_quantization(
        &subgraph, min_max_id, ynn_type_int8, &zp_id, &scale_id, 0);
    ASSERT_EQ(status, ynn_status_success);

    builder.AddQuantize(input_id, ynn_type_int8, zp_id, scale_id, quantized_id);
    builder.AddDot(1, quantized_id, rhs_id, YNN_INVALID_VALUE_ID, output_id);

    bool expect_rewrite = prefer_uint8_dot(rhs_type);
    if (expect_rewrite) {
      rewrite_count++;
    }

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    if (expect_rewrite) {
      EXPECT_EQ(subgraph.value(quantized_id).type, ynn_type_uint8);
      const ynn_node* dq_node = subgraph.get_producer(zp_id);
      ASSERT_NE(dq_node, nullptr);
      const auto* dq_op =
          std::get_if<ynn_node::dynamic_quantization>(&dq_node->op);
      ASSERT_NE(dq_op, nullptr);
      EXPECT_EQ(dq_op->output_zero_point, 128);
    } else {
      EXPECT_EQ(subgraph.value(quantized_id).type, ynn_type_int8);
    }
  }
  EXPECT_GT(rewrite_count, 0);
}

TEST(fusion, dynamic_quantize_to_uint8_with_pad) {
  int rewrite_count = 0;
  for (ynn_type rhs_type : {ynn_type_int8, ynn_type_int4, ynn_type_int2}) {
    const uint32_t input_id = 0;
    const uint32_t rhs_id = 1;
    const uint32_t output_id = 2;

    SubgraphBuilder builder(3);

    builder.AddInput(ynn_type_fp32, {8, 16}, input_id)
        .AddInput(rhs_type, {16, 32}, rhs_id)
        .AddOutput(ynn_type_int32, {8, 32}, output_id);

    uint32_t min_max_id = YNN_INVALID_VALUE_ID;
    uint32_t scale_id = YNN_INVALID_VALUE_ID;
    uint32_t zp_id = YNN_INVALID_VALUE_ID;
    uint32_t quantized_id = YNN_INVALID_VALUE_ID;
    uint32_t padded_quantized_id = YNN_INVALID_VALUE_ID;

    builder.AddTensor(ynn_type_fp32, {2, 8, 1}, min_max_id)
        .AddTensor(ynn_type_fp32, {8, 1}, scale_id)
        .AddTensor(ynn_type_int32, {8, 1}, zp_id)
        .AddTensor(ynn_type_int8, {8, 16}, quantized_id)
        .AddTensor(ynn_type_int8, {8, 16}, padded_quantized_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();

    int32_t reduce_axes[] = {-1};
    ynn_status status = ynn_define_reduce(
        &subgraph, ynn_reduce_min_max, 1, reduce_axes, input_id,
        YNN_INVALID_VALUE_ID, &min_max_id, YNN_NODE_FLAG_KEEP_DIMS);
    ASSERT_EQ(status, ynn_status_success);

    status = ynn_define_dynamic_quantization(
        &subgraph, min_max_id, ynn_type_int8, &zp_id, &scale_id, 0);
    ASSERT_EQ(status, ynn_status_success);

    builder.AddQuantize(input_id, ynn_type_int8, zp_id, scale_id, quantized_id);

    // Add static pad (zero padding):
    builder.AddPad({0, 1}, {0, 0}, {0, 0}, quantized_id, YNN_INVALID_VALUE_ID,
                   padded_quantized_id);

    builder.AddDot(1, padded_quantized_id, rhs_id, YNN_INVALID_VALUE_ID,
                   output_id);

    bool expect_rewrite = prefer_uint8_dot(rhs_type);
    if (expect_rewrite) {
      rewrite_count++;
    }

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    if (expect_rewrite) {
      EXPECT_THAT(subgraph.value(quantized_id), HasType(ynn_type_int8));
      EXPECT_THAT(subgraph.value(padded_quantized_id), HasType(ynn_type_int8));

      EXPECT_THAT(ProducerOf(zp_id, subgraph), IsDynamicQuantization(0));

      const ynn_node& dot_node = ProducerOf(output_id, subgraph);
      uint32_t dot_in_id = dot_node.inputs[0];
      EXPECT_THAT(subgraph.value(dot_in_id), HasType(ynn_type_uint8));
    } else {
      EXPECT_THAT(subgraph.value(quantized_id), HasType(ynn_type_int8));
      EXPECT_THAT(subgraph.value(padded_quantized_id), HasType(ynn_type_int8));
    }
  }
  EXPECT_GT(rewrite_count, 0);
}

TEST(fusion, requantize_quantize) {
  // requantize_to_uint8(quantize_int8(input, scale, zero_point)) ->
  // quantize_uint8(input, scale, zero_point + 128)
  // Leaves the old quantize node in place because it has another consumer.
  const uint32_t input_id = 0;
  const uint32_t scale_id = 1;
  const uint32_t zp_id = 2;
  const uint32_t output_id = 3;
  const uint32_t output2_id = 4;

  SubgraphBuilder builder(5);
  uint32_t q_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, input_id)
      .AddInput(ynn_type_fp32, 2, scale_id)
      .AddScalar<int32_t>(0, zp_id)
      .AddOutput(ynn_type_uint8, 2, output_id)
      .AddOutput(ynn_type_int8, 2, output2_id)
      .AddTensor(ynn_type_int8, 2, q_id);

  builder.AddQuantize(input_id, ynn_type_int8, zp_id, scale_id, q_id)
      .AddUnary(ynn_unary_requantize_to_uint8, q_id, output_id)
      .AddCopy(q_id, output2_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  // Valid nodes: quantize_int8, copy, quantize_uint8
  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(3), HasValidValueCount(7)));
  EXPECT_THAT(ProducerOf(output_id, subgraph),
              AllOf(IsTernary(ternary_op::quantize_uint8),
                    InputsInclude(input_id, scale_id)));

  uint32_t new_zp_id = ProducerOf(output_id, subgraph).inputs[2];
  EXPECT_THAT(ValuesIn<int32_t>(subgraph.value(new_zp_id)), ElementsAre(128));

  // Check that old quantize is still there and has correct type
  EXPECT_THAT(subgraph.value(q_id), HasType(ynn_type_int8));
  EXPECT_THAT(ProducerOf(q_id, subgraph),
              AllOf(IsTernary(ternary_op::quantize_int8),
                    InputsInclude(input_id, scale_id)));
}

TEST(fusion, multiply_reciprocal) {
  // rewrite multiply(x, divide(1, y)) -> divide(x, y)
  const uint32_t x_id = 0;
  const uint32_t y_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder builder(3);
  uint32_t one_id = builder.DefineScalar<float>(1.0f);
  uint32_t reciprocal_y_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddInput(ynn_type_fp32, 2, y_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, reciprocal_y_id);

  builder.AddBinary(ynn_binary_divide, one_id, y_id, reciprocal_y_id)
      .AddBinary(ynn_binary_multiply, x_id, reciprocal_y_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(3)));
  EXPECT_THAT(ProducerOf(out_id, subgraph),
              AllOf(IsBinary(ynn_binary_divide), InputsAre(x_id, y_id)));
}

TEST(fusion, multiply_reciprocal_commutative) {
  // rewrite multiply(divide(1, y), x) -> divide(x, y)
  const uint32_t x_id = 0;
  const uint32_t y_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder builder(3);
  uint32_t one_id = builder.DefineScalar<float>(1.0f);
  uint32_t reciprocal_y_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddInput(ynn_type_fp32, 2, y_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, reciprocal_y_id);

  builder.AddBinary(ynn_binary_divide, one_id, y_id, reciprocal_y_id)
      .AddBinary(ynn_binary_multiply, reciprocal_y_id, x_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1), HasValidValueCount(3)));
  EXPECT_THAT(ProducerOf(out_id, subgraph),
              AllOf(IsBinary(ynn_binary_divide), InputsAre(x_id, y_id)));
}

TEST(fusion, rsqrt_input_fusion) {
  // rsqrt(mul(add(x, B), A)) -> rsqrt(x, multiplier = A, offset = B * A)
  // (assuming initial multiplier = 1, offset = 0)
  const uint32_t x_id = 0;
  const uint32_t b_id = 1;
  const uint32_t a_id = 2;
  const uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  uint32_t y_id = YNN_INVALID_VALUE_ID;
  uint32_t z_id = YNN_INVALID_VALUE_ID;
  float b = 3.0f;
  float a = 2.0f;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(b, b_id)
      .AddScalar(a, a_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, z_id);

  builder.AddBinary(ynn_binary_add, x_id, b_id, y_id)
      .AddBinary(ynn_binary_multiply, y_id, a_id, z_id)
      .AddUnary(ynn_unary_rsqrt, z_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1)));
  const ynn_node& node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(node, IsUnary(ynn_unary_rsqrt));
  const auto& unary = std::get<ynn_node::unary_elementwise>(node.op);
  EXPECT_NEAR(unary.params.rsqrt.input_multiplier, 2.0f, 1e-6f);
  EXPECT_NEAR(unary.params.rsqrt.input_offset, 6.0f, 1e-6f);
}

TEST(fusion, rsqrt_transpose_fusion) {
  // rsqrt(transpose(mul(x, A))) -> rsqrt(transpose(x), multiplier = A)
  const uint32_t x_id = 0;
  const uint32_t a_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder builder(3);
  uint32_t y_id = YNN_INVALID_VALUE_ID;
  uint32_t z_id = YNN_INVALID_VALUE_ID;
  float a = 2.0f;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(a, a_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, z_id);

  builder.AddBinary(ynn_binary_multiply, x_id, a_id, y_id)
      .AddTranspose({1, 0}, y_id, z_id)
      .AddUnary(ynn_unary_rsqrt, z_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2)));
  const ynn_node& transpose_node = ProducerOf(z_id, subgraph);
  EXPECT_THAT(transpose_node,
              IsStaticTransposeWithPerm(testing::ElementsAre(1, 0)));
  EXPECT_EQ(transpose_node.inputs[0], x_id);

  const ynn_node& rsqrt_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(rsqrt_node, IsUnary(ynn_unary_rsqrt));
  const auto& unary = std::get<ynn_node::unary_elementwise>(rsqrt_node.op);
  EXPECT_NEAR(unary.params.rsqrt.input_multiplier, 2.0f, 1e-6f);
}

TEST(fusion, rsqrt_transpose_shared_no_fusion) {
  const uint32_t x_id = 0;
  const uint32_t a_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder builder(3);
  uint32_t y_id = YNN_INVALID_VALUE_ID;
  uint32_t z_id = YNN_INVALID_VALUE_ID;
  uint32_t r_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(2.0f, a_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, z_id)
      .AddTensor(ynn_type_fp32, 2, r_id);

  builder.AddBinary(ynn_binary_multiply, x_id, a_id, y_id)
      .AddTranspose({1, 0}, y_id, z_id)
      .AddUnary(ynn_unary_rsqrt, z_id, r_id)
      .AddBinary(ynn_binary_divide, r_id, z_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  subgraph.fusion();
  subgraph.invalidate_dead_values();

  const ynn_node& transpose_node = ProducerOf(z_id, subgraph);
  EXPECT_EQ(transpose_node.inputs[0], y_id);
  const ynn_node& mul_node = ProducerOf(y_id, subgraph);
  EXPECT_THAT(mul_node, IsBinary(ynn_binary_multiply));
  const ynn_node& rsqrt_node = ProducerOf(r_id, subgraph);
  EXPECT_THAT(rsqrt_node, IsUnary(ynn_unary_rsqrt));
  const auto& unary = std::get<ynn_node::unary_elementwise>(rsqrt_node.op);
  EXPECT_NEAR(unary.params.rsqrt.input_multiplier, 1.0f, 1e-6f);
}

TEST(fusion, rsqrt_transpose_external_output_no_fusion) {
  const uint32_t x_id = 0;
  const uint32_t a_id = 1;
  const uint32_t z_id = 2;
  const uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  uint32_t y_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(2.0f, a_id)
      .AddOutput(ynn_type_fp32, 2, z_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_id);

  builder.AddBinary(ynn_binary_multiply, x_id, a_id, y_id)
      .AddTranspose({1, 0}, y_id, z_id)
      .AddUnary(ynn_unary_rsqrt, z_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();
  subgraph.fusion();
  subgraph.invalidate_dead_values();

  const ynn_node& transpose_node = ProducerOf(z_id, subgraph);
  EXPECT_EQ(transpose_node.inputs[0], y_id);
  const ynn_node& mul_node = ProducerOf(y_id, subgraph);
  EXPECT_THAT(mul_node, IsBinary(ynn_binary_multiply));
  const ynn_node& rsqrt_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(rsqrt_node, IsUnary(ynn_unary_rsqrt));
  const auto& unary = std::get<ynn_node::unary_elementwise>(rsqrt_node.op);
  EXPECT_NEAR(unary.params.rsqrt.input_multiplier, 1.0f, 1e-6f);
}

TEST(fusion, rsqrt_transpose_input_fusion) {
  // rsqrt(add(mul(transpose(x), A), B)) -> rsqrt(transpose(x), multiplier = A,
  // offset = B)
  const uint32_t x_id = 0;
  const uint32_t a_id = 1;
  const uint32_t b_id = 2;
  const uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  uint32_t y_id = YNN_INVALID_VALUE_ID;
  uint32_t z_id = YNN_INVALID_VALUE_ID;
  uint32_t w_id = YNN_INVALID_VALUE_ID;
  float a = 2.0f;
  float b = 3.0f;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(a, a_id)
      .AddScalar(b, b_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, z_id)
      .AddTensor(ynn_type_fp32, 2, w_id);

  builder.AddTranspose({1, 0}, x_id, y_id)
      .AddBinary(ynn_binary_multiply, y_id, a_id, z_id)
      .AddBinary(ynn_binary_add, z_id, b_id, w_id)
      .AddUnary(ynn_unary_rsqrt, w_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2)));
  const ynn_node& transpose_node = ProducerOf(y_id, subgraph);
  EXPECT_THAT(transpose_node,
              IsStaticTransposeWithPerm(testing::ElementsAre(1, 0)));
  EXPECT_EQ(transpose_node.inputs[0], x_id);

  const ynn_node& rsqrt_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(rsqrt_node, IsUnary(ynn_unary_rsqrt));
  EXPECT_EQ(rsqrt_node.inputs[0], y_id);
  const auto& unary = std::get<ynn_node::unary_elementwise>(rsqrt_node.op);
  EXPECT_NEAR(unary.params.rsqrt.input_multiplier, 2.0f, 1e-6f);
  EXPECT_NEAR(unary.params.rsqrt.input_offset, 3.0f, 1e-6f);
}

TEST(fusion, rsqrt_input_transpose_fusion) {
  // rsqrt(add(transpose(mul(x, A)), B)) -> rsqrt(transpose(x), multiplier = A,
  // offset = B)
  const uint32_t x_id = 0;
  const uint32_t a_id = 1;
  const uint32_t b_id = 2;
  const uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  uint32_t y_id = YNN_INVALID_VALUE_ID;
  uint32_t z_id = YNN_INVALID_VALUE_ID;
  uint32_t w_id = YNN_INVALID_VALUE_ID;
  float a = 2.0f;
  float b = 3.0f;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(a, a_id)
      .AddScalar(b, b_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, z_id)
      .AddTensor(ynn_type_fp32, 2, w_id);

  builder.AddBinary(ynn_binary_multiply, x_id, a_id, y_id)
      .AddTranspose({1, 0}, y_id, z_id)
      .AddBinary(ynn_binary_add, z_id, b_id, w_id)
      .AddUnary(ynn_unary_rsqrt, w_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2)));
  const ynn_node& transpose_node = ProducerOf(z_id, subgraph);
  EXPECT_THAT(transpose_node,
              IsStaticTransposeWithPerm(testing::ElementsAre(1, 0)));
  EXPECT_EQ(transpose_node.inputs[0], x_id);

  const ynn_node& rsqrt_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(rsqrt_node, IsUnary(ynn_unary_rsqrt));
  EXPECT_EQ(rsqrt_node.inputs[0], z_id);
  const auto& unary = std::get<ynn_node::unary_elementwise>(rsqrt_node.op);
  EXPECT_NEAR(unary.params.rsqrt.input_multiplier, 2.0f, 1e-6f);
  EXPECT_NEAR(unary.params.rsqrt.input_offset, 3.0f, 1e-6f);
}

TEST(fusion, rsqrt_multiply_add_fusion) {
  // rsqrt(add(mul(x, A), B)) -> rsqrt(x, multiplier = A, offset = B)
  const uint32_t x_id = 0;
  const uint32_t a_id = 1;
  const uint32_t b_id = 2;
  const uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  uint32_t y_id = YNN_INVALID_VALUE_ID;
  uint32_t z_id = YNN_INVALID_VALUE_ID;
  float a = 2.0f;
  float b = 3.0f;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(a, a_id)
      .AddScalar(b, b_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, z_id);

  builder.AddBinary(ynn_binary_multiply, x_id, a_id, y_id)
      .AddBinary(ynn_binary_add, y_id, b_id, z_id)
      .AddUnary(ynn_unary_rsqrt, z_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1)));
  const ynn_node& rsqrt_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(rsqrt_node, IsUnary(ynn_unary_rsqrt));
  EXPECT_EQ(rsqrt_node.inputs[0], x_id);
  const auto& unary = std::get<ynn_node::unary_elementwise>(rsqrt_node.op);
  EXPECT_NEAR(unary.params.rsqrt.input_multiplier, 2.0f, 1e-6f);
  EXPECT_NEAR(unary.params.rsqrt.input_offset, 3.0f, 1e-6f);
}

TEST(fusion, rsqrt_transpose_ternary_multiply_fusion) {
  // rsqrt(mul(mul(transpose(x), A), B)) -> rsqrt(transpose(x), multiplier = A *
  // B)
  const uint32_t x_id = 0;
  const uint32_t a_id = 1;
  const uint32_t b_id = 2;
  const uint32_t out_id = 3;
  SubgraphBuilder builder(4);
  uint32_t y_id = YNN_INVALID_VALUE_ID;
  uint32_t z_id = YNN_INVALID_VALUE_ID;
  uint32_t w_id = YNN_INVALID_VALUE_ID;
  float a = 2.0f;
  float b = 3.0f;
  builder.AddInput(ynn_type_fp32, 2, x_id)
      .AddScalar(a, a_id)
      .AddScalar(b, b_id)
      .AddOutput(ynn_type_fp32, 2, out_id)
      .AddTensor(ynn_type_fp32, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, z_id)
      .AddTensor(ynn_type_fp32, 2, w_id);

  builder.AddTranspose({1, 0}, x_id, y_id)
      .AddBinary(ynn_binary_multiply, y_id, a_id, z_id)
      .AddBinary(ynn_binary_multiply, z_id, b_id, w_id)
      .AddUnary(ynn_unary_rsqrt, w_id, out_id);

  ynn_subgraph& subgraph = *builder.GetSubgraph();

  subgraph.fusion();
  subgraph.invalidate_dead_values();

  ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2)));
  const ynn_node& transpose_node = ProducerOf(y_id, subgraph);
  EXPECT_THAT(transpose_node,
              IsStaticTransposeWithPerm(testing::ElementsAre(1, 0)));
  EXPECT_EQ(transpose_node.inputs[0], x_id);

  const ynn_node& rsqrt_node = ProducerOf(out_id, subgraph);
  EXPECT_THAT(rsqrt_node, IsUnary(ynn_unary_rsqrt));
  EXPECT_EQ(rsqrt_node.inputs[0], y_id);
  const auto& unary = std::get<ynn_node::unary_elementwise>(rsqrt_node.op);
  EXPECT_NEAR(unary.params.rsqrt.input_multiplier, 6.0f, 1e-6f);
}

TEST(fusion, dequantize_dot_bf16_offset_type) {
  {
    const uint32_t a_id = 0;
    const uint32_t b_id = 1;
    const uint32_t a_offset_id = 2;
    const uint32_t b_offset_id = 3;
    const uint32_t c_id = 4;
    const uint32_t d_id = 5;
    const uint32_t out_id = 6;
    SubgraphBuilder builder(7);

    uint32_t sm_id = YNN_INVALID_VALUE_ID;
    uint32_t dot_output_id = YNN_INVALID_VALUE_ID;
    uint32_t zero_id = builder.DefineScalar(0);

    builder.AddInput(ynn_type_uint8, 2, a_id)
        .AddInput(ynn_type_int8, 2, b_id)
        .AddInput(ynn_type_int32, {4, 1}, a_offset_id)
        .AddInput(ynn_type_int32, {1, 8}, b_offset_id)
        .AddInput(ynn_type_fp32, {4, 1}, c_id)
        .AddInput(ynn_type_fp32, {1, 8}, d_id)
        .AddOutput(ynn_type_bf16, 2, out_id)
        .AddTensor(ynn_type_int32, 2, sm_id)
        .AddTensor(ynn_type_int32, 2, dot_output_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();
    ynn_node sm_node;
    ynn::define_ternary(
        subgraph, sm_node, zero_id, a_offset_id, b_offset_id, sm_id,
        ternary_op::subtract_multiply,
        get_ternary_kernel(ternary_op::subtract_multiply, ynn_type_int32,
                           ynn_type_int32, ynn_type_int32, ynn_type_int32));
    subgraph.add_node(std::move(sm_node));

    builder.AddDot(1, a_id, b_id, sm_id, dot_output_id);

    ynn_node mul_node;
    ynn::define_ternary(subgraph, mul_node, dot_output_id, c_id, d_id, out_id,
                        ternary_op::multiply, nullptr);
    subgraph.add_node(std::move(mul_node));

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    const ynn_node& dequant_node = ProducerOf(out_id, subgraph);
    ASSERT_THAT(dequant_node, AllOf(IsDequantizeDot(), HasInputCount(6)));
    EXPECT_EQ(subgraph.value(dequant_node.inputs[5]).type, ynn_type_fp32);
    EXPECT_EQ(subgraph.value(dequant_node.inputs[5]).data->elem_size,
              sizeof(float));
  }
  {
    SubgraphBuilder builder(7);
    uint32_t dequant_out_id = YNN_INVALID_VALUE_ID;
    uint32_t zero_id = builder.DefineScalar(0.0f);
    builder.AddInput(ynn_type_int32, 2, 0)
        .AddInput(ynn_type_int32, 1, 1)
        .AddInput(ynn_type_int32, 1, 2)
        .AddInput(ynn_type_fp32, 1, 3)
        .AddInput(ynn_type_fp32, 1, 4)
        .AddInput(ynn_type_bf16, 1, 5)
        .AddOutput(ynn_type_bf16, 2, 6)
        .AddTensor(ynn_type_bf16, 2, dequant_out_id);

    ynn_subgraph& subgraph = *builder.GetSubgraph();
    ynn_node rescale_node;
    ynn::define_dequantize_dot(subgraph, rescale_node, ynn_type_bf16, 0, 1, 2,
                               3, 4, zero_id, dequant_out_id,
                               ynn::dequantize_dot_params{});
    subgraph.add_node(std::move(rescale_node));

    ynn_node add_node;
    ynn::define_binary(subgraph, add_node, dequant_out_id, 5, 6, ynn_binary_add,
                       nullptr);
    subgraph.add_node(std::move(add_node));

    subgraph.fusion();
    subgraph.invalidate_dead_values();

    EXPECT_THAT(ProducerOf(6, subgraph), IsBinary(ynn_binary_add));
  }
}

TEST(fusion, dequantize_dot_broadcast_shapes) {
  // Offset outranking `dot` ([2, 4] dot vs [2, 2, 4] offset), and `dot`
  // broadcast along M or N ([1, 4] and [2, 1] dot vs [3, 4] and [2, 4] offset).
  auto run_case =
      [](std::vector<size_t> dot_shape, std::vector<int32_t> dot_data,
         std::vector<size_t> a_scale_shape, std::vector<float> a_scale_data,
         std::vector<size_t> b_scale_shape, std::vector<float> b_scale_data,
         std::vector<size_t> offset_shape, std::vector<float> offset_data,
         std::vector<size_t> out_shape, Tensor<float>& out) {
        SubgraphBuilder builder(7);
        uint32_t dequant_out_id = YNN_INVALID_VALUE_ID;
        uint32_t zero_id = builder.DefineScalar(0.0f);
        builder.AddInput(ynn_type_int32, dot_shape, 0)
            .AddInput(ynn_type_int32, {1}, 1)
            .AddInput(ynn_type_int32, {1}, 2)
            .AddInput(ynn_type_fp32, a_scale_shape, 3)
            .AddInput(ynn_type_fp32, b_scale_shape, 4)
            .AddInput(ynn_type_fp32, offset_shape, 5)
            .AddOutput(ynn_type_fp32, out_shape, 6)
            .AddTensor(ynn_type_fp32, dot_shape.size(), dequant_out_id);

        ynn_subgraph& subgraph = *builder.GetSubgraph();
        ynn_node rescale_node;
        ASSERT_TRUE(ynn::define_dequantize_dot(
            subgraph, rescale_node, ynn_type_fp32, 0, 1, 2, 3, 4, zero_id,
            dequant_out_id, ynn::dequantize_dot_params{}));
        subgraph.add_node(std::move(rescale_node));
        builder.AddBinary(ynn_binary_add, dequant_out_id, 5, 6);

        subgraph.fusion();
        subgraph.invalidate_dead_values();
        ASSERT_THAT(subgraph, HasValidNodeCount(1));
        const ynn_node& fused = ProducerOf(6, subgraph);
        ASSERT_THAT(fused, IsDequantizeDot());
        EXPECT_EQ(subgraph.value(6).rank(), out_shape.size());

        int32_t a_off = 2;
        int32_t b_off = 3;
        Runtime runtime(builder.GetSubgraph());
        ASSERT_EQ(runtime.Status(), ynn_status_success);
        out = Tensor<float>(out_shape);
        runtime.ReshapeExternalTensor(dot_shape, dot_data.data(), 0)
            .ReshapeExternalTensor({1}, &a_off, 1)
            .ReshapeExternalTensor({1}, &b_off, 2)
            .ReshapeExternalTensor(a_scale_shape, a_scale_data.data(), 3)
            .ReshapeExternalTensor(b_scale_shape, b_scale_data.data(), 4)
            .ReshapeExternalTensor(offset_shape, offset_data.data(), 5)
            .ReshapeRuntime();
        ASSERT_EQ(runtime.Status(), ynn_status_success);
        EXPECT_EQ(runtime.GetExternalTensorShape(6), out_shape);
        runtime.SetupExternalTensor(out.data(), 6).InvokeRuntime();
        ASSERT_EQ(runtime.Status(), ynn_status_success);
      };

  // Case 1: 3D offset [2, 2, 4] on 2D dot [2, 4].
  {
    std::vector<int32_t> dot = {10, 11, 12, 13, 14, 15, 16, 17};
    std::vector<float> a_scale = {0.5f, 1.0f};
    std::vector<float> b_scale = {1.0f, 2.0f, 1.0f, 2.0f};
    std::vector<float> offset(16);
    for (size_t i = 0; i < 16; ++i) offset[i] = static_cast<float>(i);
    Tensor<float> out;
    ASSERT_NO_FATAL_FAILURE(run_case({2, 4}, dot, {2, 1}, a_scale, {4}, b_scale,
                                     {2, 2, 4}, offset, {2, 2, 4}, out));
    for (size_t b = 0; b < 2; ++b) {
      for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 4; ++j) {
          float expected =
              static_cast<float>(dot[i * 4 + j] - 6) * a_scale[i] * b_scale[j] +
              offset[(b * 2 + i) * 4 + j];
          EXPECT_FLOAT_EQ(out(b, i, j), expected);
        }
      }
    }
  }

  // Case 2: dot broadcast along M ([1, 4] dot, [3, 1] a_scale, [3, 4] offset).
  {
    std::vector<int32_t> dot = {10, 11, 12, 13};
    std::vector<float> a_scale = {1.0f, 2.0f, 3.0f};
    std::vector<float> b_scale = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> offset(12, 1.5f);
    Tensor<float> out;
    ASSERT_NO_FATAL_FAILURE(run_case({1, 4}, dot, {3, 1}, a_scale, {4}, b_scale,
                                     {3, 4}, offset, {3, 4}, out));
    for (size_t i = 0; i < 3; ++i) {
      for (size_t j = 0; j < 4; ++j) {
        float expected =
            static_cast<float>(dot[j] - 6) * a_scale[i] + offset[i * 4 + j];
        EXPECT_FLOAT_EQ(out(i, j), expected);
      }
    }
  }

  // Case 3: dot broadcast along N ([2, 1] dot, [4] b_scale, [2, 4] offset).
  {
    std::vector<int32_t> dot = {10, 20};
    std::vector<float> a_scale = {0.5f, 1.0f};
    std::vector<float> b_scale = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> offset = {0.5f, 1.0f, 1.5f, 2.0f,
                                 2.5f, 3.0f, 3.5f, 4.0f};
    Tensor<float> out;
    ASSERT_NO_FATAL_FAILURE(run_case({2, 1}, dot, {2, 1}, a_scale, {4}, b_scale,
                                     {2, 4}, offset, {2, 4}, out));
    for (size_t i = 0; i < 2; ++i) {
      for (size_t j = 0; j < 4; ++j) {
        float expected =
            static_cast<float>(dot[i] - 6) * a_scale[i] * b_scale[j] +
            offset[i * 4 + j];
        EXPECT_FLOAT_EQ(out(i, j), expected);
      }
    }
  }
}

}  // namespace ynn
