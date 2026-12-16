// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/subgraph/subgraph.h"
#include "ynnpack/subgraph/test/matchers.h"
#include "ynnpack/subgraph/test/subgraph_builder.h"

namespace ynn {

using ::testing::AllOf;
using ::testing::ElementsAreArray;
using ::testing::Not;

namespace {

template <typename A, typename X>
void RunSubgraph(ynn_subgraph_t subgraph,
                 const std::vector<uint32_t>& input_ids,
                 const std::vector<std::vector<A>>& input_datas,
                 const std::vector<TensorShape>& input_shapes,
                 uint32_t output_id, std::vector<X>& output_data,
                 bool optimize) {
  Runtime runtime(subgraph, nullptr, 0, optimize);
  ASSERT_EQ(input_ids.size(), input_datas.size());
  ASSERT_EQ(input_ids.size(), input_shapes.size());
  for (size_t i = 0; i < input_ids.size(); ++i) {
    runtime.ReshapeExternalTensor(
        input_shapes[i], const_cast<A*>(input_datas[i].data()), input_ids[i]);
  }
  runtime.SetupExternalTensor(output_data.data(), output_id);
  ASSERT_EQ(runtime.ReshapeRuntime().Status(), ynn_status_success);
  ASSERT_EQ(runtime.InvokeRuntime().Status(), ynn_status_success);
}

// Runs fusion on the subgraph and checks the structure if `subgraph_check` is
// provided.
void FuseAndCheck(SubgraphBuilder& builder,
                  std::function<void(const ynn_subgraph&)> subgraph_check) {
  ynn_subgraph& subgraph = *builder.GetSubgraph();
  subgraph.fusion();
  subgraph.invalidate_dead_values();
  if (subgraph_check) {
    subgraph_check(subgraph);
  }
}

// Runs the subgraph with fusion disabled and enabled and checks that the
// outputs are the same.
template <typename A, typename X>
void RunFuseCompare(
    SubgraphBuilder& builder, const std::vector<uint32_t>& input_ids,
    const std::vector<std::vector<A>>& input_datas,
    const std::vector<TensorShape>& input_shapes, uint32_t output_id,
    size_t output_size,
    std::function<void(const ynn_subgraph&)> subgraph_check = nullptr) {
  std::vector<X> output_before(output_size);
  RunSubgraph<A, X>(builder.GetSubgraph(), input_ids, input_datas, input_shapes,
                    output_id, output_before, /*optimize=*/false);

  FuseAndCheck(builder, subgraph_check);

  std::vector<X> output_after(output_size);
  RunSubgraph<A, X>(builder.GetSubgraph(), input_ids, input_datas, input_shapes,
                    output_id, output_after, /*optimize=*/true);
  EXPECT_THAT(output_after, ElementsAreArray(output_before));
}

}  // namespace

TEST(fusion_lut, single_node_simple) {
  // y_int8 = sigmoid(x_int8).

  const quantization_params quantization = {
      .zero_point = -128,
      .scale = 1.0f / 255.0f,
  };

  SubgraphBuilder builder(/*external_value_count=*/2);
  uint32_t input_id = 0;
  uint32_t output_id = 1;
  uint32_t a_id = YNN_INVALID_VALUE_ID;
  uint32_t x_id = YNN_INVALID_VALUE_ID;
  builder.AddInput(ynn_type_int8, 1, input_id)
      .AddOutput(ynn_type_int8, 1, output_id)
      .AddTensor(ynn_type_fp32, 1, a_id)
      .AddTensor(ynn_type_fp32, 1, x_id);

  builder.AddDequantize(input_id, quantization, ynn_type_fp32, a_id)
      .AddUnary(ynn_unary_sigmoid, a_id, x_id)
      .AddQuantize(x_id, ynn_type_int8, quantization, output_id);

  std::vector<int8_t> input_data(256);
  std::iota(input_data.begin(), input_data.end(), -128);

  RunFuseCompare<int8_t, int8_t>(
      builder, {input_id}, {input_data}, {TensorShape({input_data.size()})},
      output_id, 256, [&](const ynn_subgraph& subgraph) {
        ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2),
                                    HasValidValueIds(input_id, output_id)));
        const ynn_node& lut_node = ProducerOf(output_id, subgraph);
        EXPECT_THAT(lut_node, IsLut(subgraph));

        uint32_t gather_index_id = lut_node.inputs[1];
        EXPECT_THAT(lut_node,
                    InputsAre(IsValidValueIn(subgraph), gather_index_id));

        const ynn_node& copy_node = ProducerOf(gather_index_id, subgraph);
        EXPECT_THAT(copy_node, AllOf(IsCopy(), InputsAre(input_id)));
      });
}

TEST(fusion_lut, single_node) {
  // Similar to `unary_lut_single_simple`, but checks that the subgraphs before
  // and after the rewrite are the same.
  //
  // a * b -> x
  // x -> sigmoid -> y
  // y + c -> d

  SubgraphBuilder builder(/*external_value_count=*/4);
  uint32_t a_id = 0;
  uint32_t b_id = 1;
  uint32_t c_id = 2;
  uint32_t d_id = 3;
  uint32_t x_id = YNN_INVALID_VALUE_ID;
  uint32_t y_id = YNN_INVALID_VALUE_ID;

  builder.AddInput(ynn_type_int8, {256}, a_id)
      .AddInput(ynn_type_int8, {256}, b_id)
      .AddInput(ynn_type_int8, {256}, c_id)
      .AddOutput(ynn_type_int8, {256}, d_id)
      .AddTensor(ynn_type_int8, {256}, x_id)
      .AddTensor(ynn_type_int8, {256}, y_id);

  builder.AddBinary(ynn_binary_multiply, a_id, b_id, x_id)
      .AddUnary(ynn_unary_sigmoid, x_id, y_id)
      .AddBinary(ynn_binary_add, y_id, c_id, d_id);

  std::vector<int8_t> a_data(256);
  std::iota(a_data.begin(), a_data.end(), -128);
  std::vector<int8_t> b_data(256, 2);
  std::vector<int8_t> c_data(256, 3);

  RunFuseCompare<int8_t, int8_t>(
      builder, {a_id, b_id, c_id}, {a_data, b_data, c_data},
      {TensorShape({a_data.size()}), TensorShape({b_data.size()}),
       TensorShape({c_data.size()})},
      d_id, 256, [&](const ynn_subgraph& subgraph) {
        // YNNPACK inserts dequantize/quantize ops to implement the quantization
        // in this test.
        ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(10),
                                    HasValidValueIds(a_id, b_id, c_id, d_id)));
        EXPECT_THAT(ProducerOf(x_id, subgraph), IsUnary(ynn_unary_convert));

        const ynn_node& lut_node = ProducerOf(y_id, subgraph);
        EXPECT_THAT(lut_node, IsLut(subgraph));

        uint32_t gather_index_id = lut_node.inputs[1];
        EXPECT_THAT(lut_node,
                    InputsAre(IsValidValueIn(subgraph), gather_index_id));

        const ynn_node& copy_node = ProducerOf(gather_index_id, subgraph);
        EXPECT_THAT(copy_node, AllOf(IsCopy(), InputsAre(x_id)));

        EXPECT_THAT(ProducerOf(d_id, subgraph), IsUnary(ynn_unary_convert));
      });
}

TEST(fusion_lut, multiple_unary_chain) {
  // x -> (convert) -> a -> (square) -> b -> (exp) -> c -> (convert) -> y.
  uint32_t x_id = 0;
  uint32_t y_id = 1;
  uint32_t a_id = 2;
  uint32_t b_id = 3;
  uint32_t c_id = 4;

  SubgraphBuilder builder(/*external_value_count=*/8);

  builder.AddInput(ynn_type_uint8, {256}, x_id)
      .AddOutput(ynn_type_uint8, {256}, y_id);

  builder.AddTensor(ynn_type_fp32, {256}, a_id)
      .AddTensor(ynn_type_fp32, {256}, b_id)
      .AddTensor(ynn_type_fp32, {256}, c_id);

  builder.AddConvert(x_id, ynn_type_fp32, a_id)
      .AddUnary(ynn_unary_square, a_id, b_id)
      .AddUnary(ynn_unary_exp, b_id, c_id)
      .AddConvert(c_id, ynn_type_uint8, y_id);

  std::vector<uint8_t> input_data(256);
  std::iota(input_data.begin(), input_data.end(), -128);

  RunFuseCompare<uint8_t, uint8_t>(
      builder, {x_id}, {input_data}, {TensorShape({input_data.size()})}, y_id,
      256, [&](const ynn_subgraph& subgraph) {
        ASSERT_THAT(subgraph,
                    AllOf(HasValidNodeCount(1), HasValidValueIds(x_id, y_id)));
        EXPECT_THAT(
            ProducerOf(y_id, subgraph),
            AllOf(IsLut(subgraph), InputsAre(IsValidValueIn(subgraph), x_id)));
      });
}

TEST(fusion_lut, elu_chain) {
  // Implements ELU operation:
  //
  // if x > 0, y = x.
  // if x <= 0, y = alpha * (exp(x) - 1).
  //
  // This graph involves nodes with multiple consumers (a has 2 consumers) that
  // eventually feed into a single output node. It also involves binary nodes
  // with constants.
  //
  // x -> (convert) -> a
  //
  //  a ->
  //      \ -> (min) -> b -> (expm1) -> c
  // 0.0f ->
  //
  //    c ->
  //        \ -> (multiply) -> e
  // d_const ->
  //
  // a ->
  //     \ -> (max) -> f -> (convert) -> y
  //   e ->
  //
  uint32_t x_id = 0;
  uint32_t y_id = 1;
  uint32_t a_id = 2;
  uint32_t b_id = 3;
  uint32_t c_id = 4;
  uint32_t e_id = 5;
  uint32_t f_id = 6;

  SubgraphBuilder builder(/*external_value_count=*/7);
  builder.AddInput(ynn_type_uint8, 3, x_id)
      .AddOutput(ynn_type_uint8, 3, y_id)
      // Intermediate tensors (fp32)
      .AddTensor(ynn_type_fp32, 3, a_id)
      .AddTensor(ynn_type_fp32, 3, b_id)
      .AddTensor(ynn_type_fp32, 3, c_id)
      .AddTensor(ynn_type_fp32, 3, e_id)
      .AddTensor(ynn_type_fp32, 3, f_id);

  const uint32_t zero_id = builder.DefineScalar<float>(0.0f);
  const uint32_t alpha_const_id = builder.DefineScalar<float>(1.0f);

  // Build the chain
  builder.AddConvert(x_id, ynn_type_fp32, a_id)
      .AddBinary(ynn_binary_min, a_id, zero_id, b_id)
      .AddUnary(ynn_unary_exp, b_id, c_id)
      .AddBinary(ynn_binary_multiply, c_id, alpha_const_id, e_id)
      .AddBinary(ynn_binary_max, a_id, e_id, f_id)
      .AddConvert(f_id, ynn_type_uint8, y_id);

  std::vector<uint8_t> input_data(256);
  std::iota(input_data.begin(), input_data.end(), 0);

  RunFuseCompare<uint8_t, uint8_t>(
      builder, {x_id}, {input_data}, {TensorShape({4, 8, 8})}, y_id, 256,
      [&](const ynn_subgraph& subgraph) {
        ASSERT_THAT(subgraph,
                    AllOf(HasValidNodeCount(1), HasValidValueIds(x_id, y_id)));
        // LUT inputs: First is index (x), second is table (generated const).
        EXPECT_THAT(
            ProducerOf(y_id, subgraph),
            AllOf(IsLut(subgraph), InputsAre(IsValidValueIn(subgraph), x_id)));
      });
}

TEST(fusion_lut, branching_2_luts) {
  // x -> (abs) -> t -> (ceil) -> y
  //                 \ -> (floor) -> z.
  //
  // Results in 2 luts:
  // x -> (lut_xy) -> y
  //     \
  //      -> (lut_xz) -> z

  SubgraphBuilder builder(/*external_value_count=*/3);
  uint32_t x_id = 0;
  uint32_t y_id = 1;
  uint32_t z_id = 2;
  uint32_t t_id = YNN_INVALID_VALUE_ID;

  builder.AddInput(ynn_type_int8, {256}, x_id)
      .AddTensor(ynn_type_int8, {256}, t_id)
      .AddOutput(ynn_type_int8, {256}, y_id)
      .AddOutput(ynn_type_int8, {256}, z_id);

  builder.AddUnary(ynn_unary_abs, x_id, t_id)
      .AddUnary(ynn_unary_ceil, t_id, y_id)
      .AddUnary(ynn_unary_floor, t_id, z_id);

  FuseAndCheck(builder, [&](const ynn_subgraph& subgraph) {
    ASSERT_THAT(subgraph,
                AllOf(HasValidNodeCount(4), HasValidValueIds(x_id, y_id, z_id),
                      Not(HasValidValueId(t_id))));

    const ynn_node& lut_y = ProducerOf(y_id, subgraph);
    const ynn_node& lut_z = ProducerOf(z_id, subgraph);
    EXPECT_THAT(lut_y, IsLut(subgraph));
    EXPECT_THAT(lut_z, IsLut(subgraph));

    uint32_t gather_index_y = lut_y.inputs[1];
    uint32_t gather_index_z = lut_z.inputs[1];
    EXPECT_NE(gather_index_y,
              gather_index_z);  // Verify they do NOT share the same index yet!

    EXPECT_THAT(lut_y, InputsAre(IsValidValueIn(subgraph), gather_index_y));
    EXPECT_THAT(lut_z, InputsAre(IsValidValueIn(subgraph), gather_index_z));

    const ynn_node& copy_node_y = ProducerOf(gather_index_y, subgraph);
    const ynn_node& copy_node_z = ProducerOf(gather_index_z, subgraph);
    EXPECT_THAT(copy_node_y, AllOf(IsCopy(), InputsAre(x_id)));
    EXPECT_THAT(copy_node_z, AllOf(IsCopy(), InputsAre(x_id)));
  });
}

TEST(fusion_lut, input_type_unsupported) {
  // x_fp32 -> exp -> a_fp32 -> convert -> y_uint8
  uint32_t x_id = 0;
  uint32_t a_id = 1;
  uint32_t y_id = 2;

  SubgraphBuilder builder(/*external_value_count=*/3);

  builder.AddInput(ynn_type_fp32, {256}, x_id)
      .AddTensor(ynn_type_fp32, {256}, a_id)
      .AddOutput(ynn_type_uint8, {256}, y_id);

  builder.AddUnary(ynn_unary_exp, x_id, a_id)
      .AddConvert(a_id, ynn_type_uint8, y_id);

  FuseAndCheck(builder, [&](const ynn_subgraph& subgraph) {
    // We expect 2 nodes: `exp`, `convert`
    ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2),
                                HasValidValueIds(x_id, a_id, y_id)));
    EXPECT_THAT(ProducerOf(a_id, subgraph), IsUnary(ynn_unary_exp));
    EXPECT_THAT(ProducerOf(y_id, subgraph),
                AllOf(Not(IsLut(subgraph)), IsUnary(ynn_unary_convert)));
  });
}

TEST(fusion_lut, binary_scalar_constant) {
  // x -> convert -> a
  // a + C -> b
  // b -> convert -> y
  // If C is scalar, it should fuse to LUT.
  uint32_t x_id = 0;
  uint32_t y_id = 1;
  uint32_t a_id = 2;
  uint32_t b_id = 3;

  SubgraphBuilder builder(/*external_value_count=*/4);

  builder.AddInput(ynn_type_uint8, {256}, x_id)
      .AddOutput(ynn_type_uint8, {256}, y_id);

  builder.AddTensor(ynn_type_fp32, {256}, a_id)
      .AddTensor(ynn_type_fp32, {256}, b_id);

  const uint32_t c_id = builder.DefineScalar<float>(1.0f);

  builder.AddConvert(x_id, ynn_type_fp32, a_id)
      .AddBinary(ynn_binary_add, a_id, c_id, b_id)
      .AddConvert(b_id, ynn_type_uint8, y_id);

  std::vector<uint8_t> input_data(256);
  std::iota(input_data.begin(), input_data.end(), 0);

  RunFuseCompare<uint8_t, uint8_t>(
      builder, {x_id}, {input_data}, {TensorShape({input_data.size()})}, y_id,
      256, [&](const ynn_subgraph& subgraph) {
        ASSERT_THAT(subgraph,
                    AllOf(HasValidNodeCount(1), HasValidValueIds(x_id, y_id)));
        EXPECT_THAT(
            ProducerOf(y_id, subgraph),
            AllOf(IsLut(subgraph), InputsAre(IsValidValueIn(subgraph), x_id)));
      });
}

TEST(fusion_lut, binary_nonscalar_constant_unsupported) {
  // x -> convert -> a
  // a + C -> b
  // b -> convert -> y
  // If C is not scalar, it should not fuse to LUT.
  uint32_t x_id = 0;
  uint32_t y_id = 1;
  uint32_t a_id = 2;
  uint32_t b_id = 3;
  uint32_t c_id = 4;

  SubgraphBuilder builder(/*external_value_count=*/5);

  builder.AddInput(ynn_type_uint8, {256}, x_id)
      .AddOutput(ynn_type_uint8, {256}, y_id);

  builder.AddTensor(ynn_type_fp32, {256}, a_id)
      .AddTensor(ynn_type_fp32, {256}, b_id);

  std::vector<float> c_val(256);
  std::iota(c_val.begin(), c_val.end(), 0.0f);
  builder.AddTensor(ynn_type_fp32, {256}, c_id, c_val.data());

  builder.AddConvert(x_id, ynn_type_fp32, a_id)
      .AddBinary(ynn_binary_add, a_id, c_id, b_id)
      .AddConvert(b_id, ynn_type_uint8, y_id);

  std::vector<uint8_t> input_data(256);
  std::iota(input_data.begin(), input_data.end(), 0);

  RunFuseCompare<uint8_t, uint8_t>(
      builder, {x_id}, {input_data}, {TensorShape({input_data.size()})}, y_id,
      256, [&](const ynn_subgraph& subgraph) {
        ASSERT_THAT(subgraph, HasValidValueIds(x_id, y_id, b_id));
        EXPECT_THAT(ProducerOf(y_id, subgraph),
                    AllOf(Not(IsLut(subgraph)), IsUnary(ynn_unary_convert)));
        EXPECT_THAT(ProducerOf(b_id, subgraph), IsBinary(ynn_binary_add));
      });
}

TEST(fusion_lut, int4_to_uint8) {
  constexpr quantization_params input_quantization = {
      .zero_point = -2,
      .scale = 0.25f,
  };
  constexpr quantization_params output_quantization = {
      .zero_point = 0,
      .scale = 1.0f / 255.0f,
  };

  uint32_t x_id = 0;
  uint32_t y_id = 1;
  uint32_t a_id = YNN_INVALID_VALUE_ID;
  uint32_t b_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(/*external_value_count=*/2);
  builder.AddInput(ynn_type_int4, 2, x_id)
      .AddOutput(ynn_type_uint8, 2, y_id)
      .AddTensor(ynn_type_fp32, 2, a_id)
      .AddTensor(ynn_type_fp32, 2, b_id);

  builder.AddDequantize(x_id, input_quantization, ynn_type_fp32, a_id)
      .AddUnary(ynn_unary_sigmoid, a_id, b_id)
      .AddQuantize(b_id, ynn_type_uint8, output_quantization, y_id);

  constexpr size_t rows = 3;
  constexpr size_t cols = 50;  // Exercises 32-wide SIMD loop + scalar tail.
  std::vector<int4x2> input_data(rows * (cols / 2));
  for (size_t i = 0; i < input_data.size(); ++i) {
    int8_t v0 = static_cast<int8_t>((2 * i) % 16) - 8;
    int8_t v1 = static_cast<int8_t>((2 * i + 1) % 16) - 8;
    input_data[i] = int4x2(v0, v1);
  }

  RunFuseCompare<int4x2, uint8_t>(
      builder, {x_id}, {input_data}, {TensorShape({rows, cols})}, y_id,
      rows * cols, [&](const ynn_subgraph& subgraph) {
        ASSERT_THAT(subgraph,
                    AllOf(HasValidNodeCount(2), HasValidValueIds(x_id, y_id)));
        const ynn_node& lut_node = ProducerOf(y_id, subgraph);
        EXPECT_THAT(lut_node, IsLut(subgraph));

        uint32_t gather_index_id = lut_node.inputs[1];
        EXPECT_EQ(subgraph.value(gather_index_id).type, ynn_type_uint4);
        EXPECT_THAT(ProducerOf(gather_index_id, subgraph),
                    AllOf(IsCopy(), InputsAre(x_id)));
      });
}

TEST(fusion_lut, uint4_and_int2_chains) {
  const quantization_params quantization = {
      .zero_point = -10,
      .scale = 1.0f / 64.0f,
  };

  {
    uint32_t x_id = 0;
    uint32_t y_id = 1;
    uint32_t a_id = YNN_INVALID_VALUE_ID;
    uint32_t b_id = YNN_INVALID_VALUE_ID;

    SubgraphBuilder builder(/*external_value_count=*/2);
    builder.AddInput(ynn_type_uint4, {48}, x_id)
        .AddOutput(ynn_type_int8, {48}, y_id)
        .AddTensor(ynn_type_fp32, {48}, a_id)
        .AddTensor(ynn_type_fp32, {48}, b_id);

    builder.AddConvert(x_id, ynn_type_fp32, a_id)
        .AddUnary(ynn_unary_sigmoid, a_id, b_id)
        .AddQuantize(b_id, ynn_type_int8, quantization, y_id);

    std::vector<uint4x2> input_data(24);
    for (size_t i = 0; i < input_data.size(); ++i) {
      input_data[i] = uint4x2(static_cast<uint8_t>((2 * i) % 16),
                              static_cast<uint8_t>((2 * i + 1) % 16));
    }

    RunFuseCompare<uint4x2, int8_t>(
        builder, {x_id}, {input_data}, {TensorShape({48})}, y_id, 48,
        [&](const ynn_subgraph& subgraph) {
          ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(1),
                                      HasValidValueIds(x_id, y_id)));
          EXPECT_THAT(ProducerOf(y_id, subgraph),
                      AllOf(IsLut(subgraph),
                            InputsAre(IsValidValueIn(subgraph), x_id)));
        });
  }

  {
    uint32_t x_id = 0;
    uint32_t y_id = 1;
    uint32_t a_id = YNN_INVALID_VALUE_ID;
    uint32_t b_id = YNN_INVALID_VALUE_ID;

    SubgraphBuilder builder(/*external_value_count=*/2);
    builder.AddInput(ynn_type_int2, {68}, x_id)
        .AddOutput(ynn_type_uint8, {68}, y_id)
        .AddTensor(ynn_type_fp32, {68}, a_id)
        .AddTensor(ynn_type_fp32, {68}, b_id);

    builder.AddConvert(x_id, ynn_type_fp32, a_id)
        .AddUnary(ynn_unary_exp, a_id, b_id)
        .AddConvert(b_id, ynn_type_uint8, y_id);

    std::vector<int2x4> input_data(17);
    for (size_t i = 0; i < input_data.size(); ++i) {
      input_data[i] = int2x4(-2, -1, 0, 1);
    }

    RunFuseCompare<int2x4, uint8_t>(
        builder, {x_id}, {input_data}, {TensorShape({68})}, y_id, 68,
        [&](const ynn_subgraph& subgraph) {
          ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(2),
                                      HasValidValueIds(x_id, y_id)));
          const ynn_node& lut_node = ProducerOf(y_id, subgraph);
          EXPECT_THAT(lut_node, IsLut(subgraph));
          uint32_t gather_index_id = lut_node.inputs[1];
          EXPECT_EQ(subgraph.value(gather_index_id).type, ynn_type_uint2);
          EXPECT_THAT(ProducerOf(gather_index_id, subgraph),
                      AllOf(IsCopy(), InputsAre(x_id)));
        });
  }
}

TEST(fusion_lut, diamond_after_elementwise_producer) {
  // (x0 + x1) -> quant(int8) -> q -> dequant -> a -> sigmoid -> s
  //                                              \-> mul(a, s) -> m -> quant -> y
  const quantization_params quantization = {
      .zero_point = 0,
      .scale = 1.0f / 32.0f,
  };

  uint32_t x0_id = 0;
  uint32_t x1_id = 1;
  uint32_t y_id = 2;
  uint32_t sum_id = YNN_INVALID_VALUE_ID;
  uint32_t q_id = YNN_INVALID_VALUE_ID;
  uint32_t a_id = YNN_INVALID_VALUE_ID;
  uint32_t s_id = YNN_INVALID_VALUE_ID;
  uint32_t m_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(/*external_value_count=*/3);
  builder.AddInput(ynn_type_fp32, 1, x0_id)
      .AddInput(ynn_type_fp32, 1, x1_id)
      .AddOutput(ynn_type_int8, 1, y_id)
      .AddTensor(ynn_type_fp32, 1, sum_id)
      .AddTensor(ynn_type_int8, 1, q_id)
      .AddTensor(ynn_type_fp32, 1, a_id)
      .AddTensor(ynn_type_fp32, 1, s_id)
      .AddTensor(ynn_type_fp32, 1, m_id);

  builder.AddBinary(ynn_binary_add, x0_id, x1_id, sum_id)
      .AddQuantize(sum_id, ynn_type_int8, quantization, q_id)
      .AddDequantize(q_id, quantization, ynn_type_fp32, a_id)
      .AddUnary(ynn_unary_sigmoid, a_id, s_id)
      .AddBinary(ynn_binary_multiply, a_id, s_id, m_id)
      .AddQuantize(m_id, ynn_type_int8, quantization, y_id);

  std::vector<float> x0_data(256);
  std::vector<float> x1_data(256);
  for (size_t i = 0; i < 256; ++i) {
    x0_data[i] = (static_cast<float>(i) - 128.0f) / 64.0f;
    x1_data[i] = (static_cast<float>(i % 17) - 8.0f) / 16.0f;
  }

  RunFuseCompare<float, int8_t>(
      builder, {x0_id, x1_id}, {x0_data, x1_data},
      {TensorShape({256}), TensorShape({256})}, y_id, 256,
      [&](const ynn_subgraph& subgraph) {
        ASSERT_THAT(subgraph, AllOf(HasValidNodeCount(4),
                                    HasValidValueIds(x0_id, x1_id, q_id, y_id),
                                    Not(HasValidValueId(a_id)),
                                    Not(HasValidValueId(s_id)),
                                    Not(HasValidValueId(m_id))));
        const ynn_node& lut_node = ProducerOf(y_id, subgraph);
        EXPECT_THAT(lut_node, IsLut(subgraph));
        uint32_t gather_index_id = lut_node.inputs[1];
        EXPECT_THAT(ProducerOf(gather_index_id, subgraph),
                    AllOf(IsCopy(), InputsAre(q_id)));
      });
}

TEST(fusion_lut, diamond_extends_past_intermediate_quantized_root) {
  // x(uint8) -> dequant -> f0 -> sigmoid -> f1 -> quant(int8) -> q
  //          -> dequant -> a -> sigmoid -> s -> mul(a, s) -> m -> quant -> y
  const quantization_params quantization = {
      .zero_point = 0,
      .scale = 1.0f / 64.0f,
  };

  uint32_t x_id = 0;
  uint32_t y_id = 1;
  uint32_t f0_id = YNN_INVALID_VALUE_ID;
  uint32_t f1_id = YNN_INVALID_VALUE_ID;
  uint32_t q_id = YNN_INVALID_VALUE_ID;
  uint32_t a_id = YNN_INVALID_VALUE_ID;
  uint32_t s_id = YNN_INVALID_VALUE_ID;
  uint32_t m_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder builder(/*external_value_count=*/2);
  builder.AddInput(ynn_type_uint8, 1, x_id)
      .AddOutput(ynn_type_uint8, 1, y_id)
      .AddTensor(ynn_type_fp32, 1, f0_id)
      .AddTensor(ynn_type_fp32, 1, f1_id)
      .AddTensor(ynn_type_int8, 1, q_id)
      .AddTensor(ynn_type_fp32, 1, a_id)
      .AddTensor(ynn_type_fp32, 1, s_id)
      .AddTensor(ynn_type_fp32, 1, m_id);

  builder.AddDequantize(x_id, quantization, ynn_type_fp32, f0_id)
      .AddUnary(ynn_unary_sigmoid, f0_id, f1_id)
      .AddQuantize(f1_id, ynn_type_int8, quantization, q_id)
      .AddDequantize(q_id, quantization, ynn_type_fp32, a_id)
      .AddUnary(ynn_unary_sigmoid, a_id, s_id)
      .AddBinary(ynn_binary_multiply, a_id, s_id, m_id)
      .AddQuantize(m_id, ynn_type_uint8, quantization, y_id);

  std::vector<uint8_t> input_data(256);
  std::iota(input_data.begin(), input_data.end(), 0);

  RunFuseCompare<uint8_t, uint8_t>(
      builder, {x_id}, {input_data}, {TensorShape({256})}, y_id, 256,
      [&](const ynn_subgraph& subgraph) {
        ASSERT_THAT(subgraph,
                    AllOf(HasValidNodeCount(1), HasValidValueIds(x_id, y_id)));
        EXPECT_THAT(
            ProducerOf(y_id, subgraph),
            AllOf(IsLut(subgraph), InputsAre(IsValidValueIn(subgraph), x_id)));
      });
}

}  // namespace ynn
