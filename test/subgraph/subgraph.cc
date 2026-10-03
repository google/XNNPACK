// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/subgraph.h"
#include "src/xnnpack/params.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "test/subgraph/runtime-tester.h"
#include "test/subgraph/subgraph-tester.h"

namespace xnnpack {

TEST(SUBGRAPH, hanging_nodes) {
  SubgraphTester tester(6);
  tester.AddDynamicTensorF32({1, 256, 256, 3}, 0)
      .AddStaticTensorF32({32, 3, 3, 3}, TensorType::kDense, 1)
      .AddStaticTensorF32({32}, TensorType::kDense, 2)
      .AddDynamicTensorF32({1, 128, 128, 32}, 3)
      .AddOutputTensorF32({32}, 4)
      .AddDynamicTensorF32({32}, 5)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{1, 1, 1, 1},
              Kernel{3, 3},
              Subsampling{2, 2},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/3,
              /*group_output_channels=*/32,
          },
          0, 1, 2, 3)
      .AddGlobalAveragePooling(3, 4)
      // Add hanging node
      .AddGlobalAveragePooling(3, 5)
      .Optimize();

  // The hanging node is no longer there.
  ASSERT_EQ(tester.NumNodes(), 2);
}

TEST(SUBGRAPH, multiple_outputs_with_hanging_nodes) {
  SubgraphTester tester(4);
  tester.AddDynamicTensorF32({96}, 0)
      .AddDynamicTensorF32({32}, 1)
      .AddDynamicTensorF32({32}, 2)
      .AddOutputTensorF32({32}, 3)
      // Add split3 with 1 consumed output and two unconsumed outputs.
      .AddEvenSplit(0, 0, {1, 2, 3})
      .Optimize();

  // The node is still there.
  ASSERT_EQ(tester.NumNodes(), 1);
  // And all four values also.
  ASSERT_EQ(tester.NumValues(), 4);
  // The first two outputs are optimized away.
  ASSERT_EQ(tester.Value(1)->type, xnn_value_type_invalid);
  ASSERT_EQ(tester.Value(2)->type, xnn_value_type_invalid);
  // The last output is consumed.
  ASSERT_EQ(tester.Value(3)->type, xnn_value_type_dense_tensor);
}

TEST(SUBGRAPH, even_split3_first_two_outputs_optimized_away) {
  RuntimeTester tester(5);
  constexpr size_t size = 9;
  float inputs[size] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  tester.AddStaticTensorF32({size}, TensorType::kDense, 0, 0, inputs)
      .AddDynamicTensorF32({3}, 1)
      .AddDynamicTensorF32({3}, 2)
      .AddOutputTensorF32({3}, 3)
      // Add split3 with 1 consumed output and two unconsumed outputs.
      .AddEvenSplit(0, 0, {1, 2, 3});
  // Regression test for a crash where we could not deal with a split where the
  // 0th output is not used (and optimized away).
  auto output = tester.RunWithFusion<float>();
  xnnpack::Buffer<float> expected = {6, 7, 8};
  ASSERT_EQ(expected, output);
}

TEST(SUBGRAPH, define_quantized_tensor_value_zero_point) {
  SubgraphTester tester(/*external_value_ids=*/0, /*flags=*/0);
  xnn_subgraph_t subgraph = tester.Subgraph();

  const size_t dims[2] = {2, 4};
  auto define = [&](xnn_datatype datatype, int32_t zero_point) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    return xnn_define_quantized_tensor_value(
        subgraph, datatype, zero_point, /*scale=*/1.0f, 2, dims,
        /*data=*/nullptr, XNN_INVALID_VALUE_ID, /*flags=*/0, &id);
  };
  EXPECT_EQ(define(xnn_datatype_qint2, 0), xnn_status_success);
  EXPECT_EQ(define(xnn_datatype_qint2, -1), xnn_status_unsupported_parameter);
  EXPECT_EQ(define(xnn_datatype_qint2, 2), xnn_status_invalid_parameter);
  EXPECT_EQ(define(xnn_datatype_qint32, 0), xnn_status_success);
  EXPECT_EQ(define(xnn_datatype_qint32, 1), xnn_status_unsupported_parameter);
}

TEST(SUBGRAPH, define_channelwise_quantized_tensor_value_zero_point) {
  SubgraphTester tester(/*external_value_ids=*/0, /*flags=*/0);
  xnn_subgraph_t subgraph = tester.Subgraph();

  const size_t dims[2] = {2, 4};
  const float scale[2] = {1.0f, 1.0f};
  auto define = [&](xnn_datatype datatype, int32_t zero_point) {
    uint32_t id = XNN_INVALID_VALUE_ID;
    return xnn_define_channelwise_quantized_tensor_value_v2(
        subgraph, datatype, zero_point, scale, 2, /*channel_dim=*/0, dims,
        /*data=*/nullptr, XNN_INVALID_VALUE_ID, /*flags=*/0, &id);
  };
  EXPECT_EQ(define(xnn_datatype_qcint2, 0), xnn_status_success);
  EXPECT_EQ(define(xnn_datatype_qcint2, 1), xnn_status_unsupported_parameter);
  EXPECT_EQ(define(xnn_datatype_qcint2, -3), xnn_status_invalid_parameter);
  EXPECT_EQ(define(xnn_datatype_qcint8, 0), xnn_status_success);
  EXPECT_EQ(define(xnn_datatype_qcint8, -5), xnn_status_unsupported_parameter);
  EXPECT_EQ(define(xnn_datatype_qcint8, 128), xnn_status_invalid_parameter);
  EXPECT_EQ(define(xnn_datatype_qcint32, 0), xnn_status_success);
  EXPECT_EQ(define(xnn_datatype_qcint32, 7), xnn_status_unsupported_parameter);
}

TEST(SUBGRAPH, define_tensor_value_wrong_definition) {
  SubgraphTester tester(/*external_value_ids=*/0, /*flags=*/0);
  xnn_subgraph_t subgraph = tester.Subgraph();

  const size_t dims[2] = {2, 4};
  const float channelwise_scale[2] = {1.0f, 1.0f};
  const uint16_t blockwise_scale[2] = {0x3F80, 0x3F80};  // bf16 1.0f
  uint32_t id = XNN_INVALID_VALUE_ID;

  // Quantized datatypes need a quantized definition.
  for (xnn_datatype datatype :
       {xnn_datatype_qint8, xnn_datatype_qcint8, xnn_datatype_qdint8}) {
    EXPECT_EQ(xnn_define_tensor_value(subgraph, datatype, 2, dims,
                                      /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                      /*flags=*/0, &id),
              xnn_status_invalid_parameter)
        << "datatype " << datatype;
  }

  // Channelwise and blockwise datatypes need their own definitions.
  for (xnn_datatype datatype :
       {xnn_datatype_qcint2, xnn_datatype_qcint4, xnn_datatype_qcint8,
        xnn_datatype_qbint4, xnn_datatype_fp32, xnn_datatype_qdint8}) {
    EXPECT_EQ(xnn_define_quantized_tensor_value(
                  subgraph, datatype, /*zero_point=*/0, /*scale=*/1.0f, 2, dims,
                  /*data=*/nullptr, XNN_INVALID_VALUE_ID, /*flags=*/0, &id),
              xnn_status_invalid_parameter)
        << "datatype " << datatype;
  }
  // Per-tensor qcint32 values are accepted, e.g. for biases.
  EXPECT_EQ(xnn_define_quantized_tensor_value(
                subgraph, xnn_datatype_qcint32, /*zero_point=*/0,
                /*scale=*/1.0f, 2, dims, /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &id),
            xnn_status_success);

  for (xnn_datatype datatype :
       {xnn_datatype_qint8, xnn_datatype_qbint4, xnn_datatype_fp32}) {
    EXPECT_EQ(xnn_define_channelwise_quantized_tensor_value_v2(
                  subgraph, datatype, /*zero_point=*/0, channelwise_scale, 2,
                  /*channel_dim=*/0, dims, /*data=*/nullptr,
                  XNN_INVALID_VALUE_ID, /*flags=*/0, &id),
              xnn_status_invalid_parameter)
        << "datatype " << datatype;
  }

  for (xnn_datatype datatype :
       {xnn_datatype_qint4, xnn_datatype_qcint4, xnn_datatype_fp32}) {
    EXPECT_EQ(xnn_define_blockwise_quantized_tensor_value_v2(
                  subgraph, datatype, /*zero_point=*/0, blockwise_scale, 2,
                  /*channel_dim=*/0, /*block_size=*/4, dims, /*data=*/nullptr,
                  XNN_INVALID_VALUE_ID, /*flags=*/0, xnn_datatype_bf16, &id),
              xnn_status_invalid_parameter)
        << "datatype " << datatype;
  }

  // qpint8 and qduint8 are internal; other datatypes aren't dynamically
  // quantized.
  for (xnn_datatype datatype : {xnn_datatype_qpint8, xnn_datatype_qduint8,
                                xnn_datatype_qint8, xnn_datatype_fp32}) {
    EXPECT_EQ(xnn_define_dynamically_quantized_tensor_value(
                  subgraph, datatype, 2, /*num_nonbatch_dims=*/1, dims,
                  XNN_INVALID_VALUE_ID, /*flags=*/0, &id),
              xnn_status_invalid_parameter)
        << "datatype " << datatype;
  }
}

TEST(SUBGRAPH, create_subgraph_invalid_external_value_ids) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  xnn_subgraph_t subgraph = nullptr;
  EXPECT_EQ(xnn_create_subgraph(XNN_INVALID_VALUE_ID, /*flags=*/0, &subgraph),
            xnn_status_invalid_parameter);
  EXPECT_EQ(subgraph, nullptr);
}

TEST(SUBGRAPH, reserve_values_overflow) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/1, /*flags=*/0,
                                &subgraph),
            xnn_status_success);
  EXPECT_EQ(xnn_subgraph_reserve_values(subgraph, SIZE_MAX),
            xnn_status_out_of_memory);
  EXPECT_EQ(xnn_subgraph_reserve_values(
                subgraph, static_cast<size_t>(XNN_INVALID_VALUE_ID)),
            xnn_status_out_of_memory);
  ASSERT_EQ(xnn_delete_subgraph(subgraph), xnn_status_success);
}

TEST(SUBGRAPH, reserve_nodes_overflow) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/1, /*flags=*/0,
                                &subgraph),
            xnn_status_success);
  EXPECT_EQ(xnn_subgraph_reserve_nodes(subgraph, SIZE_MAX),
            xnn_status_out_of_memory);
  EXPECT_EQ(xnn_subgraph_reserve_nodes(
                subgraph, static_cast<size_t>(XNN_INVALID_NODE_ID)),
            xnn_status_out_of_memory);
  ASSERT_EQ(xnn_delete_subgraph(subgraph), xnn_status_success);
}

TEST(SUBGRAPH, static_scalar_sub_byte_value) {
  SubgraphTester tester(/*external_value_ids=*/2, /*flags=*/0);
  xnn_subgraph_t subgraph = tester.Subgraph();

  const size_t dims[2] = {1, 1};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 2, dims,
                                    /*data=*/nullptr, /*external_id=*/0,
                                    XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);

  // A 1x1 qcint4 filter is a static scalar, which the subgraph optimizer reads
  // when looking for constant values.
  const float filter_scale[1] = {1.0f};
  const uint8_t filter_data[16] = {0x09};
  uint32_t filter_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_define_channelwise_quantized_tensor_value_v2(
          subgraph, xnn_datatype_qcint4, /*zero_point=*/8, filter_scale, 2,
          /*channel_dim=*/0, dims, filter_data, XNN_INVALID_VALUE_ID,
          /*flags=*/0, &filter_id),
      xnn_status_success);

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 2, dims,
                                    /*data=*/nullptr, /*external_id=*/1,
                                    XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  ASSERT_EQ(xnn_define_fully_connected(
                subgraph, -std::numeric_limits<float>::infinity(),
                std::numeric_limits<float>::infinity(), input_id, filter_id,
                XNN_INVALID_VALUE_ID, output_id, /*flags=*/0),
            xnn_status_success);

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, /*weights_cache=*/nullptr,
                            /*workspace=*/nullptr, /*threadpool=*/nullptr,
                            /*flags=*/0, &runtime);
  if (status != xnn_status_unsupported_hardware) {
    EXPECT_EQ(status, xnn_status_success);
  }
  if (runtime != nullptr) {
    ASSERT_EQ(xnn_delete_runtime(runtime), xnn_status_success);
  }
}

TEST(SUBGRAPH, blockwise_quantized_tensor_scale_validation) {
  SubgraphTester tester(/*external_value_ids=*/0, /*flags=*/0);
  xnn_subgraph_t subgraph = tester.Subgraph();
  const size_t dims[2] = {2, 64};
  uint32_t id = XNN_INVALID_VALUE_ID;

  // FP16: 0.0, min subnormal (2^-24), max subnormal, 1.0.
  const uint16_t valid_fp16_scales[4] = {0x0000, 0x0001, 0x03FF, 0x3C00};
  EXPECT_EQ(xnn_define_blockwise_quantized_tensor_value_v2(
                subgraph, xnn_datatype_qbint4, /*zero_point=*/8,
                valid_fp16_scales, 2, /*channel_dim=*/0, /*block_size=*/32,
                dims, /*data=*/nullptr, XNN_INVALID_VALUE_ID, /*flags=*/0,
                xnn_datatype_fp16, &id),
            xnn_status_success);

  // BF16: 0.0 and normal positive values are allowed.
  const uint16_t valid_bf16_scales[4] = {0x0000, 0x0080, 0x3F80, 0x4000};
  EXPECT_EQ(xnn_define_blockwise_quantized_tensor_value_v2(
                subgraph, xnn_datatype_qbint4, /*zero_point=*/8,
                valid_bf16_scales, 2, /*channel_dim=*/0, /*block_size=*/32,
                dims, /*data=*/nullptr, XNN_INVALID_VALUE_ID, /*flags=*/0,
                xnn_datatype_bf16, &id),
            xnn_status_success);

  // FP16: negative (-1.0), +Inf, NaN must still be rejected.
  for (uint16_t bad_fp16 :
       {uint16_t{0xBC00}, uint16_t{0x7C00}, uint16_t{0x7E00}}) {
    const uint16_t scales[4] = {0x3C00, bad_fp16, 0x3C00, 0x3C00};
    EXPECT_EQ(xnn_define_blockwise_quantized_tensor_value_v2(
                  subgraph, xnn_datatype_qbint4, /*zero_point=*/8, scales, 2,
                  /*channel_dim=*/0, /*block_size=*/32, dims, /*data=*/nullptr,
                  XNN_INVALID_VALUE_ID, /*flags=*/0, xnn_datatype_fp16, &id),
              xnn_status_invalid_parameter);
  }

  // BF16: subnormals, negative (-1.0), +Inf, NaN must still be rejected.
  for (uint16_t bad_bf16 :
       {uint16_t{0x0001}, uint16_t{0x007F}, uint16_t{0xBF80}, uint16_t{0x7F80},
        uint16_t{0x7FC0}}) {
    const uint16_t scales[4] = {0x3F80, bad_bf16, 0x3F80, 0x3F80};
    EXPECT_EQ(xnn_define_blockwise_quantized_tensor_value_v2(
                  subgraph, xnn_datatype_qbint4, /*zero_point=*/8, scales, 2,
                  /*channel_dim=*/0, /*block_size=*/32, dims, /*data=*/nullptr,
                  XNN_INVALID_VALUE_ID, /*flags=*/0, xnn_datatype_bf16, &id),
              xnn_status_invalid_parameter);
  }
}

TEST(SUBGRAPH, clean_up_rejects_self_loop_cycle) {
  const size_t dims[1] = {4};
  {
    SubgraphTester tester(/*external_value_ids=*/2, /*flags=*/0);
    xnn_subgraph_t subgraph = tester.Subgraph();

    uint32_t input_id = XNN_INVALID_VALUE_ID;
    uint32_t output_id = XNN_INVALID_VALUE_ID;
    uint32_t cycle_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, /*external_id=*/0,
                                      XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, /*external_id=*/1,
                                      XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                                      &output_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                      /*flags=*/0, &cycle_id),
              xnn_status_success);

    // Self-loop node first, followed by a schedulable node so topological sort
    // moves the schedulable node and sets `changes = true`.
    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                               cycle_id, cycle_id, /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                               input_id, output_id, /*flags=*/0),
              xnn_status_success);

    EXPECT_EQ(xnn_subgraph_clean_up(subgraph), xnn_status_invalid_state);
  }

  {
    SubgraphTester tester(/*external_value_ids=*/2, /*flags=*/0);
    xnn_subgraph_t subgraph = tester.Subgraph();

    uint32_t input_id = XNN_INVALID_VALUE_ID;
    uint32_t output_id = XNN_INVALID_VALUE_ID;
    uint32_t cycle_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, /*external_id=*/0,
                                      XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, /*external_id=*/1,
                                      XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                                      &output_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                      /*flags=*/0, &cycle_id),
              xnn_status_success);

    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                               cycle_id, cycle_id, /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                               input_id, output_id, /*flags=*/0),
              xnn_status_success);

    xnn_runtime_t runtime = nullptr;
    EXPECT_EQ(
        xnn_create_runtime_v4(subgraph, /*weights_cache=*/nullptr,
                              /*workspace=*/nullptr, /*threadpool=*/nullptr,
                              /*flags=*/0, &runtime),
        xnn_status_invalid_state);
    EXPECT_EQ(runtime, nullptr);
  }
}

TEST(SUBGRAPH, clean_up_rejects_two_node_cycle) {
  SubgraphTester tester(/*external_value_ids=*/2, /*flags=*/0);
  xnn_subgraph_t subgraph = tester.Subgraph();
  const size_t dims[1] = {4};

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  uint32_t cycle_a_id = XNN_INVALID_VALUE_ID;
  uint32_t cycle_b_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                    /*data=*/nullptr, /*external_id=*/0,
                                    XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                    /*data=*/nullptr, /*external_id=*/1,
                                    XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                    /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                    /*flags=*/0, &cycle_a_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                    /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                    /*flags=*/0, &cycle_b_id),
            xnn_status_success);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                             cycle_a_id, cycle_b_id, /*flags=*/0),
            xnn_status_success);
  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                             cycle_b_id, cycle_a_id, /*flags=*/0),
            xnn_status_success);
  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                             input_id, output_id, /*flags=*/0),
            xnn_status_success);

  EXPECT_EQ(xnn_subgraph_optimize(subgraph, /*flags=*/0),
            xnn_status_invalid_state);
}

TEST(SUBGRAPH, clean_up_all_nodes_dead_and_invalid_node_before_valid_node) {
  const size_t dims[1] = {4};
  {
    SubgraphTester tester(/*external_value_ids=*/1, /*flags=*/0);
    xnn_subgraph_t subgraph = tester.Subgraph();
    uint32_t input_id = XNN_INVALID_VALUE_ID;
    uint32_t dead_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, /*external_id=*/0,
                                      XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                      /*flags=*/0, &dead_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                               input_id, dead_id, /*flags=*/0),
              xnn_status_success);

    EXPECT_EQ(xnn_subgraph_clean_up(subgraph), xnn_status_success);
    EXPECT_EQ(subgraph->num_nodes, 0);
  }

  {
    SubgraphTester tester(/*external_value_ids=*/2, /*flags=*/0);
    xnn_subgraph_t subgraph = tester.Subgraph();
    uint32_t input_id = XNN_INVALID_VALUE_ID;
    uint32_t output_id = XNN_INVALID_VALUE_ID;
    uint32_t dead_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, /*external_id=*/0,
                                      XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, /*external_id=*/1,
                                      XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                                      &output_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                      /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                      /*flags=*/0, &dead_id),
              xnn_status_success);
    // Node 0 produces dead_id (removed by dead-code elimination), leaving
    // node 0 invalid and dead_id invalid (producer=0), while node 1 bubbles
    // down to index 0.
    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                               input_id, dead_id, /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                               input_id, output_id, /*flags=*/0),
              xnn_status_success);

    EXPECT_EQ(xnn_subgraph_clean_up(subgraph), xnn_status_success);
    EXPECT_EQ(subgraph->num_nodes, 1);
    EXPECT_EQ(subgraph->values[output_id].producer, 0);
  }
}

TEST(SUBGRAPH, lut_fusion_fallback_long_chain) {
  for (enum xnn_datatype intermediate_dt :
       {xnn_datatype_bf16, xnn_datatype_fp16}) {
    SubgraphTester tester(/*external_value_ids=*/2, /*flags=*/0);
    xnn_subgraph_t subgraph = tester.Subgraph();

    constexpr size_t kNumElements = 4;
    const size_t dims[1] = {kNumElements};
    uint32_t input_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_define_quantized_tensor_value(
                  subgraph, xnn_datatype_qint8, /*zero_point=*/0,
                  /*scale=*/1.0f, 1, dims, /*data=*/nullptr, /*external_id=*/0,
                  XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
              xnn_status_success);

    uint32_t output_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(xnn_define_quantized_tensor_value(
                  subgraph, xnn_datatype_qint8, /*zero_point=*/0,
                  /*scale=*/1.0f, 1, dims, /*data=*/nullptr, /*external_id=*/1,
                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
              xnn_status_success);

    // Build a 10-node chain (XNN_MAX_UNARY_FUSION_NODES) that triggers
    // FP16/BF16-to-FP32 fallback during nested LUT runtime creation and verify
    // it still fuses into a single LUT node.
    constexpr size_t kNumIntermediateOps = 8;
    std::array<uint32_t, kNumIntermediateOps + 1> intermediate_ids{};
    for (uint32_t& id : intermediate_ids) {
      id = XNN_INVALID_VALUE_ID;
      ASSERT_EQ(xnn_define_tensor_value(
                    subgraph, intermediate_dt, 1, dims, /*data=*/nullptr,
                    XNN_INVALID_VALUE_ID, /*flags=*/0, &id),
                xnn_status_success);
    }

    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                               input_id, intermediate_ids[0], /*flags=*/0),
              xnn_status_success);
    const enum xnn_unary_operator op =
        intermediate_dt == xnn_datatype_bf16 ? xnn_unary_abs : xnn_unary_sign;
    for (size_t i = 0; i < kNumIntermediateOps; ++i) {
      ASSERT_EQ(xnn_define_unary(subgraph, op, /*params=*/nullptr,
                                 intermediate_ids[i], intermediate_ids[i + 1],
                                 /*flags=*/0),
                xnn_status_success);
    }
    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                               intermediate_ids.back(), output_id, /*flags=*/0),
              xnn_status_success);

    xnn_runtime_t runtime = nullptr;
    ASSERT_EQ(xnn_create_runtime_v4(subgraph, /*weights_cache=*/nullptr,
                                    /*workspace=*/nullptr,
                                    /*threadpool=*/nullptr, /*flags=*/0,
                                    &runtime),
              xnn_status_success);
    ASSERT_NE(runtime, nullptr);

    size_t active_nodes = 0;
    for (uint32_t i = 0; i < subgraph->num_nodes; ++i) {
      if (subgraph->nodes[i].type != xnn_node_type_invalid) {
        ++active_nodes;
      }
    }
    EXPECT_EQ(active_nodes, 1);

    std::array<int8_t, kNumElements + XNN_EXTRA_BYTES> input = {-5, 0, 7, -120};
    std::array<int8_t, kNumElements + XNN_EXTRA_BYTES> output = {};
    const std::array<xnn_external_value, 2> externals = {{
        {input_id, input.data()},
        {output_id, output.data()},
    }};
    ASSERT_EQ(xnn_reshape_runtime(runtime), xnn_status_success);
    ASSERT_EQ(xnn_setup_runtime(runtime, externals.size(), externals.data()),
              xnn_status_success);
    ASSERT_EQ(xnn_invoke_runtime(runtime), xnn_status_success);

    const std::array<int8_t, kNumElements> expected =
        intermediate_dt == xnn_datatype_bf16
            ? std::array<int8_t, kNumElements>{5, 0, 7, 120}
            : std::array<int8_t, kNumElements>{-1, 0, 1, -1};
    for (size_t i = 0; i < kNumElements; ++i) {
      EXPECT_EQ(output[i], expected[i]) << "at index " << i;
    }

    ASSERT_EQ(xnn_delete_runtime(runtime), xnn_status_success);
  }
}

namespace {

class FailingValueTableReallocGuard {
 public:
  FailingValueTableReallocGuard() : saved_allocator_(xnn_params.allocator) {
    xnn_params.allocator.context = this;
    xnn_params.allocator.reallocate = FailingReallocate;
  }
  ~FailingValueTableReallocGuard() { xnn_params.allocator = saved_allocator_; }

  FailingValueTableReallocGuard(const FailingValueTableReallocGuard&) = delete;
  FailingValueTableReallocGuard& operator=(
      const FailingValueTableReallocGuard&) = delete;

 private:
  static void* FailingReallocate(void* context, void* pointer, size_t size) {
    auto* self = static_cast<FailingValueTableReallocGuard*>(context);
    if (self->fail_active_ && size % sizeof(struct xnn_value) == 0 &&
        size != sizeof(struct xnn_value)) {
      self->fail_active_ = false;
      return nullptr;
    }
    return self->saved_allocator_.reallocate(
        self->saved_allocator_.context, pointer, size);
  }

  const struct xnn_allocator saved_allocator_;
  bool fail_active_ = true;
};

struct DuplicateOutputGraph {
  xnn_subgraph_t subgraph = nullptr;
  uint32_t input_id = 0;
  uint32_t a_id = 0;
  uint32_t b_id = 0;
  uint32_t output_id = 0;
  uint32_t persistent_id = 0;
};

DuplicateOutputGraph CreateDuplicateOutputGraph() {
  DuplicateOutputGraph graph;
  if (xnn_create_subgraph(5, 0, &graph.subgraph) != xnn_status_success) {
    graph.subgraph = nullptr;
    return graph;
  }
  const size_t dims[1] = {8};
  const size_t scalar[1] = {1};
  if (xnn_define_tensor_value(
          graph.subgraph, xnn_datatype_fp32, 1, dims, nullptr, 0,
          XNN_VALUE_FLAG_EXTERNAL_INPUT, &graph.input_id) !=
          xnn_status_success ||
      xnn_define_tensor_value(
          graph.subgraph, xnn_datatype_fp32, 1, scalar, nullptr, 1,
          XNN_VALUE_FLAG_EXTERNAL_INPUT, &graph.a_id) !=
          xnn_status_success ||
      xnn_define_tensor_value(
          graph.subgraph, xnn_datatype_fp32, 1, scalar, nullptr, 2,
          XNN_VALUE_FLAG_EXTERNAL_INPUT, &graph.b_id) !=
          xnn_status_success ||
      xnn_define_tensor_value(
          graph.subgraph, xnn_datatype_fp32, 1, dims, nullptr, 3,
          XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &graph.output_id) !=
          xnn_status_success ||
      xnn_define_tensor_value(
          graph.subgraph, xnn_datatype_fp32, 1, dims, nullptr, 4,
          XNN_VALUE_FLAG_EXTERNAL_INPUT | XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
          &graph.persistent_id) != xnn_status_success) {
    xnn_delete_subgraph(graph.subgraph);
    graph.subgraph = nullptr;
    return graph;
  }
  if (xnn_define_binary(graph.subgraph, xnn_binary_multiply, nullptr,
                        graph.persistent_id, graph.a_id, graph.output_id,
                        0) != xnn_status_success) {
    xnn_delete_subgraph(graph.subgraph);
    graph.subgraph = nullptr;
    return graph;
  }
  if (xnn_define_binary(graph.subgraph, xnn_binary_multiply, nullptr,
                        graph.persistent_id, graph.b_id, graph.output_id,
                        0) != xnn_status_success) {
    xnn_delete_subgraph(graph.subgraph);
    graph.subgraph = nullptr;
    return graph;
  }
  if (xnn_define_binary(graph.subgraph, xnn_binary_add, nullptr,
                        graph.output_id, graph.input_id,
                        graph.persistent_id, 0) != xnn_status_success) {
    xnn_delete_subgraph(graph.subgraph);
    graph.subgraph = nullptr;
    return graph;
  }
  return graph;
}

}  // namespace

TEST(SUBGRAPH, ssa_rewrite_allocation_failure_does_not_crash) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  DuplicateOutputGraph graph = CreateDuplicateOutputGraph();
  ASSERT_NE(graph.subgraph, nullptr);

  float input_data[8] = {0.0f};
  float a_data[1] = {2.0f};
  float b_data[1] = {3.0f};
  float output_data[8] = {0.0f};
  float persistent_data[8] = {1.0f};
  struct xnn_external_value values[5] = {
      {graph.input_id, input_data},
      {graph.a_id, a_data},
      {graph.b_id, b_data},
      {graph.output_id, output_data},
      {graph.persistent_id, persistent_data},
  };

  xnn_runtime_t runtime = nullptr;
  xnn_status status;
  {
    FailingValueTableReallocGuard guard;
    status = xnn_create_runtime_v4(
        graph.subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  }

  if (status == xnn_status_success) {
    ASSERT_NE(runtime, nullptr);
    EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_success);
    EXPECT_EQ(xnn_setup_runtime(runtime, 5, values), xnn_status_success);
    EXPECT_EQ(xnn_invoke_runtime(runtime), xnn_status_success);
    xnn_delete_runtime(runtime);
  }
  xnn_delete_subgraph(graph.subgraph);
}

}  // namespace xnnpack
