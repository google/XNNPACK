// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/subgraph/rewrites/cvt_to_fp32.h"
#include "src/xnnpack/allocation-type.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/subgraph.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/mock-allocator.h"
#include "test/subgraph/runtime-flags.h"
#include "test/subgraph/runtime-tester.h"
#include "test/subgraph/subgraph-tester.h"

namespace xnnpack {

using ::testing::_;
using ::testing::AnyNumber;
using ::testing::Return;

TEST(SUBGRAPH_FP16, fully_connected_f16_weights_and_biases) {
  SubgraphTester tester(4);
  //  external input[0]     static f16[1 + 2]
  //                  \     /
  //                   \   /
  //             [fully_connected]
  //                    |
  //                external
  //                output[3]
  std::vector<xnn_float16> weights(3 * 4);
  std::vector<xnn_float16> biases(4);
  tester.AddInputTensorF32({1, 2, 2, 3}, 0)
      .AddStaticTensorF16({3, 4}, 1, weights.data())
      .AddStaticTensorF16({4}, 2, biases.data())
      .AddOutputTensorF32({1, 2, 2, 4}, 3)
      .AddFullyConnected(0, 1, 2, 3, 0)
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created:
  //
  //   external input[0]
  //        |
  //    [convert]*
  //        |
  //    input[4]     static f16[1 + 2]
  //           \     /
  //            \   /
  //      [fully_connected]
  //              |
  //         fp16 value[5]*
  //              |
  //          [convert]*
  //              |
  //           external
  //           output[3]

  // We should have 2 convert nodes, one for external input, 1 for external
  // output, so 3 in total, including the fully-connected in the original graph.
  ASSERT_EQ(tester.NumNodes(), 3);

  const xnn_node* input_convert_node = tester.Node(0);
  ASSERT_EQ(input_convert_node->type, xnn_node_type_convert);
  ASSERT_EQ(tester.Value(4)->datatype, xnn_datatype_fp16);
  const xnn_node* output_convert_node = tester.Node(2);
  ASSERT_EQ(output_convert_node->type, xnn_node_type_convert);
  ASSERT_EQ(tester.Value(5)->datatype, xnn_datatype_fp16);

  // Check that the weights and biases are still `f16`.
  ASSERT_EQ(tester.Value(1)->datatype, xnn_datatype_fp16);
  ASSERT_EQ(tester.Value(2)->datatype, xnn_datatype_fp16);

  // Check that Fully-Connected node refers to the FP16 value before conversion.
  const xnn_node* fully_connected_node = tester.Node(1);
  ASSERT_EQ(fully_connected_node->type, xnn_node_type_fully_connected);
  ASSERT_EQ(fully_connected_node->inputs[0], 4);
  ASSERT_EQ(fully_connected_node->inputs[1], 1);
  ASSERT_EQ(fully_connected_node->inputs[2], 2);

  // Check that the output type is `fp32`.
  ASSERT_EQ(tester.Value(3)->datatype, xnn_datatype_fp32);
}

TEST(SUBGRAPH_FP16, fully_connected_f16_weights_f32_biases) {
  SubgraphTester tester(4);
  //  external input[0]     static f16[1] + f32[2]
  //                  \     /
  //                   \   /
  //             [fully_connected]
  //                    |
  //                external
  //                output[3]
  std::vector<xnn_float16> weights(3 * 4);
  std::vector<float> biases(4);
  tester.AddInputTensorF32({1, 2, 2, 3}, 0)
      .AddStaticTensorF16({3, 4}, 1, weights.data())
      .AddStaticTensorF32({4}, 2, biases.data())
      .AddOutputTensorF32({1, 2, 2, 4}, 3)
      .AddFullyConnected(0, 1, 2, 3, 0)
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created:
  //
  //   external input[0]
  //        |
  //    [convert]*
  //        |
  //    input[4]     static f16[1] + f16[2] (converted)
  //           \     /
  //            \   /
  //      [fully_connected]
  //              |
  //         fp16 value[5]*
  //              |
  //          [convert]*
  //              |
  //           external
  //           output[3]

  // We should have 2 convert nodes, two for external inputs, 1 for external
  // output, so 3 in total, including the fully-connected in the original graph.
  ASSERT_EQ(tester.NumNodes(), 3);

  const xnn_node* input_convert_node = tester.Node(0);
  ASSERT_EQ(input_convert_node->type, xnn_node_type_convert);
  ASSERT_EQ(tester.Value(4)->datatype, xnn_datatype_fp16);
  const xnn_node* output_convert_node = tester.Node(2);
  ASSERT_EQ(output_convert_node->type, xnn_node_type_convert);
  ASSERT_EQ(tester.Value(5)->datatype, xnn_datatype_fp16);

  // Check that the weights and biases are now both `f16`, as the bias was
  // converted statically.
  ASSERT_EQ(tester.Value(1)->datatype, xnn_datatype_fp16);
  ASSERT_EQ(tester.Value(2)->datatype, xnn_datatype_fp16);

  // Check that Fully-Connected node refers to the FP16 value before conversion.
  const xnn_node* fully_connected_node = tester.Node(1);
  ASSERT_EQ(fully_connected_node->type, xnn_node_type_fully_connected);
  ASSERT_EQ(fully_connected_node->inputs[0], 4);
  ASSERT_EQ(fully_connected_node->inputs[1], 1);
  ASSERT_EQ(fully_connected_node->inputs[2], 2);

  // Check that the output type is `fp32`.
  ASSERT_EQ(tester.Value(3)->datatype, xnn_datatype_fp32);
}

TEST(SUBGRAPH_FP16, fully_connected_f16_weights_no_biases) {
  SubgraphTester tester(4);
  //  external input[0]     static f16[12]
  //                  \     /
  //                   \   /
  //             [fully_connected]
  //                    |
  //                external
  //                output[2]
  std::vector<xnn_float16> weights(3 * 4);
  tester.AddInputTensorF32({1, 2, 2, 3}, 0)
      .AddStaticTensorF16({3, 4}, 1, weights.data())
      .AddOutputTensorF32({1, 2, 2, 4}, 2)
      .AddFullyConnected(0, 1, XNN_INVALID_VALUE_ID, 2, 0)
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created:
  //
  //   external input[0]
  //        |
  //    [convert]*
  //        |
  //    input[3]     static f16[1]
  //           \     /
  //            \   /
  //      [fully_connected]
  //              |
  //         fp16 value[4]*
  //              |
  //          [convert]*
  //              |
  //           external
  //           output[2]

  // We should have 2 convert nodes, one for external input, 1 for external
  // output, so 5 in total, including the fully-connected in the original graph.
  ASSERT_EQ(tester.NumNodes(), 3);

  const xnn_node* input_convert_node = tester.Node(0);
  ASSERT_EQ(input_convert_node->type, xnn_node_type_convert);
  ASSERT_EQ(tester.Value(4)->datatype, xnn_datatype_fp16);
  const xnn_node* output_convert_node = tester.Node(2);
  ASSERT_EQ(output_convert_node->type, xnn_node_type_convert);
  ASSERT_EQ(tester.Value(5)->datatype, xnn_datatype_fp16);

  // Check that Fully-Connected node refers to the FP16 value before conversion.
  const xnn_node* fully_connected_node = tester.Node(1);
  ASSERT_EQ(fully_connected_node->type, xnn_node_type_fully_connected);
  ASSERT_EQ(fully_connected_node->inputs[0], 4);
  ASSERT_EQ(fully_connected_node->inputs[1], 1);

  // Check that the output type is `fp32`.
  ASSERT_EQ(tester.Value(2)->datatype, xnn_datatype_fp32);
}

TEST(SUBGRAPH_FP16, value_both_external_output_and_input) {
  SubgraphTester tester(4);
  std::vector<size_t> pre_paddings = {0, 1, 0, 0};
  std::vector<size_t> post_paddings = {0, 1, 0, 0};
  // external input[0]
  //      /
  // [constant pad]
  //     /
  //  external     dynamic[1]
  //  output[2]     /
  //           \   /
  //           [add]
  //             |
  //         external
  //         output[3]
  tester.AddInputTensorF32({1, 2, 2, 3}, 0)
      .AddDynamicTensorF32({1, 1, 1, 3}, 1)
      .AddOutputTensorF32({1, 4, 2, 3}, 2)
      .AddOutputTensorF32({1, 4, 2, 3}, 3)
      .AddConstantPad(pre_paddings, post_paddings, 0.0f, 0, 2)
      .AddAddition(2, 1, 3)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created:
  //
  //   external input[0]
  //        |
  //    [convert]*
  //        |
  //     input[4]*
  //       /
  // [constant pad]
  //     /
  //   fp16 value[5]*
  //    |       \
  //  [convert]* \
  //    |         \
  //  external     \    dynamic[1] converted in-place
  //  output[2]     \     /
  //                 \   /
  //                 [add]
  //                   |
  //                fp16 value[6]*
  //                   |
  //                [convert]*
  //                   |
  //               external
  //               output[3]

  // We should have 3 convert nodes, one for external input, 2 for external
  // outputs, so 5 in total, including the pad and add in the original graph.
  ASSERT_EQ(tester.NumNodes(), 5);

  const xnn_node* output_convert_node = tester.Node(4);
  ASSERT_EQ(output_convert_node->type, xnn_node_type_convert);

  // Check that Addition node refers to the FP16 value before conversion.
  const xnn_node* addition_node = tester.Node(3);
  ASSERT_EQ(addition_node->type, xnn_node_type_binary_elementwise);
  ASSERT_EQ(addition_node->binary_operator, xnn_binary_add);
  ASSERT_EQ(addition_node->inputs[0], 5);
  ASSERT_EQ(addition_node->inputs[1], 1);
  ASSERT_EQ(tester.Value(5)->datatype, xnn_datatype_fp16);
  ASSERT_EQ(tester.Value(1)->datatype, xnn_datatype_fp16);

  ASSERT_EQ(tester.Node(2)->type, xnn_node_type_convert);
  ASSERT_EQ(tester.Node(1)->type, xnn_node_type_static_constant_pad);
  ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
}

TEST(SUBGRAPH_FP16, with_static_value) {
  SubgraphTester tester(3);
  float static_tensor_data[3 + XNN_EXTRA_BYTES / sizeof(float)] = {1.0f, 2.0f,
                                                                   3.0f};
  // external input[0]   static[1]
  //               \     /
  //                \   /
  //                [add]
  //                  |
  //               external
  //               output[2]
  tester
      .AddInputTensorF32({1, 2, 2, 3}, 0)
      // Tensor #1 is both static and external
      .AddStaticTensorF32({1, 1, 1, 3}, TensorType::kDense, 1,
                          /*flags=*/XNN_VALUE_FLAG_EXTERNAL_INPUT,
                          static_tensor_data)
      .AddOutputTensorF32({1, 4, 2, 3}, 2)
      .AddAddition(0, 1, 2)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static tensor data has
  // been converted into a new buffer.
  //
  // external input[0]
  //        |
  //    [convert]*
  //        |
  //     input[3]*   static[1]* (converted into new buffer)
  //        \       /
  //         \     /
  //          [add]
  //            |
  //       fp16 value[4]*
  //            |
  //        [convert]*
  //            |
  //         external
  //         output[2]

  // We should have 3 nodes, the original add node, plus one convert node for
  // each of the external input and output.
  ASSERT_EQ(tester.NumNodes(), 3);

  // The static value should be converted to FP16
  const xnn_value* static_value = tester.Value(1);
  ASSERT_EQ(static_value->datatype, xnn_datatype_fp16);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[0], 1.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[1], 2.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[2], 3.0f);

  // Check that the output of convert is allocated in workspace.
  const xnn_value* convert_out = tester.Value(3);
  ASSERT_EQ(convert_out->allocation_type, xnn_allocation_type_workspace);
  // Check that external input remains external (bug in runtime changed its
  // allocation type. const xnn_value* input = tester.Value(0);
  // ASSERT_EQ(input->allocation_type, xnn_allocation_type_external);
}

TEST(SUBGRAPH_FP16, external_inputs_allocation_type_remains_external) {
  // external input[0]   static[1]
  //               \     /
  //                \   /
  //                [add]
  //                  |
  //               external
  //               output[2]
  RuntimeTester tester(3);
  tester.AddInputTensorF32({1, 2, 2, 3}, 0)
      .AddInputTensorF32({1, 2, 2, 3}, 1)
      .AddOutputTensorF32({1, 2, 2, 3}, 2)
      .AddAddition(0, 1, 2)
      .Optimize()
      .RewriteForFp16();

  xnn_runtime_t runtime = tester.Runtime();
  xnn_status status = xnn_create_runtime_v3(tester.Subgraph(), nullptr, nullptr,
                                            xnn_test_runtime_flags(), &runtime);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }

  // Check that both external inputs remain external inputs after rewriting
  // for FP16.
  ASSERT_EQ(tester.Value(0)->allocation_type, xnn_allocation_type_external);
  ASSERT_EQ(tester.Value(1)->allocation_type, xnn_allocation_type_external);
}

TEST(SUBGRAPH_FP16, static_buffer_allocation_failure) {
  SubgraphTester tester(3);
  tester.AddInputTensorF32({1, 2, 2, 3}, 0)
      .AddStaticTensorF32({1, 1, 1, 3}, TensorType::kDense, 1,
                          /*flags=*/XNN_VALUE_FLAG_EXTERNAL_INPUT)
      .AddOutputTensorF32({1, 4, 2, 3}, 2)
      .AddAddition(0, 1, 2)
      .Optimize();

  MockAllocator mock_allocator;
  std::unique_ptr<MockAllocator, decltype(&RestoreDefaultAllocator)>
      auto_mock_allocator(&mock_allocator, &RestoreDefaultAllocator);
  SetUpMockAllocator(&mock_allocator);

  // Make the allocation of the static fp16 tensor buffer
  // (of size 22 = 3 * 16bits + XNN_EXTRA_BYTES) fail.
  EXPECT_CALL(mock_allocator, allocate(_, _)).Times(AnyNumber());
  EXPECT_CALL(mock_allocator, allocate(_, 22)).WillOnce(Return(nullptr));

  tester.RewriteForFp16WithFailure();
}

TEST(SUBGRAPH_FP16, fallback_static_alloc_fail_does_not_double_free) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/1, /*flags=*/0,
                                &subgraph),
            xnn_status_success);

  MockAllocator mock_allocator;
  std::unique_ptr<MockAllocator, decltype(&RestoreDefaultAllocator)>
      auto_mock_allocator(&mock_allocator, &RestoreDefaultAllocator);
  SetUpMockAllocator(&mock_allocator);

  uint16_t static_data[4] = {0};
  const std::vector<size_t> dims = {1};
  uint32_t weight_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                static_data, XNN_INVALID_VALUE_ID, /*flags=*/0, &weight_id),
            xnn_status_success);

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  xnn_hardware_config mock_config{};
  xnn_set_hardware_config(&mock_config);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                             weight_id, output_id, /*flags=*/0),
            xnn_status_success);

  void* owned_buffer =
      xnn_default_allocator.allocate(xnn_default_allocator.context,
                                     sizeof(static_data));
  ASSERT_NE(owned_buffer, nullptr);
  subgraph->values[weight_id].data = owned_buffer;
  subgraph->values[weight_id].flags |= XNN_VALUE_FLAG_NEEDS_CLEANUP;

  // Simulate a shape that fits in size_t when multiplied by sizeof(float),
  // but overflows when XNN_EXTRA_BYTES is added by xnn_safe_add.
  subgraph->values[weight_id].shape.dim[0] = SIZE_MAX / sizeof(float);

  EXPECT_CALL(mock_allocator, allocate(_, _)).Times(AnyNumber());

  std::map<void*, size_t> dealloc_counts;
  EXPECT_CALL(mock_allocator, deallocate(_, _))
      .WillRepeatedly([&](void* context, void* ptr) {
        if (ptr != nullptr) {
          dealloc_counts[ptr]++;
        }
        xnn_default_allocator.deallocate(context, ptr);
      });

  EXPECT_EQ(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                    /*optimization_flags=*/0),
            xnn_status_out_of_memory);

  EXPECT_EQ(xnn_delete_subgraph(subgraph), xnn_status_success);
  EXPECT_EQ(dealloc_counts[owned_buffer], 1);

  xnn_reset_hardware_config();
}

TEST(SUBGRAPH_FP16, fallback_static_alloc_succeeds_and_owns_buffer) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/1, /*flags=*/0,
                                &subgraph),
            xnn_status_success);

  MockAllocator mock_allocator;
  std::unique_ptr<MockAllocator, decltype(&RestoreDefaultAllocator)>
      auto_mock_allocator(&mock_allocator, &RestoreDefaultAllocator);
  SetUpMockAllocator(&mock_allocator);

  uint16_t static_data[3 + XNN_EXTRA_BYTES / sizeof(uint16_t)] = {0};
  const std::vector<size_t> dims = {3};
  uint32_t weight_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                static_data, XNN_INVALID_VALUE_ID, /*flags=*/0, &weight_id),
            xnn_status_success);

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  xnn_hardware_config mock_config{};
  xnn_set_hardware_config(&mock_config);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs, /*params=*/nullptr,
                             weight_id, output_id, /*flags=*/0),
            xnn_status_success);

  void* owned_buffer =
      xnn_default_allocator.allocate(xnn_default_allocator.context,
                                     sizeof(static_data));
  ASSERT_NE(owned_buffer, nullptr);
  subgraph->values[weight_id].data = owned_buffer;
  subgraph->values[weight_id].flags |= XNN_VALUE_FLAG_NEEDS_CLEANUP;

  EXPECT_CALL(mock_allocator, allocate(_, _)).Times(AnyNumber());

  std::map<void*, size_t> success_dealloc_counts;
  EXPECT_CALL(mock_allocator, deallocate(_, _))
      .WillRepeatedly([&](void* context, void* ptr) {
        if (ptr != nullptr) {
          success_dealloc_counts[ptr]++;
        }
        xnn_default_allocator.deallocate(context, ptr);
      });

  EXPECT_EQ(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                    /*optimization_flags=*/0),
            xnn_status_success);

  EXPECT_EQ(xnn_delete_subgraph(subgraph), xnn_status_success);
  EXPECT_EQ(success_dealloc_counts[owned_buffer], 1);

  xnn_reset_hardware_config();
}

TEST(SUBGRAPH_FP16, convolution_weights_used_by_another_node) {
  SubgraphTester tester(7);

  float static_filter_data[6 + XNN_EXTRA_BYTES / sizeof(float)] = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
  };
  // external input[0]   bias [2]   static filter [1]      external input [6]
  //
  //               \     /        /          \            /
  //                \   /        /            \          /
  //                [convolution]          [subtract]
  //                  |                         |
  //                convolution out [3]        subtract out [5]
  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t convolution_out_id = 3;
  const uint32_t out_id2 = 5;
  const uint32_t subtract_input_id = 6;
  tester.AddInputTensorF32({1, 5, 5, 3}, input_id)
      .AddStaticTensorF32({2, 1, 1, 3}, TensorType::kDense, filter_id,
                          /*flags=*/0, static_filter_data)
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({1, 5, 5, 2}, convolution_out_id)
      .AddInputTensorF32({1, 4, 2, 3}, subtract_input_id)
      .AddOutputTensorF32({2, 1, 1, 3}, out_id2)
      .AddConvolution2D(ConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3},
                                          Subsampling{1, 1}, Dilation{1, 1},
                                          /*groups=*/1,
                                          /*group_input_channels=*/3,
                                          /*group_output_channels*/ 2},
                        input_id, filter_id, bias_id, convolution_out_id)
      .AddSubtract(filter_id, subtract_input_id, out_id2)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static filter data has
  // been converted into a new buffer.
  //
  // external input[0]    bias [2]  filter [1]*        external input [6]
  //              \        /        /       \           /
  //        [convert]*    /        /         \      [convert]*
  //               \     /        /           \       /
  //                \   /        /             \     /
  //                [convolution]           [subtract]
  //                  |                          |
  //                [convert]*              [convert]*
  //                  |                          |
  //                convolution out [3]     subtract out [5]

  // We should have 6 nodes, the original convolution and subtraction node, a
  // convert for the two external inputs, and a convert for the two external
  // outputs.
  ASSERT_EQ(tester.NumNodes(), 6);

  // The static value should be converted to FP16
  const xnn_value* static_value = tester.Value(filter_id);
  ASSERT_EQ(static_value->datatype, xnn_datatype_fp16);
  ASSERT_EQ(static_value->fp32_data, static_filter_data);
  // Weights are converted to fp16.
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[0], 1.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[1], 2.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[2], 3.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[3], 4.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[4], 5.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[5], 6.0f);
  // But original fp32 weights kept around.
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[0], 1.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[1], 2.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[2], 3.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[3], 4.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[4], 5.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[5], 6.0f);
}

TEST(SUBGRAPH_FP16, convolution_bias_used_by_another_node) {
  SubgraphTester tester(7);

  float static_bias_data[2 + XNN_EXTRA_BYTES / sizeof(float)] = {
      1.0f,
      2.0f,
  };
  // external input[0]   bias [2]   static filter [1]      external input [6]
  //
  //               \     /        /          \            /
  //                \   /        /            \          /
  //                [convolution]          [subtract]
  //                  |                         |
  //                convolution out [3]        subtract out [5]
  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t convolution_out_id = 3;
  const uint32_t out_id2 = 5;
  const uint32_t subtract_input_id = 6;
  tester.AddInputTensorF32({1, 5, 5, 3}, input_id)
      .AddStaticTensorF32({2, 1, 1, 3}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id, /*flags=*/0,
                          static_bias_data)
      .AddOutputTensorF32({1, 5, 5, 2}, convolution_out_id)
      .AddInputTensorF32({2}, subtract_input_id)
      .AddOutputTensorF32({2}, out_id2)
      .AddConvolution2D(ConvolutionParams{Padding{0, 0, 0, 0}, Kernel{3, 3},
                                          Subsampling{1, 1}, Dilation{1, 1},
                                          /*groups=*/1,
                                          /*group_input_channels=*/3,
                                          /*group_output_channels*/ 2},
                        input_id, filter_id, bias_id, convolution_out_id)
      .AddSubtract(bias_id, subtract_input_id, out_id2)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static bias data has
  // been converted into a new buffer.
  //
  // external input[0]    bias [2]  filter [1]*        external input [6]
  //              \        /        /       \           /
  //        [convert]*    /        /         \      [convert]*
  //               \     /        /           \       /
  //                \   /        /             \     /
  //                [convolution]           [subtract]
  //                  |                          |
  //                [convert]*              [convert]*
  //                  |                          |
  //                convolution out [3]     subtract out [5]

  // We should have 6 nodes, the original convolution and subtraction node, a
  // convert for the two external inputs, and a convert for the two external
  // outputs.
  ASSERT_EQ(tester.NumNodes(), 6);

  // The static value should be converted to FP16
  const xnn_value* static_value = tester.Value(bias_id);
  ASSERT_EQ(static_value->datatype, xnn_datatype_fp16);
  ASSERT_EQ(static_value->fp32_data, static_bias_data);
  // Weights are converted to fp16.
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[0], 1.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[1], 2.0f);
  // But original fp32 weights kept around.
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[0], 1.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[1], 2.0f);
}

TEST(SUBGRAPH_FP16, fully_connected_qd8_f16_qc8w) {
  SubgraphTester tester(5);
  SubgraphTester reference_tester(5);

  int8_t static_filter_data[6 + XNN_EXTRA_BYTES / sizeof(int8_t)] = {
      1, 2, 3, -3, -2, -1,
  };
  float bias[2 + XNN_EXTRA_BYTES / sizeof(float)] = {1, 2};
  float kernel_scale[2 + XNN_EXTRA_BYTES / sizeof(float)] = {0.5f, 1.5f};
  // external input[0]   bias [2]   static filter [1]
  //        |              /        /
  //  [convert f32->qd8]  /        /
  //               \     /        /
  //                \   /        /
  //                [fully connected]
  //                  |
  //                fully connected out [3]
  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t converted_input_id = 3;
  const uint32_t fully_connected_out_id = 4;
  tester.AddInputTensorF32({5, 3}, input_id)
      .AddDynamicallyQuantizedTensor({5, 3}, converted_input_id, /*flags=*/0)
      .AddStaticTensorQS8({2, 3}, /*channel_dim=*/0, TensorType::kDense,
                          &kernel_scale[0], filter_id, /*flags=*/0,
                          static_filter_data)
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id, /*flags=*/0,
                          &bias[0])
      .AddOutputTensorF32({5, 2}, fully_connected_out_id)
      .AddConvert(input_id, converted_input_id)
      .AddFullyConnected(converted_input_id, filter_id, bias_id,
                         fully_connected_out_id)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created:
  //
  // external input[0]    bias [2]  filter [1]*
  //           |                |     /
  //        [convert f32->f16]  |    /
  //              |             |   /
  //        [convert f16->qd8]* |  /
  //               \            | /
  //                \           |/
  //                [fully connected]
  //                  |
  //                [convert f16->f32]*
  //                  |
  //                fully connected out [3]

  reference_tester.AddInputTensorF32({5, 3}, input_id)
      .AddDynamicallyQuantizedTensor({5, 3}, converted_input_id, /*flags=*/0)
      .AddStaticTensorQS8({2, 3}, /*channel_dim=*/0, TensorType::kDense,
                          &kernel_scale[0], filter_id, /*flags=*/0,
                          static_filter_data)
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id, /*flags=*/0,
                          &bias[0])
      .AddOutputTensorF32({5, 2}, fully_connected_out_id)
      .AddConvert(input_id, converted_input_id)
      .AddFullyConnected(converted_input_id, filter_id, bias_id,
                         fully_connected_out_id);

  // We should have 4 nodes, the original fully connected and conversion
  // nodes, a convert for the external input, and a convert for the external
  // output.
  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-1.f, 1.f),
                          std::ref(rng));
  xnnpack::Buffer<float> input(15, xnnpack::XnnExtraBytes);
  std::generate(input.begin(), input.end(), std::ref(f32rng));
  xnnpack::Buffer<float> reference_output(10), output(10);

  switch (tester.NumNodes()) {
    case 3:
      // LHS packing was inlined.
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_convert);
      ASSERT_TRUE(tester.Node(1)->flags & XNN_FLAG_INLINE_LHS_PACKING);
      break;
    case 4:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      break;
    default:
      GTEST_FAIL() << "Expected either 3 (inlined LHS packing) or 4 (no "
                      "inlined LHS packing) nodes, but got "
                   << tester.NumNodes() << ".";
  }

  xnn_runtime_t fp16_runtime_ptr = nullptr;
  xnn_status status =
      xnn_create_runtime_v2(tester.Subgraph(), /*threadpool*/ nullptr,
                            xnn_test_runtime_flags(), &fp16_runtime_ptr);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_fp16_runtime(
      fp16_runtime_ptr, xnn_delete_runtime);
  ASSERT_EQ(xnn_status_success, status);
  xnn_runtime_t fp32_runtime_ptr = nullptr;
  status =
      xnn_create_runtime_v2(reference_tester.Subgraph(), /*threadpool*/ nullptr,
                            xnn_test_runtime_flags(), &fp32_runtime_ptr);
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_fp32_runtime(
      fp32_runtime_ptr, xnn_delete_runtime);

  std::array<xnn_external_value, 2> external_values = {
      xnn_external_value{input_id, input.data()},
      xnn_external_value{fully_connected_out_id, output.data()}};
  ASSERT_EQ(xnn_status_success,
            xnn_setup_runtime(fp16_runtime_ptr, 2, external_values.data()));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(fp16_runtime_ptr));

  std::array<xnn_external_value, 2> reference_external_values = {
      xnn_external_value{input_id, input.data()},
      xnn_external_value{fully_connected_out_id, reference_output.data()}};
  ASSERT_EQ(
      xnn_status_success,
      xnn_setup_runtime(fp32_runtime_ptr, 2, reference_external_values.data()));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(fp32_runtime_ptr));

  for (int i = 0; i < output.size(); ++i) {
    const float tolerance =
        std::max(std::abs(reference_output[i]) * 1.5e-1, 1.5e-1);
    ASSERT_NEAR(output[i], reference_output[i], tolerance);
  }
}

TEST(SUBGRAPH_FP16, fully_connected_weights_used_by_another_node) {
  SubgraphTester tester(7);

  float static_filter_data[6 + XNN_EXTRA_BYTES / sizeof(float)] = {
      1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
  };
  // external input[0]   bias [2]   static filter [1]      external input [6]
  //
  //               \     /        /          \            /
  //                \   /        /            \          /
  //                [fully connected]          [subtract]
  //                  |                         |
  //                fully connected out [3]        subtract out [5]
  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t fully_connected_out_id = 3;
  const uint32_t out_id2 = 5;
  const uint32_t subtract_input_id = 6;
  tester.AddInputTensorF32({5, 3}, input_id)
      .AddStaticTensorF32({2, 3}, TensorType::kDense, filter_id, /*flags=*/0,
                          static_filter_data)
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({5, 2}, fully_connected_out_id)
      .AddInputTensorF32({2, 3}, subtract_input_id)
      .AddOutputTensorF32({2, 3}, out_id2)
      .AddFullyConnected(input_id, filter_id, bias_id, fully_connected_out_id)
      .AddSubtract(filter_id, subtract_input_id, out_id2)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static filter data has
  // been converted into a new buffer.
  //
  // external input[0]    bias [2]  filter [1]*        external input [6]
  //              \        /        /       \           /
  //        [convert]*    /        /         \      [convert]*
  //               \     /        /           \       /
  //                \   /        /             \     /
  //                [fully connected]           [subtract]
  //                  |                          |
  //                [convert]*              [convert]*
  //                  |                          |
  //                fully connected out [3]     subtract out [5]

  // We should have 6 nodes, the original fully connected and subtraction
  // node, a convert for the two external inputs, and a convert for the two
  // external outputs.
  switch (tester.NumNodes()) {
    case 6:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(4)->type, xnn_node_type_binary_elementwise);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      break;
    case 7:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_pack_lh);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(4)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(5)->type, xnn_node_type_binary_elementwise);
      ASSERT_EQ(tester.Node(6)->type, xnn_node_type_convert);
      break;
    default:
      GTEST_FAIL() << "Expected either 6 or 7 nodes, but got "
                   << tester.NumNodes() << ".";
  }

  // The static value should be converted to FP16
  const xnn_value* static_value = tester.Value(filter_id);
  ASSERT_EQ(static_value->datatype, xnn_datatype_fp16);
  ASSERT_EQ(static_value->fp32_data, static_filter_data);
  // Weights are converted to fp16.
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[0], 1.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[1], 2.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[2], 3.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[3], 4.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[4], 5.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[5], 6.0f);
  // But original fp32 weights kept around.
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[0], 1.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[1], 2.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[2], 3.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[3], 4.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[4], 5.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[5], 6.0f);
}

TEST(SUBGRAPH_FP16, fully_connected_bias_used_by_another_node) {
  SubgraphTester tester(7);

  float static_bias_data[2 + XNN_EXTRA_BYTES / sizeof(float)] = {
      1.0f,
      2.0f,
  };
  // external input[0]   bias [2]   static filter [1]      external input [6]
  //
  //               \     /        /          \            /
  //                \   /        /            \          /
  //                [fully connected]          [subtract]
  //                  |                         |
  //                fully connected out [3]        subtract out [5]
  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t fully_connected_out_id = 3;
  const uint32_t out_id2 = 5;
  const uint32_t subtract_input_id = 6;
  tester.AddInputTensorF32({5, 3}, input_id)
      .AddStaticTensorF32({2, 3}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id, /*flags=*/0,
                          static_bias_data)
      .AddOutputTensorF32({5, 2}, fully_connected_out_id)
      .AddInputTensorF32({2}, subtract_input_id)
      .AddOutputTensorF32({2}, out_id2)
      .AddFullyConnected(input_id, filter_id, bias_id, fully_connected_out_id)
      .AddSubtract(bias_id, subtract_input_id, out_id2)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static bias data has
  // been converted into a new buffer.
  //
  // external input[0]    bias [2]  filter [1]*        external input [6]
  //              \        /        /       \           /
  //        [convert]*    /        /         \      [convert]*
  //               \     /        /           \       /
  //                \   /        /             \     /
  //                [fully connected]           [subtract]
  //                  |                          |
  //                [convert]*              [convert]*
  //                  |                          |
  //                fully connected out [3]     subtract out [5]

  // We should have 6 nodes, the original fully connected and subtraction
  // node, a convert for the two external inputs, and a convert for the two
  // external outputs.
  switch (tester.NumNodes()) {
    case 6:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(4)->type, xnn_node_type_binary_elementwise);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      break;
    case 7:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_pack_lh);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_fully_connected);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(4)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(5)->type, xnn_node_type_binary_elementwise);
      ASSERT_EQ(tester.Node(6)->type, xnn_node_type_convert);
      break;
    default:
      GTEST_FAIL() << "Expected either 6 or 7 nodes, but got "
                   << tester.NumNodes() << ".";
  }

  // The static value should be converted to FP16
  const xnn_value* static_value = tester.Value(bias_id);
  ASSERT_EQ(static_value->datatype, xnn_datatype_fp16);
  ASSERT_EQ(static_value->fp32_data, static_bias_data);
  // Weights are converted to fp16.
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[0], 1.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[1], 2.0f);
  // But original fp32 weights kept around.
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[0], 1.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[1], 2.0f);
}

TEST(SUBGRAPH_FP16, prelu_slope_used_by_another_node) {
  SubgraphTester tester(5);

  float static_slope_data[2 + XNN_EXTRA_BYTES / sizeof(float)] = {
      1.0f,
      2.0f,
  };
  // external input[0]   static slope [1]      external input [4]
  //
  //               \     /        \            /
  //                \   /          \          /
  //                [prelu]        [subtract]
  //                  |                    |
  //                prelu out [2]    subtract out [3]
  const uint32_t input_id = 0;
  const uint32_t slope_id = 1;
  const uint32_t prelu_out_id = 2;
  const uint32_t out_id2 = 3;
  const uint32_t subtract_input_id = 4;
  tester.AddInputTensorF32({5, 3, 3, 2}, input_id)
      .AddStaticTensorF32({2}, TensorType::kDense, slope_id, /*flags=*/0,
                          static_slope_data)
      .AddOutputTensorF32({5, 3, 3, 2}, prelu_out_id)
      .AddInputTensorF32({2}, subtract_input_id)
      .AddOutputTensorF32({2}, out_id2)
      .AddPrelu(input_id, slope_id, prelu_out_id)
      .AddSubtract(slope_id, subtract_input_id, out_id2)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static bias data has
  // been converted into a new buffer.
  //
  // external input[0]    static slope [1]*        external input [4]
  //              \        /        \           /
  //        [convert]*    /          \      [convert]*
  //               \     /            \       /
  //                \   /              \     /
  //                [prelu]      [subtract]
  //                  |                      |
  //                [convert]*         [convert]*
  //                  |                      |
  //                prelu out [2]    subtract out [3]

  // We should have 6 nodes, the original prelu and subtraction node, a
  // convert for the two external inputs, and a convert for the two external
  // outputs.
  ASSERT_EQ(tester.NumNodes(), 6);

  // The static value should be converted to FP16
  const xnn_value* static_value = tester.Value(slope_id);
  ASSERT_EQ(static_value->datatype, xnn_datatype_fp16);
  ASSERT_EQ(static_value->fp32_data, static_slope_data);
  // Weights are converted to fp16.
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[0], 1.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[1], 2.0f);
  // But original fp32 weights kept around.
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[0], 1.0f);
  ASSERT_EQ(static_cast<const float*>(static_value->fp32_data)[1], 2.0f);
}

TEST(SUBGRAPH_FP16_DYNAMIC_FULLY_CONNECTED,
     dynamic_weights_no_bias_weights_converted_to_fp16) {
  SubgraphTester tester(5);

  // external input[0]   external input [1]
  //              \       /
  //               \   [constant pad]
  //                \   /
  //                [fully connected]
  //                  |
  //                fully connected out [2]
  const uint32_t input_id = 0;
  const uint32_t input2_id = 1;
  const uint32_t weights_id = 3;
  const uint32_t fully_connected_out_id = 2;
  std::vector<size_t> pre_paddings = {1, 0, 0, 0};
  std::vector<size_t> post_paddings = {0, 0, 0, 0};
  tester.AddInputTensorF32({1, 5, 5, 3}, input_id)
      .AddInputTensorF32({1, 1, 1, 3}, input2_id)
      .AddOutputTensorF32({1, 5, 5, 2}, fully_connected_out_id)
      .AddDynamicTensorF32({2, 1, 1, 3}, weights_id)
      .AddConstantPad(pre_paddings, post_paddings, 0.0f, input2_id, weights_id)
      .AddFullyConnected(input_id, weights_id,
                         /*bias_id=*/XNN_INVALID_VALUE_ID,
                         fully_connected_out_id)
      .Optimize()
      .RewriteForFp16();

  const xnn_value* weights_value = tester.Value(weights_id);
  ASSERT_EQ(weights_value->datatype, xnn_datatype_fp16);
}

TEST(SUBGRAPH_FP16_DYNAMIC_FULLY_CONNECTED,
     dynamic_weights_static_bias_weights_converted_to_fp16) {
  SubgraphTester tester(5);

  // external input[0]   external input [1]
  //              \       /            static bias [4]
  //               \   [constant pad]   /
  //                \   /              /
  //                [fully connected]
  //                  |
  //                fully connected out [2]
  const uint32_t input_id = 0;
  const uint32_t input2_id = 1;
  const uint32_t weights_id = 3;
  const uint32_t bias_id = 4;
  const uint32_t fully_connected_out_id = 2;
  std::vector<size_t> pre_paddings = {1, 0, 0, 0};
  std::vector<size_t> post_paddings = {0, 0, 0, 0};
  tester.AddInputTensorF32({1, 5, 5, 3}, input_id)
      .AddInputTensorF32({1, 1, 1, 3}, input2_id)
      .AddOutputTensorF32({1, 5, 5, 2}, fully_connected_out_id)
      .AddDynamicTensorF32({2, 1, 1, 3}, weights_id)
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id)
      .AddConstantPad(pre_paddings, post_paddings, 0.0f, input2_id, weights_id)
      .AddFullyConnected(input_id, weights_id, bias_id, fully_connected_out_id)
      .Optimize()
      .RewriteForFp16();

  const xnn_value* weights_value = tester.Value(weights_id);
  ASSERT_EQ(weights_value->datatype, xnn_datatype_fp16);
}

TEST(SUBGRAPH_FP16_DYNAMIC_FULLY_CONNECTED,
     static_weights_dynamic_bias_bias_converted_to_fp16) {
  SubgraphTester tester(5);

  // external input[0] static weights [4] external input [1]
  //              \         |              /
  //               \        |        [constant pad]
  //                \       |           /
  //                [fully connected]
  //                  |
  //                fully connected out [2]
  const uint32_t input_id = 0;
  const uint32_t input2_id = 1;
  const uint32_t weights_id = 3;
  const uint32_t bias_id = 4;
  const uint32_t fully_connected_out_id = 2;
  std::vector<size_t> pre_paddings = {1};
  std::vector<size_t> post_paddings = {0};
  tester.AddInputTensorF32({1, 5, 5, 3}, input_id)
      .AddInputTensorF32({1}, input2_id)
      .AddOutputTensorF32({1, 5, 5, 2}, fully_connected_out_id)
      .AddStaticTensorF32({2, 1, 1, 3}, TensorType::kDense, weights_id)
      .AddDynamicTensorF32({2}, bias_id)
      .AddConstantPad(pre_paddings, post_paddings, 0.0f, input2_id, bias_id)
      .AddFullyConnected(input_id, weights_id, bias_id, fully_connected_out_id)
      .Optimize()
      .RewriteForFp16();

  const xnn_value* bias_value = tester.Value(bias_id);
  ASSERT_EQ(bias_value->datatype, xnn_datatype_fp16);
}

TEST(SUBGRAPH_FP16_DYNAMIC_FULLY_CONNECTED,
     dynamic_weights_dynamic_bias_weights_and_bias_converted_to_fp16) {
  SubgraphTester tester(6);

  // external input[0]   external input [1]  external input [2]
  //              \       /                  /
  //               \   [constant pad] [constant pad]
  //                \   /                /
  //                [fully connected]
  //                  |
  //                fully connected out [5]
  const uint32_t input_id = 0;
  const uint32_t input2_id = 1;
  const uint32_t input3_id = 2;
  const uint32_t weights_id = 3;
  const uint32_t bias_id = 4;
  const uint32_t fully_connected_out_id = 5;

  std::vector<size_t> weights_pre_paddings = {1, 0, 0, 0};
  std::vector<size_t> weights_post_paddings = {0, 0, 0, 0};
  std::vector<size_t> bias_pre_paddings = {1};
  std::vector<size_t> bias_post_paddings = {0};

  tester.AddInputTensorF32({1, 5, 5, 3}, input_id)
      .AddInputTensorF32({1, 1, 1, 3}, input2_id)
      .AddInputTensorF32({1}, input3_id)
      .AddOutputTensorF32({1, 5, 5, 2}, fully_connected_out_id)
      .AddDynamicTensorF32({2, 1, 1, 3}, weights_id)
      .AddDynamicTensorF32({2}, bias_id)
      .AddConstantPad(weights_pre_paddings, weights_post_paddings, 0.0f,
                      input2_id, weights_id)
      .AddConstantPad(bias_pre_paddings, bias_post_paddings, 0.0f, input3_id,
                      bias_id)
      .AddFullyConnected(input_id, weights_id, bias_id, fully_connected_out_id)
      .Optimize()
      .RewriteForFp16();

  const xnn_value* weights_value = tester.Value(weights_id);
  ASSERT_EQ(weights_value->datatype, xnn_datatype_fp16);
  const xnn_value* bias_value = tester.Value(bias_id);
  ASSERT_EQ(bias_value->datatype, xnn_datatype_fp16);
}

TEST(SUBGRAPH_FP16_BATCH_MATRIX_MULTIPLY, with_static_value) {
  SubgraphTester tester(3);
  float static_tensor_data[3 + XNN_EXTRA_BYTES / sizeof(float)] = {1.0f, 2.0f,
                                                                   3.0f};
  // external input[0]   static[1]
  //               \     /
  //                \   /
  //         [batch matrix multiply]
  //                  |
  //               external
  //               output[2]
  tester
      .AddInputTensorF32({1, 2, 2, 3}, 0)
      // Tensor #1 is both static and external
      .AddStaticTensorF32({1, 1, 1, 3}, TensorType::kDense, 1,
                          /*flags=*/XNN_VALUE_FLAG_EXTERNAL_INPUT,
                          static_tensor_data)
      .AddOutputTensorF32({1, 2, 2, 3}, 2)
      .AddBatchMatrixMultiply(0, 1, 2, 0)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static tensor data has
  // been converted into a new buffer.
  //
  // external input[0]
  //        |
  //    [convert]*
  //        |
  //     input[3]*   static[1]* (converted into new buffer)
  //        \       /
  //         \     /
  //   [batch matrix multiply]
  //            |
  //       fp16 value[4]*
  //            |
  //        [convert]*
  //            |
  //         external
  //         output[2]

  // We should have 3 nodes, the original BMM node, plus one convert node for
  // each of the external input and output.
  switch (tester.NumNodes()) {
    case 3:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_batch_matrix_multiply);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_convert);
      break;
    case 4:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_pack_lh);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_batch_matrix_multiply);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      break;
    default:
      GTEST_FAIL() << "Expected either 3 or 4 nodes, but got "
                   << tester.NumNodes() << ".";
  }

  // The static value should be converted to FP16
  const xnn_value* static_value = tester.Value(1);
  ASSERT_EQ(static_value->datatype, xnn_datatype_fp16);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[0], 1.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[1], 2.0f);
  ASSERT_EQ(static_cast<const xnn_float16*>(static_value->data)[2], 3.0f);

  // Check that the output of convert is allocated in workspace.
  const xnn_value* convert_out = tester.Value(3);
  ASSERT_EQ(convert_out->allocation_type, xnn_allocation_type_workspace);
}

TEST(SUBGRAPH_FP16_BATCH_MATRIX_MULTIPLY, with_non_static_value) {
  SubgraphTester tester(3);

  // external input[0]   input[1]
  //               \     /
  //                \   /
  //         [batch matrix multiply]
  //                  |
  //               external
  //               output[2]
  tester.AddInputTensorF32({1, 2, 2, 3}, 0)
      .AddInputTensorF32({1, 1, 1, 3}, 1)
      .AddOutputTensorF32({1, 2, 2, 3}, 2)
      .AddBatchMatrixMultiply(0, 1, 2, 0)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static tensor data has
  // been converted into a new buffer.
  //
  // external input[0]     external input[1]
  //        |                     |
  //    [convert]*            [convert]*
  //        |                     |
  //     input[3]*             input[4]*
  //        \                    /
  //         \                  /
  //       [batch matrix multiply]
  //               |
  //           fp16 value[4]*
  //               |
  //           [convert]*
  //               |
  //             external
  //             output[2]

  // We should have 4 nodes, the original BMM node, plus one convert node for
  // each of the external inputs and output.
  switch (tester.NumNodes()) {
    case 4:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_batch_matrix_multiply);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_convert);
      break;
    case 5:
      ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(1)->type, xnn_node_type_pack_lh);
      ASSERT_EQ(tester.Node(2)->type, xnn_node_type_convert);
      ASSERT_EQ(tester.Node(3)->type, xnn_node_type_batch_matrix_multiply);
      ASSERT_EQ(tester.Node(4)->type, xnn_node_type_convert);
      break;
    default:
      GTEST_FAIL() << "Expected either 4 or 5 nodes, but got "
                   << tester.NumNodes() << ".";
  }

  // Check that the output of convert is allocated in workspace.
  const xnn_value* convert_out = tester.Value(3);
  ASSERT_EQ(convert_out->allocation_type, xnn_allocation_type_workspace);
}

TEST(SUBGRAPH_FP16_DUPLICATE_INPUTS, converted_only_once) {
  SubgraphTester tester(2);

  // external input[0]   input[0]
  //               \     /
  //                \   /
  //                [add]
  //                  |
  //               external
  //               output[1]
  tester.AddInputTensorF32({1, 2, 2, 3}, 0)
      .AddOutputTensorF32({1, 2, 2, 3}, 1)
      .AddBinary(xnn_binary_add, nullptr, 0, 0, 1)
      .Optimize()
      .RewriteForFp16();

  // After rewriting for FP16, the graph should look like this, with *
  // indicating new operators and values created: The static tensor data has
  // been converted into a new buffer.
  //
  // external input[0]
  //        |
  //    [convert]*
  //        |
  //     input[2]*.    input[2]*
  //        \.            /
  //         \           /
  //             [add]
  //               |
  //           fp16 value[3]*
  //               |
  //           [convert]*
  //               |
  //             external
  //             output[1]

  // We should have 3 nodes, the original Add node, plus one convert node for
  // each of the external input and output.
  ASSERT_EQ(tester.NumNodes(), 3);
  ASSERT_EQ(tester.Node(0)->type, xnn_node_type_convert);
  ASSERT_EQ(tester.Node(1)->type, xnn_node_type_binary_elementwise);
  ASSERT_EQ(tester.Node(2)->type, xnn_node_type_convert);

  // Check that the inputs to the Add node are the same value.
  ASSERT_EQ(tester.Node(1)->inputs[0], tester.Node(1)->inputs[1]);

  // Check that the output of convert is allocated in workspace.
  const xnn_value* convert_out = tester.Value(3);
  ASSERT_EQ(convert_out->allocation_type, xnn_allocation_type_workspace);
}

#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
// This test targets the failure where pf16 packed-LHS iGEMM kernels were
// accidentally invoked through the non-packed iGEMM call path. The packed-LHS
// kernels have a different function signature, so the runtime ended up passing
// mismatched arguments (e.g. params pointer where a stride was expected),
// causing a crash. In this test we build a Conv2D that forces the pf16 iGEMM path with
// inline LHS packing enabled
TEST(SUBGRAPH_FP16_CONVOLUTION, inline_lhs_packing_pf16) {

  const auto* hw = xnn_init_hardware_config();
  if (!hw || (hw->arch_flags & (xnn_arch_arm_sme | xnn_arch_arm_sme2)) == 0) {
    GTEST_SKIP() << "PF16/SME(2) path not available on this target";
  }

  // Construct an NHWC Conv that triggers iGEMM path
  // Shapes: N=1, H=W=8 => output_size=64; Cin=32, Cout=64.
  SubgraphTester tester(/*external_value_ids=*/ 4);
  SubgraphTester reference_tester(/*external_value_ids=*/ 4);

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;
  const uint32_t runtime_flags = xnn_test_runtime_flags() & ~XNN_FLAG_NO_INLINED_LHS_PACKING;

  // Build FP32 graph (then rewrite to FP16 in tester).
  tester.AddInputTensorF32({1, 8, 8, 32}, input_id)
        .AddStaticTensorF32({64, 3, 3, 32}, TensorType::kDense, filter_id)
        .AddStaticTensorF32({64}, TensorType::kDense, bias_id)
        .AddOutputTensorF32({1, 8, 8, 64}, output_id)
        .AddConvolution2D(
            ConvolutionParams{
                Padding{1, 1, 1, 1},
                Kernel{3, 3},
                Subsampling{1, 1},
                Dilation{1, 1},
                /*groups=*/1,
                /*group_input_channels=*/32,
                /*group_output_channels=*/64,
                /*output_min=*/-INFINITY,
                /*output_max=*/INFINITY},
                input_id, filter_id, bias_id, output_id, 0)
        .RewriteForFp16()
        .Optimize(runtime_flags);

  // Reference FP32 graph for output comparison.
  reference_tester
      .AddInputTensorF32({1, 8, 8, 32}, input_id)
      .AddStaticTensorF32({64, 3, 3, 32}, TensorType::kDense, filter_id)
      .AddStaticTensorF32({64}, TensorType::kDense, bias_id)
      .AddOutputTensorF32({1, 8, 8, 64}, output_id)
      .AddConvolution2D(
          ConvolutionParams{
              Padding{1, 1, 1, 1},
              Kernel{3, 3},
              Subsampling{1, 1},
              Dilation{1, 1},
              /*groups=*/1,
              /*group_input_channels=*/32,
              /*group_output_channels=*/64,
              /*output_min=*/-INFINITY,
              /*output_max=*/INFINITY},
          input_id, filter_id, bias_id, output_id, 0)
      .Optimize(runtime_flags);

  // Sanity-check whether inline LHS packing got requested
  bool saw_inline = false;
  for (uint32_t i = 0; i < tester.NumNodes(); i++) {
    const xnn_node* n = tester.Node(i);
    if (n->type == xnn_node_type_convolution_2d &&
        (n->flags & XNN_FLAG_INLINE_LHS_PACKING)) {
      saw_inline = true;
      break;
    }
  }

  EXPECT_TRUE(saw_inline)
      << "Inlined LHS packing was not selected; "
         "check PF16 config and runtime flags";

  // Create runtimes.
  xnn_runtime_t fp16_runtime_ptr = nullptr;

  xnn_status status =
      xnn_create_runtime_v2(tester.Subgraph(), /*threadpool=*/nullptr,
                            runtime_flags, &fp16_runtime_ptr);
  if (status == xnn_status_unsupported_hardware) {
    // If SME(2)/PF16 isn’t available, skip.
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_fp16_runtime(
      fp16_runtime_ptr, xnn_delete_runtime);

  xnn_runtime_t fp32_runtime_ptr = nullptr;
  status = xnn_create_runtime_v2(reference_tester.Subgraph(), /*threadpool=*/nullptr,
                                 runtime_flags, &fp32_runtime_ptr);
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_fp32_runtime(
      fp32_runtime_ptr, xnn_delete_runtime);

  // Random FP32 input. The FP16 subgraph will insert convert nodes for external I/O.
  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-1.f, 1.f), std::ref(rng));
  xnnpack::Buffer<float> input(1 * 8 * 8 * 32, xnnpack::XnnExtraBytes);
  std::generate(input.begin(), input.end(), std::ref(f32rng));

  xnnpack::Buffer<float> out_fp16(1 * 8 * 8 * 64), out_fp32(1 * 8 * 8 * 64);

  std::array<xnn_external_value, 2> ext_fp16 = {
      xnn_external_value{input_id, input.data()},
      xnn_external_value{output_id, out_fp16.data()}};
  ASSERT_EQ(xnn_status_success, xnn_setup_runtime(fp16_runtime_ptr, 2, ext_fp16.data()));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(fp16_runtime_ptr));

  std::array<xnn_external_value, 2> ext_fp32 = {
      xnn_external_value{input_id, input.data()},
      xnn_external_value{output_id, out_fp32.data()}};
  ASSERT_EQ(xnn_status_success, xnn_setup_runtime(fp32_runtime_ptr, 2, ext_fp32.data()));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(fp32_runtime_ptr));

  // Compare with a reasonable tolerance. This is primarily to ensure the path runs without crash.
  for (size_t i = 0; i < out_fp16.size(); ++i) {
    const float tol = std::max(std::abs(out_fp32[i]) * 5e-2f, 5e-2f);
    ASSERT_NEAR(out_fp16[i], out_fp32[i], tol);
  }
}
#endif

TEST(SUBGRAPH_FP16, static_value_pack_to_fp16) {
  SubgraphTester tester(3);

  const std::vector<size_t> shape = {2, 3, 4};
  const size_t element_count = 2 * 3 * 4;

  std::vector<float> static_data(element_count);
  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-10.f, 10.f),
                          std::ref(rng));
  std::generate(static_data.begin(), static_data.end(), std::ref(f32rng));

  const uint32_t input1_id = 0;
  const uint32_t input2_id = 1;
  const uint32_t output_id = 2;

  tester.AddInputTensor<xnn_float16>(shape, input1_id)
      .AddStaticTensorF32(shape, input2_id, static_data.data(),
                          XNN_VALUE_FLAG_PACK_TO_FP16)
      .AddOutputTensor<xnn_float16>(shape, output_id)
      .AddDivide(input1_id, input2_id, output_id)
      .Optimize();

  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  ASSERT_NE(hardware_config, nullptr);
  const bool f16_possible = xnn_is_f16_compatible_config(hardware_config);

  const xnn_value* val = tester.Value(input2_id);
  if (f16_possible) {
    ASSERT_EQ(val->datatype, xnn_datatype_fp16);
    ASSERT_NE(val->data, nullptr);
    ASSERT_NE(val->data, static_data.data());

    const xnn_float16* packed_data =
        reinterpret_cast<const xnn_float16*>(val->data);
    for (size_t i = 0; i < element_count; i++) {
      float unpacked_val = xnn_float16_to_float(packed_data[i]);
      const float tolerance = std::max(std::abs(static_data[i]) * 1e-3f, 1e-3f);
      ASSERT_NEAR(unpacked_val, static_data[i], tolerance);
    }
  } else {
    ASSERT_EQ(val->datatype, xnn_datatype_invalid);
    bool found = false;
    for (uint32_t i = 0; i < tester.Subgraph()->num_values; i++) {
      const xnn_value* v = &tester.Subgraph()->values[i];
      if (v->type != xnn_value_type_invalid &&
          v->datatype == xnn_datatype_fp32 &&
          (v->flags & XNN_VALUE_FLAG_PACK_TO_FP16) && v->data != nullptr &&
          v->data != static_data.data()) {
        const float* val_data = reinterpret_cast<const float*>(v->data);
        for (size_t j = 0; j < element_count; j++) {
          float expected_val =
              xnn_float16_to_float(xnn_float16_from_float(static_data[j]));
          ASSERT_FLOAT_EQ(val_data[j], expected_val);
        }
        found = true;
        break;
      }
    }
    ASSERT_TRUE(found) << "Could not find packed and unpacked F32 static value";
  }
}

TEST(SUBGRAPH_FP16, fully_connected_f32_weights_and_biases_pack_to_f16) {
  SubgraphTester tester(4);

  const uint32_t batch = 2;
  const uint32_t input_channels = 3;
  const uint32_t output_channels = 4;

  std::vector<float> weights_f32(input_channels * output_channels);
  std::vector<float> bias_f32(output_channels);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-1.f, 1.f),
                          std::ref(rng));
  std::generate(weights_f32.begin(), weights_f32.end(), std::ref(f32rng));
  std::generate(bias_f32.begin(), bias_f32.end(), std::ref(f32rng));

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;

  tester.AddInputTensorF32({batch, input_channels}, input_id)
      .AddStaticTensorF32({output_channels, input_channels}, filter_id,
                          weights_f32.data(), XNN_VALUE_FLAG_PACK_TO_FP16)
      .AddStaticTensorF32({output_channels}, bias_id, bias_f32.data(),
                          XNN_VALUE_FLAG_PACK_TO_FP16)
      .AddOutputTensorF32({batch, output_channels}, output_id)
      .AddFullyConnected(input_id, filter_id, bias_id, output_id, 0)
      .Optimize();

  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  ASSERT_NE(hardware_config, nullptr);
  const bool f16_possible = xnn_is_f16_compatible_config(hardware_config);

  const xnn_value* filter_val = tester.Value(filter_id);
  if (f16_possible) {
    // Verify weights were packed
    ASSERT_EQ(filter_val->datatype, xnn_datatype_fp16);
    ASSERT_NE(filter_val->data, nullptr);
    ASSERT_NE(filter_val->data, weights_f32.data());

    const xnn_float16* packed_weights =
        reinterpret_cast<const xnn_float16*>(filter_val->data);
    for (size_t i = 0; i < weights_f32.size(); i++) {
      float unpacked_val = xnn_float16_to_float(packed_weights[i]);
      const float tolerance = std::max(std::abs(weights_f32[i]) * 1e-3f, 1e-3f);
      ASSERT_NEAR(unpacked_val, weights_f32[i], tolerance);
    }

    // Verify bias was packed
    const xnn_value* bias_val = tester.Value(bias_id);
    ASSERT_EQ(bias_val->datatype, xnn_datatype_fp16);
    ASSERT_NE(bias_val->data, nullptr);
    ASSERT_NE(bias_val->data, bias_f32.data());

    const xnn_float16* packed_bias =
        reinterpret_cast<const xnn_float16*>(bias_val->data);
    for (size_t i = 0; i < bias_f32.size(); i++) {
      float unpacked_val = xnn_float16_to_float(packed_bias[i]);
      const float tolerance = std::max(std::abs(bias_f32[i]) * 1e-3f, 1e-3f);
      ASSERT_NEAR(unpacked_val, bias_f32[i], tolerance);
    }
  } else {
    // Verify fallback to FP32 for weights and bias
    ASSERT_EQ(filter_val->datatype, xnn_datatype_invalid);
    const xnn_value* bias_val = tester.Value(bias_id);
    ASSERT_EQ(bias_val->datatype, xnn_datatype_invalid);

    bool found_weights = false;
    bool found_bias = false;
    for (uint32_t i = 0; i < tester.Subgraph()->num_values; i++) {
      const xnn_value* v = &tester.Subgraph()->values[i];
      if (v->type != xnn_value_type_invalid &&
          v->datatype == xnn_datatype_fp32 &&
          (v->flags & XNN_VALUE_FLAG_PACK_TO_FP16) && v->data != nullptr) {
        size_t num_elements = 1;
        for (size_t d = 0; d < v->shape.num_dims; d++) {
          num_elements *= v->shape.dim[d];
        }

        if (num_elements == weights_f32.size() &&
            v->data != weights_f32.data()) {
          const float* val_data = reinterpret_cast<const float*>(v->data);
          for (size_t j = 0; j < num_elements; j++) {
            float expected_val =
                xnn_float16_to_float(xnn_float16_from_float(weights_f32[j]));
            ASSERT_FLOAT_EQ(val_data[j], expected_val);
          }
          found_weights = true;
        } else if (num_elements == bias_f32.size() &&
                   v->data != bias_f32.data()) {
          const float* val_data = reinterpret_cast<const float*>(v->data);
          for (size_t j = 0; j < num_elements; j++) {
            float expected_val =
                xnn_float16_to_float(xnn_float16_from_float(bias_f32[j]));
            ASSERT_FLOAT_EQ(val_data[j], expected_val);
          }
          found_bias = true;
        }
      }
    }
    ASSERT_TRUE(found_weights)
        << "Could not find packed and unpacked F32 weights";
    ASSERT_TRUE(found_bias) << "Could not find packed and unpacked F32 bias";
  }
}

TEST(SUBGRAPH_FP16, non_static_value_with_pack_to_fp16_fails_validation) {
  SubgraphTester tester(3);

  const std::vector<size_t> shape = {2, 3, 4};

  // Input 1 is FP16.
  tester.AddInputTensor(shape, xnn_datatype_fp16, 0);

  // Input 2 is FP32, with PACK_TO_FP16 flag, but NOT static.
  uint32_t input2_id;
  ASSERT_EQ(xnn_define_tensor_value(tester.Subgraph(), xnn_datatype_fp32,
                                    shape.size(), shape.data(),
                                    /*data=*/nullptr, /*external_id=*/1,
                                    /*flags=*/XNN_VALUE_FLAG_PACK_TO_FP16,
                                    &input2_id),
            xnn_status_success);
  ASSERT_EQ(input2_id, 1);

  // Output is FP16.
  tester.AddOutputTensor(shape, xnn_datatype_fp16, 2);

  // Define addition. It should fail because input 2 effective datatype is FP32.
  const xnn_status status = xnn_define_binary(tester.Subgraph(), xnn_binary_add,
                                              /*params=*/nullptr, 0, 1, 2,
                                              /*flags=*/0);
  EXPECT_EQ(status, xnn_status_invalid_parameter);
}

TEST(SUBGRAPH_FP16, optimize_is_idempotent) {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  ASSERT_NE(hardware_config, nullptr);
  if (!xnn_is_f16_compatible_config(hardware_config)) {
    GTEST_SKIP();
  }

  SubgraphTester tester(3);

  const std::vector<size_t> shape = {2, 3, 4};
  const size_t element_count = 2 * 3 * 4;

  std::vector<float> static_data(element_count);
  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-10.f, 10.f),
                          std::ref(rng));
  std::generate(static_data.begin(), static_data.end(), std::ref(f32rng));

  tester.AddInputTensor(shape, xnn_datatype_fp16, 0)
      .AddStaticTensorF32(shape, 1, static_data.data(),
                          XNN_VALUE_FLAG_PACK_TO_FP16)
      .AddOutputTensor(shape, xnn_datatype_fp16, 2)
      .AddAddition(0, 1, 2);

  tester.Optimize();
  ASSERT_EQ(tester.Status(), xnn_status_success);

  tester.Optimize();
  ASSERT_EQ(tester.Status(), xnn_status_success);
}

TEST(SUBGRAPH_FP16, no_external_inputs_with_external_output) {
  // external qint8 input[0] -> [convert] -> internal fp32[internal_id] ->
  // [square] -> external fp32 output[1].
  // When rewriting for FP16, there are 0 external FP32 inputs and 1 external
  // FP32 output. After inserting the output Convert node, output_node points
  // to node 1 (the square node), so output_node == node. The cursor must still
  // decrement so node 0 does not overwrite node 1 on the next iteration.
  SubgraphTester tester(2);
  uint32_t internal_id = XNN_INVALID_VALUE_ID;
  tester.AddInputTensor({1, 4}, xnn_datatype_qint8, {0, 1.0f}, 0)
      .AddInternalDynamicTensorF32({1, 4}, &internal_id)
      .AddOutputTensorF32({1, 4}, 1)
      .AddConvert(0, internal_id)
      .AddUnary(xnn_unary_square, /*params=*/nullptr, internal_id, 1)
      .RewriteForFp16();

  ASSERT_EQ(tester.NumNodes(), 3);
  ASSERT_EQ(tester.Node(0)->type, xnn_node_type_unary_elementwise);
  ASSERT_EQ(tester.Node(0)->unary_operator, xnn_unary_convert);
  ASSERT_EQ(tester.Node(1)->type, xnn_node_type_unary_elementwise);
  ASSERT_EQ(tester.Node(1)->unary_operator, xnn_unary_square);
  ASSERT_EQ(tester.Node(2)->type, xnn_node_type_convert);

  ASSERT_EQ(tester.Node(0)->inputs[0], 0);
  ASSERT_EQ(tester.Node(0)->outputs[0], internal_id);
  ASSERT_EQ(tester.Node(1)->inputs[0], internal_id);
  ASSERT_EQ(tester.Node(2)->inputs[0], tester.Node(1)->outputs[0]);
  ASSERT_EQ(tester.Node(2)->outputs[0], 1);
  ASSERT_EQ(tester.Value(internal_id)->datatype, xnn_datatype_fp16);
  ASSERT_EQ(tester.Value(tester.Node(2)->inputs[0])->producer, 1);

  // Also verify end-to-end execution with a reused shared workspace when FP16
  // is supported by the hardware config.
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config != nullptr &&
      xnn_is_f16_compatible_config(hardware_config)) {
    xnn_workspace_t workspace = nullptr;
    ASSERT_EQ(xnn_status_success, xnn_create_workspace(&workspace));
    std::unique_ptr<xnn_workspace, decltype(&xnn_release_workspace)>
        auto_workspace(workspace, xnn_release_workspace);

    // First runtime writes non-zero data into the shared workspace.
    SubgraphTester seed_tester(2);
    uint32_t seed_internal_id = XNN_INVALID_VALUE_ID;
    xnnpack::Buffer<float> seed_input(4, xnnpack::XnnExtraBytes);
    const std::array<float, 4> seed_values = {7.0f, 8.0f, 9.0f, 10.0f};
    std::copy(seed_values.begin(), seed_values.end(), seed_input.begin());
    std::vector<float> seed_output(4, 0.0f);
    seed_tester.AddInputTensor({1, 4}, seed_input.data(), 0)
        .AddInternalDynamicTensorF32({1, 4}, &seed_internal_id)
        .AddOutputTensor({1, 4}, seed_output.data(), 1)
        .AddUnary(xnn_unary_square, /*params=*/nullptr, 0, seed_internal_id)
        .AddUnary(xnn_unary_abs, /*params=*/nullptr, seed_internal_id, 1);
    ASSERT_EQ(xnn_status_success,
              seed_tester.CreateRuntime(
                  /*weights_cache=*/nullptr, workspace, /*threadpool=*/nullptr,
                  xnn_test_runtime_flags() | XNN_FLAG_FORCE_FP16_INFERENCE));
    seed_tester.ReshapeRuntime().SetupRuntime();
    ASSERT_EQ(xnn_status_success, seed_tester.InvokeRuntime());

    // Second runtime shares the workspace and has 0 external FP32 inputs and
    // 1 external FP32 output.
    SubgraphTester rt_tester(2);
    uint32_t rt_internal_id = XNN_INVALID_VALUE_ID;
    xnnpack::Buffer<int8_t> q_input(4, xnnpack::XnnExtraBytes);
    const std::array<int8_t, 4> q_values = {2, -3, 4, -5};
    std::copy(q_values.begin(), q_values.end(), q_input.begin());
    std::array<float, 4> output = {0.0f, 0.0f, 0.0f, 0.0f};
    rt_tester.AddInputTensor({1, 4}, xnn_datatype_qint8, {0, 1.0f}, 0)
        .SetupExternalTensor(q_input.data(), 0)
        .AddInternalDynamicTensorF32({1, 4}, &rt_internal_id)
        .AddOutputTensor({1, 4}, output.data(), 1)
        .AddConvert(0, rt_internal_id)
        .AddUnary(xnn_unary_square, /*params=*/nullptr, rt_internal_id, 1);
    ASSERT_EQ(xnn_status_success,
              rt_tester.CreateRuntime(
                  /*weights_cache=*/nullptr, workspace, /*threadpool=*/nullptr,
                  xnn_test_runtime_flags() | XNN_FLAG_FORCE_FP16_INFERENCE));
    rt_tester.ReshapeRuntime().SetupRuntime();
    ASSERT_EQ(xnn_status_success, rt_tester.InvokeRuntime());

    EXPECT_FLOAT_EQ(output[0], 4.0f);
    EXPECT_FLOAT_EQ(output[1], 9.0f);
    EXPECT_FLOAT_EQ(output[2], 16.0f);
    EXPECT_FLOAT_EQ(output[3], 25.0f);
  }
}

TEST(SUBGRAPH_FP16, deconvolution_2d_qd8_qc8w_aborts_fp16_rewrite) {
  SubgraphTester tester(4);

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;
  uint32_t converted_input_id = XNN_INVALID_VALUE_ID;

  std::vector<int8_t> filter(2 * 3 * 3 * 3 + XNN_EXTRA_BYTES, 1);
  std::vector<float> filter_scale(2, 0.5f);
  std::vector<float> bias(2 + XNN_EXTRA_BYTES / sizeof(float), 0.25f);

  DeconvolutionParams params{
      Padding{1, 1, 1, 1},        Adjustment{0, 0}, Kernel{3, 3},
      Upsampling{1, 1},           Dilation{1, 1},   /*groups=*/1,
      /*group_input_channels=*/3,
      /*group_output_channels=*/2};

  tester.AddInputTensorF32({1, 4, 4, 3}, input_id)
      .AddInternalDynamicallyQuantizedTensor({1, 4, 4, 3}, xnn_datatype_qdint8,
                                             /*num_nonbatch_dims=*/3,
                                             &converted_input_id)
      .AddStaticTensorQS8({2, 3, 3, 3}, /*channel_dim=*/0, TensorType::kDense,
                          filter_scale.data(), filter_id, /*flags=*/0,
                          filter.data())
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id, /*flags=*/0,
                          bias.data())
      .AddOutputTensorF32({1, 4, 4, 2}, output_id)
      .AddConvert(input_id, converted_input_id)
      .AddDeconvolution2D(params, converted_input_id, filter_id, bias_id,
                          output_id)
      .RewriteForFp16WithFailure();

  EXPECT_EQ(tester.Value(output_id)->datatype, xnn_datatype_fp32);
  EXPECT_EQ(tester.NumNodes(), 2);

  // Also verify runtime creation behavior with FORCE and HINT FP16 flags.
  xnn_status force_status = tester.CreateRuntime(
      /*threadpool=*/nullptr,
      xnn_test_runtime_flags() | XNN_FLAG_FORCE_FP16_INFERENCE);
  if (force_status != xnn_status_unsupported_hardware) {
    EXPECT_EQ(force_status, xnn_status_unsupported_parameter);
  }

  xnn_status hint_status = tester.CreateRuntime(
      /*threadpool=*/nullptr,
      xnn_test_runtime_flags() | XNN_FLAG_HINT_FP16_INFERENCE);
  if (hint_status != xnn_status_unsupported_hardware) {
    ASSERT_EQ(hint_status, xnn_status_success);
    std::vector<float> input(1 * 4 * 4 * 3, 1.0f);
    std::vector<float> output(1 * 4 * 4 * 2, 0.0f);
    tester.ReshapeExternalTensor({1, 4, 4, 3}, input.data(), input_id)
        .ReshapeRuntime()
        .SetupExternalTensor(output.data(), output_id)
        .SetupRuntime();
    ASSERT_EQ(tester.InvokeRuntime(), xnn_status_success);
    EXPECT_EQ(tester.Value(output_id)->datatype, xnn_datatype_fp32);
  }
}

TEST(SUBGRAPH_FP16,
     deconvolution_2d_preceding_node_fp16_compatible_cleared_on_abort) {
  SubgraphTester tester(6);

  const uint32_t input_id = 0;
  const uint32_t add_static_id = 1;
  const uint32_t filter_id = 2;
  const uint32_t bias_id = 3;
  const uint32_t output_id = 4;
  uint32_t add_out_id = XNN_INVALID_VALUE_ID;
  uint32_t qd_input_id = XNN_INVALID_VALUE_ID;

  // Deliberately stack-allocated static tensor: if fp16_compatible were left
  // true on abort, xnn_delete_subgraph() would try to free this pointer.
  float add_static_data[3 + XNN_EXTRA_BYTES / sizeof(float)] = {1.0f, 2.0f,
                                                                3.0f};
  std::vector<int8_t> filter(2 * 3 * 3 * 3 + XNN_EXTRA_BYTES, 1);
  std::vector<float> filter_scale(2, 0.5f);
  std::vector<float> bias(2 + XNN_EXTRA_BYTES / sizeof(float), 0.0f);

  DeconvolutionParams params{
      Padding{1, 1, 1, 1},        Adjustment{0, 0}, Kernel{3, 3},
      Upsampling{1, 1},           Dilation{1, 1},   /*groups=*/1,
      /*group_input_channels=*/3,
      /*group_output_channels=*/2};

  tester.AddInputTensorF32({1, 4, 4, 3}, input_id)
      .AddStaticTensorF32({1, 1, 1, 3}, TensorType::kDense, add_static_id,
                          /*flags=*/0, add_static_data)
      .AddInternalDynamicTensorF32({1, 4, 4, 3}, &add_out_id)
      .AddInternalDynamicallyQuantizedTensor({1, 4, 4, 3}, xnn_datatype_qdint8,
                                             /*num_nonbatch_dims=*/3,
                                             &qd_input_id)
      .AddStaticTensorQS8({2, 3, 3, 3}, /*channel_dim=*/0, TensorType::kDense,
                          filter_scale.data(), filter_id, /*flags=*/0,
                          filter.data())
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id, /*flags=*/0,
                          bias.data())
      .AddOutputTensorF32({1, 4, 4, 2}, output_id)
      .AddAddition(input_id, add_static_id, add_out_id)
      .AddConvert(add_out_id, qd_input_id)
      .AddDeconvolution2D(params, qd_input_id, filter_id, bias_id, output_id)
      .RewriteForFp16WithFailure();

  EXPECT_FALSE(tester.Value(add_static_id)->fp16_rewrite.fp16_compatible);
  EXPECT_EQ(tester.Value(output_id)->datatype, xnn_datatype_fp32);
}

TEST(SUBGRAPH_FP16, depthwise_convolution_2d_bf16_aborts_fp16_rewrite) {
  SubgraphTester tester(4);

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;

  std::vector<xnn_bfloat16> filter(1 * 3 * 3 * 3 + XNN_EXTRA_BYTES, 1.0f);
  std::vector<float> bias(3 + XNN_EXTRA_BYTES / sizeof(float), 0.0f);

  DepthwiseConvolutionParams params{Padding{1, 1, 1, 1},    Kernel{3, 3},
                                    Subsampling{1, 1},      Dilation{1, 1},
                                    /*depth_multiplier=*/1,
                                    /*input_channels=*/3};

  tester.AddInputTensor<xnn_bfloat16>({1, 4, 4, 3}, input_id)
      .AddStaticTensor<xnn_bfloat16>({1, 3, 3, 3}, filter_id, filter.data())
      .AddStaticTensorF32({3}, TensorType::kDense, bias_id, /*flags=*/0,
                          bias.data())
      .AddOutputTensorF32({1, 4, 4, 3}, output_id)
      .AddDepthwiseConvolution2D(params, input_id, filter_id, bias_id,
                                 output_id)
      .RewriteForFp16WithFailure();

  EXPECT_EQ(tester.Value(output_id)->datatype, xnn_datatype_fp32);
}

TEST(SUBGRAPH_FP16, convolution_2d_bf16_aborts_fp16_rewrite) {
  SubgraphTester tester(4);

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;

  std::vector<xnn_bfloat16> filter(2 * 3 * 3 * 3 + XNN_EXTRA_BYTES, 1.0f);
  std::vector<float> bias(2 + XNN_EXTRA_BYTES / sizeof(float), 0.0f);

  ConvolutionParams params{Padding{1, 1, 1, 1},
                           Kernel{3, 3},
                           Subsampling{1, 1},
                           Dilation{1, 1},
                           /*groups=*/1,
                           /*group_input_channels=*/3,
                           /*group_output_channels=*/2};

  tester.AddInputTensor<xnn_bfloat16>({1, 4, 4, 3}, input_id)
      .AddStaticTensor<xnn_bfloat16>({2, 3, 3, 3}, filter_id, filter.data())
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id, /*flags=*/0,
                          bias.data())
      .AddOutputTensorF32({1, 4, 4, 2}, output_id)
      .AddConvolution2D(params, input_id, filter_id, bias_id, output_id)
      .RewriteForFp16WithFailure();

  EXPECT_EQ(tester.Value(output_id)->datatype, xnn_datatype_fp32);
}

TEST(SUBGRAPH_FP16, deconvolution_2d_with_shared_static_bias) {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  ASSERT_NE(hardware_config, nullptr);
  if (!xnn_is_f16_compatible_config(hardware_config)) {
    GTEST_SKIP();
  }

  SubgraphTester tester(5);

  const uint32_t input_id = 0;
  const uint32_t filter_id = 1;
  const uint32_t bias_id = 2;
  const uint32_t output_id = 3;
  uint32_t deconv_out_id = XNN_INVALID_VALUE_ID;

  std::vector<float> filter(2 * 3 * 3 * 3 + XNN_EXTRA_BYTES / sizeof(float),
                            1.0f);
  std::vector<float> bias(2 + XNN_EXTRA_BYTES / sizeof(float), 0.5f);

  DeconvolutionParams params{
      Padding{1, 1, 1, 1},        Adjustment{0, 0}, Kernel{3, 3},
      Upsampling{1, 1},           Dilation{1, 1},   /*groups=*/1,
      /*group_input_channels=*/3,
      /*group_output_channels=*/2};

  tester.AddInputTensorF32({1, 4, 4, 3}, input_id)
      .AddStaticTensorF32({2, 3, 3, 3}, TensorType::kDense, filter_id,
                          /*flags=*/0, filter.data())
      .AddStaticTensorF32({2}, TensorType::kDense, bias_id, /*flags=*/0,
                          bias.data())
      .AddInternalDynamicTensorF32({1, 4, 4, 2}, &deconv_out_id)
      .AddOutputTensorF32({1, 4, 4, 2}, output_id)
      .AddDeconvolution2D(params, input_id, filter_id, bias_id, deconv_out_id)
      .AddAddition(deconv_out_id, bias_id, output_id);

  const xnn_status status = tester.CreateRuntime(
      /*threadpool=*/nullptr,
      xnn_test_runtime_flags() | XNN_FLAG_FORCE_FP16_INFERENCE);
  ASSERT_EQ(status, xnn_status_success);

  std::vector<float> input(1 * 4 * 4 * 3, 1.0f);
  std::vector<float> output(1 * 4 * 4 * 2, 0.0f);
  tester.ReshapeExternalTensor({1, 4, 4, 3}, input.data(), input_id)
      .ReshapeRuntime()
      .SetupExternalTensor(output.data(), output_id)
      .SetupRuntime();
  ASSERT_EQ(tester.InvokeRuntime(), xnn_status_success);
}

}  // namespace xnnpack
