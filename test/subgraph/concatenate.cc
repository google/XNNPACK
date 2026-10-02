// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/math.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/subgraph-tester.h"

using testing::Combine;
using testing::ConvertGenerator;

namespace xnnpack {

struct Param {
  using TupleT = std::tuple<int, int>;
  explicit Param(TupleT p) : rank(std::get<0>(p)), num_inputs(std::get<1>(p)) {}

  size_t rank;
  size_t num_inputs;

  std::string Name() const {
    return std::to_string(rank) + "_" + std::to_string(num_inputs);
  }
};

template <typename T>
void TestImpl(const Param& p) {
  ReplicableRandomDevice rng;

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  std::vector<uint32_t> input_ids(p.num_inputs);
  std::iota(input_ids.begin(), input_ids.end(), 1);

  for (size_t axis = 0; axis < p.rank; ++axis) {
    xnn_quantization_params quantization =
        random_quantization(xnn_datatype_of<T>(), rng);

    // Define subgraph
    SubgraphTester subgraph(p.num_inputs + 1);
    subgraph.AddOutputTensor(p.rank, xnn_datatype_of<T>(), quantization, 0);
    for (size_t i = 0; i < p.num_inputs; ++i) {
      subgraph.AddInputTensor(p.rank, xnn_datatype_of<T>(), quantization,
                              i + 1);
    }
    subgraph.AddConcatenate(axis, input_ids, 0).CreateRuntime();

    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> shape = random_shape(rng, p.rank);
      std::vector<size_t> expected_shape = shape;
      expected_shape[axis] = 0;
      std::vector<Tensor<T>> inputs;
      for (size_t i = 0; i < p.num_inputs; ++i) {
        shape[axis] = random_shape(rng, 1)[0];
        expected_shape[axis] += shape[axis];

        Tensor<T> input_i(shape, xnnpack::XnnExtraBytes);
        DatatypeGenerator<T> generator(quantization);
        input_i.generate([&]() { return generator(rng); });
        inputs.push_back(std::move(input_i));

        subgraph.ReshapeExternalTensor(shape, inputs[i].base(), i + 1);
      }

      Tensor<T> output(expected_shape);
      // Check reshaped shape is correct
      subgraph.ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(0), output.extents());

      // Run subgraph
      subgraph.SetupExternalTensor(output.base(), 0)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      size_t offset = 0;
      for (const Tensor<T>& i : inputs) {
        Tensor<T> output_i =
            output.slice(axis, offset, offset + i.extents()[axis]).deep_copy();
        ASSERT_THAT(output_i, testing::ElementsAreArray(i));
        offset += i.extents()[axis];
      }
    }
  }
}

template <typename T>
class Concatenate : public ::testing::TestWithParam<Param> {};

using ConcatenateQS8 = Concatenate<quantized<int8_t>>;
using ConcatenateQU8 = Concatenate<quantized<uint8_t>>;
using ConcatenateF16 = Concatenate<xnn_float16>;
using ConcatenateBF16 = Concatenate<xnn_bfloat16>;
using ConcatenateF32 = Concatenate<float>;

TEST_P(ConcatenateQS8, test) { TestImpl<quantized<int8_t>>(GetParam()); }
TEST_P(ConcatenateQU8, test) { TestImpl<quantized<uint8_t>>(GetParam()); }
TEST_P(ConcatenateF16, test) { TestImpl<xnn_float16>(GetParam()); }
TEST_P(ConcatenateBF16, test) { TestImpl<xnn_bfloat16>(GetParam()); }
TEST_P(ConcatenateF32, test) { TestImpl<float>(GetParam()); }

auto rank_params = testing::Range(1, XNN_MAX_TENSOR_DIMS);
auto num_inputs_params = testing::Range(2, 5);
auto params =
    ConvertGenerator<Param::TupleT>(Combine(rank_params, num_inputs_params));
INSTANTIATE_TEST_SUITE_P(Concatenate, ConcatenateQS8, params,
                         [](auto p) { return p.param.Name(); });
INSTANTIATE_TEST_SUITE_P(Concatenate, ConcatenateQU8, params,
                         [](auto p) { return p.param.Name(); });
INSTANTIATE_TEST_SUITE_P(Concatenate, ConcatenateF16, params,
                         [](auto p) { return p.param.Name(); });
INSTANTIATE_TEST_SUITE_P(Concatenate, ConcatenateBF16, params,
                         [](auto p) { return p.param.Name(); });
INSTANTIATE_TEST_SUITE_P(Concatenate, ConcatenateF32, params,
                         [](auto p) { return p.param.Name(); });

#ifndef XNNPACK_USE_YNNPACK
class ConcatenateTester : public SubgraphTester {
 public:
  using SubgraphTester::SubgraphTester;

  xnn_runtime_t Runtime() const { return runtime_.get(); }
};

TEST(ConcatenateTest, OverflowConcatenatedDimension) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  uint32_t input_id1 = 1;
  uint32_t input_id2 = 2;
  uint32_t output_id = 0;
  std::vector<uint32_t> input_ids = {input_id1, input_id2};

  ConcatenateTester tester(3);
  tester.AddOutputTensorF32(TensorShape({2, 10}), output_id)
      .AddInputTensorF32(TensorShape({1, 10}), input_id1)
      .AddInputTensorF32(TensorShape({1, 10}), input_id2)
      .AddConcatenate(/*axis=*/0, input_ids, output_id)
      .CreateRuntime();

  xnn_runtime_t runtime = tester.Runtime();
  ASSERT_NE(runtime, nullptr);

  runtime->values[input_id1].shape.dim[0] = SIZE_MAX / 2 + 1;
  runtime->values[input_id2].shape.dim[0] = SIZE_MAX / 2 + 1;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_out_of_memory);
}

TEST(ConcatenateTest, OverflowOutputStride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  uint32_t input_id1 = 1;
  uint32_t input_id2 = 2;
  uint32_t output_id = 0;
  std::vector<uint32_t> input_ids = {input_id1, input_id2};

  ConcatenateTester tester(3);
  tester.AddOutputTensorF32(TensorShape({1, 20}), output_id)
      .AddInputTensorF32(TensorShape({1, 10}), input_id1)
      .AddInputTensorF32(TensorShape({1, 10}), input_id2)
      .AddConcatenate(/*axis=*/1, input_ids, output_id)
      .CreateRuntime();

  xnn_runtime_t runtime = tester.Runtime();
  ASSERT_NE(runtime, nullptr);

  runtime->values[input_id1].shape.dim[1] = SIZE_MAX / 2 + 1;
  runtime->values[input_id2].shape.dim[1] = SIZE_MAX / 2 + 1;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_out_of_memory);
}

TEST(ConcatenateTest, OverflowInputChannels) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  uint32_t input_id1 = 1;
  uint32_t input_id2 = 2;
  uint32_t output_id = 0;
  std::vector<uint32_t> input_ids = {input_id1, input_id2};

  ConcatenateTester tester(3);
  tester.AddOutputTensorF32(TensorShape({2, 10, 10}), output_id)
      .AddInputTensorF32(TensorShape({1, 10, 10}), input_id1)
      .AddInputTensorF32(TensorShape({1, 10, 10}), input_id2)
      .AddConcatenate(/*axis=*/0, input_ids, output_id)
      .CreateRuntime();

  xnn_runtime_t runtime = tester.Runtime();
  ASSERT_NE(runtime, nullptr);

  runtime->values[input_id1].shape.dim[1] = SIZE_MAX / 2;
  runtime->values[input_id1].shape.dim[2] = 3;
  runtime->values[input_id2].shape.dim[1] = SIZE_MAX / 2;
  runtime->values[input_id2].shape.dim[2] = 3;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_out_of_memory);
}

TEST(ConcatenateTest, OverflowBatchSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  uint32_t input_id1 = 1;
  uint32_t input_id2 = 2;
  uint32_t output_id = 0;
  std::vector<uint32_t> input_ids = {input_id1, input_id2};

  ConcatenateTester tester(3);
  tester.AddOutputTensorF32(TensorShape({10, 10, 20}), output_id)
      .AddInputTensorF32(TensorShape({10, 10, 10}), input_id1)
      .AddInputTensorF32(TensorShape({10, 10, 10}), input_id2)
      .AddConcatenate(/*axis=*/2, input_ids, output_id)
      .CreateRuntime();

  xnn_runtime_t runtime = tester.Runtime();
  ASSERT_NE(runtime, nullptr);

  runtime->values[input_id1].shape.dim[0] = SIZE_MAX / 2;
  runtime->values[input_id1].shape.dim[1] = 3;
  runtime->values[input_id2].shape.dim[0] = SIZE_MAX / 2;
  runtime->values[input_id2].shape.dim[1] = 3;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_out_of_memory);
}

TEST(ConcatenateTest, DefineRejectsTooManyInputsAsUnsupported) {
  const uint32_t num_inputs = XNN_MAX_OPERATOR_OBJECTS + 1;
  SubgraphTester subgraph(num_inputs + 1);
  subgraph.AddDynamicTensor({2, 2 * num_inputs}, 0, xnn_datatype_fp32);
  std::vector<uint32_t> input_ids(num_inputs);
  for (uint32_t i = 0; i < num_inputs; ++i) {
    input_ids[i] = i + 1;
    subgraph.AddDynamicTensor({2, 2}, input_ids[i], xnn_datatype_fp32);
  }
  EXPECT_EQ(xnn_define_concatenate(subgraph.Subgraph(), /*axis=*/1, num_inputs,
                                   input_ids.data(), 0, /*flags=*/0),
            xnn_status_unsupported_parameter);
}

TEST(ConcatenateTest, DefineRejectsSubByteDatatypeAsUnsupported) {
  const xnn_quantization_params quantization = {/*zero_point=*/8,
                                                /*scale=*/1.0f};
  SubgraphTester subgraph(3);
  subgraph.AddDynamicTensor({2, 4}, 0, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 2}, 1, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 2}, 2, xnn_datatype_qint4, quantization);
  const std::vector<uint32_t> input_ids = {1, 2};
  EXPECT_EQ(xnn_define_concatenate(subgraph.Subgraph(), /*axis=*/1,
                                   input_ids.size(), input_ids.data(), 0,
                                   /*flags=*/0),
            xnn_status_unsupported_parameter);
}

TEST(ConcatenateTest, DefineRejectsMismatchingDatatypesAsInvalid) {
  const xnn_quantization_params quantization = {/*zero_point=*/8,
                                                /*scale=*/1.0f};
  SubgraphTester subgraph(3);
  subgraph.AddDynamicTensor({2, 4}, 0, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 2}, 1, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 2}, 2, xnn_datatype_fp32);
  const std::vector<uint32_t> input_ids = {1, 2};
  EXPECT_EQ(xnn_define_concatenate(subgraph.Subgraph(), /*axis=*/1,
                                   input_ids.size(), input_ids.data(), 0,
                                   /*flags=*/0),
            xnn_status_invalid_parameter);
}

TEST(ConcatenateTest, DefineRejectsInvalidNumInputs) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t dims[2] = {2, 4};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 2, dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  // Reject num_inputs < 2.
  uint32_t inputs[1] = {input_id};
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_concatenate(subgraph, 0, 1, inputs, output_id, 0));
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_concatenate(subgraph, 0, 0, nullptr, output_id, 0));

  // Reject inputs == nullptr with num_inputs >= 2.
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_concatenate(subgraph, 0, 2, nullptr, output_id, 0));

  // Reject num_inputs > XNN_MAX_OPERATOR_OBJECTS.
  std::vector<uint32_t> many_inputs(XNN_MAX_OPERATOR_OBJECTS + 1, input_id);
  EXPECT_EQ(
      xnn_status_unsupported_parameter,
      xnn_define_concatenate(
          subgraph, 0, many_inputs.size(), many_inputs.data(), output_id, 0));
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack

