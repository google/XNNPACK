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
  explicit Param(TupleT p)
      : rank(std::get<0>(p)), num_outputs(std::get<1>(p)) {}

  size_t rank;
  size_t num_outputs;

  std::string Name() const {
    return std::to_string(rank) + "_" + std::to_string(num_outputs);
  }
};

template <typename T>
void TestImpl(const Param& p) {
  ReplicableRandomDevice rng;

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  std::vector<uint32_t> output_ids(p.num_outputs);
  std::iota(output_ids.begin(), output_ids.end(), 1);

  for (size_t axis = 0; axis < p.rank; ++axis) {
    xnn_quantization_params quantization =
        random_quantization(xnn_datatype_of<T>(), rng);

    // Define subgraph
    SubgraphTester subgraph(p.num_outputs + 1);
    subgraph.AddInputTensor(p.rank, xnn_datatype_of<T>(), quantization, 0);
    for (size_t i = 0; i < p.num_outputs; ++i) {
      subgraph.AddOutputTensor(p.rank, xnn_datatype_of<T>(), quantization,
                               i + 1);
    }
    subgraph.AddEvenSplit(axis, 0, output_ids).CreateRuntime();

    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> expected_shape = random_shape(rng, p.rank);
      std::vector<size_t> input_shape = expected_shape;
      input_shape[axis] *= p.num_outputs;

      Tensor<T> input(input_shape, xnnpack::XnnExtraBytes);
      DatatypeGenerator<T> generator(quantization);
      input.generate([&]() { return generator(rng); });

      // Check reshaped shape is correct
      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime();
      for (uint32_t i = 0; i < p.num_outputs; ++i) {
        ASSERT_EQ(subgraph.GetExternalTensorShape(i + 1), expected_shape);
      }

      std::vector<Tensor<T>> outputs;
      for (size_t i = 0; i < p.num_outputs; ++i) {
        Tensor<T> output_i(expected_shape);
        outputs.push_back(std::move(output_i));
        subgraph.SetupExternalTensor(outputs[i].base(), i + 1);
      }
      // Run subgraph
      subgraph.SetupRuntime().InvokeRuntime();

      // Verify results.
      size_t offset = 0;
      for (const Tensor<T>& i : outputs) {
        Tensor<T> output_i =
            input.slice(axis, offset, offset + i.extents()[axis]).deep_copy();
        ASSERT_THAT(output_i, testing::ElementsAreArray(i));
        offset += expected_shape[axis];
      }
    }
  }
}

template <typename T>
class EvenSplit : public ::testing::TestWithParam<Param> {};

using EvenSplitQS8 = EvenSplit<quantized<int8_t>>;
using EvenSplitQU8 = EvenSplit<quantized<uint8_t>>;
using EvenSplitF16 = EvenSplit<xnn_float16>;
using EvenSplitBF16 = EvenSplit<xnn_bfloat16>;
using EvenSplitF32 = EvenSplit<float>;

TEST_P(EvenSplitQS8, test) { TestImpl<quantized<int8_t>>(GetParam()); }
TEST_P(EvenSplitQU8, test) { TestImpl<quantized<uint8_t>>(GetParam()); }
TEST_P(EvenSplitF16, test) { TestImpl<xnn_float16>(GetParam()); }
TEST_P(EvenSplitBF16, test) { TestImpl<xnn_bfloat16>(GetParam()); }
TEST_P(EvenSplitF32, test) { TestImpl<float>(GetParam()); }

auto rank_params = testing::Range(1, XNN_MAX_TENSOR_DIMS);
auto num_outputs_params = testing::Range(2, 5);
auto params =
    ConvertGenerator<Param::TupleT>(Combine(rank_params, num_outputs_params));
INSTANTIATE_TEST_SUITE_P(EvenSplit, EvenSplitQS8, params,
                         [](auto p) { return p.param.Name(); });
INSTANTIATE_TEST_SUITE_P(EvenSplit, EvenSplitQU8, params,
                         [](auto p) { return p.param.Name(); });
INSTANTIATE_TEST_SUITE_P(EvenSplit, EvenSplitF16, params,
                         [](auto p) { return p.param.Name(); });
INSTANTIATE_TEST_SUITE_P(EvenSplit, EvenSplitBF16, params,
                         [](auto p) { return p.param.Name(); });
INSTANTIATE_TEST_SUITE_P(EvenSplit, EvenSplitF32, params,
                         [](auto p) { return p.param.Name(); });

#ifndef XNNPACK_USE_YNNPACK
class EvenSplitTester : public SubgraphTester {
 public:
  using SubgraphTester::SubgraphTester;

  xnn_runtime_t Runtime() const { return runtime_.get(); }
};

TEST(EvenSplitTest, OverflowBatchSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  uint32_t input_id = 0;
  uint32_t output_id1 = 1;
  uint32_t output_id2 = 2;
  std::vector<uint32_t> output_ids = {output_id1, output_id2};

  EvenSplitTester tester(3);
  tester.AddInputTensorF32(TensorShape({10, 10, 10}), input_id)
      .AddOutputTensorF32(TensorShape({10, 10, 5}), output_id1)
      .AddOutputTensorF32(TensorShape({10, 10, 5}), output_id2)
      .AddEvenSplit(/*axis=*/2, input_id, output_ids)
      .CreateRuntime();

  xnn_runtime_t runtime = tester.Runtime();
  ASSERT_NE(runtime, nullptr);

  runtime->values[input_id].shape.dim[0] = SIZE_MAX / 2;
  runtime->values[input_id].shape.dim[1] = 3;
  runtime->values[input_id].shape.dim[2] = 2;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_out_of_memory);
}

TEST(EvenSplitTest, OverflowInputStride) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  uint32_t input_id = 0;
  uint32_t output_id1 = 1;
  uint32_t output_id2 = 2;
  std::vector<uint32_t> output_ids = {output_id1, output_id2};

  EvenSplitTester tester(3);
  tester.AddInputTensorF32(TensorShape({10, 10, 10}), input_id)
      .AddOutputTensorF32(TensorShape({5, 10, 10}), output_id1)
      .AddOutputTensorF32(TensorShape({5, 10, 10}), output_id2)
      .AddEvenSplit(/*axis=*/0, input_id, output_ids)
      .CreateRuntime();

  xnn_runtime_t runtime = tester.Runtime();
  ASSERT_NE(runtime, nullptr);

  runtime->values[input_id].shape.dim[0] = 2;
  runtime->values[input_id].shape.dim[1] = SIZE_MAX / 2;
  runtime->values[input_id].shape.dim[2] = 3;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_out_of_memory);
}

TEST(EvenSplitTest, DefineRejectsTooManyOutputsAsUnsupported) {
  const uint32_t num_outputs = XNN_MAX_OUTPUTS + 1;
  SubgraphTester subgraph(num_outputs + 1);
  subgraph.AddDynamicTensor({2, 2 * num_outputs}, 0, xnn_datatype_fp32);
  std::vector<uint32_t> output_ids(num_outputs);
  for (uint32_t i = 0; i < num_outputs; ++i) {
    output_ids[i] = i + 1;
    subgraph.AddDynamicTensor({2, 2}, output_ids[i], xnn_datatype_fp32);
  }
  EXPECT_EQ(xnn_define_even_split(subgraph.Subgraph(), /*split_dim=*/1, 0,
                                  num_outputs, output_ids.data(),
                                  /*flags=*/0),
            xnn_status_unsupported_parameter);
}

TEST(EvenSplitTest, DefineRejectsSubByteDatatypeAsUnsupported) {
  const xnn_quantization_params quantization = {/*zero_point=*/8,
                                                /*scale=*/1.0f};
  SubgraphTester subgraph(3);
  subgraph.AddDynamicTensor({2, 4}, 0, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 2}, 1, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 2}, 2, xnn_datatype_qint4, quantization);
  const std::vector<uint32_t> output_ids = {1, 2};
  EXPECT_EQ(xnn_define_even_split(subgraph.Subgraph(), /*split_dim=*/1, 0,
                                  output_ids.size(), output_ids.data(),
                                  /*flags=*/0),
            xnn_status_unsupported_parameter);
}

TEST(EvenSplitTest, DefineRejectsMismatchingDatatypesAsInvalid) {
  const xnn_quantization_params quantization = {/*zero_point=*/8,
                                                /*scale=*/1.0f};
  SubgraphTester subgraph(3);
  subgraph.AddDynamicTensor({2, 4}, 0, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 2}, 1, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 2}, 2, xnn_datatype_fp32);
  const std::vector<uint32_t> output_ids = {1, 2};
  EXPECT_EQ(xnn_define_even_split(subgraph.Subgraph(), /*split_dim=*/1, 0,
                                  output_ids.size(), output_ids.data(),
                                  /*flags=*/0),
            xnn_status_invalid_parameter);
}

TEST(EvenSplitTest, InvalidAxisDuringReshape) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  uint32_t input_id = 0;
  uint32_t output_id1 = 1;
  uint32_t output_id2 = 2;
  std::vector<uint32_t> output_ids = {output_id1, output_id2};

  EvenSplitTester tester(3);
  tester.AddInputTensorF32(TensorShape({10, 10}), input_id)
      .AddOutputTensorF32(TensorShape({5, 10}), output_id1)
      .AddOutputTensorF32(TensorShape({5, 10}), output_id2)
      .AddEvenSplit(/*axis=*/-2, input_id, output_ids)
      .CreateRuntime();

  xnn_runtime_t runtime = tester.Runtime();
  ASSERT_NE(runtime, nullptr);

  // If input shape changes to 1D, axis=-2 is out of range [-1, 1)
  runtime->values[input_id].shape.num_dims = 1;
  runtime->values[input_id].shape.dim[0] = 10;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_invalid_parameter);
}

TEST(EvenSplitTest, ScalarInputDuringReshape) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  uint32_t input_id = 0;
  uint32_t output_id1 = 1;
  uint32_t output_id2 = 2;
  std::vector<uint32_t> output_ids = {output_id1, output_id2};

  EvenSplitTester tester(3);
  tester.AddInputTensorF32(TensorShape({10, 10}), input_id)
      .AddOutputTensorF32(TensorShape({5, 10}), output_id1)
      .AddOutputTensorF32(TensorShape({5, 10}), output_id2)
      .AddEvenSplit(/*axis=*/0, input_id, output_ids)
      .CreateRuntime();

  xnn_runtime_t runtime = tester.Runtime();
  ASSERT_NE(runtime, nullptr);

  // If input shape changes to scalar (0D)
  runtime->values[input_id].shape.num_dims = 0;

  EXPECT_EQ(xnn_reshape_runtime(runtime), xnn_status_invalid_parameter);
}

TEST(EvenSplitTest, NullOutputIds) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  const size_t dims[1] = {10};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                    nullptr, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                                    &input_id));

  EXPECT_EQ(xnn_status_invalid_parameter,
            xnn_define_even_split(subgraph, 0, input_id, 2, nullptr, 0));
}

TEST(EvenSplitTest, ZeroOutputs) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  const size_t dims[1] = {10};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, dims,
                                    nullptr, 0, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                                    &input_id));

  const uint32_t output_ids[1] = {1};
  EXPECT_EQ(xnn_status_invalid_parameter,
            xnn_define_even_split(subgraph, 0, input_id, 0, output_ids, 0));
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
