// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/math.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/subgraph-tester.h"

namespace xnnpack {

template <typename T>
void TestImpl(size_t rank) {
  ReplicableRandomDevice rng;

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  std::vector<size_t> perm(rank);
  std::iota(perm.begin(), perm.end(), 0);

  do {
    xnn_quantization_params quantization =
        random_quantization(xnn_datatype_of<T>(), rng);

    // Define subgraph
    SubgraphTester subgraph(2);
    subgraph.AddInputTensor(rank, xnn_datatype_of<T>(), quantization, 0)
        .AddOutputTensor(rank, xnn_datatype_of<T>(), quantization, 1)
        .AddTranspose(perm, 0, 1)
        .CreateRuntime();

    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> shape = random_shape(rng, rank);

      Tensor<T> input(shape, xnnpack::XnnExtraBytes);
      DatatypeGenerator<T> generator(quantization);
      input.generate([&]() { return generator(rng); });

      // Make a deep copy of the expected result so it is contiguous.
      Tensor<T> expected = input.transpose(perm).deep_copy();

      // Check reshaped shape is correct
      subgraph.ReshapeExternalTensor(shape, input.base(), 0).ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(1), expected.extents());

      // Run subgraph
      Tensor<T> output(expected.extents());
      subgraph.SetupExternalTensor(output.base(), 1)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      ASSERT_THAT(output, testing::ElementsAreArray(expected));
    }
  } while (std::next_permutation(perm.begin(), perm.end()));
}

template <typename T>
class Transpose : public ::testing::TestWithParam<int> {};

using TransposeQS8 = Transpose<quantized<int8_t>>;
using TransposeQU8 = Transpose<quantized<uint8_t>>;
using TransposeF16 = Transpose<xnn_float16>;
using TransposeF32 = Transpose<float>;

TEST_P(TransposeQS8, test) { TestImpl<quantized<int8_t>>(GetParam()); }
TEST_P(TransposeQU8, test) { TestImpl<quantized<uint8_t>>(GetParam()); }
TEST_P(TransposeF16, test) { TestImpl<xnn_float16>(GetParam()); }
TEST_P(TransposeF32, test) { TestImpl<float>(GetParam()); }

auto rank_params = testing::Range(1, XNN_MAX_TENSOR_DIMS);
INSTANTIATE_TEST_SUITE_P(Transpose, TransposeQS8, rank_params);
INSTANTIATE_TEST_SUITE_P(Transpose, TransposeQU8, rank_params);
INSTANTIATE_TEST_SUITE_P(Transpose, TransposeF16, rank_params);
INSTANTIATE_TEST_SUITE_P(Transpose, TransposeF32, rank_params);

#ifndef XNNPACK_USE_YNNPACK
TEST(Transpose, reshape_rejects_input_rank_mismatch) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  // The permutation fixes the operator rank at define time. An external input
  // may be reshaped to a different rank at runtime; the reshape must reject the
  // mismatch instead of transposing with a stale dimension count and reading
  // past the input buffer.
  const std::vector<size_t> perm = {2, 0, 1};
  SubgraphTester subgraph(2);
  subgraph.AddInputTensor(3, xnn_datatype_fp32, 0)
      .AddOutputTensor(3, xnn_datatype_fp32, 1)
      .AddTranspose(perm, 0, 1);
  if (subgraph.CreateRuntime() == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }

  std::vector<float> data(6, 0.0f);
  subgraph.ReshapeExternalTensor(std::vector<size_t>({2, 3}), data.data(), 0)
      .ReshapeRuntime();
  EXPECT_EQ(subgraph.Status(), xnn_status_invalid_parameter);
}

TEST(Transpose, ReshapeOverflowInputElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[3] = {2, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[3] = {2, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  const size_t perm[3] = {2, 0, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_static_transpose(subgraph, 3, perm, input_id, output_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_id].shape.num_dims = 3;
  runtime->values[input_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input_id].shape.dim[1] = 2;
  runtime->values[input_id].shape.dim[2] = 2;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(Transpose, ReshapeOverflowOutputSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[3] = {2, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[3] = {2, 2, 2};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  const size_t perm[3] = {2, 0, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_static_transpose(subgraph, 3, perm, input_id, output_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_id].shape.num_dims = 3;
  runtime->values[input_id].shape.dim[0] = (SIZE_MAX / 4) + 1;
  runtime->values[input_id].shape.dim[1] = 1;
  runtime->values[input_id].shape.dim[2] = 1;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_TRUE(reshape_status == xnn_status_out_of_memory ||
              reshape_status == xnn_status_invalid_parameter);
}
#else
// In YNNPACK transpose can add or remove dimensions, so a rank mismatch is not
// an error.
#endif  // XNNPACK_USE_YNNPACK

#ifndef XNNPACK_USE_YNNPACK
TEST(Transpose, DefineRejectsTooManyDimsAsUnsupported) {
  SubgraphTester subgraph(2);
  subgraph.AddDynamicTensor({2, 3}, 0, xnn_datatype_fp32)
      .AddDynamicTensor({3, 2}, 1, xnn_datatype_fp32);
  std::vector<size_t> perm(XNN_MAX_TENSOR_DIMS + 1);
  std::iota(perm.begin(), perm.end(), 0);
  EXPECT_EQ(xnn_define_static_transpose(subgraph.Subgraph(), perm.size(),
                                        perm.data(), 0, 1, /*flags=*/0),
            xnn_status_unsupported_parameter);
}

TEST(Transpose, DefineRejectsSubByteDatatypeAsUnsupported) {
  const xnn_quantization_params quantization = {/*zero_point=*/8,
                                                /*scale=*/1.0f};
  SubgraphTester subgraph(2);
  subgraph.AddDynamicTensor({2, 3}, 0, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({3, 2}, 1, xnn_datatype_qint4, quantization);
  const std::vector<size_t> perm = {1, 0};
  EXPECT_EQ(xnn_define_static_transpose(subgraph.Subgraph(), perm.size(),
                                        perm.data(), 0, 1, /*flags=*/0),
            xnn_status_unsupported_parameter);
}

TEST(Transpose, DefineRejectsMismatchingDatatypesAsInvalid) {
  const xnn_quantization_params quantization = {/*zero_point=*/8,
                                                /*scale=*/1.0f};
  SubgraphTester subgraph(2);
  subgraph.AddDynamicTensor({2, 3}, 0, xnn_datatype_fp32)
      .AddDynamicTensor({3, 2}, 1, xnn_datatype_qint4, quantization);
  const std::vector<size_t> perm = {1, 0};
  EXPECT_EQ(xnn_define_static_transpose(subgraph.Subgraph(), perm.size(),
                                        perm.data(), 0, 1, /*flags=*/0),
            xnn_status_invalid_parameter);
}

TEST(StaticTransposeTest, NullPermRejected) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  const size_t dims[3] = {2, 2, 2};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_transpose(subgraph, 3, nullptr, input_id, output_id,
                                  /*flags=*/0));
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
