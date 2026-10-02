// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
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
  xnnpack::ReplicableRandomDevice rng;

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  for (auto _ : FuzzTest(std::chrono::milliseconds(500))) {
    std::vector<size_t> dims = random_shape(rng, rank);

    std::vector<int64_t> begins(dims.size());
    std::vector<int64_t> ends(dims.size());
    for (size_t i = 0; i < dims.size(); i++) {
      // Test out of bounds slices too.
      const int64_t range = dims[i] * 2;
      auto begin_dist =
          std::uniform_int_distribution<int64_t>(-range, range - 1);
      begins[i] = begin_dist(rng);
      std::uniform_int_distribution<int64_t> end_dist;
      if (begins[i] < 0) {
        // Negative begin, negative end
        end_dist = std::uniform_int_distribution<int64_t>(begins[i], 0);
      } else if (rng() % 2 == 0) {
        // Positive begin, negative end
        end_dist =
            std::uniform_int_distribution<int64_t>(begins[i] - range, 0);
      } else {
        // Positive begin, positive end
        end_dist = std::uniform_int_distribution<int64_t>(begins[i], range);
      }
      ends[i] = end_dist(rng);
    }

    xnn_quantization_params quantization =
        random_quantization(xnn_datatype_of<T>(), rng);

    std::vector<int64_t> strides(dims.size(), 1);
    // Define subgraph
    xnnpack::SubgraphTester subgraph(2);
    subgraph.AddInputTensor(rank, xnn_datatype_of<T>(), quantization, 0)
        .AddOutputTensor(rank, xnn_datatype_of<T>(), quantization, 1)
        .AddSlice(begins, ends, strides, 0, 1)
        .CreateRuntime();

    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> shape = random_shape(rng, rank);
      for (size_t i = 0; i < rank; ++i) {
        shape[i] += dims[i];
      }

      xnnpack::Tensor<T> input(shape, xnnpack::XnnExtraBytes);
      DatatypeGenerator<T> generator(quantization);
      input.generate([&]() { return generator(rng); });

      // Make a deep copy so the expected result is contiguous.
      xnnpack::Tensor<T> expected = input.slice(begins, ends).deep_copy();

      // Check reshape is correct
      subgraph.ReshapeExternalTensor(shape, input.base(), 0).ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(1), expected.extents());

      // Run subgraph
      xnnpack::Tensor<T> output(expected.extents());
      subgraph.SetupExternalTensor(output.base(), 1)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      ASSERT_THAT(output, testing::ElementsAreArray(expected));
    }
  }
}

template <typename T>
class Slice : public ::testing::TestWithParam<int> {};

using SliceQS8 = Slice<quantized<int8_t>>;
using SliceQU8 = Slice<quantized<uint8_t>>;
using SliceF16 = Slice<xnn_float16>;
using SliceF32 = Slice<float>;

TEST_P(SliceQS8, test) { TestImpl<quantized<int8_t>>(GetParam()); }
TEST_P(SliceQU8, test) { TestImpl<quantized<uint8_t>>(GetParam()); }
TEST_P(SliceF16, test) { TestImpl<xnn_float16>(GetParam()); }
TEST_P(SliceF32, test) { TestImpl<float>(GetParam()); }

auto rank_params = testing::Range(1, XNN_MAX_TENSOR_DIMS);
INSTANTIATE_TEST_SUITE_P(Slice, SliceQS8, rank_params);
INSTANTIATE_TEST_SUITE_P(Slice, SliceQU8, rank_params);
INSTANTIATE_TEST_SUITE_P(Slice, SliceF16, rank_params);
INSTANTIATE_TEST_SUITE_P(Slice, SliceF32, rank_params);

#ifndef XNNPACK_USE_YNNPACK
TEST(Slice, ReshapeOverflowInputElements) {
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
  const size_t output_dims[3] = {1, 1, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 3, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  const size_t offsets[3] = {0, 0, 0};
  const size_t sizes[3] = {1, 1, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_static_slice(
          subgraph, 3, offsets, sizes, input_id, output_id, 0));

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

TEST(Slice, ReshapeOverflowOutputSize) {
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

  const int64_t begins[3] = {0, 0, 0};
  const int64_t ends[3] = {0, 0, 0};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_static_slice_v3(
          subgraph, 3, begins, ends, nullptr, input_id, output_id, 0));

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

TEST(Slice, RejectsNumDimsLessThanInputRank) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_subgraph(/*num_external_values=*/2, /*flags=*/0,
                                &subgraph));
  const std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)>
      auto_subgraph(subgraph, xnn_delete_subgraph);

  uint32_t input_id = 0;
  const size_t input_dims[4] = {2, 3, 4, 5};
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32,
                                    /*num_dims=*/4, input_dims, nullptr,
                                    /*external_id=*/0,
                                    XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = 0;
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, /*num_dims=*/4, input_dims,
                nullptr, /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                &output_id));

  const std::vector<int64_t> begins = {0, 0};
  const std::vector<int64_t> ends = {2, 3};
  EXPECT_EQ(xnn_status_invalid_parameter,
            xnn_define_static_slice_v3(
                subgraph, /*num_dims=*/2, begins.data(), ends.data(),
                /*strides=*/nullptr, input_id, output_id, /*flags=*/0));

  const std::vector<int64_t> begins4 = {0, 0, 0, 0};
  const std::vector<int64_t> ends4 = {2, 3, 4, 5};
  EXPECT_EQ(xnn_status_success,
            xnn_define_static_slice_v3(subgraph, /*num_dims=*/4, begins4.data(),
                                       ends4.data(), /*strides=*/nullptr,
                                       input_id, output_id, /*flags=*/0));
}

TEST(Slice, DefineRejectsZeroStrideAsInvalid) {
  SubgraphTester subgraph(2);
  subgraph.AddDynamicTensor({4, 6}, 0, xnn_datatype_fp32)
      .AddDynamicTensor({2, 3}, 1, xnn_datatype_fp32);
  const std::vector<int64_t> begins = {0, 0};
  const std::vector<int64_t> ends = {4, 6};
  const std::vector<int64_t> strides = {2, 0};
  EXPECT_EQ(xnn_define_static_slice_v3(subgraph.Subgraph(), 2, begins.data(),
                                       ends.data(), strides.data(), 0, 1,
                                       /*flags=*/0),
            xnn_status_invalid_parameter);
}

TEST(Slice, DefineRejectsNonUnitStrideAsUnsupported) {
  SubgraphTester subgraph(2);
  subgraph.AddDynamicTensor({4, 6}, 0, xnn_datatype_fp32)
      .AddDynamicTensor({2, 3}, 1, xnn_datatype_fp32);
  const std::vector<int64_t> begins = {0, 0};
  const std::vector<int64_t> ends = {4, 6};
  for (const std::vector<int64_t>& strides :
       {std::vector<int64_t>{2, 2}, std::vector<int64_t>{1, -1}}) {
    EXPECT_EQ(xnn_define_static_slice_v3(subgraph.Subgraph(), 2, begins.data(),
                                         ends.data(), strides.data(), 0, 1,
                                         /*flags=*/0),
              xnn_status_unsupported_parameter);
  }
}

TEST(Slice, DefineRejectsSubByteDatatypeAsUnsupported) {
  const xnn_quantization_params quantization = {/*zero_point=*/8,
                                                /*scale=*/1.0f};
  SubgraphTester subgraph(2);
  subgraph.AddDynamicTensor({4, 6}, 0, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 3}, 1, xnn_datatype_qint4, quantization);
  const std::vector<int64_t> begins = {0, 0};
  const std::vector<int64_t> ends = {2, 3};
  EXPECT_EQ(xnn_define_static_slice_v3(subgraph.Subgraph(), 2, begins.data(),
                                       ends.data(), /*strides=*/nullptr, 0, 1,
                                       /*flags=*/0),
            xnn_status_unsupported_parameter);
}

TEST(Slice, DefineRejectsMismatchingDatatypesAsInvalid) {
  const xnn_quantization_params quantization = {/*zero_point=*/8,
                                                /*scale=*/1.0f};
  SubgraphTester subgraph(2);
  subgraph.AddDynamicTensor({4, 6}, 0, xnn_datatype_qint4, quantization)
      .AddDynamicTensor({2, 3}, 1, xnn_datatype_fp32);
  const std::vector<int64_t> begins = {0, 0};
  const std::vector<int64_t> ends = {2, 3};
  EXPECT_EQ(xnn_define_static_slice_v3(subgraph.Subgraph(), 2, begins.data(),
                                       ends.data(), /*strides=*/nullptr, 0, 1,
                                       /*flags=*/0),
            xnn_status_invalid_parameter);
}

TEST(StaticSliceTest, DefineRejectsInvalidParameters) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t dims[2] = {4, 4};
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

  const size_t offsets[2] = {0, 0};
  const size_t sizes[2] = {2, 2};
  const int64_t begins[2] = {0, 0};
  const int64_t ends[2] = {2, 2};

  // Reject num_dims == 0.
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice(
          subgraph, 0, offsets, sizes, input_id, output_id, 0));
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice_v2(
          subgraph, 0, begins, sizes, input_id, output_id, 0));
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice_v3(
          subgraph, 0, begins, ends, nullptr, input_id, output_id, 0));

  // Reject null pointers when num_dims > 0.
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice(
          subgraph, 2, nullptr, sizes, input_id, output_id, 0));
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice(
          subgraph, 2, offsets, nullptr, input_id, output_id, 0));
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice_v2(
          subgraph, 2, nullptr, sizes, input_id, output_id, 0));
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice_v2(
          subgraph, 2, begins, nullptr, input_id, output_id, 0));
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice_v3(
          subgraph, 2, nullptr, ends, nullptr, input_id, output_id, 0));
  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_static_slice_v3(
          subgraph, 2, begins, nullptr, nullptr, input_id, output_id, 0));
}

TEST(StaticSliceTest, ReshapeHandlesMinInt64) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t dims[2] = {4, 4};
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

  const int64_t begins[2] = {INT64_MIN, INT64_MIN};
  const int64_t ends[2] = {INT64_MIN, INT64_MIN};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_static_slice_v3(
          subgraph, 2, begins, ends, nullptr, input_id, output_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  EXPECT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
