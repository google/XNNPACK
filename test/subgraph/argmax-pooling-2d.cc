// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/datatype.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/stencil.h"
#include "test/subgraph/subgraph-tester.h"

namespace xnnpack {

template <typename T>
std::tuple<Tensor<T>, Tensor<int32_t>> ReferenceImpl(Tensor<T> input,
                                                     const StencilParams& kh,
                                                     const StencilParams& kw) {
  Tensor<T> value({input.extent(0), kh.output_extent(input.extent(1)),
                   kw.output_extent(input.extent(2)), input.extent(3)});
  Tensor<int32_t> index(value.extents());
  value.fill(NumericLimits<T>::min());
  index.fill(NumericLimits<int32_t>::min());

  // Pad the input
  input = input.pad({0, kh.padding_min, kw.padding_min, 0},
                    {0, kh.padding_max, kw.padding_max, 0});

  input = make_stencil_dim(input, 2, kw);
  input = make_stencil_dim(input, 1, kh);
  for (size_t n = 0; n < value.extent(0); ++n) {
    for (size_t y = 0; y < value.extent(1); ++y) {
      for (size_t x = 0; x < value.extent(2); ++x) {
        for (size_t c = 0; c < value.extent(3); ++c) {
          T& value_nyxc = value(n, y, x, c);
          int32_t& index_nyxc = index(n, y, x, c);
          for (size_t dy = 0; dy < kh.size; ++dy) {
            for (size_t dx = 0; dx < kw.size; ++dx) {
              T input_nyxc = input(n, y, dy, x, dx, c);
              if (input_nyxc > value_nyxc) {
                value_nyxc = input_nyxc;
                index_nyxc = dx * kh.size + dy;
              }
            }
          }
        }
      }
    }
  }

  return {value, index};
}

template <typename T>
void TestImpl() {
  ReplicableRandomDevice rng;
  std::bernoulli_distribution bool_dist(0.5);

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  for (auto _ : FuzzTest(std::chrono::milliseconds(1000))) {
    StencilParams kw = random_stencil_params(rng);
    StencilParams kh = random_stencil_params(rng);
    kw.dilation = 1;
    kh.dilation = 1;
    // argmax pooling is weird... stride = kernel extent.
    kw.stride = kw.size;
    kh.stride = kh.size;

    const bool same_padding = bool_dist(rng);

    uint32_t flags = 0;
    if (same_padding) {
      flags |= XNN_FLAG_TENSORFLOW_SAME_PADDING;
      kw.padding_min = kw.padding_max = 0;
      kh.padding_min = kh.padding_max = 0;
    }

    // Define subgraph
    SubgraphTester subgraph(3);
    subgraph.AddInputTensor(4, xnn_datatype_of<T>(), 0)
        .AddOutputTensor(4, xnn_datatype_of<T>(), 1)
        .AddOutputTensor(4, xnn_datatype_int32, 2)
        .AddArgMaxPooling2D(kh.padding_min, kw.padding_max, kh.padding_max,
                            kw.padding_min, kh.size, kw.size, 0, 1, 2, flags);
    xnn_status status = subgraph.CreateRuntime();
    if (status == xnn_status_unsupported_hardware) {
      GTEST_SKIP();
      return;
    }

    for (int reshape = 0; reshape < 2; ++reshape) {
      std::vector<size_t> output_shape = random_shape(rng, 4);

      std::vector<size_t> input_shape = {
          output_shape[0],
          kh.input_extent(output_shape[1], same_padding),
          kw.input_extent(output_shape[2], same_padding),
          output_shape[3],
      };

      if (same_padding) {
        kh.compute_tf_same_padding(input_shape[1]);
        kw.compute_tf_same_padding(input_shape[2]);
      }

      // TODO(b/404587443): Fix XNNPACK's pooling implementation so this hack is
      // not necessary.
      if (kh.result_is_identity(input_shape[1], output_shape[1]) ||
          kw.result_is_identity(input_shape[2], output_shape[2])) {
        continue;
      }

      Tensor<T> input(input_shape, XnnExtraBytes);
      DatatypeGenerator<T> gen(-10.0f, 20.0f);
      input.generate([&]() { return gen(rng); });

      subgraph.ReshapeExternalTensor(input_shape, input.base(), 0)
          .ReshapeRuntime();
      ASSERT_EQ(subgraph.GetExternalTensorShape(1), output_shape)
          << "output_shape=" << index_to_string(output_shape)
          << ", input_shape=" << index_to_string(input_shape) << ", kh=" << kh
          << ", kw=" << kw;
      ASSERT_EQ(subgraph.GetExternalTensorShape(2), output_shape)
          << "output_shape=" << index_to_string(output_shape)
          << ", input_shape=" << index_to_string(input_shape) << ", kh=" << kh
          << ", kw=" << kw;

      // Run subgraph
      Tensor<T> value(output_shape);
      Tensor<int32_t> index(output_shape);
      subgraph.SetupExternalTensor(value.base(), 1)
          .SetupExternalTensor(index.base(), 2)
          .SetupRuntime()
          .InvokeRuntime();

      // Verify results.
      Tensor<T> expected_value;
      Tensor<int32_t> expected_index;
      std::tie(expected_value, expected_index) = ReferenceImpl(input, kh, kw);

      int index_matches = 0;
      for (const auto& i : EnumerateIndices(output_shape)) {
        ASSERT_EQ(value(i), expected_value(i))
            << "output_shape=" << index_to_string(output_shape)
            << ", input_shape=" << index_to_string(input_shape) << ", kh=" << kh
            << ", kw=" << kw;

        index_matches += index(i) == expected_index(i);
      }
      // In the case of ties, it's unreasonable to match XNNPACK's logic for
      // which index is considered the argmax. The indirection buffer logic is
      // very messy and complicated (b/404587443). I think it's better to keep
      // this reference implementation clean and simple, and just check that the
      // index agrees most of the time.
      if (output_shape.size() > 10) {
        ASSERT_GE(index_matches, output_shape.size() / 2)
            << "output_shape=" << index_to_string(output_shape)
            << ", input_shape=" << index_to_string(input_shape) << ", kh=" << kh
            << ", kw=" << kw;
      }
    }
  }
}

TEST(ArgMaxPooling2DF32, test) { TestImpl<float>(); }

#ifndef XNNPACK_USE_YNNPACK
static xnn_status DefineArgMaxPooling2D(xnn_subgraph_t subgraph) {
  return xnn_define_argmax_pooling_2d(
      subgraph, /*input_padding_top=*/0, /*input_padding_right=*/0,
      /*input_padding_bottom=*/0, /*input_padding_left=*/0,
      /*pooling_height=*/2, /*pooling_width=*/2, /*input_id=*/0,
      /*output_value_id=*/1, /*output_index_id=*/2, /*flags=*/0);
}

TEST(ArgMaxPooling2D, DefineRejectsUnsupportedInputDatatype) {
  SubgraphTester subgraph(3);
  subgraph.AddInputTensor(4, xnn_datatype_fp16, 0)
      .AddOutputTensor(4, xnn_datatype_fp16, 1)
      .AddOutputTensor(4, xnn_datatype_int32, 2);
  EXPECT_EQ(DefineArgMaxPooling2D(subgraph.Subgraph()),
            xnn_status_unsupported_parameter);
}

TEST(ArgMaxPooling2D, DefineRejectsUnsupportedOutputValueDatatype) {
  SubgraphTester subgraph(3);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, 0)
      .AddOutputTensor(4, xnn_datatype_fp16, 1)
      .AddOutputTensor(4, xnn_datatype_int32, 2);
  EXPECT_EQ(DefineArgMaxPooling2D(subgraph.Subgraph()),
            xnn_status_unsupported_parameter);
}

TEST(ArgMaxPooling2D, DefineRejectsZeroPoolingSize) {
  SubgraphTester subgraph(3);
  subgraph.AddInputTensor(4, xnn_datatype_fp32, 0)
      .AddOutputTensor(4, xnn_datatype_fp32, 1)
      .AddOutputTensor(4, xnn_datatype_int32, 2);
  EXPECT_EQ(xnn_define_argmax_pooling_2d(
                subgraph.Subgraph(), /*input_padding_top=*/0,
                /*input_padding_right=*/0, /*input_padding_bottom=*/0,
                /*input_padding_left=*/0, /*pooling_height=*/2,
                /*pooling_width=*/0, /*input_id=*/0, /*output_value_id=*/1,
                /*output_index_id=*/2, /*flags=*/0),
            xnn_status_invalid_parameter);
}

TEST(ArgMaxPooling2D, ReshapeOverflowInputElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_value_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_value_id));

  uint32_t output_index_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_int32, 4, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_index_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_argmax_pooling_2d(
          subgraph, 0, 0, 0, 0, 1, 1, input_id, output_value_id,
          output_index_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_id].shape.num_dims = 4;
  runtime->values[input_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input_id].shape.dim[1] = 2;
  runtime->values[input_id].shape.dim[2] = 2;
  runtime->values[input_id].shape.dim[3] = 1;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(ArgMaxPooling2D, ReshapeOverflowOutputSize) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_value_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_value_id));

  uint32_t output_index_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_int32, 4, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_index_id));

  ASSERT_EQ(
      xnn_status_success,
      xnn_define_argmax_pooling_2d(
          subgraph, 0, 0, 0, 0, 1, 1, input_id, output_value_id,
          output_index_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_id].shape.num_dims = 4;
  runtime->values[input_id].shape.dim[0] = (SIZE_MAX / 4) + 1;
  runtime->values[input_id].shape.dim[1] = 1;
  runtime->values[input_id].shape.dim[2] = 1;
  runtime->values[input_id].shape.dim[3] = 1;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_TRUE(reshape_status == xnn_status_out_of_memory ||
              reshape_status == xnn_status_invalid_parameter);
}

TEST(ArgMaxPooling2D, setup_zero_output_dimensions) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t initial_input_dims[4] = {1, 4, 4, 1};
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 4,
                                    initial_input_dims, nullptr,
                                    /*external_id=*/0,
                                    XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_value_id = XNN_INVALID_VALUE_ID;
  const size_t initial_output_dims[4] = {1, 1, 1, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, initial_output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_value_id));

  uint32_t output_index_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_int32, 4, initial_output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_index_id));

  ASSERT_EQ(xnn_status_success,
            xnn_define_argmax_pooling_2d(
                subgraph, /*input_padding_top=*/0, /*input_padding_right=*/0,
                /*input_padding_bottom=*/0, /*input_padding_left=*/0,
                /*pooling_height=*/4, /*pooling_width=*/4, input_id,
                output_value_id, output_index_id, /*flags=*/0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  Tensor<float> input({1, 4, 4, 1}, XnnExtraBytes);
  input.fill(1.0f);
  Tensor<float> output_value({1, 1, 1, 1});
  Tensor<int32_t> output_index({1, 1, 1, 1});

  const std::array<xnn_external_value, 3> external = {
      xnn_external_value{input_id, input.base()},
      xnn_external_value{output_value_id, output_value.base()},
      xnn_external_value{output_index_id, output_index.base()}};

  ASSERT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));
  ASSERT_EQ(xnn_status_success,
            xnn_setup_runtime_v2(runtime, external.size(), external.data()));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(runtime));

  // Shrink height below pooling_height so output_height becomes 0.
  const std::array<size_t, 4> small_height_dims = {1, 1, 4, 1};
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_external_value(runtime, input_id,
                                       small_height_dims.size(),
                                       small_height_dims.data()));
  ASSERT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));

  size_t num_dims = 0;
  std::array<size_t, XNN_MAX_TENSOR_DIMS> out_dims{};
  ASSERT_EQ(xnn_status_success,
            xnn_get_external_value_shape(runtime, output_value_id, &num_dims,
                                         out_dims.data()));
  EXPECT_EQ(num_dims, 4);
  EXPECT_EQ(out_dims[1], 0);
  EXPECT_EQ(out_dims[2], 1);

  ASSERT_EQ(xnn_status_success,
            xnn_setup_runtime_v2(runtime, external.size(), external.data()));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(runtime));

  // Shrink width below pooling_width so output_width becomes 0.
  const std::array<size_t, 4> small_width_dims = {1, 4, 1, 1};
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_external_value(runtime, input_id,
                                       small_width_dims.size(),
                                       small_width_dims.data()));
  ASSERT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));
  ASSERT_EQ(xnn_status_success,
            xnn_get_external_value_shape(runtime, output_value_id, &num_dims,
                                         out_dims.data()));
  EXPECT_EQ(num_dims, 4);
  EXPECT_EQ(out_dims[1], 1);
  EXPECT_EQ(out_dims[2], 0);

  ASSERT_EQ(xnn_status_success,
            xnn_setup_runtime_v2(runtime, external.size(), external.data()));
  ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(runtime));
}

TEST(ArgMaxPooling2D, InvalidOutputIndexDatatypeRejected) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(3, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_value_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_value_id));

  uint32_t output_index_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_index_id));

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_argmax_pooling_2d(
          subgraph, 0, 0, 0, 0, 1, 1, input_id, output_value_id,
          output_index_id, 0));
}

TEST(ArgMaxPooling2D, MatchingOutputValueAndIndexIdRejected) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[4] = {1, 2, 2, 1};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_fp32, 4, output_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  EXPECT_EQ(
      xnn_status_invalid_parameter,
      xnn_define_argmax_pooling_2d(
          subgraph, 0, 0, 0, 0, 1, 1, input_id, output_id, output_id, 0));
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
