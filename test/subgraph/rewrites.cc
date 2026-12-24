// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/subgraph/subgraph-utils.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/subgraph.h"
#include "test/replicable_random_device.h"
#include "test/subgraph/runtime-flags.h"
#include "test/subgraph/subgraph-tester.h"

namespace xnnpack {

namespace {

enum kTensorIDs {
  input_id = 0,
  output_id,
  extra_external_value_id,
  num_external_values,
};

template <typename T>
static Tensor<T> add_input_tensor(ReplicableRandomDevice& rng,
                                  SubgraphTester& subgraph,
                                  const TensorShape shape, uint32_t id) {
  Tensor<T> tensor(shape.dims, xnnpack::XnnExtraBytes);
  DatatypeGenerator<T> generator;
  tensor.generate([&]() { return generator(rng); });
  subgraph.AddInputTensor(shape, tensor.base(), id);
  return tensor;
}

template <typename T>
static std::tuple<Tensor<T>, uint32_t> add_static_tensor(
    ReplicableRandomDevice& rng, SubgraphTester& subgraph,
    const TensorShape shape, double min = 0.0, double max = 1.0) {
  Tensor<T> static_tensor(shape.dims, xnnpack::XnnExtraBytes);
  if (min < max) {
    DatatypeGenerator<T> generator(min, max);
    static_tensor.generate([&]() { return generator(rng); });
  } else {
    std::fill(static_tensor.begin(), static_tensor.end(), static_cast<T>(min));
  }
  uint32_t static_value_id = XNN_INVALID_VALUE_ID;
  subgraph.AddInternalStaticTensor(shape, xnn_datatype_of<T>(),
                                   &static_value_id, static_tensor.base(),
                                   /*flags=*/0);
  return {static_tensor, static_value_id};
}

template <typename T>
static uint32_t add_internal_dynamic_tensor(SubgraphTester& subgraph,
                                            TensorShape shape) {
  uint32_t value_id = XNN_INVALID_VALUE_ID;
  subgraph.AddInternalDynamicTensor(shape, xnn_datatype_of<T>(), &value_id,
                                    /*flags=*/0);
  return value_id;
}

static std::vector<size_t> create_random_extra_dims(ReplicableRandomDevice& rng,
                                                    size_t rank) {
  std::vector<size_t> indices(rank + 1);
  std::iota(indices.begin(), indices.end(), 0);
  std::shuffle(indices.begin(), indices.end(), rng);
  indices.resize(std::uniform_int_distribution<int>(
      1, std::min<int>(XNN_MAX_TENSOR_DIMS - rank, indices.size()))(rng));
  std::sort(indices.begin(), indices.end());
  return indices;
}

template <class T, class U>
std::pair<T, T> random_swap(ReplicableRandomDevice& rng, T a, U b) {
  return (rng() % 2) ? std::pair<T, T>{a, b} : std::pair<T, T>{b, a};
}
}  // namespace
template <typename F>
void RewriteTestImpl(
    size_t rank, F populate, int expected_size_diff,
    const std::map<enum xnn_node_type, int> expected_node_type_counts = {},
    std::function<void(const xnn_subgraph_t)> test_fn = nullptr) {
  ReplicableRandomDevice rng;
  std::uniform_int_distribution<size_t> dim_dist(1, 9);

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    std::vector<size_t> input_shape = random_shape(rng, rank);

    // Create the subgraph inputs.
    DatatypeGenerator<float> generator(-1, 1);
    Tensor<float> input(input_shape, xnnpack::XnnExtraBytes);
    input.generate([&]() { return generator(rng); });

    // Define the subgraph.
    SubgraphTester subgraph(num_external_values);
    subgraph.AddInputTensor(input_shape, xnn_datatype_of<float>(), input_id);
    subgraph.AddOutputTensor(rank, xnn_datatype_of<float>(), output_id);
    populate(rng, subgraph);

    // Create a runtime without any rewrites.
    ASSERT_EQ(subgraph.CreateRuntime(
                  /*threadpool=*/nullptr,
                  xnn_test_runtime_flags() | XNN_FLAG_NO_OPERATOR_FUSION),
              xnn_status_success);
    const size_t num_nodes_orig = subgraph.NumNodes();

    // Generate the `dot` files of the before/after subgraphs.
    xnn_subgraph_log_dot_debug(subgraph.Subgraph());

    // Attach the inputs.
    subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
        .ReshapeRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);

    // Run subgraph without rewrites.
    Tensor<float> expected(subgraph.GetExternalTensorShape(output_id));
    subgraph.SetupExternalTensor(expected.base(), output_id)
        .SetupRuntime()
        .InvokeRuntime();

    // Create a runtime with rewrites.
    ASSERT_EQ(subgraph.CreateRuntime(), xnn_status_success);
    const size_t num_nodes_rewritten = subgraph.NumNodes();

    // Generate the `dot` files of the before/after subgraphs.
    xnn_subgraph_log_dot_debug(subgraph.Subgraph());

    // Attach the inputs.
    subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
        .ReshapeRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);

    // Check the node type counts in the rewritten subgraph.
    for (const auto& entry : expected_node_type_counts) {
      const auto& node_type = entry.first;
      const auto& expected_count = entry.second;
      size_t count = 0;
      for (int k = 0; k < subgraph.NumNodes(); k++) {
        count += (subgraph.Node(k)->type == node_type);
      }
      ASSERT_EQ(count, expected_count)
          << "Unexpected number of " << xnn_node_type_to_string(node_type)
          << " nodes (expected " << expected_count << ", got " << count << ").";
    }
    if (test_fn) {
      test_fn(subgraph.Subgraph());
    }

    // Run subgraph without rewrites.
    Tensor<float> output(subgraph.GetExternalTensorShape(output_id));
    subgraph.SetupExternalTensor(output.base(), output_id)
        .SetupRuntime()
        .InvokeRuntime();

    // Verify results.
    ASSERT_EQ(num_nodes_orig + expected_size_diff, num_nodes_rewritten);
    ASSERT_THAT(output, testing::ElementsAreArray(expected));
  }
}

class RewriteShapesTest : public ::testing::TestWithParam<int> {};

TEST_P(RewriteShapesTest, DoesNotElideLoadBearingNoOpReshape) {
  // Before:
  // ┌────────────────┐     ┌────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 9] │     │ n0: Static Reshape │     │ v1: FP32: [???] │
  // │                │ ──▶ │   (shape=[9, 9])   │ ──▶ │                 │
  // └────────────────┘     └────────────────────┘     └─────────────────┘
  //
  // After: same.

  // Do not completely elide "load-bearing" nodes that are on the critical path
  // for the output, e.g. a single node between an input and an output value.
  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input tensor to a different shape.
        std::vector<size_t> output_shape = input_shape.dims;
        std::shuffle(output_shape.begin(), output_shape.end(), rng);
        subgraph.AddReshape(output_shape, input_id, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteShapesTest, DoesNotElideLoadBearingReshape) {
  // Before:
  // ┌────────────────┐     ┌────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 9] │     │ n0: Static Reshape │     │ v1: FP32: [???] │
  // │                │ ──▶ │   (shape=[9, 9])   │ ──▶ │                 │
  // └────────────────┘     └────────────────────┘     └─────────────────┘
  //
  // After: same

  // Do not completely elide "load-bearing" nodes that are on the critical path
  // for the output, e.g. a single node between an input and an output value.
  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input tensor to the same shape.
        subgraph.AddReshape(input_shape.dims, input_id, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteShapesTest, DoesNotElideLoadBearingExpandDims) {
  // Do not completely elide "load-bearing" nodes that are on the critical path
  // for the output, e.g. a single node between an input and an output value.

  // Before:
  // ┌────────────────┐     ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 9] │     │ n0: Static Expand Dims │     │ v1: FP32: [???] │
  // │                │ ──▶ │       (axes=[0])       │ ──▶ │                 │
  // └────────────────┘     └────────────────────────┘     └─────────────────┘
  //
  // After: same
  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input tensor to the same shape.
        subgraph.AddExpandDims({0}, input_id, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteShapesTest, ElidesReshapeOfStaticValue) {
  // Before:
  // ┌────────────────┐     ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 9] │     │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                │ ──▶ │      (add, FP32)       │ ──▶ │                 │
  // └────────────────┘     └────────────────────────┘     └─────────────────┘
  //                          ▲
  //                          │ v4: FP32[9, 9]
  //                          │
  // ┌────────────────┐     ┌────────────────────────┐
  // │ v3: FP32[9, 9] │     │   n0: Static Reshape   │
  // │                │ ──▶ │     (shape=[9, 9])     │
  // └────────────────┘     └────────────────────────┘
  //
  // After:
  // ┌────────────────┐     ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 9] │     │ n0: Binary Elementwise │     │ v1: FP32: [???] │
  // │                │ ──▶ │      (add, FP32)       │ ──▶ │                 │
  // └────────────────┘     └────────────────────────┘     └─────────────────┘
  //                          ▲
  //                          │
  //                          │
  //                        ┌────────────────────────┐
  //                        │     v3: FP32[9, 9]     │
  //                        └────────────────────────┘

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Create a static value with a different shape from input1.
        uint32_t static_value_id = XNN_INVALID_VALUE_ID;
        std::vector<size_t> static_value_shape = input_shape.dims;
        std::shuffle(static_value_shape.begin(), static_value_shape.end(), rng);
        std::tie(static_tensor, static_value_id) =
            add_static_tensor<float>(rng, subgraph, static_value_shape);

        // Reshape the static tensor to the same shape as input.
        uint32_t reshaped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, static_value_id,
                            reshaped_value_id);

        // Add input1 and the reshaped static value, with the result going to
        // output1.
        auto inputs = random_swap(rng, reshaped_value_id, input_id);
        subgraph.AddAddition(inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/-1);
}

TEST_P(RewriteShapesTest, DoesNotElideNoOpReshapeOfNonStaticShapeValue) {
  // Before:
  // ┌────────────────┐     ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 9] │     │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                │ ──▶ │      (add, FP32)       │ ──▶ │                 │
  // └────────────────┘     └────────────────────────┘     └─────────────────┘
  //                          ▲
  //                          │ v3: FP32[9, 9]
  //                          │
  // ┌────────────────┐     ┌────────────────────────┐
  // │ v2: FP32[9, 9] │     │   n0: Static Reshape   │
  // │                │ ──▶ │     (shape=[9, 9])     │
  // └────────────────┘     └────────────────────────┘
  //
  // After: same

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> extra_input_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Create a non-static value with a different shape from input1.
        extra_input_tensor = add_input_tensor<float>(rng, subgraph, input_shape,
                                                     extra_external_value_id);

        // Reshape the static tensor to the same shape as input.
        uint32_t reshaped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, extra_external_value_id,
                            reshaped_value_id);

        // Add input1 and the reshaped static value, with the result going to
        // output1.
        auto inputs = random_swap(rng, reshaped_value_id, input_id);
        subgraph.AddAddition(inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteShapesTest, DoesNotElidesReshapeOfStaticShapeNonStaticValue) {
  // clang-format off
  // Before:
  // ┌────────────────┐     ┌────────────────────────┐                   ┌────────────────────┐
  // │ v0: FP32[9, 9] │     │ n2: Binary Elementwise │                   │  v1: FP32: [???]   │
  // │                │ ──▶ │      (add, FP32)       │ ────────────────▶ │                    │
  // └────────────────┘     └────────────────────────┘                   └────────────────────┘
  //                          ▲                        v5: FP32[9, 9]
  //                          └────────────────────────────────────────────┐
  //                                                                       │
  // ┌────────────────┐     ┌────────────────────────┐                   ┌────────────────────┐
  // │ v3: FP32[9, 9] │     │ n0: Unary Elementwise  │  v4: FP32[9, 9]   │ n1: Static Reshape │
  // │                │ ──▶ │     (square, FP32)     │ ────────────────▶ │   (shape=[9, 9])   │
  // └────────────────┘     └────────────────────────┘                   └────────────────────┘
  //
  // After: same
  // clang-format on

  // Keep static tensor data in this scope so that it lives for the duration of
  // the test.
  Tensor<float> static_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Create a static value with a different shape from input1.
        uint32_t static_value_id = XNN_INVALID_VALUE_ID;
        std::vector<size_t> static_value_shape = input_shape.dims;
        static_value_shape.push_back(1);
        std::shuffle(static_value_shape.begin(), static_value_shape.end(), rng);
        std::tie(static_tensor, static_value_id) =
            add_static_tensor<float>(rng, subgraph, static_value_shape);

        // Square the static tensor.
        uint32_t squared_value_id =
            add_internal_dynamic_tensor<float>(subgraph, static_value_shape);
        subgraph.AddUnary(xnn_unary_square, /*params=*/nullptr, static_value_id,
                          squared_value_id);

        // Reshape the squared value to the same shape as input.
        uint32_t reshaped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, squared_value_id,
                            reshaped_value_id);

        // Add input1 and the reshaped static value, with the result going to
        // output1.
        auto inputs = random_swap(rng, reshaped_value_id, input_id);
        subgraph.AddAddition(inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteShapesTest, CompactsASequenceOfReshapes) {
  // clang-format off
  // Before:
  // ┌────────────────┐     ┌────────────────────┐                   ┌────────────────────┐                   ┌────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 9] │     │ n0: Static Reshape │  v3: FP32[9, 9]   │ n1: Static Reshape │  v4: FP32[9, 9]   │ n2: Static Reshape │     │ v1: FP32: [???] │
  // │                │ ──▶ │   (shape=[9, 9])   │ ────────────────▶ │   (shape=[9, 9])   │ ────────────────▶ │   (shape=[9, 9])   │ ──▶ │                 │
  // └────────────────┘     └────────────────────┘                   └────────────────────┘                   └────────────────────┘     └─────────────────┘
  //
  // After:
  // ┌────────────────┐     ┌────────────────────┐     ┌──────────────────────────────┐
  // │ v0: FP32[9, 9] │     │ n0: Static Reshape │     │ v1: FP32[9, 9], static shape │
  // │                │ ──▶ │   (shape=[9, 9])   │ ──▶ │                              │
  // └────────────────┘     └────────────────────┘     └──────────────────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input value.
        std::vector<size_t> shuffled_shape = input_shape.dims;
        std::shuffle(shuffled_shape.begin(), shuffled_shape.end(), rng);
        uint32_t reshaped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, shuffled_shape);
        subgraph.AddReshape(shuffled_shape, input_id, reshaped_value_id);

        // Reshape the input value again.
        std::shuffle(shuffled_shape.begin(), shuffled_shape.end(), rng);
        uint32_t rereshaped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, shuffled_shape);
        subgraph.AddReshape(shuffled_shape, reshaped_value_id,
                            rereshaped_value_id);

        // Reshape the input tensor back to its original shape.
        subgraph.AddReshape(input_shape.dims, rereshaped_value_id, output_id);
      },
      /*expected_size_diff=*/-2);
}

TEST_P(RewriteShapesTest, CompactsASequenceOfReshapesAndExpandDims) {
  // clang-format off
  // Before:
  // ┌────────────────┐     ┌────────────────────┐                   ┌────────────────────────┐                         ┌────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 9] │     │ n0: Static Reshape │  v3: FP32[9, 9]   │ n1: Static Expand Dims │  v4: FP32[0, 0, 0, 0]   │ n2: Static Reshape │     │ v1: FP32: [???] │
  // │                │ ──▶ │   (shape=[9, 9])   │ ────────────────▶ │     (axes=[0, 2])      │ ──────────────────────▶ │   (shape=[9, 9])   │ ──▶ │                 │
  // └────────────────┘     └────────────────────┘                   └────────────────────────┘                         └────────────────────┘     └─────────────────┘
  //
  // After:
  // ┌────────────────┐     ┌────────────────────┐     ┌──────────────────────────────┐
  // │ v0: FP32[9, 9] │     │ n0: Static Reshape │     │ v1: FP32[9, 9], static shape │
  // │                │ ──▶ │   (shape=[9, 9])   │ ──▶ │                              │
  // └────────────────┘     └────────────────────┘     └──────────────────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input value.
        std::vector<size_t> shuffled_shape = input_shape.dims;
        std::shuffle(shuffled_shape.begin(), shuffled_shape.end(), rng);
        uint32_t reshaped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, shuffled_shape);
        subgraph.AddReshape(shuffled_shape, input_id, reshaped_value_id);

        // Expand the dims..
        std::vector<size_t> extra_dims =
            create_random_extra_dims(rng, input_shape.dims.size());
        uint32_t expanded_value_id = add_internal_dynamic_tensor<float>(
            subgraph, input_shape.dims.size() + extra_dims.size());
        subgraph.AddExpandDims(extra_dims, reshaped_value_id,
                               expanded_value_id);

        // Reshape the input tensor back to its original shape.
        subgraph.AddReshape(input_shape.dims, expanded_value_id, output_id);
      },
      /*expected_size_diff=*/-2);
}

TEST_P(RewriteShapesTest, CompactsASequenceOfExpandDimsAndReshape) {
  // clang-format off
  // Before:
  // ┌────────────────┐     ┌────────────────────────┐                      ┌────────────────────┐                   ┌────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7] │     │ n0: Static Expand Dims │  v3: FP32[0, 0, 0]   │ n1: Static Reshape │  v4: FP32[5, 7]   │ n2: Static Reshape │     │ v1: FP32: [???] │
  // │                │ ──▶ │       (axes=[0])       │ ───────────────────▶ │   (shape=[5, 7])   │ ────────────────▶ │   (shape=[5, 7])   │ ──▶ │                 │
  // └────────────────┘     └────────────────────────┘                      └────────────────────┘                   └────────────────────┘     └─────────────────┘
  //
  // After:
  // ┌────────────────┐     ┌────────────────────┐     ┌────────────────┐
  // │ v0: FP32[5, 7] │     │ n0: Static Reshape │     │ v1: FP32[5, 7] │
  // │                │ ──▶ │   (shape=[5, 7])   │ ──▶ │ , static shape │
  // └────────────────┘     └────────────────────┘     └────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Expand the dims.
        std::vector<size_t> extra_dims =
            create_random_extra_dims(rng, input_shape.dims.size());
        uint32_t expanded_value_id = add_internal_dynamic_tensor<float>(
            subgraph, input_shape.dims.size() + extra_dims.size());
        subgraph.AddExpandDims(extra_dims, input_id, expanded_value_id);

        // Reshape the input value.
        std::vector<size_t> shuffled_shape = input_shape.dims;
        std::shuffle(shuffled_shape.begin(), shuffled_shape.end(), rng);
        uint32_t reshaped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, shuffled_shape);
        subgraph.AddReshape(shuffled_shape, expanded_value_id,
                            reshaped_value_id);

        // Reshape the input tensor back to its original shape.
        subgraph.AddReshape(input_shape.dims, reshaped_value_id, output_id);
      },
      /*expected_size_diff=*/-2);
}

class RewriteClampsTest : public ::testing::TestWithParam<int> {};

TEST_P(RewriteClampsTest, DoesNotElideLoadBearingNoOpClamp) {
  // Do not completely elide "load-bearing" nodes that are on the critical path
  // for the output, e.g. a single node between an input and an output value.

  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌───────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │   n0: Unary Elementwise   │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [-inf, inf], FP32) │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────────┘     └─────────────────┘
  //
  // After: same
  // clang-format on
  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        // Add a no-op clamp between the input and output.
        subgraph.AddClamp(-INFINITY, INFINITY, input_id, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteClampsTest, ElidesNoOpClamp) {
  // clang-format off
  // Before:
  //   ┌────────────────────────────────────────────────────────────────────────────┐
  //   │                                                                            ▼
  // ┌───────────────────┐     ┌───────────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │   n0: Unary Elementwise   │  v3: FP32[5, 7, 4]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [-inf, inf], FP32) │ ───────────────────▶ │      (add, FP32)       │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //
  // After:
  //   ┌─────────────────────────┐
  //   │                         ▼
  // ┌───────────────────┐     ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │ n0: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │      (add, FP32)       │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────┘     └─────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add a clamp in the range `[-INFINITY, INFINITY]`.
        uint32_t clamped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddClamp(-INFINITY, INFINITY, input_id, clamped_value_id);

        // Output the sum of the input and the clamped values.
        auto inputs = random_swap(rng, clamped_value_id, input_id);
        subgraph.AddAddition(inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/-1);
}

TEST_P(RewriteClampsTest, RewritesMinMaxWithStaticArgsToClamp) {
  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌────────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │ n0: Binary Elementwise │  v5: FP32[5, 7, 4]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │    (minimum, FP32)     │ ───────────────────▶ │    (maximum, FP32)     │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                             ▲                                               ▲
  //                             │                                               │
  //                             │                                               │
  //                           ┌────────────────────────┐                      ┌────────────────────────┐
  //                           │  v3: FP32: [0.701050]  │                      │  v4: FP32: [0.821263]  │
  //                           └────────────────────────┘                      └────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │       n0: Unary Elementwise        │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [0.821263, 0.821263], FP32) │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────────────────┘     └─────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_min_tensor;
  Tensor<float> static_max_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add scalar static tensors for the min/max values.
        uint32_t static_min_value_id;
        uint32_t static_max_value_id;
        std::tie(static_min_tensor, static_min_value_id) =
            add_static_tensor<float>(rng, subgraph, {});
        std::tie(static_max_tensor, static_max_value_id) =
            add_static_tensor<float>(rng, subgraph, {});

        // Add the binary `minimum` op.
        uint32_t min_capped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        auto inputs = random_swap(rng, static_min_value_id, input_id);
        subgraph.AddBinary(xnn_binary_minimum, /*params=*/nullptr, inputs.first,
                           inputs.second, min_capped_value_id);

        // Add the binary `maximum` op.
        inputs = random_swap(rng, min_capped_value_id, static_max_value_id);
        subgraph.AddBinary(xnn_binary_maximum, /*params=*/nullptr, inputs.first,
                           inputs.second, output_id);
      },
      /*expected_size_diff=*/-1);
}

TEST_P(RewriteClampsTest, RewritesMaxMinWithStaticArgsToClamp) {
  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌────────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │ n0: Binary Elementwise │  v5: FP32[5, 7, 4]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │    (maximum, FP32)     │ ───────────────────▶ │    (minimum, FP32)     │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                             ▲                                               ▲
  //                             │                                               │
  //                             │                                               │
  //                           ┌────────────────────────┐                      ┌────────────────────────┐
  //                           │  v4: FP32: [0.821263]  │                      │  v3: FP32: [0.701050]  │
  //                           └────────────────────────┘                      └────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │       n0: Unary Elementwise        │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [0.701050, 0.701050], FP32) │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────────────────┘     └─────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_min_tensor;
  Tensor<float> static_max_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add scalar static tensors for the min/max values.
        uint32_t static_min_value_id;
        uint32_t static_max_value_id;
        std::tie(static_min_tensor, static_min_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{});
        std::tie(static_max_tensor, static_max_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{});

        // Add the binary `maximum` op.
        uint32_t max_capped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        auto inputs = random_swap(rng, static_max_value_id, input_id);
        subgraph.AddBinary(xnn_binary_maximum, /*params=*/nullptr, inputs.first,
                           inputs.second, max_capped_value_id);

        // Add the binary `minimum` op.
        inputs = random_swap(rng, max_capped_value_id, static_min_value_id);
        subgraph.AddBinary(xnn_binary_minimum, /*params=*/nullptr, inputs.first,
                           inputs.second, output_id);
      },
      /*expected_size_diff=*/-1);
}

TEST_P(RewriteClampsTest, RewritesSequenceOfClampsToSingleClamps) {
  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌────────────────────────────────────┐                      ┌────────────────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │       n0: Unary Elementwise        │  v3: FP32[5, 7, 4]   │       n1: Unary Elementwise        │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [0.350525, 0.910631], FP32) │ ───────────────────▶ │ (clamp [0.454945, 0.522579], FP32) │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────────────────┘                      └────────────────────────────────────┘     └─────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │       n0: Unary Elementwise        │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [0.454945, 0.522579], FP32) │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────────────────┘     └─────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);
        std::uniform_real_distribution<float> rng_fp32(0.0, 0.5);

        // Add a first clamp in the range `[[0, 0.5), [0.5, 1)]`.
        uint32_t clamped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddClamp(rng_fp32(rng), 0.5 + rng_fp32(rng), input_id,
                          clamped_value_id);

        // Add a second clamp in the same range.
        subgraph.AddClamp(rng_fp32(rng), 0.5 + rng_fp32(rng), clamped_value_id,
                          output_id);
      },
      /*expected_size_diff=*/-1);
}

TEST_P(RewriteClampsTest,
       RewritesSequenceOfPotentiallyDisjointClampsToSingleClamps) {
  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌────────────────────────────────────┐                      ┌─────────────────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │       n0: Unary Elementwise        │  v3: FP32[5, 7, 4]   │        n1: Unary Elementwise        │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [0.402099, 0.642525], FP32) │ ───────────────────▶ │ (clamp [0.819781, -0.909684], FP32) │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────────────────┘                      └─────────────────────────────────────┘     └─────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌──────────────────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │        n0: Unary Elementwise         │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [-0.909684, -0.909684], FP32) │ ──▶ │                 │
  // └───────────────────┘     └──────────────────────────────────────┘     └─────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);
        std::uniform_real_distribution<float> rng_fp32(0.0, 2.0);

        // Add a first clamp in the range `[-1, 1]`.
        uint32_t clamped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddClamp(rng_fp32(rng) - 1.0, rng_fp32(rng) - 1.0, input_id,
                          clamped_value_id);

        // Add a second clamp in the same range.
        subgraph.AddClamp(rng_fp32(rng) - 1.0, rng_fp32(rng) - 1.0,
                          clamped_value_id, output_id);
      },
      /*expected_size_diff=*/-1);
}

TEST_P(RewriteClampsTest, DoesNotRewriteSharedSequenceOfClamps) {
  // clang-format off
  // Before:
  //                                                                  v3: FP32[5, 7, 4]
  //                             ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  //                             │                                                                                                                       ▼
  // ┌───────────────────┐     ┌────────────────────────────────────┐                      ┌────────────────────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │       n0: Unary Elementwise        │  v3: FP32[5, 7, 4]   │       n1: Unary Elementwise        │  v4: FP32[5, 7, 4]   │ n2: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (clamp [0.350525, 0.910631], FP32) │ ───────────────────▶ │ (clamp [0.454945, 0.522579], FP32) │ ───────────────────▶ │      (add, FP32)       │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────────────────┘                      └────────────────────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //
  // After: same
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);
        std::uniform_real_distribution<float> rng_fp32(0.0, 0.5);

        // Add a first clamp in the range `[[0, 0.5), [0.5, 1)]`.
        uint32_t first_clamped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddClamp(rng_fp32(rng), 0.5 + rng_fp32(rng), input_id,
                          first_clamped_value_id);

        // Add a second clamp in the same range.
        uint32_t second_clamped_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddClamp(rng_fp32(rng), 0.5 + rng_fp32(rng),
                          first_clamped_value_id, second_clamped_value_id);

        // Output the sum of the first and second clamped values.
        auto inputs =
            random_swap(rng, first_clamped_value_id, second_clamped_value_id);
        subgraph.AddAddition(inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteClampsTest, DoesNotRewriteBroadcastingPropagatedConstToClamp) {
  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> extra_input_tensor;
  Tensor<float> static_zero_tensor;
  Tensor<float> static_one_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Expand `input_id` with a leading unit dimension so `const_id` can
        // broadcast it without having a higher rank.
        std::vector<size_t> small_shape = {1};
        small_shape.insert(small_shape.end(), input_shape.dims.begin(),
                           input_shape.dims.end());
        uint32_t small_value_id =
            add_internal_dynamic_tensor<float>(subgraph, small_shape);
        subgraph.AddExpandDims({0}, input_id, small_value_id);

        // Create a multi-element propagated constant (IS_ZERO or IS_ONE) with a
        // static shape that broadcasts the leading dimension of `small`.
        std::vector<size_t> broadcast_shape = small_shape;
        broadcast_shape[0] = 2;
        extra_input_tensor = add_input_tensor<float>(
            rng, subgraph, broadcast_shape, extra_external_value_id);

        uint32_t static_zero_id;
        std::tie(static_zero_tensor, static_zero_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 0.0, 0.0);
        uint32_t mul_zero_id =
            add_internal_dynamic_tensor<float>(subgraph, broadcast_shape);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           extra_external_value_id, static_zero_id,
                           mul_zero_id);

        uint32_t const_value_id =
            add_internal_dynamic_tensor<float>(subgraph, broadcast_shape);
        subgraph.AddReshape(broadcast_shape, mul_zero_id, const_value_id);

        if (rng() % 2) {
          uint32_t static_one_id;
          std::tie(static_one_tensor, static_one_id) =
              add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 1.0, 1.0);
          uint32_t const_one_id =
              add_internal_dynamic_tensor<float>(subgraph, broadcast_shape);
          subgraph.AddBinary(xnn_binary_add, /*params=*/nullptr, const_value_id,
                             static_one_id, const_one_id);
          const_value_id = const_one_id;
        }

        const xnn_binary_operator op =
            (rng() % 2) ? xnn_binary_maximum : xnn_binary_minimum;
        auto inputs = random_swap(rng, small_value_id, const_value_id);
        subgraph.AddBinary(op, /*params=*/nullptr, inputs.first, inputs.second,
                           output_id);
      },
      /*expected_size_diff=*/0,
      /*expected_node_type_counts=*/{{xnn_node_type_unary_elementwise, 0}});
}

TEST(RewriteClamps, DoesNotRewriteDynamicShapePropagatedConstToClamp) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ReplicableRandomDevice rng;

  const std::vector<size_t> initial_shape = {1};
  const std::vector<size_t> resized_shape = {4};
  DatatypeGenerator<float> generator(-1.0f, 1.0f);

  for (xnn_binary_operator op : {xnn_binary_maximum, xnn_binary_minimum}) {
    Tensor<float> small_input(initial_shape, xnnpack::XnnExtraBytes);
    small_input.generate([&]() { return generator(rng); });
    Tensor<float> x_input(resized_shape, xnnpack::XnnExtraBytes);
    x_input.generate([&]() { return generator(rng); });

    SubgraphTester subgraph(num_external_values);
    subgraph.AddInputTensor(initial_shape, xnn_datatype_fp32, input_id)
        .AddInputTensor(initial_shape, xnn_datatype_fp32,
                        extra_external_value_id)
        .AddOutputTensor(resized_shape.size(), xnn_datatype_fp32, output_id);

    Tensor<float> static_zero_tensor;
    uint32_t static_zero_id;
    std::tie(static_zero_tensor, static_zero_id) =
        add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 0.0, 0.0);
    uint32_t dynamic_zero_id =
        add_internal_dynamic_tensor<float>(subgraph, initial_shape);
    subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                       extra_external_value_id, static_zero_id,
                       dynamic_zero_id);

    auto inputs = random_swap(rng, dynamic_zero_id, input_id);
    subgraph.AddBinary(op, /*params=*/nullptr, inputs.first, inputs.second,
                       output_id);

    auto run = [&](uint32_t flags) {
      EXPECT_EQ(subgraph.CreateRuntime(/*threadpool=*/nullptr, flags),
                xnn_status_success);
      subgraph
          .ReshapeExternalTensor(initial_shape, small_input.base(), input_id)
          .ReshapeExternalTensor(resized_shape, x_input.base(),
                                 extra_external_value_id)
          .ReshapeRuntime();
      EXPECT_EQ(subgraph.Status(), xnn_status_success);
      Tensor<float> output(subgraph.GetExternalTensorShape(output_id));
      subgraph.SetupExternalTensor(output.base(), output_id)
          .SetupRuntime()
          .InvokeRuntime();
      return output;
    };

    Tensor<float> expected =
        run(xnn_test_runtime_flags() | XNN_FLAG_NO_OPERATOR_FUSION);
    Tensor<float> output = run(xnn_test_runtime_flags());

    for (int k = 0; k < subgraph.NumNodes(); k++) {
      ASSERT_NE(subgraph.Node(k)->type, xnn_node_type_unary_elementwise);
    }
    ASSERT_EQ(output.extents(), resized_shape);
    ASSERT_THAT(output, testing::ElementsAreArray(expected));
  }
}

class RewriteArithmeticTest : public ::testing::TestWithParam<int> {};

TEST_P(RewriteArithmeticTest, DISABLED_ElidesNoOpStaticShapeMul) {
  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │ n0: Static Reshape │  v3: FP32[5, 7, 4]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (shape=[5, 7, 4])  │ ───────────────────▶ │    (multiply, FP32)    │ ──▶ │                 │
  // └───────────────────┘     └────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                                                                         ▲
  //                                                                         │
  //                                                                         │
  //                                                                       ┌────────────────────────┐
  //                                                                       │  v4: FP32: [1.000000]  │
  //                                                                       └────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────┐     ┌───────────────────┐
  // │ v0: FP32[5, 7, 4] │     │ n0: Static Reshape │     │ v1: FP32[5, 7, 4] │
  // │                   │ ──▶ │ (shape=[5, 7, 4])  │ ──▶ │  , static shape   │
  // └───────────────────┘     └────────────────────┘     └───────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_one_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input so that its shape is static.
        uint32_t reshaped_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, input_id,
                            reshaped_input_value_id);

        // Add a scalar static tensor with the value `1.0`.
        uint32_t static_one_value_id;
        std::tie(static_one_tensor, static_one_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 1.0, 1.0);

        // Add the binary `multiply` op with the constant 1.0.
        auto inputs =
            random_swap(rng, static_one_value_id, reshaped_input_value_id);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/-1,
      /*expected_node_type_counts=*/
      {{xnn_node_type_static_reshape, 1},
       {xnn_node_type_binary_elementwise, 0}});
}

TEST_P(RewriteArithmeticTest, DoesNotElidesNoOpDynamicShapeMul) {
  // Before:
  // ┌───────────────────┐     ┌────────────────────────┐     ┌────────────────┐
  // │ v0: FP32[5, 7, 4] │     │ n0: Binary Elementwise │     │ v1: FP32: [??] │
  // │                   │ ──▶ │    (multiply, FP32)    │ ──▶ │                │
  // └───────────────────┘     └────────────────────────┘     └────────────────┘
  //                             ▲
  //                             │
  //                             │
  //                           ┌────────────────────────┐
  //                           │  v3: FP32: [1.000000]  │
  //                           └────────────────────────┘
  //
  // After: same

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_one_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add a scalar static tensor with the value `1.0`.
        uint32_t static_one_value_id;
        std::tie(static_one_tensor, static_one_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{1}, 1.0, 1.0);

        // Add the binary `multiply` op with the constant 1.0.
        auto inputs = random_swap(rng, static_one_value_id, input_id);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteArithmeticTest, DISABLED_ElidesNoOpStaticShapeDiv) {
  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[5, 7, 4] │     │ n0: Static Reshape │  v3: FP32[5, 7, 4]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (shape=[5, 7, 4])  │ ───────────────────▶ │     (divide, FP32)     │ ──▶ │                 │
  // └───────────────────┘     └────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                                                                         ▲
  //                                                                         │
  //                                                                         │
  //                                                                       ┌────────────────────────┐
  //                                                                       │  v4: FP32: [1.000000]  │
  //                                                                       └────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────┐     ┌────────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │     │ v1: FP32[9, 4, 3], │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ──▶ │    static shape    │
  // └───────────────────┘     └────────────────────┘     └────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_one_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input so that its shape is static.
        uint32_t reshaped_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, input_id,
                            reshaped_input_value_id);

        // Add a scalar static tensor with the value `1.0`.
        uint32_t static_one_value_id;
        std::tie(static_one_tensor, static_one_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 1.0, 1.0);

        // Add the binary `divide` op by the constant 1.0.
        subgraph.AddBinary(xnn_binary_divide, /*params=*/nullptr,
                           reshaped_input_value_id, static_one_value_id,
                           output_id);
      },
      /*expected_size_diff=*/-1,
      /*expected_node_type_counts=*/
      {{xnn_node_type_static_reshape, 1},
       {xnn_node_type_binary_elementwise, 0}});
}

TEST_P(RewriteArithmeticTest, DoesNotElidesNoOpDynamicShapeDiv) {
  // Before:
  // ┌───────────────────┐     ┌────────────────────────┐     ┌────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Binary Elementwise │     │ v1: FP32: [??] │
  // │                   │ ──▶ │     (divide, FP32)     │ ──▶ │                │
  // └───────────────────┘     └────────────────────────┘     └────────────────┘
  //                             ▲
  //                             │
  //                             │
  //                           ┌────────────────────────┐
  //                           │  v3: FP32: [1.000000]  │
  //                           └────────────────────────┘
  //
  // After: same

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_one_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add a scalar static tensor with the value `1.0`.
        uint32_t static_one_value_id;
        std::tie(static_one_tensor, static_one_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{1}, 1.0, 1.0);

        // Add the binary `divide` op by the constant 1.0.
        subgraph.AddBinary(xnn_binary_divide, /*params=*/nullptr, input_id,
                           static_one_value_id, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteArithmeticTest, DISABLED_ElidesNoOpStaticShapeAdd) {
  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │  v3: FP32[9, 4, 3]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ───────────────────▶ │      (add, FP32)       │ ──▶ │                 │
  // └───────────────────┘     └────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                                                                         ▲
  //                                                                         │
  //                                                                         │
  //                                                                       ┌────────────────────────┐
  //                                                                       │  v4: FP32: [0.000000]  │
  //                                                                       └────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────┐     ┌────────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │     │ v1: FP32[9, 4, 3], │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ──▶ │    static shape    │
  // └───────────────────┘     └────────────────────┘     └────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_zero_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input so that its shape is static.
        uint32_t reshaped_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, input_id,
                            reshaped_input_value_id);

        // Add a scalar static tensor with the value `0.0`.
        uint32_t static_zero_value_id;
        std::tie(static_zero_tensor, static_zero_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 0.0, 0.0);

        // Add the binary `add` op with the constant 0.0.
        auto inputs =
            random_swap(rng, static_zero_value_id, reshaped_input_value_id);
        subgraph.AddBinary(xnn_binary_add, /*params=*/nullptr, inputs.first,
                           inputs.second, output_id);
      },
      /*expected_size_diff=*/-1,
      /*expected_node_type_counts=*/
      {{xnn_node_type_static_reshape, 1},
       {xnn_node_type_binary_elementwise, 0}});
}

TEST_P(RewriteArithmeticTest, DoesNotElideNoOpBroadcastingStaticShapeAdd) {
  //                               ┌──────────────────────────┐
  //                               │    000: FP32[3, 9, 9]    │
  //                               └──────────────────────────┘
  //                                 │
  //                                 │
  //                                 ▼
  //                               ┌──────────────────────────┐
  //                               │   #000: Static Reshape   │
  //                               │    (shape=[3, 9, 9])     │
  //                               └──────────────────────────┘
  //                                 │
  //                                 │ v003: FP32[3, 9, 9]
  //                                 ▼
  // ┌───────────────────────┐     ┌──────────────────────────┐
  // │ 004: FP32: [0.000000] │     │ #001: Binary Elementwise │
  // │                       │ ──▶ │       (add, FP32)        │
  // └───────────────────────┘     └──────────────────────────┘
  //                                 │
  //                                 │
  //                                 ▼
  //                               ┌──────────────────────────┐
  //                               │     001: FP32: [???]     │
  //                               └──────────────────────────┘

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_zero_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input so that its shape is static.
        uint32_t reshaped_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, input_id,
                            reshaped_input_value_id);

        // Add a scalar static tensor with the value `0.0`.
        uint32_t static_zero_value_id;

        std::vector<size_t> static_zero_tensor_shape(
            input_shape.dims.size() + 1, 1);
        std::tie(static_zero_tensor, static_zero_value_id) =
            add_static_tensor<float>(
                rng, subgraph, /*shape=*/static_zero_tensor_shape, 0.0, 0.0);

        // Add the binary `add` op with the constant 0.0.
        auto inputs =
            random_swap(rng, static_zero_value_id, reshaped_input_value_id);
        subgraph.AddBinary(xnn_binary_add, /*params=*/nullptr, inputs.first,
                           inputs.second, output_id);
      },
      /*expected_size_diff=*/0,
      /*expected_node_type_counts=*/
      {{xnn_node_type_static_reshape, 1},
       {xnn_node_type_binary_elementwise, 1}});
}


TEST_P(RewriteArithmeticTest, DoesNotElidesNoOpDynamicShapeAdd) {
  // Before:
  // ┌───────────────────┐     ┌────────────────────────┐     ┌────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Binary Elementwise │     │ v1: FP32: [??] │
  // │                   │ ──▶ │      (add, FP32)       │ ──▶ │                │
  // └───────────────────┘     └────────────────────────┘     └────────────────┘
  //                             ▲
  //                             │
  //                             │
  //                           ┌────────────────────────┐
  //                           │  v3: FP32: [0.000000]  │
  //                           └────────────────────────┘
  //
  // After: same

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_zero_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add a scalar static tensor with the value `0.0`.
        uint32_t static_zero_value_id;
        std::tie(static_zero_tensor, static_zero_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{1}, 0.0, 0.0);

        // Add the binary `add` op with the constant 0.0.
        auto inputs = random_swap(rng, static_zero_value_id, input_id);
        subgraph.AddBinary(xnn_binary_add, /*params=*/nullptr, inputs.first,
                           inputs.second, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteArithmeticTest, DISABLED_ElidesNoOpStaticShapeSub) {
  // clang-format off
  // Before:
  // ┌───────────────────┐     ┌────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │  v3: FP32[9, 4, 3]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ───────────────────▶ │    (subtract, FP32)    │ ──▶ │                 │
  // └───────────────────┘     └────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                                                                         ▲
  //                                                                         │
  //                                                                         │
  //                                                                       ┌────────────────────────┐
  //                                                                       │  v4: FP32: [0.000000]  │
  //                                                                       └────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────┐     ┌────────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │     │ v1: FP32[9, 4, 3], │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ──▶ │    static shape    │
  // └───────────────────┘     └────────────────────┘     └────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_zero_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input so that its shape is static.
        uint32_t reshaped_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, input_id,
                            reshaped_input_value_id);

        // Add a scalar static tensor with the value `0.0`.
        uint32_t static_zero_value_id;
        std::tie(static_zero_tensor, static_zero_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 0.0, 0.0);

        // Add the binary `subtract` op with the constant 0.0.
        subgraph.AddBinary(xnn_binary_subtract, /*params=*/nullptr,
                           reshaped_input_value_id, static_zero_value_id,
                           output_id);
      },
      /*expected_size_diff=*/-1,
      /*expected_node_type_counts=*/
      {{xnn_node_type_static_reshape, 1},
       {xnn_node_type_binary_elementwise, 0}});
}

TEST_P(RewriteArithmeticTest, DoesNotElidesNoOpDynamicShapeSub) {
  // Before:
  // ┌───────────────────┐     ┌────────────────────────┐     ┌────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Binary Elementwise │     │ v1: FP32: [??] │
  // │                   │ ──▶ │    (subtract, FP32)    │ ──▶ │                │
  // └───────────────────┘     └────────────────────────┘     └────────────────┘
  //                             ▲
  //                             │
  //                             │
  //                           ┌────────────────────────┐
  //                           │ v3: FP32: [0.000000],  │
  //                           │       const 0.0        │
  //                           └────────────────────────┘
  //
  // After: same

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_zero_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add a scalar static tensor with the value `0.0`.
        uint32_t static_zero_value_id;
        std::tie(static_zero_tensor, static_zero_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{1}, 0.0, 0.0);

        // Add the binary `subtract` op with the constant 0.0.
        subgraph.AddBinary(xnn_binary_subtract, /*params=*/nullptr, input_id,
                           static_zero_value_id, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteArithmeticTest, DISABLED_RewritesZeroMinusXToNegX) {
  // Before:
  // ┌───────────────────┐     ┌────────────────────────┐     ┌────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Binary Elementwise │     │ v1: FP32: [??] │
  // │                   │ ──▶ │    (subtract, FP32)    │ ──▶ │                │
  // └───────────────────┘     └────────────────────────┘     └────────────────┘
  //                             ▲
  //                             │
  //                             │
  //                           ┌────────────────────────┐
  //                           │  v3: FP32: [0.000000]  │
  //                           └────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌───────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Unary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │    (negate, FP32)     │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────┘     └─────────────────┘

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_zero_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add a scalar static tensor with the value `0.0`.
        uint32_t static_zero_value_id;
        std::tie(static_zero_tensor, static_zero_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{1}, 0.0, 0.0);

        // Add the binary `sub` op with the constant 0.0.
        subgraph.AddBinary(xnn_binary_subtract, /*params=*/nullptr,
                           static_zero_value_id, input_id, output_id);
      },
      /*expected_size_diff=*/0,
      /*expected_node_type_counts=*/
      {{xnn_node_type_binary_elementwise, 0},
       {xnn_node_type_unary_elementwise, 1}});
}

TEST_P(RewriteArithmeticTest, DISABLED_ElidesNoOpChainOfStaticShapeMulZeroAdd) {
  // clang-format off
  // Before:
  //                                                  v3: FP32[9, 4, 3]
  //                             ┌───────────────────────────────────────────────────────────────────────────────────────────┐
  //                             │                                                                                           ▼
  // ┌───────────────────┐     ┌────────────────────┐                      ┌────────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │  v3: FP32[9, 4, 3]   │ n1: Binary Elementwise │  v5: FP32[9, 4, 3]   │ n2: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ───────────────────▶ │    (multiply, FP32)    │ ───────────────────▶ │      (add, FP32)       │ ──▶ │                 │
  // └───────────────────┘     └────────────────────┘                      └────────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                                                                         ▲
  //                                                                         │
  //                                                                         │
  //                                                                       ┌────────────────────────┐
  //                                                                       │  v4: FP32: [0.000000]  │
  //                                                                       └────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────┐     ┌────────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │     │ v1: FP32[9, 4, 3], │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ──▶ │    static shape    │
  // └───────────────────┘     └────────────────────┘     └────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_zero_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input so that its shape is static.
        uint32_t reshaped_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, input_id,
                            reshaped_input_value_id);

        // Add a scalar static tensor with the value `0.0`.
        uint32_t static_zero_value_id;
        std::tie(static_zero_tensor, static_zero_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 0.0, 0.0);

        // Add the binary `multiply` op with the constant 0.0.
        uint32_t dynamic_zero_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        auto inputs =
            random_swap(rng, static_zero_value_id, reshaped_input_value_id);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           inputs.first, inputs.second, dynamic_zero_value_id);

        // Add the binary `add` op with the input and the dynamic zero value.
        inputs =
            random_swap(rng, dynamic_zero_value_id, reshaped_input_value_id);
        subgraph.AddBinary(xnn_binary_add, /*params=*/nullptr, inputs.first,
                           inputs.second, output_id);
      },
      /*expected_size_diff=*/-2,
      /*expected_node_type_counts=*/
      {{xnn_node_type_static_reshape, 1},
       {xnn_node_type_binary_elementwise, 0}});
}

TEST_P(RewriteArithmeticTest, DoesNotElidesNoOpChainOfDynamicShapeMulZeroAdd) {
  // clang-format off
  // Before:
  //   ┌─────────────────────────────────────────────────────────────────────────┐
  //   │                                                                         ▼
  // ┌───────────────────┐     ┌────────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Binary Elementwise │  v4: FP32[9, 4, 3]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │    (multiply, FP32)    │ ───────────────────▶ │      (add, FP32)       │ ──▶ │                 │
  // └───────────────────┘     └────────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                             ▲
  //                             │
  //                             │
  //                           ┌────────────────────────┐
  //                           │  v3: FP32: [0.000000]  │
  //                           └────────────────────────┘
  //
  // After: same
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_zero_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add a scalar static tensor with the value `0.0`.
        uint32_t static_zero_value_id;
        std::tie(static_zero_tensor, static_zero_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{1}, 0.0, 0.0);

        // Add the binary `multiply` op with the constant 0.0.
        uint32_t dynamic_zero_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        auto inputs = random_swap(rng, static_zero_value_id, input_id);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           inputs.first, inputs.second, dynamic_zero_value_id);

        // Add the binary `add` op with the input and the dynamic zero value.
        inputs = random_swap(rng, dynamic_zero_value_id, input_id);
        subgraph.AddBinary(xnn_binary_add, /*params=*/nullptr, inputs.first,
                           inputs.second, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteArithmeticTest, DISABLED_ElidesNoOpChainOfStaticShapeDivOneMul) {
  // clang-format off
  // Before:
  //                                                                                                                                                 v6: FP32[9, 4, 3]
  //                                                                                                                        ┌───────────────────────────────────────────────┐
  //                                                                                                                        │                                               ▼
  // ┌───────────────────┐     ┌────────────────────┐                      ┌───────────────────────┐                      ┌────────────────────────┐                      ┌────────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │  v3: FP32[9, 4, 3]   │ n1: Unary Elementwise │  v5: FP32[9, 4, 3]   │ n2: Binary Elementwise │  v6: FP32[9, 4, 3]   │ n3: Binary Elementwise │  v7: FP32[9, 4, 3]   │ n4: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ───────────────────▶ │      (abs, FP32)      │ ───────────────────▶ │      (add, FP32)       │ ───────────────────▶ │     (divide, FP32)     │ ───────────────────▶ │    (multiply, FP32)    │ ──▶ │                 │
  // └───────────────────┘     └────────────────────┘                      └───────────────────────┘                      └────────────────────────┘                      └────────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //                             │                                                                                          ▲                                                                                               ▲
  //                             │                                                                                          │                                                                                               │ v3: FP32[9, 4, 3]
  //                             │                                                                                          │                                                                                               │
  //                             │                                                                                        ┌────────────────────────┐                                                                        │
  //                             │                                                                                        │  v4: FP32: [1.000000]  │                                                                        │
  //                             │                                                                                        └────────────────────────┘                                                                        │
  //                             │                                                                                                                                                                                          │
  //                             └──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  //
  // After:
  // ┌───────────────────┐     ┌────────────────────┐     ┌────────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Static Reshape │     │ v1: FP32[9, 4, 3], │
  // │                   │ ──▶ │ (shape=[9, 4, 3])  │ ──▶ │    static shape    │
  // └───────────────────┘     └────────────────────┘     └────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_one_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Reshape the input so that its shape is static.
        uint32_t reshaped_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddReshape(input_shape.dims, input_id,
                            reshaped_input_value_id);

        // Add a scalar static tensor with the value `1.0`.
        uint32_t static_one_value_id;
        std::tie(static_one_tensor, static_one_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 1.0, 1.0);

        // Add the static `1.0` to the absolute value of the inputs to make sure
        // they are non-negative
        uint32_t abs_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        uint32_t shifted_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_abs, /*params=*/nullptr,
                          reshaped_input_value_id, abs_value_id);
        auto inputs = random_swap(rng, abs_value_id, static_one_value_id);
        subgraph.AddAddition(inputs.first, inputs.second, shifted_value_id);

        // Add the binary `div(x, x)` op.
        uint32_t dynamic_one_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddBinary(xnn_binary_divide, /*params=*/nullptr,
                           shifted_value_id, shifted_value_id,
                           dynamic_one_value_id);

        // Add the binary `mul` op with the input and the dynamic one value.
        inputs =
            random_swap(rng, dynamic_one_value_id, reshaped_input_value_id);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/-4,
      /*expected_node_type_counts=*/
      {{xnn_node_type_static_reshape, 1},
       {xnn_node_type_binary_elementwise, 0},
       {xnn_node_type_unary_elementwise, 0}});
}

TEST_P(RewriteArithmeticTest, DISABLED_ElidesNoOpChainOfMarkedStaticShapeDivOneMul) {
  // clang-format off
  // Before:
  //                                ┌────────────────────────┐
  //                                │   v0: FP32[1, 6, 8],   │
  // ┌───────────────────────────── │      static shape      │
  // │                              └────────────────────────┘
  // │                                │
  // │                                │
  // │                                ▼
  // │                              ┌────────────────────────┐
  // │                              │ n0: Unary Elementwise  │
  // │                              │      (abs, FP32)       │
  // │                              └────────────────────────┘
  // │                                │
  // │                                │ v4: FP32[1, 6, 8]
  // │                                ▼
  // │  ┌─────────────────────┐     ┌────────────────────────┐
  // │  │ v3: FP32: 1.000000, │     │ n1: Binary Elementwise │
  // │  │      const 1.0      │ ──▶ │      (add, FP32)       │ ─┐
  // │  └─────────────────────┘     └────────────────────────┘  │
  // │                                │                         │
  // │                                │ v5: FP32[1, 6, 8]       │ v5: FP32[1, 6, 8]
  // │                                ▼                         │
  // │                              ┌────────────────────────┐  │
  // │                              │ n2: Binary Elementwise │  │
  // │                              │     (divide, FP32)     │ ◀┘
  // │                              └────────────────────────┘
  // │                                │
  // │                                │ v6: FP32[1, 6, 8]
  // │                                ▼
  // │                              ┌────────────────────────┐
  // │                              │ n3: Binary Elementwise │
  // └────────────────────────────▶ │    (multiply, FP32)    │
  //                                └────────────────────────┘
  //                                  │
  //                                  │
  //                                  ▼
  //                                ┌────────────────────────┐
  //                                │    v1: FP32: [???],    │
  //                                │      static shape      │
  //                                └────────────────────────┘
  //
  // After:
  // ┌────────────────────┐     ┌──────────┐     ┌────────────────────┐
  // │ v0: FP32[1, 6, 8], │     │ n0: Copy │     │ v1: FP32[1, 6, 8], │
  // │    static shape    │ ──▶ │          │ ──▶ │    static shape    │
  // └────────────────────┘     └──────────┘     └────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_one_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);
        subgraph.MutableValue(input_id)->flags |=
            XNN_VALUE_FLAG_SHAPE_IS_STATIC;

        // Add a scalar static tensor with the value `1.0`.
        uint32_t static_one_value_id;
        std::tie(static_one_tensor, static_one_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{}, 1.0, 1.0);

        // Add the static `1.0` to the absolute value of the inputs to make sure
        // they are non-negative
        uint32_t abs_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        uint32_t shifted_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_abs, /*params=*/nullptr, input_id,
                          abs_value_id);
        auto inputs = random_swap(rng, abs_value_id, static_one_value_id);
        subgraph.AddAddition(inputs.first, inputs.second, shifted_value_id);

        // Add the binary `div(x, x)` op.
        uint32_t dynamic_one_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddBinary(xnn_binary_divide, /*params=*/nullptr,
                           shifted_value_id, shifted_value_id,
                           dynamic_one_value_id);

        // Add the binary `mul` op with the input and the dynamic one value.
        inputs = random_swap(rng, dynamic_one_value_id, input_id);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/-3,
      /*expected_node_type_counts=*/
      {{xnn_node_type_binary_elementwise, 0},
       {xnn_node_type_unary_elementwise, 0}});
}

TEST_P(RewriteArithmeticTest, DoesNotElidesNoOpChainOfDynamicShapeDivOneMul) {
  // clang-format off
  // Before:
  //                                                                                                     v5: FP32[9, 4, 3]
  //                                                                            ┌───────────────────────────────────────────────┐
  //                                                                            │                                               ▼
  // ┌───────────────────┐     ┌───────────────────────┐                      ┌────────────────────────┐                      ┌────────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Unary Elementwise │  v4: FP32[9, 4, 3]   │ n1: Binary Elementwise │  v5: FP32[9, 4, 3]   │ n2: Binary Elementwise │  v6: FP32[9, 4, 3]   │ n3: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │      (abs, FP32)      │ ───────────────────▶ │      (add, FP32)       │ ───────────────────▶ │     (divide, FP32)     │ ───────────────────▶ │    (multiply, FP32)    │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────┘                      └────────────────────────┘                      └────────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //   │                                                                        ▲                                                                                               ▲
  //   │                                                                        │                                                                                               │
  //   │                                                                        │                                                                                               │
  //   │                                                                      ┌────────────────────────┐                                                                        │
  //   │                                                                      │  v3: FP32: [1.000000]  │                                                                        │
  //   │                                                                      └────────────────────────┘                                                                        │
  //   │                                                                                                                                                                        │
  //   └────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  //
  // After: same
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_one_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Add a scalar static tensor with the value `1.0`.
        uint32_t static_one_value_id;
        std::tie(static_one_tensor, static_one_value_id) =
            add_static_tensor<float>(rng, subgraph, /*shape=*/{1}, 1.0, 1.0);

        // Add the static `1.0` to the absolute value of the inputs to make sure
        // they are non-negative
        uint32_t abs_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        uint32_t shifted_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_abs, /*params=*/nullptr, input_id,
                          abs_value_id);
        auto inputs = random_swap(rng, abs_value_id, static_one_value_id);
        subgraph.AddAddition(inputs.first, inputs.second, shifted_value_id);

        // Add the binary `div(x, x)` op.
        uint32_t dynamic_one_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddBinary(xnn_binary_divide, /*params=*/nullptr,
                           shifted_value_id, shifted_value_id,
                           dynamic_one_value_id);

        // Add the binary `mul` op with the input and the dynamic one value.
        inputs = random_swap(rng, dynamic_one_value_id, input_id);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/0);
}

TEST_P(RewriteArithmeticTest, DISABLED_RewritesAddOfNegValue) {
  // clang-format off
  // Before:
  //   ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  //   │                                                                                                                       ▼
  // ┌───────────────────┐     ┌───────────────────────┐                      ┌───────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Unary Elementwise │  v3: FP32[9, 4, 3]   │ n1: Unary Elementwise │  v4: FP32[9, 4, 3]   │ n2: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │      (exp, FP32)      │ ───────────────────▶ │    (negate, FP32)     │ ───────────────────▶ │      (add, FP32)       │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────┘                      └───────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //
  // After:
  //   ┌────────────────────────────────────────────────────────────────────────┐
  //   │                                                                        ▼
  // ┌───────────────────┐     ┌───────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Unary Elementwise │  v3: FP32[9, 4, 3]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │      (exp, FP32)      │ ───────────────────▶ │    (subtract, FP32)    │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────┘                      └────────────────────────┘     └─────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        uint32_t exp_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_exp, /*params=*/nullptr, input_id,
                          exp_value_id);

        uint32_t neg_exp_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_negate, /*params=*/nullptr, exp_value_id,
                          neg_exp_value_id);

        // Add the negated value to the original input.
        auto inputs = random_swap(rng, neg_exp_value_id, input_id);
        subgraph.AddBinary(xnn_binary_add, /*params=*/nullptr, inputs.first,
                           inputs.second, output_id);
      },
      /*expected_size_diff=*/-1,
      /*expected_node_type_counts=*/
      {{xnn_node_type_binary_elementwise, 1},
       {xnn_node_type_unary_elementwise, 1}});
}

TEST_P(RewriteArithmeticTest, DISABLED_RewritesSubOfNegValue) {
  // clang-format off
  // Before:
  //   ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
  //   │                                                                                                                       ▼
  // ┌───────────────────┐     ┌───────────────────────┐                      ┌───────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Unary Elementwise │  v3: FP32[9, 4, 3]   │ n1: Unary Elementwise │  v4: FP32[9, 4, 3]   │ n2: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │      (exp, FP32)      │ ───────────────────▶ │    (negate, FP32)     │ ───────────────────▶ │    (subtract, FP32)    │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────┘                      └───────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //
  // After:
  //   ┌────────────────────────────────────────────────────────────────────────┐
  //   │                                                                        ▼
  // ┌───────────────────┐     ┌───────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Unary Elementwise │  v3: FP32[9, 4, 3]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │      (exp, FP32)      │ ───────────────────▶ │      (add, FP32)       │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────┘                      └────────────────────────┘     └─────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        uint32_t exp_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_exp, /*params=*/nullptr, input_id,
                          exp_value_id);

        uint32_t neg_exp_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_negate, /*params=*/nullptr, exp_value_id,
                          neg_exp_value_id);

        // Subgract the negated value from the original input.
        subgraph.AddBinary(xnn_binary_subtract, /*params=*/nullptr, input_id,
                           neg_exp_value_id, output_id);
      },
      /*expected_size_diff=*/-1,
      /*expected_node_type_counts=*/
      {{xnn_node_type_binary_elementwise, 1},
       {xnn_node_type_unary_elementwise, 1}});
}

TEST_P(RewriteArithmeticTest, DISABLED_RewritesMulOfNegValues) {
  // clang-format off
  // Before:
  // ┌───────────────────────┐                      ┌───────────────────────┐                      ┌───────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │   v0: FP32[9, 4, 3]   │                      │ n0: Unary Elementwise │  v3: FP32[9, 4, 3]   │ n1: Unary Elementwise │  v4: FP32[9, 4, 3]   │ n3: Binary Elementwise │     │ v1: FP32: [???] │
  // │                       │ ───────────────────▶ │      (exp, FP32)      │ ───────────────────▶ │    (negate, FP32)     │ ───────────────────▶ │    (multiply, FP32)    │ ──▶ │                 │
  // └───────────────────────┘                      └───────────────────────┘                      └───────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //   │                                                                                                                                            ▲
  //   │                                                                                                                                            │
  //   ▼                                                                                                                                            │
  // ┌───────────────────────┐                                                                                                                      │
  // │ n2: Unary Elementwise │  v5: FP32[9, 4, 3]                                                                                                   │
  // │    (negate, FP32)     │ ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  // └───────────────────────┘
  //
  // After:
  //   ┌────────────────────────────────────────────────────────────────────────┐
  //   │                                                                        ▼
  // ┌───────────────────┐     ┌───────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Unary Elementwise │  v3: FP32[9, 4, 3]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │      (exp, FP32)      │ ───────────────────▶ │    (multiply, FP32)    │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────┘                      └────────────────────────┘     └─────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        uint32_t exp_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_exp, /*params=*/nullptr, input_id,
                          exp_value_id);

        uint32_t neg_exp_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_negate, /*params=*/nullptr, exp_value_id,
                          neg_exp_value_id);

        uint32_t neg_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_negate, /*params=*/nullptr, input_id,
                          neg_input_value_id);

        // Multiply the two negated values.
        auto inputs = random_swap(rng, neg_exp_value_id, neg_input_value_id);
        subgraph.AddBinary(xnn_binary_multiply, /*params=*/nullptr,
                           inputs.first, inputs.second, output_id);
      },
      /*expected_size_diff=*/-2,
      /*expected_node_type_counts=*/
      {{xnn_node_type_binary_elementwise, 1},
       {xnn_node_type_unary_elementwise, 1}});
}

TEST_P(RewriteArithmeticTest, DISABLED_RewritesDivOfNegValues) {
  // clang-format off
  // Before:
  // ┌───────────────────────┐                      ┌───────────────────────┐                      ┌───────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │   v0: FP32[9, 4, 3]   │                      │ n0: Unary Elementwise │  v3: FP32[9, 4, 3]   │ n1: Unary Elementwise │  v4: FP32[9, 4, 3]   │ n3: Binary Elementwise │     │ v1: FP32: [???] │
  // │                       │ ───────────────────▶ │      (exp, FP32)      │ ───────────────────▶ │    (negate, FP32)     │ ───────────────────▶ │     (divide, FP32)     │ ──▶ │                 │
  // └───────────────────────┘                      └───────────────────────┘                      └───────────────────────┘                      └────────────────────────┘     └─────────────────┘
  //   │                                                                                                                                            ▲
  //   │                                                                                                                                            │
  //   ▼                                                                                                                                            │
  // ┌───────────────────────┐                                                                                                                      │
  // │ n2: Unary Elementwise │  v5: FP32[9, 4, 3]                                                                                                   │
  // │    (negate, FP32)     │ ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  // └───────────────────────┘
  //
  // After:
  //   ┌────────────────────────────────────────────────────────────────────────┐
  //   │                                                                        ▼
  // ┌───────────────────┐     ┌───────────────────────┐                      ┌────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[9, 4, 3] │     │ n0: Unary Elementwise │  v3: FP32[9, 4, 3]   │ n1: Binary Elementwise │     │ v1: FP32: [???] │
  // │                   │ ──▶ │      (exp, FP32)      │ ───────────────────▶ │     (divide, FP32)     │ ──▶ │                 │
  // └───────────────────┘     └───────────────────────┘                      └────────────────────────┘     └─────────────────┘
  // clang-format on

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        uint32_t exp_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_exp, /*params=*/nullptr, input_id,
                          exp_value_id);

        uint32_t neg_exp_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_negate, /*params=*/nullptr, exp_value_id,
                          neg_exp_value_id);

        uint32_t neg_input_value_id =
            add_internal_dynamic_tensor<float>(subgraph, input_shape);
        subgraph.AddUnary(xnn_unary_negate, /*params=*/nullptr, input_id,
                          neg_input_value_id);

        // Divide the two negated values.
        subgraph.AddBinary(xnn_binary_divide, /*params=*/nullptr,
                           neg_input_value_id, neg_exp_value_id, output_id);
      },
      /*expected_size_diff=*/-2,
      /*expected_node_type_counts=*/
      {{xnn_node_type_binary_elementwise, 1},
       {xnn_node_type_unary_elementwise, 1}});
}

class RewriteGemmTest : public ::testing::TestWithParam<int> {};

TEST_P(RewriteGemmTest, RewritesGioToGoiAndElidesSpuriousTranspose) {
  // clang-format off
  // Before:
  // ┌──────────────────────┐     ┌─────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[4, 2, 6, 8] │     │   n1: Fully Connected   │     │ v1: FP32: [???] │
  // │                      │ ──▶ │ (FP32, FP32, FP32, gio) │ ──▶ │                 │
  // └──────────────────────┘     └─────────────────────────┘     └─────────────────┘
  //                                ▲
  //                                │ v4: FP32[8, 12]
  //                                │
  // ┌──────────────────────┐     ┌─────────────────────────┐
  // │   v3: FP32[12, 8]    │     │  n0: Static Transpose   │
  // │                      │ ──▶ │      (perm=[1, 0])      │
  // └──────────────────────┘     └─────────────────────────┘
  //
  // After:
  // ┌──────────────────────┐     ┌─────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[4, 2, 6, 8] │     │   n0: Fully Connected   │     │ v1: FP32: [???] │
  // │                      │ ──▶ │ (FP32, FP32, FP32, goi) │ ──▶ │                 │
  // └──────────────────────┘     └─────────────────────────┘     └─────────────────┘
  //                                ▲
  //                                │
  //                                │
  //                              ┌─────────────────────────┐
  //                              │     v3: FP32[12, 8]     │
  //                              └─────────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_weights_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Create static `goi` weights
        std::vector<size_t> weights_shape(input_shape.dims.end() - 2,
                                          input_shape.dims.end());
        weights_shape[0] *= 2;
        uint32_t static_weights_value_id;
        std::tie(static_weights_tensor, static_weights_value_id) =
            add_static_tensor<float>(rng, subgraph, weights_shape);

        // Transpose the weights to `gio`.
        std::vector<size_t> transposed_weights_shape = {weights_shape[1],
                                                        weights_shape[0]};
        uint32_t transposed_weights_value_id =
            add_internal_dynamic_tensor<float>(subgraph,
                                               transposed_weights_shape);
        subgraph.AddTranspose({1, 0}, static_weights_value_id,
                              transposed_weights_value_id);

        // Add a `fully-connected` op with the transposed static weights.
        subgraph.AddFullyConnected(input_id, transposed_weights_value_id,
                                   /*bias_id=*/XNN_INVALID_VALUE_ID, output_id,
                                   /*flags=*/XNN_FLAG_TRANSPOSE_WEIGHTS);
      },
      /*expected_size_diff=*/-1,
      /*expected_node_type_counts=*/{{xnn_node_type_static_transpose, 0}});
}

TEST_P(RewriteGemmTest, RewritesGoiToGioAndElidesSpuriousTranspose) {
  // clang-format off
  // Before:
  // ┌──────────────────────┐     ┌───────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[4, 2, 6, 8] │     │ n1: Batch Matrix Multiply │     │ v1: FP32: [???] │
  // │                      │ ──▶ │  (FP32, FP32, FP32, goi)  │ ──▶ │                 │
  // └──────────────────────┘     └───────────────────────────┘     └─────────────────┘
  //                                ▲
  //                                │ v4: FP32[1, 9, 8]
  //                                │
  // ┌──────────────────────┐     ┌───────────────────────────┐
  // │  v3: FP32[1, 8, 9]   │     │   n0: Static Transpose    │
  // │                      │ ──▶ │     (perm=[0, 2, 1])      │
  // └──────────────────────┘     └───────────────────────────┘
  //
  // After:
  // ┌──────────────────────┐     ┌───────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[4, 2, 6, 8] │     │ n0: Batch Matrix Multiply │     │ v1: FP32: [???] │
  // │                      │ ──▶ │  (FP32, FP32, FP32, gio)  │ ──▶ │                 │
  // └──────────────────────┘     └───────────────────────────┘     └─────────────────┘
  //                                ▲
  //                                │
  //                                │
  //                              ┌───────────────────────────┐
  //                              │     v3: FP32[1, 8, 9]     │
  //                              └───────────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_weights_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Create static `gio` weights
        std::vector<size_t> weights_shape = {1, input_shape.dims.back(), 9};
        uint32_t static_weights_value_id;
        std::tie(static_weights_tensor, static_weights_value_id) =
            add_static_tensor<float>(rng, subgraph, weights_shape);

        // Transpose the weights to `goi`.
        std::vector<size_t> transposed_weights_shape = {
            weights_shape[0], weights_shape[2], weights_shape[1]};
        uint32_t transposed_weights_value_id =
            add_internal_dynamic_tensor<float>(subgraph,
                                               transposed_weights_shape);
        subgraph.AddTranspose({0, 2, 1}, static_weights_value_id,
                              transposed_weights_value_id);

        // Add a `batch-matrix-multiply` op with the transposed static weights.
        subgraph.AddBatchMatrixMultiply(input_id, transposed_weights_value_id,
                                        output_id,
                                        /*flags=*/XNN_FLAG_TRANSPOSE_WEIGHTS);
      },
      /*expected_size_diff=*/-1,
      /*expected_node_type_counts=*/{{xnn_node_type_static_transpose, 0}},
      /*test_fn=*/
      [](xnn_subgraph_t subgraph) {
        const xnn_node* bmm_node = &subgraph->nodes[subgraph->num_nodes - 1];
        ASSERT_EQ(bmm_node->type, xnn_node_type_batch_matrix_multiply);
        ASSERT_EQ(bmm_node->flags & XNN_FLAG_TRANSPOSE_WEIGHTS, 0);
      });
}

TEST_P(RewriteGemmTest, RewritesGioToGoiAndKeepsNonSpuriousTranspose) {
  // clang-format off
  // Before:
  // ┌──────────────────────┐     ┌───────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[4, 2, 6, 8] │     │ n1: Batch Matrix Multiply │     │ v1: FP32: [???] │
  // │                      │ ──▶ │  (FP32, FP32, FP32, gio)  │ ──▶ │                 │
  // └──────────────────────┘     └───────────────────────────┘     └─────────────────┘
  //                                ▲
  //                                │ v4: FP32[1, 8, 12]
  //                                │
  // ┌──────────────────────┐     ┌───────────────────────────┐
  // │  v3: FP32[12, 1, 8]  │     │   n0: Static Transpose    │
  // │                      │ ──▶ │     (perm=[1, 2, 0])      │
  // └──────────────────────┘     └───────────────────────────┘
  //
  // After:
  // ┌──────────────────────┐     ┌───────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[4, 2, 6, 8] │     │ n1: Batch Matrix Multiply │     │ v1: FP32: [???] │
  // │                      │ ──▶ │  (FP32, FP32, FP32, goi)  │ ──▶ │                 │
  // └──────────────────────┘     └───────────────────────────┘     └─────────────────┘
  //                                ▲
  //                                │ v4: FP32[1, 12, 8],
  //                                │ static shape
  //                                │
  // ┌──────────────────────┐     ┌───────────────────────────┐
  // │  v3: FP32[12, 1, 8]  │     │   n0: Static Transpose    │
  // │                      │ ──▶ │     (perm=[1, 0, 2])      │
  // └──────────────────────┘     └───────────────────────────┘
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_weights_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Create static scrambled weights
        std::vector<size_t> weights_shape(input_shape.dims.end() - 3,
                                          input_shape.dims.end());
        weights_shape[0] = 2 * weights_shape[1];
        weights_shape[1] = 1;
        uint32_t static_weights_value_id;
        std::tie(static_weights_tensor, static_weights_value_id) =
            add_static_tensor<float>(rng, subgraph, weights_shape);

        // Transpose the weights to `gio`.
        std::vector<size_t> transposed_weights_shape = {
            weights_shape[1], weights_shape[2], weights_shape[0]};
        uint32_t transposed_weights_value_id =
            add_internal_dynamic_tensor<float>(subgraph,
                                               transposed_weights_shape);
        subgraph.AddTranspose({1, 2, 0}, static_weights_value_id,
                              transposed_weights_value_id);

        // Add a `batch-matrix-multiply` op with the transposed static weights.
        subgraph.AddBatchMatrixMultiply(input_id, transposed_weights_value_id,
                                        output_id);
      },
      /*expected_size_diff=*/0,
      /*expected_node_type_counts=*/{{xnn_node_type_static_transpose, 1}},
      /*test_fn=*/
      [](xnn_subgraph_t subgraph) {
        const xnn_node* bmm_node = &subgraph->nodes[subgraph->num_nodes - 1];
        ASSERT_EQ(bmm_node->type, xnn_node_type_batch_matrix_multiply);
        ASSERT_NE(bmm_node->flags & XNN_FLAG_TRANSPOSE_WEIGHTS, 0);
      });
}

TEST_P(RewriteGemmTest, DoesNotRewritesGoiToGioWithNonSpuriousTranspose) {
  // clang-format off
  // Before:
  // ┌──────────────────────┐     ┌───────────────────────────┐     ┌─────────────────┐
  // │ v0: FP32[4, 2, 6, 8] │     │ n1: Batch Matrix Multiply │     │ v1: FP32: [???] │
  // │                      │ ──▶ │  (FP32, FP32, FP32, goi)  │ ──▶ │                 │
  // └──────────────────────┘     └───────────────────────────┘     └─────────────────┘
  //                                ▲
  //                                │ v4: FP32[1, 9, 8]
  //                                │
  // ┌──────────────────────┐     ┌───────────────────────────┐
  // │  v3: FP32[8, 1, 9]   │     │   n0: Static Transpose    │
  // │                      │ ──▶ │     (perm=[1, 2, 0])      │
  // └──────────────────────┘     └───────────────────────────┘
  //
  // After: same
  // clang-format on

  // Keep static and external tensor data in this scope so that it lives for the
  // duration of the test.
  Tensor<float> static_weights_tensor;

  RewriteTestImpl(
      GetParam(),
      [&](ReplicableRandomDevice& rng, SubgraphTester& subgraph) {
        const TensorShape input_shape(&subgraph.Value(input_id)->shape);

        // Create shuffled static `gio` weights
        std::vector<size_t> weights_shape = {input_shape.dims.back(), 1, 9};
        uint32_t static_weights_value_id;
        std::tie(static_weights_tensor, static_weights_value_id) =
            add_static_tensor<float>(rng, subgraph, weights_shape);

        // Transpose the weights to `goi`.
        std::vector<size_t> transposed_weights_shape = {
            weights_shape[1], weights_shape[2], weights_shape[0]};
        uint32_t transposed_weights_value_id =
            add_internal_dynamic_tensor<float>(subgraph,
                                               transposed_weights_shape);
        subgraph.AddTranspose({1, 2, 0}, static_weights_value_id,
                              transposed_weights_value_id);

        // Add a `batch-matrix-multiply` op with the transposed static weights.
        subgraph.AddBatchMatrixMultiply(input_id, transposed_weights_value_id,
                                        output_id,
                                        /*flags=*/XNN_FLAG_TRANSPOSE_WEIGHTS);
      },
      /*expected_size_diff=*/0,
      /*expected_node_type_counts=*/{{xnn_node_type_static_transpose, 1}},
      /*test_fn=*/
      [](xnn_subgraph_t subgraph) {
        const xnn_node* bmm_node = &subgraph->nodes[subgraph->num_nodes - 1];
        ASSERT_EQ(bmm_node->type, xnn_node_type_batch_matrix_multiply);
        ASSERT_NE(bmm_node->flags & XNN_FLAG_TRANSPOSE_WEIGHTS, 0);
      });
}

struct ReduceSquaredDifferenceParams {
  xnn_reduce_operator reduce_operator = xnn_reduce_mean;
  bool add_sub = true;
  bool sub_after_reduce = false;
  bool share_sqrdiff = false;
  float sub_output_min = -INFINITY;
  float sub_output_max = INFINITY;
  uint32_t flags = 0;
  std::vector<size_t> shape;
  std::vector<int64_t> axes;
  bool expect_rewrite = true;
};

// Builds `out = sub(x, mu) + reduce(sqrdiff(x, mu))` with `mu = mean(x)` and
// checks whether the `sqrdiff` was rewritten to a `reduce_*_squared` of the
// `sub`.
void ReduceSquaredDifferenceTestImpl(size_t rank,
                                     const ReduceSquaredDifferenceParams& p) {
  ReplicableRandomDevice rng;

  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    std::vector<size_t> input_shape = p.shape;
    std::vector<int64_t> axes = p.axes;
    if (input_shape.empty()) {
      input_shape = random_shape(rng, rank);
      for (size_t i = 0; i + 1 < rank; i++) {
        if (rng() % 2) {
          axes.push_back(i);
        }
      }
      axes.push_back(rank - 1);
    }
    rank = input_shape.size();
    std::vector<size_t> reduced_shape = input_shape;
    for (int64_t axis : axes) {
      reduced_shape[axis < 0 ? axis + rank : axis] = 1;
    }

    DatatypeGenerator<float> generator(-1, 1);
    Tensor<float> input(input_shape, xnnpack::XnnExtraBytes);
    input.generate([&]() { return generator(rng); });

    SubgraphTester subgraph(num_external_values);
    subgraph.AddInputTensor(input_shape, xnn_datatype_of<float>(), input_id);
    subgraph.AddOutputTensor(rank, xnn_datatype_of<float>(), output_id);

    const uint32_t mean_id =
        add_internal_dynamic_tensor<float>(subgraph, reduced_shape);
    subgraph.AddReduce(xnn_reduce_mean, axes, input_id, mean_id,
                       XNN_FLAG_KEEP_DIMS);
    uint32_t diff_id = input_id;
    auto add_sub = [&]() {
      diff_id = add_internal_dynamic_tensor<float>(subgraph, input_shape);
      xnn_binary_params params = {p.sub_output_min, p.sub_output_max};
      subgraph.AddBinary(xnn_binary_subtract, &params, input_id, mean_id,
                         diff_id);
    };
    if (p.add_sub && !p.sub_after_reduce) {
      add_sub();
    }
    const uint32_t sqrdiff_id =
        add_internal_dynamic_tensor<float>(subgraph, input_shape);
    subgraph.AddBinary(xnn_binary_squared_difference, /*params=*/nullptr,
                       input_id, mean_id, sqrdiff_id);
    const uint32_t var_id =
        add_internal_dynamic_tensor<float>(subgraph, reduced_shape);
    subgraph.AddReduce(p.reduce_operator, axes, sqrdiff_id, var_id,
                       XNN_FLAG_KEEP_DIMS);
    if (p.add_sub && p.sub_after_reduce) {
      add_sub();
    }
    if (p.share_sqrdiff) {
      const uint32_t sum_id =
          add_internal_dynamic_tensor<float>(subgraph, input_shape);
      subgraph.AddAddition(diff_id, var_id, sum_id);
      subgraph.AddAddition(sum_id, sqrdiff_id, output_id);
    } else {
      subgraph.AddAddition(diff_id, var_id, output_id);
    }

    ASSERT_EQ(subgraph.CreateRuntime(
                  /*threadpool=*/nullptr,
                  xnn_test_runtime_flags() | XNN_FLAG_NO_OPERATOR_FUSION),
              xnn_status_success);
    subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
        .ReshapeRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);
    Tensor<float> expected(subgraph.GetExternalTensorShape(output_id));
    subgraph.SetupExternalTensor(expected.base(), output_id)
        .SetupRuntime()
        .InvokeRuntime();

    ASSERT_EQ(subgraph.CreateRuntime(/*threadpool=*/nullptr,
                                     xnn_test_runtime_flags() | p.flags),
              xnn_status_success);
    subgraph.ReshapeExternalTensor(input_shape, input.base(), input_id)
        .ReshapeRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);

    size_t num_sqrdiff = 0;
    size_t num_reduce_squared = 0;
    for (int k = 0; k < subgraph.NumNodes(); k++) {
      const xnn_node* node = subgraph.Node(k);
      num_sqrdiff += node->type == xnn_node_type_binary_elementwise &&
                     node->binary_operator == xnn_binary_squared_difference;
      num_reduce_squared += node->type == xnn_node_type_static_sum_squared ||
                            node->type == xnn_node_type_static_mean_squared;
    }
    ASSERT_EQ(num_sqrdiff, p.expect_rewrite ? 0 : 1);
    ASSERT_EQ(num_reduce_squared, p.expect_rewrite ? 1 : 0);

    Tensor<float> output(subgraph.GetExternalTensorShape(output_id));
    subgraph.SetupExternalTensor(output.base(), output_id)
        .SetupRuntime()
        .InvokeRuntime();
    ASSERT_EQ(output.extents(), expected.extents());
    for (size_t i = 0; i < expected.size(); i++) {
      ASSERT_NEAR(output.data()[i], expected.data()[i],
                  1e-5f * std::max(1.0f, std::abs(expected.data()[i])));
    }
  }
}

size_t MinDiscontiguousOutputsF32() {
  const xnn_reduce_config* config = xnn_init_f32_rsum2_config();
  const size_t rd_width =
      config != nullptr && config->rd_width > 0 ? config->rd_width : 1;
  return 4 * rd_width;
}

class RewriteReduceSquaredDifferenceTest
    : public ::testing::TestWithParam<int> {};

TEST_P(RewriteReduceSquaredDifferenceTest, RewritesReduceMean) {
  ReduceSquaredDifferenceTestImpl(GetParam(), ReduceSquaredDifferenceParams());
}

TEST_P(RewriteReduceSquaredDifferenceTest, RewritesReduceSum) {
  ReduceSquaredDifferenceParams params;
  params.reduce_operator = xnn_reduce_sum;
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST_P(RewriteReduceSquaredDifferenceTest, RewritesWithSubAfterReduce) {
  ReduceSquaredDifferenceParams params;
  params.sub_after_reduce = true;
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST_P(RewriteReduceSquaredDifferenceTest, DoesNotRewriteWithoutSub) {
  ReduceSquaredDifferenceParams params;
  params.add_sub = false;
  params.expect_rewrite = false;
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST_P(RewriteReduceSquaredDifferenceTest, DoesNotRewriteSharedSqrdiff) {
  ReduceSquaredDifferenceParams params;
  params.share_sqrdiff = true;
  params.expect_rewrite = false;
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST_P(RewriteReduceSquaredDifferenceTest, RewritesWithClampedSub) {
  ReduceSquaredDifferenceParams params;
  params.sub_output_min = -0.25f;
  params.sub_output_max = 0.25f;
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST_P(RewriteReduceSquaredDifferenceTest, RewritesOuterAxesWithManyOutputs) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ReduceSquaredDifferenceParams params;
  params.shape = {7, 5, MinDiscontiguousOutputsF32()};
  params.axes = {0, 1};
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST_P(RewriteReduceSquaredDifferenceTest,
       DoesNotRewriteOuterAxesWithFewOutputs) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  ReduceSquaredDifferenceParams params;
  params.shape = {1, 256, MinDiscontiguousOutputsF32() - 1};
  params.axes = {-2};
  params.expect_rewrite = false;
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST_P(RewriteReduceSquaredDifferenceTest, DoesNotRewriteWithNoFusion) {
  ReduceSquaredDifferenceParams params;
  params.flags = XNN_FLAG_NO_OPERATOR_FUSION;
  params.expect_rewrite = false;
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST_P(RewriteReduceSquaredDifferenceTest,
       DoesNotRewriteWithSlowConsistentArithmetic) {
  ReduceSquaredDifferenceParams params;
  params.flags = XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
  params.expect_rewrite = false;
  ReduceSquaredDifferenceTestImpl(GetParam(), params);
}

TEST(RewriteReduceSquaredDifference, OutOfRangeAxisDoesNotRewrite) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  for (int64_t axis : {3, 99, -4, -99}) {
    const std::vector<size_t> shape = {2, 3, 64};
    const std::vector<size_t> reduced_shape = {2, 3, 1};
    SubgraphTester subgraph(/*external_value_ids=*/2);
    subgraph.AddInputTensor(shape, xnn_datatype_fp32, /*external_id=*/0);
    subgraph.AddOutputTensor(shape.size(), xnn_datatype_fp32,
                             /*external_id=*/1);
    const uint32_t mean_id =
        add_internal_dynamic_tensor<float>(subgraph, reduced_shape);
    subgraph.AddReduce(xnn_reduce_mean, {2}, 0, mean_id, XNN_FLAG_KEEP_DIMS);
    const uint32_t diff_id =
        add_internal_dynamic_tensor<float>(subgraph, shape);
    subgraph.AddBinary(xnn_binary_subtract, /*params=*/nullptr, 0, mean_id,
                       diff_id);
    const uint32_t sqrdiff_id =
        add_internal_dynamic_tensor<float>(subgraph, shape);
    subgraph.AddBinary(xnn_binary_squared_difference, /*params=*/nullptr, 0,
                       mean_id, sqrdiff_id);
    const uint32_t var_id =
        add_internal_dynamic_tensor<float>(subgraph, reduced_shape);
    subgraph.AddReduce(xnn_reduce_mean, {axis}, sqrdiff_id, var_id,
                       XNN_FLAG_KEEP_DIMS);
    subgraph.AddAddition(diff_id, var_id, 1);

    subgraph.Optimize();
    size_t num_sqrdiff = 0;
    for (int k = 0; k < subgraph.NumNodes(); k++) {
      const xnn_node* node = subgraph.Node(k);
      num_sqrdiff += node->type == xnn_node_type_binary_elementwise &&
                     node->binary_operator == xnn_binary_squared_difference;
    }
    ASSERT_EQ(num_sqrdiff, 1) << "axis " << axis;
  }
}

TEST(RewriteReduceSquaredDifference, Fp16StaysFp16WithoutConvert) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  const xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  ASSERT_NE(hardware_config, nullptr);
  const xnn_reduce_config* rsum2_config =
      xnn_init_f16_f32acc_rsum2_config(/*flags=*/0);
  if (!xnn_is_f16_compatible_config(hardware_config) ||
      rsum2_config == nullptr || rsum2_config->ukernel == nullptr ||
      rsum2_config->rd_width <= 4) {
    GTEST_SKIP();
  }

  ReplicableRandomDevice rng;
  const std::vector<size_t> shape = {2, 3, 64};
  const std::vector<size_t> reduced_shape = {2, 3, 1};
  const uint32_t runtime_flags =
      xnn_test_runtime_flags() & ~XNN_FLAG_FORCE_FP16_INFERENCE;

  for (xnn_reduce_operator op : {xnn_reduce_mean, xnn_reduce_sum}) {
    DatatypeGenerator<xnn_float16> generator(-1.0f, 1.0f);
    Tensor<xnn_float16> input(shape, xnnpack::XnnExtraBytes);
    input.generate([&]() { return generator(rng); });

    SubgraphTester subgraph(num_external_values);
    subgraph.AddInputTensor(shape, xnn_datatype_fp16, input_id);
    subgraph.AddOutputTensor(shape.size(), xnn_datatype_fp16, output_id);
    const uint32_t mean_id =
        add_internal_dynamic_tensor<xnn_float16>(subgraph, reduced_shape);
    subgraph.AddReduce(xnn_reduce_mean, {2}, input_id, mean_id,
                       XNN_FLAG_KEEP_DIMS);
    const uint32_t diff_id =
        add_internal_dynamic_tensor<xnn_float16>(subgraph, shape);
    subgraph.AddBinary(xnn_binary_subtract, /*params=*/nullptr, input_id,
                       mean_id, diff_id);
    const uint32_t sqrdiff_id =
        add_internal_dynamic_tensor<xnn_float16>(subgraph, shape);
    subgraph.AddBinary(xnn_binary_squared_difference, /*params=*/nullptr,
                       input_id, mean_id, sqrdiff_id);
    const uint32_t var_id =
        add_internal_dynamic_tensor<xnn_float16>(subgraph, reduced_shape);
    subgraph.AddReduce(op, {2}, sqrdiff_id, var_id, XNN_FLAG_KEEP_DIMS);
    subgraph.AddAddition(diff_id, var_id, output_id);

    ASSERT_EQ(subgraph.CreateRuntime(
                  /*threadpool=*/nullptr,
                  runtime_flags | XNN_FLAG_NO_OPERATOR_FUSION),
              xnn_status_success);
    subgraph.ReshapeExternalTensor(shape, input.base(), input_id)
        .ReshapeRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);
    Tensor<xnn_float16> expected(subgraph.GetExternalTensorShape(output_id));
    subgraph.SetupExternalTensor(expected.base(), output_id)
        .SetupRuntime()
        .InvokeRuntime();

    ASSERT_EQ(subgraph.CreateRuntime(/*threadpool=*/nullptr, runtime_flags),
              xnn_status_success);
    subgraph.ReshapeExternalTensor(shape, input.base(), input_id)
        .ReshapeRuntime();
    ASSERT_EQ(subgraph.Status(), xnn_status_success);

    size_t num_sqrdiff = 0;
    size_t num_reduce_squared = 0;
    size_t num_convert = 0;
    const xnn_node* reduce_squared_node = nullptr;
    for (int k = 0; k < subgraph.NumNodes(); k++) {
      const xnn_node* node = subgraph.Node(k);
      num_sqrdiff += node->type == xnn_node_type_binary_elementwise &&
                     node->binary_operator == xnn_binary_squared_difference;
      if (node->type == xnn_node_type_static_sum_squared ||
          node->type == xnn_node_type_static_mean_squared) {
        num_reduce_squared++;
        reduce_squared_node = node;
      }
      num_convert += node->type == xnn_node_type_convert ||
                     (node->type == xnn_node_type_unary_elementwise &&
                      node->unary_operator == xnn_unary_convert);
    }
    ASSERT_EQ(num_sqrdiff, 0);
    ASSERT_EQ(num_reduce_squared, 1);
    ASSERT_EQ(num_convert, 0);
    ASSERT_NE(reduce_squared_node, nullptr);
    EXPECT_EQ(subgraph.Value(reduce_squared_node->inputs[0])->datatype,
              xnn_datatype_fp16);
    EXPECT_EQ(subgraph.Value(reduce_squared_node->outputs[0])->datatype,
              xnn_datatype_fp16);

    Tensor<xnn_float16> output(subgraph.GetExternalTensorShape(output_id));
    subgraph.SetupExternalTensor(output.base(), output_id)
        .SetupRuntime()
        .InvokeRuntime();
    ASSERT_EQ(output.extents(), expected.extents());
    for (size_t i = 0; i < expected.size(); i++) {
      const float expected_val = expected.data()[i];
      const float output_val = output.data()[i];
      ASSERT_NEAR(output_val, expected_val,
                  1e-2f * std::max(1.0f, std::abs(expected_val)));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Rewrite, RewriteShapesTest, testing::Range(0, 3));
INSTANTIATE_TEST_SUITE_P(Rewrite, RewriteClampsTest, testing::Values(0, 1, 3));
INSTANTIATE_TEST_SUITE_P(Rewrite, RewriteArithmeticTest,
                         testing::Values(0, 1, 3));
INSTANTIATE_TEST_SUITE_P(Rewrite, RewriteGemmTest, testing::Values(3, 4));
INSTANTIATE_TEST_SUITE_P(Rewrite, RewriteReduceSquaredDifferenceTest,
                         testing::Range(1, 5));

TEST(RewriteMinMaxToClamp, KeepsBroadcastingConstantOperand) {
  // minimum(w[1, 5], pow(x[4, 5], 0)): the second operand is known to be all
  // ones, but it broadcasts `w` up to [4, 5], so the node must not be turned
  // into a clamp of `w`, whose output would only be [1, 5].
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));
  const uint32_t w_id = 0;
  const uint32_t x_id = 1;
  const uint32_t out_id = 2;
  const std::vector<size_t> w_shape = {1, 5};
  const std::vector<size_t> x_shape = {4, 5};
  SubgraphTester subgraph(3);
  subgraph.AddInputTensor(w_shape, xnn_datatype_fp32, w_id)
      .AddInputTensor(x_shape, xnn_datatype_fp32, x_id)
      .AddOutputTensor(x_shape, xnn_datatype_fp32, out_id);
  Tensor<float> zero(std::vector<size_t>{1}, xnnpack::XnnExtraBytes);
  std::fill(zero.begin(), zero.end(), 0.0f);
  uint32_t zero_id = XNN_INVALID_VALUE_ID;
  subgraph.AddInternalStaticTensor({1}, xnn_datatype_fp32, &zero_id,
                                   zero.base(), /*flags=*/0);
  const uint32_t ones_id =
      add_internal_dynamic_tensor<float>(subgraph, x_shape);
  subgraph.AddBinary(xnn_binary_pow, /*params=*/nullptr, x_id, zero_id, ones_id)
      .AddBinary(xnn_binary_minimum, /*params=*/nullptr, w_id, ones_id, out_id);
  ASSERT_EQ(subgraph.CreateRuntime(), xnn_status_success);

  Tensor<float> w(w_shape, xnnpack::XnnExtraBytes);
  std::iota(w.begin(), w.end(), -2.0f);
  Tensor<float> x(x_shape, xnnpack::XnnExtraBytes);
  std::fill(x.begin(), x.end(), 3.0f);
  subgraph.ReshapeExternalTensor(w_shape, w.base(), w_id)
      .ReshapeExternalTensor(x_shape, x.base(), x_id)
      .ReshapeRuntime();
  ASSERT_EQ(subgraph.Status(), xnn_status_success);
  ASSERT_EQ(subgraph.GetExternalTensorShape(out_id), x_shape);

  Tensor<float> output(x_shape);
  subgraph.SetupExternalTensor(output.base(), out_id)
      .SetupRuntime()
      .InvokeRuntime();
  ASSERT_EQ(subgraph.Status(), xnn_status_success);
  std::vector<float> expected;
  for (size_t i = 0; i < x_shape[0]; i++) {
    for (size_t j = 0; j < x_shape[1]; j++) {
      expected.push_back(std::min(-2.0f + j, 1.0f));
    }
  }
  ASSERT_THAT(output, testing::ElementsAreArray(expected));
}

}  // namespace xnnpack
