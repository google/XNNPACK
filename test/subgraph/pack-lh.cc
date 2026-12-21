// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#include "include/xnnpack.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/subgraph.h"
#include "test/subgraph/subgraph-tester.h"

namespace xnnpack {

#ifndef XNNPACK_USE_YNNPACK
TEST(PackLH, ShareOnlyEquivalentFCInputs) {
  for (const auto datatype :
       {xnn_datatype_fp32, xnn_datatype_fp16, xnn_datatype_qint8}) {
    SCOPED_TRACE(xnn_datatype_to_string(datatype));
    const xnn_quantization_params quantization = {19, 0.25f};
    SubgraphTester tester(/*external_value_ids=*/0);
    xnn_subgraph_t graph = tester.Subgraph();
    uint32_t input, other_input, incompatible_input;
    tester.AddInternalDynamicTensor({1, 3, 13}, datatype, quantization, &input)
        .AddInternalDynamicTensor({1, 3, 13}, datatype, quantization,
                                  &other_input)
        .AddInternalDynamicTensor({1, 3, 13},
                                  datatype == xnn_datatype_fp16
                                      ? xnn_datatype_fp32
                                      : xnn_datatype_fp16,
                                  &incompatible_input);
    uint32_t reshapes[4];
    const size_t inferred[] = {0, 13};
    const size_t fixed[] = {3, 13};
    for (size_t i = 0; i < 4; i++) {
      tester.AddInternalDynamicTensor({3, 13}, datatype, quantization,
                                      &reshapes[i]);
      ASSERT_EQ(xnn_status_success,
                xnn_define_static_reshape(graph, 2, i == 2 ? fixed : inferred,
                                          i == 3 ? other_input : input,
                                          reshapes[i], 0));
    }
    xnn_subgraph_analyze_consumers_and_producers(graph);
    uint32_t first, duplicate, equivalent, different_shape, different_input;
    ASSERT_EQ(xnn_status_success,
              xnn_insert_pack_lh_node(graph, reshapes[0],
                                      XNN_FLAG_SQUASH_GROUPS, &first));
    ASSERT_EQ(xnn_status_success,
              xnn_insert_pack_lh_node(graph, reshapes[0],
                                      XNN_FLAG_SQUASH_GROUPS, &duplicate));
    ASSERT_EQ(xnn_status_success,
              xnn_insert_pack_lh_node(graph, reshapes[1],
                                      XNN_FLAG_SQUASH_GROUPS, &equivalent));
    ASSERT_EQ(
        xnn_status_success,
        xnn_insert_pack_lh_node(graph, reshapes[2], XNN_FLAG_SQUASH_GROUPS,
                                &different_shape));
    ASSERT_EQ(
        xnn_status_success,
        xnn_insert_pack_lh_node(graph, reshapes[3], XNN_FLAG_SQUASH_GROUPS,
                                &different_input));
    EXPECT_EQ(first, duplicate);
    EXPECT_EQ(first, equivalent);
    EXPECT_NE(first, different_shape);
    EXPECT_NE(first, different_input);
    uint32_t grouped, other_first, other_second;
    ASSERT_EQ(xnn_status_success,
              xnn_insert_pack_lh_node(graph, reshapes[0], 0, &grouped));
    EXPECT_NE(first, grouped);
    ASSERT_EQ(xnn_status_success,
              xnn_insert_pack_lh_node(graph, incompatible_input,
                                      XNN_FLAG_SQUASH_GROUPS, &other_first));
    ASSERT_EQ(xnn_status_success,
              xnn_insert_pack_lh_node(graph, incompatible_input,
                                      XNN_FLAG_SQUASH_GROUPS, &other_second));
    EXPECT_EQ(other_first, other_second);
    EXPECT_NE(first, other_first);

    uint32_t mutable_input;
    graph->values[input].flags |= XNN_VALUE_FLAG_EXTERNAL_OUTPUT;
    ASSERT_EQ(xnn_status_success,
              xnn_insert_pack_lh_node(graph, reshapes[1],
                                      XNN_FLAG_SQUASH_GROUPS, &mutable_input));
    EXPECT_NE(first, mutable_input);
    graph->values[input].flags = 0;
    graph->values[input].allocation_type = xnn_allocation_type_persistent;
    ASSERT_EQ(xnn_status_success,
              xnn_insert_pack_lh_node(graph, reshapes[1],
                                      XNN_FLAG_SQUASH_GROUPS, &mutable_input));
    EXPECT_NE(first, mutable_input);
  }
}

TEST(PackLH, ShareProducedOutputButNotWritableInput) {
  SubgraphTester tester(/*external_value_ids=*/1);
  uint32_t input, source;
  tester.AddInternalDynamicTensor({3, 13}, xnn_datatype_fp32, &input);
  const size_t shape[] = {3, 13};
  xnn_subgraph_t graph = tester.Subgraph();
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(graph, xnn_datatype_fp32, 2, shape, nullptr, 0,
                              XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &source));
  ASSERT_EQ(xnn_status_success,
            xnn_define_static_reshape(graph, 2, shape, input, source, 0));
  xnn_subgraph_rewrite_ssa(graph);
  xnn_subgraph_analyze_consumers_and_producers(graph);
  uint32_t first, second, writable;
  ASSERT_EQ(
      xnn_status_success,
      xnn_insert_pack_lh_node(graph, source, XNN_FLAG_SQUASH_GROUPS, &first));
  ASSERT_EQ(
      xnn_status_success,
      xnn_insert_pack_lh_node(graph, source, XNN_FLAG_SQUASH_GROUPS, &second));
  EXPECT_EQ(first, second);
  graph->values[source].flags |= XNN_VALUE_FLAG_EXTERNAL_INPUT;
  ASSERT_EQ(xnn_status_success,
            xnn_insert_pack_lh_node(graph, source, XNN_FLAG_SQUASH_GROUPS,
                                    &writable));
  EXPECT_NE(first, writable);
}

TEST(PackLH, DefaultSharesOnlyFCFanouts) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_pf32_gemm_config() == nullptr) {
    GTEST_SKIP() << "Requires packed FP32 GEMM";
  }
  for (const bool reshape : {false, true}) {
    SCOPED_TRACE(reshape);
    SubgraphTester tester(/*external_value_ids=*/10);
    xnn_subgraph_t graph = tester.Subgraph();
    tester.AddInputTensorF32({1, 3, 13}, 0)
        .AddInputTensorF32({1, 3, 13}, 1)
        .AddInputTensorF32({1, 5, 5, 13}, 7);
    std::vector<float> weights[3];
    for (uint32_t p = 0; p < 3; p++) {
      const size_t n = p == 1 ? 31 : 17;
      weights[p].resize(n * 13, 0.25f);
      uint32_t w, input = p < 2 ? 0 : 1;
      tester.AddInternalStaticTensor({n, 13}, xnn_datatype_fp32, &w,
                                     weights[p].data());
      if (reshape && p < 2) {
        tester.AddInternalDynamicTensor({3, 13}, xnn_datatype_fp32, &input);
        const size_t shape[] = {0, 13};
        ASSERT_EQ(xnn_status_success,
                  xnn_define_static_reshape(graph, 2, shape, 0, input, 0));
      }
      tester
          .AddOutputTensorF32(
              reshape && p < 2 ? TensorShape{3, n} : TensorShape{1, 3, n},
              p + 2)
          .AddFullyConnected(input, w, XNN_INVALID_VALUE_ID, p + 2);
    }
    std::vector<float> rhs(13 * 17, 0.25f);
    std::vector<float> filter(17 * 3 * 3 * 13, 0.25f);
    uint32_t rhs_id, filter_id;
    tester
        .AddInternalStaticTensor({1, 13, 17}, xnn_datatype_fp32, &rhs_id,
                                 rhs.data())
        .AddInternalStaticTensor({17, 3, 3, 13}, xnn_datatype_fp32, &filter_id,
                                 filter.data());
    for (uint32_t p = 0; p < 2; p++) {
      tester.AddOutputTensorF32({1, 3, 17}, 5 + p)
          .AddBatchMatrixMultiply(0, rhs_id, 5 + p)
          .AddOutputTensorF32({1, 3, 3, 17}, 8 + p)
          .AddConvolution2D({{0, 0, 0, 0}, {3, 3}, {1, 1}, {1, 1}, 1, 13, 17},
                            7, filter_id, XNN_INVALID_VALUE_ID, 8 + p);
    }
    tester.Optimize(/*flags=*/0);
    size_t packs = 0, shared = 0, inline_nodes = 0;
    uint32_t packed_input = XNN_INVALID_VALUE_ID;
    for (size_t i = 0; i < graph->num_nodes; i++) {
      const xnn_node& node = graph->nodes[i];
      if (node.type == xnn_node_type_pack_lh) {
        packs++;
      } else if (node.type == xnn_node_type_fully_connected &&
                 node.outputs[0] != 4) {
        if (packed_input == XNN_INVALID_VALUE_ID) {
          packed_input = node.inputs[0];
        }
        EXPECT_EQ(node.inputs[0], packed_input);
        EXPECT_EQ(graph->values[node.inputs[0]].datatype, xnn_datatype_pfp32);
        EXPECT_EQ(node.flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
        shared++;
      } else if (node.type == xnn_node_type_fully_connected ||
                 node.type == xnn_node_type_batch_matrix_multiply ||
                 node.type == xnn_node_type_convolution_2d) {
        const uint32_t expected_input =
            node.type == xnn_node_type_fully_connected  ? 1
            : node.type == xnn_node_type_convolution_2d ? 7
                                                        : 0;
        EXPECT_EQ(node.inputs[0], expected_input);
        EXPECT_NE(node.flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
        EXPECT_EQ(node.packed_input_datatype, xnn_datatype_pfp32);
        inline_nodes++;
      }
    }
    EXPECT_EQ(packs, 1);
    EXPECT_EQ(shared, 2);
    EXPECT_EQ(inline_nodes, 5);
  }
}

TEST(PackLH, DefaultDoesNotShareNchwFullyConnected) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_pf32_gemm_config() == nullptr) {
    GTEST_SKIP() << "Requires packed FP32 GEMM";
  }
  SubgraphTester tester(/*external_value_ids=*/3);
  xnn_subgraph_t graph = tester.Subgraph();
  tester.AddInputTensorF32({1, 3, 13}, 0);
  std::vector<float> weights[2];
  for (uint32_t p = 0; p < 2; p++) {
    weights[p].resize(17 * 13, 0.25f);
    uint32_t w;
    tester.AddInternalStaticTensor({17, 13}, xnn_datatype_fp32, &w,
                                   weights[p].data())
        .AddOutputTensorF32({1, 3, 17}, p + 1)
        .AddFullyConnected(0, w, XNN_INVALID_VALUE_ID, p + 1);
    graph->values[p + 1].flags |= XNN_VALUE_FLAG_LAYOUT_NCHW;
  }
  tester.Optimize(/*flags=*/0);
  size_t packs = 0, inline_nodes = 0;
  for (size_t i = 0; i < graph->num_nodes; i++) {
    const xnn_node& node = graph->nodes[i];
    if (node.type == xnn_node_type_pack_lh) {
      packs++;
    } else if (node.type == xnn_node_type_fully_connected) {
      EXPECT_EQ(node.inputs[0], 0);
      EXPECT_NE(node.flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
      inline_nodes++;
    }
  }
  EXPECT_EQ(packs, 0);
  EXPECT_EQ(inline_nodes, 2);
}

TEST(PackLH, DefaultDoesNotShareDynamicQuantizedProjections) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_pf32_gemm_config() == nullptr) {
    GTEST_SKIP() << "Requires packed FP32 GEMM";
  }
  SubgraphTester tester(/*external_value_ids=*/3);
  uint32_t quantized, weights_id;
  std::vector<int8_t> weights(17 * 13);
  std::vector<float> scales(17, 0.25f);
  tester.AddInputTensorF32({3, 13}, 0)
      .AddInternalDynamicallyQuantizedTensor({3, 13}, xnn_datatype_qdint8,
                                             /*num_nonbatch_dims=*/1,
                                             &quantized)
      .AddInternalChannelwiseQuantizedTensor({17, 13}, 0, xnn_datatype_qcint8,
                                             0, scales.data(), nullptr,
                                             &weights_id, weights.data())
      .AddConvert(0, quantized);
  for (uint32_t p = 1; p <= 2; p++) {
    tester.AddOutputTensorF32({3, 17}, p)
        .AddFullyConnected(quantized, weights_id, XNN_INVALID_VALUE_ID, p);
  }
  tester.Optimize(/*flags=*/0);
  xnn_subgraph_t graph = tester.Subgraph();
  size_t projections = 0;
  for (size_t i = 0; i < graph->num_nodes; i++) {
    const xnn_node& node = graph->nodes[i];
    EXPECT_NE(node.type, xnn_node_type_pack_lh);
    if (node.type == xnn_node_type_fully_connected) {
      EXPECT_EQ(node.inputs[0], 0);
      EXPECT_NE(node.flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
      EXPECT_NE(node.packed_input_datatype, xnn_datatype_pfp32);
      projections++;
    }
  }
  EXPECT_EQ(projections, 2);
}

TEST(PackLH, DefaultDoesNotShareQC4WPackingWithQC8W) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_pqs8_qc8w_gemm_config() == nullptr ||
      xnn_init_pqs8_qc4w_gemm_config() == nullptr) {
    GTEST_SKIP() << "Requires packed QC8W and QC4W GEMM";
  }
  SubgraphTester tester(/*external_value_ids=*/4);
  tester.AddInputTensor({3, 64}, xnn_datatype_qint8, {0, 1.0f}, 0);
  std::vector<int8_t> weights[3];
  std::vector<float> scales(32, 1.0f);
  for (uint32_t p = 0; p < 3; p++) {
    const auto datatype = p == 2 ? xnn_datatype_qcint4 : xnn_datatype_qcint8;
    weights[p].resize(p == 2 ? 32 * 64 / 2 : 32 * 64);
    uint32_t w;
    tester
        .AddInternalChannelwiseQuantizedTensor({32, 64}, 0, datatype, 0,
                                               scales.data(), nullptr, &w,
                                               weights[p].data())
        .AddOutputTensor({3, 32}, xnn_datatype_qint8, {0, 1.0f}, p + 1)
        .AddFullyConnected(0, w, XNN_INVALID_VALUE_ID, p + 1);
  }
  tester.Optimize(/*flags=*/0);
  xnn_subgraph_t graph = tester.Subgraph();
  size_t packs = 0, shared = 0, inline_nodes = 0;
  for (size_t i = 0; i < graph->num_nodes; i++) {
    const xnn_node& node = graph->nodes[i];
    if (node.type == xnn_node_type_pack_lh) {
      packs++;
    } else if (node.type == xnn_node_type_fully_connected) {
      if (node.outputs[0] == 3) {
        EXPECT_EQ(node.inputs[0], 0);
        EXPECT_NE(node.flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
        inline_nodes++;
      } else {
        EXPECT_EQ(graph->values[node.inputs[0]].datatype, xnn_datatype_pqint8);
        EXPECT_EQ(node.flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
        shared++;
      }
    }
  }
  EXPECT_EQ(packs, 1);
  EXPECT_EQ(shared, 2);
  EXPECT_EQ(inline_nodes, 1);
}

template <typename T>
void TestSharedFloatingPointProjections() {
  const auto datatype =
      sizeof(T) == sizeof(float) ? xnn_datatype_fp32 : xnn_datatype_fp16;
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if ((sizeof(T) == sizeof(float) ? xnn_init_pf32_gemm_config()
                                  : xnn_init_pf16_gemm_config()) == nullptr) {
    GTEST_SKIP() << "Requires packed floating-point GEMM";
  }
  auto run = [](int seed, uint32_t runtime_flags) {
    for (const bool reshape : {false, true}) {
      for (const size_t k : {13, 128}) {
        xnn_subgraph_t graph = nullptr;
        ASSERT_EQ(xnn_status_success, xnn_create_subgraph(4, 0, &graph));
        std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)>
            graph_owner(graph, xnn_delete_subgraph);
        const size_t input_dims[] = {1, 3, k};
        uint32_t input_id;
        ASSERT_EQ(
            xnn_status_success,
            xnn_define_tensor_value(graph, datatype, 3, input_dims, nullptr, 0,
                                    XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));
        const size_t widths[] = {17, 31, 128};
        std::vector<T> weights[3], bias[3], outputs[3];
        for (size_t p = 0; p < 3; p++) {
          const size_t n = widths[p];
          weights[p].resize(n * k + XNN_EXTRA_BYTES / sizeof(T));
          bias[p].resize(n + XNN_EXTRA_BYTES / sizeof(T));
          for (size_t i = 0; i < n * k; i++) {
            weights[p][i] = T(float(int((i + p) % 19) - 9) / 32.0f);
          }
          for (size_t i = 0; i < n; i++) bias[p][i] = T(float(i % 7) / 16.0f);
          uint32_t w, b, out, fc_input = input_id;
          const size_t wdims[] = {n, k};
          const size_t odims[] = {1, 3, n};
          ASSERT_EQ(xnn_status_success,
                    xnn_define_tensor_value(graph, datatype, 2, wdims,
                                            weights[p].data(),
                                            XNN_INVALID_VALUE_ID, 0, &w));
          ASSERT_EQ(
              xnn_status_success,
              xnn_define_tensor_value(graph, datatype, 1, &n, bias[p].data(),
                                      XNN_INVALID_VALUE_ID, 0, &b));
          ASSERT_EQ(
              xnn_status_success,
              xnn_define_tensor_value(
                  graph, datatype, reshape ? 2 : 3, reshape ? odims + 1 : odims,
                  nullptr, p + 1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out));
          if (reshape) {
            const size_t shape[] = {0, k};
            ASSERT_EQ(xnn_status_success,
                      xnn_define_tensor_value(
                          graph, datatype, 2, input_dims + 1, nullptr,
                          XNN_INVALID_VALUE_ID, 0, &fc_input));
            ASSERT_EQ(xnn_status_success,
                      xnn_define_static_reshape(graph, 2, shape, input_id,
                                                fc_input, 0));
          }
          ASSERT_EQ(xnn_status_success,
                    xnn_define_fully_connected(
                        graph, -std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::infinity(), fc_input, w, b,
                        out, 0));
        }
        xnn_runtime_t runtime = nullptr;
        ASSERT_EQ(xnn_status_success,
                  xnn_create_runtime_v4(graph, nullptr, nullptr, nullptr,
                                        runtime_flags, &runtime));
        std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)>
            runtime_owner(runtime, xnn_delete_runtime);
        size_t packs = 0;
        for (size_t i = 0; i < graph->num_nodes; i++) {
          packs += graph->nodes[i].type == xnn_node_type_pack_lh;
        }
        ASSERT_EQ(packs, 1);
        for (const size_t m : {3, 17, 1, 9, 3}) {
          const size_t dims[] = {1, m, k};
          ASSERT_EQ(xnn_status_success,
                    xnn_reshape_external_value(runtime, input_id, 3, dims));
          ASSERT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));
          for (int iteration = 0; iteration < 3; iteration++) {
            std::vector<T> input(m * k + XNN_EXTRA_BYTES / sizeof(T));
            for (size_t i = 0; i < m * k; i++) {
              input[i] =
                  T(float(int((i + iteration + seed) % 23) - 11) / 16.0f);
            }
            std::vector<xnn_external_value> external = {
                {input_id, input.data()}};
            for (size_t p = 0; p < 3; p++) {
              outputs[p].resize(m * widths[p] + XNN_EXTRA_BYTES / sizeof(T));
              external.push_back({uint32_t(p + 1), outputs[p].data()});
            }
            ASSERT_EQ(xnn_status_success,
                      xnn_setup_runtime_v2(runtime, external.size(),
                                           external.data()));
            ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(runtime));
            for (size_t p = 0; p < 3; p++) {
              for (size_t row = 0; row < m; row++) {
                for (size_t col = 0; col < widths[p]; col++) {
                  double expected = float(bias[p][col]);
                  for (size_t c = 0; c < k; c++) {
                    expected += double(float(input[row * k + c])) *
                                float(weights[p][col * k + c]);
                  }
                  ASSERT_NEAR(float(outputs[p][row * widths[p] + col]),
                              expected,
                              sizeof(T) == sizeof(float)
                                  ? 1.0e-5 + 1.0e-4 * std::abs(expected)
                                  : 1.0e-3 + 1.0e-3 * std::abs(expected));
                }
              }
            }
          }
        }
      }
    }
  };
  for (const uint32_t flags :
       {uint32_t(0), uint32_t(XNN_FLAG_NO_INLINED_LHS_PACKING)}) {
    SCOPED_TRACE(flags);
    std::thread other(run, 7, flags);
    run(0, flags);
    other.join();
  }
}

TEST(PackLH, SharedFp32ProjectionsIndependentReference) {
  TestSharedFloatingPointProjections<float>();
}

TEST(PackLH, SharedFp16ProjectionsIndependentReference) {
  TestSharedFloatingPointProjections<xnn_float16>();
}

TEST(PackLH, ShareInt8OnlyWithMatchingQuantization) {
  for (const bool different_scale : {false, true}) {
    SubgraphTester tester(/*external_value_ids=*/0);
    xnn_subgraph_t graph = tester.Subgraph();
    uint32_t input, incompatible;
    tester
        .AddInternalDynamicTensor({3, 13}, xnn_datatype_qint8, {19, 0.25f},
                                  &input)
        .AddInternalDynamicTensor(
            {3, 13}, xnn_datatype_qint8,
            {different_scale ? 19 : 23, different_scale ? 0.5f : 0.25f},
            &incompatible, XNN_FLAG_SQUASH_GROUPS);
    ASSERT_EQ(xnn_status_success,
              xnn_define_pack_lh(graph, input, incompatible, 0));
    xnn_subgraph_analyze_consumers_and_producers(graph);
    uint32_t first, second;
    ASSERT_EQ(
        xnn_status_success,
        xnn_insert_pack_lh_node(graph, input, XNN_FLAG_SQUASH_GROUPS, &first));
    EXPECT_NE(first, incompatible);
    ASSERT_EQ(
        xnn_status_success,
        xnn_insert_pack_lh_node(graph, input, XNN_FLAG_SQUASH_GROUPS, &second));
    EXPECT_EQ(first, second);
    EXPECT_EQ(graph->values[first].quantization.zero_point, 19);
    EXPECT_EQ(graph->values[first].quantization.scale, 0.25f);
  }
}

TEST(PackLH, SharedInt8ProjectionsIndependentReference) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  if (xnn_init_pqs8_qc8w_gemm_config() == nullptr) {
    GTEST_SKIP() << "Requires packed static INT8 GEMM";
  }
  auto run = [](int seed, uint32_t runtime_flags) {
    for (const bool reshape : {false, true}) {
      for (const size_t k : {13, 128}) {
        for (const int32_t input_zero_point : {19, -23}) {
          const float input_scale = input_zero_point == 19 ? 0.125f : 0.25f;
          xnn_subgraph_t graph = nullptr;
          ASSERT_EQ(xnn_status_success, xnn_create_subgraph(4, 0, &graph));
          std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)>
              graph_owner(graph, xnn_delete_subgraph);
          const size_t input_dims[] = {1, 3, k};
          uint32_t input_id;
          ASSERT_EQ(xnn_status_success,
                    xnn_define_quantized_tensor_value(
                        graph, xnn_datatype_qint8, input_zero_point,
                        input_scale, 3, input_dims, nullptr, 0,
                        XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));
          const size_t widths[] = {17, 31, 128};
          std::vector<int8_t> weights[3], outputs[3];
          std::vector<int32_t> bias[3];
          std::vector<float> scales[3], bias_scales[3];
          for (size_t p = 0; p < 3; p++) {
            const size_t n = widths[p];
            weights[p].resize(n * k + XNN_EXTRA_BYTES);
            bias[p].resize(n + XNN_EXTRA_BYTES / sizeof(int32_t));
            scales[p].resize(n);
            bias_scales[p].resize(n);
            for (size_t i = 0; i < n * k; i++) {
              weights[p][i] = int((i + p) % 15) - 7;
            }
            for (size_t i = 0; i < n; i++) {
              bias[p][i] = (int(i % 7) - 3) * 1000;
              scales[p][i] = float(1 + (i + p) % 3) / 32.0f;
              bias_scales[p][i] = input_scale * scales[p][i];
            }
            uint32_t w, b, out, fc_input = input_id;
            const size_t wdims[] = {n, k};
            const size_t odims[] = {1, 3, n};
            ASSERT_EQ(
                xnn_status_success,
                xnn_define_channelwise_quantized_tensor_value(
                    graph, xnn_datatype_qcint8, scales[p].data(), 2, 0, wdims,
                    weights[p].data(), XNN_INVALID_VALUE_ID, 0, &w));
            ASSERT_EQ(xnn_status_success,
                      xnn_define_channelwise_quantized_tensor_value(
                          graph, xnn_datatype_qcint32, bias_scales[p].data(), 1,
                          0, &n, bias[p].data(), XNN_INVALID_VALUE_ID, 0, &b));
            ASSERT_EQ(xnn_status_success,
                      xnn_define_quantized_tensor_value(
                          graph, xnn_datatype_qint8, int32_t(p) * 5 - 9,
                          float(p + 1) / 8.0f, reshape ? 2 : 3,
                          reshape ? odims + 1 : odims, nullptr, p + 1,
                          XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out));
            if (reshape) {
              const size_t shape[] = {0, k};
              ASSERT_EQ(xnn_status_success,
                        xnn_define_quantized_tensor_value(
                            graph, xnn_datatype_qint8, input_zero_point,
                            input_scale, 2, input_dims + 1, nullptr,
                            XNN_INVALID_VALUE_ID, 0, &fc_input));
              ASSERT_EQ(xnn_status_success,
                        xnn_define_static_reshape(graph, 2, shape, input_id,
                                                  fc_input, 0));
            }
            ASSERT_EQ(xnn_status_success,
                      xnn_define_fully_connected(
                          graph, -std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::infinity(), fc_input, w,
                          b, out, 0));
          }
          xnn_runtime_t runtime = nullptr;
          ASSERT_EQ(xnn_status_success,
                    xnn_create_runtime_v4(graph, nullptr, nullptr, nullptr,
                                          runtime_flags, &runtime));
          std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)>
              runtime_owner(runtime, xnn_delete_runtime);
          size_t packs = 0;
          for (size_t i = 0; i < graph->num_nodes; i++) {
            packs += graph->nodes[i].type == xnn_node_type_pack_lh;
          }
          ASSERT_EQ(packs, 1);
          for (const size_t m : {3, 17, 1, 9, 3}) {
            const size_t dims[] = {1, m, k};
            ASSERT_EQ(xnn_status_success,
                      xnn_reshape_external_value(runtime, input_id, 3, dims));
            ASSERT_EQ(xnn_status_success, xnn_reshape_runtime(runtime));
            for (int iteration = 0; iteration < 3; iteration++) {
              std::vector<int8_t> input(m * k + XNN_EXTRA_BYTES);
              for (size_t i = 0; i < m * k; i++) {
                input[i] =
                    input_zero_point + int((i + iteration + seed) % 35) - 17;
              }
              std::vector<xnn_external_value> external = {
                  {input_id, input.data()}};
              for (size_t p = 0; p < 3; p++) {
                outputs[p].resize(m * widths[p] + XNN_EXTRA_BYTES);
                external.push_back({uint32_t(p + 1), outputs[p].data()});
              }
              ASSERT_EQ(xnn_status_success,
                        xnn_setup_runtime_v2(runtime, external.size(),
                                             external.data()));
              ASSERT_EQ(xnn_status_success, xnn_invoke_runtime(runtime));
              for (size_t p = 0; p < 3; p++) {
                for (size_t row = 0; row < m; row++) {
                  for (size_t col = 0; col < widths[p]; col++) {
                    int32_t acc = bias[p][col];
                    for (size_t c = 0; c < k; c++) {
                      acc += (int32_t(input[row * k + c]) - input_zero_point) *
                             int32_t(weights[p][col * k + c]);
                    }
                    const double scaled = double(acc) * input_scale *
                                          scales[p][col] /
                                          (float(p + 1) / 8.0f);
                    const int expected = std::max(
                        -128, std::min(127, int(std::nearbyint(scaled)) +
                                                int(p) * 5 - 9));
                    ASSERT_NEAR(int(outputs[p][row * widths[p] + col]),
                                expected, 1);
                  }
                }
              }
            }
          }
        }
      }
    }
  };
  for (const uint32_t flags :
       {uint32_t(0), uint32_t(XNN_FLAG_NO_INLINED_LHS_PACKING)}) {
    SCOPED_TRACE(flags);
    std::thread other(run, 7, flags);
    run(0, flags);
    other.join();
  }
}

TEST(PackLH, ReshapeOverflowInputElements) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[2] = {2, 4};
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, 2, input_dims, nullptr,
                /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  const size_t output_dims[2] = {2, 4};
  ASSERT_EQ(xnn_status_success,
            xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, 2, output_dims, nullptr,
                /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  ASSERT_EQ(xnn_status_success,
            xnn_define_pack_lh(subgraph, input_id, output_id, 0));

  xnn_runtime_t runtime = nullptr;
  const xnn_status status =
      xnn_create_runtime_v4(subgraph, nullptr, nullptr, nullptr, 0, &runtime);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> auto_runtime(
      runtime, xnn_delete_runtime);

  runtime->values[input_id].shape.num_dims = 2;
  runtime->values[input_id].shape.dim[0] = SIZE_MAX;
  runtime->values[input_id].shape.dim[1] = 4;

  const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
  EXPECT_EQ(xnn_status_invalid_parameter, reshape_status);
}

TEST(PackLH, DefineRejectsUnsupportedDatatype) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr /* allocator */));

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_status_success, xnn_create_subgraph(2, 0, &subgraph));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  const size_t input_dims[2] = {2, 4};
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_int32, 2, input_dims, nullptr,
          /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id));

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      xnn_status_success,
      xnn_define_tensor_value(
          subgraph, xnn_datatype_int32, 2, input_dims, nullptr,
          /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id));

  EXPECT_EQ(xnn_status_unsupported_parameter,
            xnn_define_pack_lh(subgraph, input_id, output_id, 0));
}

TEST(PackLH, DefineRejectsUnsupportedOutputDatatype) {
  SubgraphTester tester(/*external_value_ids=*/0);
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  tester.AddInternalDynamicTensor({2, 4}, xnn_datatype_fp32, &input_id)
      .AddInternalDynamicTensor({2, 4}, xnn_datatype_int32, &output_id);
  EXPECT_EQ(xnn_define_pack_lh(tester.Subgraph(), input_id, output_id, 0),
            xnn_status_unsupported_parameter);
}

TEST(PackLH, DefineRejectsInvalidOutputId) {
  SubgraphTester tester(/*external_value_ids=*/0);
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  tester.AddInternalDynamicTensor({2, 4}, xnn_datatype_fp32, &input_id);
  EXPECT_EQ(xnn_define_pack_lh(tester.Subgraph(), input_id, input_id + 1, 0),
            xnn_status_invalid_parameter);
}
#endif  // XNNPACK_USE_YNNPACK

}  // namespace xnnpack
