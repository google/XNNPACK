// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/subgraph/rewrites/cvt_to_fp32.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/operator-utils.h"
#include "src/xnnpack/subgraph.h"
#include "test/subgraph/mock-allocator.h"
#include "test/subgraph/rewrites/subgraph_matcher.h"
#include "litert/tensor/arithmetic.h"
#include "litert/tensor/backends/xnnpack/arithmetic.h"
#include "litert/tensor/backends/xnnpack/conversion.h"
#include "litert/tensor/backends/xnnpack/graph.h"
#include "litert/tensor/buffer.h"
#include "litert/tensor/datatypes.h"
#include "litert/tensor/tensor.h"
#include "litert/tensor/utils/matchers.h"

void PrintTo(const enum xnn_node_type type, std::ostream* os) {
  *os << '"' << xnn_node_type_to_string(type) << '"';
}

void PrintTo(const struct xnn_node& node, std::ostream* os) {
  *os << "<xnn_node>";
}

void PrintTo(const enum xnn_unary_operator type, std::ostream* os) {
  *os << '"' << xnn_unary_operator_to_string(type) << '"';
}

namespace litert::tensor {
void PrintTo(const XnnpackGraph& graph, std::ostream* os) {
  PrintTo(graph.GetSubgraph(), os);
}
}  // namespace litert::tensor

namespace {

using XnnTensor = litert::tensor::Tensor<litert::tensor::XnnpackMixinTag>;

using litert::tensor::BuildXnnpackGraph;
using litert::tensor::OwningCpuBuffer;
using litert::tensor::Type;
using litert::tensor::XnnpackGraph;
using testing::_;
using testing::AnyNumber;
using testing::Eq;
using testing::Return;
using xnnpack::IsIsomorphicTo;

class Fp16ToFp32FallbackTest : public testing::Test {
 public:
  void SetUp() override {
    // Use an empty config to disable FP16 support.
    xnn_set_hardware_config(&mock_config_);
  }

  void TearDown() override { xnn_reset_hardware_config(); }

  xnn_hardware_config mock_config_{};
};

TEST_F(Fp16ToFp32FallbackTest, SingleOpRewrite) {
  // A single op rewrite should add convert nodes for the fp32 inputs (to fp32)
  // and outputs (from fp32) that are fp16.
  //
  // Before:
  //
  //                         ┌─────────────────────────┐
  //                 (input) │     000: FP16[3, 4]     │
  //                         └─────────────────────────┘
  //                           │
  //                           │
  //      (weights)            ▼
  // ┌─────────────────┐     ┌─────────────────────────┐
  // │ 002: FP16[2, 4] │     │  #000: Fully Connected  │
  // │                 │ ──▶ │ (FP16, FP16, FP16, goi) │
  // └─────────────────┘     └─────────────────────────┘
  //                           │
  //                           │
  //                           ▼
  //                         ┌─────────────────────────┐
  //                         │     001: FP16[3, 2]     │
  //                         └─────────────────────────┘
  //
  //
  // After:
  //                         ┌─────────────────────────┐
  //                 (input) │     000: FP16[3, 4]     │
  //                         └─────────────────────────┘
  //                           │
  //                           │
  //                           ▼
  //                         ┌─────────────────────────┐
  //                         │ #000: Unary Elementwise │
  //                         │     (convert, FP16)     │
  //                         └─────────────────────────┘
  //                           │
  // (statically converted     │ v004: FP32[3, 4]
  //       weights)            ▼
  // ┌─────────────────┐     ┌─────────────────────────┐
  // │ 005: FP32[2, 4] │     │  #001: Fully Connected  │
  // │                 │ ──▶ │ (FP32, FP32, FP32, goi) │
  // └─────────────────┘     └─────────────────────────┘
  //                           │
  //                           │ v003: FP32[3, 2]
  //                           ▼
  //                         ┌─────────────────────────┐
  //                         │ #002: Unary Elementwise │
  //                         │     (convert, FP32)     │
  //                         └─────────────────────────┘
  //                           │
  //                           │
  //                           ▼
  //                         ┌─────────────────────────┐
  //                         │     001: FP16[3, 2]     │
  //                         └─────────────────────────┘

  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor weights({.type = Type::kFP16,
                       .shape = {2, 4},
                       .buffer = OwningCpuBuffer::Copy<Type::kFP16>(
                           {1, 2, 3, 4, 5, 6, 7, 8})});
    XnnTensor output = FullyConnected(input, weights);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    input = Cast(input, Type::kFP32);
    XnnTensor weights({.type = Type::kFP32,
                       .shape = {2, 4},
                       .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                           {1, 2, 3, 4, 5, 6, 7, 8})});
    XnnTensor output = FullyConnected(input, weights);
    output = Cast(output, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }
  xnn_subgraph_t subgraph = graph->GetSubgraph();

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, OpChainRewrite) {
  // - An op chain rewrite should add convert fp16 operations to fp32 and insert
  //   conversions from fp16 inputs and to fp16 outputs.
  // - The intermediate values should stay as fp32.

  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Square(a);
    a = Sqrt(a);
    XnnTensor b({.type = Type::kFP16, .shape = {3, 4}});
    a = Add(a, b);
    XnnTensor c({.type = Type::kFP16, .shape = {3, 4}});
    a = Mul(a, c);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor b({.type = Type::kFP16, .shape = {3, 4}});
    b = Cast(b, Type::kFP32);
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP32);
    a = Square(a);
    a = Sqrt(a);
    a = Add(a, b);
    XnnTensor c({.type = Type::kFP16, .shape = {3, 4}});
    c = Cast(c, Type::kFP32);
    a = Mul(a, c);
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, ReshapeAllowsFp16Inputs) {
  // Reshape is transparent: if its inputs are fp16, it isn't rewritten.
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Reshape(a, {6, 2});
    a = Square(a);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Reshape(a, {6, 2});
    a = Cast(a, Type::kFP32);
    a = Square(a);
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, ReshapeHandlesRewrittenInputs) {
  // Reshape is transparent: if its inputs have been converted from fp16 to
  // fp32, it is rewritten to output fp32.
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Square(a);
    a = Reshape(a, {6, 2});
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP32);
    a = Square(a);
    a = Reshape(a, {6, 2});
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, DontInsertConvertFp32Fp32) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Square(a);
    a = Cast(a, Type::kFP32);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP32);
    a = Square(a);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, Fp16ToFp16HandleExternalInput) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP16);
    a = Square(a);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP32);
    a = Square(a);
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, Fp16ToFp16HandleExternalOutput) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Square(a);
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP32);
    a = Square(a);
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest,
       DontElideConvertFp16ToFp16WhenExternalInputToExternalOutput) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, HandleExternalOutputThatIsReused) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Square(a);
    XnnTensor b = Cast(a, Type::kFP32);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a, b}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP32);
    XnnTensor b = Square(a);
    a = Cast(b, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a, b}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, TransposeAllowsFp16Inputs) {
  // Transpose is transparent: if its inputs are fp16, it isn't rewritten.
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Transpose(a, {1, 0});
    a = Square(a);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Transpose(a, {1, 0});
    a = Cast(a, Type::kFP32);
    a = Square(a);
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, TransposeHandlesRewrittenInputs) {
  // Transpose is transparent: if its inputs have been converted from fp16 to
  // fp32, it is rewritten to output fp32.
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Square(a);
    a = Transpose(a, {1, 0});
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({a}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP32);
    a = Square(a);
    a = Transpose(a, {1, 0});
    a = Cast(a, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({a}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, ReuseConvertedFp32ValueForMultipleConsumers) {
  // If an fp16 input is consumed by multiple rewritten ops, the convert node to
  // fp32 should be reused.
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor b = Square(a);
    XnnTensor c = Sqrt(a);
    XnnTensor d = Add(b, c);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({d}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    a = Cast(a, Type::kFP32);
    XnnTensor b = Square(a);
    XnnTensor c = Sqrt(a);
    XnnTensor d = Add(b, c);
    d = Cast(d, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph, BuildXnnpackGraph({d}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, SplitAllowsFp16Inputs) {
  // Split is transparent: if its inputs are fp16, it isn't rewritten.
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {2, 4}});
    XnnTensor axis({.type = Type::kI32,
                    .shape = {1},
                    .buffer = OwningCpuBuffer::Copy<Type::kI32>({0})});
    std::vector<XnnTensor> outputs = Split(input, axis, 2);
    XnnTensor out0 = Square(outputs[0]);
    XnnTensor out1 = Square(outputs[1]);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({out0, out1}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {2, 4}});
    XnnTensor axis({.type = Type::kI32,
                    .shape = {1},
                    .buffer = OwningCpuBuffer::Copy<Type::kI32>({0})});

    std::vector<XnnTensor> outputs = Split(input, axis, 2);

    XnnTensor out0 = Cast(outputs[0], Type::kFP32);
    out0 = Square(out0);
    out0 = Cast(out0, Type::kFP16);

    XnnTensor out1 = Cast(outputs[1], Type::kFP32);
    out1 = Square(out1);
    out1 = Cast(out1, Type::kFP16);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({out0, out1}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, SplitHandlesRewrittenInputs) {
  // Split is transparent: if its inputs have been converted from fp16 to
  // fp32, it is rewritten to output fp32.
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {2, 4}});
    input = Square(input);
    XnnTensor axis({.type = Type::kI32,
                    .shape = {1},
                    .buffer = OwningCpuBuffer::Copy<Type::kI32>({0})});
    std::vector<XnnTensor> outputs = Split(input, axis, 2);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        graph, BuildXnnpackGraph({outputs[0], outputs[1]}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {2, 4}});
    input = Cast(input, Type::kFP32);
    input = Square(input);
    XnnTensor axis({.type = Type::kI32,
                    .shape = {1},
                    .buffer = OwningCpuBuffer::Copy<Type::kI32>({0})});

    std::vector<XnnTensor> outputs = Split(input, axis, 2);

    XnnTensor out0 = Cast(outputs[0], Type::kFP16);
    XnnTensor out1 = Cast(outputs[1], Type::kFP16);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({out0, out1}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, FullyConnectedWithBias) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor weights({.type = Type::kFP16,
                       .shape = {2, 4},
                       .buffer = OwningCpuBuffer::Copy<Type::kFP16>(
                           {1, 2, 3, 4, 5, 6, 7, 8})});
    XnnTensor bias({.type = Type::kFP16,
                    .shape = {2},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP16>({1, 2})});
    XnnTensor output = FullyConnected(input, weights, bias);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    input = Cast(input, Type::kFP32);
    XnnTensor weights({.type = Type::kFP32,
                       .shape = {2, 4},
                       .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                           {1, 2, 3, 4, 5, 6, 7, 8})});
    XnnTensor bias(
        {.type = Type::kFP32,
         .shape = {2},
         .buffer = OwningCpuBuffer::Copy<Type::kFP32>({1.0f, 2.0f})});
    XnnTensor output = FullyConnected(input, weights, bias);
    output = Cast(output, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, BatchMatMul) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor x({.type = Type::kFP16, .shape = {1, 3, 4}});
    XnnTensor y({.type = Type::kFP16, .shape = {1, 4, 2}});
    XnnTensor output = BatchMatMul(x, y);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor x({.type = Type::kFP16, .shape = {1, 3, 4}});
    XnnTensor y({.type = Type::kFP16, .shape = {1, 4, 2}});
    XnnTensor x_fp32 = Cast(x, Type::kFP32);
    XnnTensor y_fp32 = Cast(y, Type::kFP32);
    XnnTensor output = BatchMatMul(x_fp32, y_fp32);
    output = Cast(output, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, TransposeConv2D) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor filter({.type = Type::kFP32,
                      .shape = {8, 3, 3, 3},
                      .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                          std::vector<float>(8 * 3 * 3 * 3, 1.0f))});
    XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
    XnnTensor bias({.type = Type::kFP16,
                    .shape = {8},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP16>(
                        std::vector<float>(8, 1.0f))});
    XnnTensor output = TransposeConv2D(filter, input, bias, {1, 5, 5, 8},
                                       litert::tensor::kPaddingSame,
                                       /*stride_h=*/1, /*stride_w=*/1);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor filter({.type = Type::kFP32,
                      .shape = {8, 3, 3, 3},
                      .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                          std::vector<float>(8 * 3 * 3 * 3, 1.0f))});
    XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
    XnnTensor input_fp32 = Cast(input, Type::kFP32);
    XnnTensor bias({.type = Type::kFP32,
                    .shape = {8},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                        std::vector<float>(8, 1.0f))});
    XnnTensor output = TransposeConv2D(filter, input_fp32, bias, {1, 5, 5, 8},
                                       litert::tensor::kPaddingSame,
                                       /*stride_h=*/1, /*stride_w=*/1);
    output = Cast(output, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FallbackTest, Conv2D) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
    XnnTensor filter({.type = Type::kFP32,
                      .shape = {8, 3, 3, 3},
                      .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                          std::vector<float>(8 * 3 * 3 * 3, 1.0f))});
    XnnTensor bias({.type = Type::kFP32,
                    .shape = {8},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                        std::vector<float>(8, 1.0f))});
    XnnTensor output = Conv2D(input, filter, bias, /*stride_h=*/1,
                              /*stride_w=*/1, litert::tensor::kPaddingSame);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
    XnnTensor input_fp32 = Cast(input, Type::kFP32);
    XnnTensor filter({.type = Type::kFP32,
                      .shape = {8, 3, 3, 3},
                      .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                          std::vector<float>(8 * 3 * 3 * 3, 1.0f))});
    XnnTensor bias({.type = Type::kFP32,
                    .shape = {8},
                    .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                        std::vector<float>(8, 1.0f))});
    XnnTensor output = Conv2D(input_fp32, filter, bias, /*stride_h=*/1,
                              /*stride_w=*/1, litert::tensor::kPaddingSame);
    output = Cast(output, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

class Fp16ToFp32FineGrainedOpSupportTest : public testing::Test {
 public:
  void SetUp() override {
#if XNN_ARCH_ARM64
#if !XNN_ENABLE_ARM_FP16_VECTOR
    GTEST_SKIP();
#else
    mock_config_.arch_flags |= xnn_arch_arm_neon_fp16_arith;
#endif
#elif XNN_ARCH_X86_64
#if !XNN_ENABLE_F16C || !XNN_ENABLE_AVX2 || !XNN_ENABLE_SSE2
    GTEST_SKIP();
#else
    mock_config_.arch_flags |= xnn_arch_x86_sse2;
    mock_config_.arch_flags |= xnn_arch_x86_avx;
    mock_config_.arch_flags |= xnn_arch_x86_f16c;
    mock_config_.arch_flags |= xnn_arch_x86_fma3;
    mock_config_.arch_flags |= xnn_arch_x86_avx2;
#endif
#else
    GTEST_SKIP();
#endif
  }

  void TearDown() override { xnn_reset_hardware_config(); }

  xnn_hardware_config mock_config_{};
};

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, AbsAndElu) {
  xnn_set_hardware_config(&mock_config_);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> graph, BuildXnnpackGraph([] {
        XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor output = Abs(input);
        output = Elu(output);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph, BuildXnnpackGraph([] {
        XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor output = Abs(input);
        output = Elu(output);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest,
       TransparentAbsHandlesRewrittenInputs) {
  xnn_set_hardware_config(&mock_config_);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> graph, BuildXnnpackGraph([] {
        XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor output = Elu(input);
        output = Abs(output);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph, BuildXnnpackGraph([] {
        XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor output = Elu(input);
        output = Abs(output);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, NegLogisticAdd) {
  xnn_set_hardware_config(&mock_config_);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> graph, BuildXnnpackGraph([] {
        XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor b({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor a_neg = Neg(a);
        XnnTensor a_sig = Logistic(a_neg);
        XnnTensor b_neg = Neg(b);
        XnnTensor output = Add(a_sig, b_neg);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph, BuildXnnpackGraph([] {
        XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor b({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor a_neg = Neg(a);
        XnnTensor a_sig = Logistic(a_neg);
        XnnTensor b_neg = Neg(b);
        XnnTensor output = Add(a_sig, b_neg);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, SoftmaxTest) {
  xnn_set_hardware_config(&mock_config_);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<XnnpackGraph> graph, [] {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor output = Softmax(input);
    return BuildXnnpackGraph({output});
  }());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph, [] {
        XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor output = Softmax(input);
        return BuildXnnpackGraph({output});
      }());

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, FullyConnected) {
  xnn_set_hardware_config(&mock_config_);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> graph, BuildXnnpackGraph([] {
        XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor weights({.type = Type::kFP16,
                           .shape = {2, 4},
                           .buffer = OwningCpuBuffer::Copy<Type::kFP16>(
                               {1, 2, 3, 4, 5, 6, 7, 8})});
        XnnTensor output = FullyConnected(input, weights);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph, BuildXnnpackGraph([] {
        XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
        XnnTensor weights({.type = Type::kFP16,
                           .shape = {2, 4},
                           .buffer = OwningCpuBuffer::Copy<Type::kFP16>(
                               {1, 2, 3, 4, 5, 6, 7, 8})});
        XnnTensor output = FullyConnected(input, weights);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, BatchMatMul) {
  xnn_set_hardware_config(&mock_config_);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> graph, BuildXnnpackGraph([] {
        XnnTensor x({.type = Type::kFP16, .shape = {1, 3, 4}});
        XnnTensor y({.type = Type::kFP16, .shape = {1, 4, 2}});
        XnnTensor output = BatchMatMul(x, y);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph, BuildXnnpackGraph([] {
        XnnTensor x({.type = Type::kFP16, .shape = {1, 3, 4}});
        XnnTensor y({.type = Type::kFP16, .shape = {1, 4, 2}});
        XnnTensor output = BatchMatMul(x, y);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, TransposeConv2D) {
  xnn_set_hardware_config(&mock_config_);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> graph, BuildXnnpackGraph([] {
        XnnTensor filter({.type = Type::kFP32,
                          .shape = {8, 3, 3, 3},
                          .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                              std::vector<float>(8 * 3 * 3 * 3, 1.0f))});
        XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
        XnnTensor bias({.type = Type::kFP16,
                        .shape = {8},
                        .buffer = OwningCpuBuffer::Copy<Type::kFP16>(
                            std::vector<float>(8, 1.0f))});
        XnnTensor output = TransposeConv2D(filter, input, bias, {1, 5, 5, 8},
                                           litert::tensor::kPaddingSame,
                                           /*stride_h=*/1, /*stride_w=*/1);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph, BuildXnnpackGraph([] {
        XnnTensor filter({.type = Type::kFP32,
                          .shape = {8, 3, 3, 3},
                          .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                              std::vector<float>(8 * 3 * 3 * 3, 1.0f))});
        XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
        XnnTensor bias({.type = Type::kFP16,
                        .shape = {8},
                        .buffer = OwningCpuBuffer::Copy<Type::kFP16>(
                            std::vector<float>(8, 1.0f))});
        XnnTensor output = TransposeConv2D(filter, input, bias, {1, 5, 5, 8},
                                           litert::tensor::kPaddingSame,
                                           /*stride_h=*/1, /*stride_w=*/1);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, Conv2D) {
  xnn_set_hardware_config(&mock_config_);

  const bool vmulcaddc_supported = xnn_init_f16_vmulcaddc_config() != nullptr;

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> graph, BuildXnnpackGraph([] {
        XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
        XnnTensor filter({.type = Type::kFP32,
                          .shape = {8, 3, 3, 3},
                          .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                              std::vector<float>(8 * 3 * 3 * 3, 1.0f))});
        XnnTensor bias({.type = Type::kFP32,
                        .shape = {8},
                        .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                            std::vector<float>(8, 1.0f))});
        XnnTensor output = Conv2D(input, filter, bias, /*stride_h=*/1,
                                  /*stride_w=*/1, litert::tensor::kPaddingSame);
        return std::vector<litert::tensor::TensorHandle>({output});
      }()));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph,
      BuildXnnpackGraph([vmulcaddc_supported] {
        XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
        XnnTensor filter({.type = Type::kFP32,
                          .shape = {8, 3, 3, 3},
                          .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                              std::vector<float>(8 * 3 * 3 * 3, 1.0f))});
        XnnTensor bias({.type = Type::kFP32,
                        .shape = {8},
                        .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
                            std::vector<float>(8, 1.0f))});
        if (vmulcaddc_supported) {
          XnnTensor output =
              Conv2D(input, filter, bias, /*stride_h=*/1,
                     /*stride_w=*/1, litert::tensor::kPaddingSame);
          return std::vector<litert::tensor::TensorHandle>({output});
        } else {
          XnnTensor input_fp32 = Cast(input, Type::kFP32);
          XnnTensor output = Conv2D(input_fp32, filter, bias,
                                    /*stride_h=*/1, /*stride_w=*/1,
                                    litert::tensor::kPaddingSame);
          output = Cast(output, Type::kFP16);
          return std::vector<litert::tensor::TensorHandle>({output});
        }
      }()));

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

struct UnaryOpParam {
  std::string name;
  std::function<XnnTensor(XnnTensor)> op_builder;
};

class Fp16ToFp32FallbackUnaryOpTest
    : public Fp16ToFp32FallbackTest,
      public testing::WithParamInterface<UnaryOpParam> {};

TEST_P(Fp16ToFp32FallbackUnaryOpTest, Rewrite) {
  const auto& param = GetParam();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(std::unique_ptr<XnnpackGraph> graph, [&] {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor output = param.op_builder(input);
    return BuildXnnpackGraph({output});
  }());

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<XnnpackGraph> expected_graph, [&] {
        XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
        // These ops have software emulation fallbacks and will therefore not be
        // converted.
        if (param.name == "Abs" || param.name == "Cos" || param.name == "Sin") {
          XnnTensor output = param.op_builder(input);
          return BuildXnnpackGraph({output});
        } else {
          XnnTensor input_fp32 = Cast(input, Type::kFP32);
          XnnTensor output_fp32 = param.op_builder(input_fp32);
          XnnTensor output = Cast(output_fp32, Type::kFP16);
          return BuildXnnpackGraph({output});
        }
      }());

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

INSTANTIATE_TEST_SUITE_P(
    UnaryOps, Fp16ToFp32FallbackUnaryOpTest,
    testing::ValuesIn<UnaryOpParam>({
        {"Abs", [](XnnTensor x) { return Abs(x); }},
        {"Relu", [](XnnTensor x) { return Relu(x); }},
        {"Elu", [](XnnTensor x) { return Elu(x); }},
        {"ApproxGelu",
         [](XnnTensor x) { return Gelu(x, /*approximate=*/true); }},
        {"Cos", [](XnnTensor x) { return Cos(x); }},
        {"Exp", [](XnnTensor x) { return Exp(x); }},
        {"Gelu", [](XnnTensor x) { return Gelu(x, /*approximate=*/false); }},
        {"HardSwish", [](XnnTensor x) { return HardSwish(x); }},
        {"LeakyRelu", [](XnnTensor x) { return LeakyRelu(x); }},
        {"Log", [](XnnTensor x) { return Log(x); }},
        {"Neg", [](XnnTensor x) { return Neg(x); }},
        {"Logistic", [](XnnTensor x) { return Logistic(x); }},
        {"Sin", [](XnnTensor x) { return Sin(x); }},
        {"Square", [](XnnTensor x) { return Square(x); }},
        {"Sqrt", [](XnnTensor x) { return Sqrt(x); }},
        {"Tanh", [](XnnTensor x) { return Tanh(x); }},
        {"Rsqrt", [](XnnTensor x) { return Rsqrt(x); }},
        {"Ceil", [](XnnTensor x) { return Ceil(x); }},
        {"Floor", [](XnnTensor x) { return Floor(x); }},
        {"Round", [](XnnTensor x) { return Round(x); }},
    }),
    [](const testing::TestParamInfo<Fp16ToFp32FallbackUnaryOpTest::ParamType>&
           info) { return info.param.name; });

struct BinaryOpParam {
  std::string name;
  std::function<XnnTensor(XnnTensor, XnnTensor)> op_builder;
};

class Fp16ToFp32FallbackBinaryOpTest
    : public Fp16ToFp32FallbackTest,
      public testing::WithParamInterface<BinaryOpParam> {};

TEST_P(Fp16ToFp32FallbackBinaryOpTest, Rewrite) {
  const auto& param = GetParam();
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor b({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor output = param.op_builder(a, b);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor a({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor a_fp32 = Cast(a, Type::kFP32);
    XnnTensor b({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor b_fp32 = Cast(b, Type::kFP32);
    XnnTensor output_fp32 = param.op_builder(a_fp32, b_fp32);
    XnnTensor output = Cast(output_fp32, Type::kFP16);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(graph->GetSubgraph(),
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, NoRewriteAfterFp16Rewrite) {
  xnn_set_hardware_config(&mock_config_);

  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP32, .shape = {3, 4}});
    XnnTensor output = Abs(input);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor input({.type = Type::kFP32, .shape = {3, 4}});
    XnnTensor output = Abs(input);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }

  // We expect the graph to be in the FP16 state after rewrite.
  // So we run rewrite on expected_graph too.
  ASSERT_TRUE(xnn_subgraph_rewrite_for_fp16(expected_graph->GetSubgraph()));

  xnn_subgraph_t subgraph = graph->GetSubgraph();

  // Rewrite to FP16.
  ASSERT_TRUE(xnn_subgraph_rewrite_for_fp16(subgraph));

  // Run fallback. It should be a no-op because native FP16 is supported.
  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  // The graph should match the rewritten FP16 graph.
  EXPECT_THAT(graph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

struct Qd8FcSubgraph {
  xnn_subgraph_t subgraph = nullptr;
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  uint32_t convert_output_id = XNN_INVALID_VALUE_ID;
  uint32_t weights_id = XNN_INVALID_VALUE_ID;
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  std::vector<float> weights_scale = {1.0f, 1.0f};
  std::vector<int8_t> weights_data = {1, 2, 3, 4, 5, 6, 7, 8};

  void Build(enum xnn_datatype input_datatype,
             enum xnn_datatype output_datatype,
             enum xnn_datatype quantized_datatype = xnn_datatype_qdint8,
             bool inline_lhs_packing = false) {
    ASSERT_EQ(xnn_initialize(nullptr), xnn_status_success);
    ASSERT_EQ(
        xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0, &subgraph),
        xnn_status_success);

    std::vector<size_t> input_dims = {3, 4};
    std::vector<size_t> weights_dims = {2, 4};
    std::vector<size_t> output_dims = {3, 2};

    // Define Input (external)
    ASSERT_EQ(xnn_define_tensor_value(subgraph, input_datatype,
                                      input_dims.size(), input_dims.data(),
                                      /*data=*/nullptr, /*external_id=*/0,
                                      XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
              xnn_status_success);

    // Define Temp (qdint8, internal)
    ASSERT_EQ(
        xnn_define_dynamically_quantized_tensor_value(
            subgraph, xnn_datatype_qdint8, input_dims.size(),
            /*num_nonbatch_dims=*/1, input_dims.data(), XNN_INVALID_VALUE_ID,
            /*flags=*/0, &convert_output_id),
        xnn_status_success);

    // Define Convert Node (type 6)
    ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_convert,
                               /*params=*/nullptr, input_id, convert_output_id,
                               /*flags=*/0),
              xnn_status_success);

    // Define Weights (static, qcint8)
    ASSERT_EQ(xnn_define_channelwise_quantized_tensor_value(
                  subgraph, xnn_datatype_qcint8, weights_scale.data(),
                  weights_dims.size(), /*channel_dim=*/0, weights_dims.data(),
                  weights_data.data(), XNN_INVALID_VALUE_ID, /*flags=*/0,
                  &weights_id),
              xnn_status_success);

    // Define Output (external)
    ASSERT_EQ(
        xnn_define_tensor_value(subgraph, output_datatype, output_dims.size(),
                                output_dims.data(),
                                /*data=*/nullptr, /*external_id=*/1,
                                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
        xnn_status_success);

    // Define Fully Connected Node
    ASSERT_EQ(xnn_define_fully_connected(
                  subgraph, -INFINITY, INFINITY, convert_output_id, weights_id,
                  XNN_INVALID_VALUE_ID, output_id, /*flags=*/0),
              xnn_status_success);

    subgraph->values[convert_output_id].datatype = quantized_datatype;
    if (inline_lhs_packing) {
      xnn_node& fully_connected = subgraph->nodes[1];
      fully_connected.inputs[0] = input_id;
      fully_connected.flags |= XNN_FLAG_INLINE_LHS_PACKING;
      fully_connected.packed_input_datatype = quantized_datatype;
      subgraph->nodes[0].type = xnn_node_type_invalid;
    }
  }
};

TEST_F(Fp16ToFp32FallbackTest, QuantizedFullyConnectedWithoutNativeFp16) {
  for (xnn_datatype datatype :
       {xnn_datatype_qdint8, xnn_datatype_qduint8, xnn_datatype_qpint8}) {
    SCOPED_TRACE(datatype);
    for (bool inline_lhs_packing : {false, true}) {
      SCOPED_TRACE(inline_lhs_packing);
      Qd8FcSubgraph builder;
      ASSERT_NO_FATAL_FAILURE(builder.Build(xnn_datatype_fp32,
                                            xnn_datatype_fp16, datatype,
                                            inline_lhs_packing));
      std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)>
          subgraph_guard(builder.subgraph, xnn_delete_subgraph);

      ASSERT_EQ(xnn_subgraph_fallback_from_fp16_to_fp32(builder.subgraph, 0),
                xnn_status_success);

      size_t fully_connected_count = 0;
      for (size_t node_id = 0; node_id < builder.subgraph->num_nodes;
           ++node_id) {
        const xnn_node& node = builder.subgraph->nodes[node_id];
        if (node.type == xnn_node_type_fully_connected) {
          ++fully_connected_count;
          EXPECT_EQ(builder.subgraph->values[node.outputs[0]].datatype,
                    xnn_datatype_fp32);
        }
      }
      EXPECT_EQ(fully_connected_count, 1);
      EXPECT_EQ(builder.subgraph->values[builder.output_id].datatype,
                xnn_datatype_fp16);
    }
  }
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest,
       InlineQdint8FullyConnectedKeepsFp16) {
  xnn_set_hardware_config(&mock_config_);

  Qd8FcSubgraph builder;
  ASSERT_NO_FATAL_FAILURE(builder.Build(xnn_datatype_fp32, xnn_datatype_fp16,
                                        xnn_datatype_qdint8, true));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph_guard(
      builder.subgraph, xnn_delete_subgraph);

  Qd8FcSubgraph expected_builder;
  ASSERT_NO_FATAL_FAILURE(expected_builder.Build(
      xnn_datatype_fp32, xnn_datatype_fp16, xnn_datatype_qdint8, true));
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)>
      expected_subgraph_guard(expected_builder.subgraph, xnn_delete_subgraph);

  ASSERT_EQ(xnn_subgraph_fallback_from_fp16_to_fp32(builder.subgraph, 0),
            xnn_status_success);
  EXPECT_THAT(builder.subgraph, IsIsomorphicTo(expected_builder.subgraph));
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, Fp16ToQdint8Convert) {
  xnn_set_hardware_config(&mock_config_);

  Qd8FcSubgraph builder;
  builder.Build(xnn_datatype_fp16, xnn_datatype_fp16);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph_guard(
      builder.subgraph, xnn_delete_subgraph);

  Qd8FcSubgraph expected_builder;
  expected_builder.Build(xnn_datatype_fp16, xnn_datatype_fp16);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)>
      expected_subgraph_guard(expected_builder.subgraph, xnn_delete_subgraph);

  // Run fallback. Since native FP16 is supported (via mock_config_),
  // and all ops in the graph (Convert FP16->qd8, FC qd8->f16) are supported,
  // it should be a no-op (0 changes).
  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(builder.subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  // The graph should match the expected FP16 graph.
  EXPECT_THAT(builder.subgraph, IsIsomorphicTo(expected_builder.subgraph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FallbackTest, Fp16ToQdint8ConvertFallback) {
  Qd8FcSubgraph builder;
  builder.Build(xnn_datatype_fp16, xnn_datatype_fp16);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph_guard(
      builder.subgraph, xnn_delete_subgraph);

  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor temp_fp32_in = Cast(input, Type::kFP32);

    XnnTensor weights(
        {.type = Type::kI8,
         .shape = {2, 4},
         .buffer = OwningCpuBuffer::Copy<Type::kI8>({1, 2, 3, 4, 5, 6, 7, 8})});
    weights.SetQuantization(
        std::make_shared<litert::tensor::PerChannelAffineQuantization>(
            /*scales=*/std::vector<float>{1.0f, 1.0f},
            /*zero_points=*/std::vector<int64_t>{0, 0},
            /*quantized_dimension=*/0));

    XnnTensor temp_fp32_out = FullyConnected(temp_fp32_in, weights);
    XnnTensor output = Cast(temp_fp32_out, Type::kFP16);

    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }

  // Run fallback. Since FP16 is disabled, it should rewrite it.
  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(builder.subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  // The graph should match the expected rewritten graph.
  EXPECT_THAT(builder.subgraph, IsIsomorphicTo(expected_graph));
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, ElideType6Convert) {
  xnn_set_hardware_config(&mock_config_);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(
      xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0, &subgraph),
      xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph_guard(
      subgraph, xnn_delete_subgraph);

  std::vector<size_t> dims = {3, 4};

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp16, dims.size(),
                                    dims.data(),
                                    /*data=*/nullptr, /*external_id=*/0,
                                    XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);

  uint32_t temp_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp16, dims.size(),
                                    dims.data(),
                                    /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                                    /*flags=*/0, &temp_id),
            xnn_status_success);

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp16, dims.size(),
                                    dims.data(),
                                    /*data=*/nullptr, /*external_id=*/1,
                                    XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  // Node 0: Convert (FP16->FP16, type 6)
  struct xnn_node* node = xnn_subgraph_new_node(subgraph);
  ASSERT_NE(node, nullptr);
  xnn_init_convert_node(node, input_id, temp_id, /*flags=*/0);

  // Node 1: Abs (FP16)
  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_abs,
                             /*params=*/nullptr, temp_id, output_id,
                             /*flags=*/0),
            xnn_status_success);

  // Expected graph: Input -> Abs -> Output (no convert)
  std::unique_ptr<XnnpackGraph> expected_graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor output = Abs(input);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(expected_graph,
                                    BuildXnnpackGraph({output}));
  }

  // Run fallback. Convert should be elided.
  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  // The graph should match the expected graph (only Abs).
  EXPECT_THAT(subgraph, IsIsomorphicTo(expected_graph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest, DontElideType6ConvertWhenExternal) {
  xnn_set_hardware_config(&mock_config_);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(
      xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0, &subgraph),
      xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph_guard(
      subgraph, xnn_delete_subgraph);

  std::vector<size_t> dims = {3, 4};

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp16, dims.size(),
                                    dims.data(),
                                    /*data=*/nullptr, /*external_id=*/0,
                                    XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(subgraph, xnn_datatype_fp16, dims.size(),
                                    dims.data(),
                                    /*data=*/nullptr, /*external_id=*/1,
                                    XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  // Node 0: Convert (FP16->FP16, type 6)
  struct xnn_node* node = xnn_subgraph_new_node(subgraph);
  ASSERT_NE(node, nullptr);
  xnn_init_convert_node(node, input_id, output_id, /*flags=*/0);

  // Expected graph: same as starting graph (must keep the convert)
  xnn_subgraph_t expected_subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0,
                                &expected_subgraph),
            xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)>
      expected_subgraph_guard(expected_subgraph, xnn_delete_subgraph);

  uint32_t exp_input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                expected_subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &exp_input_id),
            xnn_status_success);

  uint32_t exp_output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                expected_subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                /*data=*/nullptr, /*external_id=*/1,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &exp_output_id),
            xnn_status_success);

  struct xnn_node* exp_node = xnn_subgraph_new_node(expected_subgraph);
  ASSERT_NE(exp_node, nullptr);
  xnn_init_convert_node(exp_node, exp_input_id, exp_output_id, /*flags=*/0);

  // Run fallback. Convert should NOT be elided.
  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  // The graph should still match the expected graph (with convert).
  EXPECT_THAT(subgraph, IsIsomorphicTo(expected_subgraph));

  xnn_reset_hardware_config();
}

TEST_F(Fp16ToFp32FallbackTest, OverflowOutputSizeReturnsError) {
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0,
                                &subgraph),
            xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  const std::vector<size_t> dims = {3, 4};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                /*data=*/nullptr, /*external_id=*/1,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_square, /*params=*/nullptr,
                             input_id, output_id, /*flags=*/0),
            xnn_status_success);

  // Artificially simulate an overflowing shape on the output value so that
  // xnn_tensor_get_size returns SIZE_MAX during rewrite.
  subgraph->values[output_id].shape.dim[0] = SIZE_MAX;

  EXPECT_EQ(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                    /*optimization_flags=*/0),
            xnn_status_out_of_memory);
}

TEST_F(Fp16ToFp32FallbackTest, OverflowStaticInputSizeReturnsError) {
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0,
                                &subgraph),
            xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  uint16_t static_data[4] = {0, 0, 0, 0};
  const std::vector<size_t> dims = {2, 2};
  uint32_t static_input_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                static_data, XNN_INVALID_VALUE_ID, /*flags=*/0,
                &static_input_id),
            xnn_status_success);

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, dims.size(), dims.data(),
                /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_square, /*params=*/nullptr,
                             static_input_id, output_id, /*flags=*/0),
            xnn_status_success);

  // Simulate an overflowing shape on the static value.
  subgraph->values[static_input_id].shape.dim[0] = SIZE_MAX;

  EXPECT_EQ(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                    /*optimization_flags=*/0),
            xnn_status_out_of_memory);
}

xnn_node* FindNode(xnn_subgraph_t subgraph, xnn_node_type type) {
  for (uint32_t i = 0; i < subgraph->num_nodes; ++i) {
    if (subgraph->nodes[i].type == type) {
      return &subgraph->nodes[i];
    }
  }
  return nullptr;
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest,
       FullyConnectedConvertsRewrittenInputBackToFp16) {
  xnn_set_hardware_config(&mock_config_);
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0,
                                &subgraph),
            xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  const std::vector<size_t> input_dims = {3, 4};
  const std::vector<size_t> weight_dims = {2, 4};
  const std::vector<size_t> output_dims = {3, 2};
  uint16_t weights_data[8] = {0};

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  uint32_t mid_id = XNN_INVALID_VALUE_ID;
  uint32_t weights_id = XNN_INVALID_VALUE_ID;
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, input_dims.size(),
                input_dims.data(), /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, input_dims.size(),
                input_dims.data(), /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &mid_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, weight_dims.size(),
                weight_dims.data(), weights_data, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &weights_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, output_dims.size(),
                output_dims.data(), /*data=*/nullptr, /*external_id=*/1,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_sign, /*params=*/nullptr,
                             input_id, mid_id, /*flags=*/0),
            xnn_status_success);
  ASSERT_EQ(xnn_define_fully_connected(subgraph, -INFINITY, INFINITY, mid_id,
                                       weights_id, XNN_INVALID_VALUE_ID,
                                       output_id, /*flags=*/0),
            xnn_status_success);

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* fc_after = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_after, nullptr);
  EXPECT_EQ(subgraph->values[fc_after->inputs[0]].datatype, xnn_datatype_fp16);
  EXPECT_EQ(subgraph->values[fc_after->inputs[1]].datatype, xnn_datatype_fp16);
  EXPECT_EQ(subgraph->values[fc_after->outputs[0]].datatype, xnn_datatype_fp16);
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest,
       FullyConnectedFp32OutputDoesNotConvertRewrittenInputToFp16) {
  xnn_set_hardware_config(&mock_config_);
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0,
                                &subgraph),
            xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  const std::vector<size_t> input_dims = {3, 4};
  const std::vector<size_t> weight_dims = {2, 4};
  const std::vector<size_t> output_dims = {3, 2};
  uint16_t weights_data[8] = {0};

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  uint32_t mid_fp16_id = XNN_INVALID_VALUE_ID;
  uint32_t mid_fp32_id = XNN_INVALID_VALUE_ID;
  uint32_t weights_id = XNN_INVALID_VALUE_ID;
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, input_dims.size(),
                input_dims.data(), /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, input_dims.size(),
                input_dims.data(), /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &mid_fp16_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, input_dims.size(),
                input_dims.data(), /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &mid_fp32_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, weight_dims.size(),
                weight_dims.data(), weights_data, XNN_INVALID_VALUE_ID,
                /*flags=*/0, &weights_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp32, output_dims.size(),
                output_dims.data(), /*data=*/nullptr, /*external_id=*/1,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_sign, /*params=*/nullptr,
                             input_id, mid_fp16_id, /*flags=*/0),
            xnn_status_success);
  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                             mid_fp16_id, mid_fp32_id, /*flags=*/0),
            xnn_status_success);
  ASSERT_EQ(xnn_define_fully_connected(subgraph, -INFINITY, INFINITY,
                                       mid_fp32_id, weights_id,
                                       XNN_INVALID_VALUE_ID, output_id,
                                       /*flags=*/0),
            xnn_status_success);

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* fc_after = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_after, nullptr);
  EXPECT_EQ(subgraph->values[fc_after->inputs[0]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[fc_after->inputs[1]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[fc_after->outputs[0]].datatype, xnn_datatype_fp32);
}

TEST_F(Fp16ToFp32FineGrainedOpSupportTest,
       BatchMatMulConvertsRewrittenInputBackToFp16) {
  xnn_set_hardware_config(&mock_config_);
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);

  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/3, /*flags=*/0,
                                &subgraph),
            xnn_status_success);
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> auto_subgraph(
      subgraph, xnn_delete_subgraph);

  const std::vector<size_t> lhs_dims = {1, 3, 4};
  const std::vector<size_t> rhs_dims = {1, 4, 2};
  const std::vector<size_t> output_dims = {1, 3, 2};

  uint32_t lhs_id = XNN_INVALID_VALUE_ID;
  uint32_t mid_id = XNN_INVALID_VALUE_ID;
  uint32_t rhs_id = XNN_INVALID_VALUE_ID;
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, lhs_dims.size(), lhs_dims.data(),
                /*data=*/nullptr, /*external_id=*/0,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &lhs_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, lhs_dims.size(), lhs_dims.data(),
                /*data=*/nullptr, XNN_INVALID_VALUE_ID, /*flags=*/0, &mid_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, rhs_dims.size(), rhs_dims.data(),
                /*data=*/nullptr, /*external_id=*/1,
                XNN_VALUE_FLAG_EXTERNAL_INPUT, &rhs_id),
            xnn_status_success);
  ASSERT_EQ(xnn_define_tensor_value(
                subgraph, xnn_datatype_fp16, output_dims.size(),
                output_dims.data(), /*data=*/nullptr, /*external_id=*/2,
                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id),
            xnn_status_success);

  ASSERT_EQ(xnn_define_unary(subgraph, xnn_unary_sign, /*params=*/nullptr,
                             lhs_id, mid_id, /*flags=*/0),
            xnn_status_success);
  ASSERT_EQ(xnn_define_batch_matrix_multiply(subgraph, mid_id, rhs_id,
                                             output_id, /*flags=*/0),
            xnn_status_success);

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* bmm_after =
      FindNode(subgraph, xnn_node_type_batch_matrix_multiply);
  ASSERT_NE(bmm_after, nullptr);
  EXPECT_EQ(subgraph->values[bmm_after->inputs[0]].datatype, xnn_datatype_fp16);
  EXPECT_EQ(subgraph->values[bmm_after->inputs[1]].datatype, xnn_datatype_fp16);
  EXPECT_EQ(subgraph->values[bmm_after->outputs[0]].datatype,
            xnn_datatype_fp16);
}

TEST_F(Fp16ToFp32FallbackTest,
       ClearsPackedInputDatatypeWhenPf32GemmUnavailable_FullyConnected) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor weights({.type = Type::kFP16,
                       .shape = {2, 4},
                       .buffer = std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}});
    XnnTensor output = FullyConnected(input, weights);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  xnn_node* fc_node = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_node, nullptr);
  fc_node->flags |= XNN_FLAG_INLINE_LHS_PACKING;
  fc_node->packed_input_datatype = xnn_datatype_pfp16;

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* fc_after = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_after, nullptr);
  EXPECT_EQ(subgraph->values[fc_after->inputs[0]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[fc_after->outputs[0]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(fc_after->packed_input_datatype, xnn_datatype_invalid);
  EXPECT_EQ(fc_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST_F(Fp16ToFp32FallbackTest,
       ClearsPackedInputDatatypeWhenPf32GemmUnavailable_BatchMatMul) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor x({.type = Type::kFP16, .shape = {1, 3, 4}});
    XnnTensor y({.type = Type::kFP16, .shape = {1, 4, 2}});
    XnnTensor output = BatchMatMul(x, y);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  xnn_node* bmm_node = FindNode(subgraph, xnn_node_type_batch_matrix_multiply);
  ASSERT_NE(bmm_node, nullptr);
  bmm_node->flags |= XNN_FLAG_INLINE_LHS_PACKING;
  bmm_node->packed_input_datatype = xnn_datatype_pfp16;

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* bmm_after =
      FindNode(subgraph, xnn_node_type_batch_matrix_multiply);
  ASSERT_NE(bmm_after, nullptr);
  EXPECT_EQ(subgraph->values[bmm_after->inputs[0]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[bmm_after->outputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(bmm_after->packed_input_datatype, xnn_datatype_invalid);
  EXPECT_EQ(bmm_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST_F(Fp16ToFp32FallbackTest,
       ClearsPackedInputDatatypeWhenPf32GemmUnavailable_Conv2D) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
    XnnTensor filter({.type = Type::kFP16,
                      .shape = {8, 3, 3, 3},
                      .buffer = std::vector<float>(8 * 3 * 3 * 3, 1.0f)});
    XnnTensor bias({.type = Type::kFP32,
                    .shape = {8},
                    .buffer = std::vector<float>(8, 1.0f)});
    XnnTensor output = Conv2D(input, filter, bias, /*stride_h=*/1,
                              /*stride_w=*/1, litert::tensor::kPaddingSame);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  xnn_node* conv_node = FindNode(subgraph, xnn_node_type_convolution_2d);
  ASSERT_NE(conv_node, nullptr);
  conv_node->flags |= XNN_FLAG_INLINE_LHS_PACKING;
  conv_node->packed_input_datatype = xnn_datatype_pfp16;

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* conv_after = FindNode(subgraph, xnn_node_type_convolution_2d);
  ASSERT_NE(conv_after, nullptr);
  EXPECT_EQ(subgraph->values[conv_after->inputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[conv_after->outputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(conv_after->packed_input_datatype, xnn_datatype_invalid);
  EXPECT_EQ(conv_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST_F(Fp16ToFp32FallbackTest,
       ClearsPackedInputDatatypeWhenPf32GemmUnavailable_Deconv2D) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor filter({.type = Type::kFP32,
                      .shape = {8, 3, 3, 3},
                      .buffer = std::vector<float>(8 * 3 * 3 * 3, 1.0f)});
    XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
    XnnTensor bias({.type = Type::kFP16,
                    .shape = {8},
                    .buffer = std::vector<float>(8, 1.0f)});
    XnnTensor output = TransposeConv2D(filter, input, bias, {1, 5, 5, 8},
                                       litert::tensor::kPaddingSame,
                                       /*stride_h=*/1, /*stride_w=*/1);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  xnn_node* deconv_node = FindNode(subgraph, xnn_node_type_deconvolution_2d);
  ASSERT_NE(deconv_node, nullptr);
  deconv_node->flags |= XNN_FLAG_INLINE_LHS_PACKING;
  deconv_node->packed_input_datatype = xnn_datatype_pfp16;

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* deconv_after =
      FindNode(subgraph, xnn_node_type_deconvolution_2d);
  ASSERT_NE(deconv_after, nullptr);
  EXPECT_EQ(subgraph->values[deconv_after->inputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[deconv_after->outputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(deconv_after->packed_input_datatype, xnn_datatype_invalid);
  EXPECT_EQ(deconv_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST_F(Fp16ToFp32FallbackTest, Bf16PassDoesNotModifyUnloweredFp16PackedLhs) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor weights({.type = Type::kFP16,
                       .shape = {2, 4},
                       .buffer = std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}});
    XnnTensor bf16_bias({.type = Type::kBF16, .shape = {2}});
    XnnTensor bias = Cast(Abs(bf16_bias), Type::kFP32);
    XnnTensor output = FullyConnected(input, weights, bias);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  xnn_node* fc_node = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_node, nullptr);
  ASSERT_EQ(subgraph->values[fc_node->inputs[0]].datatype, xnn_datatype_fp16);
  ASSERT_EQ(subgraph->values[fc_node->inputs[2]].datatype, xnn_datatype_fp32);
  ASSERT_EQ(subgraph->values[fc_node->outputs[0]].datatype, xnn_datatype_fp16);
  fc_node->flags |= XNN_FLAG_INLINE_LHS_PACKING;
  fc_node->packed_input_datatype = xnn_datatype_pfp16;

  ASSERT_THAT(xnn_subgraph_fallback_from_bf16_to_fp32(subgraph,
                                                      /*optimization_flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* fc_after = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_after, nullptr);
  EXPECT_EQ(subgraph->values[fc_after->inputs[0]].datatype, xnn_datatype_fp16);
  EXPECT_EQ(subgraph->values[fc_after->outputs[0]].datatype, xnn_datatype_fp16);
  EXPECT_EQ(fc_after->packed_input_datatype, xnn_datatype_pfp16);
  EXPECT_NE(fc_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

class Fp16ToFp32PackedGemmSupportTest : public testing::Test {
 public:
  void SetUp() override {
#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI
    // The host must support SME2: pf16/pf32 GEMM configs init queries the SME
    // vector length.
    const xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config == nullptr ||
        !(hardware_config->arch_flags & xnn_arch_arm_sme2)) {
      GTEST_SKIP() << "Requires Arm SME2.";
    }
    mock_config_.arch_flags |= xnn_arch_arm_sme;
    mock_config_.arch_flags |= xnn_arch_arm_sme2;
#else
    GTEST_SKIP();
#endif
    xnn_set_hardware_config(&mock_config_);
  }

  void TearDown() override { xnn_reset_hardware_config(); }

  xnn_hardware_config mock_config_{};
};

TEST_F(Fp16ToFp32PackedGemmSupportTest,
       UpdatesPackedInputDatatypeWhenLoweredToFp32_FullyConnected) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor weights({.type = Type::kFP16,
                       .shape = {2, 4},
                       .buffer = std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}});
    XnnTensor output = FullyConnected(Square(input), weights);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  ASSERT_THAT(xnn_subgraph_optimize(subgraph, /*flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* fc_after = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_after, nullptr);
  EXPECT_EQ(subgraph->values[fc_after->inputs[0]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[fc_after->outputs[0]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(fc_after->packed_input_datatype, xnn_datatype_pfp32);
  EXPECT_NE(fc_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST_F(Fp16ToFp32PackedGemmSupportTest,
       UpdatesPackedInputDatatypeWhenLoweredToFp32_BatchMatMul) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor x({.type = Type::kFP16, .shape = {1, 3, 4}});
    XnnTensor y({.type = Type::kFP16, .shape = {1, 4, 2}});
    XnnTensor output = BatchMatMul(Square(x), y);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  ASSERT_THAT(xnn_subgraph_optimize(subgraph, /*flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* bmm_after =
      FindNode(subgraph, xnn_node_type_batch_matrix_multiply);
  ASSERT_NE(bmm_after, nullptr);
  EXPECT_EQ(subgraph->values[bmm_after->inputs[0]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[bmm_after->outputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(bmm_after->packed_input_datatype, xnn_datatype_pfp32);
  EXPECT_NE(bmm_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST_F(Fp16ToFp32PackedGemmSupportTest,
       UpdatesPackedInputDatatypeWhenLoweredToFp32_Conv2D) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
    XnnTensor filter({.type = Type::kFP16,
                      .shape = {8, 3, 3, 3},
                      .buffer = std::vector<float>(8 * 3 * 3 * 3, 1.0f)});
    XnnTensor bias({.type = Type::kFP32,
                    .shape = {8},
                    .buffer = std::vector<float>(8, 1.0f)});
    XnnTensor output = Conv2D(Square(input), filter, bias, /*stride_h=*/1,
                              /*stride_w=*/1, litert::tensor::kPaddingSame);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  ASSERT_THAT(xnn_subgraph_optimize(subgraph, /*flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* conv_after = FindNode(subgraph, xnn_node_type_convolution_2d);
  ASSERT_NE(conv_after, nullptr);
  EXPECT_EQ(subgraph->values[conv_after->inputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[conv_after->outputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(conv_after->packed_input_datatype, xnn_datatype_pfp32);
  EXPECT_NE(conv_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST_F(Fp16ToFp32PackedGemmSupportTest,
       DoesNotSetPackedInputDatatypeWhenLoweredToFp32_Deconv2D) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor filter({.type = Type::kFP32,
                      .shape = {8, 3, 3, 3},
                      .buffer = std::vector<float>(8 * 3 * 3 * 3, 1.0f)});
    XnnTensor input({.type = Type::kFP16, .shape = {1, 5, 5, 3}});
    XnnTensor bias({.type = Type::kFP16,
                    .shape = {8},
                    .buffer = std::vector<float>(8, 1.0f)});
    XnnTensor output =
        TransposeConv2D(filter, Square(input), bias, {1, 5, 5, 8},
                        litert::tensor::kPaddingSame,
                        /*stride_h=*/1, /*stride_w=*/1);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  ASSERT_THAT(xnn_subgraph_optimize(subgraph, /*flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* deconv_after =
      FindNode(subgraph, xnn_node_type_deconvolution_2d);
  ASSERT_NE(deconv_after, nullptr);
  EXPECT_EQ(subgraph->values[deconv_after->inputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(subgraph->values[deconv_after->outputs[0]].datatype,
            xnn_datatype_fp32);
  EXPECT_EQ(deconv_after->packed_input_datatype, xnn_datatype_invalid);
  EXPECT_EQ(deconv_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST_F(Fp16ToFp32PackedGemmSupportTest,
       ClearsPackedInputDatatypeWhenNoInlinedLhsPackingFlagIsSet) {
  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor weights({.type = Type::kFP16,
                       .shape = {2, 4},
                       .buffer = std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}});
    XnnTensor output = FullyConnected(Square(input), weights);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  xnn_node* fc_node = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_node, nullptr);
  fc_node->flags |= XNN_FLAG_INLINE_LHS_PACKING;
  fc_node->packed_input_datatype = xnn_datatype_pfp16;

  ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(
                  subgraph, XNN_FLAG_NO_INLINED_LHS_PACKING),
              Eq(xnn_status_success));

  const xnn_node* fc_after = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_after, nullptr);
  EXPECT_EQ(subgraph->values[fc_after->inputs[0]].datatype, xnn_datatype_fp32);
  EXPECT_EQ(fc_after->packed_input_datatype, xnn_datatype_invalid);
  EXPECT_EQ(fc_after->flags & XNN_FLAG_INLINE_LHS_PACKING, 0);
}

TEST(Fp16ToFp32FallbackSme2Test, Bf16PassPreservesFp16PackedLhsInOptimize) {
  if (xnn_init_pf16_gemm_config() == nullptr ||
      xnn_init_pf32_gemm_config() == nullptr) {
    GTEST_SKIP() << "Requires pf16 and pf32 GEMM configs (Arm SME2).";
  }

  std::unique_ptr<XnnpackGraph> graph;
  {
    XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
    XnnTensor weights({.type = Type::kFP16,
                       .shape = {2, 4},
                       .buffer = std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}});
    XnnTensor bf16_bias({.type = Type::kBF16, .shape = {2}});
    XnnTensor bias = Cast(Abs(bf16_bias), Type::kFP32);
    XnnTensor output = FullyConnected(input, weights, bias);
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
  }

  xnn_subgraph_t subgraph = graph->GetSubgraph();
  ASSERT_THAT(xnn_subgraph_optimize(subgraph, /*flags=*/0),
              Eq(xnn_status_success));

  const xnn_node* fc_after = FindNode(subgraph, xnn_node_type_fully_connected);
  ASSERT_NE(fc_after, nullptr);
  EXPECT_EQ(subgraph->values[fc_after->outputs[0]].datatype, xnn_datatype_fp16);
  EXPECT_EQ(fc_after->packed_input_datatype, xnn_datatype_pfp16);
}

INSTANTIATE_TEST_SUITE_P(
    BinaryOps, Fp16ToFp32FallbackBinaryOpTest,
    testing::ValuesIn<BinaryOpParam>({
        {"Add", [](XnnTensor a, XnnTensor b) { return Add(a, b); }},
        {"Sub", [](XnnTensor a, XnnTensor b) { return Sub(a, b); }},
        {"Mul", [](XnnTensor a, XnnTensor b) { return Mul(a, b); }},
        {"Div", [](XnnTensor a, XnnTensor b) { return Div(a, b); }},
        {"Maximum", [](XnnTensor a, XnnTensor b) { return Maximum(a, b); }},
        {"Minimum", [](XnnTensor a, XnnTensor b) { return Minimum(a, b); }},
        {"PRelu", [](XnnTensor a, XnnTensor b) { return PRelu(a, b); }},
    }),
    [](const testing::TestParamInfo<Fp16ToFp32FallbackBinaryOpTest::ParamType>&
           info) { return info.param.name; });

#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C
class Fp16ConsistentArithmeticX86Test : public testing::Test {
 public:
  void TearDown() override { xnn_reset_hardware_config(); }
};

TEST_F(Fp16ConsistentArithmeticX86Test, ConsistentArithmeticLowersRsqrtToFp32) {
  xnn_hardware_config mock_full{};
  mock_full.arch_flags =
      xnn_arch_x86_avx | xnn_arch_x86_f16c | xnn_arch_x86_fma3 |
      xnn_arch_x86_avx2 | xnn_arch_x86_avx512f | xnn_arch_x86_avx512skx |
      xnn_arch_x86_avx512fp16 | xnn_arch_x86_avx512amxfp16;
  xnn_set_hardware_config(&mock_full);

  auto check_lowering = [](uint32_t flags, xnn_datatype expected_dt) {
    std::unique_ptr<XnnpackGraph> graph;
    {
      XnnTensor input({.type = Type::kFP16, .shape = {3, 4}});
      XnnTensor output = Rsqrt(input);
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph, BuildXnnpackGraph({output}));
    }
    xnn_subgraph_t subgraph = graph->GetSubgraph();
    ASSERT_THAT(xnn_subgraph_fallback_from_fp16_to_fp32(subgraph, flags),
                Eq(xnn_status_success));
    const xnn_node* unary_node = nullptr;
    for (uint32_t i = 0; i < subgraph->num_nodes; ++i) {
      if (subgraph->nodes[i].type == xnn_node_type_unary_elementwise &&
          subgraph->nodes[i].unary_operator ==
              xnn_unary_reciprocal_square_root) {
        unary_node = &subgraph->nodes[i];
        break;
      }
    }
    ASSERT_NE(unary_node, nullptr);
    EXPECT_EQ(subgraph->values[unary_node->inputs[0]].datatype, expected_dt);
    EXPECT_EQ(subgraph->values[unary_node->outputs[0]].datatype, expected_dt);
  };

  check_lowering(/*flags=*/0, xnn_datatype_fp16);
  check_lowering(XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC, xnn_datatype_fp32);
}

TEST_F(Fp16ConsistentArithmeticX86Test,
       ConsistentArithmeticBitExactAcrossX86Isas) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  const xnn_hardware_config* detected_hw = xnn_init_hardware_config();
  ASSERT_NE(detected_hw, nullptr);
  const uint64_t required_flags = xnn_arch_x86_avx | xnn_arch_x86_f16c;
  if ((detected_hw->arch_flags & required_flags) != required_flags) {
    GTEST_SKIP() << "Host CPU does not support AVX + F16C.";
  }
  const xnn_hardware_config full_hw = *detected_hw;
  xnn_hardware_config baseline_hw{};
  baseline_hw.arch_flags =
      full_hw.arch_flags &
      (xnn_arch_x86_sse | xnn_arch_x86_sse2 | xnn_arch_x86_ssse3 |
       xnn_arch_x86_sse4_1 | xnn_arch_x86_avx | xnn_arch_x86_f16c);

  // Use 2x67 = 134 elements (>128 with a non-power-of-two tail) so u32/u64/u128
  // vector loops and tail paths all execute, padded with XNN_EXTRA_BYTES for
  // SIMD overreads. Weights use small magnitudes so FC and sum_squared outputs
  // stay finite in FP16.
  constexpr size_t kRows = 2;
  constexpr size_t kCols = 67;
  constexpr size_t kNumElems = kRows * kCols;
  constexpr size_t kExtraElems = XNN_EXTRA_BYTES / sizeof(uint16_t);
  constexpr uint16_t kInputPattern[16] = {
      0x3c00, 0xbc00, 0x4000, 0xc200, 0x3800, 0x8000, 0x4400, 0x3400,
      0x3e00, 0xbe00, 0x4200, 0x3600, 0x3a00, 0xba00, 0x4100, 0x3500,
  };
  constexpr uint16_t kWeightPattern[8] = {
      0x2400, 0xa400, 0x2800, 0xa800, 0x2000, 0x8000, 0x2c00, 0xa600,
  };
  std::vector<uint16_t> input_bits(kNumElems + kExtraElems, 0);
  for (size_t i = 0; i < kNumElems; ++i) {
    input_bits[i] = kInputPattern[i % 16];
  }
  std::vector<uint16_t> weights_bits(kCols * kCols + kExtraElems, 0);
  for (size_t i = 0; i < kCols * kCols; ++i) {
    weights_bits[i] = kWeightPattern[i % 8];
  }

  struct RunOutputs {
    std::vector<uint16_t> main_out;
    std::vector<uint16_t> mean_out;
    std::vector<uint16_t> sum_sq_out;
    std::vector<uint16_t> signed_out;
    std::vector<uint16_t> sqrt_out;
  };

  auto run_with_hw = [&](const xnn_hardware_config& hw, RunOutputs* outputs) {
    xnn_set_hardware_config(&hw);
    xnn_subgraph_t subgraph_raw = nullptr;
    ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/6, /*flags=*/0,
                                  &subgraph_raw),
              xnn_status_success);
    ASSERT_NE(subgraph_raw, nullptr);
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph(
        subgraph_raw, xnn_delete_subgraph);

    const std::vector<size_t> shape = {kRows, kCols};
    const std::vector<size_t> w_shape = {kCols, kCols};
    const std::vector<size_t> reduced_shape = {kRows};
    uint32_t in_id = XNN_INVALID_VALUE_ID;
    uint32_t w_id = XNN_INVALID_VALUE_ID;
    uint32_t v0 = XNN_INVALID_VALUE_ID;
    uint32_t v1 = XNN_INVALID_VALUE_ID;
    uint32_t v2 = XNN_INVALID_VALUE_ID;
    uint32_t v3 = XNN_INVALID_VALUE_ID;
    uint32_t v_signed = XNN_INVALID_VALUE_ID;
    uint32_t out_id = XNN_INVALID_VALUE_ID;
    uint32_t mean_id = XNN_INVALID_VALUE_ID;
    uint32_t sum_sq_id = XNN_INVALID_VALUE_ID;
    uint32_t signed_out_id = XNN_INVALID_VALUE_ID;
    uint32_t sqrt_out_id = XNN_INVALID_VALUE_ID;

    ASSERT_EQ(xnn_define_tensor_value(
                  subgraph.get(), xnn_datatype_fp16, shape.size(), shape.data(),
                  /*data=*/nullptr, /*external_id=*/0,
                  XNN_VALUE_FLAG_EXTERNAL_INPUT, &in_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(
                  subgraph.get(), xnn_datatype_fp16, w_shape.size(),
                  w_shape.data(), weights_bits.data(), XNN_INVALID_VALUE_ID,
                  /*flags=*/0, &w_id),
              xnn_status_success);
    for (uint32_t* id : {&v0, &v1, &v2, &v3, &v_signed}) {
      ASSERT_EQ(xnn_define_tensor_value(
                    subgraph.get(), xnn_datatype_fp16, shape.size(),
                    shape.data(), /*data=*/nullptr, XNN_INVALID_VALUE_ID,
                    /*flags=*/0, id),
                xnn_status_success);
    }
    ASSERT_EQ(xnn_define_tensor_value(
                  subgraph.get(), xnn_datatype_fp16, shape.size(), shape.data(),
                  /*data=*/nullptr, /*external_id=*/1,
                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(
                  subgraph.get(), xnn_datatype_fp16, reduced_shape.size(),
                  reduced_shape.data(), /*data=*/nullptr, /*external_id=*/2,
                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &mean_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(
                  subgraph.get(), xnn_datatype_fp16, reduced_shape.size(),
                  reduced_shape.data(), /*data=*/nullptr, /*external_id=*/3,
                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &sum_sq_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(
                  subgraph.get(), xnn_datatype_fp16, shape.size(), shape.data(),
                  /*data=*/nullptr, /*external_id=*/4,
                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &signed_out_id),
              xnn_status_success);
    ASSERT_EQ(xnn_define_tensor_value(
                  subgraph.get(), xnn_datatype_fp16, shape.size(), shape.data(),
                  /*data=*/nullptr, /*external_id=*/5,
                  XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &sqrt_out_id),
              xnn_status_success);

    ASSERT_EQ(xnn_define_fully_connected(
                  subgraph.get(), -std::numeric_limits<float>::infinity(),
                  std::numeric_limits<float>::infinity(), in_id, w_id,
                  XNN_INVALID_VALUE_ID, v0, /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_softmax(subgraph.get(), v0, v1, /*flags=*/0),
              xnn_status_success);
    // Feed strictly positive softmax outputs to rsqrt/sqrt to avoid undefined
    // NaN-payload comparisons. Branch sqrt directly off v1 (like the
    // approxgelu -> tanh branch below) so rsqrt's FP32 fallback does not also
    // promote sqrt to FP32, and exercise negative/-0.0 inputs via in_id.
    ASSERT_EQ(xnn_define_unary(subgraph.get(), xnn_unary_reciprocal_square_root,
                               /*params=*/nullptr, v1, v2, /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph.get(), xnn_unary_approxgelu,
                               /*params=*/nullptr, v2, v3, /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph.get(), xnn_unary_tanh,
                               /*params=*/nullptr, v3, out_id, /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph.get(), xnn_unary_square_root,
                               /*params=*/nullptr, v1, sqrt_out_id,
                               /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph.get(), xnn_unary_approxgelu,
                               /*params=*/nullptr, in_id, v_signed,
                               /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_unary(subgraph.get(), xnn_unary_tanh,
                               /*params=*/nullptr, v_signed, signed_out_id,
                               /*flags=*/0),
              xnn_status_success);

    const size_t reduce_axes[1] = {1};
    ASSERT_EQ(xnn_define_static_reduce(subgraph.get(), xnn_reduce_mean,
                                       /*num_reduction_axes=*/1, reduce_axes,
                                       v0, mean_id, /*flags=*/0),
              xnn_status_success);
    ASSERT_EQ(xnn_define_static_reduce(subgraph.get(), xnn_reduce_sum_squared,
                                       /*num_reduction_axes=*/1, reduce_axes,
                                       v0, sum_sq_id, /*flags=*/0),
              xnn_status_success);

    xnn_runtime_t runtime_raw = nullptr;
    ASSERT_EQ(xnn_create_runtime_v4(subgraph.get(), /*threadpool=*/nullptr,
                                    /*weights_cache=*/nullptr,
                                    /*workspace=*/nullptr,
                                    XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC,
                                    &runtime_raw),
              xnn_status_success);
    ASSERT_NE(runtime_raw, nullptr);
    std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> runtime(
        runtime_raw, xnn_delete_runtime);
    bool saw_fp16_sqrt = false;
    for (uint32_t i = 0; i < subgraph->num_nodes; ++i) {
      const xnn_node& node = subgraph->nodes[i];
      if (node.type == xnn_node_type_unary_elementwise &&
          node.unary_operator == xnn_unary_square_root) {
        EXPECT_EQ(subgraph->values[node.inputs[0]].datatype, xnn_datatype_fp16);
        EXPECT_EQ(subgraph->values[node.outputs[0]].datatype,
                  xnn_datatype_fp16);
        saw_fp16_sqrt = true;
      }
    }
    ASSERT_TRUE(saw_fp16_sqrt);
    ASSERT_EQ(xnn_reshape_runtime(runtime.get()), xnn_status_success);

    outputs->main_out.assign(kNumElems, 0);
    outputs->mean_out.assign(kRows, 0);
    outputs->sum_sq_out.assign(kRows, 0);
    outputs->signed_out.assign(kNumElems, 0);
    outputs->sqrt_out.assign(kNumElems, 0);
    xnn_external_value external[6] = {
        {0, input_bits.data()},
        {1, outputs->main_out.data()},
        {2, outputs->mean_out.data()},
        {3, outputs->sum_sq_out.data()},
        {4, outputs->signed_out.data()},
        {5, outputs->sqrt_out.data()},
    };
    ASSERT_EQ(xnn_setup_runtime_v2(runtime.get(), 6, external),
              xnn_status_success);
    ASSERT_EQ(xnn_invoke_runtime(runtime.get()), xnn_status_success);
  };

  RunOutputs baseline_out;
  RunOutputs full_out;
  ASSERT_NO_FATAL_FAILURE(run_with_hw(baseline_hw, &baseline_out));
  ASSERT_NO_FATAL_FAILURE(run_with_hw(full_hw, &full_out));
  EXPECT_EQ(baseline_out.main_out, full_out.main_out);
  EXPECT_EQ(baseline_out.mean_out, full_out.mean_out);
  EXPECT_EQ(baseline_out.sum_sq_out, full_out.sum_sq_out);
  EXPECT_EQ(baseline_out.signed_out, full_out.signed_out);
  EXPECT_EQ(baseline_out.sqrt_out, full_out.sqrt_out);
}
#endif

TEST_F(Fp16ToFp32FallbackTest, StaticInputAllocFailDoesNotDoubleFree) {
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/1, /*flags=*/0,
                                &subgraph),
            xnn_status_success);

  xnnpack::MockAllocator mock_allocator;
  std::unique_ptr<xnnpack::MockAllocator,
                  decltype(&xnnpack::RestoreDefaultAllocator)>
      auto_mock_allocator(&mock_allocator,
                          &xnnpack::RestoreDefaultAllocator);
  xnnpack::SetUpMockAllocator(&mock_allocator);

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
}

TEST_F(Fp16ToFp32FallbackTest, StaticInputAllocSucceedsAndOwnsBuffer) {
  xnn_subgraph_t subgraph = nullptr;
  ASSERT_EQ(xnn_create_subgraph(/*external_value_ids=*/1, /*flags=*/0,
                                &subgraph),
            xnn_status_success);

  xnnpack::MockAllocator mock_allocator;
  std::unique_ptr<xnnpack::MockAllocator,
                  decltype(&xnnpack::RestoreDefaultAllocator)>
      auto_mock_allocator(&mock_allocator,
                          &xnnpack::RestoreDefaultAllocator);
  xnnpack::SetUpMockAllocator(&mock_allocator);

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
}

}  // namespace
