// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>

#include "bench/subgraph/benchmark.h"
#include "include/xnnpack.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/math.h"
#include <benchmark/benchmark.h>

namespace models {

enum class PoolingOp {
  kMax,
  kAverage,
};

template <typename T>
xnn_status DefineTensor(xnn_subgraph_t subgraph,
                        const std::array<size_t, 4>& dims, uint32_t external_id,
                        uint32_t flags, uint32_t* id_out) {
  const xnn_datatype datatype = xnn_datatype_of<T>();
  if (xnn_datatype_is_quantized(datatype)) {
    const int32_t zero_point = datatype == xnn_datatype_quint8 ? 128 : 0;
    return xnn_define_quantized_tensor_value(
        subgraph, datatype, zero_point, /*scale=*/0.5f, dims.size(),
        dims.data(), /*data=*/nullptr, external_id, flags, id_out);
  }
  return xnn_define_tensor_value(subgraph, datatype, dims.size(), dims.data(),
                                 /*data=*/nullptr, external_id, flags, id_out);
}

template <typename T>
xnn_subgraph_t Pooling(PoolingOp op, size_t h, size_t w, size_t c, uint32_t k,
                       uint32_t s, bool same_padding) {
  auto subgraph = xnnpack::CreateUniqueSubgraph(/*num_external_values=*/2, 0);
  if (!subgraph) {
    std::cerr << "failed to create subgraph" << std::endl;
    return nullptr;
  }

  std::array<size_t, 4> input_dims = {{1, h, w, c}};
  uint32_t input_id = XNN_INVALID_VALUE_ID;
  xnn_status status = DefineTensor<T>(subgraph.get(), input_dims, 0,
                                      XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id);
  if (status != xnn_status_success) {
    std::cerr << "failed to create input tensor" << std::endl;
    return nullptr;
  }

  const size_t oh = same_padding ? (h + s - 1) / s : (h - k) / s + 1;
  const size_t ow = same_padding ? (w + s - 1) / s : (w - k) / s + 1;
  std::array<size_t, 4> output_dims = {{1, oh, ow, c}};
  uint32_t output_id = XNN_INVALID_VALUE_ID;
  status = DefineTensor<T>(subgraph.get(), output_dims, 1,
                           XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id);
  if (status != xnn_status_success) {
    std::cerr << "failed to create output tensor" << std::endl;
    return nullptr;
  }

  const uint32_t flags = same_padding ? XNN_FLAG_TENSORFLOW_SAME_PADDING : 0;
  if (op == PoolingOp::kMax) {
    status = xnn_define_max_pooling_2d(
        subgraph.get(), /*input_padding_top=*/0, /*input_padding_right=*/0,
        /*input_padding_bottom=*/0, /*input_padding_left=*/0,
        /*pooling_height=*/k, /*pooling_width=*/k, /*stride_height=*/s,
        /*stride_width=*/s, /*dilation_height=*/1, /*dilation_width=*/1,
        /*output_min=*/-std::numeric_limits<float>::infinity(),
        /*output_max=*/std::numeric_limits<float>::infinity(), input_id,
        output_id, flags);
  } else {
    status = xnn_define_average_pooling_2d(
        subgraph.get(), /*input_padding_top=*/0, /*input_padding_right=*/0,
        /*input_padding_bottom=*/0, /*input_padding_left=*/0,
        /*pooling_height=*/k, /*pooling_width=*/k, /*stride_height=*/s,
        /*stride_width=*/s,
        /*output_min=*/-std::numeric_limits<float>::infinity(),
        /*output_max=*/std::numeric_limits<float>::infinity(), input_id,
        output_id, flags);
  }
  if (status != xnn_status_success) {
    std::cerr << "failed to define pooling node" << std::endl;
    return nullptr;
  }

  return subgraph.release();
}

}  // namespace models

template <typename T>
static void RunPooling(benchmark::State& state, models::PoolingOp op) {
  const size_t h = state.range(0);
  const size_t w = state.range(1);
  const size_t c = state.range(2);
  const uint32_t k = static_cast<uint32_t>(state.range(3));
  const uint32_t s = static_cast<uint32_t>(state.range(4));
  const bool same_padding = state.range(5) != 0;
  xnnpack::RunBenchmark(state, [=]() {
    return models::Pooling<T>(op, h, w, c, k, s, same_padding);
  });
}

static void FP32MaxPool(benchmark::State& state) {
  RunPooling<float>(state, models::PoolingOp::kMax);
}
static void FP16MaxPool(benchmark::State& state) {
  RunPooling<xnn_float16>(state, models::PoolingOp::kMax);
}
static void QS8MaxPool(benchmark::State& state) {
  RunPooling<xnnpack::quantized<int8_t>>(state, models::PoolingOp::kMax);
}
static void QU8MaxPool(benchmark::State& state) {
  RunPooling<xnnpack::quantized<uint8_t>>(state, models::PoolingOp::kMax);
}

static void FP32AvgPool(benchmark::State& state) {
  RunPooling<float>(state, models::PoolingOp::kAverage);
}
static void FP16AvgPool(benchmark::State& state) {
  RunPooling<xnn_float16>(state, models::PoolingOp::kAverage);
}
static void QS8AvgPool(benchmark::State& state) {
  RunPooling<xnnpack::quantized<int8_t>>(state, models::PoolingOp::kAverage);
}
static void QU8AvgPool(benchmark::State& state) {
  RunPooling<xnnpack::quantized<uint8_t>>(state, models::PoolingOp::kAverage);
}

static void PoolingArguments(benchmark::Benchmark* b) {
  b->ArgNames({"H", "W", "C", "K", "S", "Same"});
  // Large-kernel target shapes (K >= 5).
  b->Args({256, 256, 1, 13, 1, 1});
  b->Args({128, 128, 32, 9, 1, 1});
  b->Args({64, 64, 128, 9, 1, 1});
  b->Args({64, 64, 128, 7, 1, 1});
  b->Args({64, 64, 64, 7, 2, 1});
  b->Args({64, 64, 64, 5, 1, 1});
  b->Args({64, 64, 64, 5, 2, 0});
  b->Args({32, 32, 256, 5, 1, 1});
  b->Args({32, 32, 256, 9, 1, 1});
  b->Args({32, 32, 256, 13, 1, 1});
  b->Args({32, 32, 128, 13, 1, 0});
  // Small-kernel baseline shapes (K <= 3).
  b->Args({64, 64, 128, 2, 2, 0});
  b->Args({64, 64, 128, 3, 1, 1});
  b->Args({64, 64, 128, 3, 2, 1});
}

BENCHMARK(FP32MaxPool)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(PoolingArguments);

BENCHMARK(FP16MaxPool)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(PoolingArguments);

BENCHMARK(QS8MaxPool)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(PoolingArguments);

BENCHMARK(QU8MaxPool)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(PoolingArguments);

BENCHMARK(FP32AvgPool)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(PoolingArguments);

BENCHMARK(FP16AvgPool)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(PoolingArguments);

BENCHMARK(QS8AvgPool)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(PoolingArguments);

BENCHMARK(QU8AvgPool)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(PoolingArguments);
