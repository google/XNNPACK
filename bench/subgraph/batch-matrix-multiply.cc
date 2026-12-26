// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <random>
#include <vector>

#include "bench/subgraph/benchmark.h"
#include "bench/utils.h"
#include "include/xnnpack.h"
#include "test/replicable_random_device.h"
#include <benchmark/benchmark.h>

// Align a size up to XNN_EXTRA_BYTES.
#define XNN_PAD_EXTRA_BYTES(s, t) \
  (((s) + XNN_EXTRA_BYTES / sizeof(t) - 1) & ~(XNN_EXTRA_BYTES / sizeof(t) - 1))

namespace models {

struct QD8BatchMatMulWeights {
  std::vector<int8_t> data;
  std::vector<float> scale;
};

xnn_subgraph_t QD8F32QC8WBatchMatMul(size_t b, size_t m, size_t k, size_t n,
                                     bool static_rhs,
                                     QD8BatchMatMulWeights& weights) {
  auto subgraph = xnnpack::CreateUniqueSubgraph(
      /*num_external_values=*/static_rhs ? 2 : 3, 0);
  if (!subgraph) {
    std::cerr << "failed to create subgraph" << std::endl;
    return nullptr;
  }

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(0.01f, 1.0f),
                          std::ref(rng));
  auto i8rng = std::bind(std::uniform_int_distribution<int32_t>(-127, 127),
                         std::ref(rng));

  uint32_t input_a_id = XNN_INVALID_VALUE_ID;
  std::array<size_t, 3> dims_a = {{b, m, k}};
  if (xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32, dims_a.size(),
                              dims_a.data(), /*data=*/nullptr,
                              /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                              &input_a_id) != xnn_status_success) {
    std::cerr << "failed to create input_a tensor" << std::endl;
    return nullptr;
  }

  uint32_t quantized_a_id = XNN_INVALID_VALUE_ID;
  if (xnn_define_dynamically_quantized_tensor_value(
          subgraph.get(), xnn_datatype_qdint8, dims_a.size(),
          /*num_non_batch_dims=*/1, dims_a.data(), XNN_INVALID_VALUE_ID,
          /*flags=*/0, &quantized_a_id) != xnn_status_success) {
    std::cerr << "failed to create dynamically quantized input_a tensor"
              << std::endl;
    return nullptr;
  }

  if (xnn_define_unary(subgraph.get(), xnn_unary_convert, /*params=*/nullptr,
                       input_a_id, quantized_a_id,
                       /*flags=*/0) != xnn_status_success) {
    std::cerr << "failed to create convert node" << std::endl;
    return nullptr;
  }

  uint32_t input_b_id = XNN_INVALID_VALUE_ID;
  std::array<size_t, 3> dims_b = {{b, k, n}};
  weights.scale.resize(b * n);
  std::generate(weights.scale.begin(), weights.scale.end(), std::ref(f32rng));
  if (static_rhs) {
    weights.data.resize(XNN_PAD_EXTRA_BYTES(b * k * n, int8_t));
    std::generate(weights.data.begin(), weights.data.end(),
                  [&]() { return static_cast<int8_t>(i8rng()); });
    if (xnn_define_channelwise_quantized_tensor_value(
            subgraph.get(), xnn_datatype_qcint8, weights.scale.data(),
            dims_b.size(), /*channel_dim=*/dims_b.size() - 1, dims_b.data(),
            weights.data.data(), XNN_INVALID_VALUE_ID, /*flags=*/0,
            &input_b_id) != xnn_status_success) {
      std::cerr << "failed to create static input_b tensor" << std::endl;
      return nullptr;
    }
  } else {
    if (xnn_define_channelwise_quantized_tensor_value(
            subgraph.get(), xnn_datatype_qcint8, weights.scale.data(),
            dims_b.size(), /*channel_dim=*/dims_b.size() - 1, dims_b.data(),
            /*data=*/nullptr, /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_INPUT,
            &input_b_id) != xnn_status_success) {
      std::cerr << "failed to create dynamic input_b tensor" << std::endl;
      return nullptr;
    }
  }

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  std::array<size_t, 3> dims_out = {{b, m, n}};
  if (xnn_define_tensor_value(
          subgraph.get(), xnn_datatype_fp32, dims_out.size(), dims_out.data(),
          /*data=*/nullptr,
          /*external_id=*/static_rhs ? 1 : 2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
          &output_id) != xnn_status_success) {
    std::cerr << "failed to create output tensor" << std::endl;
    return nullptr;
  }

  if (xnn_define_batch_matrix_multiply(subgraph.get(), quantized_a_id,
                                       input_b_id, output_id,
                                       /*flags=*/0) != xnn_status_success) {
    std::cerr << "failed to create batch matrix multiply node" << std::endl;
    return nullptr;
  }
  return subgraph.release();
}

xnn_subgraph_t FP32BatchMatMul(size_t b, size_t m, size_t k, size_t n) {
  auto subgraph = xnnpack::CreateUniqueSubgraph(/*num_external_values=*/3, 0);
  if (!subgraph) {
    std::cerr << "failed to create subgraph" << std::endl;
    return nullptr;
  }

  uint32_t input_a_id = XNN_INVALID_VALUE_ID;
  std::array<size_t, 3> dims_a = {{b, m, k}};
  if (xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32, dims_a.size(),
                              dims_a.data(), /*data=*/nullptr,
                              /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                              &input_a_id) != xnn_status_success) {
    std::cerr << "failed to create input_a tensor" << std::endl;
    return nullptr;
  }

  uint32_t input_b_id = XNN_INVALID_VALUE_ID;
  std::array<size_t, 3> dims_b = {{b, k, n}};
  if (xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32, dims_b.size(),
                              dims_b.data(), /*data=*/nullptr,
                              /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                              &input_b_id) != xnn_status_success) {
    std::cerr << "failed to create input_b tensor" << std::endl;
    return nullptr;
  }

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  std::array<size_t, 3> dims_out = {{b, m, n}};
  if (xnn_define_tensor_value(
          subgraph.get(), xnn_datatype_fp32, dims_out.size(), dims_out.data(),
          /*data=*/nullptr, /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
          &output_id) != xnn_status_success) {
    std::cerr << "failed to create output tensor" << std::endl;
    return nullptr;
  }

  if (xnn_define_batch_matrix_multiply(subgraph.get(), input_a_id, input_b_id,
                                       output_id,
                                       /*flags=*/0) != xnn_status_success) {
    std::cerr << "failed to create batch matrix multiply node" << std::endl;
    return nullptr;
  }
  return subgraph.release();
}

}  // namespace models

static void QD8F32QC8WBatchMatMul(benchmark::State& state) {
  models::QD8BatchMatMulWeights weights;
  xnnpack::RunBenchmark(state, [&state, &weights]() {
    return models::QD8F32QC8WBatchMatMul(state.range(0), state.range(1),
                                         state.range(2), state.range(3),
                                         /*static_rhs=*/true, weights);
  });
}

static void QD8F32QC8WDynamicBatchMatMul(benchmark::State& state) {
  models::QD8BatchMatMulWeights weights;
  xnnpack::RunBenchmark(state, [&state, &weights]() {
    return models::QD8F32QC8WBatchMatMul(state.range(0), state.range(1),
                                         state.range(2), state.range(3),
                                         /*static_rhs=*/false, weights);
  });
}

static void FP32BatchMatMul(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FP32BatchMatMul(state.range(0), state.range(1),
                                   state.range(2), state.range(3));
  });
}

static void FP16BatchMatMul(benchmark::State& state) {
  xnnpack::RunBenchmark(
      state,
      [&state]() {
        return models::FP32BatchMatMul(state.range(0), state.range(1),
                                       state.range(2), state.range(3));
      },
      XNN_FLAG_FORCE_FP16_INFERENCE);
}

static void BatchMatMulArguments(benchmark::Benchmark* b) {
  b->ArgNames({"B", "M", "K", "N"});
  b->Args({1, 128, 256, 256});
  b->Args({1, 256, 256, 512});
  b->Args({1, 512, 256, 512});
  b->Args({1, 1024, 256, 256});
  b->Args({1, 1024, 256, 1024});
  b->Args({4, 64, 128, 64});
  b->Args({4, 256, 128, 256});
  b->Args({8, 64, 64, 64});
  b->Args({8, 256, 128, 256});
  b->Args({12, 64, 128, 64});
  b->Args({8, 1, 256, 256});
  b->Args({8, 8, 256, 256});
  b->Args({1, 8, 256, 512});
}

BENCHMARK(QD8F32QC8WBatchMatMul)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(BatchMatMulArguments);

BENCHMARK(QD8F32QC8WDynamicBatchMatMul)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(BatchMatMulArguments);

BENCHMARK(FP32BatchMatMul)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(BatchMatMulArguments);

BENCHMARK(FP16BatchMatMul)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(BatchMatMulArguments);
