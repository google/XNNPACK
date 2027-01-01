// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <benchmark/benchmark.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "include/xnnpack.h"

// The memory planner costs O(V^2) in the number of distinct workspace values
// with the old all-pairs scan. A chain of unary ops is not a useful benchmark:
// XNNPACK's in-place reuse pass collapses every intermediate onto one workspace
// tensor. Fully-connected outputs are not reused, so an N-node FC chain gives
// the planner N distinct workspace values.
namespace {

constexpr uint32_t kChannels = 4;

const std::vector<float>& FcWeights() {
  static const std::vector<float> weights = [] {
    std::vector<float> w(static_cast<size_t>(kChannels) * kChannels);
    for (size_t i = 0; i < w.size(); i++) {
      w[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 32.0f;
    }
    return w;
  }();
  return weights;
}

xnn_subgraph_t BuildFcChain(uint32_t num_ops) {
  xnn_subgraph_t subgraph = nullptr;
  if (xnn_create_subgraph(/*num_external_values=*/2, /*flags=*/0, &subgraph) !=
      xnn_status_success) {
    return nullptr;
  }

  const std::vector<size_t> dims = {1, kChannels};
  uint32_t prev = XNN_INVALID_VALUE_ID;
  if (xnn_define_tensor_value(subgraph, xnn_datatype_fp32, dims.size(),
                              dims.data(), nullptr, /*external_id=*/0,
                              XNN_VALUE_FLAG_EXTERNAL_INPUT,
                              &prev) != xnn_status_success) {
    xnn_delete_subgraph(subgraph);
    return nullptr;
  }

  const std::vector<size_t> weight_dims = {kChannels, kChannels};
  uint32_t weights = XNN_INVALID_VALUE_ID;
  if (xnn_define_tensor_value(subgraph, xnn_datatype_fp32, weight_dims.size(),
                              weight_dims.data(), FcWeights().data(),
                              XNN_INVALID_VALUE_ID, /*flags=*/0,
                              &weights) != xnn_status_success) {
    xnn_delete_subgraph(subgraph);
    return nullptr;
  }

  for (uint32_t i = 0; i < num_ops; i++) {
    const bool is_last = i + 1 == num_ops;
    uint32_t out = XNN_INVALID_VALUE_ID;
    if (xnn_define_tensor_value(
            subgraph, xnn_datatype_fp32, dims.size(), dims.data(),
            /*data=*/nullptr, is_last ? 1 : XNN_INVALID_VALUE_ID,
            is_last ? XNN_VALUE_FLAG_EXTERNAL_OUTPUT : 0,
            &out) != xnn_status_success) {
      xnn_delete_subgraph(subgraph);
      return nullptr;
    }
    if (xnn_define_fully_connected(
            subgraph, -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(), prev, weights,
            XNN_INVALID_VALUE_ID, out, /*flags=*/0) != xnn_status_success) {
      xnn_delete_subgraph(subgraph);
      return nullptr;
    }
    prev = out;
  }
  return subgraph;
}

// Time only the first xnn_reshape_runtime (the planner path) with a manual
// clock. Runtime creation packs weights and is excluded from the measurement.
void DeepFcPlanner(benchmark::State& state) {
  const uint32_t num_ops = static_cast<uint32_t>(state.range(0));
  if (xnn_initialize(nullptr /* allocator */) != xnn_status_success) {
    state.SkipWithError("xnn_initialize failed");
    return;
  }

  xnn_subgraph_t subgraph = BuildFcChain(num_ops);
  if (subgraph == nullptr) {
    state.SkipWithError("failed to build the FC chain");
    return;
  }

  for (auto _ : state) {
    xnn_runtime_t runtime = nullptr;
    if (xnn_create_runtime_v4(subgraph, /*weights_cache=*/nullptr,
                              /*workspace=*/nullptr, /*threadpool=*/nullptr,
                              /*flags=*/0, &runtime) != xnn_status_success) {
      state.SkipWithError("xnn_create_runtime_v4 failed");
      break;
    }

    const auto start = std::chrono::steady_clock::now();
    const enum xnn_status reshape_status = xnn_reshape_runtime(runtime);
    const auto end = std::chrono::steady_clock::now();
    state.SetIterationTime(std::chrono::duration<double>(end - start).count());

    xnn_delete_runtime(runtime);
    if (reshape_status != xnn_status_success) {
      state.SkipWithError("xnn_reshape_runtime failed");
      break;
    }
  }

  xnn_delete_subgraph(subgraph);
  state.SetItemsProcessed(state.iterations() * num_ops);
  state.SetLabel("first reshape only");
}

}  // namespace

BENCHMARK(DeepFcPlanner)
    ->Arg(1000)
    ->Arg(5000)
    ->Arg(10000)
    ->Arg(20000)
    ->Arg(50000)
    ->Unit(benchmark::kMillisecond)
    ->UseManualTime();
