// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "bench/utils.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/hardware-config.h"  // IWYU pragma: keep
#include "src/xnnpack/reduce.h"  // IWYU pragma: keep
#include "test/replicable_random_device.h"
#include <benchmark/benchmark.h>

template <typename Input, typename Output, typename UKernelParams,
          typename UKernelFn>
static void reduce(benchmark::State& state, uint64_t arch_flags,
                   UKernelFn ukernel) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t channels = state.range(0);
  const size_t rows = state.range(1);

  xnnpack::ReplicableRandomDevice rng;

  xnnpack::Buffer<Input, XNN_ALLOCATION_ALIGNMENT> input(
      channels * rows, xnnpack::XnnExtraBytes);
  xnnpack::DatatypeGenerator<Input> generate(-1.0f, 1.0f);
  std::generate_n(input.data(), input.size(), [&]() { return generate(rng); });

  UKernelParams params{};
  params.scalar.scale = 1.0f / static_cast<float>(channels);

  xnnpack::Buffer<Output, XNN_ALLOCATION_ALIGNMENT> output(rows, 0.0f);
  for (auto _ : state) {
    for (size_t r = 0; r < rows; ++r) {
      ukernel(channels * sizeof(Input), input.data() + r * channels,
              output.data() + r, &params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  const size_t elements_per_iteration = rows * channels;
  state.counters["elements"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * elements_per_iteration,
      benchmark::Counter::kIsRate);

  const size_t bytes_per_iteration = rows * channels * sizeof(Input);
  state.counters["bytes"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * bytes_per_iteration,
      benchmark::Counter::kIsRate);
}

#define XNN_UKERNEL(arch_flags, ukernel, batch_tile, vector_tile, datatype_in, \
                    datatype_out, params_type, init_params)                    \
  XNN_BENCHMARK_CAPTURE(reduce, ukernel,                                       \
                        (datatype_in, datatype_out, params_type), arch_flags,  \
                        ukernel)                                               \
      ->Apply(benchmark::utils::ReduceParameters<datatype_in>)                 \
      ->UseRealTime();
#include "src/bf16-f32acc-rsum2/bf16-f32acc-rsum2.inc"
#include "src/f16-f32acc-rsum2/f16-f32acc-rsum2.inc"
#include "src/f32-rsum2/f32-rsum2.inc"
#undef XNN_UKERNEL

#ifndef XNNPACK_BENCHMARK_NO_MAIN
XNN_BENCHMARK_MAIN();
#endif
