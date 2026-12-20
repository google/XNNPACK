// Copyright 2023-2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "bench/gemm-benchmark.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>

#include "bench/utils.h"
#include "include/xnnpack.h"
#include "src/xnnpack/allocator.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/igemm.h"
#include "src/xnnpack/indirection.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/pack-lh.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/packq.h"
#include "src/xnnpack/packw.h"
#include "src/xnnpack/params.h"
#include "test/replicable_random_device.h"
#include <benchmark/benchmark.h>

void GEMMBenchmark_QS8(benchmark::State& state,
                       xnn_qs8_gemm_minmax_ukernel_fn gemm,
                       xnn_init_qs8_conv_minmax_params_fn init_params,
                       xnn_pack_qs8_gemm_fn pack, size_t mr, size_t nr,
                       size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr);

  xnnpack::ReplicableRandomDevice rng;
  auto i32rng = std::bind(std::uniform_int_distribution<int32_t>(-10000, 10000),
                          std::ref(rng));

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<int8_t> k(nc * kc);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<int32_t> b(nc);
  std::generate(b.begin(), b.end(), std::ref(i32rng));

  const size_t w_element_size = sizeof(int8_t);
  const size_t w_size =
      nc_stride * sizeof(int32_t) + kc_stride * nc_stride * w_element_size;
  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     w_size + c_elements * sizeof(int8_t));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_size * num_buffers);

  const xnn_qs8_packing_params packing_params = {127};
  pack(/*g=*/1, nc, kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
       /*scale=*/nullptr, w.data(), /*extra_bytes=*/0, &packing_params);
  xnnpack::Buffer<int8_t> c(c_elements * num_buffers);

  union xnn_qs8_conv_minmax_params quantization_params;
  init_params(&quantization_params,
              /*scale=*/0.75f,
              /*output_zero_point=*/127,
              /*output_min=*/-127,
              /*output_max=*/126);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(int8_t));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      for (uint32_t n = 0; n < nc; n += nr) {
        const uint32_t nb = min(nc - n, nr);
        gemm(mb, nb, kc * sizeof(int8_t), a.data() + m * kc,
             kc * sizeof(int8_t),
             w.data() + w_size * buffer_index +
                 n * (kc_stride * w_element_size + sizeof(int32_t)),
             c.data() + (mc * buffer_index + m) * nc + n, nc * sizeof(int8_t),
             nr * sizeof(int8_t), &quantization_params);
      }
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QS8QC8W(benchmark::State& state,
                           xnn_qs8_qc8w_gemm_minmax_ukernel_fn gemm,
                           xnn_init_qs8_qc8w_conv_minmax_params_fn init_params,
                           xnn_pack_qs8_gemm_fn pack, size_t mr, size_t nr,
                           size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr);

  xnnpack::ReplicableRandomDevice rng;
  auto i32rng = std::bind(std::uniform_int_distribution<int32_t>(-10000, 10000),
                          std::ref(rng));

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<int8_t> k(nc * kc);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<int32_t> b(nc);
  std::generate(b.begin(), b.end(), std::ref(i32rng));

  const size_t w_element_size = sizeof(int8_t);
  const size_t w_size = nc_stride * (sizeof(float) + sizeof(int32_t)) +
                        kc_stride * nc_stride * w_element_size;
  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     w_size + c_elements * sizeof(int8_t));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_size * num_buffers);

  const xnn_qs8_packing_params packing_params = {int8_t(127 - 0x80)};
  pack(/*g=*/1, nc, kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
       /*scale=*/nullptr, w.data(), nr * sizeof(float), &packing_params);

  xnnpack::Buffer<int8_t> c(c_elements * num_buffers);

  union xnn_qs8_qc8w_conv_minmax_params quantization_params;
  init_params(&quantization_params,
              /*output_zero_point=*/127,
              /*output_min=*/-127,
              /*output_max=*/126);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(int8_t));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      for (uint32_t n = 0; n < nc; n += nr) {
        const uint32_t nb = min(nc - n, nr);
        gemm(mb, nb, kc * sizeof(int8_t), a.data() + m * kc,
             kc * sizeof(int8_t),
             w.data() + w_size * buffer_index +
                 n * (kc_stride * w_element_size + sizeof(int32_t)),
             c.data() + (mc * buffer_index + m) * nc + n, nc * sizeof(int8_t),
             nr * sizeof(int8_t), &quantization_params);
      }
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QS8QC2W(benchmark::State& state,
                           xnn_qs8_qc2w_gemm_minmax_ukernel_fn gemm,
                           xnn_init_qs8_qc8w_conv_minmax_params_fn init_params,
                           xnn_pack_qs8_qc2w_gemm_fn pack, size_t mr, size_t nr,
                           size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  // Only allow full bytes of input rows.
  if (kc % 4 != 0) {
    return;
  }

  const size_t nc_stride = round_up_po2(nc, nr);
  const size_t kc_stride = (round_up_po2(kc, kr * sr * 4) + 3) / 4;

  xnnpack::ReplicableRandomDevice rng;
  auto i32rng = std::bind(std::uniform_int_distribution<int32_t>(-10000, 10000),
                          std::ref(rng));

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<uint8_t> k(nc * kc / 4);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<int32_t> b(nc);
  std::generate(b.begin(), b.end(), std::ref(i32rng));

  const size_t w_size =
      nc_stride * (sizeof(float) + sizeof(int32_t)) + kc_stride * nc_stride;
  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     w_size + c_elements * sizeof(int8_t));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_size * num_buffers);

  const xnn_qs8_qc2w_packing_params packing_params = {
      static_cast<int8_t>(127 - 0x80), 0.0f};
  pack(/*g=*/1, nc, kc, nr, kr, sr, /*n_stride=*/(kc + 3) / 4, k.data(),
       b.data(), /*scale=*/nullptr, w.data(), nr * sizeof(float),
       &packing_params);

  xnnpack::Buffer<int8_t> c(c_elements * num_buffers);

  union xnn_qs8_qc8w_conv_minmax_params quantization_params;
  init_params(&quantization_params,
              /*output_zero_point=*/127,
              /*output_min=*/-127,
              /*output_max=*/126);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(int8_t));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      for (uint32_t n = 0; n < nc; n += nr) {
        const uint32_t nb = min(nc - n, nr);
        gemm(mb, nb, kc * sizeof(int8_t), a.data() + m * kc,
             kc * sizeof(int8_t),
             w.data() + w_size * buffer_index +
                 n * (kc_stride + sizeof(int32_t)),
             c.data() + (mc * buffer_index + m) * nc + n, nc * sizeof(int8_t),
             nr * sizeof(int8_t), &quantization_params);
      }
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QS8QC4W(benchmark::State& state,
                           xnn_qs8_qc4w_gemm_minmax_ukernel_fn gemm,
                           xnn_init_qs8_qc8w_conv_minmax_params_fn init_params,
                           xnn_pack_qs8_qc4w_gemm_fn pack, size_t mr, size_t nr,
                           size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr) / 2;

  xnnpack::ReplicableRandomDevice rng;
  auto i32rng = std::bind(std::uniform_int_distribution<int32_t>(-10000, 10000),
                          std::ref(rng));

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<uint8_t> k(nc * kc / 2);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<int32_t> b(nc);
  std::generate(b.begin(), b.end(), std::ref(i32rng));

  const size_t w_size =
      nc_stride * (sizeof(float) + sizeof(int32_t)) + kc_stride * nc_stride;
  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     w_size + c_elements * sizeof(int8_t));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_size * num_buffers);

  const xnn_qs8_qc4w_packing_params packing_params = {int8_t(127 - 0x80)};
  pack(/*g=*/1, nc, kc, nr, kr, sr, /*n_stride=*/(kc + 1) / 2, k.data(),
       b.data(), /*scale=*/nullptr, w.data(), nr * sizeof(float),
       &packing_params);

  xnnpack::Buffer<int8_t> c(c_elements * num_buffers);

  union xnn_qs8_qc8w_conv_minmax_params quantization_params;
  init_params(&quantization_params,
              /*output_zero_point=*/127,
              /*output_min=*/-127,
              /*output_max=*/126);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(int8_t));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      for (uint32_t n = 0; n < nc; n += nr) {
        const uint32_t nb = min(nc - n, nr);
        gemm(mb, nb, kc * sizeof(int8_t), a.data() + m * kc,
             kc * sizeof(int8_t),
             w.data() + w_size * buffer_index +
                 n * (kc_stride + sizeof(int32_t)),
             c.data() + (mc * buffer_index + m) * nc + n, nc * sizeof(int8_t),
             nr * sizeof(int8_t), &quantization_params);
      }
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QD8F16QC8W(benchmark::State& state,
                              xnn_qd8_f16_qc8w_gemm_ukernel_fn gemm,
                              xnn_init_f16_minmax_params_fn init_params,
                              xnn_pack_qs8_gemm_fn pack, size_t mr, size_t nr,
                              size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr);

  xnnpack::ReplicableRandomDevice rng;

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<int8_t> k(nc * kc);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_elements =
      nc_stride * (sizeof(float) * 2 + sizeof(int32_t)) + kc_stride * nc_stride;

  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     sizeof(float) * (w_elements + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_elements * num_buffers);

  const xnn_qs8_packing_params packing_params = {/*input_zero_point=*/1};
  pack(1, nc, kc, nr, kr, sr, /*n_stride=*/kc, k.data(), /*bias=*/nullptr,
       /*scale=*/nullptr, w.data(), sizeof(float) * 2 * nr, &packing_params);
  xnnpack::Buffer<xnn_float16> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f16_minmax_params params;
  init_params(&params,
              static_cast<xnn_float16>(std::numeric_limits<int8_t>::min()),
              static_cast<xnn_float16>(std::numeric_limits<int8_t>::max()));

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_elements * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(xnn_float16),
           nr * sizeof(xnn_float16), &params, quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QD8F32QC8W(benchmark::State& state,
                              xnn_qd8_f32_qc8w_gemm_ukernel_fn gemm,
                              xnn_init_f32_minmax_params_fn init_params,
                              xnn_pack_qs8_gemm_fn pack, size_t mr, size_t nr,
                              size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr);

  xnnpack::ReplicableRandomDevice rng;

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<int8_t> k(nc * kc);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_elements =
      nc_stride * (sizeof(float) * 2 + sizeof(int32_t)) + kc_stride * nc_stride;

  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     sizeof(float) * (w_elements + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_elements * num_buffers);

  const xnn_qs8_packing_params packing_params = {/*input_zero_point=*/1};
  pack(1, nc, kc, nr, kr, sr, /*n_stride=*/kc, k.data(), /*bias=*/nullptr,
       /*scale=*/nullptr, w.data(), sizeof(float) * 2 * nr, &packing_params);
  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f32_minmax_params params;
  init_params(&params, std::numeric_limits<int8_t>::min(),
              std::numeric_limits<int8_t>::max());

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_elements * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           nr * sizeof(float), &params, quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QD8F16QB4W(benchmark::State& state,
                              xnn_qd8_f16_qb4w_gemm_ukernel_fn gemm,
                              xnn_init_f16_qb4w_minmax_params_fn init_params,
                              xnn_pack_qs8_qb4w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t bl = state.range(3);
  const size_t kc = round_up(state.range(2), bl);

  xnnpack::ReplicableRandomDevice rng;
  auto scalerng = std::bind(std::uniform_real_distribution<float>(0.5f, 2.f),
                            std::ref(rng));

  const size_t planes = 2;  // 4 bit is 2 planes - low nibbles and high nibbles
  const size_t k2 = round_up_po2(kc, 2);  // tester assumes byte aligned rows
  const size_t packed_k2 =
      round_up_po2(kc, kr * sr * planes);  // 2 blocks for nibbles

  const size_t packed_k_bytes = (packed_k2 + 1) / 2;
  const size_t num_blocks = packed_k2 / bl;
  const size_t packed_n = round_up_po2(nc, nr);

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<uint8_t> k(nc * kc / 2);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<xnn_bfloat16> kernel_scale2d(nc * k2 / bl);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  std::generate(kernel_scale2d.begin(), kernel_scale2d.end(),
                [&]() { return scalerng(); });

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_bytes = packed_n * packed_k_bytes +
                         /* vksum */ packed_n * sizeof(float) +
                         /* scales */ packed_n * num_blocks * sizeof(float) +
                         /* bias */ packed_n * sizeof(float);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              w_bytes + sizeof(xnn_bfloat16) * c_elements);

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_bytes * num_buffers);

  const xnn_qs8_qc4w_packing_params packing_params = {/*input_zero_point=*/1,
                                                      /*kernel_zero_point=*/8};
  pack(1, nc, k2, nr, kr, sr, bl, /*n_stride=*/kc, k.data(), /*bias=*/nullptr,
       /*scale=*/kernel_scale2d.data(), w.data(), sizeof(float) * nr,
       sizeof(float) * nr, &packing_params);
  xnnpack::Buffer<xnn_float16> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f16_qb4w_minmax_params params;
  init_params(&params, std::numeric_limits<int8_t>::min(),
              std::numeric_limits<int8_t>::max(), 8, bl);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_bytes * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(xnn_float16),
           nr * sizeof(xnn_float16), &params, quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QD8BF16QB4W(benchmark::State& state,
                               xnn_qd8_bf16_qb4w_gemm_ukernel_fn gemm,
                               xnn_init_bf16_qb4w_minmax_params_fn init_params,
                               xnn_pack_qs8_qb4w_gemm_fn pack, size_t mr,
                               size_t nr, size_t kr, size_t sr,
                               uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t bl = state.range(3);
  const size_t kc = round_up(state.range(2), bl);

  xnnpack::ReplicableRandomDevice rng;
  auto scalerng = std::bind(std::uniform_real_distribution<float>(0.5f, 2.f),
                            std::ref(rng));

  const size_t planes = 2;  // 4 bit is 2 planes - low nibbles and high nibbles
  const size_t k2 = round_up_po2(kc, 2);  // tester assumes byte aligned rows
  const size_t packed_k2 =
      round_up_po2(kc, kr * sr * planes);  // 2 blocks for nibbles

  const size_t packed_k_bytes = (packed_k2 + 1) / 2;
  const size_t num_blocks = packed_k2 / bl;
  const size_t packed_n = round_up_po2(nc, nr);

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<uint8_t> k(nc * kc / 2);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<xnn_bfloat16> kernel_scale2d(nc * k2 / bl);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  std::generate(kernel_scale2d.begin(), kernel_scale2d.end(),
                [&]() { return scalerng(); });

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_bytes = packed_n * packed_k_bytes +
                         /* vksum */ packed_n * sizeof(float) +
                         /* scales */ packed_n * num_blocks * sizeof(float) +
                         /* bias */ packed_n * sizeof(float);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              w_bytes + sizeof(xnn_bfloat16) * c_elements);

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_bytes * num_buffers);

  const xnn_qs8_qc4w_packing_params packing_params = {/*input_zero_point=*/1,
                                                      /*kernel_zero_point=*/8};
  pack(1, nc, k2, nr, kr, sr, bl, /*n_stride=*/kc, k.data(), /*bias=*/nullptr,
       /*scale=*/kernel_scale2d.data(), w.data(), sizeof(float) * nr,
       sizeof(float) * nr, &packing_params);
  xnnpack::Buffer<xnn_bfloat16> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_bf16_qb4w_minmax_params params;
  init_params(&params, std::numeric_limits<int8_t>::min(),
              std::numeric_limits<int8_t>::max(), 8, bl);

  size_t buffer_index = 0;
  for (auto _ : state) {
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_bytes * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(xnn_bfloat16),
           nr * sizeof(xnn_bfloat16), &params, quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QD8F16QC4W(benchmark::State& state,
                              xnn_qd8_f16_qc4w_gemm_ukernel_fn gemm,
                              xnn_init_f16_qc4w_minmax_params_fn init_params,
                              xnn_pack_qs8_qc4w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr) / 2;

  xnnpack::ReplicableRandomDevice rng;

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<uint8_t> k(nc * kc / 2);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_elements =
      nc_stride * (sizeof(float) * 2 + sizeof(int32_t)) + kc_stride * nc_stride;

  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     sizeof(float) * (w_elements + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_elements * num_buffers);

  const xnn_qs8_qc4w_packing_params packing_params = {/*input_zero_point=*/1,
                                                      /*kernel_zero_point=*/8};
  pack(1, nc, kc, nr, kr, sr, /*n_stride=*/(kc + 1) / 2, k.data(),
       /*bias=*/nullptr, /*scale=*/nullptr, w.data(), sizeof(float) * 2 * nr,
       &packing_params);
  xnnpack::Buffer<xnn_float16> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f16_qc4w_minmax_params params;
  init_params(&params, std::numeric_limits<int8_t>::min(),
              std::numeric_limits<int8_t>::max(), 8);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_elements * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(xnn_float16),
           nr * sizeof(xnn_float16), &params, quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QD8F32QB4W(benchmark::State& state,
                              xnn_qd8_f32_qb4w_gemm_ukernel_fn gemm,
                              xnn_init_f32_qb4w_minmax_params_fn init_params,
                              xnn_pack_qs8_qb4w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t bl = state.range(3);
  const size_t kc = round_up(state.range(2), bl);

  xnnpack::ReplicableRandomDevice rng;
  auto scalerng = std::bind(std::uniform_real_distribution<float>(0.5f, 2.f),
                            std::ref(rng));

  const size_t planes = 2;  // 4 bit is 2 planes - low nibbles and high nibbles
  const size_t k2 = round_up_po2(kc, 2);  // tester assumes byte aligned rows
  const size_t packed_k2 =
      round_up_po2(kc, kr * sr * planes);  // 2 blocks for nibbles

  const size_t packed_k_bytes = (packed_k2 + 1) / 2;
  const size_t num_blocks = packed_k2 / bl;
  const size_t packed_n = round_up_po2(nc, nr);

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<uint8_t> k(nc * kc / 2);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<xnn_bfloat16> kernel_scale2d(nc * k2 / bl);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  std::generate(kernel_scale2d.begin(), kernel_scale2d.end(),
                [&]() { return scalerng(); });

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_bytes = packed_n * packed_k_bytes +
                         /* vksum */ packed_n * sizeof(float) +
                         /* scales */ packed_n * num_blocks * sizeof(float) +
                         /* bias */ packed_n * sizeof(float);

  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     w_bytes + sizeof(float) * c_elements);

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_bytes * num_buffers);

  const xnn_qs8_qc4w_packing_params packing_params = {/*input_zero_point=*/1,
                                                      /*kernel_zero_point=*/8};
  pack(1, nc, k2, nr, kr, sr, bl, /*n_stride=*/kc, k.data(), /*bias=*/nullptr,
       /*scale=*/kernel_scale2d.data(), w.data(), sizeof(float) * nr,
       sizeof(float) * nr, &packing_params);
  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f32_qb4w_minmax_params params;
  init_params(&params, std::numeric_limits<int8_t>::min(),
              std::numeric_limits<int8_t>::max(), 8, bl);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_bytes * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           nr * sizeof(float), &params, quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}
void GEMMBenchmark_QD8F32QC2W(benchmark::State& state,
                              xnn_qd8_f32_qc2w_gemm_ukernel_fn gemm,
                              xnn_init_f32_minmax_params_fn init_params,
                              xnn_pack_qd8_qc2w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  // Only allow full bytes of input rows.
  if (kc % 4 != 0) {
    return;
  }

  const size_t nc_stride = round_up_po2(nc, nr);
  const size_t kc_stride = (round_up_po2(kc, kr * sr * 4) + 3) / 4;

  xnnpack::ReplicableRandomDevice rng;

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);

  xnnpack::Buffer<uint8_t> k(nc * kc / 4);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  xnnpack::Buffer<float> row_sum(mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_elements =
      nc_stride * (sizeof(float) * 3 + sizeof(int32_t)) + kc_stride * nc_stride;

  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     sizeof(float) * (w_elements + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_elements * num_buffers);
  xnnpack::Buffer<float> kernel_zero_point(nc, 0.0f);

  const xnn_qd8_qc2w_packing_params packing_params = {
      /*input_zero_point=*/1, /*kernel_zero_point=*/kernel_zero_point.data()};
  pack(1, nc, kc, nr, kr, sr, /*n_stride=*/(kc + 3) / 4, k.data(),
       /*bias=*/nullptr, /*scale=*/nullptr, w.data(), sizeof(float) * 2 * nr,
       &packing_params);
  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f32_minmax_params params;
  init_params(&params, std::numeric_limits<int8_t>::min(),
              std::numeric_limits<int8_t>::max());

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_elements * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           nr * sizeof(float), &params, row_sum.data() + m,
           quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QD8F16QC2W(benchmark::State& state,
                              xnn_qd8_f16_qc2w_gemm_ukernel_fn gemm,
                              xnn_init_f16_minmax_params_fn init_params,
                              xnn_pack_qd8_qc2w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  // Only allow full bytes of input rows.
  if (kc % 4 != 0) {
    return;
  }

  const size_t nc_stride = round_up_po2(nc, nr);
  const size_t kc_stride = (round_up_po2(kc, kr * sr * 4) + 3) / 4;

  xnnpack::ReplicableRandomDevice rng;

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);

  xnnpack::Buffer<uint8_t> k(nc * kc / 4);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  xnnpack::Buffer<float> row_sum(mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_elements =
      nc_stride * (sizeof(float) * 3 + sizeof(int32_t)) + kc_stride * nc_stride;

  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     sizeof(float) * (w_elements + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_elements * num_buffers);
  xnnpack::Buffer<float> kernel_zero_point(nc, 0.0f);

  const xnn_qd8_qc2w_packing_params packing_params = {
      /*input_zero_point=*/1, /*kernel_zero_point=*/kernel_zero_point.data()};
  pack(1, nc, kc, nr, kr, sr, /*n_stride=*/(kc + 3) / 4, k.data(),
       /*bias=*/nullptr, /*scale=*/nullptr, w.data(), sizeof(float) * 2 * nr,
       &packing_params);
  xnnpack::Buffer<xnn_float16> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f16_minmax_params params;
  init_params(&params,
              static_cast<xnn_float16>(std::numeric_limits<int8_t>::min()),
              static_cast<xnn_float16>(std::numeric_limits<int8_t>::max()));

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_elements * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(xnn_float16),
           nr * sizeof(xnn_float16), &params, row_sum.data() + m,
           quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QD8F32QC4W(benchmark::State& state,
                              xnn_qd8_f32_qc4w_gemm_ukernel_fn gemm,
                              xnn_init_f32_qc4w_minmax_params_fn init_params,
                              xnn_pack_qs8_qc4w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = round_up_po2(nc, nr);
  const size_t kc_stride = (round_up_po2(kc, kr * sr * 2) + 1) / 2;

  xnnpack::ReplicableRandomDevice rng;

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<uint8_t> k(nc * kc / 2);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  xnnpack::Buffer<xnn_qd8_quantization_params> quantization_params(
      mc + XNN_EXTRA_QUANTIZATION_PARAMS);
  const size_t w_elements =
      nc_stride * (sizeof(float) * 2 + sizeof(int32_t)) + kc_stride * nc_stride;

  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     sizeof(float) * (w_elements + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(w_elements * num_buffers);

  const xnn_qs8_qc4w_packing_params packing_params = {/*input_zero_point=*/1,
                                                      /*kernel_zero_point=*/8};
  pack(1, nc, kc, nr, kr, sr, /*n_stride=*/(kc + 1) / 2, k.data(),
       /*bias=*/nullptr, /*scale=*/nullptr, w.data(), sizeof(float) * 2 * nr,
       &packing_params);
  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f32_qc4w_minmax_params params;
  init_params(&params, std::numeric_limits<int8_t>::min(),
              std::numeric_limits<int8_t>::max(), 0);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t), a.data() + m * kc, kc * sizeof(int8_t),
           w.data() + w_elements * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           nr * sizeof(float), &params, quantization_params.data() + m);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QP8F32QC2W(
    benchmark::State& state, xnn_qp8_f32_qc2w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = round_up(state.range(2), 32UL);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-10.0f, 10.0f),
                          std::ref(rng));

  xnnpack::Buffer<float> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<uint8_t> k(nc * kc / 4);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  // Create a fake `gemm_config` for the packing functions.
  struct xnn_gemm_config gemm_config;
  gemm_config.mr = static_cast<uint8_t>(mr);
  gemm_config.mr_packed = static_cast<uint8_t>(mr_packed);
  gemm_config.nr = static_cast<uint8_t>(nr);
  gemm_config.log2_kr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(kr));
  gemm_config.log2_sr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(sr));
  gemm_config.planes = 4;

  const size_t packed_w_stride =
      packed_stride(&gemm_config, kc, /*unused_block_size=*/0, /*k_stride=*/kc,
                    /*extra_bytes=*/0);
  const size_t packed_w_size = packed_w_stride * round_up(nc, nr);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              sizeof(float) * (packed_w_size + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(packed_w_size *
                                                    num_buffers);

  // Quantize the left-hand operand.
  const size_t input_packed_size =
      xnn_x8_packq_f32qp8_packed_size(mc, kc, mr_packed, kr, sr);
  xnnpack::Buffer<int8_t> input_qp8(input_packed_size);
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(mc, kc, mr_packed, kr, sr,
                                         /*m_idx_start=*/0, a.data(),
                                         /*lhs_stride=*/kc * sizeof(float),
                                         input_qp8.data());

  // RHS packing
  xnnpack::Buffer<float> kernel_scale(nc, 1.0f);
  xnnpack::Buffer<float> bias(nc, 0.0f);
  pack_weights(/*flags=*/0, &gemm_config, kc, nc,
               /*groups=*/1, /*unused_block_size=*/0, /*k_stride=*/kc,
               /*accumulator_init=*/bias.data(),
               /*weights=*/k.data(),
               /*init_extra_data0_fn=*/nullptr,
               /*extra_data0=*/nullptr,
               /*extra_data0_size=*/0,
               /*init_extra_data1_fn=*/nullptr,
               /*extra_data1=*/kernel_scale.data(),
               /*extra_data1_size=*/sizeof(float),
               /*packed_weights_ptr=*/w.data(), /*params=*/nullptr);
  for (size_t buffer = 1; buffer < num_buffers; ++buffer) {
    memcpy(w.data() + buffer * packed_w_size, w.data(), packed_w_size);
  }

  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  struct xnn_f32_minmax_params minmax_params;
  init_minmax_params(&minmax_params, -std::numeric_limits<float>::infinity(),
                     +std::numeric_limits<float>::infinity());

  size_t buffer_index = 0;
  for (auto _ : state) {
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(input_qp8.data(), input_qp8.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc,
           input_qp8.data() +
               xnn_x8_packq_f32qp8_packed_offset(m, kc, mr_packed, kr, sr),
           w.data() + packed_w_size * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           sizeof(float), &minmax_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QP8F32QC4W(
    benchmark::State& state, xnn_qp8_f32_qc4w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_qc4w_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = round_up(state.range(2), 2UL);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-10.0f, 10.0f),
                          std::ref(rng));

  xnnpack::Buffer<float> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<uint8_t> k(nc * kc / 2);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  // Create a fake `gemm_config` for the packing functions.
  struct xnn_gemm_config gemm_config;
  gemm_config.mr = static_cast<uint8_t>(mr);
  gemm_config.mr_packed = static_cast<uint8_t>(mr_packed);
  gemm_config.nr = static_cast<uint8_t>(nr);
  gemm_config.log2_kr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(kr));
  gemm_config.log2_sr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(sr));

  const size_t packed_w_stride =
      packed_stride(&gemm_config, kc, /*unused_block_size=*/0, /*k_stride=*/kc,
                    /*extra_bytes=*/0);
  const size_t packed_w_size = packed_w_stride * round_up(nc, nr);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              sizeof(float) * (packed_w_size + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(packed_w_size *
                                                    num_buffers);

  // Quantize the left-hand operand.
  const size_t input_packed_size =
      xnn_x8_packq_f32qp8_packed_size(mc, kc, mr_packed, kr, sr);
  xnnpack::Buffer<int8_t> input_qp8(input_packed_size);
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(mc, kc, mr_packed, kr, sr,
                                         /*m_idx_start=*/0, a.data(),
                                         /*lhs_stride=*/kc * sizeof(float),
                                         input_qp8.data());

  // RHS packing
  xnnpack::Buffer<float> kernel_scale(nc, 1.0f);
  const xnn_qs8_qc4w_packing_params packing_params = {/*input_zero_point=*/1,
                                                      /*kernel_zero_point=*/8};
  pack_weights(/*flags=*/0, &gemm_config, kc, nc,
               /*groups=*/1, /*unused_block_size=*/0, /*k_stride=*/kc,
               /*accumulator_init=*/nullptr,
               /*weights=*/k.data(),
               /*int_extra_data0_fn=*/nullptr,
               /*extra_data0=*/nullptr,
               /*extra_data0_size=*/0,
               /*init_extra_data1_fn=*/
               nullptr,
               /*extra_data1=*/kernel_scale.data(),
               /*extra_data1_size=*/sizeof(float),
               /*packed_weights_ptr=*/w.data(), &packing_params);

  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f32_qc4w_minmax_params minmax_params;
  init_minmax_params(&minmax_params, std::numeric_limits<int8_t>::min(),
                     std::numeric_limits<int8_t>::max(), 0);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A_packed is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(input_qp8.data(), input_qp8.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t),
           input_qp8.data() +
               xnn_x8_packq_f32qp8_packed_offset(m, kc, mr, kr, sr),
           w.data() + packed_w_size * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           sizeof(float), &minmax_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QP8F32QC8W(
    benchmark::State& state, xnn_qp8_f32_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = round_up(state.range(2), 2UL);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-10.0f, 10.0f),
                          std::ref(rng));

  xnnpack::Buffer<float> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<uint8_t> k(nc * kc);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  // Create a fake `gemm_config` for the packing functions.
  struct xnn_gemm_config gemm_config;
  gemm_config.mr = static_cast<uint8_t>(mr);
  gemm_config.mr_packed = static_cast<uint8_t>(mr_packed);
  gemm_config.nr = static_cast<uint8_t>(nr);
  gemm_config.log2_kr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(kr));
  gemm_config.log2_sr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(sr));

  const size_t packed_w_stride =
      packed_stride(&gemm_config, kc, /*unused_block_size=*/0, /*k_stride=*/kc,
                    /*extra_bytes=*/0);
  const size_t packed_w_size = packed_w_stride * round_up(nc, nr);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              sizeof(float) * (packed_w_size + c_elements));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(packed_w_size *
                                                    num_buffers);

  // Quantize the left-hand operand.
  const size_t input_packed_size =
      xnn_x8_packq_f32qp8_packed_size(mc, kc, mr_packed, kr, sr);
  xnnpack::Buffer<int8_t> input_qp8(input_packed_size);
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(mc, kc, mr_packed, kr, sr,
                                         /*m_idx_start=*/0, a.data(),
                                         /*lhs_stride=*/kc * sizeof(float),
                                         input_qp8.data());

  // RHS packing
  xnnpack::Buffer<float> kernel_scale(nc, 1.0f);
  const xnn_qs8_qc4w_packing_params packing_params = {/*input_zero_point=*/1,
                                                      /*kernel_zero_point=*/8};
  pack_weights(/*flags=*/0, &gemm_config, kc, nc,
               /*groups=*/1, /*unused_block_size=*/0, /*k_stride=*/kc,
               /*accumulator_init=*/nullptr,
               /*weights=*/k.data(),
               /*int_extra_data0_fn=*/nullptr,
               /*extra_data0=*/nullptr,
               /*extra_data0_size=*/0,
               /*init_extra_data1_fn=*/
               nullptr,
               /*extra_data1=*/kernel_scale.data(),
               /*extra_data1_size=*/sizeof(float),
               /*packed_weights_ptr=*/w.data(), &packing_params);

  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f32_minmax_params minmax_params;
  init_minmax_params(&minmax_params, -std::numeric_limits<float>::infinity(),
                     std::numeric_limits<float>::infinity());

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A_packed is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(input_qp8.data(), input_qp8.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(int8_t),
           input_qp8.data() +
               xnn_x8_packq_f32qp8_packed_offset(m, kc, mr, kr, sr),
           w.data() + packed_w_size * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           sizeof(float), &minmax_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

#if XNN_ENABLE_KLEIDIAI && (XNN_ENABLE_ARM_SME2 || XNN_ENABLE_ARM_SME)
void GEMMBenchmark_PF32(benchmark::State& state,
                        xnn_pf32_gemm_minmax_ukernel_fn gemm,
                        xnn_init_f32_minmax_params_fn init_minmax_params,
                        xnn_pack_weights_and_biases_fn pack_weights,
                        xnn_packed_stride_weights_and_biases_fn packed_stride,
                        xnn_x32_pack_lh_ukernel_fn pack_lh,
                        xnn_pack_lh_size_fn pack_lh_size,
                        xnn_pack_lh_offset_fn pack_lh_offset,
                        ConstantOrFunction mr, ConstantOrFunction nr, size_t kr,
                        size_t sr, ConstantOrFunction mr_packed,
                        uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  // The KleidiAI weight packing functions allocate scratch memory through the
  // XNNPACK allocator, which is normally installed by xnn_initialize().
  if (xnn_params.allocator.allocate == nullptr) {
    xnn_params.allocator = xnn_default_allocator;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-10.0f, 10.0f),
                          std::ref(rng));

  xnnpack::Buffer<float> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<float> k(nc * kc);
  std::generate(k.begin(), k.end(), std::ref(f32rng));

  // Create a fake `gemm_config` for the packing functions.
  struct xnn_gemm_config gemm_config;
  gemm_config.mr = static_cast<uint8_t>(mr);
  gemm_config.mr_packed = static_cast<uint8_t>(mr_packed);
  gemm_config.nr = static_cast<uint8_t>(nr);
  gemm_config.log2_kr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(kr));
  gemm_config.log2_sr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(sr));

  const size_t packed_w_stride =
      packed_stride(&gemm_config, kc, /*unused_block_size=*/0, /*k_stride=*/kc,
                    /*extra_bytes=*/0);
  const size_t packed_w_size = packed_w_stride * round_up(nc, nr);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              packed_w_size + sizeof(float) * c_elements);

  xnnpack::Buffer<float, XNN_ALLOCATION_ALIGNMENT> w(
      packed_w_size * num_buffers / sizeof(float));

  // Pack the left-hand operand.
  const size_t input_packed_size = pack_lh_size(mc, kc, mr_packed, kr, sr);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> input_packed(
      input_packed_size);
  pack_lh(mc, kc, mr_packed, kr, sr, /*m_idx_start=*/0, a.data(),
          /*lhs_stride=*/kc * sizeof(float), input_packed.data());

  pack_weights(/*flags=*/0, &gemm_config, kc, nc,
               /*groups=*/1, /*unused_block_size=*/0, /*k_stride=*/kc,
               /*accumulator_init=*/nullptr,
               /*weights=*/k.data(),
               /*int_extra_data0_fn=*/nullptr,
               /*extra_data0=*/nullptr,
               /*extra_data0_size=*/0,
               /*init_extra_data1_fn=*/nullptr,
               /*extra_data1=*/nullptr,
               /*extra_data1_size=*/0,
               /*packed_weights_ptr=*/w.data(), nullptr);

  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f32_minmax_params minmax_params;
  init_minmax_params(&minmax_params, -std::numeric_limits<float>::infinity(),
                     std::numeric_limits<float>::infinity());

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(float),
           input_packed.data() + pack_lh_offset(m, kc, mr_packed, kr, sr),
           w.data() + packed_w_size / sizeof(float) * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           sizeof(float), &minmax_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}
#endif  //   XNN_ENABLE_KLEIDIAI && (XNN_ENABLE_ARM_SME2 || XNN_ENABLE_ARM_SME)

#if XNN_ENABLE_KLEIDIAI && (XNN_ENABLE_ARM_SME2 || XNN_ENABLE_ARM_SME)
void GEMMBenchmark_PF16(benchmark::State& state,
                        xnn_pf16_gemm_minmax_ukernel_fn gemm,
                        xnn_init_f16_minmax_params_fn init_minmax_params,
                        xnn_pack_weights_and_biases_fn pack_weights,
                        xnn_packed_stride_weights_and_biases_fn packed_stride,
                        xnn_x16_pack_lh_ukernel_fn pack_lh,
                        xnn_pack_lh_size_fn pack_lh_size,
                        xnn_pack_lh_offset_fn pack_lh_offset,
                        ConstantOrFunction mr, ConstantOrFunction nr, size_t kr,
                        size_t sr, ConstantOrFunction mr_packed,
                        uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-10.0f, 10.0f),
                          std::ref(rng));

  xnnpack::Buffer<xnn_float16> a(mc * kc, xnnpack::XnnExtraBytes, "a");
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<xnn_float16> b(nc * kc, /*extra_bytes=*/{0}, "b");
  std::generate(b.begin(), b.end(), std::ref(f32rng));

  // Create a fake `gemm_config` for the packing functions.
  struct xnn_gemm_config gemm_config;
  gemm_config.mr = static_cast<uint8_t>(mr);
  gemm_config.mr_packed = static_cast<uint8_t>(mr_packed);
  gemm_config.nr = static_cast<uint8_t>(nr);
  gemm_config.log2_kr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(kr));
  gemm_config.log2_sr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(sr));

  const size_t packed_w_stride =
      packed_stride(&gemm_config, kc, /*unused_block_size=*/0, /*k_stride=*/kc,
                    /*extra_bytes=*/0);
  const size_t packed_w_size = packed_w_stride * round_up(nc, nr);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              packed_w_size + sizeof(float) * c_elements);

  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> w(
      packed_w_size * num_buffers, /*extra_bytes=*/{0}, "w");

  // Pack the left-hand operand.
  const size_t input_packed_size = pack_lh_size(mc, kc, mr_packed, kr, sr);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> input_packed(
      input_packed_size, /*extra_bytes=*/{0}, "input_packed");
  pack_lh(mc, kc, mr_packed, kr, sr, /*m_idx_start=*/0, a.data(),
          /*lhs_stride=*/kc * sizeof(xnn_float16), input_packed.data());

  // RHS packing
  pack_weights(/*flags=*/0, &gemm_config, kc, nc,
               /*groups=*/1, /*unused_block_size=*/0, /*k_stride=*/kc,
               /*accumulator_init=*/nullptr,
               /*weights=*/b.data(),
               /*int_extra_data0_fn=*/nullptr,
               /*extra_data0=*/nullptr,
               /*extra_data0_size=*/0,
               /*init_extra_data1_fn=*/nullptr,
               /*extra_data1=*/nullptr,
               /*extra_data1_size=*/0,
               /*packed_weights_ptr=*/w.data(), /*packing_params=*/nullptr);

  xnnpack::Buffer<xnn_float16> c(c_elements * num_buffers, /*extra_bytes=*/{0},
                                 "c");

  // Prepare parameters.
  xnn_f16_minmax_params minmax_params;
  init_minmax_params(&minmax_params, static_cast<xnn_float16>(-INFINITY),
                     static_cast<xnn_float16>(INFINITY));

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(xnn_float16),
           input_packed.data() + pack_lh_offset(m, kc, mr_packed, kr, sr),
           w.data() + packed_w_size * buffer_index,
           &c[c_elements * buffer_index], nc * sizeof(xnn_float16),
           sizeof(xnn_float16), &minmax_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

void GEMMBenchmark_PF16(benchmark::State& state,
                        xnn_pf16_gemm_minmax_ukernel_fn gemm,
                        xnn_init_f16_minmax_params_fn init_minmax_params,
                        xnn_pack_weights_and_biases_fn pack_weights,
                        xnn_packed_stride_weights_and_biases_fn packed_stride,
                        ConstantOrFunction mr, ConstantOrFunction nr, size_t kr,
                        size_t sr, ConstantOrFunction mr_packed,
                        uint64_t arch_flags) {
  // `__neonsme` and `__neonsme2` both wrap KleidiAI's
  // `kai_run_lhs_pack_x16p2vlx2_x16_sme`; use whichever one is compiled in.
#if XNN_ENABLE_ARM_SME
  GEMMBenchmark_PF16(
      state, gemm, init_minmax_params, pack_weights, packed_stride,
      xnn_x16_pack_lh_ukernel__neonsme, xnn_x16_pack_lh_size__neonsme,
      xnn_x16_pack_lh_offset__neonsme, mr, nr, kr, sr, mr_packed, arch_flags);
#else
  GEMMBenchmark_PF16(
      state, gemm, init_minmax_params, pack_weights, packed_stride,
      xnn_x16_pack_lh_ukernel__neonsme2, xnn_x16_pack_lh_size__neonsme2,
      xnn_x16_pack_lh_offset__neonsme2, mr, nr, kr, sr, mr_packed, arch_flags);
#endif  // XNN_ENABLE_ARM_SME
}

void GEMMBenchmark_PQS8QC8W(
    benchmark::State& state, xnn_pqs8_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_qs8_qc8w_conv_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags) {
#if XNN_ENABLE_ARM_SME
  GEMMBenchmark_PQS8QC8W(
      state, gemm, init_minmax_params, pack_weights, packed_stride,
      xnn_x8_pack_lh_ukernel__neonsme, xnn_x8_pack_lh_size__neonsme,
      xnn_x8_pack_lh_offset__neonsme, mr, nr, kr, sr, mr_packed, arch_flags);
#else
  GEMMBenchmark_PQS8QC8W(
      state, gemm, init_minmax_params, pack_weights, packed_stride,
      xnn_x8_pack_lh_ukernel__neonsme2, xnn_x8_pack_lh_size__neonsme2,
      xnn_x8_pack_lh_offset__neonsme2, mr, nr, kr, sr, mr_packed, arch_flags);
#endif  // XNN_ENABLE_ARM_SME
}
#endif  // XNN_ENABLE_KLEIDIAI && (XNN_ENABLE_ARM_SME2 || XNN_ENABLE_ARM_SME)

#if XNN_ARCH_ARM64 && (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE) && \
    (XNN_ENABLE_ARM_SME2 || XNN_ENABLE_ARM_SME)
void GEMMBenchmark_PQS8QC8W(
    benchmark::State& state, xnn_pqs8_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_qs8_qc8w_conv_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    xnn_x8_pack_lh_ukernel_fn pack_lh, xnn_pack_lh_size_fn pack_lh_size,
    xnn_pack_lh_offset_fn pack_lh_offset, ConstantOrFunction mr,
    ConstantOrFunction nr, size_t kr, size_t sr, ConstantOrFunction mr_packed,
    uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const bool is_qc4w =
      (pack_weights == xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2);
  const size_t kc = is_qc4w ? round_up_po2(state.range(2), 2) : state.range(2);
  const size_t mr_value = mr;
  const size_t mr_packed_value = mr_packed;

  xnnpack::ReplicableRandomDevice rng;
  auto i32rng = std::bind(std::uniform_int_distribution<int32_t>(-10000, 10000),
                          std::ref(rng));

  xnnpack::Buffer<int8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<int8_t> k(is_qc4w ? (nc * kc / 2) : (nc * kc));
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<int32_t> b(nc);
  std::generate(b.begin(), b.end(), std::ref(i32rng));

  // Create a fake `gemm_config` for the packing functions.
  struct xnn_gemm_config gemm_config;
  gemm_config.mr = static_cast<uint8_t>(mr_value);
  gemm_config.mr_packed = static_cast<uint8_t>(mr_packed_value);
  gemm_config.nr = static_cast<uint8_t>(nr);
  gemm_config.log2_kr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(kr));
  gemm_config.log2_sr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(sr));

  const size_t packed_w_stride =
      packed_stride(&gemm_config, kc, /*unused_block_size=*/0,
                    /*k_stride=*/kc, /*extra_bytes=*/0);
  const size_t packed_w_size = packed_w_stride * round_up(nc, nr);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              packed_w_size + c_elements * sizeof(int8_t));

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(packed_w_size *
                                                    num_buffers);

  // Pack the left-hand operand.
  const size_t input_packed_size =
      pack_lh_size(mc, kc, mr_packed_value, kr, sr);
  xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> input_packed(
      input_packed_size);
  pack_lh(mc, kc, mr_packed_value, kr, sr, /*m_idx_start=*/0, a.data(),
          /*lhs_stride=*/kc * sizeof(int8_t), input_packed.data());

  // RHS packing
  xnnpack::Buffer<float> kernel_scale(nc, 1.0f);
  const xnn_qs8_packing_params qc8w_packing_params = {/*input_zero_point=*/127};
  const xnn_qs8_qc4w_packing_params qc4w_packing_params = {
      /*input_zero_point=*/127, /*kernel_zero_point=*/8};
  const void* packing_params =
      is_qc4w ? static_cast<const void*>(&qc4w_packing_params)
              : static_cast<const void*>(&qc8w_packing_params);
  pack_weights(/*flags=*/0, &gemm_config, kc, nc,
               /*groups=*/1, /*unused_block_size=*/0, /*k_stride=*/kc,
               /*accumulator_init=*/b.data(),
               /*weights=*/k.data(),
               /*init_extra_data0_fn=*/nullptr,
               /*extra_data0=*/kernel_scale.data(),
               /*extra_data0_size=*/sizeof(float),
               /*init_extra_data1_fn=*/nullptr,
               /*extra_data1=*/nullptr,
               /*extra_data1_size=*/0,
               /*packed_weights_ptr=*/w.data(), packing_params);
  for (size_t i = 1; i < num_buffers; ++i) {
    std::copy(w.cbegin(), w.cbegin() + packed_w_size,
              w.begin() + i * packed_w_size);
  }

  xnnpack::Buffer<int8_t> c(c_elements * num_buffers);

  // Prepare parameters.
  union xnn_qs8_qc8w_conv_minmax_params quantization_params;
  init_minmax_params(&quantization_params,
                     /*output_zero_point=*/127,
                     /*output_min=*/-127,
                     /*output_max=*/126);

  size_t buffer_index = 0;
  for (auto _ : state) {
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(input_packed.data(), input_packed.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (size_t m = 0; m < mc; m += mr_value) {
      const size_t mb = min(mc - m, mr_value);
      gemm(mb, nc, kc * sizeof(int8_t),
           input_packed.data() + pack_lh_offset(m, kc, mr_packed_value, kr, sr),
           w.data() + packed_w_size * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(int8_t),
           sizeof(int8_t), &quantization_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}
#endif  // XNN_ARCH_ARM64 && (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE) &&
        // (XNN_ENABLE_ARM_SME2 || XNN_ENABLE_ARM_SME)

void GEMMBenchmark_PF32QC8W(
    benchmark::State& state, xnn_pf32_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_minmax_params_fn init_minmax_params,
    xnn_pack_f32_qs8w_gemm_fn pack, xnn_x32_pack_lh_ukernel_fn pack_lh,
    xnn_pack_lh_size_fn pack_lh_size, xnn_pack_lh_offset_fn pack_lh_offset,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);
  const size_t mr_value = mr;
  const size_t mr_packed_value = mr_packed;

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-1.0f, 1.0f),
                          std::ref(rng));
  auto scalerng = std::bind(std::uniform_real_distribution<float>(0.5f, 2.0f),
                            std::ref(rng));
  auto s8rng = std::bind(
      std::uniform_int_distribution<int32_t>(std::numeric_limits<int8_t>::min(),
                                             std::numeric_limits<int8_t>::max()),
      std::ref(rng));

  xnnpack::Buffer<float> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<int8_t> k(nc * kc);
  std::generate(k.begin(), k.end(), std::ref(s8rng));
  xnnpack::Buffer<float> b(nc);
  std::generate(b.begin(), b.end(), std::ref(f32rng));
  xnnpack::Buffer<float> scale(nc);
  std::generate(scale.begin(), scale.end(), std::ref(scalerng));

  const size_t packed_w_stride =
      nr * sizeof(float) + nr * kc * sizeof(int8_t) + nr * sizeof(float);
  const size_t packed_w_size =
      packed_w_stride * benchmark::utils::DivideRoundUp<size_t>(nc, nr);
  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              packed_w_size + sizeof(float) * c_elements);

  xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> w(packed_w_size *
                                                      num_buffers);
  pack(/*g=*/1, nc, kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
       /*scale=*/nullptr, w.data(), /*extra_bytes=*/nr * sizeof(float),
       /*params=*/nullptr);
  xnn_init_qs8_qc8w_scale_fp32_params(
      nc, nr, packed_w_stride, scale.data(),
      w.data() + nr * (sizeof(float) + kc * sizeof(int8_t)));
  for (size_t i = 1; i < num_buffers; i++) {
    std::copy(w.begin(), w.begin() + packed_w_size,
              w.begin() + i * packed_w_size);
  }

  const size_t input_packed_size = pack_lh_size(mc, kc, mr_packed, kr, sr);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> input_packed(
      input_packed_size);
  pack_lh(mc, kc, mr_packed, kr, sr, /*m_idx_start=*/0, a.data(),
          /*lhs_stride=*/kc * sizeof(float), input_packed.data());

  xnnpack::Buffer<float> c(c_elements * num_buffers);

  xnn_f32_minmax_params minmax_params;
  init_minmax_params(&minmax_params, -std::numeric_limits<float>::infinity(),
                     std::numeric_limits<float>::infinity());

  size_t buffer_index = 0;
  for (auto _ : state) {
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(input_packed.data(), input_packed.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (size_t m = 0; m < mc; m += mr_value) {
      const size_t mb = min(mc - m, mr_value);
      gemm(mb, nc, kc * sizeof(float),
           input_packed.data() +
               pack_lh_offset(m, kc, mr_packed_value, kr, sr),
           w.data() + packed_w_size * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           sizeof(float), &minmax_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

void GEMMBenchmark_PF32QC4W(
    benchmark::State& state, xnn_pf32_qc4w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_qc4w_minmax_params_fn init_minmax_params,
    xnn_pack_f32_qc4w_gemm_fn pack, xnn_x32_pack_lh_ukernel_fn pack_lh,
    xnn_pack_lh_size_fn pack_lh_size, xnn_pack_lh_offset_fn pack_lh_offset,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);
  const size_t k_stride = (kc + 1) / 2;
  const size_t mr_value = mr;
  const size_t mr_packed_value = mr_packed;

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-1.0f, 1.0f),
                          std::ref(rng));
  auto scalerng = std::bind(std::uniform_real_distribution<float>(0.5f, 2.0f),
                            std::ref(rng));
  auto u8rng = std::bind(std::uniform_int_distribution<int32_t>(
                             0, std::numeric_limits<uint8_t>::max()),
                         std::ref(rng));

  xnnpack::Buffer<float> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<uint8_t> k(nc * k_stride);
  std::generate(k.begin(), k.end(), std::ref(u8rng));
  xnnpack::Buffer<float> b(nc);
  std::generate(b.begin(), b.end(), std::ref(f32rng));
  xnnpack::Buffer<float> scale(nc);
  std::generate(scale.begin(), scale.end(), std::ref(scalerng));

  const size_t packed_w_stride =
      nr * sizeof(float) + nr * k_stride + nr * sizeof(float);
  const size_t packed_w_size =
      packed_w_stride * benchmark::utils::DivideRoundUp<size_t>(nc, nr);
  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              packed_w_size + sizeof(float) * c_elements);

  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> w(packed_w_size *
                                                       num_buffers);
  pack(/*g=*/1, nc, kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
       /*scale=*/nullptr, w.data(), /*extra_bytes=*/nr * sizeof(float),
       /*params=*/nullptr);
  xnn_init_qs8_qc8w_scale_fp32_params(
      nc, nr, packed_w_stride, scale.data(),
      w.data() + nr * (sizeof(float) + k_stride));
  for (size_t i = 1; i < num_buffers; i++) {
    std::copy(w.begin(), w.begin() + packed_w_size,
              w.begin() + i * packed_w_size);
  }

  const size_t input_packed_size = pack_lh_size(mc, kc, mr_packed, kr, sr);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> input_packed(
      input_packed_size);
  pack_lh(mc, kc, mr_packed, kr, sr, /*m_idx_start=*/0, a.data(),
          /*lhs_stride=*/kc * sizeof(float), input_packed.data());

  xnnpack::Buffer<float> c(c_elements * num_buffers);

  xnn_f32_qc4w_minmax_params minmax_params;
  init_minmax_params(&minmax_params, -std::numeric_limits<float>::infinity(),
                     std::numeric_limits<float>::infinity(),
                     /*kernel_zero_point=*/8);

  size_t buffer_index = 0;
  for (auto _ : state) {
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(input_packed.data(), input_packed.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (size_t m = 0; m < mc; m += mr_value) {
      const size_t mb = min(mc - m, mr_value);
      gemm(mb, nc, kc * sizeof(float),
           input_packed.data() +
               pack_lh_offset(m, kc, mr_packed_value, kr, sr),
           w.data() + packed_w_size * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           sizeof(float), &minmax_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QP8F32QB4W(
    benchmark::State& state, xnn_qp8_f32_qb4w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_qb4w_minmax_params_fn init_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mr_value = mr;
  const size_t nr_value = nr;
  const size_t mr_packed_value = mr_packed;

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t bl = state.range(3);
  const size_t kc = round_up(state.range(2), bl);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng = std::bind(std::uniform_real_distribution<float>(-10.0f, 10.0f),
                          std::ref(rng));
  auto scalerng = std::bind(std::uniform_real_distribution<float>(0.5f, 2.f),
                            std::ref(rng));

  const size_t k2 = round_up_po2(kc, 2);  // tester assumes byte aligned rows

  xnnpack::Buffer<float> a(mc * k2);
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<uint8_t> k(nc * k2 / 2);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);

  // Create a fake `gemm_config` for the packing functions.
  struct xnn_gemm_config gemm_config = {};
  gemm_config.mr = static_cast<uint32_t>(mr_value);
  gemm_config.mr_packed = static_cast<uint32_t>(mr_packed_value);
  gemm_config.nr = static_cast<uint32_t>(nr_value);
  gemm_config.log2_kr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(kr));
  gemm_config.log2_sr = static_cast<uint8_t>(31 - math_clz_nonzero_u32(sr));

  const size_t packed_w_stride = packed_stride(
      &gemm_config, k2, /*block_size=*/bl, /*k_stride=*/kc, /*extra_bytes=*/0);
  const size_t packed_w_size = packed_w_stride * round_up(nc, nr_value);

  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              packed_w_size + sizeof(float) * c_elements);

  xnnpack::Buffer<char, XNN_ALLOCATION_ALIGNMENT> w(packed_w_size *
                                                    num_buffers);

  // Quantize the left-hand operand.
  const size_t input_packed_size =
      xnn_x8_packq_f32qp8_packed_size(mc, k2, mr_packed_value, kr, sr);
  xnnpack::Buffer<int8_t> input_qp8(input_packed_size);
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(mc, k2, mr_packed_value, kr, sr,
                                         /*m_idx_start=*/0, a.data(),
                                         /*lhs_stride=*/k2 * sizeof(float),
                                         input_qp8.data());

  // RHS packing
  xnnpack::Buffer<uint16_t> kernel_scale2d(nc * k2 / bl);
  std::generate(kernel_scale2d.begin(), kernel_scale2d.end(),
                [&]() { return math_cvt_bf16_fp32(scalerng()); });
  const xnn_qs8_qc4w_packing_params packing_params = {/*input_zero_point=*/1,
                                                      /*kernel_zero_point=*/8};
  pack_weights(/*flags=*/0, &gemm_config, k2, nc,
               /*groups=*/1, /*block_size=*/bl,
               /*k_stride=*/kc,
               /*accumulator_init=*/nullptr,
               /*weights=*/k.data(),
               /*int_extra_data0_fn=*/nullptr,
               /*extra_data0=*/nullptr,
               /*extra_data0_size=*/0,
               /*init_extra_data1_fn=*/
               nullptr,
               /*extra_data1=*/kernel_scale2d.data(),
               /*extra_data1_size=*/sizeof(uint16_t),
               /*packed_weights_ptr=*/w.data(), &packing_params);
  for (size_t i = 1; i < num_buffers; ++i) {
    std::copy(w.begin(), w.begin() + packed_w_size,
              w.begin() + i * packed_w_size);
  }

  xnnpack::Buffer<float> c(c_elements * num_buffers);

  // Prepare parameters.
  xnn_f32_qb4w_minmax_params minmax_params;
  init_params(&minmax_params, -std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::infinity(), 8, bl);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A_packed is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(input_qp8.data(), input_qp8.size());
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (size_t m = 0; m < mc; m += mr_value) {
      const size_t mb = min(mc - m, mr_value);
      gemm(mb, nc, kc,
           input_qp8.data() + xnn_x8_packq_f32qp8_packed_offset(
                                  m, kc, mr_packed_value, kr, sr),
           w.data() + packed_w_size * buffer_index,
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           sizeof(float), &minmax_params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] = benchmark::Counter(
      static_cast<uint64_t>(state.iterations()) * 2 * mc * nc * kc,
      benchmark::Counter::kIsRate);
}

void GEMMBenchmark_QU8(benchmark::State& state,
                       xnn_qu8_gemm_minmax_ukernel_fn gemm,
                       xnn_init_qu8_conv_minmax_params_fn init_params,
                       xnn_pack_qu8_gemm_fn pack, size_t mr, size_t nr,
                       size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr);

  xnnpack::ReplicableRandomDevice rng;
  auto i32rng = std::bind(std::uniform_int_distribution<int32_t>(-10000, 10000),
                          std::ref(rng));

  xnnpack::Buffer<uint8_t> a(mc * kc, xnnpack::XnnExtraBytes);
  xnnpack::fill_uniform_random_bits(a.data(), a.size(), rng);
  xnnpack::Buffer<uint8_t> k(nc * kc);
  xnnpack::fill_uniform_random_bits(k.data(), k.size(), rng);
  xnnpack::Buffer<int32_t> b(nc);
  std::generate(b.begin(), b.end(), std::ref(i32rng));

  const size_t w_elements =
      kc_stride * nc_stride + nc_stride * sizeof(int32_t) / sizeof(uint8_t);
  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              sizeof(uint8_t) * (w_elements + c_elements));

  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> w(w_elements *
                                                       num_buffers);
  const xnn_qu8_packing_params packing_params = {127, 127};
  pack(/*groups=*/1, nc, kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
       /*scale=*/nullptr, w.data(),
       /*extra_bytes=*/0, &packing_params);
  xnnpack::Buffer<uint8_t> c(c_elements * num_buffers);

  union xnn_qu8_conv_minmax_params quantization_params;
  init_params(&quantization_params, 127, 0.75f, 127, 1, 254);

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(uint8_t));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      for (uint32_t n = 0; n < nc; n += nr) {
        const uint32_t nb = min(nc - n, nr);
        gemm(mb, nb, kc * sizeof(uint8_t), a.data() + m * kc,
             kc * sizeof(uint8_t),
             w.data() + (w_elements * buffer_index +
                         n * (kc_stride + sizeof(int32_t))) /
                            sizeof(uint8_t),
             c.data() + (mc * buffer_index + m) * nc + n, nc * sizeof(uint8_t),
             nr * sizeof(uint8_t), &quantization_params);
      }
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["OPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_F32(benchmark::State& state,
                       xnn_f32_gemm_minmax_ukernel_fn gemm,
                       xnn_init_f32_minmax_params_fn init_params,
                       xnn_pack_f32_gemm_fn pack, size_t mr, size_t nr,
                       size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng =
      std::bind(std::uniform_real_distribution<float>(), std::ref(rng));

  xnnpack::Buffer<float> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), std::ref(f32rng));
  xnnpack::Buffer<float> k(nc * kc);
  std::generate(k.begin(), k.end(), std::ref(f32rng));
  xnnpack::Buffer<float> b(nc);
  std::generate(b.begin(), b.end(), std::ref(f32rng));

  const size_t w_elements = nc_stride * kc_stride + nc_stride;
  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     sizeof(float) * (w_elements + c_elements));

  xnnpack::Buffer<float, XNN_ALLOCATION_ALIGNMENT> w(w_elements * num_buffers);
  pack(/*groups=*/1, nc, kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
       /*scale=*/nullptr, w.data(), /*extra_bytes=*/0, /*params=*/nullptr);
  xnnpack::Buffer<float> c(c_elements * num_buffers);

  xnn_f32_minmax_params params;
  init_params(&params, -std::numeric_limits<float>::infinity(),
              +std::numeric_limits<float>::infinity());

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(float));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(float), a.data() + m * kc, kc * sizeof(float),
           w.data() + buffer_index * nc_stride * (kc_stride + 1),
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           nr * sizeof(float), &params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["FLOPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_F32(benchmark::State& state,
                       xnn_f32_gemm_minmax_ukernel_fn gemm,
                       xnn_init_f32_minmax_params_fn init_params, size_t mr,
                       size_t nr, size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng =
      std::bind(std::uniform_real_distribution<float>(), std::ref(rng));

  xnnpack::Buffer<float> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), std::ref(f32rng));

  const size_t k_elements = nc * kc;
  const size_t c_elements = mc * nc;
  const size_t num_buffers = 1 + benchmark::utils::DivideRoundUp<size_t>(
                                     benchmark::utils::GetMaxCacheSize(),
                                     sizeof(float) * (k_elements + c_elements));

  xnnpack::Buffer<float> k(k_elements * num_buffers);
  xnnpack::Buffer<float> c(c_elements * num_buffers);
  std::generate(k.begin(), k.end(), std::ref(f32rng));

  xnn_f32_minmax_params params;
  init_params(&params, -std::numeric_limits<float>::infinity(),
              +std::numeric_limits<float>::infinity());

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - K is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(float));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      gemm(mb, nc, kc * sizeof(float), a.data() + m * kc, kc * sizeof(float),
           k.data() + (buffer_index * k_elements),
           c.data() + (buffer_index * mc + m) * nc, nc * sizeof(float),
           nr * sizeof(float), &params);
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["FLOPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void GEMMBenchmark_F16(benchmark::State& state,
                       xnn_f16_gemm_minmax_ukernel_fn gemm,
                       xnn_init_f16_minmax_params_fn init_params,
                       xnn_pack_f16_gemm_fn pack, size_t mr, size_t nr,
                       size_t kr, size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t mc = state.range(0);
  const size_t nc = state.range(1);
  const size_t kc = state.range(2);

  const size_t nc_stride = benchmark::utils::RoundUp(nc, nr);
  const size_t kc_stride = benchmark::utils::RoundUp(kc, kr * sr);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng =
      std::bind(std::uniform_real_distribution<float>(), std::ref(rng));

  xnnpack::Buffer<xnn_float16> a(mc * kc, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), f32rng);
  xnnpack::Buffer<xnn_float16> k(nc * kc);
  std::generate(k.begin(), k.end(), f32rng);
  xnnpack::Buffer<xnn_float16> b(nc);
  std::generate(b.begin(), b.end(), f32rng);

  const size_t w_elements = nc_stride * kc_stride + nc_stride;
  const size_t c_elements = mc * nc;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              sizeof(xnn_float16) * (w_elements + c_elements));

  xnnpack::Buffer<xnn_float16, XNN_ALLOCATION_ALIGNMENT> w(w_elements *
                                                           num_buffers);
  pack(/*groups=*/1, nc, kc, nr, kr, sr, /*n_stride=*/kc,
       reinterpret_cast<const uint16_t*>(k.data()),
       reinterpret_cast<const uint16_t*>(b.data()), /*scale=*/nullptr,
       reinterpret_cast<uint16_t*>(w.data()),
       /*extra_bytes=*/0, /*params=*/nullptr);
  xnnpack::Buffer<xnn_float16> c(c_elements * num_buffers);

  // Prepare minmax parameters.
  xnn_f16_minmax_params params;
  init_params(&params, static_cast<xnn_float16>(-INFINITY),
              static_cast<xnn_float16>(INFINITY));

  size_t buffer_index = 0;
  for (auto _ : state) {
    // Use circular buffers (exceeding cache size) and prefetch to control cache
    // state:
    // - A is always in L1 cache (if fits, otherwise L2, L3, etc)
    // - W is not in cache (for any cache level)
    // - C is not in cache (for any cache level)
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(xnn_float16));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < mc; m += mr) {
      const uint32_t mb = min(mc - m, mr);
      for (uint32_t n = 0; n < nc; n += nr) {
        const uint32_t nb = min(nc - n, nr);
        gemm(mb, nb, kc * sizeof(xnn_float16), a.data() + m * kc,
             kc * sizeof(xnn_float16),
             w.data() + (nc_stride * buffer_index + n) * (kc_stride + 1),
             c.data() + (mc * buffer_index + m) * nc + n,
             nc * sizeof(xnn_float16), nr * sizeof(xnn_float16), &params);
      }
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["FLOPS"] =
      benchmark::Counter(uint64_t(state.iterations()) * 2 * mc * nc * kc,
                         benchmark::Counter::kIsRate);
}

void IGEMMBenchmark(benchmark::State& state,
                    xnn_f16_igemm_minmax_ukernel_fn igemm,
                    xnn_init_f16_minmax_params_fn init_params,
                    xnn_pack_f16_igemm_fn pack, size_t mr, size_t nr, size_t kr,
                    size_t sr, uint64_t arch_flags) {
  if (!benchmark::utils::CheckArchFlags(state, arch_flags)) {
    return;
  }

  const size_t input_height = state.range(0);
  const size_t input_width = state.range(1);
  const size_t kernel_height = state.range(2);
  const size_t kernel_width = state.range(3);
  const size_t kernel_size = kernel_height * kernel_width;
  const size_t padding_height = state.range(4);
  const size_t padding_width = state.range(5);
  const size_t subsampling = state.range(6);
  const size_t dilation = state.range(7);
  const size_t group_input_channels = state.range(8);
  const size_t group_output_channels = state.range(9);

  xnnpack::ReplicableRandomDevice rng;
  auto f32rng =
      std::bind(std::uniform_real_distribution<float>(), std::ref(rng));

  const size_t output_pixel_stride = group_output_channels;
  const size_t input_pixel_stride = group_input_channels;
  const size_t effective_kernel_height = (kernel_height - 1) * dilation + 1;
  const size_t effective_kernel_width = (kernel_width - 1) * dilation + 1;
  const size_t padding_left = padding_width / 2;
  const size_t padding_top = padding_height / 2;
  const size_t output_height =
      (input_height + padding_height - effective_kernel_height) / subsampling +
      1;
  const size_t output_width =
      (input_width + padding_width - effective_kernel_width) / subsampling + 1;
  const size_t output_size = output_height * output_width;

  const size_t mc_stride = benchmark::utils::RoundUp<size_t>(output_size, mr);
  const size_t nc_stride =
      benchmark::utils::RoundUp<size_t>(group_output_channels, nr);
  const size_t kc_stride =
      benchmark::utils::RoundUp<size_t>(group_input_channels, kr * sr);

  xnnpack::Buffer<xnn_float16> a(
      input_height * input_width * input_pixel_stride, xnnpack::XnnExtraBytes);
  std::generate(a.begin(), a.end(), f32rng);
  xnnpack::Buffer<xnn_float16> k(group_output_channels * kernel_height *
                                 kernel_width * group_input_channels);
  std::generate(k.begin(), k.end(), f32rng);
  xnnpack::Buffer<xnn_float16> b(group_output_channels);
  std::generate(b.begin(), b.end(), f32rng);

  xnnpack::Buffer<xnn_float16> z(group_input_channels, xnnpack::XnnExtraBytes);

  const size_t w_elements = (kernel_size * kc_stride + 1) * nc_stride;
  const size_t i_elements = mc_stride * kernel_size;
  const size_t c_elements = output_height * output_width * output_pixel_stride;
  const size_t num_buffers =
      1 + benchmark::utils::DivideRoundUp<size_t>(
              benchmark::utils::GetMaxCacheSize(),
              sizeof(xnn_float16) * (w_elements + c_elements) +
                  sizeof(void*) * i_elements);

  xnnpack::Buffer<xnn_float16, XNN_ALLOCATION_ALIGNMENT> w(w_elements *
                                                           num_buffers);
  pack(
      /*groups=*/1, group_output_channels, kernel_size, group_input_channels,
      nr, kr, sr, reinterpret_cast<const uint16_t*>(k.data()),
      reinterpret_cast<const uint16_t*>(b.data()),
      /*scale=*/nullptr, reinterpret_cast<uint16_t*>(w.data()),
      /*extra_bytes=*/0, /*params=*/nullptr);
  for (size_t n = 1; n < num_buffers; n++) {
    std::copy(w.cbegin(), w.cbegin() + w_elements, w.begin() + n * w_elements);
  }

  xnnpack::Buffer<const xnn_float16*> i(i_elements * num_buffers);
  const size_t tiled_output_size = round_up(output_size, mr);
  xnn_indirection_init_conv2d(
      /*output_tile_size=*/mr,
      /*output_start=*/0,
      /*output_end=*/tiled_output_size,
      reinterpret_cast<const void**>(i.data()), a.data(), z.data(),
      input_pixel_stride << XNN_LOG2_SIZEOF_FLOAT16, input_height, input_width,
      output_height, output_width, kernel_height, kernel_width, subsampling,
      subsampling, dilation, dilation, padding_top, padding_left);
  for (size_t n = 1; n < num_buffers; n++) {
    std::copy(i.cbegin(), i.cbegin() + i_elements, i.begin() + n * i_elements);
  }

  xnnpack::Buffer<xnn_float16> c(c_elements * num_buffers);

  // Prepare minmax parameters.
  xnn_f16_minmax_params params;
  init_params(&params, static_cast<xnn_float16>(-INFINITY),
              static_cast<xnn_float16>(INFINITY));

  size_t buffer_index = 0;
  for (auto _ : state) {
    state.PauseTiming();
    benchmark::utils::PrefetchToL1(a.data(), a.size() * sizeof(xnn_float16));
    buffer_index = (buffer_index + 1) % num_buffers;
    state.ResumeTiming();

    for (uint32_t m = 0; m < output_size; m += mr) {
      const uint32_t mb = min(output_size - m, mr);
      for (uint32_t n = 0; n < group_output_channels; n += nr) {
        const uint32_t nb = min(group_output_channels - n, nr);
        igemm(mb, nb, group_input_channels * sizeof(xnn_float16),
              kernel_size * mr * sizeof(void*),
              reinterpret_cast<const xnn_float16**>(i.data()) +
                  buffer_index * i_elements + m,
              w.data() + buffer_index * w_elements +
                  n * (kc_stride * kernel_size + 1),
              c.data() + buffer_index * c_elements + m * group_output_channels +
                  n,
              group_output_channels * sizeof(xnn_float16),
              nr * sizeof(xnn_float16), 0, z.data(), &params);
      }
    }
  }

  const uint64_t cpu_frequency = benchmark::utils::GetCurrentCpuFrequency();
  if (cpu_frequency != 0) {
    state.counters["cpufreq"] = cpu_frequency;
  }

  state.counters["FLOPS"] = benchmark::Counter(
      uint64_t(state.iterations()) * 2 * output_height * output_width *
          group_input_channels * group_output_channels * kernel_height *
          kernel_width,
      benchmark::Counter::kIsRate);
}
