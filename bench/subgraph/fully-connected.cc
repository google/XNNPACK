// Copyright 2020-2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "bench/subgraph/benchmark.h"
#include "bench/utils.h"
#include "include/xnnpack.h"
#include "src/xnnpack/datatype.h"
#include "src/xnnpack/math.h"
#include "test/replicable_random_device.h"
#include <benchmark/benchmark.h>

// align a size up to XNN_EXTRA_BYTES
#define XNN_PAD_EXTRA_BYTES(s, t) \
  (((s) + XNN_EXTRA_BYTES / sizeof(t) - 1) & ~(XNN_EXTRA_BYTES / sizeof(t) - 1))

// Minimal int4/int2 packing structs and type unwrapping for benchmarks.
struct int4x2 {
  uint8_t value;
  int4x2() = default;
  int4x2(uint8_t value) : value(value) {}
};

struct int2x4 {
  uint8_t value;
  int2x4() = default;
  int2x4(uint8_t value) : value(value) {}
};

struct blockwise {};

using qcint8 = xnnpack::quantized<int8_t, xnnpack::channelwise>;
using qcint4 = xnnpack::quantized<int4x2, xnnpack::channelwise>;
using qcint2 = xnnpack::quantized<int2x4, xnnpack::channelwise>;
using qbint4 = xnnpack::quantized<int4x2, blockwise>;

namespace xnnpack {
template <>
struct unwrap_quantized<qcint4> {
  using type = uint8_t;
};

template <>
struct unwrap_quantized<qcint2> {
  using type = uint8_t;
};

template <>
struct unwrap_quantized<qbint4> {
  using type = uint8_t;
};
}  // namespace xnnpack

template <>
inline xnn_datatype xnn_datatype_of<qcint4>() {
  return xnn_datatype_qcint4;
}

template <>
inline xnn_datatype xnn_datatype_of<qcint2>() {
  return xnn_datatype_qcint2;
}

template <>
inline xnn_datatype xnn_datatype_of<qbint4>() {
  return xnn_datatype_qbint4;
}

namespace models {

template <typename T, typename W = T, typename O = T>
xnn_subgraph_t FullyConnected(size_t batch_size, size_t m, size_t k, size_t n,
                              bool dynamically_quantize_lhs = false,
                              bool static_rhs = true, bool gelu = false) {
  const xnn_datatype datatype_in = xnn_datatype_of<T>();
  const xnn_datatype datatype_w = xnn_datatype_of<W>();
  const xnn_datatype datatype_out = xnn_datatype_of<O>();

  xnnpack::ReplicableRandomDevice rng;

  xnn_status status;
  auto subgraph = xnnpack::CreateUniqueSubgraph(
      /*num_external_values=*/static_rhs ? 2 : 3, 0);
  if (!subgraph) {
    std::cerr << "failed to create subgrpah" << std::endl;
    return nullptr;
  }

  std::array<size_t, 3> dims_in = {{batch_size, m, k}};
  std::array<size_t, 2> dims_w = {{n, k}};
  std::array<size_t, 3> dims_out = {{batch_size, m, n}};

  uint32_t input_id = XNN_INVALID_VALUE_ID;
  if (xnn_datatype_is_quantized(datatype_in)) {
    status = xnn_define_quantized_tensor_value(
        subgraph.get(), datatype_in, /*zero_point=*/0, /*scale=*/1.0f,
        dims_in.size(), dims_in.data(), /*data=*/nullptr,
        /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id);
  } else {
    status = xnn_define_tensor_value(subgraph.get(), datatype_in,
                                     dims_in.size(), dims_in.data(),
                                     /*data=*/nullptr, /*external_id=*/0,
                                     XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id);
  }
  if (status != xnn_status_success) {
    std::cerr << "failed to create input tensor" << std::endl;
    return nullptr;
  }

  uint32_t output_id = XNN_INVALID_VALUE_ID;
  if (xnn_datatype_is_quantized(datatype_out)) {
    status = xnn_define_quantized_tensor_value(
        subgraph.get(), datatype_out, /*zero_point=*/0, /*scale=*/1.0f,
        dims_out.size(), dims_out.data(), /*data=*/nullptr,
        /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id);
  } else {
    status = xnn_define_tensor_value(
        subgraph.get(), datatype_out, dims_out.size(), dims_out.data(),
        /*data=*/nullptr, /*external_id=*/1,
        /*flags=*/XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id);
  }
  if (status != xnn_status_success) {
    std::cerr << "failed to create output tensor" << std::endl;
    return nullptr;
  }

  uint32_t weights_id = XNN_INVALID_VALUE_ID;
  if (static_rhs) {
    using Wunpacked = typename xnnpack::unwrap_quantized<W>::type;
    static std::vector<Wunpacked> w1_data;
    w1_data.resize(XNN_PAD_EXTRA_BYTES(k * n, Wunpacked));

    if (datatype_w == xnn_datatype_qbint4 ||
        datatype_w == xnn_datatype_qcint4 ||
        datatype_w == xnn_datatype_qcint2) {
      auto u8rng =
          std::bind(std::uniform_int_distribution<int>(0, 255), std::ref(rng));
      std::generate(reinterpret_cast<uint8_t*>(w1_data.data()),
                    reinterpret_cast<uint8_t*>(w1_data.data() + w1_data.size()),
                    [&]() { return static_cast<uint8_t>(u8rng()); });
    } else {
      auto f32rng = std::bind(
          std::uniform_real_distribution<float>(-1.0f, +1.0f), std::ref(rng));
      std::generate(w1_data.begin(), w1_data.end(),
                    [&]() { return static_cast<Wunpacked>(f32rng()); });
    }

    if (xnn_datatype_is_blockwise_quantized(datatype_w)) {
      const size_t block_size = 32;
      if (k % block_size != 0) {
        return nullptr;
      }
      const size_t num_blocks = k / block_size;
      static std::vector<xnn_bfloat16> w1_scale;
      w1_scale.resize(n * num_blocks);
      std::fill(w1_scale.begin(), w1_scale.end(),
                static_cast<xnn_bfloat16>(1.0f));
      status = xnn_define_blockwise_quantized_tensor_value_v2(
          subgraph.get(), datatype_w, /*zero_point=*/0,
          /*scale=*/w1_scale.data(), dims_w.size(), /*channel_dim=*/0,
          block_size, dims_w.data(),
          /*data=*/w1_data.data(), /*external_id=*/XNN_INVALID_VALUE_ID,
          /*flags=*/0, xnn_datatype_of<xnn_bfloat16>(), &weights_id);
    } else if (datatype_w == xnn_datatype_qcint2 && dynamically_quantize_lhs) {
      static std::vector<float> w1_scale;
      w1_scale.resize(n);
      std::fill(w1_scale.begin(), w1_scale.end(), 1.0f);
      static std::vector<float> channelwise_zero_point;
      channelwise_zero_point.resize(n);
      std::fill(channelwise_zero_point.begin(), channelwise_zero_point.end(),
                -1.0f);
      status = xnn_define_channelwise_quantized_tensor_value_v3(
          subgraph.get(), datatype_w, /*zero_point=*/0,
          /*scale=*/w1_scale.data(), dims_w.size(), /*channel_dim=*/0,
          dims_w.data(),
          /*data=*/w1_data.data(), /*external_id=*/XNN_INVALID_VALUE_ID,
          /*flags=*/0, &weights_id, channelwise_zero_point.data());
    } else if (xnn_datatype_is_channelwise_quantized(datatype_w)) {
      static std::vector<float> w1_scale;
      w1_scale.resize(n);
      std::fill(w1_scale.begin(), w1_scale.end(), 1.0f);
      status = xnn_define_channelwise_quantized_tensor_value(
          subgraph.get(), datatype_w, /*scale=*/w1_scale.data(), dims_w.size(),
          /*channel_dim=*/0, dims_w.data(),
          /*data=*/w1_data.data(), /*external_id=*/XNN_INVALID_VALUE_ID,
          /*flags=*/0, &weights_id);
    } else if (xnn_datatype_is_quantized(datatype_w)) {
      status = xnn_define_quantized_tensor_value(
          subgraph.get(), datatype_w, /*zero_point=*/0, /*scale=*/1.0f,
          dims_w.size(), dims_w.data(),
          /*data=*/w1_data.data(), /*external_id=*/XNN_INVALID_VALUE_ID,
          /*flags=*/0, &weights_id);
    } else {
      status = xnn_define_tensor_value(
          subgraph.get(), datatype_w, dims_w.size(), dims_w.data(),
          /*data=*/w1_data.data(), XNN_INVALID_VALUE_ID, /*flags=*/0,
          &weights_id);
    }
  } else {
    status = xnn_define_tensor_value(
        subgraph.get(), datatype_w, dims_w.size(), dims_w.data(),
        /*data=*/nullptr, /*external_id=*/2, XNN_VALUE_FLAG_EXTERNAL_INPUT,
        &weights_id);
  }
  if (status != xnn_status_success) {
    std::cerr << "failed to create weights tensor" << std::endl;
    return nullptr;
  }

  if (dynamically_quantize_lhs) {
    uint32_t quantized_input_id = XNN_INVALID_VALUE_ID;
    status = xnn_define_dynamically_quantized_tensor_value(
        subgraph.get(), xnn_datatype_qdint8, /*num_dims=*/dims_in.size(),
        /*num_non_batch_dims=*/1, /*dims=*/dims_in.data(),
        /*external_id=*/XNN_INVALID_VALUE_ID,
        /*flags=*/0, &quantized_input_id);
    if (status != xnn_status_success) {
      std::cerr << "failed to create dynamically quantized input tensor "
                << std::endl;
      return nullptr;
    }

    status =
        xnn_define_unary(subgraph.get(), xnn_unary_convert, /*params=*/nullptr,
                         input_id, /*output_id=*/quantized_input_id,
                         /*flags=*/0);
    if (status != xnn_status_success) {
      std::cerr << "failed to create create convert " << std::endl;
      return nullptr;
    }
    input_id = quantized_input_id;
  }

  if (gelu) {
    uint32_t activation_id;
    status = xnn_define_tensor_value(subgraph.get(), datatype_in,
                                     dims_in.size(), dims_in.data(), nullptr,
                                     XNN_INVALID_VALUE_ID, 0, &activation_id);
    if (status != xnn_status_success ||
        xnn_define_unary(subgraph.get(), xnn_unary_approxgelu, nullptr,
                         input_id, activation_id, 0) != xnn_status_success) {
      return nullptr;
    }
    input_id = activation_id;
  }

  status = xnn_define_fully_connected(
      subgraph.get(),
      /*output_min=*/-std::numeric_limits<float>::infinity(),
      /*output_max=*/std::numeric_limits<float>::infinity(),
      /*input_id=*/input_id,
      /*filter_id=*/weights_id,
      /*bias_id=*/XNN_INVALID_VALUE_ID,
      /*output_id=*/output_id,
      /*flags=*/0);
  if (status != xnn_status_success) {
    std::cerr << "failed to create node #0" << std::endl;
    return nullptr;
  }

  return subgraph.release();
}

}  // namespace models

static void FP32FullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<float>(
        FLAGS_batch_size,
        /*m=*/state.range(0), /*k=*/state.range(1), /*n=*/state.range(2));
  });
}

static void FP16FullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<xnn_float16>(
        FLAGS_batch_size,
        /*m=*/state.range(0), /*k=*/state.range(1), /*n=*/state.range(2));
  });
}

static void BF16FullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<xnn_bfloat16, xnn_bfloat16, float>(
        FLAGS_batch_size,
        /*m=*/state.range(0), /*k=*/state.range(1), /*n=*/state.range(2));
  });
}

static void BF16GeluFullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<xnn_bfloat16, xnn_bfloat16, float>(
        FLAGS_batch_size, state.range(0), state.range(1), state.range(2),
        /*dynamically_quantize_lhs=*/false, /*static_rhs=*/true, /*gelu=*/true);
  });
}

static void QD8F32QC8WFullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<float, qcint8>(
        FLAGS_batch_size,
        /*m=*/state.range(0), /*k=*/state.range(1),
        /*n=*/state.range(2),
        /*dynamically_quantize_lhs=*/true);
  });
}

static void QD8F32QC4WFullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<float, qcint4>(
        FLAGS_batch_size, state.range(0), state.range(1), state.range(2),
        /*dynamically_quantize_lhs=*/true);
  });
}

static void QD8F32QC2WFullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<float, qcint2>(
        FLAGS_batch_size, state.range(0), state.range(1), state.range(2),
        /*dynamically_quantize_lhs=*/true);
  });
}

static void QS8QC4WFullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<xnnpack::quantized<int8_t>, qcint4>(
        FLAGS_batch_size, state.range(0), state.range(1), state.range(2),
        /*dynamically_quantize_lhs=*/false);
  });
}

static void QS8QC2WFullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<xnnpack::quantized<int8_t>, qcint2>(
        FLAGS_batch_size, state.range(0), state.range(1), state.range(2),
        /*dynamically_quantize_lhs=*/false);
  });
}

static void QD8F32QB4WFullyConnected(benchmark::State& state) {
  xnnpack::RunBenchmark(state, [&state]() {
    return models::FullyConnected<float, qbint4>(
        FLAGS_batch_size, state.range(0), state.range(1), state.range(2),
        /*dynamically_quantize_lhs=*/true);
  });
}

static void FullyConnectedArgs(benchmark::Benchmark* b);
static void BlockwiseFullyConnectedArgs(benchmark::Benchmark* b);

BENCHMARK(FP32FullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(FullyConnectedArgs);

BENCHMARK(FP16FullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(FullyConnectedArgs);

BENCHMARK(BF16FullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(FullyConnectedArgs);

BENCHMARK(BF16GeluFullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->ArgNames({"M", "K", "N"})
    ->Args({1, 8, 32})
    ->Args({4096, 8, 32})
    ->Args({256, 128, 32})
    ->Args({256, 1024, 1})
    ->Args({256, 1024, 4})
    ->Args({256, 1024, 16})
    ->Args({256, 1024, 32})
    ->Args({256, 1024, 64})
    ->Args({256, 1024, 1024})
    ->Args({1, 2048, 2048})
    ->Args({41, 1536, 1536});

BENCHMARK(QD8F32QC8WFullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(FullyConnectedArgs);

BENCHMARK(QD8F32QC4WFullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(FullyConnectedArgs);

BENCHMARK(QD8F32QC2WFullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(FullyConnectedArgs);

BENCHMARK(QD8F32QB4WFullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(BlockwiseFullyConnectedArgs);

BENCHMARK(QS8QC4WFullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(FullyConnectedArgs);

BENCHMARK(QS8QC2WFullyConnected)
    ->Unit(benchmark::kMicrosecond)
    ->MeasureProcessCPUTime()
    ->UseRealTime()
    ->Apply(FullyConnectedArgs);

static void FullyConnectedArgsWithMinK(benchmark::Benchmark* b, int64_t min_k) {
  b->ArgNames({"M", "K", "N"});

  static const std::array<int64_t, 17> kDims = {
      1,   2,   4,    8,    16,   32,   64,    128,
      256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
  const int64_t kMaxSmall = 16;
  const int64_t kMinHuge = 1024;
  const int64_t kMinFLOPs = (int64_t)1 << 16;
  const int64_t kMaxFLOPs = (int64_t)1 << 30;

  for (int64_t m : kDims) {
    for (int64_t k : kDims) {
      if (k < min_k) {
        continue;
      }
      for (int64_t n : kDims) {
        const int num_small = static_cast<int>(m <= kMaxSmall) +
                              static_cast<int>(k <= kMaxSmall) +
                              static_cast<int>(n <= kMaxSmall);
        const int num_huge = static_cast<int>(m >= kMinHuge) +
                             static_cast<int>(k >= kMinHuge) +
                             static_cast<int>(n >= kMinHuge);
        const int64_t flops = m * k * n;
        if (num_small < 2 && num_huge < 2 && flops >= kMinFLOPs &&
            flops <= kMaxFLOPs) {
          b->Args({m, k, n});
        }
      }
    }
  }
}

static void FullyConnectedArgs(benchmark::Benchmark* b) {
  FullyConnectedArgsWithMinK(b, /*min_k=*/8);
}

static void BlockwiseFullyConnectedArgs(benchmark::Benchmark* b) {
  FullyConnectedArgsWithMinK(b, /*min_k=*/32);
}
