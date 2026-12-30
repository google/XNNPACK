// clang-format off
// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Specification: test/f16-gemm-minmax.yaml
//   Generator: tools/generate-gemm-test.py

#include <cstdint>
#include <functional>

#include <benchmark/benchmark.h>
#include "bench/gemm-benchmark.h"
#include "bench/utils.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/pack-lh.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/packw.h"

namespace {



#if XNN_ENABLE_HVX && XNN_ARCH_HEXAGON
  static void f16_gemm_minmax_ukernel_1x64c2__hvx(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x64c2__hvx,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64c2__hvx,
        /*mr=*/1, /*nr=*/64, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x64c2__hvx)

  static void f16_gemm_minmax_ukernel_4x64c2__hvx(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x64c2__hvx,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64c2__hvx,
        /*mr=*/4, /*nr=*/64, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x64c2__hvx)
#endif  // XNN_ENABLE_HVX && XNN_ARCH_HEXAGON


#if XNN_ARCH_WASMRELAXEDSIMDFP16
  static void f16_gemm_minmax_ukernel_1x8__wasmrelaxedsimdfp16_splat(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x8__wasmrelaxedsimdfp16_splat,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__scalar_int_u4,
        /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x8__wasmrelaxedsimdfp16_splat)

  static void f16_gemm_minmax_ukernel_4x8__wasmrelaxedsimdfp16_splat(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x8__wasmrelaxedsimdfp16_splat,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__scalar_int_u4,
        /*mr=*/4, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x8__wasmrelaxedsimdfp16_splat)

  static void f16_gemm_minmax_ukernel_6x8__wasmrelaxedsimdfp16_splat(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x8__wasmrelaxedsimdfp16_splat,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__scalar_int_u4,
        /*mr=*/6, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x8__wasmrelaxedsimdfp16_splat)

  static void f16_gemm_minmax_ukernel_8x8__wasmrelaxedsimdfp16_splat(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x8__wasmrelaxedsimdfp16_splat,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__scalar_int_u4,
        /*mr=*/8, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x8__wasmrelaxedsimdfp16_splat)

  static void f16_gemm_minmax_ukernel_1x16__wasmrelaxedsimdfp16_splat(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x16__wasmrelaxedsimdfp16_splat,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__scalar_int_u4,
        /*mr=*/1, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x16__wasmrelaxedsimdfp16_splat)

  static void f16_gemm_minmax_ukernel_4x16__wasmrelaxedsimdfp16_splat(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x16__wasmrelaxedsimdfp16_splat,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__scalar_int_u4,
        /*mr=*/4, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x16__wasmrelaxedsimdfp16_splat)

  static void f16_gemm_minmax_ukernel_6x16__wasmrelaxedsimdfp16_splat(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x16__wasmrelaxedsimdfp16_splat,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__scalar_int_u4,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x16__wasmrelaxedsimdfp16_splat)

  static void f16_gemm_minmax_ukernel_8x16__wasmrelaxedsimdfp16_splat(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x16__wasmrelaxedsimdfp16_splat,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__scalar_int_u4,
        /*mr=*/8, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x16__wasmrelaxedsimdfp16_splat)
#endif  // XNN_ARCH_WASMRELAXEDSIMDFP16


#if XNN_ENABLE_AVX512AMXFP16 && XNN_ARCH_X86_64
  #if XNN_ENABLE_AVX512SKX
  static void f16_gemm_minmax_ukernel_1x16c2__avx512amxfp16(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x16c2__avx512amxfp16,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16c2__avx512skx_u16,
        /*mr=*/1, /*nr=*/16, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x16c2__avx512amxfp16)

  static void f16_gemm_minmax_ukernel_16x16c2__avx512amxfp16(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_16x16c2__avx512amxfp16,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16c2__avx512skx_u16,
        /*mr=*/16, /*nr=*/16, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_16x16c2__avx512amxfp16)

  static void f16_gemm_minmax_ukernel_16x16c2__avx512amxfp16_prfm(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_16x16c2__avx512amxfp16_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16c2__avx512skx_u16,
        /*mr=*/16, /*nr=*/16, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_16x16c2__avx512amxfp16_prfm)

  static void f16_gemm_minmax_ukernel_1x32c2__avx512amxfp16(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x32c2__avx512amxfp16,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32c2__avx512skx_u16,
        /*mr=*/1, /*nr=*/32, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x32c2__avx512amxfp16)

  static void f16_gemm_minmax_ukernel_16x32c2__avx512amxfp16(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_16x32c2__avx512amxfp16,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32c2__avx512skx_u16,
        /*mr=*/16, /*nr=*/32, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_16x32c2__avx512amxfp16)

  static void f16_gemm_minmax_ukernel_16x32c2__avx512amxfp16_prfm(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_16x32c2__avx512amxfp16_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32c2__avx512skx_u16,
        /*mr=*/16, /*nr=*/32, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_16x32c2__avx512amxfp16_prfm)

  static void f16_gemm_minmax_ukernel_1x64c2__avx512amxfp16(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x64c2__avx512amxfp16,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64c2__avx512skx_u16,
        /*mr=*/1, /*nr=*/64, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x64c2__avx512amxfp16)

  static void f16_gemm_minmax_ukernel_16x64c2__avx512amxfp16(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_16x64c2__avx512amxfp16,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64c2__avx512skx_u16,
        /*mr=*/16, /*nr=*/64, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_16x64c2__avx512amxfp16)

  static void f16_gemm_minmax_ukernel_16x64c2__avx512amxfp16_prfm(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_16x64c2__avx512amxfp16_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64c2__avx512skx_u16,
        /*mr=*/16, /*nr=*/64, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amxfp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_16x64c2__avx512amxfp16_prfm)
  #endif  // XNN_ENABLE_AVX512SKX
#endif  // XNN_ENABLE_AVX512AMXFP16 && XNN_ARCH_X86_64


#if XNN_ENABLE_AVX10_2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  #if XNN_ENABLE_AVX512SKX
  static void f16_gemm_minmax_ukernel_1x32c2__avx10_2_broadcast_acc2(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x32c2__avx10_2_broadcast_acc2,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32c2__avx512skx_u16,
        /*mr=*/1, /*nr=*/32, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx10_2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x32c2__avx10_2_broadcast_acc2)

  static void f16_gemm_minmax_ukernel_4x32c2__avx10_2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x32c2__avx10_2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32c2__avx512skx_u16,
        /*mr=*/4, /*nr=*/32, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx10_2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x32c2__avx10_2_broadcast)

  static void f16_gemm_minmax_ukernel_10x32c2__avx10_2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_10x32c2__avx10_2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32c2__avx512skx_u16,
        /*mr=*/10, /*nr=*/32, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx10_2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_10x32c2__avx10_2_broadcast)

  static void f16_gemm_minmax_ukernel_1x64c2__avx10_2_broadcast_acc2(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x64c2__avx10_2_broadcast_acc2,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64c2__avx512skx_u16,
        /*mr=*/1, /*nr=*/64, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx10_2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x64c2__avx10_2_broadcast_acc2)
  #endif  // XNN_ENABLE_AVX512SKX
#endif  // XNN_ENABLE_AVX10_2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512FP16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void f16_gemm_minmax_ukernel_1x32__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x32__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/1, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x32__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_4x32__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x32__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/4, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x32__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_5x32__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_5x32__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/5, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_5x32__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_6x32__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x32__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/6, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x32__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_7x32__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_7x32__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/7, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_7x32__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_8x32__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x32__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/8, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x32__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_1x64__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x64__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64__avx512skx_u16,
        /*mr=*/1, /*nr=*/64, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x64__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_4x64__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x64__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64__avx512skx_u16,
        /*mr=*/4, /*nr=*/64, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x64__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_5x64__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_5x64__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64__avx512skx_u16,
        /*mr=*/5, /*nr=*/64, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_5x64__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_6x64__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x64__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64__avx512skx_u16,
        /*mr=*/6, /*nr=*/64, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x64__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_7x64__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_7x64__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64__avx512skx_u16,
        /*mr=*/7, /*nr=*/64, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_7x64__avx512fp16_broadcast)

  static void f16_gemm_minmax_ukernel_8x64__avx512fp16_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x64__avx512fp16_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x64__avx512skx_u16,
        /*mr=*/8, /*nr=*/64, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512fp16);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x64__avx512fp16_broadcast)
#endif  // XNN_ENABLE_AVX512FP16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void f16_gemm_minmax_ukernel_1x16__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x16__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx256skx_u16_prfm,
        /*mr=*/1, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x16__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_4x16__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x16__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx256skx_u16_prfm,
        /*mr=*/4, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x16__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_5x16__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_5x16__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx256skx_u16_prfm,
        /*mr=*/5, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_5x16__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_6x16__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x16__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx256skx_u16_prfm,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x16__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_7x16__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_7x16__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx256skx_u16_prfm,
        /*mr=*/7, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_7x16__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_8x16__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x16__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx256skx_u16_prfm,
        /*mr=*/8, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x16__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_1x32__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x32__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/1, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x32__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_4x32__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x32__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/4, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x32__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_5x32__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_5x32__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/5, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_5x32__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_6x32__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x32__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/6, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x32__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_7x32__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_7x32__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/7, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_7x32__avx512skx_broadcast)

  static void f16_gemm_minmax_ukernel_8x32__avx512skx_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x32__avx512skx_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16,
        /*mr=*/8, /*nr=*/32, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x32__avx512skx_broadcast)
#endif  // XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void f16_gemm_minmax_ukernel_1x8__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x8__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__avx2_u16,
        /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x8__avx2_broadcast)

  static void f16_gemm_minmax_ukernel_4x8__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x8__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__avx2_u16,
        /*mr=*/4, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x8__avx2_broadcast)

  static void f16_gemm_minmax_ukernel_5x8__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_5x8__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__avx2_u16,
        /*mr=*/5, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_5x8__avx2_broadcast)

  static void f16_gemm_minmax_ukernel_6x8__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x8__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__avx2_u16,
        /*mr=*/6, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x8__avx2_broadcast)

  static void f16_gemm_minmax_ukernel_7x8__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_7x8__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__avx2_u16,
        /*mr=*/7, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_7x8__avx2_broadcast)

  static void f16_gemm_minmax_ukernel_1x16__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x16__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx2_u16_prfm,
        /*mr=*/1, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x16__avx2_broadcast)

  static void f16_gemm_minmax_ukernel_3x16__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_3x16__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx2_u16_prfm,
        /*mr=*/3, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_3x16__avx2_broadcast)

  static void f16_gemm_minmax_ukernel_4x16__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x16__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx2_u16_prfm,
        /*mr=*/4, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x16__avx2_broadcast)

  static void f16_gemm_minmax_ukernel_5x16__avx2_broadcast(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_5x16__avx2_broadcast,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__avx2_u16_prfm,
        /*mr=*/5, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_5x16__avx2_broadcast)
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64 && XNN_ENABLE_ASSEMBLY
  static void f16_gemm_minmax_ukernel_1x8__asm_aarch64_neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x8__asm_aarch64_neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8,
        /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x8__asm_aarch64_neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_4x8__asm_aarch64_neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x8__asm_aarch64_neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8,
        /*mr=*/4, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x8__asm_aarch64_neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_6x8__asm_aarch64_neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x8__asm_aarch64_neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8,
        /*mr=*/6, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x8__asm_aarch64_neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_8x8__asm_aarch64_neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x8__asm_aarch64_neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8,
        /*mr=*/8, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x8__asm_aarch64_neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_1x16__asm_aarch64_neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x16__asm_aarch64_neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/1, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x16__asm_aarch64_neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_4x16__asm_aarch64_neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x16__asm_aarch64_neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/4, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x16__asm_aarch64_neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a55(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a55,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a55)

  static void f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a55r0(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a55r0,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a55r0)

  static void f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a75(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a75,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a75)

  static void f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_ld64)
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64 && XNN_ENABLE_ASSEMBLY


#if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  static void f16_gemm_minmax_ukernel_1x8__neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x8__neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8,
        /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x8__neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_4x8__neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x8__neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8,
        /*mr=*/4, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x8__neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_6x8__neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x8__neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8,
        /*mr=*/6, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x8__neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_8x8__neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x8__neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8,
        /*mr=*/8, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x8__neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_1x16__neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x16__neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/1, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x16__neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_4x16__neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x16__neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/4, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x16__neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_6x16__neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_6x16__neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_6x16__neonfp16arith_ld64)

  static void f16_gemm_minmax_ukernel_8x16__neonfp16arith_ld64(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_8x16__neonfp16arith_ld64,
        xnn_init_f16_minmax_scalar_params,
        xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8,
        /*mr=*/8, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_8x16__neonfp16arith_ld64)
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV
  static void f16_gemm_minmax_ukernel_1x4v__rvvfp16arith(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_1x4v__rvvfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_f16_gemm_goi_w,
        /*mr=*/1, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(xnn_float16), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_1x4v__rvvfp16arith)

  static void f16_gemm_minmax_ukernel_4x4v__rvvfp16arith(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_4x4v__rvvfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_f16_gemm_goi_w,
        /*mr=*/4, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(xnn_float16), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_4x4v__rvvfp16arith)

  static void f16_gemm_minmax_ukernel_7x4v__rvvfp16arith(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_7x4v__rvvfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_f16_gemm_goi_w,
        /*mr=*/7, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(xnn_float16), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector_fp16_arith);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_7x4v__rvvfp16arith)
#endif  // XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV


#if XNN_ENABLE_HMX && XNN_ARCH_HEXAGON
  static void f16_gemm_minmax_ukernel_32x64c2__hmx(benchmark::State& state) {
    GEMMBenchmark_F16(
        state,
        xnn_f16_gemm_minmax_ukernel_32x64c2__hmx,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_f16_gemm_goi_w,
        /*mr=*/32, /*nr=*/64, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hmx);
  }

  BENCHMARK_GEMM(f16_gemm_minmax_ukernel_32x64c2__hmx)
#endif  // XNN_ENABLE_HMX && XNN_ARCH_HEXAGON


}  // namespace

#ifndef XNNPACK_BENCHMARK_NO_MAIN
XNN_BENCHMARK_MAIN();
#endif
