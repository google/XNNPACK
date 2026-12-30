// clang-format off
// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Specification: test/qd8-f32-qc8w-gemm-minmax.yaml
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
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__hvx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__hvx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x64c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x64c4__hvx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x64c4__hvx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x64c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x64c4__hvx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x64c4__hvx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x64c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x64c4__hvx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x64c4__hvx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x128c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x128c4__hvx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/128, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x128c4__hvx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x128c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x128c4__hvx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/128, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x128c4__hvx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x128c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x128c4__hvx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/128, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x128c4__hvx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x128c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x128c4__hvx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/128, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x128c4__hvx)
#endif  // XNN_ENABLE_HVX && XNN_ARCH_HEXAGON


#if XNN_ENABLE_RISCV_VECTOR && XNN_ARCH_RISCV
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4v__rvv(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4v__rvv,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(float), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4v__rvv)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4v__rvv(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4v__rvv,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(float), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4v__rvv)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4v__rvv(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4v__rvv,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(float), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4v__rvv)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4v__rvv(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4v__rvv,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(float), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4v__rvv)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x4v__rvv(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x4v__rvv,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(float), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x4v__rvv)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x4v__rvv(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x4v__rvv,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(float), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x4v__rvv)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x4v__rvv(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x4v__rvv,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(float), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x4v__rvv)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x4v__rvv(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x4v__rvv,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/4 * xnn_init_hardware_config()->vlenb / sizeof(float), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x4v__rvv)
#endif  // XNN_ENABLE_RISCV_VECTOR && XNN_ARCH_RISCV


#if XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2s4__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2s4__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2s4__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2s4__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2s4__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c2s4__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c2s2__wasmsimd_dot16x2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c2s2__wasmsimd_dot16x2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/2, /*sr=*/2,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c2s2__wasmsimd_dot16x2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2s4__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2s4__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2s4__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2s4__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2s4__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c2s4__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2s4__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2s4__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2s4__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2s4__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2s4__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c2s4__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2s4__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2s4__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2s4__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2s4__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2s4__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c2s4__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__wasmsimd_dot16x2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__wasmsimd_dot16x2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__wasmsimd_dot16x2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__wasmsimd_dot16x2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__wasmsimd_dot16x2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__wasmsimd_dot16x2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c2s2__wasmsimd_dot16x2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c2s2__wasmsimd_dot16x2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/2, /*sr=*/2,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c2s2__wasmsimd_dot16x2)
#endif  // XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD


#if XNN_ENABLE_ARM_I8MM && XNN_ARCH_ARM64
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x32c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x32c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x32c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x16c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/2, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x16c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x32c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x32c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x32c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x16c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/3, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x16c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x32c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x32c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x32c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/4, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x32c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x32c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x32c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x32c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x32c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x32c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/6, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x16c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/6, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x16c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x32c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x32c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x32c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x32c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x32c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x32c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__neoni8mm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x32c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x32c8__neoni8mm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x32c8__neoni8mm)
#endif  // XNN_ENABLE_ARM_I8MM && XNN_ARCH_ARM64


#if XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64 && XNN_ENABLE_ASSEMBLY
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_aarch64_neondot_ld128_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld128_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld128_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld128_2)
#endif  // XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64 && XNN_ENABLE_ASSEMBLY


#if XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM && XNN_ENABLE_ASSEMBLY
  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch32_neondot_cortex_a55(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch32_neondot_cortex_a55,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__asm_aarch32_neondot_cortex_a55)
#endif  // XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM && XNN_ENABLE_ASSEMBLY


#if XNN_ENABLE_ARM_DOTPROD && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c4__neondot,
        /*mr=*/1, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c4__neondot,
        /*mr=*/2, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c4__neondot,
        /*mr=*/3, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c4__neondot,
        /*mr=*/4, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c4__neondot,
        /*mr=*/5, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c4__neondot,
        /*mr=*/6, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c4__neondot,
        /*mr=*/7, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c4__neondot,
        /*mr=*/8, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/2, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/3, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/5, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x16c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x16c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/6, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x16c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/7, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__neondot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__neondot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/8, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__neondot)
#endif  // XNN_ENABLE_ARM_DOTPROD && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__aarch64_neondot_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__aarch64_neondot_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__aarch64_neondot_ld128)
#endif  // XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64


#if XNN_ENABLE_ARM_DOTPROD && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__neondot_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__neondot_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__neon,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__neondot_ld64)
#endif  // XNN_ENABLE_ARM_DOTPROD && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__aarch64_neondot_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__aarch64_neondot_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__aarch64_neondot_ld128)
#endif  // XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64


#if XNN_ENABLE_ARM_DOTPROD && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__neondot_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__neondot_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__neon,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__neondot_ld64)
#endif  // XNN_ENABLE_ARM_DOTPROD && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64 && XNN_ENABLE_ASSEMBLY
  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_cortex_a55(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_cortex_a55,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_cortex_a55)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c4__neondot,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_aarch64_neondot_ld128)
#endif  // XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64 && XNN_ENABLE_ASSEMBLY


#if XNN_ARCH_ARM || XNN_ARCH_ARM64
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c2s4__neon_mlal(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c2s4__neon_mlal,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c2s4__neon_mlal)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c2s4__neon_mlal(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c2s4__neon_mlal,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/2, /*sr=*/4,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c2s4__neon_mlal)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x16__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x16__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x16__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x16__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x16__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x16__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x16__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x16__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x16__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x16__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x16__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x16__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8__neon_mlal_lane_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x16__neon_mlal_lane(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x16__neon_mlal_lane,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x16__neon_mlal_lane)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x16__neon_mlal_lane_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x16__neon_mlal_lane_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/16, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x16__neon_mlal_lane_prfm)
#endif  // XNN_ARCH_ARM || XNN_ARCH_ARM64


#if XNN_ENABLE_ACE && XNN_ARCH_X86_64
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__ace(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__ace,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_ace);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__ace)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__ace(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__ace,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/16, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_ace);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__ace)
#endif  // XNN_ENABLE_ACE && XNN_ARCH_X86_64


#if XNN_ENABLE_AVX512AMX && XNN_ARCH_X86_64
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__avx512amx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__avx512amx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__avx512amx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_16x64c4__avx512amx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_16x64c4__avx512amx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/16, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_16x64c4__avx512amx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_16x64c4__avx512amx_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_16x64c4__avx512amx_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/16, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_16x64c4__avx512amx_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__avx512amx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__avx512amx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__avx512amx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__avx512amx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__avx512amx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/16, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__avx512amx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__avx512amx_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__avx512amx_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/16, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_16x32c4__avx512amx_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512amx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512amx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512amx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_16x16c4__avx512amx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_16x16c4__avx512amx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/16, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_16x16c4__avx512amx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_16x16c4__avx512amx_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_16x16c4__avx512amx_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/16, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_16x16c4__avx512amx_prfm)
#endif  // XNN_ENABLE_AVX512AMX && XNN_ARCH_X86_64


#if XNN_ENABLE_AVX512VNNI && XNN_ARCH_X86_64 && XNN_ENABLE_ASSEMBLY
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_11x16c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_11x16c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/11, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_11x16c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x32c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x32c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x32c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x32c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x32c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x32c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x32c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x32c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x32c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x32c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x32c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x32c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x32c8__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x32c8__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/32, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x32c8__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_11x32c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_11x32c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/11, /*nr=*/32, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_11x32c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_11x16c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_11x16c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/11, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_11x16c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x64c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x64c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x64c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x64c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x64c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x64c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x64c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x64c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x64c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x64c4__asm_amd64_avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x64c4__asm_amd64_avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x64c4__asm_amd64_avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x64c4__asm_amd64_avx512vnni)
#endif  // XNN_ENABLE_AVX512VNNI && XNN_ARCH_X86_64 && XNN_ENABLE_ASSEMBLY


#if XNN_ENABLE_AVX512VNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_12x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_12x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_12x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_14x16c4__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_14x16c4__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_14x16c4__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_12x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_12x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_12x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_14x16c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_14x16c4__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_14x16c4__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_12x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_12x16c8__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_12x16c8__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_14x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_14x16c8__avx512vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_14x16c8__avx512vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x16c8__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x16c8__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_12x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_12x16c8__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_12x16c8__avx512vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_14x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_14x16c8__avx512vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_14x16c8__avx512vnni_prfm)
#endif  // XNN_ENABLE_AVX512VNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512skx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512skx,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__avx256skx_madd,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512skx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512skx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512skx,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__avx256skx_madd,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512skx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512skx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512skx,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__avx256skx_madd,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512skx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512skx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512skx,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__avx256skx_madd,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512skx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512skx_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512skx_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__avx256skx_madd,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c8__avx512skx_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512skx_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512skx_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__avx256skx_madd,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x16c8__avx512skx_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512skx_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512skx_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__avx256skx_madd,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x16c8__avx512skx_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512skx_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512skx_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x16c8__avx256skx_madd,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x16c8__avx512skx_prfm)
#endif  // XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX256VNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x8c8__avx256vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x8c8__avx256vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x8c8__avx256vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x8c8__avx256vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x8c8__avx256vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x8c8__avx256vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_12x8c8__avx256vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_12x8c8__avx256vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/12, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_12x8c8__avx256vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_14x8c8__avx256vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_14x8c8__avx256vnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/14, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_14x8c8__avx256vnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_9x8c8__avx256vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_9x8c8__avx256vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/9, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_9x8c8__avx256vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_10x8c8__avx256vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_10x8c8__avx256vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/10, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_10x8c8__avx256vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_12x8c8__avx256vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_12x8c8__avx256vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/12, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_12x8c8__avx256vnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_14x8c8__avx256vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_14x8c8__avx256vnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/14, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256vnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_14x8c8__avx256vnni_prfm)
#endif  // XNN_ENABLE_AVX256VNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX256SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256skx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256skx,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__avx256skx_madd,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx256skx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256skx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256skx,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__avx256skx_madd,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avx256skx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256skx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256skx,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__avx256skx_madd,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avx256skx)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256skx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256skx,
        xnn_init_f32_minmax_scalar_params,
        xnn_qs8_packw_gemm_goi_ukernel_x8c8__avx256skx_madd,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx256skx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avx256skx)
#endif  // XNN_ENABLE_AVX256SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVXVNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avxvnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avxvnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avxvnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avxvnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avxvnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avxvnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avxvnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avxvnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avxvnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avxvnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__avxvnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__avxvnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avxvnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avxvnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avxvnni,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avxvnni)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avxvnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avxvnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avxvnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avxvnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avxvnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avxvnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avxvnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avxvnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avxvnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avxvnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avxvnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avxvnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avxvnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avxvnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c8__avxvnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__avxvnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__avxvnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8c8__avxvnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avxvnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avxvnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c8__avxvnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avxvnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avxvnni_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c8__avxvnni_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__avxvnni_u2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__avxvnni_u2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__avxvnni_u2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__avxvnni_u2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__avxvnni_u2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__avxvnni_u2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__avxvnni_u2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__avxvnni_u2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__avxvnni_u2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__avxvnni_u2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__avxvnni_u2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__avxvnni_u2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__avxvnni_u2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__avxvnni_u2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__avxvnni_u2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__avxvnni_u2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__avxvnni_u2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__avxvnni_u2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__avxvnni_u2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__avxvnni_u2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__avxvnni_u2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__avxvnni_u2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__avxvnni_u2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__avxvnni_u2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__avxvnni_u4_acc4(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__avxvnni_u4_acc4,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c4__avxvnni_u4_acc4)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__avxvnni_u4_acc4(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__avxvnni_u4_acc4,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c4__avxvnni_u4_acc4)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__avxvnni_u4_acc4(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__avxvnni_u4_acc4,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c4__avxvnni_u4_acc4)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__avxvnni_u4_acc4(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__avxvnni_u4_acc4,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c4__avxvnni_u4_acc4)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__avxvnni_u4_acc4(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__avxvnni_u4_acc4,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_5x8c4__avxvnni_u4_acc4)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__avxvnni_u4_acc4(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__avxvnni_u4_acc4,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_6x8c4__avxvnni_u4_acc4)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__avxvnni_u4_acc4(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__avxvnni_u4_acc4,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_7x8c4__avxvnni_u4_acc4)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__avxvnni_u4_acc4(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__avxvnni_u4_acc4,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_8x8c4__avxvnni_u4_acc4)
#endif  // XNN_ENABLE_AVXVNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2_acc2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2_acc2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2_acc2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2_acc2_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2_acc2_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__avx2_acc2_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avx2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avx2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__avx2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avx2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avx2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avx2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avx2_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avx2_prfm,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__avx2_prfm)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avx2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avx2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__avx2)
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__avx_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__avx_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__avx_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__avx_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__avx_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__avx_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__avx_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__avx_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__avx_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__avx_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__avx_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__avx_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__avx_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__avx_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__avx_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__avx_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__avx_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__avx_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__avx_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__avx_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__avx_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__avx_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__avx_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__avx_ld128)
#endif  // XNN_ENABLE_AVX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_SSE41 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse41_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse41_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse4_1);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse41_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse41_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse41_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse4_1);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse41_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse41_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse41_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse4_1);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse41_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse41_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse41_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse4_1);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse41_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse41_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse41_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse4_1);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse41_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse41_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse41_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse4_1);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse41_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse41_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse41_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse4_1);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse41_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse41_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse41_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse4_1);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse41_ld128)
#endif  // XNN_ENABLE_SSE41 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_SSE2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c8__sse2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c8__sse2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c8__sse2_ld128)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse2_ld64(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse2_ld64,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse2_ld64)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse2_ld128(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse2_ld128,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_sse2);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c8__sse2_ld128)
#endif  // XNN_ENABLE_SSE2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ARCH_ARM && XNN_ENABLE_ASSEMBLY
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8__asm_aarch32_neonmlal_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8__asm_aarch32_neonmlal_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8__asm_aarch32_neonmlal_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8__asm_aarch32_neonmlal_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8__asm_aarch32_neonmlal_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8__asm_aarch32_neonmlal_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8__asm_aarch32_neonmlal_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8__asm_aarch32_neonmlal_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8__asm_aarch32_neonmlal_ld64_2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8__asm_aarch32_neonmlal_ld64_2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8__asm_aarch32_neonmlal_ld64_2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/0);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8__asm_aarch32_neonmlal_ld64_2)
#endif  // XNN_ARCH_ARM && XNN_ENABLE_ASSEMBLY


#if XNN_ARCH_WASMRELAXEDSIMD
  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c16__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c16__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c16__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4c16__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4c16__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4c16__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c16__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c16__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c16__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c16__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c16__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c16__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c16__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c16__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c16__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4c16__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4c16__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/4, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4c16__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c16__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c16__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c16__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c16__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c16__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c16__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c16__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c16__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c16__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x4c16__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x4c16__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/4, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x4c16__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c16__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c16__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c16__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c16__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c16__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c16__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c16__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c16__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c16__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4c16__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4c16__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4c16__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c16__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c16__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c16__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c16__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c16__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/16, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c16__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmusdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmusdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmusdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmusdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmusdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmusdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmusdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmusdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmusdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmusdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmusdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmusdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmsdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmsdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8c8__wasmsdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmsdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmsdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8c8__wasmsdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmsdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmsdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_3x8c8__wasmsdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmsdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmsdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x8c8__wasmsdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmusdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmusdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmusdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmusdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmusdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmusdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmusdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmusdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_usdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmusdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmsdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmsdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x16c4__wasmsdot_u2)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmsdot(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmsdot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmsdot)

  static void qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmsdot_u2(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmsdot_u2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_wasm_sdot);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x16c4__wasmsdot_u2)
#endif  // XNN_ARCH_WASMRELAXEDSIMD


static void qd8_f32_qc8w_gemm_minmax_ukernel_1x2__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F32QC8W(
      state,
      xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x2__scalar,
      xnn_init_f32_minmax_scalar_params,
      xnn_pack_qs8_gemm_goi_w,
      /*mr=*/1, /*nr=*/2, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x2__scalar)

static void qd8_f32_qc8w_gemm_minmax_ukernel_1x4__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F32QC8W(
      state,
      xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x4__scalar,
      xnn_init_f32_minmax_scalar_params,
      xnn_pack_qs8_gemm_goi_w,
      /*mr=*/1, /*nr=*/4, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x4__scalar)

static void qd8_f32_qc8w_gemm_minmax_ukernel_1x8__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F32QC8W(
      state,
      xnn_qd8_f32_qc8w_gemm_minmax_ukernel_1x8__scalar,
      xnn_init_f32_minmax_scalar_params,
      xnn_pack_qs8_gemm_goi_w,
      /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_1x8__scalar)

static void qd8_f32_qc8w_gemm_minmax_ukernel_2x2__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F32QC8W(
      state,
      xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x2__scalar,
      xnn_init_f32_minmax_scalar_params,
      xnn_pack_qs8_gemm_goi_w,
      /*mr=*/2, /*nr=*/2, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x2__scalar)

static void qd8_f32_qc8w_gemm_minmax_ukernel_2x4__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F32QC8W(
      state,
      xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x4__scalar,
      xnn_init_f32_minmax_scalar_params,
      xnn_pack_qs8_gemm_goi_w,
      /*mr=*/2, /*nr=*/4, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x4__scalar)

static void qd8_f32_qc8w_gemm_minmax_ukernel_2x8__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F32QC8W(
      state,
      xnn_qd8_f32_qc8w_gemm_minmax_ukernel_2x8__scalar,
      xnn_init_f32_minmax_scalar_params,
      xnn_pack_qs8_gemm_goi_w,
      /*mr=*/2, /*nr=*/8, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_2x8__scalar)

static void qd8_f32_qc8w_gemm_minmax_ukernel_4x4__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F32QC8W(
      state,
      xnn_qd8_f32_qc8w_gemm_minmax_ukernel_4x4__scalar,
      xnn_init_f32_minmax_scalar_params,
      xnn_pack_qs8_gemm_goi_w,
      /*mr=*/4, /*nr=*/4, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_4x4__scalar)

#if XNN_ENABLE_HMX && XNN_ARCH_HEXAGON
  static void qd8_f32_qc8w_gemm_minmax_ukernel_32x64c4__hmx(benchmark::State& state) {
    GEMMBenchmark_QD8F32QC8W(
        state,
        xnn_qd8_f32_qc8w_gemm_minmax_ukernel_32x64c4__hmx,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qs8_gemm_goi_w,
        /*mr=*/32, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hmx);
  }

  BENCHMARK_GEMM(qd8_f32_qc8w_gemm_minmax_ukernel_32x64c4__hmx)
#endif  // XNN_ENABLE_HMX && XNN_ARCH_HEXAGON


}  // namespace

#ifndef XNNPACK_BENCHMARK_NO_MAIN
XNN_BENCHMARK_MAIN();
#endif
