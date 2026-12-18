// clang-format off
// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Specification: test/qd8-f16-qc2w-gemm-minmax.yaml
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
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x128c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x128c4__hvx,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/128, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x128c4__hvx)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x128c4__hvx(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x128c4__hvx,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/128, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_hvx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x128c4__hvx)
#endif  // XNN_ENABLE_HVX && XNN_ARCH_HEXAGON


#if XNN_ENABLE_ARM_I8MM && XNN_ARCH_ARM64
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_2x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x16c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/2, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x16c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_3x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_3x16c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/3, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_3x16c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x16c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x16c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_6x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_6x16c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/6, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_6x16c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__neoni8mm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__neoni8mm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__neoni8mm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__neoni8mm)
#endif  // XNN_ENABLE_ARM_I8MM && XNN_ARCH_ARM64


#if XNN_ENABLE_AVX512AMX && XNN_ARCH_X86_64
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x64c4__avx512amx(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x64c4__avx512amx,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x64c4__avx512amx)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_16x64c4__avx512amx(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_16x64c4__avx512amx,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/16, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_16x64c4__avx512amx)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_16x64c4__avx512amx_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_16x64c4__avx512amx_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/16, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512amx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_16x64c4__avx512amx_prfm)
#endif  // XNN_ENABLE_AVX512AMX && XNN_ARCH_X86_64


#if XNN_ENABLE_AVX512VNNIGFNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnnigfni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnnigfni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnnigfni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnnigfni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnnigfni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnnigfni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnnigfni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnnigfni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnnigfni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnnigfni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnnigfni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnnigfni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnnigfni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnnigfni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnnigfni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnnigfni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnnigfni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnnigfni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnnigfni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnnigfni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnnigfni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnnigfni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnnigfni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnnigfni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnnigfni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnnigfni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnnigfni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnnigfni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnnigfni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnnigfni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnnigfni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnnigfni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnnigfni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnnigfni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnnigfni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnnigfni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnnigfni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnnigfni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnnigfni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnnigfni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnnigfni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnnigfni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnnigfni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnnigfni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnnigfni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnnigfni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnnigfni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnnigfni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnnigfni_prfm)
#endif  // XNN_ENABLE_AVX512VNNIGFNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512VNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512vnni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512vnni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512vnni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512vnni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512vnni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512vnni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512vnni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512vnni_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x64c4__avx512vnni_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x64c4__avx512vnni_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/64, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512vnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x64c4__avx512vnni_prfm)
#endif  // XNN_ENABLE_AVX512VNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512skx_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512skx_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512skx_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512skx_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512skx_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512skx_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512skx_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512skx_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512skx_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512skx_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512skx_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512skx_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512skx_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512skx_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512skx_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512skx_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512skx_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512skx_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512skx_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512skx_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512skx_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512skx_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512skx_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512skx_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512skx_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512skx_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x16c8__avx512skx_madd_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512skx_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512skx_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x16c8__avx512skx_madd_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512skx_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512skx_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x16c8__avx512skx_madd_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512skx_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512skx_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x16c8__avx512skx_madd_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512skx_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512skx_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/9, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_9x16c8__avx512skx_madd_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512skx_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512skx_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/10, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_10x16c8__avx512skx_madd_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512skx_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512skx_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/12, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_12x16c8__avx512skx_madd_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512skx_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512skx_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/14, /*nr=*/16, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx512skx);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_14x16c8__avx512skx_madd_prfm)
#endif  // XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVXVNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__avxvnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__avxvnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__avxvnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__avxvnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__avxvnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__avxvnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__avxvnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__avxvnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__avxvnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__avxvnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__avxvnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__avxvnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__avxvnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__avxvnni)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__avxvnni(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__avxvnni,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avxvnni);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__avxvnni)
#endif  // XNN_ENABLE_AVXVNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__avx2_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__avx2_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x8c8__avx2_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__avx2_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__avx2_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x8c8__avx2_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__avx2_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__avx2_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_3x8c8__avx2_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__avx2_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__avx2_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x8c8__avx2_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__avx2_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__avx2_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x8c8__avx2_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__avx2_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__avx2_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_6x8c8__avx2_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__avx2_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__avx2_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x8c8__avx2_madd)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__avx2_madd(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__avx2_madd,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_avx2);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x8c8__avx2_madd)
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x4c8__f16c_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x4c8__f16c_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_f16c);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x4c8__f16c_madd_prfm)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x4c8__f16c_madd_prfm(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x4c8__f16c_madd_prfm,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/4, /*kr=*/8, /*sr=*/1,
        /*arch_flags=*/xnn_arch_x86_f16c);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x4c8__f16c_madd_prfm)
#endif  // XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


static void qd8_f16_qc2w_gemm_minmax_ukernel_1x1__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F16QC2W(
      state,
      xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x1__scalar,
      xnn_init_f16_minmax_scalar_params,
      xnn_pack_qd8_qc2w_gemm_goi_w,
      /*mr=*/1, /*nr=*/1, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x1__scalar)

static void qd8_f16_qc2w_gemm_minmax_ukernel_1x2__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F16QC2W(
      state,
      xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x2__scalar,
      xnn_init_f16_minmax_scalar_params,
      xnn_pack_qd8_qc2w_gemm_goi_w,
      /*mr=*/1, /*nr=*/2, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x2__scalar)

static void qd8_f16_qc2w_gemm_minmax_ukernel_1x4__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F16QC2W(
      state,
      xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x4__scalar,
      xnn_init_f16_minmax_scalar_params,
      xnn_pack_qd8_qc2w_gemm_goi_w,
      /*mr=*/1, /*nr=*/4, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x4__scalar)

static void qd8_f16_qc2w_gemm_minmax_ukernel_1x8__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F16QC2W(
      state,
      xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x8__scalar,
      xnn_init_f16_minmax_scalar_params,
      xnn_pack_qd8_qc2w_gemm_goi_w,
      /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x8__scalar)

static void qd8_f16_qc2w_gemm_minmax_ukernel_2x2__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F16QC2W(
      state,
      xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x2__scalar,
      xnn_init_f16_minmax_scalar_params,
      xnn_pack_qd8_qc2w_gemm_goi_w,
      /*mr=*/2, /*nr=*/2, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x2__scalar)

static void qd8_f16_qc2w_gemm_minmax_ukernel_2x4__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F16QC2W(
      state,
      xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x4__scalar,
      xnn_init_f16_minmax_scalar_params,
      xnn_pack_qd8_qc2w_gemm_goi_w,
      /*mr=*/2, /*nr=*/4, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x4__scalar)

static void qd8_f16_qc2w_gemm_minmax_ukernel_2x8__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F16QC2W(
      state,
      xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x8__scalar,
      xnn_init_f16_minmax_scalar_params,
      xnn_pack_qd8_qc2w_gemm_goi_w,
      /*mr=*/2, /*nr=*/8, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x8__scalar)

static void qd8_f16_qc2w_gemm_minmax_ukernel_4x4__scalar(benchmark::State& state) {
  GEMMBenchmark_QD8F16QC2W(
      state,
      xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x4__scalar,
      xnn_init_f16_minmax_scalar_params,
      xnn_pack_qd8_qc2w_gemm_goi_w,
      /*mr=*/4, /*nr=*/4, /*kr=*/1, /*sr=*/1,
      /*arch_flags=*/0);
}

BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x4__scalar)

#if XNN_ENABLE_ARM_DOTPROD && XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x8c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x8c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x8c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_2x8c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x8c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/2, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x8c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_3x8c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_3x8c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/3, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_3x8c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x8c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x8c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x8c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x8c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x8c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x8c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_6x8c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_6x8c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/6, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_6x8c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x8c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x8c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x8c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x8c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x8c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/8, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x8c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x16c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x16c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x16c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_2x16c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x16c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/2, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x16c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_3x16c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_3x16c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/3, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_3x16c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x16c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x16c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x16c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_5x16c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_5x16c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/5, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_5x16c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_6x16c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_6x16c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/6, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_6x16c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_7x16c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_7x16c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/7, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_7x16c4__neondotfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_8x16c4__neondotfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_8x16c4__neondotfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/8, /*nr=*/16, /*kr=*/4, /*sr=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot | xnn_arch_arm_neon_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_8x16c4__neondotfp16arith)
#endif  // XNN_ENABLE_ARM_DOTPROD && XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV
  static void qd8_f16_qc2w_gemm_minmax_ukernel_1x2v__rvvfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_1x2v__rvvfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/1, /*nr=*/2 * xnn_init_hardware_config()->vlenb / sizeof(xnn_float16), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_1x2v__rvvfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_2x2v__rvvfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_2x2v__rvvfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/2, /*nr=*/2 * xnn_init_hardware_config()->vlenb / sizeof(xnn_float16), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_2x2v__rvvfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_3x2v__rvvfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_3x2v__rvvfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/3, /*nr=*/2 * xnn_init_hardware_config()->vlenb / sizeof(xnn_float16), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_3x2v__rvvfp16arith)

  static void qd8_f16_qc2w_gemm_minmax_ukernel_4x2v__rvvfp16arith(benchmark::State& state) {
    GEMMBenchmark_QD8F16QC2W(
        state,
        xnn_qd8_f16_qc2w_gemm_minmax_ukernel_4x2v__rvvfp16arith,
        xnn_init_f16_minmax_scalar_params,
        xnn_pack_qd8_qc2w_gemm_goi_w,
        /*mr=*/4, /*nr=*/2 * xnn_init_hardware_config()->vlenb / sizeof(xnn_float16), /*kr=*/1, /*sr=*/1,
        /*arch_flags=*/xnn_arch_riscv_vector_fp16_arith);
  }

  BENCHMARK_GEMM(qd8_f16_qc2w_gemm_minmax_ukernel_4x2v__rvvfp16arith)
#endif  // XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV


}  // namespace

#ifndef XNNPACK_BENCHMARK_NO_MAIN
XNN_BENCHMARK_MAIN();
#endif
