// clang-format off
// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Specification: test/qp8-f32-qc2w-gemm-minmax.yaml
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



#if XNN_ENABLE_ARM_I8MM && XNN_ARCH_ARM64
  static void qp8_f32_qc2w_gemm_minmax_ukernel_8x8c16s2__neoni8mm_mstep2(benchmark::State& state) {
    GEMMBenchmark_QP8F32QC2W(
        state,
        xnn_qp8_f32_qc2w_gemm_minmax_ukernel_8x8c16s2__neoni8mm_mstep2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qp8_qs2_weights_and_biases,
        xnn_packed_stride_qp8_qs2_weights_and_biases,
        /*mr=*/8, /*nr=*/8, /*kr=*/16, /*sr=*/2,
        /*mr_packed=*/4,
        /*arch_flags=*/xnn_arch_arm_neon_i8mm);
  }

  BENCHMARK_GEMM(qp8_f32_qc2w_gemm_minmax_ukernel_8x8c16s2__neoni8mm_mstep2)
#endif  // XNN_ENABLE_ARM_I8MM && XNN_ARCH_ARM64


#if XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64
  static void qp8_f32_qc2w_gemm_minmax_ukernel_1x8c16s2__aarch64_neondot(benchmark::State& state) {
    GEMMBenchmark_QP8F32QC2W(
        state,
        xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x8c16s2__aarch64_neondot,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qp8_qs2_weights_and_biases,
        xnn_packed_stride_qp8_qs2_weights_and_biases,
        /*mr=*/1, /*nr=*/8, /*kr=*/16, /*sr=*/2,
        /*mr_packed=*/1,
        /*arch_flags=*/xnn_arch_arm_neon_dot);
  }

  BENCHMARK_GEMM(qp8_f32_qc2w_gemm_minmax_ukernel_1x8c16s2__aarch64_neondot)
#endif  // XNN_ENABLE_ARM_DOTPROD && XNN_ARCH_ARM64


#if XNN_ENABLE_ARM_SME2 && XNN_ARCH_ARM64
  #if XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI
  static void qp8_f32_qc2w_gemm_minmax_ukernel_1x64c4__neonsme2(benchmark::State& state) {
    GEMMBenchmark_QP8F32QC2W(
        state,
        xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x64c4__neonsme2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_kai_qs2_weights_and_biases_sme2,
        xnn_packed_stride_kai_qs2_weights_and_biases_sme2,
        /*mr=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme2) == xnn_arch_arm_sme2) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x64c4__neonsme2_get_mr();
        } else {
          return 0;
        }
      }
  , /*nr=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme2) == xnn_arch_arm_sme2) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x64c4__neonsme2_get_nr();
        } else {
          return 0;
        }
      }
  , /*kr=*/4, /*sr=*/1,
        /*mr_packed=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme2) == xnn_arch_arm_sme2) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x64c4__neonsme2_get_mr();
        } else {
          return 0;
        }
      }
  ,
        /*arch_flags=*/xnn_arch_arm_sme2);
  }

  BENCHMARK_GEMM(qp8_f32_qc2w_gemm_minmax_ukernel_1x64c4__neonsme2)

  static void qp8_f32_qc2w_gemm_minmax_ukernel_16x64c4__neonsme2(benchmark::State& state) {
    GEMMBenchmark_QP8F32QC2W(
        state,
        xnn_qp8_f32_qc2w_gemm_minmax_ukernel_16x64c4__neonsme2,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_kai_qs2_weights_and_biases_sme2,
        xnn_packed_stride_kai_qs2_weights_and_biases_sme2,
        /*mr=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme2) == xnn_arch_arm_sme2) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_16x64c4__neonsme2_get_mr();
        } else {
          return 0;
        }
      }
  , /*nr=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme2) == xnn_arch_arm_sme2) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_16x64c4__neonsme2_get_nr();
        } else {
          return 0;
        }
      }
  , /*kr=*/4, /*sr=*/1,
        /*mr_packed=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme2) == xnn_arch_arm_sme2) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_16x64c4__neonsme2_get_mr();
        } else {
          return 0;
        }
      }
  ,
        /*arch_flags=*/xnn_arch_arm_sme2);
  }

  BENCHMARK_GEMM(qp8_f32_qc2w_gemm_minmax_ukernel_16x64c4__neonsme2)
  #endif  // XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI
#endif  // XNN_ENABLE_ARM_SME2 && XNN_ARCH_ARM64


#if XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE && XNN_ARCH_ARM64
  #if XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
  static void qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme(benchmark::State& state) {
    GEMMBenchmark_QP8F32QC2W(
        state,
        xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qp8_qs2_weights_and_biases,
        xnn_packed_stride_qp8_qs2_weights_and_biases,
        /*mr=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme) == xnn_arch_arm_sme) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme_get_mr();
        } else {
          return 0;
        }
      }
  , /*nr=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme) == xnn_arch_arm_sme) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme_get_nr();
        } else {
          return 0;
        }
      }
  , /*kr=*/4, /*sr=*/1,
        /*mr_packed=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme) == xnn_arch_arm_sme) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme_get_mr();
        } else {
          return 0;
        }
      }
  ,
        /*arch_flags=*/xnn_arch_arm_sme);
  }

  BENCHMARK_GEMM(qp8_f32_qc2w_gemm_minmax_ukernel_1x32c4__sme)

  static void qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme(benchmark::State& state) {
    GEMMBenchmark_QP8F32QC2W(
        state,
        xnn_qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme,
        xnn_init_f32_minmax_scalar_params,
        xnn_pack_qp8_qs2_weights_and_biases,
        xnn_packed_stride_qp8_qs2_weights_and_biases,
        /*mr=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme) == xnn_arch_arm_sme) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme_get_mr();
        } else {
          return 0;
        }
      }
  , /*nr=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme) == xnn_arch_arm_sme) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme_get_nr();
        } else {
          return 0;
        }
      }
  , /*kr=*/4, /*sr=*/1,
        /*mr_packed=*/[]() -> size_t {
        const struct xnn_hardware_config* hardware_config =
              xnn_init_hardware_config();
        if (hardware_config != nullptr && (hardware_config->arch_flags & xnn_arch_arm_sme) == xnn_arch_arm_sme) {
          return xnn_qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme_get_mr();
        } else {
          return 0;
        }
      }
  ,
        /*arch_flags=*/xnn_arch_arm_sme);
  }

  BENCHMARK_GEMM(qp8_f32_qc2w_gemm_minmax_ukernel_32x32c4__sme)
  #endif  // XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
#endif  // XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE && XNN_ARCH_ARM64


}  // namespace

#ifndef XNNPACK_BENCHMARK_NO_MAIN
XNN_BENCHMARK_MAIN();
#endif
