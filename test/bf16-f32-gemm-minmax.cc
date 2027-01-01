// clang-format off
// Copyright (c) Facebook, Inc. and its affiliates.
// All rights reserved.
//
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Specification: test/bf16-f32-gemm-minmax.yaml
//   Generator: tools/generate-gemm-test.py

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "src/xnnpack/allocator.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/pack-lh.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/packw.h"
#include "src/xnnpack/ppmm.h"
#include "src/xnnpack/requantization.h"
#include "test/gemm-microkernel-tester.h"
#include "test/next_prime.h"

namespace {

struct ConstantOrFunction {
  ConstantOrFunction(size_t x) : fn([x]() { return x; }) {}  //NOLINT
  ConstantOrFunction(int x) : fn([x]() { return x; }) {}  //NOLINT
  template <typename Fn>
  ConstantOrFunction(Fn fn) : fn(std::move(fn)) {}  //NOLINT

  std::function<size_t()> fn;

  operator size_t() const { return fn(); }  //NOLINT
};


namespace {

// NOLINTNEXTLINE(clang-diagnostic-unused-function)
std::vector<GemmTestParams> CreateTests1(
    size_t k_block, size_t adj_k_block,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    bool is_igemm,
    bool unsigned_inputs,
    uint8_t planes,
    std::function<void(GemmMicrokernelTester& tester)> test_func,
    uint64_t arch_flags = 0) {
  std::string kbs = std::to_string(k_block);
  std::string akbs = std::to_string(adj_k_block);
  std::string nrs = std::to_string(nr);

  const GemmMicrokernelTester tester = GemmMicrokernelTester()
      .mr(mr).nr(nr).kr(kr).sr(sr).unsigned_inputs(unsigned_inputs).planes(planes);

  std::vector<GemmTestParams> gemm_tests;
  gemm_tests.reserve(42);

  gemm_tests.push_back(GemmTestParams(
      "k_eq_" + kbs,
      tester.clone()
          .m(mr).n(nr).k(k_block)
      , test_func, arch_flags));
  if (!is_igemm) {
    gemm_tests.push_back(GemmTestParams(
        "k_eq_" + kbs + "_strided_a",
        tester.clone()
            .m(mr).n(nr).k(k_block)
            .a_stride(xnnpack::NextPrime(k_block + 1))
        , test_func, arch_flags));
  }
  gemm_tests.push_back(GemmTestParams(
      "k_eq_" + kbs + "_subtile",
      tester.clone()
          .k(k_block)
      , test_func, arch_flags)
      .loop_n(1, nr)
      .loop_m(1, mr));
  gemm_tests.push_back(GemmTestParams(
      "k_eq_" + kbs + "_subtile_m",
      tester.clone()
          .n(nr).k(k_block)
      , test_func, arch_flags)
      .loop_m(1, mr));
  gemm_tests.push_back(GemmTestParams(
      "k_eq_" + kbs + "_subtile_n",
      tester.clone()
          .m(mr).k(k_block)
      , test_func, arch_flags)
      .loop_n(1, nr));
  if (k_block > 1) {
    gemm_tests.push_back(GemmTestParams(
        "k_lt_" + akbs,
        tester.clone()
            .m(mr).n(nr)
        , test_func, arch_flags)
        .loop_k(1, adj_k_block - 1));
    if (!is_igemm) {
      gemm_tests.push_back(GemmTestParams(
          "k_lt_" + akbs + "_strided_a",
          tester.clone()
              .m(mr).n(nr)
              .a_stride(xnnpack::NextPrime(adj_k_block + 1))
          , test_func, arch_flags)
          .loop_k(1, adj_k_block - 1));
    }
    gemm_tests.push_back(GemmTestParams(
        "k_lt_" + akbs + "_subtile",
        tester.clone()
        , test_func, arch_flags)
        .loop_k(1, adj_k_block - 1)
        .loop_n(1, nr)
        .loop_m(1, mr));
  }
  gemm_tests.push_back(GemmTestParams(
      "k_gt_" + akbs,
      tester.clone()
          .m(mr).n(nr)
      , test_func, arch_flags)
      .loop_k(adj_k_block + 1, adj_k_block * 2 - 1, k_block));
  if (is_igemm) {
    gemm_tests.push_back(GemmTestParams(
        "k_gt_" + akbs + "_strided_a",
        tester.clone()
            .m(mr).n(nr)
            .a_stride(xnnpack::NextPrime(adj_k_block * 2 + 1))
      , test_func, arch_flags)
      .loop_k(adj_k_block + 1, adj_k_block * 2 - 1, k_block));
  }
  gemm_tests.push_back(GemmTestParams(
      "k_gt_" + akbs + "_subtile",
      tester.clone()
      , test_func, arch_flags)
      .loop_k(adj_k_block + 1, adj_k_block * 2 - 1, k_block)
      .loop_n(1, nr)
      .loop_m(1, mr));
  if (k_block > 1) {
    gemm_tests.push_back(GemmTestParams(
        "k_div_" + kbs,
        tester.clone()
            .m(mr).n(nr)
        , test_func, arch_flags)
        .loop_k(adj_k_block + k_block, k_block * 5, k_block));
    if (is_igemm) {
      gemm_tests.push_back(GemmTestParams(
          "k_div_" + kbs + "_strided_a",
          tester.clone()
              .m(mr).n(nr)
              .a_stride(xnnpack::NextPrime(k_block * 3 + 1))
          , test_func, arch_flags)
          .loop_k(adj_k_block + k_block, k_block * 3, k_block));
    }
    gemm_tests.push_back(GemmTestParams(
        "k_div_" + kbs + "_subtile",
        tester.clone()
        , test_func, arch_flags)
        .loop_k(adj_k_block + k_block, k_block * 5, k_block)
        .loop_n(1, nr)
        .loop_m(1, mr));
  }
  gemm_tests.push_back(GemmTestParams(
      "n_gt_" + nrs,
      tester.clone()
          .m(mr)
      , test_func, arch_flags)
      .loop_n(nr + 1, nr * 2 - 1)
      .loop_k(1, k_block * 3, k_block + 1));
  if (!is_igemm) {
    gemm_tests.push_back(GemmTestParams(
        "n_gt_" + nrs + "_strided_a",
        tester.clone()
            .m(mr)
            .a_stride(xnnpack::NextPrime(k_block * 3 + 1))
        , test_func, arch_flags)
        .loop_n(nr + 1, nr * 2 - 1)
        .loop_k(1, k_block * 3, k_block));
  }
  gemm_tests.push_back(GemmTestParams(
      "n_gt_" + nrs + "_subtile",
      tester.clone()
      , test_func, arch_flags)
      .loop_n(nr + 1, nr * 2 - 1)
      .loop_k(1, k_block * 3, k_block + 1)
      .loop_m(1, mr));
  gemm_tests.push_back(GemmTestParams(
      "n_div_" + nrs,
      tester.clone()
          .m(mr)
      , test_func, arch_flags)
      .loop_n(nr * 2, nr * 3, nr)
      .loop_k(1, k_block * 3, k_block + 1));
  if (!is_igemm) {
    gemm_tests.push_back(GemmTestParams(
        "n_div_" + nrs + "_strided_a",
        tester.clone()
            .m(mr)
            .a_stride(xnnpack::NextPrime(k_block * 3 + 1))
        , test_func, arch_flags)
        .loop_n(nr * 2, nr * 3, nr)
        .loop_k(1, k_block * 3, k_block));
  }
  gemm_tests.push_back(GemmTestParams(
      "n_div_" + nrs + "_subtile",
      tester.clone()
      , test_func, arch_flags)
      .loop_n(nr * 2, nr * 3, nr)
      .loop_k(1, k_block * 3, k_block + 1)
      .loop_m(1, mr));
  if (is_igemm) {
    gemm_tests.push_back(GemmTestParams(
        "small_kernel",
        tester.clone()
            .m(mr).n(nr).ks(3)
        , test_func, arch_flags)
        .loop_k(1, k_block * 3, k_block + 1));
    gemm_tests.push_back(GemmTestParams(
        "small_kernel_subtile",
        tester.clone()
            .ks(3)
        , test_func, arch_flags)
        .loop_k(1, k_block * 3, k_block + 1)
        .loop_n(1, nr)
        .loop_m(1, mr));
    gemm_tests.push_back(GemmTestParams(
        "n_gt_" + nrs + "_small_kernel",
        tester.clone()
            .m(mr).ks(3)
        , test_func, arch_flags)
        .loop_n(nr + 1, nr * 2 - 1)
        .loop_k(1, k_block * 3, k_block + 1));
    gemm_tests.push_back(GemmTestParams(
        "n_div_" + nrs + "_small_kernel",
        tester.clone()
            .m(mr).ks(3)
        , test_func, arch_flags)
        .loop_n(nr * 2, nr * 3, nr)
        .loop_k(1, k_block * 3, k_block + 1));
  }
  gemm_tests.push_back(GemmTestParams(
      "strided_cm_subtile",
      tester.clone()
          .mr(mr).nr(nr).kr(kr).sr(sr)
          .cm_stride(xnnpack::NextPrime(nr + 1))
      , test_func, arch_flags)
      .loop_k(1, k_block * 3, k_block + 1)
      .loop_n(1, nr)
      .loop_m(1, mr));
  if (is_igemm) {
    gemm_tests.push_back(GemmTestParams(
        "a_offset",
        tester.clone()
            .m(mr).n(nr).ks(3)
            .a_offset(xnnpack::NextPrime(mr * k_block * 3 + 1))
        , test_func, arch_flags)
        .loop_k(1, k_block * 3, k_block + 1));
    gemm_tests.push_back(GemmTestParams(
        "zero",
        tester.clone()
            .m(mr).n(nr).ks(3)
            .a_offset(xnnpack::NextPrime(mr * k_block * 3 + 1))
        , test_func, arch_flags)
        .loop_k(1, k_block * 3, k_block + 1)
        .loop_zi(0, mr - 1));
  }
  gemm_tests.push_back(GemmTestParams(
      "min",
      tester.clone()
          .m(mr).n(nr).k(k_block).min(0.0f)
      , test_func, arch_flags));
  gemm_tests.push_back(GemmTestParams(
      "max",
      tester.clone()
          .m(mr).n(nr).k(k_block).max(0.0f)
      , test_func, arch_flags));
  gemm_tests.push_back(GemmTestParams(
      "strided_cm",
      tester.clone()
          .m(mr).n(nr).k(k_block)
          .cm_stride(xnnpack::NextPrime(nr + 1))
      , test_func, arch_flags));

  return gemm_tests;
}

}  // namespace


INSTANTIATE_TEST_SUITE_P(
    BF16_F32_GEMM_MINMAX_1X4C2__SCALAR, GemmTest,
    testing::ValuesIn(CreateTests1(
        /*k_block=*/4,
        /*adj_k_block=*/4,
        /*mr=*/1, /*nr=*/4, /*kr=*/2, /*sr=*/1,
        /*is_igemm=*/false,
        /*unsigned_inputs=*/false,
        /*planes=*/1,
        [](GemmMicrokernelTester& tester) {
          tester.Test_BF16F32(
              xnn_bf16_f32_gemm_minmax_ukernel_1x4c2__scalar,
              xnn_init_f32_minmax_scalar_params,
              xnn_pack_bf16_f32_gemm_goi_w);
        },
        0)),
    [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
      return info.param.test_name;
    });


#if XNN_ARCH_ARM64
  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_1X8__AARCH64_NEONFMA_LANE_LD64, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/1, /*nr=*/8, /*kr=*/1, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_1x8__aarch64_neonfma_lane_ld64,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_fma)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_4X8__AARCH64_NEONFMA_LANE_LD64, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/4, /*nr=*/8, /*kr=*/1, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_4x8__aarch64_neonfma_lane_ld64,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_fma)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_6X8__AARCH64_NEONFMA_LANE_LD64, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/6, /*nr=*/8, /*kr=*/1, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_6x8__aarch64_neonfma_lane_ld64,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_fma)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_1X16__AARCH64_NEONFMA_LANE_LD64, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/1, /*nr=*/16, /*kr=*/1, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_1x16__aarch64_neonfma_lane_ld64,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_fma)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_4X16__AARCH64_NEONFMA_LANE_LD64, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/4, /*nr=*/16, /*kr=*/1, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_4x16__aarch64_neonfma_lane_ld64,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_fma)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });
#endif  // XNN_ARCH_ARM64


#if XNN_ENABLE_ARM_BF16 && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_1X8C2__NEONBF16_BFDOT_LANE_LD128, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/8,
          /*adj_k_block=*/8,
          /*mr=*/1, /*nr=*/8, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_1x8c2__neonbf16_bfdot_lane_ld128,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_4X8C2__NEONBF16_BFDOT_LANE_LD128, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/8,
          /*adj_k_block=*/8,
          /*mr=*/4, /*nr=*/8, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_4x8c2__neonbf16_bfdot_lane_ld128,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_6X8C2__NEONBF16_BFDOT_LANE_LD128, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/8,
          /*adj_k_block=*/8,
          /*mr=*/6, /*nr=*/8, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_6x8c2__neonbf16_bfdot_lane_ld128,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_1X16C2__NEONBF16_BFDOT_LANE_LD128, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/8,
          /*adj_k_block=*/8,
          /*mr=*/1, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_1x16c2__neonbf16_bfdot_lane_ld128,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_4X16C2__NEONBF16_BFDOT_LANE_LD128, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/8,
          /*adj_k_block=*/8,
          /*mr=*/4, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_4x16c2__neonbf16_bfdot_lane_ld128,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_arm_neon_bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });
#endif  // XNN_ENABLE_ARM_BF16 && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_AVX512BF16 && XNN_ARCH_X86_64 && XNN_ENABLE_ASSEMBLY
  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_1X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/1, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_1x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_2X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/2, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_2x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_3X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/3, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_3x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_4X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/4, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_4x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_5X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/5, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_5x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_6X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/6, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_6x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_7X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/7, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_7x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_8X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/8, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_8x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_9X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/9, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_9x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_10X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/10, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_10x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_11X16C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/11, /*nr=*/16, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_11x16c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_1X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/1, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_1x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_2X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/2, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_2x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_3X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/3, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_3x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_4X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/4, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_4x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_5X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/5, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_5x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_6X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/6, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_6x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_7X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/7, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_7x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_8X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/8, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_8x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_9X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/9, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_9x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_10X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/10, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_10x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_11X32C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/11, /*nr=*/32, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_11x32c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_1X64C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/1, /*nr=*/64, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_1x64c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_2X64C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/2, /*nr=*/64, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_2x64c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_3X64C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/3, /*nr=*/64, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_3x64c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_4X64C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/4, /*nr=*/64, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_4x64c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });

  INSTANTIATE_TEST_SUITE_P(
      BF16_F32_GEMM_MINMAX_5X64C2__ASM_AMD64_AVX512BF16_BROADCAST, GemmTest,
      testing::ValuesIn(CreateTests1(
          /*k_block=*/4,
          /*adj_k_block=*/4,
          /*mr=*/5, /*nr=*/64, /*kr=*/2, /*sr=*/1,
          /*is_igemm=*/false,
          /*unsigned_inputs=*/false,
          /*planes=*/1,
          [](GemmMicrokernelTester& tester) {
            tester.Test_BF16F32(
                xnn_bf16_f32_gemm_minmax_ukernel_5x64c2__asm_amd64_avx512bf16_broadcast,
                xnn_init_f32_minmax_scalar_params,
                xnn_pack_bf16_f32_gemm_goi_w);
          },
          xnn_arch_x86_avx512bf16)),
      [](const testing::TestParamInfo<GemmTest::ParamType>& info) {
        return info.param.test_name;
      });
#endif  // XNN_ENABLE_AVX512BF16 && XNN_ARCH_X86_64 && XNN_ENABLE_ASSEMBLY

// Every case in CreateTests1 uses nc == nr, so the nr_block_start loop inside
// xnn_pack_bf16_f32_gemm_goi_w never iterates more than once and the second
// and later blocks are never packed. With kc and nr both odd the running
// offset lands 2 mod 4, which made the bias store misaligned.
TEST(BF16_F32_GEMM_MINMAX, pack_goi_w_nc_greater_than_nr) {
  const size_t g = 1, nc = 7, kc = 3, nr = 3, kr = 1, sr = 1;
  const size_t n_stride = kc;
  std::vector<xnn_bfloat16> kernel(g * nc * n_stride, xnn_bfloat16(1.0f));
  std::vector<float> bias(g * nc);
  for (size_t i = 0; i < bias.size(); i++) {
    bias[i] = 100.0f + static_cast<float>(i);
  }
  const size_t packed_elements = nc * (kc + 2 * nr) + 4 * nr + 16;
  std::vector<uint8_t> packed(packed_elements * sizeof(xnn_bfloat16), 0);

  xnn_pack_bf16_f32_gemm_goi_w(g, nc, kc, nr, kr, sr, n_stride, kernel.data(),
                               bias.data(), /*scale=*/nullptr, packed.data(),
                               /*extra_bytes=*/0, /*params=*/nullptr);

  // The bias is laid out as floats at the head of each nr block.
  const float* packed_f32 = reinterpret_cast<const float*>(packed.data());
  for (size_t i = 0; i < nr; i++) {
    EXPECT_EQ(packed_f32[i], bias[i]) << "at bias index " << i;
  }

  // Same again with a null bias, which takes the fill path instead of the copy.
  std::fill(packed.begin(), packed.end(), uint8_t(0xAB));
  xnn_pack_bf16_f32_gemm_goi_w(g, nc, kc, nr, kr, sr, n_stride, kernel.data(),
                               /*bias=*/nullptr, /*scale=*/nullptr,
                               packed.data(), /*extra_bytes=*/0,
                               /*params=*/nullptr);
  for (size_t i = 0; i < nr; i++) {
    EXPECT_EQ(packed_f32[i], 0.0f) << "at zero-bias index " << i;
  }
}

}  // namespace
