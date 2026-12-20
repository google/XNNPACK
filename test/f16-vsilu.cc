// clang-format off
// Copyright 2019 Google LLC
// Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Microkernel: f16-vsilu
//   Generator: tools/generate-vunary-test.py


#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/vunary.h"
#include "test/next_prime.h"
#include "test/unary-ops.h"
#include "test/vunary-microkernel-tester.h"

using TestInfo = SiLU;

#define XNN_QUANTIZED(T) xnnpack::quantized<T>
#define XNN_UKERNEL(arch_flags, ukernel, batch_tile, vector_tile, datatype, params_type, init_params)                   \
  TEST(ukernel, batch_eq) { TestBatchEq<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }  \
  TEST(ukernel, batch_div) { TestBatchDiv<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }\
  TEST(ukernel, batch_lt) { TestBatchLT<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }  \
  TEST(ukernel, batch_gt) { TestBatchGT<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }  \
  TEST(ukernel, inplace) { TestInPlace<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }   \
TEST(ukernel, special_values) {                                                                                         \
  TEST_REQUIRES_ARCH_FLAGS(arch_flags);                                                                                 \
  VUnaryMicrokernelTester().Test<TestInfo, datatype, datatype>(ukernel, init_params,                                    \
    /*inputs=*/{0.0f, -0.0f, 100.0f, -100.0f, INFINITY, -INFINITY, NAN},                                                \
    /*outputs=*/{0.0f, -0.0f, 100.0f, -0.0f, INFINITY, NAN, NAN},                                                       \
    /*tolerance_ulp=*/0);                                                                                               \
}
#include "src/f16-vsilu/f16-vsilu.inc"
#undef XNN_UKERNEL
#undef XNN_QUANTIZED

#if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/vbinary.h"

TEST(F16_VSILU, nr1fma_matches_sigmoid_times_input) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
  constexpr size_t count = 1 << 16;
  constexpr size_t bytes = count * sizeof(xnn_float16);
  xnnpack::Buffer<xnn_float16> input(count, xnnpack::XnnExtraBytes);
  xnnpack::Buffer<xnn_float16> sigmoid(count, xnnpack::XnnExtraBytes);
  xnnpack::Buffer<xnn_float16> expected(count), actual(count);
  for (size_t i = 0; i < count; ++i) {
    input[i] = xnn_float16_from_bits(static_cast<uint16_t>(i));
  }
  xnn_f16_vsigmoid_ukernel__neonfp16arith_rr2_p2_nr1fma_u32(
      bytes, input.data(), sigmoid.data(), nullptr);
  xnn_f16_vmul_ukernel__neonfp16arith_u16(
      bytes, input.data(), sigmoid.data(), expected.data(), nullptr);
  for (auto silu : {xnn_f16_vsilu_ukernel__neonfp16arith_rr2_p2_nr1fma_u8,
                    xnn_f16_vsilu_ukernel__neonfp16arith_rr2_p2_nr1fma_u16,
                    xnn_f16_vsilu_ukernel__neonfp16arith_rr2_p2_nr1fma_u32}) {
    silu(bytes, input.data(), actual.data(), nullptr);
    for (size_t i = 0; i < count; ++i) {
      if (std::isnan(xnn_float16_to_float(expected[i]))) {
        ASSERT_TRUE(std::isnan(xnn_float16_to_float(actual[i]))) << i;
      } else {
        ASSERT_EQ(xnn_float16_to_bits(actual[i]), xnn_float16_to_bits(expected[i]))
            << i;
      }
    }
  }
}
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
