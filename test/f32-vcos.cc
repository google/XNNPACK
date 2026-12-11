// clang-format off
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Microkernel: f32-vcos
//   Generator: tools/generate-vunary-test.py


#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/vunary.h"
#include "test/next_prime.h"
#include "test/unary-ops.h"
#include "test/vunary-microkernel-tester.h"

using TestInfo = Cosine;

#define XNN_QUANTIZED(T) xnnpack::quantized<T>
#define XNN_UKERNEL(arch_flags, ukernel, batch_tile, vector_tile, datatype, params_type, init_params)                   \
  TEST(ukernel, batch_eq) { TestBatchEq<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }  \
  TEST(ukernel, batch_div) { TestBatchDiv<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }\
  TEST(ukernel, batch_lt) { TestBatchLT<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }  \
  TEST(ukernel, batch_gt) { TestBatchGT<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }  \
  TEST(ukernel, inplace) { TestInPlace<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }   \
TEST(ukernel, large_inputs_stay_in_range) {                                                                             \
  TEST_REQUIRES_ARCH_FLAGS(arch_flags);                                                                                 \
  const size_t n = 3 * batch_tile * get_batch_scale<datatype>() - 1;                                                    \
  const std::array<float, 8> values = {1.0e5f, -1.0e8f, 1.0e10f, -1.0e10f, 1.0e15f, -1.0e20f, 1.0e30f, -3.4028235e38f}; \
  xnnpack::Buffer<datatype> inputs(n, xnnpack::XnnExtraBytes);                                                          \
  xnnpack::Buffer<datatype> outputs(n);                                                                                 \
  for (size_t i = 0; i < n; i++) {                                                                                      \
    inputs[i] = values[i % values.size()];                                                                              \
  }                                                                                                                     \
  ukernel(n * sizeof(datatype), inputs.data(), outputs.data(), nullptr);                                                \
  for (size_t i = 0; i < n; i++) {                                                                                      \
    EXPECT_LE(std::abs(outputs[i]), 1.0f + 4 * std::numeric_limits<float>::epsilon())                                   \
        << "at " << i << ", x = " << inputs[i];                                                                         \
  }                                                                                                                     \
}                                                                                                                       \
TEST(ukernel, special_values) {                                                                                         \
  TEST_REQUIRES_ARCH_FLAGS(arch_flags);                                                                                 \
  VUnaryMicrokernelTester().Test<TestInfo, datatype, datatype>(ukernel, init_params,                                    \
    /*inputs=*/{0.0f, -3.14159265e+00,  3.14159265e+00},                                                                \
    /*outputs=*/{1.0f, -1.0f, -1.0f},                                                                                   \
    /*tolerance_ulp=*/1);                                                                                               \
}
#include "src/f32-vcos/f32-vcos.inc"
#undef XNN_UKERNEL
#undef XNN_QUANTIZED
