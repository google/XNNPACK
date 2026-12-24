// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cmath>

#include <gtest/gtest.h>
#include "ynnpack/base/arch.h"
#include "ynnpack/base/simd/x86_vec256.h"

// This must be included last
#include "ynnpack/base/simd/test/generic.h"

namespace ynn {
namespace simd {

class x86_avx : public ::testing::Test {
  void SetUp() override {
    if (!is_arch_supported(arch_flag::avx)) {
      GTEST_SKIP() << "avx not supported on this hardware";
    }
  }
};

TEST_BROADCAST(x86_avx, u8, 32);
TEST_BROADCAST(x86_avx, s8, 32);
TEST_BROADCAST(x86_avx, s16, 16);
TEST_BROADCAST(x86_avx, f16, 16);
TEST_BROADCAST(x86_avx, bf16, 16);
TEST_BROADCAST(x86_avx, f32, 8);
TEST_BROADCAST(x86_avx, s32, 8);
TEST_BROADCAST(x86_avx, f64, 4);

TEST_LOAD_STORE(x86_avx, u8, 32);
TEST_LOAD_STORE(x86_avx, s8, 32);
TEST_LOAD_STORE(x86_avx, s16, 16);
TEST_LOAD_STORE(x86_avx, f16, 16);
TEST_LOAD_STORE(x86_avx, bf16, 16);
TEST_LOAD_STORE(x86_avx, f32, 8);
TEST_LOAD_STORE(x86_avx, s32, 8);
TEST_LOAD_STORE(x86_avx, f64, 4);

TEST_ALIGNED_LOAD_STORE(x86_avx, u8, 32);
TEST_ALIGNED_LOAD_STORE(x86_avx, s8, 32);
TEST_ALIGNED_LOAD_STORE(x86_avx, s16, 16);
TEST_ALIGNED_LOAD_STORE(x86_avx, f16, 16);
TEST_ALIGNED_LOAD_STORE(x86_avx, bf16, 16);
TEST_ALIGNED_LOAD_STORE(x86_avx, f32, 8);
TEST_ALIGNED_LOAD_STORE(x86_avx, s32, 8);
TEST_ALIGNED_LOAD_STORE(x86_avx, f64, 4);

TEST_PARTIAL_LOAD_STORE(x86_avx, u8, 32);
TEST_PARTIAL_LOAD_STORE(x86_avx, s8, 32);
TEST_PARTIAL_LOAD_STORE(x86_avx, s16, 16);
TEST_PARTIAL_LOAD_STORE(x86_avx, f16, 16);
TEST_PARTIAL_LOAD_STORE(x86_avx, bf16, 16);
TEST_PARTIAL_LOAD_STORE(x86_avx, f32, 8);
TEST_PARTIAL_LOAD_STORE(x86_avx, s32, 8);
TEST_PARTIAL_LOAD_STORE(x86_avx, f64, 4);

TEST_ADD(x86_avx, f32, 8);
TEST_ADD(x86_avx, f64, 4);
TEST_SUBTRACT(x86_avx, f32, 8);
TEST_SUBTRACT(x86_avx, f64, 4);
TEST_MULTIPLY(x86_avx, f32, 8);
TEST_MULTIPLY(x86_avx, f64, 4);
TEST_DIVIDE(x86_avx, f32, 8);
TEST_DIVIDE(x86_avx, f64, 4);
TEST_MIN(x86_avx, f32, 8);
TEST_MIN(x86_avx, f64, 4);
TEST_MAX(x86_avx, f32, 8);
TEST_MAX(x86_avx, f64, 4);

TEST_AND(x86_avx, u8, 32);
TEST_AND(x86_avx, s8, 32);
TEST_AND(x86_avx, s16, 16);
TEST_AND(x86_avx, s32, 8);

TEST_OR(x86_avx, u8, 32);
TEST_OR(x86_avx, s8, 32);
TEST_OR(x86_avx, s16, 16);
TEST_OR(x86_avx, s32, 8);

TEST_XOR(x86_avx, u8, 32);
TEST_XOR(x86_avx, s8, 32);
TEST_XOR(x86_avx, s16, 16);
TEST_XOR(x86_avx, s32, 8);

TEST_NOT(x86_avx, u8, 32);
TEST_NOT(x86_avx, s8, 32);
TEST_NOT(x86_avx, s16, 16);
TEST_NOT(x86_avx, s32, 8);

TEST_FLOOR(x86_avx, f32, 8);
TEST_FLOOR(x86_avx, f64, 4);
TEST_CEIL(x86_avx, f32, 8);
TEST_CEIL(x86_avx, f64, 4);
TEST_ROUND(x86_avx, f32, 8);
TEST_ROUND(x86_avx, f64, 4);
TEST_SQRT(x86_avx, f32, 8);
TEST_SQRT(x86_avx, f64, 4);
TEST_ABS(x86_avx, f32, 8);
TEST_ABS(x86_avx, f64, 4);

TEST_COPYSIGN(x86_avx, f32, 8);
TEST_COPYSIGN(x86_avx, f64, 4);

TEST_COMPARISONS(x86_avx, f32, 8);
TEST_COMPARISONS(x86_avx, f64, 4);
TEST_ISNAN(x86_avx, f32, 8);
TEST_ISNAN(x86_avx, f64, 4);
TEST_ISFINITE(x86_avx, f32, 8);
TEST_ISFINITE(x86_avx, f64, 4);

TEST_ANY(x86_avx, s8, 32);
TEST_ANY(x86_avx, s16, 16);
TEST_ANY(x86_avx, s32, 8);

TEST_ALL(x86_avx, s8, 32);
TEST_ALL(x86_avx, s16, 16);
TEST_ALL(x86_avx, s32, 8);

TEST_EXTRACT(x86_avx, s32x8, 4);
TEST_EXTRACT(x86_avx, f32x8, 4);
TEST_EXTRACT(x86_avx, bf16x16, 8);
TEST_EXTRACT(x86_avx, f16x16, 8);
TEST_EXTRACT(x86_avx, s8x32, 16);
TEST_EXTRACT(x86_avx, u8x32, 16);

TEST_CONCAT(x86_avx, s32x4);
TEST_CONCAT(x86_avx, f32x4);
TEST_CONCAT(x86_avx, f64x2);
TEST_CONCAT(x86_avx, bf16x8);
TEST_CONCAT(x86_avx, f16x8);
TEST_CONCAT(x86_avx, s8x16);
TEST_CONCAT(x86_avx, u8x16);

TEST_HORIZONTAL_MIN(x86_avx, f32, 8);
TEST_HORIZONTAL_MIN(x86_avx, f64, 4);
TEST_HORIZONTAL_MAX(x86_avx, f32, 8);
TEST_HORIZONTAL_MAX(x86_avx, f64, 4);

TEST_CAST(x86_avx, f32, bf16x8);
TEST_CAST(x86_avx, f16, f8_e5m2x16);
TEST_CAST(x86_avx, f64, f32x4);
TEST_CAST(x86_avx, f64, f32x8);
TEST_CAST(x86_avx, f32, f64x4);

TEST_UNARY(x86_avx, cbrt, f32, 8, std::cbrt, 1);
TEST_KEEPS_SIGNED_ZERO(x86_avx, cbrt, f32, 8);
TEST_UNARY(x86_avx, exp, f32, 8, std::exp, 1);
TEST_UNARY(x86_avx, exp, f64, 4, std::exp, 1);
TEST_UNARY(x86_avx, expm1, f32, 8, std::expm1, 1);
TEST_UNARY(x86_avx, expm1, f64, 4, std::expm1, 1);
TEST_KEEPS_SIGNED_ZERO(x86_avx, expm1, f32, 8);
TEST_KEEPS_SIGNED_ZERO(x86_avx, expm1, f64, 4);
TEST_EXPM1_ULP_ERROR(x86_avx, f32, 8);
TEST_EXPM1_ULP_ERROR(x86_avx, f64, 4);
TEST_UNARY(x86_avx, log, f32, 8, std::log, 1);
TEST_UNARY(x86_avx, log, f64, 4, std::log, 2);
TEST_UNARY(x86_avx, log1p, f32, 8, std::log1p, 2);
TEST_UNARY(x86_avx, log1p, f64, 4, std::log1p, 3);
TEST_UNARY(x86_avx, erf, f32, 8, std::erf, 2);
TEST_UNARY(x86_avx, erf, f64, 4, std::erf, 3);
TEST_UNARY(x86_avx, tanh, f32, 8, std::tanh, 2);
TEST_UNARY(x86_avx, tanh, f64, 4, std::tanh, 4);
TEST_UNARY(x86_avx, sin, f32, 8, std::sin, 3);
TEST_UNARY(x86_avx, sin, f64, 4, std::sin, 2);
TEST_UNARY(x86_avx, cos, f32, 8, std::cos, 3);
TEST_UNARY(x86_avx, cos, f64, 4, std::cos, 2);

TEST_UNARY(x86_avx, approx_expm1, f32, 8, std::expm1, 2);
TEST_UNARY(x86_avx, approx_expm1, f64, 4, std::expm1, 2);
TEST_UNARY(x86_avx, approx_erf, f32, 8, std::erf, 5);
TEST_UNARY(x86_avx, approx_tanh, f32, 8, std::tanh, 5);

TEST_BINARY(x86_avx, pow, f32, 8, std::pow, 2);
TEST_BINARY(x86_avx, pow, f64, 4, std::pow, 2);

}  // namespace simd
}  // namespace ynn
