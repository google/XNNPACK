// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cmath>
#include <cstdint>

#include <gtest/gtest.h>
#include "ynnpack/base/arch.h"
#include "ynnpack/base/simd/arm_vec128.h"

// This must be included last
#include "ynnpack/base/simd/test/generic.h"

namespace ynn {
namespace simd {

class arm_neonfma : public ::testing::Test {
  void SetUp() override {
    if (!is_arch_supported(arch_flag::neonfma)) {
      GTEST_SKIP() << "neonfma not supported on this hardware";
    }
  }
};

TEST_FMA(arm_neonfma, f32, 4);

TEST_FLOOR(arm_neonfma, f32, 4);
TEST_CEIL(arm_neonfma, f32, 4);
TEST_ROUND(arm_neonfma, f32, 4);
TEST_SQRT(arm_neonfma, f32, 4);

TEST_UNARY(arm_neonfma, cbrt, f32, 4, std::cbrt, 1);
TEST_KEEPS_SIGNED_ZERO(arm_neonfma, cbrt, f32, 4);
TEST_UNARY(arm_neonfma, exp, bf16, 8, std::exp, 1);
TEST_UNARY(arm_neonfma, exp, f32, 4, std::exp, 1);
TEST_UNARY(arm_neonfma, expm1, bf16, 8, std::expm1, 2);
TEST_UNARY(arm_neonfma, expm1, f32, 4, std::expm1, 1);
TEST_KEEPS_SIGNED_ZERO(arm_neonfma, expm1, f32, 4);
TEST_EXPM1_ULP_ERROR(arm_neonfma, f32, 4);
TEST_UNARY(arm_neonfma, log, bf16, 8, std::log, 1);
TEST_UNARY(arm_neonfma, log, f32, 4, std::log, 1);
TEST_UNARY(arm_neonfma, log1p, bf16, 8, std::log1p, 1);
TEST_UNARY(arm_neonfma, log1p, f32, 4, std::log1p, 2);
TEST_UNARY(arm_neonfma, erf, bf16, 8, std::erf, 1);
TEST_UNARY(arm_neonfma, erf, f32, 4, std::erf, 2);
TEST_UNARY(arm_neonfma, tanh, bf16, 8, std::tanh, 1);
TEST_UNARY(arm_neonfma, tanh, f32, 4, std::tanh, 2);
TEST_UNARY(arm_neonfma, sin, f32, 4, std::sin, 2);
TEST_UNARY(arm_neonfma, cos, f32, 4, std::cos, 2);

TEST_UNARY(arm_neonfma, approx_expm1, f32, 4, std::expm1, 2);
TEST_UNARY(arm_neonfma, approx_erf, f32, 4, std::erf, 5);
TEST_UNARY(arm_neonfma, approx_tanh, f32, 4, std::tanh, 5);

TEST_BINARY(arm_neonfma, pow, f32, 4, std::pow, 2);

}  // namespace simd
}  // namespace ynn
