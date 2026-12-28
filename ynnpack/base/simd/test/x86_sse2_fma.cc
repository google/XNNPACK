// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cmath>

#include <gtest/gtest.h>
#include "ynnpack/base/simd/x86_vec128.h"

// This must be included last
#include "ynnpack/base/simd/test/generic.h"

namespace ynn {
namespace simd {

// We assume we can always use sse2.
class x86_sse2_fma : public ::testing::Test {};

TEST_FMA(x86_sse2_fma, f32, 4);

TEST_UNARY(x86_sse2_fma, cbrt, f32, 4, std::cbrt, 1);
TEST_KEEPS_SIGNED_ZERO(x86_sse2_fma, cbrt, f32, 4);
TEST_UNARY(x86_sse2_fma, exp, f32, 4, std::exp, 1);
TEST_UNARY(x86_sse2_fma, expm1, f32, 4, std::expm1, 1);
TEST_KEEPS_SIGNED_ZERO(x86_sse2_fma, expm1, f32, 4);
TEST_EXPM1_ULP_ERROR(x86_sse2_fma, f32, 4);
TEST_UNARY(x86_sse2_fma, log, f32, 4, std::log, 1);
TEST_UNARY(x86_sse2_fma, log1p, f32, 4, std::log1p, 2);
TEST_UNARY(x86_sse2_fma, erf, f32, 4, std::erf, 2);
TEST_UNARY(x86_sse2_fma, tanh, f32, 4, std::tanh, 2);
TEST_UNARY(x86_sse2_fma, sin, f32, 4, std::sin, 2);
TEST_UNARY(x86_sse2_fma, cos, f32, 4, std::cos, 2);

TEST_UNARY(x86_sse2_fma, approx_expm1, f32, 4, std::expm1, 2);
TEST_UNARY(x86_sse2_fma, approx_erf, f32, 4, std::erf, 5);
TEST_UNARY(x86_sse2_fma, approx_tanh, f32, 4, std::tanh, 5);

}  // namespace simd
}  // namespace ynn
