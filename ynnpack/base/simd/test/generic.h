// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_YNNPACK_BASE_SIMD_TEST_GENERIC_H_
#define XNNPACK_YNNPACK_BASE_SIMD_TEST_GENERIC_H_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <type_traits>
#include <utility>

#ifdef YNN_ARCH_X86
#include <xmmintrin.h>
#endif  // YNN_ARCH_X86

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/bfloat16.h"
#include "ynnpack/base/fp8.h"
#include "ynnpack/base/half.h"
#include "ynnpack/base/simd/vec.h"
#include "ynnpack/base/span.h"
#include "ynnpack/base/test/fuzz_test.h"
#include "ynnpack/base/test/random.h"
#include "ynnpack/base/type.h"

namespace ynn {

namespace simd {

using testing::Each;
using testing::ElementsAreArray;

template <typename T>
span<T> as_span(T* array, size_t size) {
  return span<T>(array, array + size);
}
template <typename T>
span<T> as_span(T* begin, T* end) {
  return span<T>(begin, end);
}

using u8 = uint8_t;
using s8 = int8_t;
using u16 = uint16_t;
using s16 = int16_t;
using f8_e4m3 = fp8_e4m3;
using f8_e5m2 = fp8_e5m2;
using f16 = half;
using bf16 = bfloat16;
using f32 = float;
using u32 = uint32_t;
using s32 = int32_t;
using u64 = uint64_t;
using s64 = int64_t;
using f64 = double;

template <typename scalar, size_t N>
void test_broadcast() {
  for (scalar value : {1, 2, 3}) {
    scalar dst[N];
    store(dst, broadcast<N>(value));
    EXPECT_THAT(dst, Each(value));
  }
}

#define TEST_BROADCAST(test_class, type, N) \
  TEST_F(test_class, broadcast_##type##x##N) { test_broadcast<type, N>(); }

template <typename scalar, size_t N>
void test_load_store() {
  scalar src_aligned[N * 2];
  scalar dst_aligned[N * 2];
  for (size_t i = 0; i < N * 2; ++i) {
    src_aligned[i] = static_cast<scalar>(i);
  }
  for (size_t align = 0; align < N; ++align) {
    // Use a different alignment for src and dst.
    const scalar* src = &src_aligned[align];
    scalar* dst = &dst_aligned[N - align];
    auto v = load(src, std::integral_constant<size_t, N>{});

    store(dst, v);
    EXPECT_THAT(as_span(dst, N), ElementsAreArray(src, N));
  }
}

#define TEST_LOAD_STORE(test_class, type, N) \
  TEST_F(test_class, load_store_##type##x##N) { test_load_store<type, N>(); }

template <typename scalar, size_t N>
void test_aligned_load_store() {
  using vector = vec<scalar, N>;

  alignas(vector) scalar src[N];
  for (size_t i = 0; i < N; ++i) {
    src[i] = static_cast<scalar>(i);
  }
  vector v = load_aligned(src, vector::N);

  alignas(vector) scalar dst[N];
  store_aligned(dst, v);
  EXPECT_THAT(dst, ElementsAreArray(src, N));
}

#define TEST_ALIGNED_LOAD_STORE(test_class, type, N)    \
  TEST_F(test_class, aligned_load_store_##type##x##N) { \
    test_aligned_load_store<type, N>();                 \
  }

template <typename scalar, size_t N>
void test_partial_load() {
  using vector = vec<scalar, N>;

  scalar init[N];
  alignas(vector) scalar src_aligned[N * 2];
  for (size_t i = 0; i < N; ++i) {
    init[i] = static_cast<scalar>(N - 1 - i);
  }
  for (size_t i = 0; i < N * 2; ++i) {
    src_aligned[i] = static_cast<scalar>(i);
  }
  for (int align : {0, static_cast<int>(N) - 1}) {
    for (size_t n = 1; n < N; ++n) {
      scalar* src = &src_aligned[N + align - n];
      vector v = load(src, n, load(init, vector::N));

      scalar dst[N];
      store(dst, v);
      EXPECT_THAT(as_span(dst, n), ElementsAreArray(src, n));
      EXPECT_THAT(as_span(dst + n, dst + N),
                  ElementsAreArray(init + n, init + N));
    }
  }
}

template <typename scalar, size_t N>
void test_partial_load_zero() {
  using vector = vec<scalar, N>;

  alignas(vector) scalar src_aligned[N * 2];
  for (size_t i = 0; i < N * 2; ++i) {
    src_aligned[i] = static_cast<scalar>(i);
  }
  for (int align : {0, static_cast<int>(N) - 1}) {
    for (size_t n = 1; n < N; ++n) {
      scalar* src = &src_aligned[N + align - n];
      vector v = load(src, n, zeros<N>{});

      scalar dst[N];
      store(dst, v);
      EXPECT_THAT(as_span(dst, n), ElementsAreArray(src, n));
      EXPECT_THAT(as_span(dst + n, dst + N),
                  ElementsAreArray(dst + n, dst + N));
    }
  }
}

template <typename scalar, size_t N>
void test_partial_load_undef() {
  using vector = vec<scalar, N>;

  alignas(vector) scalar src_aligned[N * 2];
  for (size_t i = 0; i < N * 2; ++i) {
    src_aligned[i] = static_cast<scalar>(i);
  }
  for (int align : {0, static_cast<int>(N) - 1}) {
    for (size_t n = 1; n < N; ++n) {
      scalar* src = &src_aligned[N + align - n];
      vector v = load(src, n, undef<N>{});

      scalar dst[N];
      store(dst, v);
      EXPECT_THAT(as_span(dst, n), ElementsAreArray(src, n));
    }
  }
}

template <typename scalar, size_t N>
void test_partial_store() {
  using vector = vec<scalar, N>;

  scalar src[N];
  for (size_t i = 0; i < N; ++i) {
    src[i] = static_cast<scalar>(i);
  }
  alignas(vector) scalar dst_aligned[N * 2];
  for (int align : {0, static_cast<int>(N) - 1}) {
    scalar* dst = &dst_aligned[align];
    for (size_t i = 0; i < N; ++i) {
      dst[i] = static_cast<scalar>(i + 5);
    }
    vector v = load(src, vector::N);
    for (size_t n = 1; n < N; ++n) {
      store(dst, v, n);
      EXPECT_THAT(as_span(dst, n), ElementsAreArray(src, n));
      for (size_t i = n; i < N; ++i) {
        ASSERT_EQ(dst[i], static_cast<scalar>(i + 5));
      }
    }
  }
}

#define TEST_PARTIAL_LOAD_STORE(test_class, type, N)    \
  TEST_F(test_class, partial_load_##type##x##N) {       \
    test_partial_load<type, N>();                       \
  }                                                     \
  TEST_F(test_class, partial_load_zero_##type##x##N) {  \
    test_partial_load_zero<type, N>();                  \
  }                                                     \
  TEST_F(test_class, partial_load_undef_##type##x##N) { \
    test_partial_load_undef<type, N>();                 \
  }                                                     \
  TEST_F(test_class, partial_store_##type##x##N) {      \
    test_partial_store<type, N>();                      \
  }

template <typename scalar, size_t N, typename Op>
void test_op() {
  using vector = vec<scalar, N>;

  ReplicableRandomDevice rng;
  Op op;

  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    scalar b[vector::N];
    fill_uniform_random_bits(a, vector::N, rng);
    fill_uniform_random_bits(b, vector::N, rng);
#if defined(YNN_ARCH_ARM32) || defined(YNN_ARCH_HEXAGON)
    replace_denormals(a, vector::N);
    replace_denormals(b, vector::N);
#endif  // defined(YNN_ARCH_ARM32) || defined(YNN_ARCH_HEXAGON)

    scalar result[vector::N];

    store(result, op(load(a, vector::N), load(b, vector::N)));
    for (size_t i = 0; i < vector::N; ++i) {
      scalar expected = op(a[i], b[i]);
#if defined(YNN_ARCH_ARM32) || defined(YNN_ARCH_HEXAGON)
      if (std::abs(static_cast<double>(expected)) <
          type_info<scalar>::smallest_normal()) {
        // ARM32 flushes denormals to 0(?).
        continue;
      }
#endif  // defined(YNN_ARCH_ARM32) || defined(YNN_ARCH_HEXAGON)
      if (ynn::isnan(expected)) {
        ASSERT_TRUE(ynn::isnan(result[i])) << a[i] << " " << b[i];
      } else {
        ASSERT_EQ(result[i], expected) << a[i] << " " << b[i];
      }
    }
  }
}

template <typename scalar, size_t N>
void test_floor() {
  using vector = vec<scalar, N>;

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    fill_uniform_random_bits(a, vector::N, rng);
#ifdef YNN_ARCH_ARM32
    replace_denormals(a, vector::N);
#endif  // YNN_ARCH_ARM32

    scalar result[vector::N];
    store(result, floor(load(a, vector::N)));

    for (size_t i = 0; i < vector::N; ++i) {
      scalar expected = std::floor(a[i]);
      if (ynn::isnan(expected)) {
        ASSERT_TRUE(ynn::isnan(result[i]));
      } else {
        ASSERT_EQ(result[i], expected);
      }
    }
  }
}

#define TEST_FLOOR(test_class, type, N) \
  TEST_F(test_class, floor_##type##x##N) { test_floor<type, N>(); }

template <typename scalar, size_t N>
void test_round() {
  using vector = vec<scalar, N>;

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    fill_uniform_random_bits(a, vector::N, rng);
#ifdef YNN_ARCH_ARM32
    replace_denormals(a, vector::N);
#endif  // YNN_ARCH_ARM32

    scalar result[vector::N];
    store(result, round(load(a, vector::N)));

    for (size_t i = 0; i < vector::N; ++i) {
      scalar expected = std::nearbyint(a[i]);
      if (ynn::isnan(expected)) {
        ASSERT_TRUE(ynn::isnan(result[i]));
      } else {
        ASSERT_EQ(result[i], expected);
      }
    }
  }
}

#define TEST_ROUND(test_class, type, N) \
  TEST_F(test_class, round_##type##x##N) { test_round<type, N>(); }

template <typename scalar, size_t N>
void test_ceil() {
  using vector = vec<scalar, N>;

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    fill_uniform_random_bits(a, vector::N, rng);
#ifdef YNN_ARCH_ARM32
    replace_denormals(a, vector::N);
#endif  // YNN_ARCH_ARM32

    scalar result[vector::N];
    store(result, ceil(load(a, vector::N)));

    for (size_t i = 0; i < vector::N; ++i) {
      scalar expected = std::ceil(a[i]);
      if (ynn::isnan(expected)) {
        ASSERT_TRUE(ynn::isnan(result[i]));
      } else {
        ASSERT_EQ(result[i], expected);
      }
    }
  }
}

#define TEST_CEIL(test_class, type, N) \
  TEST_F(test_class, ceil_##type##x##N) { test_ceil<type, N>(); }

template <typename scalar, size_t N>
void test_abs() {
  using vector = vec<scalar, N>;
  using result_vector = decltype(abs(std::declval<vector>()));
  using result_scalar = typename result_vector::value_type;

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    fill_uniform_random_bits(a, vector::N, rng);
#ifdef YNN_ARCH_ARM32
    replace_denormals(a, vector::N);
#endif  // YNN_ARCH_ARM32

    typename result_vector::value_type result[vector::N];
    store(result, abs(load(a, vector::N)));

    for (size_t i = 0; i < vector::N; ++i) {
      if (ynn::isnan(a[i])) {
        ASSERT_TRUE(ynn::isnan(result[i]));
      } else {
        ASSERT_EQ(result[i], static_cast<result_scalar>(std::abs(a[i])));
      }
    }
  }
}

#define TEST_ABS(test_class, type, N) \
  TEST_F(test_class, abs_##type##x##N) { test_abs<type, N>(); }

namespace internal {

static float tol_relative(float y_ref, float rel_tol) {
  // Note that `y_ref * rel_tol`, i.e. the expected absolute difference,
  // may round differently than `y_ref * (1 + rel_tol) - y_ref`, i.e. the
  // effective absolute difference computed in `float`s. We therefore use
  // the latter form since it is the true difference between two `float`s
  // within the given relative tolerance.
  if (!ynn::isfinite(y_ref)) {
    // If the reference value is infinity, the computation below will produce
    // NaN. We probably want to compute the tolerance as if the value is the
    // largest value, not infinity.
    y_ref = std::nexttoward(y_ref, 0.0f);
  }
  return std::abs(y_ref * (1.0f + rel_tol)) - std::abs(y_ref);
}

}  // namespace internal

template <typename scalar, size_t N>
void test_sqrt() {
  using vector = vec<scalar, N>;

  std::pair<scalar, scalar> special_values[] = {
      {static_cast<scalar>(0.0), 0.0},
      {static_cast<scalar>(-0.0), 0.0},
      {type_info<scalar>::infinity(), type_info<scalar>::infinity()},
      {static_cast<scalar>(-1.0), type_info<scalar>::nan()},
      {-type_info<scalar>::infinity(), type_info<scalar>::nan()},
      {-type_info<scalar>::max(), type_info<scalar>::nan()},
      {type_info<scalar>::nan(), type_info<scalar>::nan()},
  };

  for (const auto& [input, expected] : special_values) {
    scalar a[vector::N];
    std::fill_n(a, vector::N, input);

    scalar result[vector::N];
    store(result, sqrt(load(a, vector::N)));
    if (ynn::isnan(expected)) {
      ASSERT_TRUE(ynn::isnan(result[0])) << input;
    } else {
      ASSERT_EQ(result[0], expected) << input;
    }
  }

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    if constexpr (std::is_same_v<scalar, float>) {
      // The reciprocal square root estimate instructions (e.g. `vrsqrteq_f32`
      // for Arm or `_m*_rsqrt_ps` for Intel) seem to fail for values larger
      // than the inverse of the minimum normalized number when denormals are
      // switched off, so limit the range to that of normally inversible
      // numbers.
      fill_random(a, vector::N, rng, type_info<float>::epsilon(),
                  type_info<float>::max() / 4);
    } else {
      fill_random(a, vector::N, rng);
    }
    scalar result[vector::N];
    store(result, sqrt(load(a, vector::N)));

    for (size_t i = 0; i < vector::N; ++i) {
      scalar expected = std::sqrt(a[i]);
      if (ynn::isnan(expected)) {
        ASSERT_TRUE(ynn::isnan(result[i]));
      } else {
        if constexpr (std::is_same_v<scalar, float>) {
          ASSERT_NEAR(result[i], expected,
                      internal::tol_relative(
                          expected, 2.0f * type_info<float>::epsilon()))
              << a[i];
        } else {
          ASSERT_EQ(result[i], expected);
        }
      }
    }
  }
}

#define TEST_SQRT(test_class, type, N) \
  TEST_F(test_class, sqrt_##type##x##N) { test_sqrt<type, N>(); }

template <typename scalar, size_t N>
void test_floor_log2() {
  using vector = vec<scalar, N>;

  std::pair<scalar, scalar> special_values[] = {
      {static_cast<scalar>(0.0), -type_info<scalar>::infinity()},
      {static_cast<scalar>(-0.0), -type_info<scalar>::infinity()},
      {type_info<scalar>::infinity(), type_info<scalar>::infinity()},
      {static_cast<scalar>(-1.0), type_info<scalar>::nan()},
      {-type_info<scalar>::infinity(), type_info<scalar>::nan()},
      {-type_info<scalar>::max(), type_info<scalar>::nan()},
      {type_info<scalar>::nan(), type_info<scalar>::nan()},
  };

  for (const auto& [input, expected] : special_values) {
    scalar a[vector::N];
    std::fill_n(a, vector::N, input);

    scalar result[vector::N];
    store(result, floor_log2(load(a, vector::N)));
    if (ynn::isnan(expected)) {
      ASSERT_TRUE(ynn::isnan(result[0])) << input;
    } else {
      ASSERT_EQ(result[0], expected) << input;
    }
  }

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    fill_random(a, vector::N, rng, type_info<scalar>::smallest_normal(),
                1000.0);

    scalar result[vector::N];
    store(result, floor_log2(load(a, vector::N)));

    for (size_t i = 0; i < vector::N; ++i) {
      int exp;
      std::frexp(static_cast<double>(a[i]), &exp);
      scalar expected = static_cast<scalar>(exp - 1);
      ASSERT_EQ(result[i], expected);
    }
  }
}

#define TEST_FLOOR_LOG2(test_class, type, N) \
  TEST_F(test_class, floor_log2_##type##x##N) { test_floor_log2<type, N>(); }

template <typename scalar, size_t N>
void test_exp2_round() {
  using vector = vec<scalar, N>;

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    auto abs_max = std::log2(type_info<scalar>::max()) - 2;
    fill_random(a, vector::N, rng, -abs_max, abs_max);

    scalar result[vector::N];
    store(result, exp2_round(load(a, vector::N)));

    for (size_t i = 0; i < vector::N; ++i) {
      // Allow any integer k such that |k - a| <= 0.5.
      // This accommodates different tie-breaking behaviors.
      auto k = std::log2(result[i]);
      ASSERT_NEAR(k, a[i], 0.5001) << a[i];
      ASSERT_EQ(k, std::nearbyint(k)) << a[i];
    }
  }
}

#define TEST_EXP2_ROUND(test_class, type, N) \
  TEST_F(test_class, exp2_round_##type##x##N) { test_exp2_round<type, N>(); }

template <typename scalar, size_t N>
void test_comparisons() {
  using vector = vec<scalar, N>;
  scalar a[vector::N];
  scalar b[vector::N];
  for (size_t i = 0; i < vector::N; ++i) {
    a[i] = static_cast<scalar>(i);
    b[i] = static_cast<scalar>(vector::N / 2);
  }
  auto mask_eq = load(a, vector::N) == load(b, vector::N);
  auto mask_gt = load(a, vector::N) > load(b, vector::N);

  scalar res_eq[vector::N];
  scalar res_gt[vector::N];
  store(res_eq, select(mask_eq, broadcast<vector::N>(static_cast<scalar>(1)),
                       broadcast<vector::N>(static_cast<scalar>(0))));
  store(res_gt, select(mask_gt, broadcast<vector::N>(static_cast<scalar>(1)),
                       broadcast<vector::N>(static_cast<scalar>(0))));

  for (size_t i = 0; i < vector::N; ++i) {
    ASSERT_EQ(res_eq[i], a[i] == b[i] ? 1 : 0) << "at index " << i;
    ASSERT_EQ(res_gt[i], a[i] > b[i] ? 1 : 0) << "at index " << i;
  }
}

#define TEST_COMPARISONS(test_class, type, N) \
  TEST_F(test_class, comparisons_##type##x##N) { test_comparisons<type, N>(); }

template <typename scalar, size_t N>
void test_isnan() {
  using vector = vec<scalar, N>;
  scalar a[vector::N];
  for (size_t i = 0; i < vector::N; ++i) {
    a[i] = i % 2 == 0 ? type_info<scalar>::nan() : static_cast<scalar>(i);
  }
  auto mask = isnan(load(a, vector::N));
  scalar result[vector::N];
  store(result, select(mask, broadcast<vector::N>(static_cast<scalar>(1)),
                       broadcast<vector::N>(static_cast<scalar>(0))));
  for (size_t i = 0; i < vector::N; ++i) {
    ASSERT_EQ(result[i], i % 2 == 0 ? 1 : 0) << "at index " << i;
  }
}

#define TEST_ISNAN(test_class, type, N) \
  TEST_F(test_class, isnan_##type##x##N) { test_isnan<type, N>(); }

template <typename scalar, size_t N>
void test_isfinite() {
  using vector = vec<scalar, N>;
  scalar a[vector::N];
  for (size_t i = 0; i < vector::N; ++i) {
    if (i % 3 == 0) {
      a[i] = type_info<scalar>::nan();
    } else if (i % 3 == 1) {
      a[i] = type_info<scalar>::infinity();
    } else {
      a[i] = static_cast<scalar>(i);
    }
  }
  auto mask = isfinite(load(a, vector::N));
  scalar result[vector::N];
  store(result, select(mask, broadcast<vector::N>(static_cast<scalar>(1)),
                       broadcast<vector::N>(static_cast<scalar>(0))));
  for (size_t i = 0; i < vector::N; ++i) {
    ASSERT_EQ(result[i], i % 3 == 2 ? 1 : 0) << "at index " << i;
  }
}

#define TEST_ISFINITE(test_class, type, N) \
  TEST_F(test_class, isfinite_##type##x##N) { test_isfinite<type, N>(); }

struct min_op {
  template <typename T>
  T operator()(T a, T b) {
    using ynn::min;
    return min(a, b);
  }
};

struct max_op {
  template <typename T>
  T operator()(T a, T b) {
    using ynn::max;
    return max(a, b);
  }
};

struct copysign_op {
  template <typename T>
  T operator()(T a, T b) {
    using std::copysign;
    return copysign(a, b);
  }
};

struct add_op {
  template <typename T>
  T operator()(T a, T b) {
    return a + b;
  }
  half operator()(half a, half b) {
    return static_cast<half>(static_cast<float>(a) + static_cast<float>(b));
  }
  int32_t operator()(int32_t a, int32_t b) {
    // For integers, don't hit signed integer overflow.
    return static_cast<int64_t>(a) + static_cast<int64_t>(b);
  }
};

struct sub_op {
  template <typename T>
  T operator()(T a, T b) {
    return a - b;
  }
  half operator()(half a, half b) {
    return static_cast<half>(static_cast<float>(a) - static_cast<float>(b));
  }
  int32_t operator()(int32_t a, int32_t b) {
    // For integers, don't hit signed integer overflow.
    return static_cast<int64_t>(a) - static_cast<int64_t>(b);
  }
};

struct multiply_op {
  template <typename T>
  T operator()(T a, T b) {
    return a * b;
  }
  half operator()(half a, half b) {
    return static_cast<half>(static_cast<float>(a) * static_cast<float>(b));
  }
  uint16_t operator()(uint16_t a, uint16_t b) {
    // For integers, don't hit signed integer overflow.
    return static_cast<int64_t>(a) * static_cast<int64_t>(b);
  }
  int32_t operator()(int32_t a, int32_t b) {
    // For integers, don't hit signed integer overflow.
    return static_cast<int64_t>(a) * static_cast<int64_t>(b);
  }
};

struct divide_op {
  template <typename T>
  T operator()(T a, T b) {
    return a / b;
  }
  half operator()(half a, half b) {
    return static_cast<half>(static_cast<float>(a) / static_cast<float>(b));
  }
};

#define TEST_ADD(test_class, type, N) \
  TEST_F(test_class, add_##type##x##N) { test_op<type, N, add_op>(); }
#define TEST_SUBTRACT(test_class, type, N) \
  TEST_F(test_class, subtract_##type##x##N) { test_op<type, N, sub_op>(); }
#define TEST_MULTIPLY(test_class, type, N) \
  TEST_F(test_class, multiply_##type##x##N) { test_op<type, N, multiply_op>(); }
#define TEST_DIVIDE(test_class, type, N) \
  TEST_F(test_class, divide_##type##x##N) { test_op<type, N, divide_op>(); }
#define TEST_COPYSIGN(test_class, type, N) \
  TEST_F(test_class, copysign_##type##x##N) { test_op<type, N, copysign_op>(); }
#define TEST_MIN(test_class, type, N) \
  TEST_F(test_class, min_##type##x##N) { test_op<type, N, min_op>(); }
#define TEST_MAX(test_class, type, N) \
  TEST_F(test_class, max_##type##x##N) { test_op<type, N, max_op>(); }

struct bitwise_and_op {
  template <typename T>
  T operator()(T a, T b) {
    return static_cast<T>(a & b);
  }
};

struct bitwise_or_op {
  template <typename T>
  T operator()(T a, T b) {
    return static_cast<T>(a | b);
  }
};

struct bitwise_xor_op {
  template <typename T>
  T operator()(T a, T b) {
    return static_cast<T>(a ^ b);
  }
};

struct bitwise_not_op {
  template <typename T>
  T operator()(T a) {
    return static_cast<T>(~a);
  }
};

struct shift_left_op {
  template <typename T>
  T operator()(T a, int b) {
    return a << b;
  }
};

template <typename scalar, size_t N, typename Op>
void test_bitwise_op() {
  using vector = vec<scalar, N>;
  ReplicableRandomDevice rng;
  Op op;

  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    scalar b[vector::N];
    fill_random(a, vector::N, rng);
    fill_random(b, vector::N, rng);
    scalar result[vector::N];
    store(result, op(load(a, vector::N), load(b, vector::N)));
    for (size_t i = 0; i < vector::N; ++i) {
      scalar expected = op(a[i], b[i]);
      ASSERT_EQ(result[i], expected);
    }
  }
}

#define TEST_AND(test_class, type, N)           \
  TEST_F(test_class, and_##type##x##N) {        \
    test_bitwise_op<type, N, bitwise_and_op>(); \
  }
#define TEST_OR(test_class, type, N)           \
  TEST_F(test_class, or_##type##x##N) {        \
    test_bitwise_op<type, N, bitwise_or_op>(); \
  }
#define TEST_XOR(test_class, type, N)           \
  TEST_F(test_class, xor_##type##x##N) {        \
    test_bitwise_op<type, N, bitwise_xor_op>(); \
  }

template <typename scalar, size_t N>
void test_not() {
  using vector = vec<scalar, N>;
  ReplicableRandomDevice rng;
  bitwise_not_op op;

  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    fill_random(a, vector::N, rng);
    scalar result[vector::N];
    store(result, ~load(a, vector::N));
    for (size_t i = 0; i < vector::N; ++i) {
      scalar expected = op(a[i]);
      ASSERT_EQ(result[i], expected);
    }
  }
}

#define TEST_NOT(test_class, type, N) \
  TEST_F(test_class, not_##type##x##N) { test_not<type, N>(); }

template <typename scalar, size_t N>
void test_shift_left() {
  using vector = vec<scalar, N>;

  ReplicableRandomDevice rng;
  shift_left_op op;

  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    fill_random(a, vector::N, rng);
    int shift = rng() % (sizeof(scalar) * 8 - 1);

    scalar result[vector::N];

    store(result, load(a, vector::N) << shift);
    for (size_t i = 0; i < vector::N; ++i) {
      scalar expected = op(a[i], shift);
      ASSERT_EQ(result[i], expected);
    }
  }
}

#define TEST_SHIFT_LEFT(test_class, type, N) \
  TEST_F(test_class, shift_left_##type##x##N) { test_shift_left<type, N>(); }

template <size_t Lanes, typename From, size_t... Is>
void test_extract_impl(std::index_sequence<Is...>, From from_v,
                       typename From::value_type* src) {
  (([&]() {
    constexpr size_t i = Is;
    auto to_v = extract<i>(from_v, std::integral_constant<size_t, Lanes>());
    typename From::value_type dst[Lanes];
    store(dst, to_v);
    EXPECT_THAT(dst, ElementsAreArray(src + i * Lanes, Lanes));
  }()), ...);
}

template <typename From, size_t Lanes>
void test_extract() {
  ASSERT_EQ(From::N % Lanes, 0);
  using FromScalar = typename From::value_type;

  FromScalar src[From::N];
  for (size_t i = 0; i < From::N; ++i) {
    src[i] = static_cast<FromScalar>(i);
  }
  From from_v = load(src, From::N);

  test_extract_impl<Lanes, From>(std::make_index_sequence<From::N / Lanes>{},
                                 from_v, src);
}

#define TEST_EXTRACT(test_class, from, lanes) \
  TEST_F(test_class, extract_##from##_##lanes) { test_extract<from, lanes>(); }

template <typename vector>
void test_concat() {
  using scalar = typename vector::value_type;
  constexpr size_t N = vector::N;

  scalar src[N * 2];
  for (size_t i = 0; i < N * 2; ++i) {
    src[i] = static_cast<scalar>(i);
  }
  scalar dst[N * 2];
  store(dst, concat(load(src, vector::N), load(src + N, vector::N)));

  EXPECT_THAT(dst, ElementsAreArray(src, src + N * 2));
}

#define TEST_CONCAT(test_class, vector) \
  TEST_F(test_class, concat_##vector) { test_concat<vector>(); }

template <typename To, typename From>
void test_cast() {
  using FromScalar = typename From::value_type;
  static constexpr size_t N = From::N;
  using vector = vec<FromScalar, N>;

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    FromScalar src[N];
    fill_random(src, N, rng);
    From from_v = load(src, vector::N);
    auto to_v = cast(from_v, To{});

    To dst[N];
    store(dst, to_v);
    for (size_t i = 0; i < N; ++i) {
      if (ynn::isnan(src[i])) {
        if (type_info<To>::has_nan()) {
          ASSERT_TRUE(ynn::isnan(dst[i]));
        } else {
          // Undefined behavior.
        }
      } else {
        ASSERT_EQ(dst[i], ynn::cast<To>(src[i]));
      }
    }
  }
}

#define TEST_CAST(test_class, to, from) \
  TEST_F(test_class, cast_##to##_##from) { test_cast<to, from>(); }

template <typename scalar, size_t N>
void test_horizontal_sum() {
  using vector = vec<scalar, N>;

  scalar a[N * 2] = {};
  std::fill_n(&a[N], N, static_cast<scalar>(1));
  // Note we test N + 1 values here, so we cover both the all 0 and all 1 cases.
  for (int i = 0; i <= N; ++i) {
    ASSERT_EQ(i, horizontal_sum(load(&a[i], vector::N)));
  }
}

// This function has a max of n at n, and descends to 0 at either 0 or 2*n - 1.
// This allows us to test a horizontal min/max reduction where any one of n
// lanes is the min or max.
inline int tent(int x, int n) { return std::min(x, 2 * n - 1 - x); }

template <typename scalar, size_t N>
void test_horizontal_min() {
  using vector = vec<scalar, N>;

  const int max = std::min<double>(type_info<scalar>::max(), N);
  scalar a[N * 2 - 1];
  for (int i = 0; i < N * 2 - 1; ++i) {
    a[i] = max - tent(i, N);
  }
  for (int i = 0; i < N - 1; ++i) {
    ASSERT_EQ(max - tent(N, N), horizontal_min(load(&a[i], vector::N)));
  }
}

template <typename scalar, size_t N>
void test_horizontal_max() {
  using vector = vec<scalar, N>;

  scalar a[N * 2 - 1];
  for (int i = 0; i < N * 2 - 1; ++i) {
    a[i] = tent(i, N);
  }
  for (int i = 0; i < N - 1; ++i) {
    ASSERT_EQ(tent(N, N), horizontal_max(load(&a[i], vector::N)));
  }
}

#define TEST_HORIZONTAL_SUM(test_class, type, N)    \
  TEST_F(test_class, horizontal_sum_##type##x##N) { \
    test_horizontal_sum<type, N>();                 \
  }
#define TEST_HORIZONTAL_MIN(test_class, type, N)    \
  TEST_F(test_class, horizontal_min_##type##x##N) { \
    test_horizontal_min<type, N>();                 \
  }
#define TEST_HORIZONTAL_MAX(test_class, type, N)    \
  TEST_F(test_class, horizontal_max_##type##x##N) { \
    test_horizontal_max<type, N>();                 \
  }

template <typename scalar, size_t N>
void test_any() {
  using vector = vec<scalar, N>;

  scalar a[N * 2] = {};
  a[N] = 1;
  ASSERT_FALSE(any(load(&a[0], vector::N)));
  for (int i = 1; i <= N; ++i) {
    ASSERT_TRUE(any(load(&a[i], vector::N)));
  }
}

#define TEST_ANY(test_class, type, N) \
  TEST_F(test_class, any_##type##x##N) { test_any<type, N>(); }

template <typename scalar, size_t N>
void test_all() {
  using vector = vec<scalar, N>;

  scalar a[N * 3] = {};
  for (int i = N; i < 2 * N; ++i) {
    a[i] = ~scalar(0);
  }
  for (int i = 0; i < N; ++i) {
    ASSERT_FALSE(all(load(&a[i], vector::N)));
  }
  ASSERT_TRUE(all(load(&a[N], vector::N)));
  for (int i = N + 1; i < 2 * N; ++i) {
    ASSERT_FALSE(all(load(&a[i], vector::N)));
  }
}

#define TEST_ALL(test_class, type, N) \
  TEST_F(test_class, all_##type##x##N) { test_all<type, N>(); }

template <typename scalar, size_t N>
void test_fma() {
  using vector = vec<scalar, N>;

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[N];
    scalar b[N];
    scalar acc[N];
    scalar expected[N];
    for (size_t i = 0; i < N; ++i) {
      a[i] = random_normal_float<scalar>(rng);
      b[i] = random_normal_float<scalar>(rng);
      acc[i] = random_normal_float<scalar>(rng);
      expected[i] = std::fma(a[i], b[i], acc[i]);
    }
    scalar result[N];
    store(result,
          fma(load(a, vector::N), load(b, vector::N), load(acc, vector::N)));
    for (size_t i = 0; i < N; ++i) {
#ifdef YNN_ARCH_ARM32
      if (std::abs(expected[i]) < type_info<scalar>::smallest_normal()) {
        // ARM32 flushes denormals to 0(?).
        continue;
      }
#endif  // YNN_ARCH_ARM32
      ASSERT_EQ(result[i], expected[i]);
    }
  }
}

#define TEST_FMA(test_class, type, N)                             \
  TEST_F(test_class, fma_##type##x##N) {                          \
    test_fma<type, N>(); \
  }

template <typename scalar, size_t N>
void test_add_sat() {
  using vector = vec<scalar, N>;
  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[N];
    scalar b[N];
    fill_random(a, N, rng);
    fill_random(b, N, rng);

    scalar result[N];
    store(result, add_sat(load(a, vector::N), load(b, vector::N)));
    for (size_t i = 0; i < N; ++i) {
      ASSERT_EQ(result[i], ynn::add_sat(a[i], b[i]));
    }
  }
}

template <typename scalar, size_t N>
void test_sub_sat() {
  using vector = vec<scalar, N>;
  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[N];
    scalar b[N];
    fill_random(a, N, rng);
    fill_random(b, N, rng);

    scalar result[N];
    store(result, sub_sat(load(a, vector::N), load(b, vector::N)));
    for (size_t i = 0; i < N; ++i) {
      ASSERT_EQ(result[i], ynn::sub_sat(a[i], b[i]));
    }
  }
}

#define TEST_ADD_SAT(test_class, type, N) \
  TEST_F(test_class, add_sat_##type##x##N) { test_add_sat<type, N>(); }
#define TEST_SUB_SAT(test_class, type, N) \
  TEST_F(test_class, sub_sat_##type##x##N) { test_sub_sat<type, N>(); }

class scoped_flush_to_zero {
 public:
  scoped_flush_to_zero() {
#ifdef YNN_ARCH_X86
    mxcsr_ = _mm_getcsr();
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
#elif defined(__aarch64__) && !defined(_MSC_VER)
    asm volatile("mrs %0, fpcr" : "=r"(fpcr_));
    asm volatile("msr fpcr, %0" :: "r"(fpcr_ | (uint64_t{1} << 24)) : "memory");
#endif
  }
  ~scoped_flush_to_zero() {
#ifdef YNN_ARCH_X86
    _mm_setcsr(mxcsr_);
#elif defined(__aarch64__) && !defined(_MSC_VER)
    asm volatile("msr fpcr, %0" :: "r"(fpcr_) : "memory");
#endif
  }

 private:
#ifdef YNN_ARCH_X86
  unsigned int mxcsr_;
#elif defined(__aarch64__) && !defined(_MSC_VER)
  uint64_t fpcr_;
#endif
};

template <typename scalar, size_t N, typename F, typename Ref>
void test_unary(F f, Ref ref, float epsilons,
                double min_val = -std::numeric_limits<double>::infinity(),
                double max_val = std::numeric_limits<double>::infinity()) {
  using vector = vec<scalar, N>;
  using scalar_info = type_info<scalar>;

  const double log_min =
      std::log(static_cast<double>(scalar_info::smallest_normal()));
  scalar special_values[] = {
      static_cast<scalar>(0.0),
      static_cast<scalar>(-0.0),
      scalar_info::smallest_normal(),
      -scalar_info::smallest_normal(),
      // Inputs where exp(x) is just above smallest_normal(), exercising
      // subnormal intermediates under flush-to-zero.
      static_cast<scalar>(log_min + 0.1),
      static_cast<scalar>(log_min + 0.5),
      static_cast<scalar>(log_min + 2.0),
      scalar_info::max(),
      -scalar_info::max(),
      scalar_info::infinity(),
      -scalar_info::infinity(),
      scalar_info::nan(),
  };

  for (scalar input : special_values) {
    if (!std::isnan(input) && (input < min_val || input > max_val)) continue;
    scalar expected = ref(input);
    scalar a[vector::N];
    std::fill_n(a, vector::N, input);

    scalar result[vector::N];
    {
      scoped_flush_to_zero ftz;
      store(result, f(load(a, vector::N)));
    }
    if (ynn::isnan(expected)) {
      ASSERT_TRUE(ynn::isnan(result[0])) << input;
    } else if (std::isinf(static_cast<double>(expected))) {
      ASSERT_EQ(result[0], expected) << input;
    } else if (std::abs(expected) <= scalar_info::smallest_normal()) {
      ASSERT_LE(std::abs(result[0]), scalar_info::smallest_normal()) << input;
    } else {
      const scalar abs_error =
          (scalar_info::epsilon() * epsilons) * std::abs(expected);
      ASSERT_NEAR(result[0], expected, abs_error) << input;
    }
  }

  double max_rel_error = 0.0;
  double sum_rel_error = 0.0;
  size_t count = 0;

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    fill_random(a, vector::N, rng, min_val, max_val);

    scalar result[vector::N];
    {
      scoped_flush_to_zero ftz;
      store(result, f(load(a, vector::N)));
    }

    for (size_t i = 0; i < vector::N; ++i) {
      auto k = ref(a[i]);
      if (ynn::isnan(k)) {
        ASSERT_TRUE(ynn::isnan(result[i])) << a[i];
      } else if (std::abs(k) <= scalar_info::smallest_normal()) {
        // Treat all denormals as equal.
        ASSERT_LE(std::abs(result[i]), scalar_info::smallest_normal()) << a[i];
      } else {
        const double d_res = static_cast<double>(result[i]);
        const double d_ref = static_cast<double>(k);
        if (std::isfinite(d_res) && std::isfinite(d_ref)) {
          const double abs_diff = std::abs(d_res - d_ref);
          const double rel_error = abs_diff / std::abs(d_ref);
          max_rel_error = std::max(max_rel_error, rel_error);
          sum_rel_error += rel_error;
          ++count;
        }

        const scalar abs_error =
            (scalar_info::epsilon() * epsilons) * std::abs(k);
        ASSERT_NEAR(result[i], k, abs_error) << a[i];
      }
    }
  }

  if (count > 0) {
    const double mean_rel_error = sum_rel_error / count;
    const double eps = static_cast<double>(scalar_info::epsilon());
    std::cout << "max rel error: " << max_rel_error
              << " (" << max_rel_error / eps << " eps)"
              << ", mean rel error: " << mean_rel_error
              << " (" << mean_rel_error / eps << " eps)" << std::endl;
    testing::Test::RecordProperty("max_rel_error", max_rel_error);
    testing::Test::RecordProperty("mean_rel_error", mean_rel_error);
    testing::Test::RecordProperty("max_rel_error_eps", max_rel_error / eps);
    testing::Test::RecordProperty("mean_rel_error_eps", mean_rel_error / eps);
  }
}

// Test that |op(x) - ref(x)| <= `epsilons`*epsilon where epsilon is the epsilon
// of `type`. Use the double version of cmath's functions, to avoid inaccurate
// libm functions to the extent we can.
#define TEST_UNARY(test_class, op, type, N, ref, epsilons)                     \
  TEST_F(test_class, op##_##type##x##N) {                                      \
    test_unary<type, N>(                                                       \
        [](vec<type, N> x) { return op(x); },                                  \
        [](type x) { return static_cast<type>(ref(static_cast<double>(x))); }, \
        epsilons);                                                             \
  }

// Checks what the tolerance of `test_unary` does not see in tanh: the sign of
// zero, NaN propagation, odd symmetry, exact results on both sides of `sat_x`
// (the first input whose tanh rounds to 1), lane consistency on uniform and
// mixed vectors, and no downward step below `sat_x`.
template <typename scalar, size_t N>
void test_tanh_saturation() {
  static_assert(std::is_same_v<scalar, float> ||
                std::is_same_v<scalar, double>);
  using vector = vec<scalar, N>;
  using scalar_info = type_info<scalar>;
  using bits_t =
      std::conditional_t<std::is_same_v<scalar, float>, uint32_t, uint64_t>;

  auto to_bits = [](scalar x) {
    bits_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
  };
  auto from_bits = [](bits_t bits) {
    scalar x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
  };
  auto eval_vec = [](const scalar(&a)[vector::N], scalar(&result)[vector::N]) {
    scoped_flush_to_zero ftz;
    store(result, tanh(load(a, vector::N)));
  };
  auto eval = [&](scalar x) {
    scalar a[vector::N];
    std::fill_n(a, vector::N, x);
    scalar result[vector::N];
    eval_vec(a, result);
    const bits_t first_bits = to_bits(result[0]);
    for (size_t i = 1; i < vector::N; ++i) {
      if (std::isnan(x)) {
        EXPECT_TRUE(std::isnan(result[i])) << "lane " << i;
      } else {
        EXPECT_EQ(to_bits(result[i]), first_bits) << "x=" << x << " lane " << i;
      }
    }
    return result[0];
  };

  constexpr scalar sat_x = []() -> scalar {
    if constexpr (std::is_same_v<scalar, float>) {
      return 9.010913848876953f;  // 0x1.205968p+3f
    } else {
      return 19.061547465398498;  // 0x1.30fc1931f09cap+4
    }
  }();
  // Prime strides covering ~16k-17k IEEE-754 values in [sat_x - 1, sat_x).
  constexpr bits_t stride = []() -> bits_t {
    if constexpr (std::is_same_v<scalar, float>) {
      return 61;  // 17,190 steps over 2^20 values.
    } else {
      return 17179869209ull;  // 16,384 steps over 2^48 values.
    }
  }();

  const scalar zero = static_cast<scalar>(0.0);
  const scalar neg_zero = static_cast<scalar>(-0.0);
  const scalar one = static_cast<scalar>(1);
  const scalar below_one = std::nextafter(one, zero);
  const scalar prev_sat = std::nextafter(sat_x, zero);
  const scalar qnan = std::numeric_limits<scalar>::quiet_NaN();

  const scalar pos_zero_res = eval(zero);
  ASSERT_EQ(pos_zero_res, zero);
  ASSERT_FALSE(std::signbit(pos_zero_res));
  const scalar neg_zero_res = eval(neg_zero);
  ASSERT_EQ(neg_zero_res, zero);
  ASSERT_TRUE(std::signbit(neg_zero_res));
  ASSERT_TRUE(std::isnan(eval(qnan)));
  ASSERT_TRUE(std::isnan(eval(-qnan)));
  for (scalar x : {sat_x, scalar_info::max(), scalar_info::infinity()}) {
    ASSERT_EQ(eval(x), one) << x;
    ASSERT_EQ(eval(-x), -one) << x;
  }
  ASSERT_EQ(eval(prev_sat), below_one);
  ASSERT_EQ(eval(-prev_sat), -below_one);

  // Verify mixed-lane vectors match uniform evaluation across all lanes.
  const scalar edge_values[] = {neg_zero, zero,   prev_sat, -prev_sat,
                                sat_x,    -sat_x, qnan,     -qnan};
  const size_t num_edges = sizeof(edge_values) / sizeof(edge_values[0]);
  for (size_t offset = 0; offset < num_edges; offset += vector::N) {
    scalar a[vector::N];
    for (size_t i = 0; i < vector::N; ++i) {
      a[i] = edge_values[(offset + i) % num_edges];
    }
    scalar result[vector::N];
    eval_vec(a, result);
    for (size_t i = 0; i < vector::N; ++i) {
      const scalar expected = eval(a[i]);
      if (std::isnan(expected)) {
        ASSERT_TRUE(std::isnan(result[i])) << "lane " << i;
      } else {
        ASSERT_EQ(to_bits(result[i]), to_bits(expected))
            << "x=" << a[i] << " lane " << i;
      }
    }
  }

  const scalar lo = sat_x - one;
  const bits_t lo_bits = to_bits(lo);
  const bits_t sat_bits = to_bits(sat_x);
  scalar prev = eval(lo);
  ASSERT_EQ(eval(-lo), -prev) << lo;
  for (bits_t bits = lo_bits + stride; bits < sat_bits; bits += stride) {
    const scalar x = from_bits(bits);
    const scalar y = eval(x);
    ASSERT_GE(y, prev) << x;
    ASSERT_EQ(eval(-x), -y) << x;
    prev = y;
  }
  ASSERT_GE(eval(prev_sat), prev);
  ASSERT_GE(eval(sat_x), eval(prev_sat));
}

#define TEST_TANH_SATURATION(test_class, type, N)    \
  TEST_F(test_class, tanh_saturation_##type##x##N) { \
    test_tanh_saturation<type, N>();                 \
  }

template <typename scalar, size_t N, typename F, typename Ref>
void test_binary(F f, Ref ref, float epsilons,
                 double min_val = -10.0, double max_val = 10.0) {
  using vector = vec<scalar, N>;
  using scalar_info = type_info<scalar>;

  scalar special_values[] = {
      static_cast<scalar>(0.0),
      static_cast<scalar>(-0.0),
      static_cast<scalar>(0.5),
      static_cast<scalar>(-0.5),
      static_cast<scalar>(1.0),
      static_cast<scalar>(-1.0),
      static_cast<scalar>(2.0),
      static_cast<scalar>(-2.0),
      static_cast<scalar>(3.0),
      static_cast<scalar>(-3.0),
      scalar_info::smallest_normal(),
      -scalar_info::smallest_normal(),
      scalar_info::max(),
      -scalar_info::max(),
      scalar_info::infinity(),
      -scalar_info::infinity(),
      scalar_info::nan(),
  };

  for (scalar lhs : special_values) {
    for (scalar rhs : special_values) {
      scalar expected = ref(lhs, rhs);
      scalar a[vector::N];
      scalar b[vector::N];
      std::fill_n(a, vector::N, lhs);
      std::fill_n(b, vector::N, rhs);

      scalar result[vector::N];
      store(result, f(load(a, vector::N), load(b, vector::N)));
      if (ynn::isnan(expected)) {
        ASSERT_TRUE(ynn::isnan(result[0])) << lhs << ", " << rhs;
      } else if (ynn::isinf(expected)) {
        ASSERT_EQ(result[0], expected) << lhs << ", " << rhs;
      } else if (std::abs(expected) <= scalar_info::smallest_normal()) {
        ASSERT_LE(std::abs(result[0]), scalar_info::smallest_normal())
            << lhs << ", " << rhs;
      } else {
        const scalar abs_error =
            (scalar_info::epsilon() * epsilons) * std::abs(expected);
        ASSERT_NEAR(result[0], expected, abs_error) << lhs << ", " << rhs;
      }
    }
  }

  ReplicableRandomDevice rng;
  for (auto _ : FuzzTest(std::chrono::milliseconds(100))) {
    scalar a[vector::N];
    scalar b[vector::N];
    fill_random(a, vector::N, rng, min_val, max_val);
    fill_random(b, vector::N, rng, min_val, max_val);

    scalar result[vector::N];
    store(result, f(load(a, vector::N), load(b, vector::N)));

    for (size_t i = 0; i < vector::N; ++i) {
      scalar k = ref(a[i], b[i]);
      if (ynn::isnan(k)) {
        ASSERT_TRUE(ynn::isnan(result[i])) << a[i] << ", " << b[i];
      } else if (std::abs(k) <= scalar_info::smallest_normal()) {
        ASSERT_LE(std::abs(result[i]), scalar_info::smallest_normal())
            << a[i] << ", " << b[i];
      } else if (ynn::isinf(k)) {
        ASSERT_EQ(result[i], k) << a[i] << ", " << b[i];
      } else {
        const scalar abs_error =
            (scalar_info::epsilon() * epsilons) * std::abs(k);
        ASSERT_NEAR(result[i], k, abs_error) << a[i] << ", " << b[i];
      }
    }
  }
}

#define TEST_BINARY(test_class, op, type, N, ref, epsilons)                    \
  TEST_F(test_class, op##_##type##x##N) {                                      \
    test_binary<type, N>(                                                      \
        [](vec<type, N> x, vec<type, N> y) { return op(x, y); },               \
        [](type x, type y) {                                                   \
          return static_cast<type>(                                            \
              ref(static_cast<double>(x), static_cast<double>(y)));            \
        },                                                                     \
        epsilons);                                                             \
  }

// Test that op(+0) is +0 and op(-0) is -0. `test_unary` compares values, so it
// cannot see the sign of a zero result.
template <typename scalar, size_t N, typename F>
void test_keeps_signed_zero(F f) {
  using vector = vec<scalar, N>;

  for (scalar input : {static_cast<scalar>(0.0), static_cast<scalar>(-0.0)}) {
    scalar a[vector::N];
    std::fill_n(a, vector::N, input);

    scalar result[vector::N];
    {
      scoped_flush_to_zero ftz;
      store(result, f(load(a, vector::N)));
    }
    for (size_t i = 0; i < vector::N; ++i) {
      ASSERT_EQ(result[i], static_cast<scalar>(0.0)) << input;
      ASSERT_EQ(std::signbit(result[i]), std::signbit(input)) << input;
    }
  }
}

#define TEST_KEEPS_SIGNED_ZERO(test_class, op, type, N)                    \
  TEST_F(test_class, op##_signed_zero_##type##x##N) {                      \
    test_keeps_signed_zero<type, N>([](vec<type, N> x) { return op(x); }); \
  }

// Test a float or double op against a higher-precision reference, on every
// `stride`th value in [min_val, max_val] (both with the same sign).
// `test_unary` compares with the reference rounded to `scalar`, so it accepts
// errors of up to 1.5 ULP (float) or ~2 ULP (double via epsilon * |expected|).
template <typename scalar, size_t N, typename F, typename Ref>
void test_ulp_error(F f, Ref ref, scalar min_val, scalar max_val,
                    uint64_t stride, double max_ulps) {
  static_assert(std::is_same_v<scalar, float> ||
                std::is_same_v<scalar, double>);
  using vector = vec<scalar, N>;
  using bits_t = std::conditional_t<std::is_same_v<scalar, float>, uint32_t,
                                    uint64_t>;
  using ref_t =
      std::conditional_t<std::is_same_v<scalar, float>, double, long double>;

  ASSERT_EQ(std::signbit(min_val), std::signbit(max_val));
  bits_t bits;
  bits_t end;
  std::memcpy(&bits, &min_val, sizeof(bits));
  std::memcpy(&end, &max_val, sizeof(end));
  if (bits > end) {
    std::swap(bits, end);
  }
  const bits_t step = static_cast<bits_t>(stride);
  // If ref_t has the same precision as scalar (e.g. 64-bit long double on
  // Windows/macOS/ARM32), the reference itself has up to 0.5 ULP rounding
  // error, so a <1 ULP implementation can differ from it by up to 1 ULP.
  const double effective_max_ulps =
      std::numeric_limits<ref_t>::digits > std::numeric_limits<scalar>::digits
          ? max_ulps
          : std::max(max_ulps, 1.0);

  bool done = false;
  while (!done) {
    scalar a[vector::N];
    for (size_t i = 0; i < vector::N; ++i) {
      std::memcpy(&a[i], &bits, sizeof(a[i]));
      if (bits == end) {
        done = true;
      } else {
        bits = (end - bits > step) ? bits + step : end;
      }
    }

    scalar result[vector::N];
    {
      scoped_flush_to_zero ftz;
      store(result, f(load(a, vector::N)));
    }
    for (size_t i = 0; i < vector::N; ++i) {
      const ref_t expected = ref(static_cast<ref_t>(a[i]));
      const int exponent = std::max(
          std::ilogb(expected), std::numeric_limits<scalar>::min_exponent - 1);
      const ref_t ulp =
          std::ldexp(static_cast<ref_t>(1.0),
                     exponent - std::numeric_limits<scalar>::digits + 1);
      ASSERT_LE(std::abs(static_cast<ref_t>(result[i]) - expected),
                static_cast<ref_t>(effective_max_ulps) * ulp)
          << a[i];
    }
  }
}

template <typename scalar, size_t N, typename F>
void test_expm1_ulp_error(F f) {
  if constexpr (std::is_same_v<scalar, float>) {
    auto ref = [](double x) { return std::expm1(x); };
    test_ulp_error<float, N>(f, ref, 0.3465f, 0.45f, 61, 0.85);
    test_ulp_error<float, N>(f, ref, -0.45f, -0.3465f, 61, 0.85);
    test_ulp_error<float, N>(f, ref, 16.9f, 17.4f, 7, 0.85);
    test_ulp_error<float, N>(f, ref, -17.4f, -16.9f, 7, 0.85);
    test_ulp_error<float, N>(f, ref, 88.38f, 0x1.62e42ep+6f, 61, 0.85);
  } else {
    auto ref = [](long double x) { return std::expm1(x); };
    test_ulp_error<double, N>(f, ref, 0.3465, 0.45, 37000000003ull, 0.85);
    test_ulp_error<double, N>(f, ref, -0.45, -0.3465, 37000000003ull, 0.85);
    test_ulp_error<double, N>(f, ref, 36.7, 37.5, 2251799813ull, 0.85);
    test_ulp_error<double, N>(f, ref, -37.5, -36.7, 2251799813ull, 0.85);
    test_ulp_error<double, N>(f, ref, 709.44, 0x1.62e42fefa39efp+9,
                              2251799813ull, 0.85);
  }
}

// expm1 is least accurate where 2^b - 1 and 2^b*r nearly cancel (|b| = 1),
// and where 2^b - 1 is not exact (|b| around 24 for f32, 53 for f64). Also
// cover the doubling branch near overflow (b > max_b).
#define TEST_EXPM1_ULP_ERROR(test_class, type, N)    \
  TEST_F(test_class, expm1_ulp_error_##type##x##N) { \
    test_expm1_ulp_error<type, N>(                   \
        [](vec<type, N> x) { return expm1(x); });    \
  }

}  // namespace simd

}  // namespace ynn

#endif  // XNNPACK_YNNPACK_BASE_SIMD_TEST_GENERIC_H_
