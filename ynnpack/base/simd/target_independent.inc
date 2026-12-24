// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef THIRD_PARTY_XNNPACK_YNNPACK_BASE_SIMD_TARGET_INDEPENDENT_INC_
#define THIRD_PARTY_XNNPACK_YNNPACK_BASE_SIMD_TARGET_INDEPENDENT_INC_

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include "ynnpack/base/base.h"
#include "ynnpack/base/bfloat16.h"
#include "ynnpack/base/bit_cast.h"
#include "ynnpack/base/half.h"
#include "ynnpack/base/simd/vec.h"

// This header provides target-independent implementations of functions
// operating on SIMD wrapper types.

namespace ynn {

namespace simd {

namespace internal {

// Computes f32(a + b) as if the intermediate sum were computed with infinite
// precision, i.e. there is only a single rounding. This approach was derived by
// Andrew Adams.
template <size_t N>
inline vec<float, N> narrowing_add(vec<double, N> a, vec<double, N> b) {
  using s64x = vec<int64_t, N>;
  using f64x = vec<double, N>;
  f64x c = a + b;
  f64x a2 = c - b;
  f64x b2 = c - a;

  // At least one of a - a2 or b - b2 is zero.
  f64x err = bit_cast<f64x>(bit_cast<s64x>(a - a2) | bit_cast<s64x>(b - b2));

  // How big is a one in the LSB of the mantissa?
  f64x eps = bit_cast<f64x>(bit_cast<s64x>(c) | s64x{1}) - c;

  // If there is both a 1 in the LSB of the mantissa, and the error is not zero,
  // then this operation would have a double rounding. We can fix this by adding
  // a correction such that the conversion to float performs the only rounding.

  // We want the magnitude of epsilon with the sign of the error.
  f64x correction = copysign(eps, err);

  // Only add the correction if the error is not zero and the result is finite.
  correction = select((err != f64x{0.0}) & isfinite(c), correction, f64x{0.0});

  return cast(c + correction, float{});
}

}  // namespace internal

template <size_t N>
inline vec<float, N> emulate_fma(vec<float, N> a, vec<float, N> b,
                                 vec<float, N> acc) {
  // This product has no rounding error, because a double mantissa is more than
  // 2x bigger than a float mantissa.
  vec<double, N> product = cast(a, double{}) * cast(b, double{});
  return internal::narrowing_add(product, cast(acc, double{}));
}

#ifdef YNN_HAVE_FMA
template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N> fma(vec<T, N> a, vec<T, N> b, vec<T, N> acc) {
  return concat(fma(lo(a), lo(b), lo(acc)), fma(hi(a), hi(b), hi(acc)));
}
#elif defined(YNN_ARCH_EMULATE_FMA)
template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N> fma(vec<T, N> a, vec<T, N> b, vec<T, N> acc) {
  return emulate_fma(a, b, acc);
}
#define YNN_HAVE_FMA
#endif

#ifdef YNN_HAVE_FMA
template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N> multiply_add(vec<T, N> a, vec<T, N> b,
                                         vec<T, N> acc) {
  return fma(a, b, acc);
}
#else
template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N> multiply_add(vec<T, N> a, vec<T, N> b,
                                         vec<T, N> acc) {
  return a * b + acc;
}
#endif

// A tag type indicating the result should have 12 bits of precision. We target
// 12 bits of precision because:
// - For fp16, We need 11 bits, plus a bit to try to determine how to round.
// - For bf16, it's overkill, but there is probably not much benefit to trying
//   to target only 8 or 9 bits instead.
struct precision12 {};

namespace internal {

// Evaluate a polynomial with coefficients `p` at `x`, where the terms are
// ordered highest to lowest.
template <typename T, size_t N, size_t Degree>
YNN_ALWAYS_INLINE vec<T, N> eval_polynomial(const std::array<T, Degree>& p,
                                            vec<T, N> x) {
  auto y = broadcast<N>(p[0]);
  for (size_t i = 1; i < p.size(); ++i) {
    y = multiply_add(x, y, broadcast<N>(p[i]));
  }
  return y;
}

// Similar to the above, uses x^2 as well. This has better ILP.
template <typename T, size_t N, size_t Degree>
YNN_ALWAYS_INLINE vec<T, N> eval_polynomial(const std::array<T, Degree>& p,
                                            vec<T, N> x, vec<T, N> x2) {
  auto y0 = broadcast<N>(p[0]);
  auto y1 = broadcast<N>(p[1]);
  for (size_t i = 2; i < p.size(); i += 2) {
    y0 = multiply_add(x2, y0, broadcast<N>(p[i + 0]));
    if (i + 1 < p.size()) {
      y1 = multiply_add(x2, y1, broadcast<N>(p[i + 1]));
    }
  }
  if (Degree % 2 == 1) {
    return multiply_add(x, y1, y0);
  } else {
    return multiply_add(x, y0, y1);
  }
}

template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N> divide(vec<T, N> a, vec<T, N> b) {
  return a / b;
}

// A placeholder indicating that a polynomial (usually a denominator polynomial)
// is one.
constexpr std::integral_constant<int, 1> one = {};

// Overloads of `eval_polynomial` and `divide` for the constant one polynomial.
template <typename T, size_t N>
YNN_ALWAYS_INLINE auto eval_polynomial(decltype(one), vec<T, N>) {
  return one;
}
template <typename T, size_t N>
YNN_ALWAYS_INLINE auto eval_polynomial(decltype(one), vec<T, N>, vec<T, N>) {
  return one;
}
template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N> divide(vec<T, N> a, decltype(one)) {
  return a;
}

// Round floating point values assuming the integer value can fit in the
// mantissa of the result.
constexpr int mantissa_bits(half) { return 10; }
constexpr int mantissa_bits(float) { return 23; }
constexpr int mantissa_bits(double) { return 52; }

template <typename T, size_t N>
vec<T, N> round_small(vec<T, N> a) {
  const auto magic =
      broadcast<N>(static_cast<T>(1.5f * (1ull << mantissa_bits(T{}))));
  return (magic + a) - magic;
}

// Computes 2^b * (expm1_r + 1) - m, given exp2_b = 2^b.
template <int m, typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N> scale_expm1(vec<T, N> exp2_b, vec<T, N> expm1_r) {
  if constexpr (m == 0) {
    // Computing 2^b * expm1_r + 2^b without FMA rounds 2^b * expm1_r on its
    // own, which can be subnormal when the result is not and flush to zero
    // under FTZ. Scaling by 2^b last is exact.
    return (expm1_r + broadcast<N>(static_cast<T>(1))) * exp2_b;
  } else {
    // We avoid catastrophic cancellation by distributing 2^b, and then
    // reassociating the subtraction, so when 2^b = m we keep the low bits of
    // the result.
    return multiply_add(exp2_b, expm1_r,
                        exp2_b - broadcast<N>(static_cast<T>(m)));
  }
}

// Implements exp(x) (m = 0) or expm1(x) (m = 1), given polynomials
// such that expm1(x) ~= x*P(x)/Q(x) for x in [-0.5, 0.5], i.e. the
// polynomials P(x)/Q(x) approximate the error after 1 term of the Taylor
// series.
// See rational_approximation.py for the polynomial generation logic.
template <int m, typename T, size_t N, typename P>
YNN_ALWAYS_INLINE vec<T, N> exp_taylor1(vec<T, N> x, const P& p,
                                        T min_x, T max_x, T log2e,
                                        T ln2_hi, T ln2_lo) {
  auto x_clamped = min(max(x, min_x), max_x);
  auto b = round_small(x_clamped * broadcast<N>(log2e));
  // Compute r = (b - x_clamped) * ln2 with extra precision using both ln2 and
  // the residual T(ln(2)) - ln2_hi
  auto r = multiply_add(b, broadcast<N>(-ln2_hi), x_clamped);
  r = multiply_add(b, broadcast<N>(-ln2_lo), r);

  // Compute 2^b, avoiding overflow if b is the max exponent. We double the
  // result below in this case (the missing factor of 2).
  constexpr T max_b = static_cast<T>(std::numeric_limits<T>::max_exponent - 1);
  auto exp2_b = exp2_round(min(b, max_b));
  exp2_b = select(isnan(x), x, exp2_b);

  auto exp2_r = eval_polynomial(p, r) * r;

  auto exp_x = scale_expm1<m>(exp2_b, exp2_r);
  return select(b > broadcast<N>(max_b), exp_x + exp_x, exp_x);
}

// Implements exp(x) (m = 0) or expm1(x) (m = 1), given a polynomial
// such that expm1(x) ~= x + x^2*P(x) for x in [-ln(2)/2, ln(2)/2], i.e. the
// polynomials P(x)/Q(x) approximate the error after 2 terms of the Taylor
// series.
template <int m, typename T, size_t N, typename P, typename Q>
YNN_ALWAYS_INLINE vec<T, N> exp_taylor2(vec<T, N> x, const P& p, const Q& q,
                                        T min_x, T max_x, T log2e,
                                        T ln2_hi, T ln2_lo) {
  auto x_clamped = min(max(x, min_x), max_x);
  auto b = round_small(x_clamped * broadcast<N>(log2e));
  // Compute r = (b - x_clamped) * ln2 with extra precision using both ln2 and
  // the residual T(ln(2)) - ln2_hi
  auto r = multiply_add(b, broadcast<N>(-ln2_hi), x_clamped);
  r = multiply_add(b, broadcast<N>(-ln2_lo), r);

  // Compute 2^b, avoiding overflow if b is the max exponent. We double the
  // result below in this case (the missing factor of 2).
  constexpr T max_b = static_cast<T>(std::numeric_limits<T>::max_exponent - 1);
  auto exp2_b = exp2_round(min(b, max_b));
  exp2_b = select(isnan(x), x, exp2_b);

  auto r2 = r * r;
  auto p_r = eval_polynomial(p, r, r2);
  auto q_r = eval_polynomial(q, r, r2);
  auto exp2_r = multiply_add(r2, divide(p_r, q_r), r);  // r^2 * p_r + r

  auto exp_x = scale_expm1<m>(exp2_b, exp2_r);
  return select(b > broadcast<N>(max_b), exp_x + exp_x, exp_x);
}

template <typename T, size_t Degree>
constexpr std::array<T, Degree - 1> drop_last(const std::array<T, Degree>& p) {
  std::array<T, Degree - 1> q = {};
  for (size_t i = 0; i < Degree - 1; ++i) {
    q[i] = p[i];
  }
  return q;
}

// Implements expm1(x) with less than 1 ULP of error, given Q such that
// expm1(r) ~= r + r^2/2 + r^3*Q(r) on [-ln(2)/2, ln(2)/2].
//
// With x = b*ln(2) + r, expm1(x) = [(2^b - 1) + 2^b*r] + 2^b*(expm1(r) - r).
// The bracket can nearly cancel (b = 1, r < 0), so it is added first, its
// rounding error is recovered, and the small last term is added to that error.
template <typename T, size_t N, size_t Degree>
YNN_ALWAYS_INLINE vec<T, N> expm1_taylor2(vec<T, N> x,
                                          const std::array<T, Degree>& q,
                                          T min_x, T max_x, T log2e, T ln2_hi,
                                          T ln2_lo) {
  auto x_clamped = min(max(x, min_x), max_x);
  auto b = round_small(x_clamped * broadcast<N>(log2e));
  // r_lo is the rounding error of r, scaled by e^r ~= 1 + r because
  // expm1(r + r_lo) ~= expm1(r) + e^r*r_lo.
  auto neg_ln2_lo = broadcast<N>(-ln2_lo);
  auto r_hi = multiply_add(b, broadcast<N>(-ln2_hi), x_clamped);
  auto r = multiply_add(b, neg_ln2_lo, r_hi);
  auto r_lo = multiply_add(b, neg_ln2_lo, r_hi - r);
  r_lo = multiply_add(r, r_lo, r_lo);

  // Compute 2^b, avoiding overflow if b is the max exponent. We double the
  // result below in this case (the missing factor of 2).
  constexpr T max_b = static_cast<T>(std::numeric_limits<T>::max_exponent - 1);
  auto exp2_b = exp2_round(min(b, max_b));
  exp2_b = select(isnan(x), x, exp2_b);

  // tail = expm1(r) - r + r_lo = r^2/2 + r^3*Q(r) + r_lo. r^2/2 gets a
  // multiply_add of its own, so that with FMA it is not rounded.
  auto r2 = r * r;
  auto q_r = eval_polynomial(q, r, r2);
  auto tail = multiply_add(r2, r * q_r, r_lo);
  tail = multiply_add(broadcast<N>(static_cast<T>(0.5)) * r, r, tail);

  // head = (2^b - 1) + 2^b*r. The second multiply_add gives the rounding error
  // of head, and the last term recovers the rounding error of 2^b - 1 for
  // large b (when 2^b >= 2^p). For large negative b (b <= -p - 1) where
  // exp2_b_m1 rounds to -1, this one-sided term is 0 and drops +2^b (returning
  // -1.0, within ~0.71 ULP), avoiding a full two_sum.
  auto neg_one = broadcast<N>(static_cast<T>(-1));
  auto exp2_b_m1 = exp2_b + neg_one;
  auto head = multiply_add(exp2_b, r, exp2_b_m1);
  auto head_err = multiply_add(exp2_b, r, exp2_b_m1 - head);
  head_err = head_err + (neg_one - (exp2_b_m1 - exp2_b));

  auto expm1_x = head + multiply_add(exp2_b, tail, head_err);
  expm1_x = select(b > broadcast<N>(max_b), expm1_x + expm1_x, expm1_x);
  // expm1(+-0) = +-0. Under DAZ, subnormal x also compares equal to 0 and is
  // returned as is (under FTZ without DAZ, negative subnormals compare nonzero
  // and flush to +0).
  return select(x == broadcast<N>(static_cast<T>(0)), x, expm1_x);
}

// TODO: b/515053903 - We should be able to make an `exp_impl` that works with
// fp16 arithmetic, not just lower precision.

template <int m, size_t N>
static vec<float, N> exp_impl(vec<float, N> x, precision12) {
  std::array<float, 4> p = {
      4.2190749198e-02f,
      1.6876244545e-01f,
      4.9995619059e-01f,
      9.9993431568e-01f,
  };
  constexpr float log2e = 1.4426950408889634f;
  constexpr float ln2_hi = 6.9314575195e-01f;
  constexpr float ln2_lo = 1.4286067653e-06f;
  constexpr float min_x = -88.02969360351562f;
  constexpr float max_x = 88.72283935546875f;

  return exp_taylor1<m>(x, p, min_x, max_x, log2e, ln2_hi, ln2_lo);
}

// m = 0: exp(x). m = 1: expm1(x), or approx_expm1(x) if `approx` is set.
template <int m, size_t N, bool approx = false>
static vec<float, N> exp_impl(vec<float, N> x) {
  // P(r) = 1/2 + r*Q(r), where Q is a minimax fit of
  // (expm1(r) - r - r^2/2) / r^3 on [-ln(2)/2, ln(2)/2]. r + r^2*P(r) is within
  // 0.02 ULP of expm1(r). Generated with Sollya:
  //   dom = [-log(2)/2; log(2)/2];
  //   fpminimax((expm1(x) - x - x^2/2) / x^3, 4, [|SG...|], dom);
  constexpr std::array<float, 6> p = {
      1.9979433273e-04f,
      1.3926025713e-03f,
      8.3331689239e-03f,
      4.1666556150e-02f,
      1.6666667163e-01f,
      5.0000000000e-01f,
  };
  constexpr float log2e = 1.4426950408889634f;
  constexpr float ln2_hi = 6.9314575195e-01f;
  constexpr float ln2_lo = 1.4286067653e-06f;
  constexpr float min_x = -88.02969360351562f;
  constexpr float max_x = 88.72283935546875f;

  if constexpr (m == 1 && !approx) {
    static_assert(p[p.size() - 1] == 0.5f);
    constexpr auto q = drop_last(p);
    return expm1_taylor2(x, q, min_x, max_x, log2e, ln2_hi, ln2_lo);
  } else {
    return exp_taylor2<m>(x, p, /*q=*/one, min_x, max_x, log2e, ln2_hi, ln2_lo);
  }
}

template <int m, size_t N, bool approx = false>
static vec<double, N> exp_impl(vec<double, N> x) {
  // P(r) = 1/2 + r*Q(r), as for float above. r + r^2*P(r) is within 0.003 ULP
  // of expm1(r). Generated with Sollya:
  //   dom = [-log(2)/2; log(2)/2];
  //   fpminimax(expm1(x), [|3, 4, 5, 6, 7, 8, 9, 10, 11, 12|], [|D...|], dom,
  //             relative, floating, x + 0.5*x^2);
  constexpr std::array<double, 11> p = {
      2.088315703950183599e-09,
      2.510912613729357576e-08,
      2.755737370931683058e-07,
      2.755724391307656133e-06,
      2.480158721302026944e-05,
      1.984126988647339027e-04,
      1.388888888893592211e-03,
      8.333333333321464240e-03,
      4.166666666666658803e-02,
      1.666666666666667684e-01,
      5.000000000000000000e-01,
  };
  constexpr double log2e = 1.4426950408889634;
  constexpr double ln2_hi = 6.93147180369123816490e-01;
  constexpr double ln2_lo = 1.90821492927058770002e-10;
  constexpr double min_x = -709.0895657128241;
  constexpr double max_x = 709.78271289338409;

  if constexpr (m == 1 && !approx) {
    static_assert(p[p.size() - 1] == 0.5);
    constexpr auto q = drop_last(p);
    return expm1_taylor2(x, q, min_x, max_x, log2e, ln2_hi, ln2_lo);
  } else {
    return exp_taylor2<m>(x, p, /*q=*/one, min_x, max_x, log2e, ln2_hi, ln2_lo);
  }
}

}  // namespace internal

// exp with 12 bits of accuracy, suitable for half or bf16 output.
template <size_t N>
static vec<float, N> exp(vec<float, N> x, precision12) {
  return internal::exp_impl<0>(x, precision12{});
}
template <size_t N>
static vec<float, N> expm1(vec<float, N> x, precision12) {
  return internal::exp_impl<1>(x, precision12{});
}

template <size_t N>
static vec<bfloat16, N> exp(vec<bfloat16, N> x) {
  return cast(exp(cast(x, float{}), precision12{}), bfloat16{});
}
template <size_t N>
static vec<bfloat16, N> expm1(vec<bfloat16, N> x) {
  return cast(expm1(cast(x, float{}), precision12{}), bfloat16{});
}

template <size_t N>
static vec<half, N> exp(vec<half, N> x) {
  return cast(exp(cast(x, float{}), precision12{}), half{});
}
template <size_t N>
static vec<half, N> expm1(vec<half, N> x) {
  return cast(expm1(cast(x, float{}), precision12{}), half{});
}

template <size_t N>
static vec<float, N> exp(vec<float, N> x) {
  return internal::exp_impl<0>(x);
}
template <size_t N>
static vec<float, N> expm1(vec<float, N> x) {
  return internal::exp_impl<1>(x);
}

template <size_t N>
static vec<double, N> exp(vec<double, N> x) {
  return internal::exp_impl<0>(x);
}
template <size_t N>
static vec<double, N> expm1(vec<double, N> x) {
  return internal::exp_impl<1>(x);
}

// Faster than expm1(x), but up to ~2 ULPs of error, and approx_expm1(-0) is
// +0.
template <size_t N>
static vec<float, N> approx_expm1(vec<float, N> x) {
  return internal::exp_impl<1, N, /*approx=*/true>(x);
}
template <size_t N>
static vec<double, N> approx_expm1(vec<double, N> x) {
  return internal::exp_impl<1, N, /*approx=*/true>(x);
}

namespace internal {

constexpr int16_t mantissa_mask(half) { return 0x03FF; }
constexpr int32_t mantissa_mask(float) { return 0x007FFFFF; }
constexpr int64_t mantissa_mask(double) { return 0x000FFFFFFFFFFFFFll; }

// log(x) ~= x + x^2*P(x)/Q(x), i.e. approximating the error after 2 terms of
// the Taylor series.
template <int p, typename Int, typename T, size_t N, typename P, typename Q>
YNN_ALWAYS_INLINE vec<T, N> log_taylor2(vec<T, N> x, const P& poly_p,
                                        const Q& poly_q = one) {
  vec<T, N> zero(0);
  vec<T, N> half(0.5);
  vec<T, N> one(1);
  vec<T, N> y = x;
  if (p == 1) {
    y = x + one;
  }
  // Decompose y into 2^exp*r. This is basically the exponent and mantissa of y.
  auto exp = floor_log2(y);

  // We want the mantissa with the exponent of 1.0.
  auto y_bits = bit_cast<vec<Int, N>>(y);
  auto y_norm_bits =
      (y_bits & broadcast<N>(mantissa_mask(T{}))) | bit_cast<vec<Int, N>>(one);
  auto y_norm = bit_cast<vec<T, N>>(y_norm_bits);

  // Normalize such that r is in [sqrt(2)/2 - 1, sqrt(2) - 1]
  const T sqrt2 = 1.41421356237309504880;
  auto large = y_norm > broadcast<N>(sqrt2);
  exp = select(large, exp + one, exp);
  y_norm = select(large, y_norm * half, y_norm);
  auto r = y_norm - one;
  if (p == 1) {
    // When exp == -1, y_norm = 2*(x + 1) = 2x + 2, so r = y_norm - 1 = 2x + 1.
    // When exp == 1, y_norm = 0.5*(x + 1), so r = y_norm - 1 = 0.5x - 0.5.
    // Evaluating via FMA avoids precision loss in x + 1 and y_norm - 1.
    vec<T, N> neg_one(-1);
    vec<T, N> neg_half(-0.5);
    vec<T, N> two(2);
    r = select(exp == neg_one, multiply_add(x, two, one), r);
    r = select(exp == one, multiply_add(x, half, neg_half), r);
    r = select(exp == zero, x, r);
  }

  // We approximate log(1 + x) ~= x + x^2*P(x)/Q(x). This is similar to how it
  // is done in Eigen, but with higher degree polynomials instead of an x^3
  // term.
  auto r2 = r * r;
  auto p_r = eval_polynomial(poly_p, r, r2);
  auto q_r = eval_polynomial(poly_q, r, r2);
  auto log_r = multiply_add(r2, divide(p_r, q_r), r);

  const T ln2 = 6.93147180559945309e-01;
  return multiply_add(exp, broadcast<N>(ln2), log_r);
}

template <int p, size_t N>
static vec<half, N> log_impl(vec<half, N> x, precision12) {
  std::array<half, 4> P = {
      1.861572e-01f,
      -2.685547e-01f,
      3.347168e-01f,
      -4.997559e-01f,
  };
  return log_taylor2<p, int16_t>(x, P, one);
}

template <int p, size_t N>
static vec<float, N> log_impl(vec<float, N> x, precision12) {
  std::array<float, 4> P = {
      1.8616893888e-01f,
      -2.6853996515e-01f,
      3.3465734124e-01f,
      -4.9972257018e-01f,
  };
  return log_taylor2<p, int32_t>(x, P, one);
}

template <int p, size_t N>
static vec<float, N> log_impl(vec<float, N> x) {
  std::array<float, 4> P = {
      1.0975961341e-03f,
      -8.6822109297e-03f,
      -2.8452688456e-01f,
      -3.7500002980e-01f,
  };
  std::array<float, 3> Q = {
      3.5507091880e-01f,
      1.0690534115e+00f,
      7.5000000000e-01f,
  };
  return log_taylor2<p, int32_t>(x, P, Q);
}

template <int p, size_t N>
static vec<double, N> log_impl(vec<double, N> x) {
  std::array<double, 6> P = {
      -2.127305326590717485e-03,
      -4.368664266506767924e-02,
      -2.614479611443955576e-01,
      -6.434513667907894030e-01,
      -6.923120527836292837e-01,
      -2.699999999999999067e-01,
  };
  std::array<double, 7> Q = {
      2.170996471217958440e-03,
      5.248507746719702910e-02,
      3.951685366405143229e-01,
      1.319907516589327257e+00,
      2.179985470626362165e+00,
      1.744624105567259109e+00,
      5.400000000000000355e-01,
  };
  return log_taylor2<p, int64_t>(x, P, Q);
}

}  // namespace internal

template <size_t N>
static vec<float, N> log(vec<float, N> x, precision12) {
  return internal::log_impl<0>(x, precision12{});
}
template <size_t N>
static vec<float, N> log1p(vec<float, N> x, precision12) {
  return internal::log_impl<1>(x, precision12{});
}

template <size_t N>
static vec<bfloat16, N> log(vec<bfloat16, N> x) {
  return cast(log(cast(x, float{}), precision12{}), bfloat16{});
}
template <size_t N>
static vec<bfloat16, N> log1p(vec<bfloat16, N> x) {
  return cast(log1p(cast(x, float{}), precision12{}), bfloat16{});
}

template <size_t N>
static vec<half, N> log(vec<half, N> x) {
  return cast(log(cast(x, float{}), precision12{}), half{});
}
template <size_t N>
static vec<half, N> log1p(vec<half, N> x) {
  return cast(log1p(cast(x, float{}), precision12{}), half{});
}

template <size_t N>
static vec<half, N> approx_log(vec<half, N> x) {
  return internal::log_impl<0>(x, precision12{});
}
template <size_t N>
static vec<half, N> approx_log1p(vec<half, N> x) {
  return internal::log_impl<1>(x, precision12{});
}

template <size_t N>
static vec<float, N> log(vec<float, N> x) {
  return internal::log_impl<0>(x);
}
template <size_t N>
static vec<float, N> log1p(vec<float, N> x) {
  return internal::log_impl<1>(x);
}

template <size_t N>
static vec<double, N> log(vec<double, N> x) {
  return internal::log_impl<0>(x);
}
template <size_t N>
static vec<double, N> log1p(vec<double, N> x) {
  return internal::log_impl<1>(x);
}

namespace internal {

// Approximate erf(x) ~= x*P(x^2)/Q(x^2)
template <typename T, size_t N, typename P, typename Q>
static vec<T, N> erf_impl(vec<T, N> x, const P& p, const Q& q, T max_abs_x) {
  auto x_clamped = min(max(x, -max_abs_x), max_abs_x);
  auto x2 = x_clamped * x_clamped;
  auto p_x2 = internal::eval_polynomial(p, x2);
  auto q_x2 = internal::eval_polynomial(q, x2);
  return x_clamped * p_x2 / q_x2;
}

// Approximate erf(x) piecewise. When |x| < max_abs_x1, we approximate erf(x)
// directly which is an odd function: erf(x) ~= x*P(x^2)/Q(x^2)
//
// When |x| < max_abs_x2, we approximate erf(x) ~= 1 - exp(-x^2)*R(x)/S(x), i.e.
// R(x)/s(x) ~= exp(x^2)*erfc(x), the "scaled" error function.
template <typename T, size_t N, typename P, typename Q, typename R, typename S>
static vec<T, N> erf_impl(vec<T, N> x, const P& p, const Q& q, const R& r,
                          const S& s, T max_abs_x1, T max_abs_x2) {
  auto abs_x = min(abs(x), max_abs_x2);
  auto x2 = abs_x * abs_x;

  auto p_x2 = internal::eval_polynomial(p, x2);
  auto q_x2 = internal::eval_polynomial(q, x2);
  auto erf_x_small = abs_x * divide(p_x2, q_x2);

  auto r_x = internal::eval_polynomial(r, abs_x);
  auto s_x = internal::eval_polynomial(s, abs_x);
  auto erfc_x = exp(-x2) * divide(r_x, s_x);
  auto erf_x_large = broadcast<N>(static_cast<T>(1.0)) - erfc_x;
  auto erf_x =
      select(abs_x < broadcast<N>(max_abs_x1), erf_x_small, erf_x_large);

  // Restore the sign of the original function.
  return copysign(erf_x, x);
}

// Approximate erf(x) piecewise. When |x| < max_abs_x1, we approximate erf(x)
// directly which is an odd function: erf(x) ~= x*P(x^2)
//
// When |x| < max_abs_x2, we approximate erf(x) ~= 1 - exp(-x^2)*Q(x), i.e.
// Q(x) ~= exp(x^2)*erfc(x), the "scaled" error function.
//
// R(x) is the same as Q(x), but for |x| < max_abs_x3.
template <typename T, size_t N, typename P, typename Q, typename R>
static vec<T, N> erf_impl(vec<T, N> x, const P& p, const Q& q, const R& r,
                          T max_abs_x1, T max_abs_x2, T max_abs_x3) {
  auto abs_x = min(abs(x), max_abs_x3);
  auto x2 = abs_x * abs_x;

  auto p_x2 = internal::eval_polynomial(p, x2);
  auto erf_x_small = abs_x * p_x2;

  auto q_x = internal::eval_polynomial(q, abs_x);
  auto r_x = internal::eval_polynomial(r, abs_x);
  auto erfc_x = exp(-x2) * select(abs_x < broadcast<N>(max_abs_x2), q_x, r_x);
  auto erf_x_large = broadcast<N>(static_cast<T>(1.0)) - erfc_x;
  auto erf_x =
      select(abs_x < broadcast<N>(max_abs_x1), erf_x_small, erf_x_large);

  // Restore the sign of the original function.
  return copysign(erf_x, x);
}

}  // namespace internal

template <typename T, size_t N>
static vec<T, N> erf(vec<T, N> x, precision12) {
  // Rational polynomial approximation of erf(x) for [-max_abs_x, max_abs_x]
  const T max_abs_x = 2.7f;
  // erf(x) ~= x*P(x^2)/Q(x^2)
  std::array<T, 4> P = {
      -5.2349315956e-04f,
      2.0557025447e-02f,
      1.5668566525e-01f,
      1.1283479929e+00f,
  };
  std::array<T, 3> Q = {
      7.7118203044e-02f,
      4.7161144018e-01f,
      1.0000000000e+00f,
  };
  return internal::erf_impl(x, P, Q, max_abs_x);
}

template <size_t N>
static vec<bfloat16, N> erf(vec<bfloat16, N> x) {
  return cast(erf(cast(x, float{}), precision12{}), bfloat16{});
}

template <size_t N>
static vec<half, N> erf(vec<half, N> x) {
  return cast(erf(cast(x, float{}), precision12{}), half{});
}

template <size_t N>
static vec<half, N> approx_erf(vec<half, N> x) {
  return erf(x, precision12{});
}

template <size_t N>
static vec<float, N> erf(vec<float, N> x) {
  // For floats, we use a piecewise (non-rational) polynomial approximation.
  std::array<float, 7> P = {
      -5.3975224728e-04f,
      3.3581661410e-04f,
      4.4070379809e-03f,
      -2.6605917141e-02f,
      1.1280037463e-01f,
      -3.7612470984e-01f,
      1.1283792257e+00f,
  };
  std::array<float, 7> Q = {
      4.4372659177e-03f,
      -4.2624399066e-02f,
      1.8425463140e-01f,
      -4.7879990935e-01f,
      8.4492594004e-01f,
      -1.0771834850e+00f,
      9.9257355928e-01f,
  };
  std::array<float, 7> R = {
      1.7328218382e-04f,
      -3.4217946231e-03f,
      2.9065947980e-02f,
      -1.3891060650e-01f,
      4.0989130735e-01f,
      -7.6906991005e-01f,
      8.9860576391e-01f,
  };
  constexpr float max_abs_x1 = 0.8f;
  constexpr float max_abs_x2 = 1.6f;
  constexpr float max_abs_x3 = 3.8f;
  return internal::erf_impl(x, P, Q, R, max_abs_x1, max_abs_x2, max_abs_x3);
}

template <size_t N>
static vec<double, N> erf(vec<double, N> x) {
  std::array<double, 6> P = {
      4.707472733925238136e-06,
      3.014938943048711055e-04,
      4.833419366839060254e-03,
      5.586134426461496910e-02,
      2.245425768504930031e-01,
      1.128379167095512559e+00,
  };
  std::array<double, 6> Q = {
      4.976158428165628768e-05,
      1.342648224661756101e-03,
      1.717640610916350632e-02,
      1.269488309955372762e-01,
      5.323290108487849226e-01,
      1.000000000000000000e+00,
  };
  std::array<double, 9> R = {
      1.042556497169926936e-11,
      -6.304186434426881222e-04,
      -3.920088302332867466e-03,
      -3.103366730622623363e-03,
      6.629233211348599386e-02,
      3.689538153966010481e-01,
      9.764178805043777221e-01,
      1.425066041265239392e+00,
      1.000000055826762768e+00,
  };
  std::array<double, 9> S = {
      -1.117386819582624584e-03,
      -6.948208453039030758e-03,
      -6.058667712054027939e-03,
      1.140182429407544523e-01,
      6.518376428169493364e-01,
      1.792305339163592581e+00,
      2.857670033198485893e+00,
      2.553445786610691215e+00,
      1.000000000000000000e+00,
  };
  constexpr double max_abs_x2 = 5.921591921591922159e+00;
  constexpr double max_abs_x1 = 0.9;
  return internal::erf_impl(x, P, Q, R, S, max_abs_x1, max_abs_x2);
}

// ~3x faster than erf(x), ~2x worse error (~5 ULPs vs. ~2 ULPs).
template <size_t N>
static vec<float, N> approx_erf(vec<float, N> x) {
  // Rational polynomial approximation of erf(x) for [-max_abs_x, max_abs_x]
  constexpr float max_abs_x = 3.8f;
  // erf(x) ~= x*P(x^2)/Q(x^2)
  std::array<float, 6> P = {
      1.6449823761e-06f,
      3.0145223718e-04f,
      5.0891782157e-03f,
      5.6909475476e-02f,
      2.2295241058e-01f,
      1.1283794641e+00f,
  };
  std::array<float, 6> Q = {
      3.4724384022e-05f,
      1.4562678989e-03f,
      1.7675759271e-02f,
      1.2741664052e-01f,
      5.3092014790e-01f,
      1.0000000000e+00f,
  };
  return internal::erf_impl(x, P, Q, max_abs_x);
}

template <typename T, size_t N>
static vec<T, N> tanh(vec<T, N> x, precision12) {
  std::array<T, 3> P = {
      6.2415382126e-04f,
      1.0060210526e-01f,
      9.9993735552e-01f,
  };
  std::array<T, 3> Q = {
      1.2310016900e-02f,
      4.3332517147e-01f,
      1.0000000000e+00f,
  };
  const T max_abs_x = 4.0f;

  auto x_clamped = max(min(x, max_abs_x), -max_abs_x);

  auto x2 = x_clamped * x_clamped;
  auto p_x = internal::eval_polynomial(P, x2) * x_clamped;
  auto q_x = internal::eval_polynomial(Q, x2);
  return p_x / q_x;
}

template <size_t N>
static vec<bfloat16, N> tanh(vec<bfloat16, N> x) {
  return cast(tanh(cast(x, float{}), precision12{}), bfloat16{});
}

template <size_t N>
static vec<half, N> tanh(vec<half, N> x) {
  return cast(tanh(cast(x, float{}), precision12{}), half{});
}

template <size_t N>
static vec<float, N> tanh(vec<float, N> x) {
  auto two = broadcast<N>(2.0f);
  // Clamp large x to avoid Inf/Inf = NaN.
  auto expm1_2x = approx_expm1(min(two * x, 80.0f));
  return expm1_2x / (expm1_2x + two);
}

template <size_t N>
static vec<double, N> tanh(vec<double, N> x) {
  auto two = broadcast<N>(2.0);
  // Clamp large x to avoid Inf/Inf = NaN.
  auto expm1_2x = approx_expm1(min(two * x, 300.0));
  return expm1_2x / (expm1_2x + two);
}

// ~2x faster than tanh(x), ~2x worse error (~5 ULPs vs. ~2 ULPs).
template <size_t N>
static vec<float, N> approx_tanh(vec<float, N> x) {
  static std::array<float, 5> P = {
      2.0879960871e-08f,
      2.5928242394e-05f,
      3.8165273145e-03f,
      1.3651061058e-01f,
      1.0000001192e+00f,
  };
  static std::array<float, 5> Q = {
      1.0818475857e-06f,
      3.8116905489e-04f,
      2.7097105980e-02f,
      4.6984484792e-01f,
      1.0000000000e+00f,
  };
  // When x is small, tanh(x) ~= x, and this avoids denormal numerical issues.
  constexpr float min_abs_x = 1e-12f;
  constexpr float max_abs_x = 7.9974925518035889f;

  auto x_clamped = max(min(x, max_abs_x), -max_abs_x);

  auto x2 = x_clamped * x_clamped;
  auto p_x = internal::eval_polynomial(P, x2) * x_clamped;
  auto q_x = internal::eval_polynomial(Q, x2);
  return select(abs(x_clamped) < broadcast<N>(min_abs_x), x, p_x / q_x);
}

template <size_t N>
static vec<half, N> approx_tanh(vec<half, N> x) {
  return tanh(x, precision12{});
}

namespace internal {

// Returns {y, k} where x is in [-pi, pi] and k is the quadrant such that
// k*pi + y = x.
// TODO: b/521359111 - Move this to a non-inline definition if it works for XLA.
inline std::pair<double, int64_t> payne_hanek(double x) {
  // This function is 100% AI generated code.
  if (!std::isfinite(x)) {
    return {std::numeric_limits<double>::quiet_NaN(), 0};
  }
  if (std::abs(x) <= 0.7853981633974483096) {
    return {x, 0};
  }

  static const uint32_t two_over_pi[] = {
      0x0,        0x28be60db, 0x24e44152, 0x27f09d5f, 0x11f534dd, 0x3036d8a5,
      0x1993c439, 0x107f945,  0x23abdebb, 0x31586dc9, 0x6e3a424,  0x374b8019,
      0x92eea09,  0x3464873f, 0x21deb1cb, 0x4a69cfb,  0x288235f5, 0xbaed121,
      0xe99c702,  0x1ad17df9, 0x13991d6,  0xe60d4ce,  0x1f49c845, 0x3e2ef7e4,
      0x283b1ff8, 0x25fff781, 0x1980fef2, 0x3c462d68, 0xa6d1f6d,  0xd9fb3c9,
      0x3cb09b74, 0x3d18fd9a, 0x1e5fea2d, 0x1d49eeb1, 0x3ebe5f17, 0x2cf41ce7,
      0x378a5292, 0x3a9afed7, 0x3b11f8d5, 0x3421580c, 0x3046fc7b, 0x1aeafc33,
      0x3bc209af, 0x10d876a7, 0x2391615e, 0x3986c219, 0x199855f1, 0x1281a102,
      0xdffd880,  0x135cc9cc, 0x10606155};

  static const uint32_t pi_over_two[] = {0x1,        0x2487ed51, 0x42d1846,
                                         0x26263314, 0x1701b839, 0x28948127};

  constexpr int radix = 30;
  constexpr int digits = 6;

  int sign = std::signbit(x) ? -1 : 1;
  double ax = std::abs(x);

  int exp;
  std::frexp(ax, &exp);
  int hi_bit = exp - 1;
  int index = (hi_bit >= 0) ? (hi_bit / 30) : ((hi_bit - 29) / 30);
  double scaled_x = std::ldexp(ax, -30 * index);

  uint32_t X[3] = {0, 0, 0};
  constexpr double tp_pradix = 1073741824.0;
  for (int i = 0; i < 3 && scaled_x != 0.0; ++i) {
    X[i] = static_cast<uint32_t>(scaled_x);
    scaled_x = (scaled_x - static_cast<double>(X[i])) * tp_pradix;
  }

  uint64_t result[digits + 2];
  for (int i = 0; i < (digits + 2); i++) {
    result[i] = 0;
    if (index + i - 0 >= 0)
      result[i] += uint64_t(two_over_pi[index + i - 0]) * uint64_t(X[0]);
    if (index + i - 1 >= 0)
      result[i] += uint64_t(two_over_pi[index + i - 1]) * uint64_t(X[1]);
    if (index + i - 2 >= 0)
      result[i] += uint64_t(two_over_pi[index + i - 2]) * uint64_t(X[2]);
  }

  for (int i = digits + 2 - 1; i > 0; i--) {
    uint64_t tmp = result[i] >> radix;
    result[i - 1] += tmp;
    result[i] -= (tmp << radix);
  }

  unsigned int N_val = static_cast<unsigned int>(result[0]);
  int r_sign = 1;
  if (result[1] > (uint64_t(1) << (radix - 1))) {
    for (int i = 1; i < (digits + 2); i++) {
      result[i] = (~(static_cast<unsigned int>(result[i])) & 0x3fffffff);
    }
    N_val += 1;
    r_sign = -1;
  }

  int ind = 1;
  for (int i = 1; i < (digits + 2); i++) {
    if (result[i] != 0) break;
    ind++;
  }

  uint64_t r_limbs[digits - 1];
  for (int i = 0; i < (digits - 1); i++) {
    r_limbs[i] = 0;
    for (int j = 0; j <= i; j++) {
      r_limbs[i] += (result[ind + i - j] * uint64_t(pi_over_two[j]));
    }
  }
  for (int i = (digits - 2); i > 0; i--) {
    uint64_t tmp = r_limbs[i] >> radix;
    r_limbs[i - 1] += tmp;
    r_limbs[i] -= (tmp << radix);
  }
  uint64_t tmp_top = r_limbs[0] >> radix;
  r_limbs[0] -= (tmp_top << radix);

  int res_index;
  uint32_t res_X[3];
  if (tmp_top != 0) {
    res_index = -ind + 1;
    res_X[0] = static_cast<uint32_t>(tmp_top);
    res_X[1] = static_cast<uint32_t>(r_limbs[0]);
    res_X[2] = static_cast<uint32_t>(r_limbs[1]);
  } else {
    res_index = -ind;
    res_X[0] = static_cast<uint32_t>(r_limbs[0]);
    res_X[1] = static_cast<uint32_t>(r_limbs[1]);
    res_X[2] = static_cast<uint32_t>(r_limbs[2]);
  }

  double y_val = 0.0;
  y_val += std::ldexp(static_cast<double>(res_X[0]), (res_index - 0) * radix);
  y_val += std::ldexp(static_cast<double>(res_X[1]), (res_index - 1) * radix);
  y_val += std::ldexp(static_cast<double>(res_X[2]), (res_index - 2) * radix);
  y_val = std::copysign(y_val, static_cast<double>(sign * r_sign));

  int64_t quadrant = ((sign * static_cast<int>(N_val)) % 4 + 4) % 4;
  return {y_val, quadrant};
}

inline std::pair<float, int32_t> payne_hanek(float x) {
  return payne_hanek(static_cast<double>(x));
}

template <typename Int, typename T>
YNN_NO_INLINE void range_reduce_large(T half_pi_max_x, T* x, Int* k,
                                      size_t n) {
  for (size_t i = 0; i < n; ++i) {
    T val = x[i];
    if (std::isinf(val)) {
      x[i] = std::numeric_limits<T>::quiet_NaN();
    } else if (std::abs(val) > half_pi_max_x) {
      std::tie(x[i], k[i]) = payne_hanek(val);
    }
  }
}

// Returns the range reduced `x` in [-pi/2, pi/2] such that sin(x) computes
// {sin(x), cos(x)}
//
// The constants `half_pi` split -pi/2 into a sum of increasingly precise parts:
// half_pi[0] ~= -pi/2
// half_pi[1] ~= -pi/2 - pi_2[0]
// half_pi[2] ~= -pi/2 - (pi_2[0] + pi_2[1])
// and so on.
template <typename Int, typename T, size_t N, size_t M>
YNN_ALWAYS_INLINE std::array<vec<T, N>, 2> range_reduce(vec<T, N> x,
                                                        const T (&half_pi)[M],
                                                        T half_pi_max_x) {
  vec<Int, N> k_sin{0};
  if (any(abs(x) > broadcast<N>(half_pi_max_x))) {
    // This slow path is for exceptionally large values.
    alignas(vec<T, N>) T x_lanes[N];
    alignas(vec<Int, N>) Int k_lanes[N];
    store_aligned(x_lanes, x);
    store_aligned(k_lanes, k_sin);
    range_reduce_large(half_pi_max_x, x_lanes, k_lanes, N);
    x = load_aligned(x_lanes, std::integral_constant<size_t, N>{});
    k_sin = load_aligned(k_lanes, std::integral_constant<size_t, N>{});
  }

  // See `round_small` for an explanation of this. We aren't using that helper
  // because we want to get the intermediate integer value for use below.
  const auto magic =
      broadcast<N>(static_cast<T>(1.5f * (1ull << mantissa_bits(T{}))));

  // Find the integer k such that x = k*pi/2 + x' and x' is in [-pi/4, pi/4].
  constexpr T pi = 3.141592653589793238462643383279502884;
  constexpr T two_over_pi = 2.0 / pi;
  auto k = multiply_add(x, broadcast<N>(two_over_pi), magic);
  k_sin += bit_cast<vec<Int, N>>(k);
  k -= magic;

  // Use the high precision value of half_pi to compute x in [-pi/4, pi/4]
  for (T i : half_pi) {
    x = multiply_add(k, broadcast<N>(i), x);
  }

  auto zero = broadcast<N>(static_cast<Int>(0));
  auto one = broadcast<N>(static_cast<Int>(1));
  auto two = broadcast<N>(static_cast<Int>(2));

  auto mirror_x = broadcast<N>(static_cast<T>(pi / 2)) - abs(x);

  auto x_sin = select((k_sin & one) == zero, x, mirror_x);
  x_sin = select((k_sin & two) == zero, x_sin, -x_sin);

  // cos(x) = sin(x + pi/2), we can implement this by adding one quadrant to k
  // if we want cos(x).
  auto k_cos = k_sin + one;
  auto x_cos = select((k_cos & one) == zero, x, mirror_x);
  x_cos = select((k_cos & two) == zero, x_cos, -x_cos);
  return {{x_sin, x_cos}};
}

// sin(x) ~= x*P(x^2)
template <typename T, size_t N, typename P>
YNN_ALWAYS_INLINE vec<T, N> sin_impl(vec<T, N> x, const P& p) {
  auto x2 = x * x;
  return eval_polynomial(p, x2) * x;
}

// TODO: b/515053903 - If we know we are going to compute sin and cos both, we
// can do better than this, I think the trick would be to have both a sin and
// cos polynomial for the region around where these functions are zero, and
// select the appropriate one for x.
template <size_t N>
YNN_ALWAYS_INLINE static std::array<vec<float, N>, 2> sincos(vec<float, N> x) {
  constexpr float half_pi[] = {
#ifdef YNN_HAVE_FMA
      -1.57079637e+00f,
      4.37113883e-08f,
      1.71512451e-15f,
#else
      -1.57031250e+00f,
      -4.83751297e-04f,
      -7.54953362e-08f,
      -2.56328292e-12f,
      -6.12574227e-17f,
#endif
  };
#ifdef YNN_HAVE_FMA
  constexpr float half_pi_max_x = 1e6f;
#else
  constexpr float half_pi_max_x = 1e4f;
#endif
  auto x_sin_cos = range_reduce<int32_t>(x, half_pi, half_pi_max_x);

  std::array<float, 5> P = {
      2.6052248359e-06f,
      -1.9809075457e-04f,
      8.3330506459e-03f,
      -1.6666658223e-01f,
      1.0000000000e+00f,
  };
  return {{
      internal::sin_impl(x_sin_cos[0], P),
      internal::sin_impl(x_sin_cos[1], P),
  }};
}

template <size_t N>
YNN_ALWAYS_INLINE static std::array<vec<double, N>, 2> sincos(
    vec<double, N> x) {
  constexpr double half_pi[] = {
#ifdef YNN_HAVE_FMA
      -1.5707963267948966e+00,
      -6.1232339957367660e-17,
      1.4973849048591698e-33,
#else
      -1.5707963258028030e+00,
      -9.9209357395935172e-10,
      -5.7211887096635749e-18,
      -1.6446256892965207e-26,
      -4.3359050802648101e-35,
#endif
  };
#ifdef YNN_HAVE_FMA
  constexpr double half_pi_max_x = 1e12;
#else
  constexpr double half_pi_max_x = 1e7;
#endif
  auto x_sin_cos = range_reduce<int64_t>(x, half_pi, half_pi_max_x);

  std::array<double, 9> P = {
      2.765834900803161893e-15,
      -7.650022465844408508e-13,
      1.605934858160708274e-10,
      -2.505211878738542593e-08,
      2.755731940097233417e-06,
      -1.984126984283516356e-04,
      8.333333333339692714e-03,
      -1.666666666666674068e-01,
      1.000000000000000000e+00,
  };
  return {{
      internal::sin_impl(x_sin_cos[0], P),
      internal::sin_impl(x_sin_cos[1], P),
  }};
}

}  // namespace internal

template <typename T, size_t N>
static vec<T, N> sin(vec<T, N> x) {
  return internal::sincos(x)[0];
}

template <typename T, size_t N>
static vec<T, N> cos(vec<T, N> x) {
  return internal::sincos(x)[1];
}

template <typename T, size_t N>
static vec<T, N> tan(vec<T, N> x) {
  auto sincos = internal::sincos(x);
  return sincos[0] / sincos[1];
}

namespace internal {

// Preserves the mask type across `&` / `|` when masks are narrow integer
// typedefs such as AVX-512 `__mmask8` or `__mmask16` (which C++ promotes to
// `int`).
template <typename M>
YNN_ALWAYS_INLINE M mask_and(M a, M b) {
  return static_cast<M>(a & b);
}

template <typename M>
YNN_ALWAYS_INLINE M mask_or(M a, M b) {
  return static_cast<M>(a | b);
}

template <typename T, size_t N>
YNN_ALWAYS_INLINE std::pair<vec<T, N>, vec<T, N>> fast_two_sum(vec<T, N> a,
                                                               vec<T, N> b) {
  auto s = a + b;
  auto e = (a - s) + b;
  return {s, e};
}

template <typename T, size_t N>
YNN_ALWAYS_INLINE std::pair<vec<T, N>, vec<T, N>> two_sum(vec<T, N> a,
                                                          vec<T, N> b) {
  auto s = a + b;
  auto v = s - a;
  auto e = (a - (s - v)) + (b - v);
  return {s, e};
}

template <typename T, size_t N>
YNN_ALWAYS_INLINE std::pair<vec<T, N>, vec<T, N>> two_prod(vec<T, N> a,
                                                           vec<T, N> b) {
#ifdef YNN_HAVE_FMA
  auto p = a * b;
  auto e = fma(a, b, -p);
  return {p, e};
#else
  constexpr int shift = (mantissa_bits(T{}) + 2) / 2;
  const auto split = broadcast<N>(static_cast<T>((1ull << shift) + 1ull));
  auto ca = a * split;
  auto a_hi = ca - (ca - a);
  auto a_lo = a - a_hi;
  auto cb = b * split;
  auto b_hi = cb - (cb - b);
  auto b_lo = b - b_hi;
  auto p = a * b;
  auto e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
  return {p, e};
#endif
}

// Computes log2(m) as (hi, lo) for m in [sqrt(2)/2, sqrt(2)] via
// u = (m - 1) / (m + 1).
template <size_t N>
YNN_ALWAYS_INLINE std::pair<vec<float, N>, vec<float, N>> log2_mantissa_dd(
    vec<float, N> m) {
  auto one = broadcast<N>(1.0f);
  auto n = m - one;
  auto d = fast_two_sum(one, m);
  auto inv_d = one / d.first;
  auto u_hi = n * inv_d;
  auto prod = two_prod(u_hi, d.first);
  auto u_lo = (((n - prod.first) - prod.second) - u_hi * d.second) * inv_d;
  auto u = fast_two_sum(u_hi, u_lo);
  u_hi = u.first;
  u_lo = u.second;

  auto u2 = u_hi * u_hi;
  constexpr std::array<float, 4> P = {
      2.7584844828e-01f,
      3.2034704089e-01f,
      4.1220006347e-01f,
      5.7707804441e-01f,
  };
  auto p = eval_polynomial(P, u2);

  constexpr float c3_hi = 9.6179670095e-01f;
  constexpr float c3_lo = -7.0284618126e-09f;
  constexpr float c1_hi = 2.8853900433e+00f;
  constexpr float c1_lo = 3.8519260670e-08f;

  auto u2_dd = two_prod(u_hi, u_hi);
  auto u3_dd = two_prod(u2_dd.first, u_hi);
  auto u3_lo =
      multiply_add(u2_dd.first, broadcast<N>(3.0f) * u_lo,
                   multiply_add(u2_dd.second, u_hi, u3_dd.second));

  auto poly_hi = multiply_add(p, u2 * u3_dd.first,
                              broadcast<N>(c3_lo) * u3_dd.first);
  auto t3 = two_prod(broadcast<N>(c3_hi), u3_dd.first);
  auto tail = (t3.second + broadcast<N>(c3_hi) * u3_lo) + poly_hi;

  auto t1 = two_prod(broadcast<N>(c1_hi), u_hi);
  auto lo = t1.second +
            multiply_add(broadcast<N>(c1_hi), u_lo,
                         broadcast<N>(c1_lo) * u_hi) +
            tail;
  auto s = fast_two_sum(t1.first, t3.first);
  return fast_two_sum(s.first, s.second + lo);
}

template <size_t N>
YNN_ALWAYS_INLINE std::pair<vec<double, N>, vec<double, N>> log2_mantissa_dd(
    vec<double, N> m) {
  auto one = broadcast<N>(1.0);
  auto n = m - one;
  auto d = fast_two_sum(one, m);
  auto inv_d = one / d.first;
  auto u_hi = n * inv_d;
  auto prod = two_prod(u_hi, d.first);
  auto u_lo = (((n - prod.first) - prod.second) - u_hi * d.second) * inv_d;
  auto u = fast_two_sum(u_hi, u_lo);
  u_hi = u.first;
  u_lo = u.second;

  auto u2 = u_hi * u_hi;
  constexpr std::array<double, 9> P = {
      1.5526704458257392649e-01, 1.5085312670504313903e-01,
      1.6975921991934467270e-01, 1.9235880810769975802e-01,
      2.2195308864344373556e-01, 2.6230818922137755234e-01,
      3.2059889797541468726e-01, 4.1219858311113227733e-01,
      5.7707801635558531039e-01,
  };
  auto p = eval_polynomial(P, u2);

  constexpr double c3_hi = 9.61796693925975554e-01;
  constexpr double c3_lo = 5.05776166481259068e-17;
  constexpr double c1_hi = 2.88539008177792677e+00;
  constexpr double c1_lo = 4.07105474818620662e-17;

  auto u2_dd = two_prod(u_hi, u_hi);
  auto u3_dd = two_prod(u2_dd.first, u_hi);
  auto u3_lo =
      multiply_add(u2_dd.first, broadcast<N>(3.0) * u_lo,
                   multiply_add(u2_dd.second, u_hi, u3_dd.second));

  auto u5_dd = two_prod(u3_dd.first, u2_dd.first);
  auto u5_lo =
      u5_dd.second + u3_dd.first * u2_dd.second + u3_lo * u2_dd.first;
  auto t5 = two_prod(p, u5_dd.first);
  auto poly_tail =
      t5.second + p * u5_lo + broadcast<N>(c3_lo) * u3_dd.first;

  auto t3 = two_prod(broadcast<N>(c3_hi), u3_dd.first);
  auto s35 = fast_two_sum(t3.first, t5.first);
  auto tail35 =
      s35.second + (t3.second + broadcast<N>(c3_hi) * u3_lo) + poly_tail;

  auto t1 = two_prod(broadcast<N>(c1_hi), u_hi);
  auto s = fast_two_sum(t1.first, s35.first);
  auto lo = s.second +
            (t1.second + multiply_add(broadcast<N>(c1_hi), u_lo,
                                      broadcast<N>(c1_lo) * u_hi)) +
            tail35;
  return fast_two_sum(s.first, lo);
}

template <size_t N>
YNN_ALWAYS_INLINE vec<float, N> exp2_dd(vec<float, N> z_hi,
                                        vec<float, N> z_lo) {
  auto zero = broadcast<N>(0.0f);
  auto min_z = broadcast<N>(-152.0f);
  auto max_z = broadcast<N>(129.0f);
  auto z_nan = isnan(z_hi);
  auto z_clamped = select(z_nan, zero, min(max(z_hi, min_z), max_z));
  auto k = round_small(z_clamped);
  auto in_range = mask_and(z_hi >= min_z, z_hi <= max_z);
  auto r_hi = select(in_range, z_clamped - k, zero);
  z_lo = select(in_range, z_lo, zero);
  auto r = r_hi + z_lo;

  constexpr float ln2_hi = 6.9314718246e-01f;
  constexpr float ln2_lo = -1.9046542121e-09f;
  constexpr std::array<float, 5> P = {
      1.5444883320e-04f, 1.3381302124e-03f, 9.6181035042e-03f,
      5.5503811687e-02f, 2.4022650719e-01f,
  };
  auto p = eval_polynomial(P, r);

  auto rl = two_prod(r_hi, broadcast<N>(ln2_hi));
  auto tail = rl.second + r_hi * broadcast<N>(ln2_lo) +
              z_lo * broadcast<N>(ln2_hi) + (r * r) * p;
  auto two_r = broadcast<N>(1.0f) + (rl.first + tail);

  auto k1 = min(max(k, broadcast<N>(-126.0f)), broadcast<N>(127.0f));
  auto k2 = k - k1;
  return select(z_nan, z_hi, (two_r * exp2_round(k2)) * exp2_round(k1));
}

template <size_t N>
YNN_ALWAYS_INLINE vec<double, N> exp2_dd(vec<double, N> z_hi,
                                         vec<double, N> z_lo) {
  auto zero = broadcast<N>(0.0);
  auto min_z = broadcast<N>(-1077.0);
  auto max_z = broadcast<N>(1025.0);
  auto z_nan = isnan(z_hi);
  auto z_clamped = select(z_nan, zero, min(max(z_hi, min_z), max_z));
  auto k = round_small(z_clamped);
  auto in_range = mask_and(z_hi >= min_z, z_hi <= max_z);
  auto r_hi = select(in_range, z_clamped - k, zero);
  z_lo = select(in_range, z_lo, zero);
  auto r = r_hi + z_lo;

  constexpr double ln2_hi = 6.9314718055994528623e-01;
  constexpr double ln2_lo = 2.3190468138462995584e-17;
  constexpr std::array<double, 10> P = {
      4.4541034105870399950e-10, 7.0709778665081382545e-09,
      1.0178067267449427280e-07, 1.3215451633221433605e-06,
      1.5252733820795802658e-05, 1.5403530424776528535e-04,
      1.3333558146423213093e-03, 9.6181291076186652828e-03,
      5.5504108664821583119e-02, 2.4022650695910074958e-01,
  };
  auto p = eval_polynomial(P, r);

  auto rl = two_prod(r_hi, broadcast<N>(ln2_hi));
  auto tail = rl.second + r_hi * broadcast<N>(ln2_lo) +
              z_lo * broadcast<N>(ln2_hi) + (r * r) * p;
  auto one_plus = fast_two_sum(broadcast<N>(1.0), rl.first);
  auto two_r = one_plus.first + (one_plus.second + tail);

  auto k1 = min(max(k, broadcast<N>(-1022.0)), broadcast<N>(1023.0));
  auto k2 = k - k1;
  return select(z_nan, z_hi, (two_r * exp2_round(k2)) * exp2_round(k1));
}

template <typename Int, typename T, size_t N>
static vec<T, N> pow_impl(vec<T, N> x, vec<T, N> y) {
  constexpr int kMantBits = mantissa_bits(T{});
  constexpr T kScaleUp = sizeof(T) == 4 ? 0x1p+24f : 0x1p+53;
  constexpr T kScaleExp = sizeof(T) == 4 ? 24.0f : 53.0;
  constexpr T kMaxAbsY = sizeof(T) == 4 ? 0x1p+33f : 0x1p+65;
  constexpr T kSqrt2 = static_cast<T>(1.41421356237309504880);

  auto zero = broadcast<N>(T{0});
  auto one = broadcast<N>(T{1});
  auto half = broadcast<N>(T{0.5});
  auto inf = broadcast<N>(std::numeric_limits<T>::infinity());
  auto nan = broadcast<N>(std::numeric_limits<T>::quiet_NaN());
  auto smallest_normal = broadcast<N>(std::numeric_limits<T>::min());

  auto ax = abs(x);
  auto ay = abs(y);

  // Classify integer and odd-integer exponents in floating point so SSE2 (no
  // 64-bit integer compare or roundps/roundpd) needs no integer SIMD ops.
  auto magic_int = broadcast<N>(static_cast<T>(1ull << kMantBits));
  auto two_to_p = broadcast<N>(static_cast<T>(2ull << kMantBits));
  auto ay_rint = (ay + magic_int) - magic_int;
  auto is_y_int =
      mask_and(isfinite(y), mask_or(ay >= magic_int, ay == ay_rint));
  auto hy = ay * half;
  auto hy_rint = (hy + magic_int) - magic_int;
  auto is_y_odd_int =
      mask_and(mask_and(is_y_int, ay < two_to_p), hy != hy_rint);

  // Normalize subnormal |x| when DAZ is disabled; under DAZ, `x == zero`
  // below already selects the signed-zero base path via floating-point compare.
  auto is_tiny = ax < smallest_normal;
  auto ax_norm = select(is_tiny, ax * broadcast<N>(kScaleUp), ax);
  auto safe_ax =
      select(mask_and(ax_norm > zero, ax_norm < inf), ax_norm, one);
  auto e =
      floor_log2(safe_ax) - select(is_tiny, broadcast<N>(kScaleExp), zero);

  auto mant_mask = broadcast<N>(mantissa_mask(T{}));
  auto one_bits = bit_cast<vec<Int, N>>(one);
  auto m_bits = (bit_cast<vec<Int, N>>(safe_ax) & mant_mask) | one_bits;
  auto m = bit_cast<vec<T, N>>(m_bits);
  auto large_m = m > broadcast<N>(kSqrt2);
  e = select(large_m, e + one, e);
  m = select(large_m, m * half, m);

  auto log2_m = log2_mantissa_dd(m);
  auto log2_x = two_sum(e, log2_m.first);
  log2_x = fast_two_sum(log2_x.first, log2_x.second + log2_m.second);

  auto y_clamped =
      min(max(y, broadcast<N>(-kMaxAbsY)), broadcast<N>(kMaxAbsY));
  auto z = two_prod(y_clamped, log2_x.first);
  z = fast_two_sum(z.first, multiply_add(y_clamped, log2_x.second, z.second));

  auto result = exp2_dd(z.first, z.second);

  auto x_lt_zero = x < zero;
  auto neg_x_res =
      select(is_y_int, select(is_y_odd_int, copysign(result, x), result), nan);
  result = select(x_lt_zero, neg_x_res, result);

  auto y_gt_zero = y > zero;
  auto inf_mag = select(y_gt_zero, inf, zero);
  result = select(ax == inf,
                  select(mask_and(x_lt_zero, is_y_odd_int),
                         copysign(inf_mag, x), inf_mag),
                  result);

  auto zero_mag = select(y_gt_zero, zero, inf);
  result = select(x == zero,
                  select(is_y_odd_int, copysign(zero_mag, x), zero_mag),
                  result);

  auto y_inf_mag = select(
      ax > one, select(y_gt_zero, inf, zero), select(y_gt_zero, zero, inf));
  result = select(ay == inf, select(ax == one, one, y_inf_mag), result);

  // IEEE 754-2008: pow(+1, qNaN) == 1 and pow(qNaN, +-0) == 1, whereas sNaN
  // (quiet bit == 0, i.e. < 1.5 when given exponent 0) propagates qNaN.
  auto one_point_five = broadcast<N>(T{1.5});
  auto x_snan = mask_and(
      isnan(x),
      bit_cast<vec<T, N>>((bit_cast<vec<Int, N>>(x) & mant_mask) | one_bits) <
          one_point_five);
  auto y_snan = mask_and(
      isnan(y),
      bit_cast<vec<T, N>>((bit_cast<vec<Int, N>>(y) & mant_mask) | one_bits) <
          one_point_five);

  result = select(mask_or(isnan(x), isnan(y)), nan, result);
  result = select(mask_or(x == one, y == zero), one, result);
  result = select(mask_or(x_snan, y_snan), nan, result);
  return result;
}

}  // namespace internal

template <size_t N>
static vec<float, N> pow(vec<float, N> x, vec<float, N> y) {
  return internal::pow_impl<int32_t>(x, y);
}

template <size_t N>
static vec<double, N> pow(vec<double, N> x, vec<double, N> y) {
  return internal::pow_impl<int64_t>(x, y);
}

template <size_t N>
static vec<float, N> cbrt(vec<float, N> x) {
  using f32x = vec<float, N>;
  using s32x = vec<int32_t, N>;

  const f32x zero(0.0f);
  const f32x one(1.0f);
  const f32x neg_one(-1.0f);
  const s32x exp_mask(0x7F800000);
  const s32x mantissa_mask(0x007FFFFF);
  const s32x one_bits = bit_cast<s32x>(one);
  const s32x c256_bits = bit_cast<s32x>(f32x(256.0f));
  const f32x inf = bit_cast<f32x>(exp_mask);
  const f32x magic_exp(8388863.0f);  // 2^23 + 127 + 128.
  const f32x neg_third(-1.0f / 3.0f);
  const f32x neg_two_thirds(-2.0f / 3.0f);

  const f32x ax = abs(x);
  const s32x ax_bits = bit_cast<s32x>(ax);
  const f32x exp_f = bit_cast<f32x>(ax_bits & exp_mask);

  // Scale subnormals by 2^126 using bit-OR + sub so FTZ/DAZ never flushes.
  const auto is_sub = exp_f == zero;
  const f32x xs_sub = bit_cast<f32x>(ax_bits | one_bits) - one;
  const f32x xs = select(is_sub, xs_sub, ax);

  const s32x xs_bits = bit_cast<s32x>(xs);
  const f32x eb = bit_cast<f32x>(((xs_bits & exp_mask) >> 8) | c256_bits);
  const f32x m = bit_cast<f32x>((xs_bits & mantissa_mask) | one_bits);

  const f32x pow2_bits = multiply_add(eb, neg_third, magic_exp);
  const f32x pow2_nq = bit_cast<f32x>(bit_cast<s32x>(pow2_bits) << 23);
  const f32x q_biased = magic_exp - pow2_bits;
  const f32x rb = multiply_add(f32x(-3.0f), q_biased, eb);

  // Exact quadratic interpolation of 2^(-(rb + 1) / 3) on rb in {-1, 0, 1}.
  const f32x r_rem = multiply_add(
      rb,
      multiply_add(rb, f32x(0.0212797364896185f), f32x(-0.1850197375262817f)),
      f32x(0.7937005259840998f));

  // Degree-2 Chebyshev seed for m^(-1/3) on [1, 2).
  const f32x r_m = multiply_add(
      m, multiply_add(m, f32x(0.0912611689f), f32x(-0.4768420564f)),
      f32x(1.3835059193f));

  f32x r = (pow2_nq * r_m) * r_rem;

  // 1 residual Newton-Raphson step for r ~= xs^(-1/3).
  const f32x err1 = multiply_add(xs * r, r * r, neg_one);
  r = multiply_add(r * neg_third, err1, r);

  // Residual finalizer for y ~= xs^(1/3).
  const f32x y0 = (r * r) * xs;
  const f32x err2 = multiply_add(y0, r, neg_one);
  f32x y = multiply_add(y0 * neg_two_thirds, err2, y0);

  const f32x sub_unscale = bit_cast<f32x>(s32x(0x2A800000));  // 2^-42.
  y = y * select(is_sub, sub_unscale, one);

  // Preserve +/-0, +/-Inf, and NaN.
  const auto is_special = internal::mask_or(xs == zero, exp_f == inf);
  y = select(is_special, ax, y);
  return copysign(y, x);
}

}  // namespace simd

}  // namespace ynn

#endif  // THIRD_PARTY_XNNPACK_YNNPACK_BASE_SIMD_TARGET_INDEPENDENT_INC_
