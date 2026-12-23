// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_YNNPACK_BASE_SIMD_VEC_H_
#define XNNPACK_YNNPACK_BASE_SIMD_VEC_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/base.h"

namespace ynn {

namespace simd {

// A type tag indicating a vector of N zeros.
template <size_t N_>
struct zeros {
  static constexpr std::integral_constant<size_t, N_> N = {};
};

// A type tag indicating a vector of N lanes of undefined value.
template <size_t N_>
struct undef {
  static constexpr std::integral_constant<size_t, N_> N = {};
};

// The idea here is to provide the minimal wrappers around various platform
// specific intrinsics that allow overloading behavior based on type and vector
// length. For example, suppose you want to implement the following generic
// function.
//
//   template <typename T>
//   T f(T x) {
//     return g(x, 2);
//   }
//
// With x86 intrinsics, it is not possible to implement `g` for overloaded types
// because x86 intrinsics use `__mXYZi` for all integer types. And even if it
// did offer overloadable types like ARM, ARM's intrinsics are not overloads
// either, so it requires making wrappers for every operation that are
// (statically) dispatched based on types.
//
// This set of headers is intended to be those wrappers for basic operations:
// load, store, and basic arithmetic. If an operation is needed in multiple
// places, it may make sense to promote it to be a globally visible wrapper
// here.

// This represents a vector of N elements of type T. By default, it is
// implemented by splitting into two halves of N/2 elements each. The recursive
// nature of this implementation enables users of this type to write SIMD code
// that is portable to many SIMD instruction sets.
template <typename T, size_t N_>
struct vec {
  static constexpr std::integral_constant<size_t, N_> N = {};
  using subvec = vec<T, N_ / 2>;
  using value_type = typename subvec::value_type;

  subvec v[2];

  vec() = default;
  YNN_ALWAYS_INLINE vec(value_type x) : v{subvec{x}, subvec{x}} {}  // NOLINT
  YNN_ALWAYS_INLINE vec(subvec v0, subvec v1) : v{v0, v1} {}

  YNN_ALWAYS_INLINE subvec& operator[](size_t i) { return v[i]; }
  YNN_ALWAYS_INLINE const subvec& operator[](size_t i) const { return v[i]; }
};

template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N / 2>& lo(vec<T, N>& x) {
  return x.v[0];
}

template <typename T, size_t N>
YNN_ALWAYS_INLINE const vec<T, N / 2>& lo(const vec<T, N>& x) {
  return x.v[0];
}

template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N / 2>& hi(vec<T, N>& x) {
  return x.v[1];
}

template <typename T, size_t N>
YNN_ALWAYS_INLINE const vec<T, N / 2>& hi(const vec<T, N>& x) {
  return x.v[1];
}

template <size_t N, typename T>
YNN_ALWAYS_INLINE vec<T, N> broadcast(T x) {
  return vec<T, N>{x};
}

// Load `n` elements of `T` from `ptr`. Values not loaded from `ptr` are taken
// from `src` instead. When `n` is the constant value `N`, the value from
// `src` is unused.
template <typename T, size_t N>
vec<T, N> load(const T* ptr, std::integral_constant<size_t, N> n,
               vec<T, N> = {});
template <typename T, size_t N>
vec<T, N> load(const T* ptr, std::integral_constant<size_t, N> n, zeros<N>);
template <typename T, size_t N>
vec<T, N> load(const T* ptr, std::integral_constant<size_t, N> n, undef<N>);
template <typename T, size_t N>
vec<T, N> load_aligned(const T* ptr, std::integral_constant<size_t, N> n,
                       vec<T, N> = {});
template <typename T, size_t N>
vec<T, N> load(const T* ptr, size_t n, vec<T, N> src);
template <typename T, size_t N>
vec<T, N> load(const T* ptr, size_t n, zeros<N>);
template <typename T, size_t N>
vec<T, N> load(const T* ptr, size_t n, undef<N>);

// Store `N` elements of `T` to `ptr`.
template <typename T, size_t N>
void store(T* ptr, vec<T, N> value, std::integral_constant<size_t, N> n = {});
template <typename T, size_t N>
void store_aligned(T* ptr, vec<T, N> value,
                   std::integral_constant<size_t, N> n = {});
template <typename T, size_t N>
void store(T* ptr, vec<T, N> value, size_t n);

// Arithmetic operators.
template <typename T, size_t N>
vec<T, N> operator+(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> operator-(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> operator*(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> min(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> max(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> min_no_nan(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> max_no_nan(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> floor(vec<T, N> a);
template <typename T, size_t N>
vec<T, N> floor_log2(vec<T, N> a);
// This function is permitted to use any rounding mode.
template <typename T, size_t N>
vec<T, N> exp2_round(vec<T, N> a);
template <typename T, size_t N>
vec<T, N> ceil(vec<T, N> a);
template <typename T, size_t N>
vec<T, N> round(vec<T, N> a);
template <typename T, size_t N>
vec<T, N> sqrt(vec<T, N> a);
template <typename T, size_t N>
vec<T, N> abs(vec<T, N> a);
template <typename T, size_t N>
vec<T, N> copysign(vec<T, N> mag, vec<T, N> sgn);
template <typename T, size_t N>
vec<T, N> add_sat(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> sub_sat(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
vec<T, N> operator<<(vec<T, N> a, int b);
template <typename T, size_t N>
vec<T, N> operator>>(vec<T, N> a, int b);

// Condition vectors are typed differently depending on the implementation. They
// should be assigned to `auto` declarations, or just used directly without
// assignment. `select` is the only operation that can consume comparison and
// boolean logic operations.
template <typename T, size_t N>
auto operator==(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
auto operator!=(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
auto operator<(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
auto operator<=(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
auto operator>(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
auto operator>=(vec<T, N> a, vec<T, N> b);
template <typename T, size_t N>
auto isinf(vec<T, N> a);
template <typename T, size_t N>
auto isnan(vec<T, N> a);
template <typename T, size_t N>
auto isfinite(vec<T, N> a);

template <typename T, size_t N, typename M>
vec<T, N> select(M cond, vec<T, N> a, vec<T, N> b);

template <int Index, typename T, size_t N, typename SliceN>
auto extract(vec<T, N>, SliceN);

template <typename To, typename From, size_t N>
YNN_ALWAYS_INLINE vec<To, N> cast(vec<From, N> from) {
  return cast(from, To{});
}

template <typename To, typename From, size_t N>
vec<To, N> cast(vec<From, N> from, To);

template <typename T, size_t N>
YNN_ALWAYS_INLINE vec<T, N> cast(vec<T, N> from, T) {
  return from;
}

// horizontal_sum must be numerically equivalent to slicing the vector in half,
// adding the halves, and repeating until the result is a scalar.
template <typename T, size_t N>
T horizontal_sum(vec<T, N> x);
template <typename T, size_t N>
T horizontal_min(vec<T, N> x);
template <typename T, size_t N>
T horizontal_max(vec<T, N> x);

namespace internal {

template <typename T, size_t N>
static vec<T, N> partial_load_memcpy(const T* ptr, size_t n, vec<T, N> src) {
  assert(n <= N);
  memcpy(&src, ptr, sizeof(T) * n);
  return src;
}

template <typename T, size_t N>
static void partial_store_memcpy(T* ptr, vec<T, N> value, size_t n) {
  assert(n <= N);
  memcpy(ptr, &value, sizeof(T) * n);
}

}  // namespace internal

// Here we provide a scalar implementation of `vec` above.
template <typename T>
struct vec<T, 1> {
  static constexpr std::integral_constant<size_t, 1> N = {};
  using value_type = T;

  T v;

  vec() = default;
  YNN_ALWAYS_INLINE explicit vec(value_type x) : v{x} {}
};

template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> load(const T* ptr,
                                 std::integral_constant<size_t, 1> n,
                                 vec<T, 1> = {}) {
  return vec<T, 1>{*ptr};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> load_aligned(const T* ptr,
                                         std::integral_constant<size_t, 1> n,
                                         vec<T, 1> = {}) {
  return vec<T, 1>{*ptr};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> load(const T* ptr, size_t n, vec<T, 1> src) {
  assert(n <= 1);
  return n ? vec<T, 1>{*ptr} : src;
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> load(const T* ptr, size_t n, zeros<1>) {
  assert(n <= 1);
  return vec<T, 1>{n ? *ptr : T{0}};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> load(const T* ptr, size_t n, undef<1>) {
  assert(n <= 1);
  return vec<T, 1>{n ? *ptr : T{0}};
}

template <typename T>
YNN_ALWAYS_INLINE void store(T* ptr, vec<T, 1> value,
                             std::integral_constant<size_t, 1> n = {}) {
  *ptr = value.v;
}
template <typename T>
YNN_ALWAYS_INLINE void store_aligned(T* ptr, vec<T, 1> value,
                                     std::integral_constant<size_t, 1> n = {}) {
  *ptr = value.v;
}
template <typename T>
YNN_ALWAYS_INLINE void store(T* ptr, vec<T, 1> value, size_t n) {
  assert(n <= 1);
  if (n) *ptr = value.v;
}

// Arithmetic that avoids triggering ubsan checks for signed integer overflow.
template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
inline T add_no_overflow(T a, T b) {
  using U =
      std::conditional_t<sizeof(T) <= sizeof(uint32_t), uint32_t, uint64_t>;
  return static_cast<T>(static_cast<U>(a) + static_cast<U>(b));
}
template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
inline T sub_no_overflow(T a, T b) {
  using U =
      std::conditional_t<sizeof(T) <= sizeof(uint32_t), uint32_t, uint64_t>;
  return static_cast<T>(static_cast<U>(a) - static_cast<U>(b));
}
template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
inline T mul_no_overflow(T a, T b) {
  using U =
      std::conditional_t<sizeof(T) <= sizeof(uint32_t), uint32_t, uint64_t>;
  return static_cast<T>(static_cast<U>(a) * static_cast<U>(b));
}

// Overloads of the above to allow template code to work with floats too.
inline float add_no_overflow(float a, float b) {
  return a + b;
}
inline float sub_no_overflow(float a, float b) {
  return a - b;
}
inline float mul_no_overflow(float a, float b) {
  return a * b;
}

inline double add_no_overflow(double a, double b) { return a + b; }
inline double sub_no_overflow(double a, double b) { return a - b; }
inline double mul_no_overflow(double a, double b) { return a * b; }

template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator+(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{static_cast<T>(add_no_overflow(a.v, b.v))};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator-(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{static_cast<T>(sub_no_overflow(a.v, b.v))};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator*(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{static_cast<T>(mul_no_overflow(a.v, b.v))};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator/(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{static_cast<T>(a.v / b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator-(vec<T, 1> a) {
  if constexpr (std::is_floating_point_v<T>) {
    return vec<T, 1>{-a.v};
  } else if constexpr (std::is_unsigned_v<T>) {
    return vec<T, 1>{static_cast<T>(T{0} - a.v)};
  } else {
    return vec<T, 1>{static_cast<T>(sub_no_overflow(T{0}, a.v))};
  }
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> fma(vec<T, 1> a, vec<T, 1> b, vec<T, 1> acc) {
  return vec<T, 1>{std::fma(a.v, b.v, acc.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> min(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{ynn::min(a.v, b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> max(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{ynn::max(a.v, b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> min_no_nan(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{ynn::min_no_nan(a.v, b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> max_no_nan(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{ynn::max_no_nan(a.v, b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> floor(vec<T, 1> a) {
  return vec<T, 1>{std::floor(a.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> ceil(vec<T, 1> a) {
  return vec<T, 1>{std::ceil(a.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> round(vec<T, 1> a) {
  return vec<T, 1>{std::nearbyint(a.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> sqrt(vec<T, 1> a) {
  return vec<T, 1>{std::sqrt(a.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> abs(vec<T, 1> a) {
  return vec<T, 1>{std::abs(a.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> copysign(vec<T, 1> mag, vec<T, 1> sgn) {
  using std::copysign;
  return vec<T, 1>{static_cast<T>(copysign(mag.v, sgn.v))};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> add_sat(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{add_sat(a.v, b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> sub_sat(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{sub_sat(a.v, b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> floor_log2(vec<T, 1> a) {
  return vec<T, 1>{ynn::floor_log2(a.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> exp2_round(vec<T, 1> a) {
  return vec<T, 1>{ynn::exp2_round(a.v)};
}

template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> cast(vec<T, 1> from, T) {
  return from;
}

template <typename To, typename From>
YNN_ALWAYS_INLINE vec<To, 1> cast(vec<From, 1> from, To) {
  return vec<To, 1>{ynn::cast<To>(from.v)};
}

template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator&(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{static_cast<T>(a.v & b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator|(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{static_cast<T>(a.v | b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator^(vec<T, 1> a, vec<T, 1> b) {
  return vec<T, 1>{static_cast<T>(a.v ^ b.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator~(vec<T, 1> a) {
  return vec<T, 1>{static_cast<T>(~a.v)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator<<(vec<T, 1> a, int bits) {
  return vec<T, 1>{static_cast<T>(a.v << bits)};
}
template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> operator>>(vec<T, 1> a, int bits) {
  return vec<T, 1>{static_cast<T>(a.v >> bits)};
}

template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> isinf(vec<T, 1> a) {
  return vec<bool, 1>{static_cast<bool>(ynn::isinf(a.v))};
}
template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> isnan(vec<T, 1> a) {
  return vec<bool, 1>{static_cast<bool>(ynn::isnan(a.v))};
}
template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> isfinite(vec<T, 1> a) {
  return vec<bool, 1>{static_cast<bool>(ynn::isfinite(a.v))};
}

template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> operator==(vec<T, 1> a, vec<T, 1> b) {
  return vec<bool, 1>{a.v == b.v};
}
template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> operator!=(vec<T, 1> a, vec<T, 1> b) {
  return vec<bool, 1>{a.v != b.v};
}
template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> operator<(vec<T, 1> a, vec<T, 1> b) {
  return vec<bool, 1>{a.v < b.v};
}
template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> operator<=(vec<T, 1> a, vec<T, 1> b) {
  return vec<bool, 1>{a.v <= b.v};
}
template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> operator>(vec<T, 1> a, vec<T, 1> b) {
  return vec<bool, 1>{a.v > b.v};
}
template <typename T>
YNN_ALWAYS_INLINE vec<bool, 1> operator>=(vec<T, 1> a, vec<T, 1> b) {
  return vec<bool, 1>{a.v >= b.v};
}

template <typename T>
YNN_ALWAYS_INLINE vec<T, 1> select(vec<bool, 1> cond, vec<T, 1> a,
                                   vec<T, 1> b) {
  return vec<T, 1>{cond.v ? a : b};
}

template <typename T>
YNN_ALWAYS_INLINE T horizontal_sum(vec<T, 1> x) {
  return x.v;
}
template <typename T>
YNN_ALWAYS_INLINE T horizontal_min(vec<T, 1> x) {
  return x.v;
}
template <typename T>
YNN_ALWAYS_INLINE T horizontal_max(vec<T, 1> x) {
  return x.v;
}

template <typename T>
YNN_ALWAYS_INLINE bool any(vec<T, 1> x) {
  return x.v != 0;
}
template <typename T>
YNN_ALWAYS_INLINE bool all(vec<T, 1> x) {
  return x.v != 0;
}

}  // namespace simd

}  // namespace ynn

#endif  // XNNPACK_YNNPACK_BASE_SIMD_VEC_H_
