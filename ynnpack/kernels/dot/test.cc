// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <ostream>
#include <vector>

#include <gtest/gtest.h>
#include "ynnpack/base/arch.h"  // IWYU pragma: keep
#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/bfloat16.h"
#include "ynnpack/base/fp8.h"
#include "ynnpack/base/half.h"
#include "ynnpack/base/test/buffer.h"
#include "ynnpack/base/test/fuzz_test.h"
#include "ynnpack/base/test/random.h"
#include "ynnpack/base/test/tensor.h"
#include "ynnpack/base/test/util.h"
#include "ynnpack/base/type.h"
#include "ynnpack/kernels/dot/dot.h"
#include "ynnpack/kernels/dot/pack_test_tensor.h"

namespace ynn {

struct DotShape {
  size_t m, n, k;

  DotShape with_m(size_t m) const { return DotShape{m, n, k}; }
  DotShape with_n(size_t n) const { return DotShape{m, n, k}; }
  DotShape with_k(size_t k) const { return DotShape{m, n, k}; }
};

std::ostream& operator<<(std::ostream& os, const DotShape& shape) {
  return os << shape.m << "x" << shape.n << "x" << shape.k;
}

template <typename AT, typename BT, typename CT>
void Reference(Tensor<AT> a, Tensor<BT> b, Tensor<CT> c) {
  using B_info = type_info<BT>;

  // This helper allows omitting 2 of the 3 k dimensions. Canonicalize to 3 k
  // dimensions here.
  while (a.rank() < 4 && b.rank() < 4) {
    a = a.expand_dims({1});
    b = b.expand_dims({0});
  }

  ASSERT_EQ(c.rank(), 2);
  const size_t K3 = a.extent(1);
  const size_t K2 = a.extent(2);
  const size_t K1 = a.extent(3);
  ASSERT_EQ(c.extent(0), a.extent(0));
  ASSERT_EQ(c.extent(1), b.extent(3));
  ASSERT_EQ(K3, b.extent(0));
  ASSERT_EQ(K2, b.extent(1));
  ASSERT_EQ(K1, b.extent(2));
  for (size_t i = 0; i < c.extent(0); ++i) {
    CT* c_i = &c(i, 0);
    for (size_t k3 = 0; k3 < K3; ++k3) {
      for (size_t k2 = 0; k2 < K2; ++k2) {
        for (size_t k1 = 0; k1 < K1; ++k1) {
          const CT a_ik = static_cast<CT>(a(i, k3, k2, k1));
          const BT* b_k1 = address_of(b(k3, k2, k1, 0));
          for (size_t j = 0; j < c.extent(1); ++j) {
            c_i[j] = c_i[j] + a_ik * static_cast<CT>(B_info::get(b_k1, j));
          }
        }
      }
    }
  }
}

void Reference(Tensor<half> a, Tensor<half> b, Tensor<float> c) {
  Reference(a.convert<float>(), b.convert<float>(), c);
}
void Reference(Tensor<bfloat16> a, Tensor<bfloat16> b, Tensor<float> c) {
  Reference(a.convert<float>(), b.convert<float>(), c);
}
void Reference(Tensor<fp8_e4m3> a, Tensor<fp8_e4m3> b, Tensor<float> c) {
  Reference(a.convert<float>(), b.convert<float>(), c);
}
void Reference(Tensor<fp8_e5m2> a, Tensor<fp8_e5m2> b, Tensor<float> c) {
  Reference(a.convert<float>(), b.convert<float>(), c);
}

struct KernelInfo {
  uint64_t arch_flags;
  dot_kernel_fn kernel;
  DotShape block_shape;
  size_t tile_m;
  size_t tile_n;
  size_t tile_k;
  uint32_t flags;
  multi_type type;
};

template <typename AT, typename BT, typename CT>
void TestMatMul(
    AT, BT, CT, const DotShape& shape, const KernelInfo& kernel,
    bool init_zero = false,
    std::optional<typename type_info<AT>::element_type> init_a = std::nullopt,
    std::optional<typename type_info<BT>::element_type> init_b = std::nullopt) {
  ReplicableRandomDevice rng;

  const size_t tile_m = kernel.tile_m;
  const size_t tile_n = kernel.tile_n;
  const size_t tile_k = kernel.tile_k;
  const size_t m = shape.m;
  const size_t n = shape.n;
  const size_t k = shape.k;
  const bool pack_a = kernel.flags & dot_flag::transpose_a;
  const bool unpacked_b = kernel.flags & dot_flag::unaligned_b;

  float max_abs_value = 10.0f;

  Tensor<AT> a({m, k});
  Tensor<BT> b({k, n},
               Alignment{.bytes = (unpacked_b ? 1 : tile_n) * sizeof(BT)});
  Tensor<CT> c({m, n});
  Tensor<CT> expected;

  if (init_zero) {
    expected = Tensor<CT>({m, n});
    expected.fill(0);
  } else {
    fill_random(c.data(), c.size(), rng, -max_abs_value, max_abs_value);
    expected = c.deep_copy();
  }
  if (init_a) {
    a.fill(*init_a);
    max_abs_value =
        std::max(max_abs_value, std::abs(static_cast<float>(*init_a)));
  } else {
    fill_random(a.data(), a.size(), rng, -max_abs_value, max_abs_value);
  }
  if (init_b) {
    b.fill(*init_b);
    max_abs_value =
        std::max(max_abs_value, std::abs(static_cast<float>(*init_b)));
  } else {
    fill_random(b.data(), b.size(), rng, -max_abs_value, max_abs_value);
  }

  // dot kernels require B's k and n dimensions to be aligned to tile_k,
  // tile_n. The kernel might also require b to be packed (tile_k > 1).
  Tensor<BT> packed_b = unpacked_b ? b : pack_b(b, tile_k, tile_n);
  Tensor<AT> packed_a = pack_a ? transpose_a(a, tile_m, tile_k) : a;

  dot_kernel_state kernel_state = {};

  kernel.kernel(m, n, 1, 1, k, packed_a.stride_bytes(0) / (pack_a ? tile_k : 1),
                0, 0, packed_a.base(), 0, 0, packed_b.stride_bytes(0) / tile_k,
                packed_b.base(), c.stride_bytes(0),
                init_zero ? nullptr : c.base(), c.stride_bytes(0), c.base(),
                &kernel_state);

  // Verify results.
  Reference(a, b, expected);
  for (const auto& i : EnumerateIndices({m, n})) {
    if (is_integral<CT>::value) {
      ASSERT_EQ(c(i), expected(i)) << shape;
    } else {
      const float tolerance = type_info<CT>::epsilon() * (k + 1) *
                              max_abs_value * max_abs_value * 2.0f;
      ASSERT_NEAR(c(i), expected(i), tolerance) << shape;
    }
  }
}

template <typename AT, typename BT, typename CT>
void TestConv2D(AT, BT, CT, const KernelInfo& kernel) {
  using B_info = type_info<BT>;

  ReplicableRandomDevice rng;

  const DotShape& block_shape = kernel.block_shape;
  const size_t tile_m = kernel.tile_m;
  const size_t tile_n = kernel.tile_n;
  const size_t tile_k = kernel.tile_k;
  // We assume that coverage of unaligned m comes from the basic dot tests, and
  // we only need to test the k2 and k3 loops here.
  const size_t w = kernel.block_shape.m;
  const bool pack_a = kernel.flags & dot_flag::transpose_a;

  // We always have m = 1, because that would just be a batch dimension here,
  // it does not exercise the dot kernel API.
  // TODO: Try to parameterize the test on this.
  struct Conv2DShape {
    size_t kw, kh, co, ci;
  };

  const auto cos = simd_sizes_up_to(block_shape.n, B_info::element_count());
  std::vector<Conv2DShape> shapes;
  shapes.reserve(2 * 1 * cos.size() * 3);
  for (size_t kw : {1, 3}) {
    for (size_t kh : {2}) {
      for (size_t co : cos) {
        for (size_t ci = tile_k; ci <= tile_k * 3; ci += tile_k) {
          shapes.push_back({kw, kh, co, ci});
        }
      }
    }
  }

  const float max_abs_value = 10.0f;

  for (const Conv2DShape& shape : shapes) {
    const size_t kw = shape.kw;
    const size_t kh = shape.kh;
    const size_t co = shape.co;
    const size_t ci = shape.ci;

    Tensor<AT> a({kh, w + kw - 1, ci});
    // dot kernels assume that the rows of b are aligned to a multiple of
    // block_n.
    Tensor<BT> b({kh, kw, ci, co}, Alignment{.bytes = tile_n * sizeof(BT)});
    Tensor<CT> c({w, co});

    fill_random(a.data(), a.size(), rng, -max_abs_value, max_abs_value);
    fill_random(b.data(), b.size(), rng, -max_abs_value, max_abs_value);

    // Fill the output with some random data, and copy it for the reference
    // result before running the kernel, which updates it in place.
    fill_random(c.data(), c.size(), rng, -max_abs_value, max_abs_value);
    Tensor<CT> expected = c.deep_copy();

    // We need to transpose before making the stencil, otherwise we "realize"
    // the im2col in memory.
    Tensor<AT> packed_a = pack_a ? transpose_a(a, tile_m, tile_k) : a;

    if (pack_a) {
      // When we transpose, we tile k, which also dilates the kernel.
      // [kh, ci/tile_k, wkw*tile_k] -> [kh, ci/tile_k, kw, w*tile_k]
      packed_a = make_stencil_dim(packed_a, 2, kw, /*stride=*/1,
                                  /*dilation=*/tile_k);

      // [kh, ci/tile_k, kw*tile_k, w] -> [ci/tile_k, kh, kw*tile_k, w]
      packed_a = packed_a.transpose({1, 0, 2, 3});
    } else {
      // [kh, wkw, ci] -> [kh, kw, w, ci]
      packed_a = make_stencil_dim(packed_a, 1, kw);

      // [kh, kw, w, ci] -> [w, kh, kw, ci]
      packed_a = packed_a.transpose({2, 0, 1, 3});
    }

    // dot kernels require B's k and n dimensions to be aligned to tile_k,
    // tile_n. The kernel might also require b to be packed (tile_k > 1).
    Tensor<BT> packed_b = pack_b(b, tile_k, tile_n);

    dot_kernel_state kernel_state = {};

    kernel.kernel(
        w, co, kh, kw, ci, packed_a.stride_bytes(0) / (pack_a ? tile_k : 1),
        packed_a.stride_bytes(1), packed_a.stride_bytes(2), packed_a.base(),
        packed_b.stride_bytes(0), packed_b.stride_bytes(1),
        packed_b.stride_bytes(2) / tile_k, packed_b.base(), c.stride_bytes(0),
        c.base(), c.stride_bytes(0), c.base(), &kernel_state);

    // Verify results.
    a = make_stencil_dim(a, 1, kw).transpose({2, 0, 1, 3});
    // a dimensions are now {n, kh, kw, ci}
    Reference(a, b, expected);
    for (const auto& i : EnumerateIndices({w, co})) {
      if (is_integral<CT>::value) {
        ASSERT_EQ(c(i), expected(i));
      } else {
        const float tolerance = type_info<CT>::epsilon() * (ci * kh * kw + 1) *
                                max_abs_value * max_abs_value * 2.0f;
        ASSERT_NEAR(c(i), expected(i), tolerance);
      }
    }
  }
}

template <typename AT, typename BT, typename CT>
void TestMatMulOverflow(AT, BT, CT, const DotShape& shape,
                        const KernelInfo& kernel) {
  auto a_min = type_info<AT>::min();
  auto a_max = type_info<AT>::max();
  auto b_max = type_info<BT>::max();
  auto b_min = type_info<BT>::min();
  if (kernel.flags & dot_flag::symmetric_b) {
    b_min = -b_max;
  }
  TestMatMul(AT{}, BT{}, CT{}, shape, kernel, /*init_zero=*/false, a_min,
             b_min);
  TestMatMul(AT{}, BT{}, CT{}, shape, kernel, /*init_zero=*/false, a_min,
             b_max);
  TestMatMul(AT{}, BT{}, CT{}, shape, kernel, /*init_zero=*/false, a_max,
             b_min);
  TestMatMul(AT{}, BT{}, CT{}, shape, kernel, /*init_zero=*/false, a_max,
             b_max);
}

const char* to_string(const KernelInfo& param) { return ""; }

class Dot : public ::testing::TestWithParam<KernelInfo> {};

TEST_P(Dot, Block) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    TestMatMul(a_type, b_type, c_type, block_shape, kernel);
  });
}

TEST_P(Dot, BlockOverflow) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    TestMatMulOverflow(a_type, b_type, c_type, block_shape, kernel);
  });
}

TEST_P(Dot, BlockInitZero) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    TestMatMul(a_type, b_type, c_type, block_shape, kernel, /*init_zero=*/true);
  });
}

TEST_P(Dot, BlockAlignedN) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    for (size_t n = 2; n <= 4; ++n) {
      TestMatMul(a_type, b_type, c_type, block_shape.with_n(block_shape.n * n),
                 kernel);
    }
  });
}

TEST_P(Dot, BlockAlignedK) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    for (size_t k = 2; k <= 4; ++k) {
      TestMatMul(a_type, b_type, c_type, block_shape.with_k(block_shape.k * k),
                 kernel);
    }
  });
}

TEST_P(Dot, TileAlignedN) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    const size_t align_n =
        kernel.tile_n * type_element_count(type_of<decltype(b_type)>());
    for (size_t n = align_n; n < block_shape.n; n += align_n) {
      TestMatMul(a_type, b_type, c_type, block_shape.with_n(n), kernel);
    }
  });
}

TEST_P(Dot, TileAlignedK) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    for (size_t k = kernel.tile_k; k < block_shape.k; k += kernel.tile_k) {
      TestMatMul(a_type, b_type, c_type, block_shape.with_k(k), kernel);
    }
  });
}

TEST_P(Dot, BlockPlusTileAlignedK) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    const size_t align_n = type_element_count(type_of<decltype(b_type)>());
    for (size_t k_blocks : {1, 2}) {
      const size_t k = k_blocks * block_shape.k + kernel.tile_k;
      for (size_t n : {block_shape.n, block_shape.n + align_n}) {
        TestMatMul(a_type, b_type, c_type, block_shape.with_n(n).with_k(k),
                   kernel, /*init_zero=*/false);
        TestMatMul(a_type, b_type, c_type, block_shape.with_n(n).with_k(k),
                   kernel, /*init_zero=*/true);
      }
    }
  });
}

TEST_P(Dot, UnalignedM) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    for (size_t m = 1; m < block_shape.m; ++m) {
      TestMatMul(a_type, b_type, c_type, block_shape.with_m(m), kernel);
    }
  });
}

TEST_P(Dot, UnalignedN) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    const size_t align_n = type_element_count(type_of<decltype(b_type)>());
    for (size_t n = align_n; n < 2 * block_shape.n; n += align_n) {
      TestMatMul(a_type, b_type, c_type, block_shape.with_n(n), kernel);
    }
  });
}

TEST_P(Dot, UnalignedNInitZero) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block_shape = kernel.block_shape;
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    const size_t align_n = type_element_count(type_of<decltype(b_type)>());
    for (size_t n = align_n; n < 2 * block_shape.n; n += align_n) {
      TestMatMul(a_type, b_type, c_type, block_shape.with_n(n), kernel,
                 /*init_zero=*/true);
    }
  });
}

TEST_P(Dot, Conv2D) {
  KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  SwitchThreeTypes(kernel.type, [&](auto a_type, auto b_type, auto c_type) {
    TestConv2D(a_type, b_type, c_type, kernel);
  });
}

#define YNN_DOT_KERNEL(arch_flags, name, block_m, block_n, block_k, tile_m, \
                       tile_n, tile_k, flags, a_type, b_type, c_type,       \
                       cost_model)                                          \
  INSTANTIATE_TEST_SUITE_P(name, Dot,                                       \
                           testing::Values(KernelInfo{                      \
                               arch_flags,                                  \
                               name,                                        \
                               {block_m, block_n, block_k},                 \
                               tile_m,                                      \
                               tile_n,                                      \
                               tile_k,                                      \
                               flags,                                       \
                               multi_type_of(a_type(), b_type(), c_type())}));
#include "ynnpack/kernels/dot/kernels.inc"
#undef YNN_DOT_KERNEL

struct ScaledK2KernelInfo {
  uint64_t arch_flags;
  dot_kernel_fn kernel;
  DotShape block_shape;
  size_t tile_m;
  size_t tile_n;
  size_t tile_k;
  uint32_t flags;
  ynn_type a_type;
  ynn_type b_type;
};

template <typename AT, typename BT, typename ScaleT>
void TestScaledK2MatMul(
    AT, BT, ScaleT, size_t m, size_t n, size_t k2, size_t k1,
    const ScaledK2KernelInfo& kernel, bool init_zero = false,
    std::optional<typename type_info<AT>::element_type> init_a = std::nullopt,
    std::optional<typename type_info<BT>::element_type> init_b = std::nullopt) {
  using B_info = type_info<BT>;
  ReplicableRandomDevice rng;

  const size_t tile_n = kernel.tile_n;
  const size_t tile_k = kernel.tile_k;
  const bool scale_fp16 = (kernel.flags & dot_flag::scale_fp16) != 0;

  Tensor<AT> a({m, k2, k1});
  Tensor<BT> b({k2, k1, n}, Alignment{.bytes = tile_n * sizeof(BT)});
  // `dot_flag::scale_fp16` kernels read whole tiles of scales even in the tail.
  const size_t scale_n = scale_fp16 ? align_up(n, tile_n) : n;
  Tensor<ScaleT> scales({k2, scale_n});
  scales.fill(static_cast<ScaleT>(0.0f));
  Tensor<float> c({m, n});
  Tensor<float> expected;

  const float max_c = 10.0f;
  const float max_scale = 2.0f;
  if (init_zero) {
    expected = Tensor<float>({m, n});
    expected.fill(0.0f);
  } else {
    fill_random(c.data(), c.size(), rng, -max_c, max_c);
    expected = c.deep_copy();
  }
  if (init_a) {
    a.fill(*init_a);
  } else {
    fill_random(a.data(), a.size(), rng);
  }
  if (init_b) {
    b.fill(*init_b);
  } else {
    fill_random(b.data(), b.size(), rng);
  }
  for (size_t b_idx = 0; b_idx < k2; ++b_idx) {
    fill_random(&scales(b_idx, 0), n, rng, -max_scale, max_scale);
  }

  Tensor<BT> packed_b = pack_b(b, tile_k, tile_n);

  dot_kernel_state kernel_state = {};
  dot_scaled_k2_params* params = kernel_state.as<dot_scaled_k2_params>();
  params->scale = scales.base();
  params->scale_stride_k2 = scales.stride_bytes(0);

  kernel.kernel(m, n, /*k3=*/1, k2, k1, a.stride_bytes(0), /*a_stride_k3=*/0,
                a.stride_bytes(1), a.base(), /*b_stride_k3=*/0,
                packed_b.stride_bytes(0), packed_b.stride_bytes(1) / tile_k,
                packed_b.base(), c.stride_bytes(0),
                init_zero ? nullptr : c.base(), c.stride_bytes(0), c.base(),
                &kernel_state);

  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      double acc = expected(i, j);
      double magnitude = std::abs(acc);
      for (size_t k2_i = 0; k2_i < k2; ++k2_i) {
        int32_t block_sum = 0;
        for (size_t k1_i = 0; k1_i < k1; ++k1_i) {
          const int32_t a_val = static_cast<int32_t>(a(i, k2_i, k1_i));
          const int32_t b_val = static_cast<int32_t>(
              B_info::get(address_of(b(k2_i, k1_i, 0)), j));
          block_sum += a_val * b_val;
        }
        const double term = static_cast<double>(block_sum) *
                            static_cast<double>(scales(k2_i, j));
        acc += term;
        magnitude += std::abs(term);
      }
      const float tolerance =
          type_info<float>::epsilon() * (k2 + 1) * magnitude * 4.0f + 1e-6f;
      ASSERT_NEAR(c(i, j), static_cast<float>(acc), tolerance)
          << m << "x" << n << "x(" << k2 << "x" << k1 << ") at (" << i << ", "
          << j << ")";
    }
  }
}

template <typename Fn>
void DispatchScaledK2(const ScaledK2KernelInfo& kernel, Fn&& fn) {
  const bool scale_fp16 = (kernel.flags & dot_flag::scale_fp16) != 0;
  if (kernel.a_type == ynn_type_uint8 && kernel.b_type == ynn_type_int4) {
    if (scale_fp16) {
      fn(uint8_t{}, int4x2{}, half{});
    } else {
      fn(uint8_t{}, int4x2{}, float{});
    }
  } else if (kernel.a_type == ynn_type_int8 && kernel.b_type == ynn_type_int8) {
    if (scale_fp16) {
      fn(int8_t{}, int8_t{}, half{});
    } else {
      fn(int8_t{}, int8_t{}, float{});
    }
  } else {
    FAIL() << "Unsupported scaled_k2 types: " << kernel.a_type << ", "
           << kernel.b_type;
  }
}

class ScaledK2Dot : public ::testing::TestWithParam<ScaledK2KernelInfo> {};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(ScaledK2Dot);

TEST_P(ScaledK2Dot, Block) {
  const ScaledK2KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block = kernel.block_shape;
  DispatchScaledK2(kernel, [&](auto a_type, auto b_type, auto scale_type) {
    for (size_t k2 : {1, 3}) {
      for (bool init_zero : {false, true}) {
        TestScaledK2MatMul(a_type, b_type, scale_type, block.m, block.n, k2,
                           block.k, kernel, init_zero);
      }
    }
  });
}

TEST_P(ScaledK2Dot, BlockOverflow) {
  const ScaledK2KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block = kernel.block_shape;
  DispatchScaledK2(kernel, [&](auto a_type, auto b_type, auto scale_type) {
    using AT = decltype(a_type);
    using BT = decltype(b_type);
    auto a_min = type_info<AT>::min();
    auto a_max = type_info<AT>::max();
    auto b_min = type_info<BT>::min();
    auto b_max = type_info<BT>::max();
    TestScaledK2MatMul(a_type, b_type, scale_type, block.m, block.n, /*k2=*/2,
                       block.k, kernel, /*init_zero=*/false, a_min, b_min);
    TestScaledK2MatMul(a_type, b_type, scale_type, block.m, block.n, /*k2=*/2,
                       block.k, kernel, /*init_zero=*/false, a_min, b_max);
    TestScaledK2MatMul(a_type, b_type, scale_type, block.m, block.n, /*k2=*/2,
                       block.k, kernel, /*init_zero=*/false, a_max, b_min);
    TestScaledK2MatMul(a_type, b_type, scale_type, block.m, block.n, /*k2=*/2,
                       block.k, kernel, /*init_zero=*/false, a_max, b_max);
  });
}

TEST_P(ScaledK2Dot, AlignedNAndK) {
  const ScaledK2KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block = kernel.block_shape;
  DispatchScaledK2(kernel, [&](auto a_type, auto b_type, auto scale_type) {
    TestScaledK2MatMul(a_type, b_type, scale_type, block.m, block.n * 2,
                       /*k2=*/3, block.k * 2, kernel, /*init_zero=*/false);
    TestScaledK2MatMul(a_type, b_type, scale_type, block.m, block.n * 3,
                       /*k2=*/2, block.k + kernel.tile_k, kernel,
                       /*init_zero=*/true);
  });
}

TEST_P(ScaledK2Dot, UnalignedM) {
  const ScaledK2KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block = kernel.block_shape;
  DispatchScaledK2(kernel, [&](auto a_type, auto b_type, auto scale_type) {
    for (size_t m = 1; m < block.m; ++m) {
      TestScaledK2MatMul(a_type, b_type, scale_type, m, block.n, /*k2=*/3,
                         block.k, kernel, /*init_zero=*/false);
    }
  });
}

TEST_P(ScaledK2Dot, UnalignedN) {
  const ScaledK2KernelInfo kernel = GetParam();
  if (!is_arch_supported(kernel.arch_flags)) GTEST_SKIP();
  const DotShape& block = kernel.block_shape;
  DispatchScaledK2(kernel, [&](auto a_type, auto b_type, auto scale_type) {
    const size_t align_n = type_element_count(type_of<decltype(b_type)>());
    for (size_t n = align_n; n < 2 * block.n; n += align_n) {
      for (bool init_zero : {false, true}) {
        TestScaledK2MatMul(a_type, b_type, scale_type, block.m, n, /*k2=*/3,
                           block.k, kernel, init_zero);
      }
    }
  });
}

#define YNN_DOT_KERNEL(arch_flags, name, block_m, block_n, block_k, tile_m, \
                       tile_n, tile_k, flags, a_type, b_type, c_type,       \
                       cost_model)                                          \
  INSTANTIATE_TEST_SUITE_P(name, ScaledK2Dot,                               \
                           testing::Values(ScaledK2KernelInfo{              \
                               arch_flags,                                  \
                               name,                                        \
                               {block_m, block_n, block_k},                 \
                               tile_m,                                      \
                               tile_n,                                      \
                               tile_k,                                      \
                               flags,                                       \
                               type_of<a_type>(),                           \
                               type_of<b_type>(),                           \
                           }));
#include "ynnpack/kernels/dot/kernels_scaled_k2.inc"
#undef YNN_DOT_KERNEL

}  // namespace ynn
