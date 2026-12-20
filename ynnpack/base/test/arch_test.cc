// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/base/arch.h"

#include <array>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

namespace ynn {

TEST(arch, is_arch_supported_masking) {
  EXPECT_TRUE(is_arch_supported(arch_flag::none));
  EXPECT_TRUE(is_arch_supported(arch_flag::none, 0));
  EXPECT_TRUE(is_arch_supported(0, ~uint64_t{0}));

  const uint64_t supported = get_supported_arch_flags();
  EXPECT_TRUE(is_arch_supported(supported, supported));

  constexpr uint64_t bit0 = uint64_t{1} << 0;
  constexpr uint64_t bit1 = uint64_t{1} << 1;
  EXPECT_FALSE(is_arch_supported(bit0, 0));
  EXPECT_TRUE(is_arch_supported(bit0, bit0));
  EXPECT_TRUE(is_arch_supported(bit0, bit0 | bit1));
  EXPECT_FALSE(is_arch_supported(bit0 | bit1, bit0));
  EXPECT_TRUE(is_arch_supported(bit0 | bit1, bit0 | bit1));
}

TEST(arch, get_cache_sizes) {
  const std::array<size_t, 3> sizes = get_cache_sizes();
  EXPECT_GT(sizes[0], 0);
  EXPECT_GE(sizes[1], sizes[0]);
}

#if defined(__riscv)
TEST(arch, riscv_macros) {
#if defined(YNN_ARCH_RISCV)
  constexpr bool has_ynn_arch_riscv = true;
#else
  constexpr bool has_ynn_arch_riscv = false;
#endif
  EXPECT_TRUE(has_ynn_arch_riscv);

#if __riscv_xlen == 64
#if defined(YNN_ARCH_RISCV64)
  constexpr bool has_ynn_arch_riscv64 = true;
#else
  constexpr bool has_ynn_arch_riscv64 = false;
#endif
  EXPECT_TRUE(has_ynn_arch_riscv64);
#elif __riscv_xlen == 32
#if defined(YNN_ARCH_RISCV32)
  constexpr bool has_ynn_arch_riscv32 = true;
#else
  constexpr bool has_ynn_arch_riscv32 = false;
#endif
  EXPECT_TRUE(has_ynn_arch_riscv32);
#endif
}

TEST(arch, riscv_flags) {
#ifdef YNN_ARCH_RISCV
  EXPECT_NE(arch_flag::rvv, arch_flag::none);
  EXPECT_NE(arch_flag::zvfh, arch_flag::none);
  EXPECT_EQ(arch_flag::rvv & arch_flag::zvfh, 0);

  EXPECT_FALSE(is_arch_supported(arch_flag::rvv, arch_flag::none));
  EXPECT_TRUE(is_arch_supported(arch_flag::rvv, arch_flag::rvv));
  EXPECT_FALSE(
      is_arch_supported(arch_flag::rvv | arch_flag::zvfh, arch_flag::rvv));
  EXPECT_TRUE(is_arch_supported(arch_flag::rvv | arch_flag::zvfh,
                                arch_flag::rvv | arch_flag::zvfh));

  if (is_arch_supported(arch_flag::zvfh)) {
    EXPECT_TRUE(is_arch_supported(arch_flag::rvv));
  }
#endif  // YNN_ARCH_RISCV

#if defined(__riscv_vector)
  EXPECT_NE(get_supported_arch_flags(), arch_flag::none);
#ifdef YNN_ARCH_RISCV
  EXPECT_TRUE(is_arch_supported(arch_flag::rvv));
#if defined(__riscv_zvfh)
  EXPECT_TRUE(is_arch_supported(arch_flag::zvfh));
#endif  // defined(__riscv_zvfh)
#endif  // YNN_ARCH_RISCV
#endif  // defined(__riscv_vector)
}
#endif  // defined(__riscv)

}  // namespace ynn
