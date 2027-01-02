// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include <gtest/gtest.h>
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/packq.h"
#include "test/packq-microkernel-tester.h"

namespace {

struct XnnTestParam {
  const char* name;
  xnn_x8_packq_f32qp8_ukernel_fn ukernel;
  uint64_t arch_flags;
  int unroll;
};

class XnnTest : public testing::TestWithParam<XnnTestParam> {};

std::string GetTestName(
    const testing::TestParamInfo<XnnTest::ParamType>& info) {
  return info.param.name;
}

#define XNN_UKERNEL(arch_flags, ukernel, unroll) \
  {#ukernel, ukernel, arch_flags, unroll},

const XnnTestParam xnn_test_params[] = {
#include "src/x8-packq/x8-packq.inc"
};

#undef XNN_UKERNEL


TEST_P(XnnTest, k_div_kr_m_div_mr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t kr : {1, 2, 4}) {
    for (size_t mr = 1; mr <= 4; mr++) {
      xnnpack::PackQMicrokernelTester()
          .m(mr * GetParam().unroll * 10)
          .k(kr * GetParam().unroll * 10)
          .mr(mr)
          .kr(kr)
          .Test(GetParam().ukernel);
    }
  }
}

TEST_P(XnnTest, k_div_kr_m_lt_mr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t kr : {1, 2, 4}) {
    for (size_t mr = 2; mr <= 4; mr++) {
      xnnpack::PackQMicrokernelTester()
          .m(mr - 1)
          .k(kr * GetParam().unroll * 10)
          .mr(mr)
          .kr(kr)
          .Test(GetParam().ukernel);
    }
  }
}

constexpr size_t kKr4Ks[] = {1,  2,  3,  4,  5,  7,  8,   15,  16,
                             17, 28, 29, 31, 32, 33, 36,  60,  63,
                             64, 65, 96, 97, 127, 128, 129, 200, 257};

size_t Kr4Mr() {
#if XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE && XNN_ARCH_ARM64
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config != nullptr &&
      (hardware_config->arch_flags & xnn_arch_arm_sme2) == xnn_arch_arm_sme2) {
    return xnn_qp8_f32_qc4w_gemm_minmax_ukernel_32x32c4__sme2_get_mr();
  }
#endif
  return 32;
}

void TestKr4(const XnnTestParam& param, size_t m, size_t k, size_t mr) {
  xnnpack::PackQMicrokernelTester()
      .m(m)
      .k(k)
      .mr(mr)
      .kr(4)
      .Test(param.ukernel);
}

TEST_P(XnnTest, kr_eq_4_mr_eq_1_m_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k : kKr4Ks) {
    TestKr4(GetParam(), 1, k, 1);
  }
}

TEST_P(XnnTest, kr_eq_4_mr_eq_32_m_le_16) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  const size_t mr = Kr4Mr();
  for (size_t m = 1; m <= mr / 2; m++) {
    for (size_t k : kKr4Ks) {
      TestKr4(GetParam(), m, k, mr);
    }
  }
}

TEST_P(XnnTest, kr_eq_4_mr_eq_32_m_gt_16) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  const size_t mr = Kr4Mr();
  for (size_t m = mr / 2 + 1; m <= mr; m++) {
    for (size_t k : kKr4Ks) {
      TestKr4(GetParam(), m, k, mr);
    }
  }
}

TEST_P(XnnTest, kr_eq_4_mr_eq_32_m_gt_32) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  const size_t mr = Kr4Mr();
  for (size_t m : {mr + 1, mr + 15, 2 * mr, 2 * mr + 1, 3 * mr + 4}) {
    for (size_t k : kKr4Ks) {
      TestKr4(GetParam(), m, k, mr);
    }
  }
}

TEST_P(XnnTest, mr_kr_sr_mixed) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t sr : {1, 2}) {
    for (size_t kr : {4, 8, 16}) {
      for (size_t mr : {1, 4, 8, 16}) {
        for (size_t m : {static_cast<size_t>(1), mr - 1, mr, 2 * mr + 1}) {
          if (m == 0) {
            continue;
          }
          for (size_t k : {1, 15, 33, 100}) {
            xnnpack::PackQMicrokernelTester()
                .m(m)
                .k(k)
                .mr(mr)
                .kr(kr)
                .sr(sr)
                .Test(GetParam().ukernel);
          }
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(x8_packq, XnnTest, testing::ValuesIn(xnn_test_params),
                         GetTestName);

void TestOverflowSaturation(xnn_x8_packq_f32qp8_ukernel_fn ukernel,
                            size_t mr) {
  const size_t m = std::max<size_t>(mr, 32);
  const size_t k = 129;
  const size_t k_internal = k_roundedup(k, /*kr=*/4, /*sr=*/1);
  xnnpack::Buffer<float> input(m * k, xnnpack::XnnExtraBytes);
  for (size_t r = 0; r < m; ++r) {
    for (size_t c = 0; c < k; ++c) {
      input[r * k + c] = (c % 2 == 0) ? -2e-38f : 2e-38f;
    }
  }
  const size_t packed_size =
      xnn_x8_packq_f32qp8_packed_size(m, k, mr, /*kr=*/4, /*sr=*/1);
  xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed(packed_size);
  ukernel(m, k, mr, /*kr=*/4, /*sr=*/1, /*m_idx_start=*/0, input.data(),
          k * sizeof(float), packed.data());
  for (size_t r = 0; r < m; ++r) {
    for (size_t c = 0; c < k_internal; ++c) {
      const int8_t expected = (c < k && (c % 2 != 0)) ? INT8_MAX : INT8_MIN;
      ASSERT_EQ(static_cast<int32_t>(xnn_x8_packq_f32qp8_get_quantized(
                    r, c, packed.data(), k, mr, /*kr=*/4, /*sr=*/1)),
                static_cast<int32_t>(expected))
          << "at r=" << r << ", c=" << c << ", m=" << m << ", k=" << k
          << ", mr=" << mr;
    }
  }
}

TEST(x8_packq_scalar, overflow_saturation) {
  TestOverflowSaturation(xnn_x8_packq_f32qp8_ukernel__scalar_u1, /*mr=*/1);
  TestOverflowSaturation(xnn_x8_packq_f32qp8_ukernel__scalar_u1, /*mr=*/4);

  // Also verify a zero element when scale overflows to +inf (0.0f * +inf = NaN)
  // does not trigger float-to-int UB and produces zero_point (matching ARM
  // fcvtas(NaN) == 0).
  const float input[4] = {-2e-38f, 0.0f, 2e-38f, 0.0f};
  const size_t packed_size = xnn_x8_packq_f32qp8_packed_size(
      /*m=*/1, /*k=*/4, /*mr=*/1, /*kr=*/4, /*sr=*/1);
  xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed(packed_size);
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(
      /*m=*/1, /*k=*/4, /*mr=*/1, /*kr=*/4, /*sr=*/1, /*m_idx_start=*/0, input,
      sizeof(input), packed.data());
  const int32_t zero_point = -static_cast<int32_t>(
      xnn_x8_packq_f32qp8_get_neg_nudged_zp(0, packed.data(), 4, 1, 4, 1));
  EXPECT_EQ(zero_point, INT8_MIN);
  EXPECT_EQ(xnn_x8_packq_f32qp8_get_quantized(0, 0, packed.data(), 4, 1, 4, 1),
            INT8_MIN);
  EXPECT_EQ(xnn_x8_packq_f32qp8_get_quantized(0, 1, packed.data(), 4, 1, 4, 1),
            zero_point);
  EXPECT_EQ(xnn_x8_packq_f32qp8_get_quantized(0, 2, packed.data(), 4, 1, 4, 1),
            INT8_MAX);
  EXPECT_EQ(xnn_x8_packq_f32qp8_get_quantized(0, 3, packed.data(), 4, 1, 4, 1),
            zero_point);
}

TEST(x8_packq_scalar, k_eq_0) {
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(
      /*m=*/1, /*k=*/0, /*mr=*/1, /*kr=*/4, /*sr=*/1, /*m_idx_start=*/0,
      /*lhs=*/nullptr, /*lhs_stride=*/0, /*lhs_packed=*/nullptr);
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(
      /*m=*/4, /*k=*/0, /*mr=*/4, /*kr=*/4, /*sr=*/1, /*m_idx_start=*/0,
      /*lhs=*/nullptr, /*lhs_stride=*/0, /*lhs_packed=*/nullptr);
}

TEST(x8_packq_scalar, unaligned_output) {
  for (size_t packed_offset : {size_t{1}, size_t{2}, size_t{3}}) {
    for (size_t mr : {size_t{1}, size_t{4}}) {
      for (size_t m : {size_t{1}, mr}) {
        for (size_t k : {size_t{1}, size_t{16}, size_t{33}}) {
          xnnpack::PackQMicrokernelTester()
              .m(m)
              .k(k)
              .mr(mr)
              .kr(4)
              .packed_offset(packed_offset)
              .Test(xnn_x8_packq_f32qp8_ukernel__scalar_u1);
        }
      }
    }
  }
}

TEST(x8_packq_scalar, unaligned_lhs_stride) {
  const size_t m = 3;
  const size_t k = 5;
  const size_t mr = 2;
  const size_t kr = 4;
  const size_t sr = 1;
  const size_t unaligned_stride = k * sizeof(float) + 1;
  xnnpack::Buffer<float> aligned_input(m * k);
  xnnpack::Buffer<uint8_t> strided_input(m * unaligned_stride);
  for (size_t r = 0; r < m; ++r) {
    for (size_t c = 0; c < k; ++c) {
      aligned_input[r * k + c] =
          static_cast<float>(static_cast<int>(r * k + c) - 7) * 0.5f;
    }
    std::memcpy(strided_input.data() + r * unaligned_stride,
                aligned_input.data() + r * k, k * sizeof(float));
  }
  const size_t packed_size =
      xnn_x8_packq_f32qp8_packed_size(m, k, mr, kr, sr);
  xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> expected(packed_size);
  xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> actual(packed_size);
  std::fill(expected.begin(), expected.end(), int8_t{0x5A});
  std::fill(actual.begin(), actual.end(), int8_t{0x5A});
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(
      m, k, mr, kr, sr, /*m_idx_start=*/0, aligned_input.data(),
      k * sizeof(float), expected.data());
  xnn_x8_packq_f32qp8_ukernel__scalar_u1(
      m, k, mr, kr, sr, /*m_idx_start=*/0, strided_input.data(),
      unaligned_stride, actual.data());
  ASSERT_EQ(actual, expected);
}

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE
void TestSmeKr4(size_t m, size_t k, size_t mr) {
  xnnpack::PackQMicrokernelTester()
      .m(m)
      .k(k)
      .mr(mr)
      .kr(4)
      .Test(xnn_x8_packq_f32qp8_ukernel__sme);
}

TEST(x8_packq_sme, kr_eq_4_mr_eq_1_m_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  for (size_t k : kKr4Ks) {
    TestSmeKr4(1, k, 1);
  }
}

TEST(x8_packq_sme, kr_eq_4_mr_eq_1_m_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  for (size_t m : {2, 3, 7, 16}) {
    for (size_t k : kKr4Ks) {
      TestSmeKr4(m, k, 1);
    }
  }
}

TEST(x8_packq_sme, kr_eq_4_mr_eq_32_m_le_16) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t mr = Kr4Mr();
  for (size_t m = 1; m <= mr / 2; m++) {
    for (size_t k : kKr4Ks) {
      TestSmeKr4(m, k, mr);
    }
  }
}

TEST(x8_packq_sme, kr_eq_4_mr_eq_32_m_gt_16) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t mr = Kr4Mr();
  for (size_t m = mr / 2 + 1; m <= mr; m++) {
    for (size_t k : kKr4Ks) {
      TestSmeKr4(m, k, mr);
    }
  }
}

TEST(x8_packq_sme, kr_eq_4_mr_eq_32_m_gt_32) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t mr = Kr4Mr();
  for (size_t m : {mr + 1, mr + 15, 2 * mr, 2 * mr + 1, 3 * mr + 4}) {
    for (size_t k : kKr4Ks) {
      TestSmeKr4(m, k, mr);
    }
  }
}

TEST(x8_packq_sme, m_idx_start) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t mr = Kr4Mr();
  for (size_t m_idx_start : {size_t{1}, mr - 1, mr, mr + 3, 2 * mr}) {
    for (size_t m : {size_t{1}, mr / 2 + 1, mr, mr + 5}) {
      for (size_t k : {size_t{1}, size_t{15}, size_t{32}, size_t{64},
                       size_t{97}}) {
        xnnpack::PackQMicrokernelTester()
            .m(m)
            .k(k)
            .mr(mr)
            .kr(4)
            .m_idx_start(m_idx_start)
            .Test(xnn_x8_packq_f32qp8_ukernel__sme);
      }
    }
  }
}

TEST(x8_packq_sme, overflow_saturation) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  TestOverflowSaturation(xnn_x8_packq_f32qp8_ukernel__sme, Kr4Mr());
}

TEST(x8_packq_sme, k_eq_0) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t mr = Kr4Mr();
  xnn_x8_packq_f32qp8_ukernel__sme(
      /*m=*/1, /*k=*/0, /*mr=*/1, /*kr=*/4, /*sr=*/1, /*m_idx_start=*/0,
      /*lhs=*/nullptr, /*lhs_stride=*/0, /*lhs_packed=*/nullptr);
  xnn_x8_packq_f32qp8_ukernel__sme(
      /*m=*/std::max<size_t>(mr, 32), /*k=*/0, mr, /*kr=*/4, /*sr=*/1,
      /*m_idx_start=*/0, /*lhs=*/nullptr, /*lhs_stride=*/0,
      /*lhs_packed=*/nullptr);
}

TEST(x8_packq_sme, unaligned_output) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t mr = Kr4Mr();
  for (size_t packed_offset : {size_t{1}, size_t{2}, size_t{3}}) {
    for (size_t m : {size_t{1}, mr / 2 + 1, mr}) {
      for (size_t k : {size_t{1}, size_t{32}, size_t{65}}) {
        xnnpack::PackQMicrokernelTester()
            .m(m)
            .k(k)
            .mr(mr)
            .kr(4)
            .packed_offset(packed_offset)
            .Test(xnn_x8_packq_f32qp8_ukernel__sme);
      }
    }
  }
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME && XNN_ENABLE_ARM_SME_ACLE

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
void TestSme2Kr4(size_t m, size_t k, size_t mr) {
  xnnpack::PackQMicrokernelTester()
      .m(m)
      .k(k)
      .mr(mr)
      .kr(4)
      .Test(xnn_x8_packq_f32qp8_ukernel__sme2);
}

TEST(x8_packq_sme2, kr_eq_4_mr_eq_1_m_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  for (size_t k : kKr4Ks) {
    TestSme2Kr4(1, k, 1);
  }
}

TEST(x8_packq_sme2, kr_eq_4_mr_eq_1_m_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  for (size_t m : {2, 3, 7, 16}) {
    for (size_t k : kKr4Ks) {
      TestSme2Kr4(m, k, 1);
    }
  }
}

TEST(x8_packq_sme2, kr_eq_4_mr_eq_32_m_le_16) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const size_t mr = Kr4Mr();
  for (size_t m = 1; m <= mr / 2; m++) {
    for (size_t k : kKr4Ks) {
      TestSme2Kr4(m, k, mr);
    }
  }
}

TEST(x8_packq_sme2, kr_eq_4_mr_eq_32_m_gt_16) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const size_t mr = Kr4Mr();
  for (size_t m = mr / 2 + 1; m <= mr; m++) {
    for (size_t k : kKr4Ks) {
      TestSme2Kr4(m, k, mr);
    }
  }
}

TEST(x8_packq_sme2, kr_eq_4_mr_eq_32_m_gt_32) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const size_t mr = Kr4Mr();
  for (size_t m : {mr + 1, mr + 15, 2 * mr, 2 * mr + 1, 3 * mr + 4}) {
    for (size_t k : kKr4Ks) {
      TestSme2Kr4(m, k, mr);
    }
  }
}

TEST(x8_packq_sme2, m_idx_start) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const size_t mr = Kr4Mr();
  for (size_t m_idx_start : {size_t{1}, mr - 1, mr, mr + 3, 2 * mr}) {
    for (size_t m : {size_t{1}, mr / 2 + 1, mr, mr + 5}) {
      for (size_t k : {size_t{1}, size_t{15}, size_t{32}, size_t{64},
                       size_t{97}}) {
        xnnpack::PackQMicrokernelTester()
            .m(m)
            .k(k)
            .mr(mr)
            .kr(4)
            .m_idx_start(m_idx_start)
            .Test(xnn_x8_packq_f32qp8_ukernel__sme2);
      }
    }
  }
}

TEST(x8_packq_sme2, overflow_saturation) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  TestOverflowSaturation(xnn_x8_packq_f32qp8_ukernel__sme2, Kr4Mr());
}

TEST(x8_packq_sme2, k_eq_0) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const size_t mr = Kr4Mr();
  xnn_x8_packq_f32qp8_ukernel__sme2(
      /*m=*/1, /*k=*/0, /*mr=*/1, /*kr=*/4, /*sr=*/1, /*m_idx_start=*/0,
      /*lhs=*/nullptr, /*lhs_stride=*/0, /*lhs_packed=*/nullptr);
  xnn_x8_packq_f32qp8_ukernel__sme2(
      /*m=*/std::max<size_t>(mr, 32), /*k=*/0, mr, /*kr=*/4, /*sr=*/1,
      /*m_idx_start=*/0, /*lhs=*/nullptr, /*lhs_stride=*/0,
      /*lhs_packed=*/nullptr);
}

TEST(x8_packq_sme2, unaligned_output) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const size_t mr = Kr4Mr();
  for (size_t packed_offset : {size_t{1}, size_t{2}, size_t{3}}) {
    for (size_t m : {size_t{1}, mr / 2 + 1, mr}) {
      for (size_t k : {size_t{1}, size_t{32}, size_t{65}}) {
        xnnpack::PackQMicrokernelTester()
            .m(m)
            .k(k)
            .mr(mr)
            .kr(4)
            .packed_offset(packed_offset)
            .Test(xnn_x8_packq_f32qp8_ukernel__sme2);
      }
    }
  }
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE

#if XNN_ENABLE_ACE && XNN_ARCH_X86_64
// Covers the 16-row TILEMOVCOL/TILEMOVROW transpose path (mr=16, kr=4, sr=1)
// with mixed-sign inputs, including rounding ties and partial row blocks.
TEST(x8_packq_ace, kr_eq_4_mr_eq_16) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_ace);
  for (size_t m : {1, 2, 7, 15, 16, 17, 31, 32, 33, 52}) {
    for (size_t k : kKr4Ks) {
      xnnpack::PackQMicrokernelTester()
          .m(m)
          .k(k)
          .mr(16)
          .kr(4)
          .input_offset(-0.5f * static_cast<float>(m * k))
          .Test(xnn_x8_packq_f32qp8_ukernel__ace_u16);
    }
  }
}

TEST(x8_packq_ace, kr_eq_4_mr_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_ace);
  for (size_t m : {1, 2, 5}) {
    for (size_t k : kKr4Ks) {
      xnnpack::PackQMicrokernelTester()
          .m(m)
          .k(k)
          .mr(1)
          .kr(4)
          .input_offset(-0.5f * static_cast<float>(m * k))
          .Test(xnn_x8_packq_f32qp8_ukernel__ace_u16);
    }
  }
}
#endif  // XNN_ENABLE_ACE && XNN_ARCH_X86_64

TEST(PackQ, packed_size_overflow) {
  EXPECT_EQ(SIZE_MAX,
            xnn_x8_packq_f32qp8_packed_size(SIZE_MAX, 1, 1, 1, 1));
  EXPECT_EQ(SIZE_MAX,
            xnn_x8_packq_f32qp8_packed_size(1, SIZE_MAX - 30, 1, 1, 1));
  EXPECT_EQ(SIZE_MAX,
            xnn_x8_packq_f32qp8_packed_size(1, SIZE_MAX, 1, 1, 1));
  EXPECT_EQ(SIZE_MAX,
            xnn_x8_packq_f32qp8_packed_size(1, 1, 0, 1, 1));
  EXPECT_EQ(SIZE_MAX,
            xnn_x8_packq_f32qp8_packed_size(1, SIZE_MAX / 2, 2, 1, 1));
}

TEST(PackQ, packed_offset_overflow) {
  EXPECT_EQ(SIZE_MAX,
            xnn_x8_packq_f32qp8_packed_offset(SIZE_MAX, 1, 1, 1, 1));
  EXPECT_EQ(SIZE_MAX,
            xnn_x8_packq_f32qp8_packed_offset(1, SIZE_MAX - 30, 1, 1, 1));
  EXPECT_EQ(SIZE_MAX,
            xnn_x8_packq_f32qp8_packed_offset(0, 1, 0, 1, 1));
}

}  // namespace
