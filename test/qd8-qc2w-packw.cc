// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "src/xnnpack/common.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/packw.h"
#include "test/next_prime.h"
#include "test/packw-microkernel-tester.h"

namespace {

struct XnnTestParam {
  const char* name;
  xnn_qd8_qc2w_packw_gemm_goi_ukernel_fn ukernel;
  uint64_t arch_flags;
  size_t nr, kr, sr, kblock, nr_scale, izp;
};

class XnnTest : public testing::TestWithParam<XnnTestParam> {};

std::string GetTestName(
    const testing::TestParamInfo<XnnTest::ParamType>& info) {
  return info.param.name;
}

#define XNN_UKERNEL(arch_flags, ukernel, nr, kr, sr, kblock, nr_scale, izp) \
  {#ukernel, ukernel, arch_flags, nr, kr, sr, kblock, nr_scale, izp},

// The list is empty on targets without qc2w packw kernels.
const std::vector<XnnTestParam> xnn_test_qd8_qc2w_params = {
#include "src/qd8-qc2w-packw/qd8-qc2w-packw.inc"
};

#undef XNN_UKERNEL

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(XnnTest);

PackWMicrokernelTester Tester(const XnnTestParam& param) {
  return PackWMicrokernelTester()
      .n(param.nr * param.nr_scale)
      .k(param.kblock)
      .nr(param.nr * param.nr_scale)
      .kr(param.kr)
      .sr(param.sr)
      .izp(param.izp);
}

TEST_P(XnnTest, null_bias) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  Tester(GetParam()).nullbias(true).Test_QD8QC2W(GetParam().ukernel);
}

TEST_P(XnnTest, null_kernel_zero_point) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  Tester(GetParam()).nullkzp(true).Test_QD8QC2W(GetParam().ukernel);
}

TEST_P(XnnTest, input_zero_point) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t izp : {0, 3, 127}) {
    Tester(GetParam()).izp(izp).Test_QD8QC2W(GetParam().ukernel);
  }
}

TEST_P(XnnTest, extra_bytes) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t n : {size_t(3), GetParam().nr * GetParam().nr_scale,
                   GetParam().nr * GetParam().nr_scale * 2 + 3}) {
    Tester(GetParam())
        .g(2)
        .n(n)
        .k(xnnpack::NextPrime(GetParam().kblock + 1))
        .extra_bytes(2 * sizeof(float))
        .Test_QD8QC2W(GetParam().ukernel);
  }
}

TEST_P(XnnTest, g_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t g = 2; g <= 3; g++) {
    Tester(GetParam())
        .g(g)
        .n(GetParam().nr * GetParam().nr_scale * 2 + 3)
        .k(xnnpack::NextPrime(GetParam().kblock + 1))
        .Test_QD8QC2W(GetParam().ukernel);
  }
}

TEST_P(XnnTest, k_eq_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  Tester(GetParam()).Test_QD8QC2W(GetParam().ukernel);
}

TEST_P(XnnTest, k_div_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = GetParam().kblock; k < GetParam().kblock * 5;
       k += GetParam().kblock) {
    Tester(GetParam()).k(k).Test_QD8QC2W(GetParam().ukernel);
  }
}

TEST_P(XnnTest, k_lt_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < GetParam().kblock; k++) {
    Tester(GetParam()).k(k).Test_QD8QC2W(GetParam().ukernel);
  }
}

TEST_P(XnnTest, k_gt_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = GetParam().kblock + 1; k < GetParam().kblock * 5;
       k = xnnpack::NextPrime(k + 1)) {
    Tester(GetParam()).k(k).Test_QD8QC2W(GetParam().ukernel);
  }
}

TEST_P(XnnTest, n_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  Tester(GetParam()).n(1).Test_QD8QC2W(GetParam().ukernel);
}

TEST_P(XnnTest, n_div_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t n = GetParam().nr; n < GetParam().nr * 5; n += GetParam().nr) {
    Tester(GetParam())
        .n(n * GetParam().nr_scale)
        .Test_QD8QC2W(GetParam().ukernel);
  }
}

TEST_P(XnnTest, n_lt_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t n = 1; n < GetParam().nr * GetParam().nr_scale; n++) {
    for (size_t k : {size_t(5), GetParam().kblock + 7}) {
      Tester(GetParam()).n(n).k(k).Test_QD8QC2W(GetParam().ukernel);
    }
  }
}

TEST_P(XnnTest, n_gt_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t n = GetParam().nr * GetParam().nr_scale;
       n < GetParam().nr * GetParam().nr_scale * 5;
       n = xnnpack::NextPrime(n + 1)) {
    Tester(GetParam())
        .n(n)
        .k(xnnpack::NextPrime(GetParam().kblock + 1))
        .Test_QD8QC2W(GetParam().ukernel);
  }
}

INSTANTIATE_TEST_SUITE_P(qd8_qc2w_packw, XnnTest,
                         testing::ValuesIn(xnn_test_qd8_qc2w_params),
                         GetTestName);

}  // namespace
