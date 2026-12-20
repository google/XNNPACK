// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <string>

#include <gtest/gtest.h>
#include "src/xnnpack/common.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/packw.h"
#include "test/packw-microkernel-tester.h"

namespace {

struct XnnTestParam {
  const char* name;
  xnn_x16_packw_gemm_goi_ukernel_fn ukernel;
  uint64_t arch_flags;
  size_t nr, kr, sr, kblock, nr_scale;
};

class XnnTest : public testing::TestWithParam<XnnTestParam> {};

std::string GetTestName(
    const testing::TestParamInfo<XnnTest::ParamType>& info) {
  return info.param.name;
}

#define XNN_UKERNEL(arch_flags, ukernel, nr, kr, sr, kblock, nr_scale) \
  {#ukernel, ukernel, arch_flags, nr, kr, sr, kblock, nr_scale},
#define XNN_GIO_UKERNEL(arch_flags, ukernel, nr, kr, sr, kblock, nr_scale)

const XnnTestParam xnn_test_params[] = {
#include "src/x16-packw/x16-packw.inc"
};

#undef XNN_UKERNEL
#undef XNN_GIO_UKERNEL

TEST_P(XnnTest, k_eq_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .n(GetParam().nr * GetParam().nr_scale)
      .k(GetParam().kblock)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .Test_X16(GetParam().ukernel);
}

TEST_P(XnnTest, n_stride) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .g(2)
      .n(GetParam().nr * GetParam().nr_scale * 2 + 2)
      .k(GetParam().kblock + 1)
      .n_stride(GetParam().kblock + 17)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .Test_X16(GetParam().ukernel);
}

TEST_P(XnnTest, k_div_kblock) {
  if (GetParam().kblock <= 1) {
    GTEST_SKIP();
  }
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .n(GetParam().nr * GetParam().nr_scale)
      .k(GetParam().kblock * 5)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .Test_X16(GetParam().ukernel);
}

TEST_P(XnnTest, k_lt_kblock) {
  if (GetParam().kblock <= 1) {
    GTEST_SKIP();
  }
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < GetParam().kblock; k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .Test_X16(GetParam().ukernel);
  }
}

TEST_P(XnnTest, k_gt_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = GetParam().kblock + 1;
       k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2); k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .Test_X16(GetParam().ukernel);
  }
}

TEST_P(XnnTest, n_eq_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
       k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .Test_X16(GetParam().ukernel);
  }
}

TEST_P(XnnTest, n_div_nr) {
  if (GetParam().nr <= 1 || GetParam().nr_scale != 1) {
    GTEST_SKIP();
  }
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
       k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * 2 * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .Test_X16(GetParam().ukernel);
  }
}

TEST_P(XnnTest, n_lt_nr) {
  if (GetParam().nr <= 1 || GetParam().nr_scale != 1) {
    GTEST_SKIP();
  }
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
       k++) {
    for (size_t n = 1; n < GetParam().nr * GetParam().nr_scale; n++) {
      PackWMicrokernelTester()
          .n(n)
          .k(k)
          .nr(GetParam().nr * GetParam().nr_scale)
          .kr(GetParam().kr)
          .sr(GetParam().sr)
          .Test_X16(GetParam().ukernel);
    }
  }
}

TEST_P(XnnTest, n_gt_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
       k++) {
    if (GetParam().nr_scale == 1) {
      for (size_t n = GetParam().nr + 1;
           n < (GetParam().nr == 1 ? 4 : GetParam().nr * 2); n++) {
        PackWMicrokernelTester()
            .n(n)
            .k(k)
            .nr(GetParam().nr)
            .kr(GetParam().kr)
            .sr(GetParam().sr)
            .Test_X16(GetParam().ukernel);
      }
    } else {
      for (size_t n = (GetParam().nr + 1) * GetParam().nr_scale;
           n <
           (GetParam().nr == 1 ? 4 : GetParam().nr * 2) * GetParam().nr_scale;
           n += 1 * GetParam().nr_scale) {
        PackWMicrokernelTester()
            .n(n)
            .k(k)
            .nr(GetParam().nr * GetParam().nr_scale)
            .kr(GetParam().kr)
            .sr(GetParam().sr)
            .Test_X16(GetParam().ukernel);
      }
    }
  }
}

TEST_P(XnnTest, g_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t g = 2; g <= 3; g++) {
    for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
         k++) {
      if (GetParam().nr_scale == 1) {
        for (size_t n = GetParam().nr + 1;
             n < (GetParam().nr == 1 ? 4 : GetParam().nr * 2); n++) {
          PackWMicrokernelTester()
              .g(g)
              .n(n)
              .k(k)
              .nr(GetParam().nr)
              .kr(GetParam().kr)
              .sr(GetParam().sr)
              .Test_X16(GetParam().ukernel);
        }
      } else {
        for (size_t n = (GetParam().nr + 1) * GetParam().nr_scale;
             n <
             (GetParam().nr == 1 ? 4 : GetParam().nr * 2) * GetParam().nr_scale;
             n += 1 * GetParam().nr_scale) {
          PackWMicrokernelTester()
              .g(g)
              .n(n)
              .k(k)
              .nr(GetParam().nr * GetParam().nr_scale)
              .kr(GetParam().kr)
              .sr(GetParam().sr)
              .Test_X16(GetParam().ukernel);
        }
      }
    }
  }
}

TEST_P(XnnTest, null_bias) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t g = 2; g <= 3; g++) {
    for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
         k++) {
      if (GetParam().nr_scale == 1) {
        for (size_t n = GetParam().nr + 1;
             n < (GetParam().nr == 1 ? 4 : GetParam().nr * 2); n++) {
          PackWMicrokernelTester()
              .nullbias(true)
              .g(g)
              .n(n)
              .k(k)
              .nr(GetParam().nr)
              .kr(GetParam().kr)
              .sr(GetParam().sr)
              .Test_X16(GetParam().ukernel);
        }
      } else {
        for (size_t n = (GetParam().nr + 1) * GetParam().nr_scale;
             n <
             (GetParam().nr == 1 ? 4 : GetParam().nr * 2) * GetParam().nr_scale;
             n += 1 * GetParam().nr_scale) {
          PackWMicrokernelTester()
              .nullbias(true)
              .g(g)
              .n(n)
              .k(k)
              .nr(GetParam().nr * GetParam().nr_scale)
              .kr(GetParam().kr)
              .sr(GetParam().sr)
              .Test_X16(GetParam().ukernel);
        }
      }
    }
  }
}
TEST_P(XnnTest, extra_bytes) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  const size_t nr = GetParam().nr * GetParam().nr_scale;
  const size_t rem = nr > 3 ? 3 : 1;
  for (size_t n : {rem, nr, nr * 2 + rem}) {
    PackWMicrokernelTester()
        .g(2)
        .n(n)
        .k(GetParam().kblock + 1)
        .nr(nr)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .extra_bytes(2 * sizeof(float))
        .Test_X16(GetParam().ukernel);
  }
}

INSTANTIATE_TEST_SUITE_P(x16_packw, XnnTest, testing::ValuesIn(xnn_test_params),
                         GetTestName);

struct XnnTestGIOParam {
  const char* name;
  xnn_x16_packw_gemm_gio_ukernel_fn ukernel;
  uint64_t arch_flags;
  size_t nr, kr, sr, kblock, nr_scale;
};

class XnnTestGIO : public testing::TestWithParam<XnnTestGIOParam> {};

std::string GetTestGIOName(
    const testing::TestParamInfo<XnnTestGIO::ParamType>& info) {
  return info.param.name;
}

#define XNN_GIO_UKERNEL(arch_flags, ukernel, nr, kr, sr, kblock, nr_scale) \
  {#ukernel, ukernel, arch_flags, nr, kr, sr, kblock, nr_scale},
#define XNN_UKERNEL(arch_flags, ukernel, nr, kr, sr, kblock, nr_scale)

const XnnTestGIOParam xnn_test_gio_params[] = {
#include "src/x16-packw/x16-packw.inc"
};

#undef XNN_UKERNEL
#undef XNN_GIO_UKERNEL

TEST_P(XnnTestGIO, k_eq_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .n(GetParam().nr * GetParam().nr_scale)
      .k(GetParam().kblock)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .TestGIO_X16(GetParam().ukernel);
}

TEST_P(XnnTestGIO, k_stride) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  const size_t n = GetParam().nr * GetParam().nr_scale * 2 + 2;
  PackWMicrokernelTester()
      .n(n)
      .k(GetParam().kblock + 1)
      .k_stride(n + 17)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .TestGIO_X16(GetParam().ukernel);
}

TEST_P(XnnTestGIO, k_div_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .n(GetParam().nr * GetParam().nr_scale)
      .k(GetParam().kblock * 5)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .TestGIO_X16(GetParam().ukernel);
}

TEST_P(XnnTestGIO, k_lt_kblock) {
  if (GetParam().kblock <= 1) {
    GTEST_SKIP();
  }
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < GetParam().kblock; k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .TestGIO_X16(GetParam().ukernel);
  }
}

TEST_P(XnnTestGIO, k_gt_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = GetParam().kblock + 1;
       k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2); k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .TestGIO_X16(GetParam().ukernel);
  }
}

TEST_P(XnnTestGIO, n_eq_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
       k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .TestGIO_X16(GetParam().ukernel);
  }
}

TEST_P(XnnTestGIO, n_div_nr) {
  if (GetParam().nr <= 1 || GetParam().nr_scale != 1) {
    GTEST_SKIP();
  }
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
       k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * 2 * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .TestGIO_X16(GetParam().ukernel);
  }
}

TEST_P(XnnTestGIO, n_lt_nr) {
  if (GetParam().nr <= 1 || GetParam().nr_scale != 1) {
    GTEST_SKIP();
  }
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
       k++) {
    for (size_t n = 1; n < GetParam().nr * GetParam().nr_scale; n++) {
      PackWMicrokernelTester()
          .n(n)
          .k(k)
          .nr(GetParam().nr * GetParam().nr_scale)
          .kr(GetParam().kr)
          .sr(GetParam().sr)
          .TestGIO_X16(GetParam().ukernel);
    }
  }
}

TEST_P(XnnTestGIO, n_gt_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
       k++) {
    if (GetParam().nr_scale == 1) {
      for (size_t n = GetParam().nr + 1;
           n < (GetParam().nr == 1 ? 4 : GetParam().nr * 2); n++) {
        PackWMicrokernelTester()
            .n(n)
            .k(k)
            .nr(GetParam().nr)
            .kr(GetParam().kr)
            .sr(GetParam().sr)
            .TestGIO_X16(GetParam().ukernel);
      }
    } else {
      for (size_t n = (GetParam().nr + 1) * GetParam().nr_scale;
           n <
           (GetParam().nr == 1 ? 4 : GetParam().nr * 2) * GetParam().nr_scale;
           n += 1 * GetParam().nr_scale) {
        PackWMicrokernelTester()
            .n(n)
            .k(k)
            .nr(GetParam().nr * GetParam().nr_scale)
            .kr(GetParam().kr)
            .sr(GetParam().sr)
            .TestGIO_X16(GetParam().ukernel);
      }
    }
  }
}

TEST_P(XnnTestGIO, g_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t g = 2; g <= 3; g++) {
    for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
         k++) {
      if (GetParam().nr_scale == 1) {
        for (size_t n = GetParam().nr + 1;
             n < (GetParam().nr == 1 ? 4 : GetParam().nr * 2); n++) {
          PackWMicrokernelTester()
              .g(g)
              .n(n)
              .k(k)
              .nr(GetParam().nr)
              .kr(GetParam().kr)
              .sr(GetParam().sr)
              .TestGIO_X16(GetParam().ukernel);
        }
      } else {
        for (size_t n = (GetParam().nr + 1) * GetParam().nr_scale;
             n <
             (GetParam().nr == 1 ? 4 : GetParam().nr * 2) * GetParam().nr_scale;
             n += 1 * GetParam().nr_scale) {
          PackWMicrokernelTester()
              .g(g)
              .n(n)
              .k(k)
              .nr(GetParam().nr * GetParam().nr_scale)
              .kr(GetParam().kr)
              .sr(GetParam().sr)
              .TestGIO_X16(GetParam().ukernel);
        }
      }
    }
  }
}

TEST_P(XnnTestGIO, null_bias) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t g = 2; g <= 3; g++) {
    for (size_t k = 1; k < (GetParam().kblock == 1 ? 4 : GetParam().kblock * 2);
         k++) {
      if (GetParam().nr_scale == 1) {
        for (size_t n = GetParam().nr + 1;
             n < (GetParam().nr == 1 ? 4 : GetParam().nr * 2); n++) {
          PackWMicrokernelTester()
              .nullbias(true)
              .g(g)
              .n(n)
              .k(k)
              .nr(GetParam().nr)
              .kr(GetParam().kr)
              .sr(GetParam().sr)
              .TestGIO_X16(GetParam().ukernel);
        }
      } else {
        for (size_t n = (GetParam().nr + 1) * GetParam().nr_scale;
             n <
             (GetParam().nr == 1 ? 4 : GetParam().nr * 2) * GetParam().nr_scale;
             n += 1 * GetParam().nr_scale) {
          PackWMicrokernelTester()
              .nullbias(true)
              .g(g)
              .n(n)
              .k(k)
              .nr(GetParam().nr * GetParam().nr_scale)
              .kr(GetParam().kr)
              .sr(GetParam().sr)
              .TestGIO_X16(GetParam().ukernel);
        }
      }
    }
  }
}

TEST_P(XnnTestGIO, extra_bytes) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  const size_t nr = GetParam().nr * GetParam().nr_scale;
  const size_t rem = nr > 3 ? 3 : 1;
  for (size_t n : {rem, nr, nr * 2 + rem}) {
    PackWMicrokernelTester()
        .g(2)
        .n(n)
        .k(GetParam().kblock + 1)
        .nr(nr)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .extra_bytes(2 * sizeof(float))
        .TestGIO_X16(GetParam().ukernel);
  }
}

INSTANTIATE_TEST_SUITE_P(x16_packw_gio, XnnTestGIO,
                         testing::ValuesIn(xnn_test_gio_params),
                         GetTestGIOName);

}  // namespace
