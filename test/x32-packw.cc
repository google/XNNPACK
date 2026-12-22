// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>

#include <gtest/gtest.h>
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/packw.h"
#include "test/packw-microkernel-tester.h"

#if XNN_PLATFORM_LINUX && XNN_HAS_MMAP
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

struct XnnTestParam {
  const char* name;
  xnn_x32_packw_gemm_goi_ukernel_fn ukernel;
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
#include "src/x32-packw/x32-packw.inc"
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
      .Test_X32(GetParam().ukernel);
}

TEST_P(XnnTest, n_stride) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .g(2)
      .n(GetParam().nr * GetParam().nr_scale * 2 + 1)
      .k(GetParam().kblock + 1)
      .n_stride(GetParam().kblock + 17)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .Test_X32(GetParam().ukernel);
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
      .Test_X32(GetParam().ukernel);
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
        .Test_X32(GetParam().ukernel);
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
        .Test_X32(GetParam().ukernel);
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
        .Test_X32(GetParam().ukernel);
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
        .Test_X32(GetParam().ukernel);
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
          .Test_X32(GetParam().ukernel);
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
            .Test_X32(GetParam().ukernel);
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
            .Test_X32(GetParam().ukernel);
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
              .Test_X32(GetParam().ukernel);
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
              .Test_X32(GetParam().ukernel);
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
              .Test_X32(GetParam().ukernel);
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
              .Test_X32(GetParam().ukernel);
        }
      }
    }
  }
}

#if XNN_PLATFORM_LINUX && XNN_HAS_MMAP
TEST_P(XnnTest, n_lt_nr_guard_page) {
  const size_t nr = GetParam().nr * GetParam().nr_scale;
  if (nr <= 1) {
    GTEST_SKIP();
  }
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  const int64_t page_size_raw = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page_size_raw, 0);
  const size_t page_size = static_cast<size_t>(page_size_raw);

  const size_t k =
      round_up_po2(GetParam().kblock, GetParam().kr * GetParam().sr);
  const size_t n_stride = k + 17;
  const size_t test_ns[] = {1, nr / 2, nr / 2 + 1, nr - 1};
  for (size_t n : test_ns) {
    if (n == 0 || n >= nr) {
      continue;
    }
    const size_t weights_bytes = n * n_stride * sizeof(uint32_t);
    const size_t data_bytes = round_up(weights_bytes, page_size);
    const size_t total_bytes = data_bytes + page_size;
    void* mapping = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapping, MAP_FAILED);
    // Guard page immediately after weights catches strided OOB reads.
    if (mprotect(static_cast<char*>(mapping) + data_bytes, page_size,
                 PROT_NONE) != 0) {
      munmap(mapping, total_bytes);
      FAIL() << "mprotect failed";
    }

    uint32_t* weights =
        reinterpret_cast<uint32_t*>(static_cast<char*>(mapping) + data_bytes) -
        n * n_stride;
    std::iota(weights, weights + n * n_stride, UINT32_C(1));

    xnnpack::Buffer<uint32_t> bias(n);
    std::iota(bias.begin(), bias.end(), UINT32_C(0x80000000));
    xnnpack::Buffer<uint32_t, XNN_ALLOCATION_ALIGNMENT> packed_w(nr * k + nr);
    xnnpack::Buffer<uint32_t> packed_w_ref(nr * k + nr);
    const uint32_t pad_value = UINT32_C(0xDEADBEEF);
    std::fill(packed_w.begin(), packed_w.end(), UINT32_C(0x12345678));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), pad_value);

    xnn_pack_f32_gemm_goi_w(
        /*g=*/1, n, k, nr, GetParam().kr, GetParam().sr, n_stride,
        reinterpret_cast<const float*>(weights),
        reinterpret_cast<const float*>(bias.data()), /*scale=*/nullptr,
        reinterpret_cast<float*>(packed_w_ref.data()), /*extra_bytes=*/0,
        /*params=*/nullptr);

    GetParam().ukernel(/*g=*/1, n, k, nr, GetParam().kr, GetParam().sr,
                       n_stride, weights, bias.data(), /*scale=*/nullptr,
                       packed_w.data(), /*extra_bytes=*/0, /*params=*/nullptr);

    munmap(mapping, total_bytes);

    for (size_t i = 0; i < packed_w.size(); i++) {
      if (packed_w_ref[i] != pad_value) {
        ASSERT_EQ(packed_w[i], packed_w_ref[i])
            << "at position " << i << " / " << packed_w.size() << ", n " << n
            << ", k " << k;
      }
    }
  }
}
#endif  // XNN_PLATFORM_LINUX && XNN_HAS_MMAP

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
        .Test_X32(GetParam().ukernel);
  }
}

INSTANTIATE_TEST_SUITE_P(x32_packw, XnnTest, testing::ValuesIn(xnn_test_params),
                         GetTestName);

struct XnnTestGIOParam {
  const char* name;
  xnn_x32_packw_gemm_gio_ukernel_fn ukernel;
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
#include "src/x32-packw/x32-packw.inc"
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
      .TestGIO_X32(GetParam().ukernel);
}

TEST_P(XnnTestGIO, null_bias) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .nullbias(true)
      .n(GetParam().nr * GetParam().nr_scale)
      .k(GetParam().kblock)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .TestGIO_X32(GetParam().ukernel);
}

TEST_P(XnnTestGIO, k_div_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .n(GetParam().nr * GetParam().nr_scale)
      .k(GetParam().kblock * 5)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .TestGIO_X32(GetParam().ukernel);
}

TEST_P(XnnTestGIO, k_lt_kblock) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t k = 1; k < GetParam().kblock; k++) {
    PackWMicrokernelTester()
        .n(GetParam().nr * GetParam().nr_scale)
        .k(k)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .TestGIO_X32(GetParam().ukernel);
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
        .TestGIO_X32(GetParam().ukernel);
  }
}

TEST_P(XnnTestGIO, n_eq_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .n(GetParam().nr * GetParam().nr_scale)
      .k(GetParam().kblock)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .TestGIO_X32(GetParam().ukernel);
}

TEST_P(XnnTestGIO, n_div_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t n = GetParam().nr * 2 * GetParam().nr_scale;
       n < GetParam().nr * 5 * GetParam().nr_scale; n += GetParam().nr) {
    PackWMicrokernelTester()
        .n(n)
        .k(GetParam().kblock)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .TestGIO_X32(GetParam().ukernel);
  }
}

TEST_P(XnnTestGIO, n_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  PackWMicrokernelTester()
      .nullbias(true)
      .n(1)
      .k(GetParam().kblock)
      .nr(GetParam().nr * GetParam().nr_scale)
      .kr(GetParam().kr)
      .sr(GetParam().sr)
      .TestGIO_X32(GetParam().ukernel);
}

TEST_P(XnnTestGIO, n_lt_nr) {
  TEST_REQUIRES_ARCH_FLAGS(GetParam().arch_flags);
  for (size_t n = 1; n < GetParam().nr * GetParam().nr_scale; n++) {
    PackWMicrokernelTester()
        .n(n)
        .k(GetParam().kblock)
        .nr(GetParam().nr * GetParam().nr_scale)
        .kr(GetParam().kr)
        .sr(GetParam().sr)
        .TestGIO_X32(GetParam().ukernel);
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
            .TestGIO_X32(GetParam().ukernel);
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
            .TestGIO_X32(GetParam().ukernel);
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
              .TestGIO_X32(GetParam().ukernel);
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
              .TestGIO_X32(GetParam().ukernel);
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
        .TestGIO_X32(GetParam().ukernel);
  }
}

INSTANTIATE_TEST_SUITE_P(x32_packw_gio, XnnTestGIO,
                         testing::ValuesIn(xnn_test_gio_params),
                         GetTestGIOName);

}  // namespace
