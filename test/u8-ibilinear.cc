// clang-format off
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Specification: test/u8-ibilinear.yaml
//   Generator: tools/generate-ibilinear-test.py


#include <gtest/gtest.h>
#include "src/xnnpack/common.h"
#include "src/xnnpack/ibilinear.h"
#include "src/xnnpack/isa-checks.h"
#include "test/ibilinear-microkernel-tester.h"


TEST(U8_IBILINEAR__SCALAR_U1, channels_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  IBilinearMicrokernelTester()
    .pixels(1)
    .channels(1)
    .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u1);
}

TEST(U8_IBILINEAR__SCALAR_U1, channels_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t channels = 2; channels < 10; channels++) {
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(channels)
      .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u1);
  }
}

TEST(U8_IBILINEAR__SCALAR_U1, pixels_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 2; pixels < 3; pixels++) {
    for (size_t channels = 1; channels <= 5; channels += 1) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u1);
    }
  }
}

TEST(U8_IBILINEAR__SCALAR_U1, input_offset) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 1; pixels < 5; pixels += 1) {
    for (size_t channels = 1; channels <= 5; channels += 1) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .input_offset(7)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u1);
    }
  }
}

TEST(U8_IBILINEAR__SCALAR_U1, output_stride) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 1; pixels < 5; pixels += 1) {
    for (size_t channels = 1; channels <= 5; channels += 1) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .output_stride(7)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u1);
    }
  }
}

TEST(U8_IBILINEAR__SCALAR_U2, channels_eq_2) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  IBilinearMicrokernelTester()
    .pixels(1)
    .channels(2)
    .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u2);
}

TEST(U8_IBILINEAR__SCALAR_U2, channels_div_2) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t channels = 4; channels < 20; channels += 2) {
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(channels)
      .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u2);
  }
}

TEST(U8_IBILINEAR__SCALAR_U2, channels_lt_2) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t channels = 1; channels < 2; channels++) {
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(channels)
      .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u2);
  }
}

TEST(U8_IBILINEAR__SCALAR_U2, channels_gt_2) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t channels = 3; channels < 4; channels++) {
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(channels)
      .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u2);
  }
}

TEST(U8_IBILINEAR__SCALAR_U2, pixels_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 2; pixels < 3; pixels++) {
    for (size_t channels = 1; channels <= 10; channels += 1) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u2);
    }
  }
}

TEST(U8_IBILINEAR__SCALAR_U2, input_offset) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 1; pixels < 5; pixels += 1) {
    for (size_t channels = 1; channels <= 10; channels += 1) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .input_offset(13)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u2);
    }
  }
}

TEST(U8_IBILINEAR__SCALAR_U2, output_stride) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 1; pixels < 5; pixels += 1) {
    for (size_t channels = 1; channels <= 10; channels += 1) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .output_stride(13)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u2);
    }
  }
}

TEST(U8_IBILINEAR__SCALAR_U4, channels_eq_4) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  IBilinearMicrokernelTester()
    .pixels(1)
    .channels(4)
    .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u4);
}

TEST(U8_IBILINEAR__SCALAR_U4, channels_div_4) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t channels = 8; channels < 40; channels += 4) {
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(channels)
      .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u4);
  }
}

TEST(U8_IBILINEAR__SCALAR_U4, channels_lt_4) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t channels = 1; channels < 4; channels++) {
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(channels)
      .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u4);
  }
}

TEST(U8_IBILINEAR__SCALAR_U4, channels_gt_4) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t channels = 5; channels < 8; channels++) {
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(channels)
      .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u4);
  }
}

TEST(U8_IBILINEAR__SCALAR_U4, pixels_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 2; pixels < 3; pixels++) {
    for (size_t channels = 1; channels <= 20; channels += 3) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u4);
    }
  }
}

TEST(U8_IBILINEAR__SCALAR_U4, input_offset) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 1; pixels < 5; pixels += 1) {
    for (size_t channels = 1; channels <= 20; channels += 3) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .input_offset(23)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u4);
    }
  }
}

TEST(U8_IBILINEAR__SCALAR_U4, output_stride) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t pixels = 1; pixels < 5; pixels += 1) {
    for (size_t channels = 1; channels <= 20; channels += 3) {
      IBilinearMicrokernelTester()
        .pixels(pixels)
        .channels(channels)
        .output_stride(23)
        .Test_U8(xnn_u8_ibilinear_ukernel__scalar_u4);
    }
  }
}

#if XNN_ARCH_ARM || XNN_ARCH_ARM64
  TEST(U8_IBILINEAR__NEON_U8, channels_eq_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(8)
      .Test_U8(xnn_u8_ibilinear_ukernel__neon_u8);
  }

  TEST(U8_IBILINEAR__NEON_U8, channels_div_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t channels = 16; channels < 80; channels += 8) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__neon_u8);
    }
  }

  TEST(U8_IBILINEAR__NEON_U8, channels_lt_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t channels = 1; channels < 8; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__neon_u8);
    }
  }

  TEST(U8_IBILINEAR__NEON_U8, channels_gt_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t channels = 9; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__neon_u8);
    }
  }

  TEST(U8_IBILINEAR__NEON_U8, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__neon_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__NEON_U8, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__neon_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__NEON_U8, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__neon_u8);
      }
    }
  }
#endif  // XNN_ARCH_ARM || XNN_ARCH_ARM64


#if XNN_ARCH_ARM || XNN_ARCH_ARM64
  TEST(U8_IBILINEAR__NEON_U16, channels_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(16)
      .Test_U8(xnn_u8_ibilinear_ukernel__neon_u16);
  }

  TEST(U8_IBILINEAR__NEON_U16, channels_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t channels = 32; channels < 160; channels += 16) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__neon_u16);
    }
  }

  TEST(U8_IBILINEAR__NEON_U16, channels_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t channels = 1; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__neon_u16);
    }
  }

  TEST(U8_IBILINEAR__NEON_U16, channels_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t channels = 17; channels < 32; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__neon_u16);
    }
  }

  TEST(U8_IBILINEAR__NEON_U16, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__neon_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__NEON_U16, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__neon_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__NEON_U16, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__neon_u16);
      }
    }
  }
#endif  // XNN_ARCH_ARM || XNN_ARCH_ARM64


#if XNN_ENABLE_SSE2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(U8_IBILINEAR__SSE2_U8, channels_eq_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(8)
      .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u8);
  }

  TEST(U8_IBILINEAR__SSE2_U8, channels_div_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t channels = 16; channels < 80; channels += 8) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u8);
    }
  }

  TEST(U8_IBILINEAR__SSE2_U8, channels_lt_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t channels = 1; channels < 8; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u8);
    }
  }

  TEST(U8_IBILINEAR__SSE2_U8, channels_gt_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t channels = 9; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u8);
    }
  }

  TEST(U8_IBILINEAR__SSE2_U8, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__SSE2_U8, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__SSE2_U8, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u8);
      }
    }
  }
#endif  // XNN_ENABLE_SSE2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_SSE2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(U8_IBILINEAR__SSE2_U16, channels_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(16)
      .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u16);
  }

  TEST(U8_IBILINEAR__SSE2_U16, channels_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t channels = 32; channels < 160; channels += 16) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u16);
    }
  }

  TEST(U8_IBILINEAR__SSE2_U16, channels_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t channels = 1; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u16);
    }
  }

  TEST(U8_IBILINEAR__SSE2_U16, channels_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t channels = 17; channels < 32; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u16);
    }
  }

  TEST(U8_IBILINEAR__SSE2_U16, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__SSE2_U16, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__SSE2_U16, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse2);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse2_u16);
      }
    }
  }
#endif  // XNN_ENABLE_SSE2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_SSE41 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(U8_IBILINEAR__SSE41_U8, channels_eq_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(8)
      .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u8);
  }

  TEST(U8_IBILINEAR__SSE41_U8, channels_div_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t channels = 16; channels < 80; channels += 8) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u8);
    }
  }

  TEST(U8_IBILINEAR__SSE41_U8, channels_lt_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t channels = 1; channels < 8; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u8);
    }
  }

  TEST(U8_IBILINEAR__SSE41_U8, channels_gt_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t channels = 9; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u8);
    }
  }

  TEST(U8_IBILINEAR__SSE41_U8, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__SSE41_U8, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__SSE41_U8, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u8);
      }
    }
  }
#endif  // XNN_ENABLE_SSE41 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_SSE41 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(U8_IBILINEAR__SSE41_U16, channels_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(16)
      .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u16);
  }

  TEST(U8_IBILINEAR__SSE41_U16, channels_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t channels = 32; channels < 160; channels += 16) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u16);
    }
  }

  TEST(U8_IBILINEAR__SSE41_U16, channels_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t channels = 1; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u16);
    }
  }

  TEST(U8_IBILINEAR__SSE41_U16, channels_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t channels = 17; channels < 32; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u16);
    }
  }

  TEST(U8_IBILINEAR__SSE41_U16, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__SSE41_U16, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__SSE41_U16, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_sse4_1);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__sse41_u16);
      }
    }
  }
#endif  // XNN_ENABLE_SSE41 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U8, channels_eq_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(8)
      .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u8);
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U8, channels_div_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 16; channels < 80; channels += 8) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u8);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U8, channels_lt_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 1; channels < 8; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u8);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U8, channels_gt_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 9; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u8);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U8, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U8, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U8, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u8);
      }
    }
  }
#endif  // XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD


#if XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U16, channels_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(16)
      .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u16);
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U16, channels_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 32; channels < 160; channels += 16) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u16);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U16, channels_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 1; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u16);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U16, channels_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 17; channels < 32; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u16);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U16, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U16, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_DOT16X2_U16, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_dot16x2_u16);
      }
    }
  }
#endif  // XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD


#if XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U8, channels_eq_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(8)
      .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u8);
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U8, channels_div_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 16; channels < 80; channels += 8) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u8);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U8, channels_lt_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 1; channels < 8; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u8);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U8, channels_gt_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 9; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u8);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U8, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U8, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u8);
      }
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U8, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 40; channels += 7) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(43)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u8);
      }
    }
  }
#endif  // XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD


#if XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U16, channels_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    IBilinearMicrokernelTester()
      .pixels(1)
      .channels(16)
      .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u16);
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U16, channels_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 32; channels < 160; channels += 16) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u16);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U16, channels_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 1; channels < 16; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u16);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U16, channels_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t channels = 17; channels < 32; channels++) {
      IBilinearMicrokernelTester()
        .pixels(1)
        .channels(channels)
        .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u16);
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U16, pixels_gt_1) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 2; pixels < 3; pixels++) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U16, input_offset) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .input_offset(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u16);
      }
    }
  }

  TEST(U8_IBILINEAR__WASMSIMD_MUL32_U16, output_stride) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t pixels = 1; pixels < 5; pixels += 1) {
      for (size_t channels = 1; channels <= 80; channels += 15) {
        IBilinearMicrokernelTester()
          .pixels(pixels)
          .channels(channels)
          .output_stride(83)
          .Test_U8(xnn_u8_ibilinear_ukernel__wasmsimd_mul32_u16);
      }
    }
  }
#endif  // XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
