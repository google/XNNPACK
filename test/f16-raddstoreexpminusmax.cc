// clang-format off
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Specification: test/f16-raddstoreexpminusmax.yaml
//   Generator: tools/generate-raddstoreexpminusmax-test.py


#include <gtest/gtest.h>
#include "src/xnnpack/common.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/raddstoreexpminusmax.h"
#include "test/raddstoreexpminusmax-microkernel-tester.h"


TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__SCALAR_RR1_P2_U1, elements_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  RAddStoreExpMinusMaxMicrokernelTester()
    .elements(1)
    .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__scalar_rr1_p2_u1, nullptr);
}

TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__SCALAR_RR1_P2_U1, elements_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t elements = 2; elements < 10; elements++) {
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(elements)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__scalar_rr1_p2_u1, nullptr);
  }
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U1, elements_eq_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  RAddStoreExpMinusMaxMicrokernelTester()
    .elements(1)
    .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u1, nullptr);
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U1, elements_gt_1) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t elements = 2; elements < 10; elements++) {
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(elements)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u1, nullptr);
  }
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U2_ACC2, elements_eq_2) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  RAddStoreExpMinusMaxMicrokernelTester()
    .elements(2)
    .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u2_acc2, nullptr);
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U2_ACC2, elements_div_2) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t elements = 4; elements < 20; elements += 2) {
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(elements)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u2_acc2, nullptr);
  }
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U2_ACC2, elements_lt_2) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t elements = 1; elements < 2; elements++) {
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(elements)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u2_acc2, nullptr);
  }
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U2_ACC2, elements_gt_2) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t elements = 3; elements < 4; elements++) {
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(elements)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u2_acc2, nullptr);
  }
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U4_ACC4, elements_eq_4) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  RAddStoreExpMinusMaxMicrokernelTester()
    .elements(4)
    .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u4_acc4, nullptr);
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U4_ACC4, elements_div_4) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t elements = 8; elements < 40; elements += 4) {
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(elements)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u4_acc4, nullptr);
  }
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U4_ACC4, elements_lt_4) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t elements = 1; elements < 4; elements++) {
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(elements)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u4_acc4, nullptr);
  }
}

TEST(F16_RADDSTOREEXPMINUSMAX__SCALAR_RR2_P2_U4_ACC4, elements_gt_4) {
  TEST_REQUIRES_ARCH_FLAGS(0);
  for (size_t elements = 5; elements < 8; elements++) {
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(elements)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__scalar_rr2_p2_u4_acc4, nullptr);
  }
}

#if XNN_ENABLE_AVX512FP16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U32, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u32, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U32, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u32, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U32, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u32, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U32, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u32, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX512FP16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512FP16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U64_ACC2, elements_eq_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(64)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u64_acc2, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U64_ACC2, elements_div_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 128; elements < 640; elements += 64) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u64_acc2, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U64_ACC2, elements_lt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 1; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u64_acc2, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U64_ACC2, elements_gt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 65; elements < 128; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u64_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX512FP16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512FP16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U128_ACC4, elements_eq_128) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(128)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u128_acc4, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U128_ACC4, elements_div_128) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 256; elements < 1280; elements += 128) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u128_acc4, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U128_ACC4, elements_lt_128) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 1; elements < 128; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u128_acc4, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__AVX512FP16_RR2_P2_U128_ACC4, elements_gt_128) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512fp16);
    for (size_t elements = 129; elements < 256; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__avx512fp16_rr2_p2_u128_acc4, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX512FP16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U8, elements_eq_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(8)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u8, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U8, elements_div_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 16; elements < 80; elements += 8) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u8, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U8, elements_lt_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 1; elements < 8; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u8, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U8, elements_gt_8) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 9; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u8, nullptr);
    }
  }
#endif  // XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U16_ACC2, elements_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(16)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u16_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U16_ACC2, elements_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 32; elements < 160; elements += 16) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u16_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U16_ACC2, elements_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 1; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u16_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U16_ACC2, elements_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 17; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u16_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U32_ACC4, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u32_acc4, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U32_ACC4, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u32_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U32_ACC4, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u32_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__F16C_RR1_P2_U32_ACC4, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_f16c);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__f16c_rr1_p2_u32_acc4, nullptr);
    }
  }
#endif  // XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512F && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U16, elements_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(16)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u16, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U16, elements_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 32; elements < 160; elements += 16) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u16, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U16, elements_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 1; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u16, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U16, elements_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 17; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u16, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX512F && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512F && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U32_ACC2, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u32_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U32_ACC2, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u32_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U32_ACC2, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u32_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U32_ACC2, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u32_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX512F && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX512F && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U64_ACC4, elements_eq_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(64)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u64_acc4, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U64_ACC4, elements_div_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 128; elements < 640; elements += 64) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u64_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U64_ACC4, elements_lt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 1; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u64_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX512F_RR1_P2_U64_ACC4, elements_gt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx512f);
    for (size_t elements = 65; elements < 128; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx512f_rr1_p2_u64_acc4, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX512F && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U16, elements_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(16)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u16, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U16, elements_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 32; elements < 160; elements += 16) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u16, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U16, elements_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 1; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u16, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U16, elements_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 17; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u16, nullptr);
    }
  }
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U16_ACC2, elements_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(16)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u16_acc2, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U16_ACC2, elements_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 32; elements < 160; elements += 16) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u16_acc2, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U16_ACC2, elements_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 1; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u16_acc2, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U16_ACC2, elements_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 17; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u16_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32, nullptr);
    }
  }
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32_ACC2, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32_acc2, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32_ACC2, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32_acc2, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32_ACC2, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32_acc2, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32_ACC2, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32_ACC4, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32_acc4, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32_ACC4, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32_acc4, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32_ACC4, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32_acc4, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__NEONFP16ARITH_RR2_P2_U32_ACC4, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_neon_fp16_arith);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__neonfp16arith_rr2_p2_u32_acc4, nullptr);
    }
  }
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U16, elements_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(16)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u16, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U16, elements_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 32; elements < 160; elements += 16) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u16, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U16, elements_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u16, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U16, elements_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 17; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u16, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U16_ACC2, elements_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(16)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u16_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U16_ACC2, elements_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 32; elements < 160; elements += 16) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u16_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U16_ACC2, elements_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u16_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U16_ACC2, elements_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 17; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u16_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32_ACC2, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32_ACC2, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32_ACC2, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32_ACC2, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32_ACC4, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32_acc4, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32_ACC4, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32_ACC4, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U32_ACC4, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u32_acc4, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40, elements_eq_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(40)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40, elements_div_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 80; elements < 400; elements += 40) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40, elements_lt_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 40; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40, elements_gt_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 41; elements < 80; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40_ACC2, elements_eq_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(40)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40_ACC2, elements_div_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 80; elements < 400; elements += 40) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40_ACC2, elements_lt_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 40; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40_ACC2, elements_gt_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 41; elements < 80; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40_ACC5, elements_eq_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(40)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40_acc5, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40_ACC5, elements_div_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 80; elements < 400; elements += 40) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40_acc5, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40_ACC5, elements_lt_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 40; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40_acc5, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U40_ACC5, elements_gt_40) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 41; elements < 80; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u40_acc5, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48, elements_eq_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(48)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48, elements_div_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 96; elements < 480; elements += 48) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48, elements_lt_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 48; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48, elements_gt_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 49; elements < 96; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48_ACC2, elements_eq_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(48)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48_ACC2, elements_div_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 96; elements < 480; elements += 48) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48_ACC2, elements_lt_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 48; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48_ACC2, elements_gt_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 49; elements < 96; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48_ACC3, elements_eq_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(48)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48_acc3, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48_ACC3, elements_div_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 96; elements < 480; elements += 48) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48_acc3, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48_ACC3, elements_lt_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 48; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48_acc3, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U48_ACC3, elements_gt_48) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 49; elements < 96; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u48_acc3, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64, elements_eq_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(64)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64, elements_div_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 128; elements < 640; elements += 64) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64, elements_lt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64, elements_gt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 65; elements < 128; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64_ACC2, elements_eq_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(64)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64_ACC2, elements_div_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 128; elements < 640; elements += 64) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64_ACC2, elements_lt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64_ACC2, elements_gt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 65; elements < 128; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64_ACC4, elements_eq_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(64)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64_acc4, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64_ACC4, elements_div_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 128; elements < 640; elements += 64) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64_ACC4, elements_lt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 1; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__AVX2_RR1_P2_U64_ACC4, elements_gt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_x86_avx2);
    for (size_t elements = 65; elements < 128; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__avx2_rr1_p2_u64_acc4, nullptr);
    }
  }
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)


#if XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV
  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U1V, elements_eq_1v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(1 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t))
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u1v, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U1V, elements_div_1v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 2 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements < 10 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements += 1 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t)) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u1v, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U1V, elements_lt_1v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 1;
                elements < 1 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u1v, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U1V, elements_gt_1v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 1 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t) + 1;
                elements < 10 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements += 2) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u1v, nullptr);
    }
  }
#endif  // XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV


#if XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV
  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U2V, elements_eq_2v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(2 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t))
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u2v, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U2V, elements_div_2v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 4 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements < 20 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements += 2 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t)) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u2v, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U2V, elements_lt_2v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 1;
                elements < 2 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u2v, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U2V, elements_gt_2v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 2 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t) + 1;
                elements < 4 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements += 4) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u2v, nullptr);
    }
  }
#endif  // XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV


#if XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV
  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U4V, elements_eq_4v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(4 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t))
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u4v, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U4V, elements_div_4v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 8 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements < 40 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements += 4 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t)) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u4v, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U4V, elements_lt_4v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 1;
                elements < 4 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u4v, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__RVVFP16ARITH_RR2_P2_U4V, elements_gt_4v) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_riscv_vector_fp16_arith);
    for (size_t elements = 4 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t) + 1;
                elements < 8 * xnn_init_hardware_config()->vlenb / sizeof(uint16_t);
                elements += 8) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__rvvfp16arith_rr2_p2_u4v, nullptr);
    }
  }
#endif  // XNN_ENABLE_RISCV_FP16_VECTOR && XNN_ARCH_RISCV


#if XNN_ARCH_WASMRELAXEDSIMDFP16
  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U8, elements_eq_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(8)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u8, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U8, elements_div_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 16; elements < 80; elements += 8) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u8, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U8, elements_lt_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 1; elements < 8; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u8, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U8, elements_gt_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 9; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u8, nullptr);
    }
  }
#endif  // XNN_ARCH_WASMRELAXEDSIMDFP16


#if XNN_ARCH_WASMRELAXEDSIMDFP16
  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U16_ACC2, elements_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(16)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u16_acc2, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U16_ACC2, elements_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 32; elements < 160; elements += 16) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u16_acc2, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U16_ACC2, elements_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 1; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u16_acc2, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U16_ACC2, elements_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 17; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u16_acc2, nullptr);
    }
  }
#endif  // XNN_ARCH_WASMRELAXEDSIMDFP16


#if XNN_ARCH_WASMRELAXEDSIMDFP16
  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U32_ACC4, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u32_acc4, nullptr);
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U32_ACC4, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u32_acc4, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U32_ACC4, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u32_acc4, nullptr);
    }
  }

  TEST(F16_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMDFP16_RR2_P2_U32_ACC4, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_raddstoreexpminusmax_ukernel__wasmrelaxedsimdfp16_rr2_p2_u32_acc4, nullptr);
    }
  }
#endif  // XNN_ARCH_WASMRELAXEDSIMDFP16


#if XNN_ARCH_WASMRELAXEDSIMD
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U4, elements_eq_4) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(4)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u4, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U4, elements_div_4) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 8; elements < 40; elements += 4) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U4, elements_lt_4) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 1; elements < 4; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U4, elements_gt_4) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 5; elements < 8; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u4, nullptr);
    }
  }
#endif  // XNN_ARCH_WASMRELAXEDSIMD


#if XNN_ARCH_WASMRELAXEDSIMD
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U8_ACC2, elements_eq_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(8)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u8_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U8_ACC2, elements_div_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 16; elements < 80; elements += 8) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u8_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U8_ACC2, elements_lt_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 1; elements < 8; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u8_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U8_ACC2, elements_gt_8) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 9; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u8_acc2, nullptr);
    }
  }
#endif  // XNN_ARCH_WASMRELAXEDSIMD


#if XNN_ARCH_WASMRELAXEDSIMD
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U16_ACC4, elements_eq_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(16)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u16_acc4, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U16_ACC4, elements_div_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 32; elements < 160; elements += 16) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u16_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U16_ACC4, elements_lt_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 1; elements < 16; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u16_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__WASMRELAXEDSIMD_RR1_P2_U16_ACC4, elements_gt_16) {
    TEST_REQUIRES_ARCH_FLAGS(0);
    for (size_t elements = 17; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u16_acc4, nullptr);
    }
  }
#endif  // XNN_ARCH_WASMRELAXEDSIMD


#if XNN_ENABLE_HVX && XNN_ARCH_HEXAGON
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U32, elements_eq_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(32)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u32, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U32, elements_div_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 64; elements < 320; elements += 32) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u32, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U32, elements_lt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 1; elements < 32; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u32, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U32, elements_gt_32) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 33; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u32, nullptr);
    }
  }
#endif  // XNN_ENABLE_HVX && XNN_ARCH_HEXAGON


#if XNN_ENABLE_HVX && XNN_ARCH_HEXAGON
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U64_ACC2, elements_eq_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(64)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u64_acc2, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U64_ACC2, elements_div_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 128; elements < 640; elements += 64) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u64_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U64_ACC2, elements_lt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 1; elements < 64; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u64_acc2, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U64_ACC2, elements_gt_64) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 65; elements < 128; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u64_acc2, nullptr);
    }
  }
#endif  // XNN_ENABLE_HVX && XNN_ARCH_HEXAGON


#if XNN_ENABLE_HVX && XNN_ARCH_HEXAGON
  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U128_ACC4, elements_eq_128) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    RAddStoreExpMinusMaxMicrokernelTester()
      .elements(128)
      .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u128_acc4, nullptr);
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U128_ACC4, elements_div_128) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 256; elements < 1280; elements += 128) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u128_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U128_ACC4, elements_lt_128) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 1; elements < 128; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u128_acc4, nullptr);
    }
  }

  TEST(F16_F32ACC_RADDSTOREEXPMINUSMAX__HVX_RR1_P2_U128_ACC4, elements_gt_128) {
    TEST_REQUIRES_ARCH_FLAGS(xnn_arch_hvx);
    for (size_t elements = 129; elements < 256; elements++) {
      RAddStoreExpMinusMaxMicrokernelTester()
        .elements(elements)
        .Test_F16(xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u128_acc4, nullptr);
    }
  }
#endif  // XNN_ENABLE_HVX && XNN_ARCH_HEXAGON
