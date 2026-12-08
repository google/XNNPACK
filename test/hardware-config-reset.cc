// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cstdint>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/raddstoreexpminusmax.h"

namespace {

TEST(HardwareConfigResetTest, HardwareConfigResetAndInitialization) {
  xnn_hardware_config mock_supported{};
#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_FP16_VECTOR
  mock_supported.arch_flags |= xnn_arch_arm_neon_fp16_arith;
#elif XNN_ARCH_X86_64 && XNN_ENABLE_SSE2
  mock_supported.arch_flags |= xnn_arch_x86_sse2;
#else
  GTEST_SKIP();
#endif

  xnn_set_hardware_config(&mock_supported);

  const struct xnn_unary_elementwise_config* supported_abs =
      xnn_init_f16_abs_config();
  ASSERT_NE(supported_abs, nullptr);
  ASSERT_NE(supported_abs->ukernel, nullptr);
  const xnn_vunary_ukernel_fn supported_ukernel = supported_abs->ukernel;

  xnn_hardware_config mock_no_support{};
  xnn_set_hardware_config(&mock_no_support);

  const struct xnn_unary_elementwise_config* no_support_abs =
      xnn_init_f16_abs_config();
  ASSERT_NE(no_support_abs, nullptr);
  EXPECT_NE(no_support_abs->ukernel, nullptr);
#if (XNN_ARCH_ARM64 && XNN_ENABLE_ARM_FP16_VECTOR) || \
    (XNN_ARCH_X86_64 && XNN_ENABLE_SSE2)
  EXPECT_NE(no_support_abs->ukernel, supported_ukernel);
#endif

  xnn_set_hardware_config(&mock_supported);

  const struct xnn_unary_elementwise_config* restored_abs =
      xnn_init_f16_abs_config();
  ASSERT_NE(restored_abs, nullptr);
  EXPECT_EQ(restored_abs, supported_abs);
  EXPECT_EQ(restored_abs->ukernel, supported_ukernel);

  xnn_reset_hardware_config();
}

// NEON-FMA microkernels must not be selected on ARMv7 CPUs that have NEON
// but not VFPv4 (e.g. Cortex-A8, Cortex-A9), as they would SIGILL.
TEST(HardwareConfigResetTest, F32RaddstoreexpminusmaxNeonWithoutFma) {
#if XNN_ARCH_ARM
  xnn_hardware_config mock_neon{};
  mock_neon.arch_flags |= xnn_arch_arm_neon;
  xnn_set_hardware_config(&mock_neon);

  const struct xnn_raddstoreexpminusmax_config* config =
      xnn_init_f32_raddstoreexpminusmax_config(/*flags=*/0);
  ASSERT_NE(config, nullptr);
  ASSERT_NE(config->ukernel, nullptr);
  EXPECT_NE(config->ukernel,
            (xnn_raddstoreexpminusmax_ukernel_fn)
                xnn_f32_raddstoreexpminusmax_ukernel__neonfma_rr1_lut64_p2_u16_acc2);

  xnn_reset_hardware_config();
#else
  GTEST_SKIP();
#endif
}

// Same check with the detected hardware config, e.g. when run under
// `qemu-arm -cpu cortex-a9`.
TEST(HardwareConfigResetTest, F32RaddstoreexpminusmaxDetectedHardware) {
#if XNN_ARCH_ARM
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  ASSERT_NE(hardware_config, nullptr);
  const struct xnn_raddstoreexpminusmax_config* config =
      xnn_init_f32_raddstoreexpminusmax_config(/*flags=*/0);
  ASSERT_NE(config, nullptr);
  if (!(hardware_config->arch_flags & xnn_arch_arm_neon_fma)) {
    EXPECT_NE(config->ukernel,
              (xnn_raddstoreexpminusmax_ukernel_fn)
                  xnn_f32_raddstoreexpminusmax_ukernel__neonfma_rr1_lut64_p2_u16_acc2);
  }
#else
  GTEST_SKIP();
#endif
}

TEST(HardwareConfigResetTest, ArmArchFlagsRespectCompileTimeEnableMacros) {
#if XNN_ARCH_ARM || XNN_ARCH_ARM64
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  ASSERT_NE(hardware_config, nullptr);
#if !XNN_ENABLE_ARM_FP16_SCALAR
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_arm_fp16_arith, 0u);
#endif
#if !XNN_ENABLE_ARM_FP16_VECTOR
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith, 0u);
#endif
#if !XNN_ENABLE_ARM_BF16
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_arm_neon_bf16, 0u);
#endif
#if !XNN_ENABLE_ARM_DOTPROD
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_arm_neon_dot, 0u);
#endif
#if XNN_ARCH_ARM64
#if !XNN_ENABLE_ARM_I8MM
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_arm_neon_i8mm, 0u);
#endif
#if !XNN_ENABLE_ARM_SVE2
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_arm_sve2, 0u);
#endif
#if !XNN_ENABLE_ARM_SME
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_arm_sme, 0u);
#endif
#if !XNN_ENABLE_ARM_SME2
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_arm_sme2, 0u);
#endif
#endif  // XNN_ARCH_ARM64
#else
  GTEST_SKIP();
#endif
}

struct HardwareConfigResetGuard {
  ~HardwareConfigResetGuard() { xnn_reset_hardware_config(); }
};

TEST(HardwareConfigResetTest, F16GemmConsistentArithmeticAcrossX86Isas) {
#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C
  HardwareConfigResetGuard reset_guard;
  constexpr uint32_t kConsistent = XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;

  xnn_hardware_config mock_baseline{};
  mock_baseline.arch_flags = xnn_arch_x86_avx | xnn_arch_x86_f16c;
  xnn_set_hardware_config(&mock_baseline);

  const xnn_gemm_config* base_gemm = xnn_init_f16_gemm_config(kConsistent);
  ASSERT_NE(base_gemm, nullptr);
  ASSERT_GT(base_gemm->mr, 0u);
  const xnn_gemm_config base_gemm_copy = *base_gemm;

  xnn_hardware_config mock_full{};
  mock_full.arch_flags =
      xnn_arch_x86_avx | xnn_arch_x86_f16c | xnn_arch_x86_fma3 |
      xnn_arch_x86_avx2 | xnn_arch_x86_avx512f | xnn_arch_x86_avx512skx |
      xnn_arch_x86_avx512fp16 | xnn_arch_x86_avx512amxfp16;
  xnn_set_hardware_config(&mock_full);

  const xnn_gemm_config* full_gemm = xnn_init_f16_gemm_config(kConsistent);
  ASSERT_NE(full_gemm, nullptr);
  EXPECT_EQ(full_gemm->mr, base_gemm_copy.mr);
  EXPECT_EQ(full_gemm->nr, base_gemm_copy.nr);
  EXPECT_EQ(
      full_gemm->minmax.gemm[full_gemm->mr - 1].function[XNN_UARCH_DEFAULT],
      base_gemm_copy.minmax.gemm[base_gemm_copy.mr - 1]
          .function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(full_gemm->minmax.gemm[0].function[XNN_UARCH_DEFAULT],
            base_gemm_copy.minmax.gemm[0].function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(
      full_gemm->minmax.igemm[full_gemm->mr - 1].function[XNN_UARCH_DEFAULT],
      base_gemm_copy.minmax.igemm[base_gemm_copy.mr - 1]
          .function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(full_gemm->minmax.igemm[0].function[XNN_UARCH_DEFAULT],
            base_gemm_copy.minmax.igemm[0].function[XNN_UARCH_DEFAULT]);

#if XNN_ENABLE_FMA3 || XNN_ENABLE_AVX2 || XNN_ENABLE_AVX512SKX || \
    XNN_ENABLE_AVX512FP16 || (XNN_ARCH_X86_64 && XNN_ENABLE_AVX512AMXFP16)
  const xnn_gemm_config* full_gemm_default =
      xnn_init_f16_gemm_config(/*flags=*/0);
  ASSERT_NE(full_gemm_default, nullptr);
  EXPECT_NE(
      full_gemm_default->minmax.gemm[full_gemm_default->mr - 1]
          .function[XNN_UARCH_DEFAULT],
      full_gemm->minmax.gemm[full_gemm->mr - 1].function[XNN_UARCH_DEFAULT]);
#endif
#else
  GTEST_SKIP();
#endif
}

}  // namespace
