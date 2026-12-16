// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cstdint>

#include <gtest/gtest.h>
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
#elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
  mock_supported.arch_flags |= xnn_arch_riscv_vector;
  mock_supported.vlenb = 16;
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
    (XNN_ARCH_X86_64 && XNN_ENABLE_SSE2) ||           \
    (XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR)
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

TEST(HardwareConfigResetTest, RiscvArchFlagsRespectCompileTimeEnableMacros) {
#if XNN_ARCH_RISCV
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  ASSERT_NE(hardware_config, nullptr);
#if !XNN_ENABLE_RISCV_VECTOR
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_riscv_vector, 0u);
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith, 0u);
  EXPECT_EQ(hardware_config->vlenb, 0u);
#endif
#if !XNN_ENABLE_RISCV_FP16_VECTOR
  EXPECT_EQ(hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith, 0u);
#endif
  if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
    EXPECT_GT(hardware_config->vlenb, 0u);
    EXPECT_EQ(hardware_config->vlenb & (hardware_config->vlenb - 1), 0u);
  } else {
    EXPECT_EQ(hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith,
              0u);
    EXPECT_EQ(hardware_config->vlenb, 0u);
  }
#else
  GTEST_SKIP();
#endif
}

TEST(HardwareConfigResetTest, RiscvDecodeVendorUarch) {
#if XNN_ARCH_RISCV
  constexpr uint32_t kSifiveVendor = 0x489;
  // Standard and custom SiFive X280 / X390 64-bit commercial marchid values.
  EXPECT_EQ(xnn_riscv_decode_vendor_uarch(
                kSifiveVendor, UINT64_C(0x8000000000000907), 0),
            xnn_uarch_sifive_x280);
  EXPECT_EQ(xnn_riscv_decode_vendor_uarch(
                kSifiveVendor, UINT64_C(0x8000000000FFFB07), 0),
            xnn_uarch_sifive_x280);
  EXPECT_EQ(xnn_riscv_decode_vendor_uarch(
                kSifiveVendor, UINT64_C(0x8000000000001007), 0),
            xnn_uarch_sifive_x390);
  EXPECT_EQ(xnn_riscv_decode_vendor_uarch(
                kSifiveVendor, UINT64_C(0x8000000000FFFC07), 0),
            xnn_uarch_sifive_x390);

  // Release-stamp mimpid must not misclassify other SiFive cores as X280.
  EXPECT_EQ(xnn_riscv_decode_vendor_uarch(kSifiveVendor,
                                          UINT64_C(0x8000000000000007),
                                          UINT64_C(0x07230908)),
            xnn_uarch_unknown);

  // Full 64-bit marchid must be matched (bit 63 commercial flag and upper bits
  // must not be truncated or masked away).
  EXPECT_EQ(xnn_riscv_decode_vendor_uarch(
                kSifiveVendor, UINT64_C(0x0000000000000907), 0),
            xnn_uarch_unknown);
  EXPECT_EQ(xnn_riscv_decode_vendor_uarch(
                kSifiveVendor, UINT64_C(0x8000000100000907), 0),
            xnn_uarch_unknown);
  EXPECT_EQ(xnn_riscv_decode_vendor_uarch(
                kSifiveVendor, UINT64_C(0x8000000080000907), 0),
            xnn_uarch_unknown);

  // Non-SiFive vendor must not match SiFive marchids.
  EXPECT_EQ(
      xnn_riscv_decode_vendor_uarch(0x710, UINT64_C(0x8000000000000907), 0),
      xnn_uarch_unknown);
#else
  GTEST_SKIP();
#endif
}

TEST(HardwareConfigResetTest, RiscvWithoutVectorFallsBackToScalar) {
#if XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
  struct HardwareConfigResetGuard {
    ~HardwareConfigResetGuard() { xnn_reset_hardware_config(); }
  } reset_guard;

  auto check_unary = [](const char* name,
                        const xnn_unary_elementwise_config* (*init_fn)()) {
    SCOPED_TRACE(name);
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_unary_elementwise_config* scalar_cfg = init_fn();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->ukernel, nullptr);
    EXPECT_GT(scalar_cfg->element_tile, 0u);
    const xnn_vunary_ukernel_fn scalar_fn = scalar_cfg->ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    const xnn_unary_elementwise_config* rvv_cfg = init_fn();
    ASSERT_NE(rvv_cfg, nullptr);
    EXPECT_NE(rvv_cfg->ukernel, nullptr);
    EXPECT_GT(rvv_cfg->element_tile, 0u);
    EXPECT_NE(rvv_cfg->ukernel, scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(init_fn()->ukernel, scalar_fn);
  };

  auto check_unary_flags =
      [](const char* name,
         const xnn_unary_elementwise_config* (*init_fn)(uint32_t)) {
        SCOPED_TRACE(name);
        xnn_hardware_config no_rvv{};
        xnn_set_hardware_config(&no_rvv);
        const xnn_unary_elementwise_config* scalar_cfg = init_fn(/*flags=*/0);
        ASSERT_NE(scalar_cfg, nullptr);
        EXPECT_NE(scalar_cfg->ukernel, nullptr);
        EXPECT_GT(scalar_cfg->element_tile, 0u);
        const xnn_vunary_ukernel_fn scalar_fn = scalar_cfg->ukernel;

        xnn_hardware_config rvv{};
        rvv.arch_flags = xnn_arch_riscv_vector;
        rvv.vlenb = 16;
        xnn_set_hardware_config(&rvv);
        const xnn_unary_elementwise_config* rvv_cfg = init_fn(/*flags=*/0);
        ASSERT_NE(rvv_cfg, nullptr);
        EXPECT_NE(rvv_cfg->ukernel, nullptr);
        EXPECT_GT(rvv_cfg->element_tile, 0u);
        EXPECT_NE(rvv_cfg->ukernel, scalar_fn);

        xnn_set_hardware_config(&no_rvv);
        EXPECT_EQ(init_fn(/*flags=*/0)->ukernel, scalar_fn);
      };

  auto check_binary = [](const char* name,
                         const xnn_binary_elementwise_config* (*init_fn)()) {
    SCOPED_TRACE(name);
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_binary_elementwise_config* scalar_cfg = init_fn();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->op_ukernel, nullptr);
    EXPECT_NE(scalar_cfg->opc_ukernel, nullptr);
    EXPECT_NE(scalar_cfg->ropc_ukernel, nullptr);
    EXPECT_GT(scalar_cfg->element_tile, 0u);
    const xnn_vbinary_ukernel_fn scalar_op = scalar_cfg->op_ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    const xnn_binary_elementwise_config* rvv_cfg = init_fn();
    ASSERT_NE(rvv_cfg, nullptr);
    EXPECT_NE(rvv_cfg->op_ukernel, nullptr);
    EXPECT_GT(rvv_cfg->element_tile, 0u);
    EXPECT_NE(rvv_cfg->op_ukernel, scalar_op);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(init_fn()->op_ukernel, scalar_op);
  };

  auto check_avgpool = [](const char* name,
                          const xnn_avgpool_config* (*init_fn)()) {
    SCOPED_TRACE(name);
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_avgpool_config* scalar_cfg = init_fn();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->ukernel, nullptr);
    EXPECT_GT(scalar_cfg->channel_tile, 0u);
    const xnn_avgpool_ukernel_fn scalar_fn = scalar_cfg->ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    const xnn_avgpool_config* rvv_cfg = init_fn();
    ASSERT_NE(rvv_cfg, nullptr);
    EXPECT_NE(rvv_cfg->ukernel, nullptr);
    EXPECT_GT(rvv_cfg->channel_tile, 0u);
    EXPECT_NE(rvv_cfg->ukernel, scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(init_fn()->ukernel, scalar_fn);
  };

  auto check_maxpool = [](const char* name,
                          const xnn_maxpool_config* (*init_fn)()) {
    SCOPED_TRACE(name);
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_maxpool_config* scalar_cfg = init_fn();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->ukernel, nullptr);
    const xnn_maxpool_ukernel_fn scalar_fn = scalar_cfg->ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    const xnn_maxpool_config* rvv_cfg = init_fn();
    ASSERT_NE(rvv_cfg, nullptr);
    EXPECT_NE(rvv_cfg->ukernel, nullptr);
    EXPECT_NE(rvv_cfg->ukernel, scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(init_fn()->ukernel, scalar_fn);
  };

  auto check_reduce = [](const char* name,
                         const xnn_reduce_config* (*init_fn)(), bool has_rd) {
    SCOPED_TRACE(name);
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_reduce_config* scalar_cfg = init_fn();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->ukernel, nullptr);
    if (has_rd) {
      EXPECT_TRUE(scalar_cfg->rd_ukernel != nullptr ||
                  scalar_cfg->rd_ukernel2 != nullptr);
      EXPECT_GT(scalar_cfg->rd_width, 0u);
    }
    const xnn_reduce_ukernel_fn scalar_fn = scalar_cfg->ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    const xnn_reduce_config* rvv_cfg = init_fn();
    ASSERT_NE(rvv_cfg, nullptr);
    EXPECT_NE(rvv_cfg->ukernel, nullptr);
    if (has_rd) {
      EXPECT_TRUE(rvv_cfg->rd_ukernel != nullptr ||
                  rvv_cfg->rd_ukernel2 != nullptr);
      EXPECT_GT(rvv_cfg->rd_width, 0u);
    }
    EXPECT_NE(rvv_cfg->ukernel, scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(init_fn()->ukernel, scalar_fn);
  };

  auto check_spmm = [](const char* name, const xnn_spmm_config* (*init_fn)()) {
    SCOPED_TRACE(name);
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_spmm_config* scalar_cfg = init_fn();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->ukernel, nullptr);
    EXPECT_GT(scalar_cfg->mr, 0u);
    EXPECT_GT(scalar_cfg->nr, 0u);
    const xnn_spmm_ukernel_fn scalar_fn = scalar_cfg->ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    const xnn_spmm_config* rvv_cfg = init_fn();
    ASSERT_NE(rvv_cfg, nullptr);
    EXPECT_NE(rvv_cfg->ukernel, nullptr);
    EXPECT_GT(rvv_cfg->mr, 0u);
    EXPECT_NE(rvv_cfg->ukernel, scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(init_fn()->ukernel, scalar_fn);
  };

  // Argmaxpool.
  {
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_argmaxpool_config* scalar_cfg = xnn_init_f32_argmaxpool_config();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->ukernel, nullptr);
    const xnn_argmaxpool_unipass_ukernel_fn scalar_fn = scalar_cfg->ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_f32_argmaxpool_config()->ukernel, scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_f32_argmaxpool_config()->ukernel, scalar_fn);
  }

  // Avgpool.
  check_avgpool("f32_avgpool", xnn_init_f32_avgpool_config);
  check_avgpool("qs8_avgpool", xnn_init_qs8_avgpool_config);
  check_avgpool("qu8_avgpool", xnn_init_qu8_avgpool_config);

  // Binary elementwise.
  check_binary("f32_vadd", xnn_init_f32_vadd_config);
  check_binary("f32_vdiv", xnn_init_f32_vdiv_config);
  check_binary("f32_vmax", xnn_init_f32_vmax_config);
  check_binary("f32_vmin", xnn_init_f32_vmin_config);
  check_binary("f32_vmul", xnn_init_f32_vmul_config);
  check_binary("f32_vprelu", xnn_init_f32_vprelu_config);
  check_binary("f32_vsub", xnn_init_f32_vsub_config);
  check_binary("f32_vsqrdiff", xnn_init_f32_vsqrdiff_config);
  check_binary("qs8_vadd", xnn_init_qs8_vadd_config);
  check_binary("qs8_vmul", xnn_init_qs8_vmul_config);
  check_binary("qu8_vadd", xnn_init_qu8_vadd_config);
  check_binary("qu8_vmul", xnn_init_qu8_vmul_config);
  check_binary("qu8_vprelu", xnn_init_qu8_vprelu_config);

  // Conv hwc2chw.
  {
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_conv_hwc2chw_config* scalar_cfg =
        xnn_init_f32_conv_hwc2chw_3x3c3s2_config();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->ukernel_with_symm_padding, nullptr);
    EXPECT_GT(scalar_cfg->output_channel_tile, 0u);
    EXPECT_GT(scalar_cfg->output_height_tile, 0u);
    const xnn_conv_hwc2chw_ukernel_fn scalar_fn =
        scalar_cfg->ukernel_with_symm_padding;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    const xnn_conv_hwc2chw_config* rvv_cfg =
        xnn_init_f32_conv_hwc2chw_3x3c3s2_config();
    ASSERT_NE(rvv_cfg, nullptr);
    EXPECT_GT(rvv_cfg->output_channel_tile, 0u);
    EXPECT_NE(rvv_cfg->ukernel_with_symm_padding, scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(
        xnn_init_f32_conv_hwc2chw_3x3c3s2_config()->ukernel_with_symm_padding,
        scalar_fn);
  }

  // Dwconv2d chw.
  {
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_dwconv2d_chw_config* scalar_cfg =
        xnn_init_f32_dwconv2d_chw_config();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->dwconv2d_chw_3x3.ukernel, nullptr);
    EXPECT_GT(scalar_cfg->dwconv2d_chw_3x3.output_width_tile, 0u);
    EXPECT_NE(scalar_cfg->dwconv2d_chw_3x3s2.ukernel, nullptr);
    EXPECT_GT(scalar_cfg->dwconv2d_chw_3x3s2.output_width_tile, 0u);
    const xnn_dwconv2d_chw_ukernel_fn scalar_3x3 =
        scalar_cfg->dwconv2d_chw_3x3.ukernel;
    const xnn_dwconv2d_chw_ukernel_fn scalar_3x3s2 =
        scalar_cfg->dwconv2d_chw_3x3s2.ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    const xnn_dwconv2d_chw_config* rvv_cfg = xnn_init_f32_dwconv2d_chw_config();
    ASSERT_NE(rvv_cfg, nullptr);
    EXPECT_NE(rvv_cfg->dwconv2d_chw_3x3.ukernel, scalar_3x3);
    EXPECT_NE(rvv_cfg->dwconv2d_chw_3x3s2.ukernel, scalar_3x3s2);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_f32_dwconv2d_chw_config()->dwconv2d_chw_3x3.ukernel,
              scalar_3x3);
    EXPECT_EQ(xnn_init_f32_dwconv2d_chw_config()->dwconv2d_chw_3x3s2.ukernel,
              scalar_3x3s2);
  }

  // GEMM / IGEMM.
  {
    xnn_hardware_config no_rvv{};
    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;

    // f32_gemm
    xnn_set_hardware_config(&no_rvv);
    const xnn_gemm_config* f32_gemm_scalar =
        xnn_init_f32_gemm_config(/*flags=*/0);
    ASSERT_NE(f32_gemm_scalar, nullptr);
    EXPECT_GT(f32_gemm_scalar->mr, 0u);
    EXPECT_GT(f32_gemm_scalar->nr, 0u);
    const xnn_gemm_ukernel_fn f32_gemm_scalar_fn =
        f32_gemm_scalar->minmax.gemm[0].function[0];
    EXPECT_NE(f32_gemm_scalar_fn, nullptr);
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_f32_gemm_config(/*flags=*/0)->minmax.gemm[0].function[0],
              f32_gemm_scalar_fn);
    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_f32_gemm_config(/*flags=*/0)->minmax.gemm[0].function[0],
              f32_gemm_scalar_fn);

    // f32_igemm
    xnn_set_hardware_config(&no_rvv);
    const xnn_gemm_config* f32_igemm_scalar = xnn_init_f32_igemm_config();
    ASSERT_NE(f32_igemm_scalar, nullptr);
    EXPECT_GT(f32_igemm_scalar->mr, 0u);
    EXPECT_GT(f32_igemm_scalar->nr, 0u);
    const xnn_igemm_ukernel_fn f32_igemm_scalar_fn =
        f32_igemm_scalar->minmax.igemm[0].function[0];
    EXPECT_NE(f32_igemm_scalar_fn, nullptr);
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_f32_igemm_config()->minmax.igemm[0].function[0],
              f32_igemm_scalar_fn);
    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_f32_igemm_config()->minmax.igemm[0].function[0],
              f32_igemm_scalar_fn);

    // qd8_f32_qc4w_gemm
    xnn_set_hardware_config(&no_rvv);
    const xnn_gemm_config* qc4w_scalar = xnn_init_qd8_f32_qc4w_gemm_config();
    ASSERT_NE(qc4w_scalar, nullptr);
    EXPECT_GT(qc4w_scalar->mr, 0u);
    EXPECT_GT(qc4w_scalar->nr, 0u);
    const xnn_dqgemm_ukernel_fn qc4w_scalar_fn =
        qc4w_scalar->minmax.dqgemm[0].function[0];
    EXPECT_NE(qc4w_scalar_fn, nullptr);
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_qd8_f32_qc4w_gemm_config()->minmax.dqgemm[0].function[0],
              qc4w_scalar_fn);
    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_qd8_f32_qc4w_gemm_config()->minmax.dqgemm[0].function[0],
              qc4w_scalar_fn);

    // qd8_f32_qc8w_gemm
    xnn_set_hardware_config(&no_rvv);
    const xnn_gemm_config* qc8w_scalar = xnn_init_qd8_f32_qc8w_gemm_config();
    ASSERT_NE(qc8w_scalar, nullptr);
    EXPECT_GT(qc8w_scalar->mr, 0u);
    EXPECT_GT(qc8w_scalar->nr, 0u);
    const xnn_dqgemm_ukernel_fn qc8w_scalar_fn =
        qc8w_scalar->minmax.dqgemm[0].function[0];
    EXPECT_NE(qc8w_scalar_fn, nullptr);
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_qd8_f32_qc8w_gemm_config()->minmax.dqgemm[0].function[0],
              qc8w_scalar_fn);
    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_qd8_f32_qc8w_gemm_config()->minmax.dqgemm[0].function[0],
              qc8w_scalar_fn);

    // qs8_qc8w_gemm
    xnn_set_hardware_config(&no_rvv);
    const xnn_gemm_config* qs8_scalar = xnn_init_qs8_qc8w_gemm_config();
    ASSERT_NE(qs8_scalar, nullptr);
    EXPECT_GT(qs8_scalar->mr, 0u);
    EXPECT_GT(qs8_scalar->nr, 0u);
    const xnn_gemm_ukernel_fn qs8_scalar_fn =
        qs8_scalar->minmax.gemm[0].function[0];
    EXPECT_NE(qs8_scalar_fn, nullptr);
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_qs8_qc8w_gemm_config()->minmax.gemm[0].function[0],
              qs8_scalar_fn);
    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_qs8_qc8w_gemm_config()->minmax.gemm[0].function[0],
              qs8_scalar_fn);

    // qu8_gemm
    xnn_set_hardware_config(&no_rvv);
    const xnn_gemm_config* qu8_scalar = xnn_init_qu8_gemm_config();
    ASSERT_NE(qu8_scalar, nullptr);
    EXPECT_GT(qu8_scalar->mr, 0u);
    EXPECT_GT(qu8_scalar->nr, 0u);
    const xnn_gemm_ukernel_fn qu8_scalar_fn =
        qu8_scalar->minmax.gemm[0].function[0];
    EXPECT_NE(qu8_scalar_fn, nullptr);
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_qu8_gemm_config()->minmax.gemm[0].function[0],
              qu8_scalar_fn);
    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_qu8_gemm_config()->minmax.gemm[0].function[0],
              qu8_scalar_fn);
  }

  // Maxpool.
  check_maxpool("f32_maxpool", xnn_init_f32_maxpool_config);
  check_maxpool("s8_maxpool", xnn_init_s8_maxpool_config);
  check_maxpool("u8_maxpool", xnn_init_u8_maxpool_config);

  // Raddstoreexpminusmax.
  {
    xnn_hardware_config no_rvv{};
    xnn_set_hardware_config(&no_rvv);
    const xnn_raddstoreexpminusmax_config* scalar_cfg =
        xnn_init_f32_raddstoreexpminusmax_config(/*flags=*/0);
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->ukernel, nullptr);
    const xnn_raddstoreexpminusmax_ukernel_fn scalar_fn = scalar_cfg->ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_f32_raddstoreexpminusmax_config(/*flags=*/0)->ukernel,
              scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_f32_raddstoreexpminusmax_config(/*flags=*/0)->ukernel,
              scalar_fn);
  }

  // Reduce.
  check_reduce("qs8_rsum", xnn_init_qs8_rsum_config, /*has_rd=*/true);
  check_reduce("qu8_rsum", xnn_init_qu8_rsum_config, /*has_rd=*/true);
  check_reduce("f32_rmax", xnn_init_f32_rmax_config, /*has_rd=*/true);
  check_reduce("f32_rminmax", xnn_init_f32_rminmax_config, /*has_rd=*/false);
  check_reduce("f32_rmin", xnn_init_f32_rmin_config, /*has_rd=*/true);
  check_reduce("f32_rsum", xnn_init_f32_rsum_config, /*has_rd=*/true);
  check_reduce("f32_rsum2", xnn_init_f32_rsum2_config, /*has_rd=*/true);

  // SpMM.
  check_spmm("f32_spmm", xnn_init_f32_spmm_config);
  check_spmm("f32_spmm2", xnn_init_f32_spmm2_config);
  check_spmm("f32_spmm4", xnn_init_f32_spmm4_config);

  // Transpose (including arch_flags == 0 with non-zero vlenb).
  {
    xnn_hardware_config no_rvv{};
    no_rvv.vlenb = 16;
    xnn_set_hardware_config(&no_rvv);
    const xnn_transpose_config* scalar_cfg = xnn_init_transpose_config();
    ASSERT_NE(scalar_cfg, nullptr);
    EXPECT_NE(scalar_cfg->x32.const_size_ukernel, nullptr);
    const xnn_transposec_ukernel_fn scalar_fn =
        scalar_cfg->x32.const_size_ukernel;

    xnn_hardware_config rvv{};
    rvv.arch_flags = xnn_arch_riscv_vector;
    rvv.vlenb = 16;
    xnn_set_hardware_config(&rvv);
    EXPECT_NE(xnn_init_transpose_config()->x32.const_size_ukernel, scalar_fn);

    xnn_set_hardware_config(&no_rvv);
    EXPECT_EQ(xnn_init_transpose_config()->x32.const_size_ukernel, scalar_fn);
  }

  // Unary elementwise.
  check_unary("f32_abs", xnn_init_f32_abs_config);
  check_unary("f32_clamp", xnn_init_f32_clamp_config);
  check_unary_flags("f32_hswish", xnn_init_f32_hswish_config);
  check_unary("f32_lrelu", xnn_init_f32_lrelu_config);
  check_unary("f32_neg", xnn_init_f32_neg_config);
  check_unary("f32_rndd", xnn_init_f32_rndd_config);
  check_unary("f32_rndne", xnn_init_f32_rndne_config);
  check_unary("f32_rndu", xnn_init_f32_rndu_config);
  check_unary("f32_rndz", xnn_init_f32_rndz_config);
  check_unary("f32_sqr", xnn_init_f32_sqr_config);
  check_unary_flags("f32_sqrt", xnn_init_f32_sqrt_config);
  check_unary_flags("f32_rsqrt", xnn_init_f32_rsqrt_config);
  check_unary("f32_to_qs8_cvt", xnn_init_f32_to_qs8_cvt_config);
  check_unary("f32_to_qu8_cvt", xnn_init_f32_to_qu8_cvt_config);
  check_unary("qs8_lrelu", xnn_init_qs8_lrelu_config);
  check_unary("qs8_to_f32_cvt", xnn_init_qs8_to_f32_cvt_config);
  check_unary("qu8_lrelu", xnn_init_qu8_lrelu_config);
  check_unary("qu8_to_f32_cvt", xnn_init_qu8_to_f32_cvt_config);
  check_unary("s8_clamp", xnn_init_s8_clamp_config);
  check_unary("u8_clamp", xnn_init_u8_clamp_config);

#if XNN_ENABLE_RISCV_FP16_VECTOR
  // FP16-only RISC-V configs require xnn_arch_riscv_vector_fp16_arith.
  {
    xnn_hardware_config rvv_no_fp16{};
    rvv_no_fp16.arch_flags = xnn_arch_riscv_vector;
    rvv_no_fp16.vlenb = 16;
    xnn_set_hardware_config(&rvv_no_fp16);
    EXPECT_EQ(xnn_init_f16_cmul_config(), nullptr);
    EXPECT_EQ(xnn_init_f16_vmulcaddc_config(), nullptr);

    xnn_hardware_config rvv_fp16{};
    rvv_fp16.arch_flags =
        xnn_arch_riscv_vector | xnn_arch_riscv_vector_fp16_arith;
    rvv_fp16.vlenb = 16;
    xnn_set_hardware_config(&rvv_fp16);
    const xnn_cmul_config* cmul = xnn_init_f16_cmul_config();
    ASSERT_NE(cmul, nullptr);
    EXPECT_NE(cmul->ukernel, nullptr);
    const xnn_vmulcaddc_config* vmulcaddc = xnn_init_f16_vmulcaddc_config();
    ASSERT_NE(vmulcaddc, nullptr);
    EXPECT_NE(vmulcaddc->ukernel, nullptr);
    EXPECT_GT(vmulcaddc->channel_tile, 0u);
  }
#endif
#else
  GTEST_SKIP();
#endif
}

}  // namespace
