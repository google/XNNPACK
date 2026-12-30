// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ios>
#include <memory>
#include <new>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/igemm.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/pack-lh.h"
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

TEST(HardwareConfigResetTest, IgemmPackLhPrefersSme2OverSme) {
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI && XNN_ENABLE_ARM_SME && \
    XNN_ENABLE_ARM_SME2
  xnn_hardware_config mock_sme2{};
  mock_sme2.arch_flags |= xnn_arch_arm_sme | xnn_arch_arm_sme2;
  xnn_set_hardware_config(&mock_sme2);

  const struct xnn_pack_lh_config* x8_sme2 = xnn_init_x8_igemm_pack_lh_config();
  ASSERT_NE(x8_sme2, nullptr);
  EXPECT_EQ(
      x8_sme2->pack_lh_for_igemm_fn,
      (xnn_pack_lh_igemm_ukernel_fn)xnn_x8_pack_lh_ukernel__igemm_neonsme2);
  EXPECT_EQ(x8_sme2->size_for_igemm_fn,
            (xnn_pack_lh_igemm_size_fn)xnn_x8_pack_lh_size__igemm_neonsme2);
  EXPECT_EQ(x8_sme2->offset_for_igemm_fn,
            (xnn_pack_lh_igemm_offset_fn)xnn_x8_pack_lh_offset__igemm_neonsme2);

  const struct xnn_pack_lh_config* x16_sme2 =
      xnn_init_x16_igemm_pack_lh_config();
  ASSERT_NE(x16_sme2, nullptr);
  EXPECT_EQ(
      x16_sme2->pack_lh_for_igemm_fn,
      (xnn_pack_lh_igemm_ukernel_fn)xnn_x16_pack_lh_ukernel__igemm_neonsme2);
  EXPECT_EQ(x16_sme2->size_for_igemm_fn,
            (xnn_pack_lh_igemm_size_fn)xnn_x16_pack_lh_size__igemm_neonsme2);
  EXPECT_EQ(
      x16_sme2->offset_for_igemm_fn,
      (xnn_pack_lh_igemm_offset_fn)xnn_x16_pack_lh_offset__igemm_neonsme2);

  xnn_hardware_config mock_sme{};
  mock_sme.arch_flags |= xnn_arch_arm_sme;
  xnn_set_hardware_config(&mock_sme);

  const struct xnn_pack_lh_config* x8_sme = xnn_init_x8_igemm_pack_lh_config();
  ASSERT_NE(x8_sme, nullptr);
  EXPECT_EQ(
      x8_sme->pack_lh_for_igemm_fn,
      (xnn_pack_lh_igemm_ukernel_fn)xnn_x8_pack_lh_ukernel__igemm_neonsme);
  EXPECT_EQ(x8_sme->size_for_igemm_fn,
            (xnn_pack_lh_igemm_size_fn)xnn_x8_pack_lh_size__igemm_neonsme);
  EXPECT_EQ(x8_sme->offset_for_igemm_fn,
            (xnn_pack_lh_igemm_offset_fn)xnn_x8_pack_lh_offset__igemm_neonsme);

  const struct xnn_pack_lh_config* x16_sme =
      xnn_init_x16_igemm_pack_lh_config();
  ASSERT_NE(x16_sme, nullptr);
  EXPECT_EQ(
      x16_sme->pack_lh_for_igemm_fn,
      (xnn_pack_lh_igemm_ukernel_fn)xnn_x16_pack_lh_ukernel__igemm_neonsme);
  EXPECT_EQ(x16_sme->size_for_igemm_fn,
            (xnn_pack_lh_igemm_size_fn)xnn_x16_pack_lh_size__igemm_neonsme);
  EXPECT_EQ(x16_sme->offset_for_igemm_fn,
            (xnn_pack_lh_igemm_offset_fn)xnn_x16_pack_lh_offset__igemm_neonsme);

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
  check_binary("qs8_vprelu", xnn_init_qs8_vprelu_config);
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

struct HardwareConfigResetGuard {
  ~HardwareConfigResetGuard() { xnn_reset_hardware_config(); }
};

TEST(HardwareConfigResetTest, F16GemmConfigResetToScalarFallback) {
  HardwareConfigResetGuard reset_guard;
  xnn_hardware_config mock_supported{};
#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_FP16_VECTOR
  mock_supported.arch_flags |= xnn_arch_arm_neon_fp16_arith;
#elif XNN_ARCH_X86_64 && XNN_ENABLE_AVX512AMXFP16
  mock_supported.arch_flags |= xnn_arch_x86_avx512amxfp16;
#elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX512SKX
  mock_supported.arch_flags |= xnn_arch_x86_avx512skx;
#elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_F16C
  mock_supported.arch_flags |= xnn_arch_x86_avx | xnn_arch_x86_f16c;
#elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && \
    XNN_ENABLE_RISCV_FP16_VECTOR
  mock_supported.arch_flags |= xnn_arch_riscv_vector_fp16_arith;
  mock_supported.vlenb = 16;
#else
  GTEST_SKIP();
#endif

  xnn_set_hardware_config(&mock_supported);
  const struct xnn_gemm_config* simd_config =
      xnn_init_f16_gemm_config(/*flags=*/0);
  ASSERT_NE(simd_config, nullptr);
  EXPECT_GT(simd_config->nr, 4u);
  const uint32_t simd_mr = simd_config->mr;
  const xnn_gemm_ukernel_fn simd_ukernel =
      simd_config->minmax.gemm[0].function[0];
  ASSERT_NE(simd_ukernel, nullptr);

  xnn_hardware_config mock_no_support{};
  xnn_set_hardware_config(&mock_no_support);
  const struct xnn_gemm_config* scalar_config =
      xnn_init_f16_gemm_config(/*flags=*/0);
  ASSERT_NE(scalar_config, nullptr);
  EXPECT_EQ(scalar_config->mr, 4u);
  EXPECT_EQ(scalar_config->nr, 4u);
  EXPECT_EQ(scalar_config->log2_kr, 0u);
  EXPECT_EQ(scalar_config->minmax.gemm[0].function[0],
            xnn_f16_f32acc_gemm_minmax_ukernel_1x4__scalar);
  EXPECT_EQ(scalar_config->minmax.gemm[3].function[0],
            xnn_f16_f32acc_gemm_minmax_ukernel_4x4__scalar);
  EXPECT_EQ(scalar_config->minmax.igemm[0].function[0],
            xnn_f16_f32acc_igemm_minmax_ukernel_1x4__scalar);
  EXPECT_EQ(scalar_config->minmax.igemm[3].function[0],
            xnn_f16_f32acc_igemm_minmax_ukernel_4x4__scalar);
  if (simd_mr != 1u && simd_mr != 4u) {
    EXPECT_EQ(scalar_config->minmax.gemm[simd_mr - 1].function[0], nullptr);
    EXPECT_EQ(scalar_config->minmax.igemm[simd_mr - 1].function[0], nullptr);
  }

  xnn_set_hardware_config(&mock_supported);
  const struct xnn_gemm_config* restored_config =
      xnn_init_f16_gemm_config(/*flags=*/0);
  ASSERT_NE(restored_config, nullptr);
  EXPECT_EQ(restored_config->minmax.gemm[0].function[0], simd_ukernel);
}

#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C
struct AlignedF16Deleter {
  void operator()(xnn_float16* p) const {
    ::operator delete(p, std::align_val_t{64});
  }
};

std::unique_ptr<xnn_float16, AlignedF16Deleter> AllocateAlignedF16(
    size_t count) {
  return std::unique_ptr<xnn_float16, AlignedF16Deleter>(
      static_cast<xnn_float16*>(
          ::operator new(count * sizeof(xnn_float16), std::align_val_t{64})));
}

xnn_float16 MakeTestF16(uint32_t seed) {
  switch (seed % 19) {
    case 0:
      return xnn_float16_from_bits(0x0000);  // +0.0
    case 1:
      return xnn_float16_from_bits(0x8000);  // -0.0
    case 2:
      return xnn_float16_from_bits(0x0001);  // min positive subnormal
    case 3:
      return xnn_float16_from_bits(0x8001);  // min negative subnormal
    case 4:
      return xnn_float16_from_bits(0x0200);  // mid subnormal
    default: {
      // Deterministic pseudo-random normal values in [-1.5, 1.5].
      const uint32_t h = (seed * 2654435761u) >> 16;
      const float v = (static_cast<float>(h % 3001) - 1500.0f) * 0.001f;
      return xnn_float16_from_float(v);
    }
  }
}

std::vector<uint16_t> RunF16Gemm(const xnn_gemm_config& config, size_t m,
                                 size_t n, size_t k,
                                 const std::vector<xnn_float16>& a,
                                 const std::vector<xnn_float16>& w,
                                 const std::vector<xnn_float16>& b,
                                 xnn_float16 min_val, xnn_float16 max_val) {
  const size_t nr = config.nr;
  const size_t kr = size_t{1} << config.log2_kr;
  const size_t sr = size_t{1} << config.log2_sr;
  const size_t nc_padded = ((n + nr - 1) / nr) * nr;
  auto packed_w = AllocateAlignedF16(nc_padded * (1 + k));
  config.pack_gemm_goi(/*g=*/1, n, k, nr, kr, sr, /*n_stride=*/k, w.data(),
                       b.data(), /*scale=*/nullptr, packed_w.get(),
                       /*extra_bytes=*/0, /*params=*/nullptr);

  xnn_f16_minmax_params params;
  config.init.f16(&params, min_val, max_val);

  std::vector<xnn_float16> c(m * n);
  for (size_t m_idx = 0; m_idx < m;) {
    const size_t remaining = m - m_idx;
    const size_t mr_tile = (remaining == 1) ? 1 : config.mr;
    const size_t mr_step = std::min(mr_tile, remaining);
    auto gemm_fn = reinterpret_cast<xnn_f16_gemm_minmax_ukernel_fn>(
        config.minmax.gemm[mr_tile - 1].function[XNN_UARCH_DEFAULT]);
    gemm_fn(mr_step, n, k * sizeof(xnn_float16), a.data() + m_idx * k,
            k * sizeof(xnn_float16), packed_w.get(), c.data() + m_idx * n,
            n * sizeof(xnn_float16), nr * sizeof(xnn_float16), &params);
    m_idx += mr_step;
  }

  std::vector<uint16_t> bits(m * n);
  for (size_t i = 0; i < bits.size(); ++i) {
    bits[i] = xnn_float16_to_bits(c[i]);
  }
  return bits;
}

std::vector<uint16_t> RunF16Igemm(const xnn_gemm_config& config, size_t m,
                                  size_t n, size_t ks_taps, size_t k_per_tap,
                                  const std::vector<xnn_float16>& a,
                                  const std::vector<xnn_float16>& w,
                                  const std::vector<xnn_float16>& b,
                                  xnn_float16 min_val, xnn_float16 max_val) {
  const size_t nr = config.nr;
  const size_t kr = size_t{1} << config.log2_kr;
  const size_t sr = size_t{1} << config.log2_sr;
  const size_t k_total = ks_taps * k_per_tap;
  const size_t nc_padded = ((n + nr - 1) / nr) * nr;
  auto packed_w = AllocateAlignedF16(nc_padded * (1 + k_total));
  config.pack_gemm_goi(/*g=*/1, n, k_total, nr, kr, sr, /*n_stride=*/k_total,
                       w.data(), b.data(), /*scale=*/nullptr, packed_w.get(),
                       /*extra_bytes=*/0, /*params=*/nullptr);

  xnn_f16_minmax_params params;
  config.init.f16(&params, min_val, max_val);

  std::vector<xnn_float16> zero(k_per_tap, xnn_float16_from_bits(0x0000));
  std::vector<xnn_float16> c(m * n);
  for (size_t m_idx = 0; m_idx < m;) {
    const size_t remaining = m - m_idx;
    const size_t mr_tile = (remaining == 1) ? 1 : config.mr;
    const size_t mr_step = std::min(mr_tile, remaining);
    std::vector<const xnn_float16*> a_ptrs(ks_taps * mr_tile);
    for (size_t p = 0; p < ks_taps; ++p) {
      for (size_t r = 0; r < mr_tile; ++r) {
        const size_t row = m_idx + std::min(r, mr_step - 1);
        a_ptrs[p * mr_tile + r] =
            ((p + row) % 4 == 0)
                ? zero.data()
                : a.data() + (row * ks_taps + p) * k_per_tap;
      }
    }
    auto igemm_fn = reinterpret_cast<xnn_f16_igemm_minmax_ukernel_fn>(
        config.minmax.igemm[mr_tile - 1].function[XNN_UARCH_DEFAULT]);
    igemm_fn(mr_step, n, k_per_tap * sizeof(xnn_float16),
             ks_taps * mr_tile * sizeof(void*),
             reinterpret_cast<const void**>(a_ptrs.data()), packed_w.get(),
             c.data() + m_idx * n, n * sizeof(xnn_float16),
             nr * sizeof(xnn_float16), /*a_offset=*/0, zero.data(), &params);
    m_idx += mr_step;
  }

  std::vector<uint16_t> bits(m * n);
  for (size_t i = 0; i < bits.size(); ++i) {
    bits[i] = xnn_float16_to_bits(c[i]);
  }
  return bits;
}

std::vector<uint32_t> RunF16Rdsum(const xnn_reduce_config& config,
                                  size_t channels, size_t k1, size_t k2,
                                  size_t k3, float scale,
                                  const std::vector<xnn_float16>& input,
                                  const std::vector<xnn_float16>& zero) {
  xnn_f16_f32acc_scale_params params;
  params.scalar.scale = scale;
  std::vector<float> output(channels, 0.0f);
  auto rdsum_fn =
      reinterpret_cast<xnn_f16_f32acc_rdsum_ukernel_fn>(config.rd_ukernel2);
  const size_t stride1 = channels * sizeof(xnn_float16);
  const size_t stride2 = k1 * stride1;
  const size_t stride3 = k2 * stride2;
  rdsum_fn(channels, k1, k2, k3, input.data(), stride1, stride2, stride3,
           zero.data(), output.data(), &params);

  std::vector<uint32_t> bits(channels);
  for (size_t i = 0; i < channels; ++i) {
    std::memcpy(&bits[i], &output[i], sizeof(bits[i]));
  }
  return bits;
}
#endif

TEST(HardwareConfigResetTest, F16GemmConsistentArithmeticBitExactAcrossX86Isas) {
#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C
  HardwareConfigResetGuard reset_guard;
  const xnn_hardware_config* host_hw = xnn_init_hardware_config();
  ASSERT_NE(host_hw, nullptr);
  const uint64_t host_arch = host_hw->arch_flags;
  constexpr uint64_t kBaseline = xnn_arch_x86_avx | xnn_arch_x86_f16c;
  if ((host_arch & kBaseline) != kBaseline) {
    GTEST_SKIP();
  }

  constexpr uint32_t kConsistent = XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
  constexpr size_t kN = 73;
  constexpr size_t kGemmK = 37;
  constexpr size_t kKsTaps = 3;
  constexpr size_t kIgemmK = 13;
  constexpr size_t kMaxM = 7;

  std::vector<xnn_float16> gemm_a(kMaxM * kGemmK);
  for (size_t i = 0; i < gemm_a.size(); ++i) {
    gemm_a[i] = MakeTestF16(static_cast<uint32_t>(i + 1));
  }
  std::vector<xnn_float16> gemm_w(kN * kGemmK);
  for (size_t i = 0; i < gemm_w.size(); ++i) {
    gemm_w[i] = MakeTestF16(static_cast<uint32_t>(i + 1009));
  }
  std::vector<xnn_float16> bias(kN);
  for (size_t i = 0; i < bias.size(); ++i) {
    bias[i] = MakeTestF16(static_cast<uint32_t>(i + 5003));
  }
  std::vector<xnn_float16> igemm_a(kMaxM * kKsTaps * kIgemmK);
  for (size_t i = 0; i < igemm_a.size(); ++i) {
    igemm_a[i] = MakeTestF16(static_cast<uint32_t>(i + 7919));
  }
  std::vector<xnn_float16> igemm_w(kN * kKsTaps * kIgemmK);
  for (size_t i = 0; i < igemm_w.size(); ++i) {
    igemm_w[i] = MakeTestF16(static_cast<uint32_t>(i + 104729));
  }
  const xnn_float16 min_val = xnn_float16_from_float(-1.25f);
  const xnn_float16 max_val = xnn_float16_from_float(1.25f);

  const uint64_t tiers[] = {
      kBaseline,
      kBaseline | xnn_arch_x86_fma3,
      kBaseline | xnn_arch_x86_fma3 | xnn_arch_x86_avx2,
      kBaseline | xnn_arch_x86_fma3 | xnn_arch_x86_avx2 |
          xnn_arch_x86_avx512f | xnn_arch_x86_avx512skx,
      host_arch,
  };

  std::vector<uint16_t> expected_gemm_m1;
  std::vector<uint16_t> expected_gemm_m7;
  std::vector<uint16_t> expected_igemm_m1;
  std::vector<uint16_t> expected_igemm_m7;
  std::vector<xnn_gemm_ukernel_fn> tested_gemm_fns;

  for (uint64_t tier_flags : tiers) {
    if ((host_arch & tier_flags) != tier_flags) {
      continue;
    }
    xnn_hardware_config mock_hw{};
    mock_hw.arch_flags = tier_flags;
    xnn_set_hardware_config(&mock_hw);

    const xnn_gemm_config* config = xnn_init_f16_gemm_config(kConsistent);
    ASSERT_NE(config, nullptr);
    ASSERT_EQ(config->log2_kr, 0u);
    ASSERT_EQ(config->log2_sr, 0u);

    const xnn_gemm_ukernel_fn gemm_fn =
        config->minmax.gemm[config->mr - 1].function[XNN_UARCH_DEFAULT];
    if (std::find(tested_gemm_fns.begin(), tested_gemm_fns.end(), gemm_fn) ==
        tested_gemm_fns.end()) {
      tested_gemm_fns.push_back(gemm_fn);
    }

    const std::vector<uint16_t> gemm_m1 = RunF16Gemm(
        *config, /*m=*/1, kN, kGemmK, gemm_a, gemm_w, bias, min_val, max_val);
    const std::vector<uint16_t> gemm_m7 = RunF16Gemm(
        *config, kMaxM, kN, kGemmK, gemm_a, gemm_w, bias, min_val, max_val);
    const std::vector<uint16_t> igemm_m1 =
        RunF16Igemm(*config, /*m=*/1, kN, kKsTaps, kIgemmK, igemm_a, igemm_w,
                    bias, min_val, max_val);
    const std::vector<uint16_t> igemm_m7 =
        RunF16Igemm(*config, kMaxM, kN, kKsTaps, kIgemmK, igemm_a, igemm_w,
                    bias, min_val, max_val);

    if (expected_gemm_m1.empty()) {
      expected_gemm_m1 = gemm_m1;
      expected_gemm_m7 = gemm_m7;
      expected_igemm_m1 = igemm_m1;
      expected_igemm_m7 = igemm_m7;
    } else {
      EXPECT_EQ(gemm_m1, expected_gemm_m1) << "tier_flags=0x" << std::hex
                                           << tier_flags;
      EXPECT_EQ(gemm_m7, expected_gemm_m7) << "tier_flags=0x" << std::hex
                                           << tier_flags;
      EXPECT_EQ(igemm_m1, expected_igemm_m1) << "tier_flags=0x" << std::hex
                                             << tier_flags;
      EXPECT_EQ(igemm_m7, expected_igemm_m7) << "tier_flags=0x" << std::hex
                                             << tier_flags;
    }
  }
  uint64_t extra_f32acc_isas = 0;
#if XNN_ENABLE_FMA3
  extra_f32acc_isas |= xnn_arch_x86_fma3;
#endif
#if XNN_ENABLE_AVX2
  extra_f32acc_isas |= xnn_arch_x86_avx2;
#endif
#if XNN_ENABLE_AVX512SKX
  extra_f32acc_isas |= xnn_arch_x86_avx512skx;
#endif
  if (host_arch & extra_f32acc_isas) {
    EXPECT_GT(tested_gemm_fns.size(), 1u);
  }
#else
  GTEST_SKIP();
#endif
}

TEST(HardwareConfigResetTest, F16GemmConsistentArithmeticAcrossX86Isas) {
#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C
  HardwareConfigResetGuard reset_guard;
  constexpr uint32_t kConsistent = XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;

  constexpr uint64_t kF32AccIsas =
      xnn_arch_x86_avx | xnn_arch_x86_f16c | xnn_arch_x86_fma3 |
      xnn_arch_x86_avx2 | xnn_arch_x86_avx512f | xnn_arch_x86_avx512skx;

  xnn_hardware_config mock_f32acc{};
  mock_f32acc.arch_flags = kF32AccIsas;
  xnn_set_hardware_config(&mock_f32acc);

  const xnn_gemm_config* f32acc_gemm = xnn_init_f16_gemm_config(kConsistent);
  const xnn_gemm_config* f32acc_default =
      xnn_init_f16_gemm_config(/*flags=*/0);
  ASSERT_NE(f32acc_gemm, nullptr);
  ASSERT_NE(f32acc_default, nullptr);
  ASSERT_GT(f32acc_gemm->mr, 0u);
  const xnn_gemm_config f32acc_gemm_copy = *f32acc_gemm;
  EXPECT_EQ(f32acc_gemm->mr, f32acc_default->mr);
  EXPECT_EQ(f32acc_gemm->nr, f32acc_default->nr);
  EXPECT_EQ(
      f32acc_gemm->minmax.gemm[f32acc_gemm->mr - 1].function[XNN_UARCH_DEFAULT],
      f32acc_default->minmax.gemm[f32acc_default->mr - 1]
          .function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(f32acc_gemm->minmax.gemm[0].function[XNN_UARCH_DEFAULT],
            f32acc_default->minmax.gemm[0].function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(f32acc_gemm->minmax.igemm[f32acc_gemm->mr - 1]
                .function[XNN_UARCH_DEFAULT],
            f32acc_default->minmax.igemm[f32acc_default->mr - 1]
                .function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(f32acc_gemm->minmax.igemm[0].function[XNN_UARCH_DEFAULT],
            f32acc_default->minmax.igemm[0].function[XNN_UARCH_DEFAULT]);

  xnn_hardware_config mock_full{};
  mock_full.arch_flags = kF32AccIsas | xnn_arch_x86_avx512fp16 |
                         xnn_arch_x86_avx10_2 | xnn_arch_x86_avx512amxfp16;
  xnn_set_hardware_config(&mock_full);

  const xnn_gemm_config* full_gemm = xnn_init_f16_gemm_config(kConsistent);
  ASSERT_NE(full_gemm, nullptr);
  EXPECT_EQ(full_gemm->mr, f32acc_gemm_copy.mr);
  EXPECT_EQ(full_gemm->nr, f32acc_gemm_copy.nr);
  EXPECT_EQ(full_gemm->log2_kr, f32acc_gemm_copy.log2_kr);
  EXPECT_EQ(
      full_gemm->minmax.gemm[full_gemm->mr - 1].function[XNN_UARCH_DEFAULT],
      f32acc_gemm_copy.minmax.gemm[f32acc_gemm_copy.mr - 1]
          .function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(full_gemm->minmax.gemm[0].function[XNN_UARCH_DEFAULT],
            f32acc_gemm_copy.minmax.gemm[0].function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(
      full_gemm->minmax.igemm[full_gemm->mr - 1].function[XNN_UARCH_DEFAULT],
      f32acc_gemm_copy.minmax.igemm[f32acc_gemm_copy.mr - 1]
          .function[XNN_UARCH_DEFAULT]);
  EXPECT_EQ(full_gemm->minmax.igemm[0].function[XNN_UARCH_DEFAULT],
            f32acc_gemm_copy.minmax.igemm[0].function[XNN_UARCH_DEFAULT]);

#if XNN_ENABLE_AVX512FP16 || XNN_ENABLE_AVX10_2 || \
    (XNN_ARCH_X86_64 && XNN_ENABLE_AVX512AMXFP16)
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

TEST(HardwareConfigResetTest, F16GemmAvx10_2Dispatch) {
#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C && \
    XNN_ENABLE_AVX10_2
  HardwareConfigResetGuard reset_guard;
  constexpr uint64_t kAvx10_2Base =
      xnn_arch_x86_avx | xnn_arch_x86_f16c | xnn_arch_x86_fma3 |
      xnn_arch_x86_avx2 | xnn_arch_x86_avx512f | xnn_arch_x86_avx512skx |
      xnn_arch_x86_avx512fp16 | xnn_arch_x86_avx10_2;

  xnn_hardware_config mock_avx10_2{};
  mock_avx10_2.arch_flags = kAvx10_2Base;
  xnn_set_hardware_config(&mock_avx10_2);

  const xnn_gemm_config* avx10_2_cfg = xnn_init_f16_gemm_config(/*flags=*/0);
  ASSERT_NE(avx10_2_cfg, nullptr);
  EXPECT_EQ(avx10_2_cfg->mr, 10u);
  EXPECT_EQ(avx10_2_cfg->nr, 32u);
  EXPECT_EQ(avx10_2_cfg->log2_kr, 1u);
  EXPECT_EQ(avx10_2_cfg->minmax.gemm[0].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_gemm_ukernel_fn>(
                xnn_f16_gemm_minmax_ukernel_1x32c2__avx10_2_broadcast_acc2));
  EXPECT_EQ(avx10_2_cfg->minmax.gemm[3].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_gemm_ukernel_fn>(
                xnn_f16_gemm_minmax_ukernel_4x32c2__avx10_2_broadcast));
  EXPECT_EQ(avx10_2_cfg->minmax.gemm[9].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_gemm_ukernel_fn>(
                xnn_f16_gemm_minmax_ukernel_10x32c2__avx10_2_broadcast));
  EXPECT_EQ(avx10_2_cfg->minmax.igemm[0].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_igemm_ukernel_fn>(
                xnn_f16_igemm_minmax_ukernel_1x32c2__avx10_2_broadcast_acc2));
  EXPECT_EQ(avx10_2_cfg->minmax.igemm[3].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_igemm_ukernel_fn>(
                xnn_f16_igemm_minmax_ukernel_4x32c2__avx10_2_broadcast));
  EXPECT_EQ(avx10_2_cfg->minmax.igemm[9].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_igemm_ukernel_fn>(
                xnn_f16_igemm_minmax_ukernel_10x32c2__avx10_2_broadcast));

  const xnn_gemm_config* consistent_cfg =
      xnn_init_f16_gemm_config(XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC);
  ASSERT_NE(consistent_cfg, nullptr);
  EXPECT_EQ(consistent_cfg->log2_kr, 0u);

#if XNN_ARCH_X86_64 && XNN_ENABLE_AVX512AMXFP16
  xnn_hardware_config mock_amx_avx10_2{};
  mock_amx_avx10_2.arch_flags = kAvx10_2Base | xnn_arch_x86_avx512amxfp16;
  xnn_set_hardware_config(&mock_amx_avx10_2);

  const xnn_gemm_config* amx_avx10_2_cfg =
      xnn_init_f16_gemm_config(/*flags=*/0);
  ASSERT_NE(amx_avx10_2_cfg, nullptr);
  EXPECT_EQ(amx_avx10_2_cfg->mr, 16u);
  EXPECT_EQ(amx_avx10_2_cfg->nr, 64u);
  EXPECT_EQ(amx_avx10_2_cfg->log2_kr, 1u);
  EXPECT_EQ(amx_avx10_2_cfg->minmax.gemm[0].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_gemm_ukernel_fn>(
                xnn_f16_gemm_minmax_ukernel_1x64c2__avx10_2_broadcast_acc2));
  EXPECT_EQ(amx_avx10_2_cfg->minmax.gemm[15].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_gemm_ukernel_fn>(
                xnn_f16_gemm_minmax_ukernel_16x64c2__avx512amxfp16));
  EXPECT_EQ(amx_avx10_2_cfg->minmax.igemm[0].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_igemm_ukernel_fn>(
                xnn_f16_igemm_minmax_ukernel_1x64c2__avx10_2_broadcast_acc2));
  EXPECT_EQ(amx_avx10_2_cfg->minmax.igemm[3].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_igemm_ukernel_fn>(
                xnn_f16_igemm_minmax_ukernel_4x64c2__avx10_2_broadcast));
  EXPECT_EQ(amx_avx10_2_cfg->minmax.igemm[7].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_igemm_ukernel_fn>(
                xnn_f16_igemm_minmax_ukernel_8x64c2__avx10_2_broadcast));
  EXPECT_EQ(amx_avx10_2_cfg->minmax.igemm[15].function[XNN_UARCH_DEFAULT],
            reinterpret_cast<xnn_igemm_ukernel_fn>(
                xnn_f16_igemm_minmax_ukernel_16x64c2__avx512amxfp16));
#endif
#else
  GTEST_SKIP();
#endif
}

TEST(HardwareConfigResetTest,
     F16RdsumConsistentArithmeticBitExactAcrossX86Isas) {
#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C
  HardwareConfigResetGuard reset_guard;
  const xnn_hardware_config* host_hw = xnn_init_hardware_config();
  ASSERT_NE(host_hw, nullptr);
  const uint64_t host_arch = host_hw->arch_flags;
  constexpr uint64_t kBaseline = xnn_arch_x86_avx | xnn_arch_x86_f16c;
  if ((host_arch & kBaseline) != kBaseline) {
    GTEST_SKIP();
  }

  constexpr uint32_t kConsistent = XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
  constexpr size_t kK1 = 10;
  constexpr size_t kK2 = 3;
  constexpr size_t kK3 = 2;
  constexpr size_t kExtra = XNN_EXTRA_BYTES / sizeof(xnn_float16);
  const float scale = 1.0f / static_cast<float>(kK1 * kK2 * kK3);
  const size_t channel_sizes[] = {1, 7, 12, 31, 37, 64, 73, 139};
  const uint64_t tiers[] = {
      kBaseline,
      kBaseline | xnn_arch_x86_fma3 | xnn_arch_x86_avx2 |
          xnn_arch_x86_avx512f | xnn_arch_x86_avx512skx,
      host_arch,
  };

  for (size_t channels : channel_sizes) {
    const size_t num_inputs = kK3 * kK2 * kK1 * channels;
    std::vector<xnn_float16> input(num_inputs + kExtra,
                                   xnn_float16_from_bits(0x0000));
    for (size_t i = 0; i < num_inputs; ++i) {
      input[i] = MakeTestF16(static_cast<uint32_t>(i + channels * 97 + 1));
    }
    std::vector<xnn_float16> zero(channels + kExtra,
                                  xnn_float16_from_bits(0x0000));

    std::vector<uint32_t> expected_rsum;
    std::vector<uint32_t> expected_rsum2;
    std::vector<xnn_reduce_discontiguous_ukernel_fn2> tested_rsum_fns;
    std::vector<xnn_reduce_discontiguous_ukernel_fn2> tested_rsum2_fns;

    for (uint64_t tier_flags : tiers) {
      if ((host_arch & tier_flags) != tier_flags) {
        continue;
      }
      xnn_hardware_config mock_hw{};
      mock_hw.arch_flags = tier_flags;
      xnn_set_hardware_config(&mock_hw);

      const xnn_reduce_config* rsum =
          xnn_init_f16_f32acc_rsum_config(kConsistent);
      ASSERT_NE(rsum, nullptr);
      ASSERT_NE(rsum->rd_ukernel2, nullptr);
      if (std::find(tested_rsum_fns.begin(), tested_rsum_fns.end(),
                    rsum->rd_ukernel2) == tested_rsum_fns.end()) {
        tested_rsum_fns.push_back(rsum->rd_ukernel2);
      }

      const xnn_reduce_config* rsum2 =
          xnn_init_f16_f32acc_rsum2_config(kConsistent);
      ASSERT_NE(rsum2, nullptr);
      ASSERT_NE(rsum2->rd_ukernel2, nullptr);
      if (std::find(tested_rsum2_fns.begin(), tested_rsum2_fns.end(),
                    rsum2->rd_ukernel2) == tested_rsum2_fns.end()) {
        tested_rsum2_fns.push_back(rsum2->rd_ukernel2);
      }

      const std::vector<uint32_t> actual_rsum =
          RunF16Rdsum(*rsum, channels, kK1, kK2, kK3, scale, input, zero);
      const std::vector<uint32_t> actual_rsum2 =
          RunF16Rdsum(*rsum2, channels, kK1, kK2, kK3, scale, input, zero);

      if (expected_rsum.empty()) {
        expected_rsum = actual_rsum;
        expected_rsum2 = actual_rsum2;
      } else {
        EXPECT_EQ(actual_rsum, expected_rsum)
            << "channels=" << channels << " tier_flags=0x" << std::hex
            << tier_flags;
        EXPECT_EQ(actual_rsum2, expected_rsum2)
            << "channels=" << channels << " tier_flags=0x" << std::hex
            << tier_flags;
      }
    }
#if XNN_ENABLE_AVX512SKX
    if ((host_arch & xnn_arch_x86_avx512skx) != 0) {
      EXPECT_GT(tested_rsum_fns.size(), 1u);
      EXPECT_GT(tested_rsum2_fns.size(), 1u);
    }
#endif
  }
#else
  GTEST_SKIP();
#endif
}

TEST(HardwareConfigResetTest,
     F16SoftmaxAndReduceConsistentArithmeticAcrossX86Isas) {
#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C
  HardwareConfigResetGuard reset_guard;
  constexpr uint32_t kConsistent = XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;

  xnn_hardware_config mock_baseline{};
  mock_baseline.arch_flags = xnn_arch_x86_avx | xnn_arch_x86_f16c;
  xnn_set_hardware_config(&mock_baseline);

  const xnn_raddstoreexpminusmax_config* base_radd =
      xnn_init_f16_raddstoreexpminusmax_config(kConsistent);
  ASSERT_NE(base_radd, nullptr);
  const xnn_raddstoreexpminusmax_ukernel_fn base_radd_ukernel =
      base_radd->ukernel;
  ASSERT_NE(base_radd_ukernel, nullptr);

  const xnn_reduce_config* base_rsum =
      xnn_init_f16_f32acc_rsum_config(kConsistent);
  ASSERT_NE(base_rsum, nullptr);
  const xnn_reduce_config base_rsum_copy = *base_rsum;
  ASSERT_NE(base_rsum_copy.ukernel, nullptr);
  ASSERT_NE(base_rsum_copy.rd_ukernel2, nullptr);

  const xnn_reduce_config* base_rsum2 =
      xnn_init_f16_f32acc_rsum2_config(kConsistent);
  ASSERT_NE(base_rsum2, nullptr);
  const xnn_reduce_config base_rsum2_copy = *base_rsum2;
  ASSERT_NE(base_rsum2_copy.ukernel, nullptr);
  ASSERT_NE(base_rsum2_copy.rd_ukernel2, nullptr);

  xnn_hardware_config mock_full{};
  mock_full.arch_flags =
      xnn_arch_x86_avx | xnn_arch_x86_f16c | xnn_arch_x86_fma3 |
      xnn_arch_x86_avx2 | xnn_arch_x86_avx512f | xnn_arch_x86_avx512skx |
      xnn_arch_x86_avx512fp16 | xnn_arch_x86_avx512amxfp16;
  xnn_set_hardware_config(&mock_full);

  const xnn_raddstoreexpminusmax_config* full_radd =
      xnn_init_f16_raddstoreexpminusmax_config(kConsistent);
  ASSERT_NE(full_radd, nullptr);
  EXPECT_EQ(full_radd->ukernel, base_radd_ukernel);
#if XNN_ENABLE_AVX2 || XNN_ENABLE_AVX512F || XNN_ENABLE_AVX512FP16
  const xnn_raddstoreexpminusmax_config* full_radd_default =
      xnn_init_f16_raddstoreexpminusmax_config(/*flags=*/0);
  ASSERT_NE(full_radd_default, nullptr);
  EXPECT_NE(full_radd_default->ukernel, full_radd->ukernel);
#endif

  const xnn_reduce_config* full_rsum =
      xnn_init_f16_f32acc_rsum_config(kConsistent);
  ASSERT_NE(full_rsum, nullptr);
  EXPECT_EQ(full_rsum->ukernel, base_rsum_copy.ukernel);
  EXPECT_EQ(full_rsum->rd_ukernel, base_rsum_copy.rd_ukernel);
#if XNN_ENABLE_AVX512SKX
  const xnn_reduce_config* full_rsum_default =
      xnn_init_f16_f32acc_rsum_config(/*flags=*/0);
  ASSERT_NE(full_rsum_default, nullptr);
  EXPECT_NE(full_rsum_default->ukernel, full_rsum->ukernel);
  EXPECT_EQ(full_rsum->rd_ukernel2, full_rsum_default->rd_ukernel2);
  EXPECT_EQ(full_rsum->rd_width, full_rsum_default->rd_width);
  EXPECT_NE(full_rsum->rd_ukernel2, base_rsum_copy.rd_ukernel2);
#else
  EXPECT_EQ(full_rsum->rd_ukernel2, base_rsum_copy.rd_ukernel2);
  EXPECT_EQ(full_rsum->rd_width, base_rsum_copy.rd_width);
#endif

  const xnn_reduce_config* full_rsum2 =
      xnn_init_f16_f32acc_rsum2_config(kConsistent);
  ASSERT_NE(full_rsum2, nullptr);
  EXPECT_EQ(full_rsum2->ukernel, base_rsum2_copy.ukernel);
  EXPECT_EQ(full_rsum2->rd_ukernel, base_rsum2_copy.rd_ukernel);
#if XNN_ENABLE_AVX512SKX
  const xnn_reduce_config* full_rsum2_default =
      xnn_init_f16_f32acc_rsum2_config(/*flags=*/0);
  ASSERT_NE(full_rsum2_default, nullptr);
  EXPECT_NE(full_rsum2_default->ukernel, full_rsum2->ukernel);
  EXPECT_EQ(full_rsum2->rd_ukernel2, full_rsum2_default->rd_ukernel2);
  EXPECT_EQ(full_rsum2->rd_width, full_rsum2_default->rd_width);
  EXPECT_NE(full_rsum2->rd_ukernel2, base_rsum2_copy.rd_ukernel2);
#else
  EXPECT_EQ(full_rsum2->rd_ukernel2, base_rsum2_copy.rd_ukernel2);
  EXPECT_EQ(full_rsum2->rd_width, base_rsum2_copy.rd_width);
#endif
#else
  GTEST_SKIP();
#endif
}

TEST(HardwareConfigResetTest, F16UnaryConsistentArithmeticAcrossX86Isas) {
#if (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX && XNN_ENABLE_F16C
  HardwareConfigResetGuard reset_guard;
  constexpr uint32_t kConsistent = XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;

  xnn_hardware_config mock_baseline{};
  mock_baseline.arch_flags = xnn_arch_x86_avx | xnn_arch_x86_f16c;
  xnn_set_hardware_config(&mock_baseline);

  const xnn_unary_elementwise_config* base_approxgelu_ptr =
      xnn_init_f16_approxgelu_config(kConsistent);
  ASSERT_NE(base_approxgelu_ptr, nullptr);
  const xnn_unary_elementwise_config base_approxgelu = *base_approxgelu_ptr;
  ASSERT_NE(base_approxgelu.ukernel, nullptr);

  const xnn_unary_elementwise_config* base_sqrt_ptr =
      xnn_init_f16_sqrt_config(kConsistent);
  ASSERT_NE(base_sqrt_ptr, nullptr);
  const xnn_unary_elementwise_config base_sqrt = *base_sqrt_ptr;
  ASSERT_NE(base_sqrt.ukernel, nullptr);
  const xnn_unary_elementwise_config* base_sqrt_default_ptr =
      xnn_init_f16_sqrt_config(/*flags=*/0);
  ASSERT_NE(base_sqrt_default_ptr, nullptr);
  EXPECT_NE(base_sqrt.ukernel, base_sqrt_default_ptr->ukernel);

  const xnn_unary_elementwise_config* base_tanh_ptr =
      xnn_init_f16_tanh_config(kConsistent);
  ASSERT_NE(base_tanh_ptr, nullptr);
  const xnn_unary_elementwise_config base_tanh = *base_tanh_ptr;
  ASSERT_NE(base_tanh.ukernel, nullptr);

  EXPECT_EQ(xnn_init_f16_rsqrt_config(kConsistent), nullptr);
  EXPECT_NE(xnn_init_f16_rsqrt_config(/*flags=*/0), nullptr);

  xnn_hardware_config mock_full{};
  mock_full.arch_flags =
      xnn_arch_x86_avx | xnn_arch_x86_f16c | xnn_arch_x86_fma3 |
      xnn_arch_x86_avx2 | xnn_arch_x86_avx512f | xnn_arch_x86_avx512skx |
      xnn_arch_x86_avx512fp16 | xnn_arch_x86_avx512amxfp16;
  xnn_set_hardware_config(&mock_full);

  const xnn_unary_elementwise_config* full_approxgelu =
      xnn_init_f16_approxgelu_config(kConsistent);
  ASSERT_NE(full_approxgelu, nullptr);
  EXPECT_EQ(full_approxgelu->ukernel, base_approxgelu.ukernel);
#if XNN_ENABLE_AVX512F || XNN_ENABLE_AVX512FP16
  const xnn_unary_elementwise_config* full_approxgelu_default =
      xnn_init_f16_approxgelu_config(/*flags=*/0);
  ASSERT_NE(full_approxgelu_default, nullptr);
  EXPECT_NE(full_approxgelu_default->ukernel, full_approxgelu->ukernel);
#endif

  const xnn_unary_elementwise_config* full_sqrt =
      xnn_init_f16_sqrt_config(kConsistent);
  ASSERT_NE(full_sqrt, nullptr);
  EXPECT_EQ(full_sqrt->ukernel, base_sqrt.ukernel);

  const xnn_unary_elementwise_config* full_tanh =
      xnn_init_f16_tanh_config(kConsistent);
  ASSERT_NE(full_tanh, nullptr);
  EXPECT_EQ(full_tanh->ukernel, base_tanh.ukernel);
#if XNN_ENABLE_AVX512F || XNN_ENABLE_AVX512FP16
  const xnn_unary_elementwise_config* full_tanh_default =
      xnn_init_f16_tanh_config(/*flags=*/0);
  ASSERT_NE(full_tanh_default, nullptr);
  EXPECT_NE(full_tanh_default->ukernel, full_tanh->ukernel);
#endif

  EXPECT_EQ(xnn_init_f16_rsqrt_config(kConsistent), nullptr);
  EXPECT_NE(xnn_init_f16_rsqrt_config(/*flags=*/0), nullptr);
#else
  GTEST_SKIP();
#endif
}

}  // namespace
