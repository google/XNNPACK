// Copyright 2023 Google LLC
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/dwconv.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/init-once.h"
#include "src/xnnpack/kai-dwconv.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"

static struct xnn_dwconv_config f16_dwconv_config[XNN_MAX_F16_DWCONV_UKERNELS] = {0};
static struct xnn_dwconv_config f32_dwconv_config[XNN_MAX_F32_DWCONV_UKERNELS] = {0};
static struct xnn_kai_dwconv_config kai_f32_dwconv_config = {0};
static struct xnn_dwconv_config bf16_f32_dwconv_config[XNN_MAX_BF16_F32_DWCONV_UKERNELS] = {0};
static struct xnn_dwconv_config qs8_qc8w_dwconv_config[XNN_MAX_QC8_DWCONV_UKERNELS] = {0};
static struct xnn_dwconv_config qs8_dwconv_config[XNN_MAX_QS8_DWCONV_UKERNELS] = {0};
static struct xnn_dwconv_config qu8_dwconv_config[XNN_MAX_QU8_DWCONV_UKERNELS] = {0};

XNN_INIT_ONCE_GUARD(f16_dwconv);
XNN_INIT_ONCE_GUARD(f32_dwconv);
XNN_INIT_ONCE_GUARD(kai_f32_dwconv);
XNN_INIT_ONCE_GUARD(bf16_f32_dwconv);
XNN_INIT_ONCE_GUARD(qs8_qc8w_dwconv);
XNN_INIT_ONCE_GUARD(qs8_dwconv);
XNN_INIT_ONCE_GUARD(qu8_dwconv);

// Macros to log the microkernel names if and when they are registered.
#define XNN_INIT_DWCONV_UKERNEL(ukernel) \
  ukernel;       \
  xnn_log_info("Using dwconv microkernel '%s'.", #ukernel);

static void clear_dwconv_config(struct xnn_dwconv_config* config,
                                size_t count) {
  const struct xnn_dwconv_config empty = {0};
  for (size_t i = 0; i < count; ++i) {
    config[i] = empty;
  }
}

static void init_f16_dwconv_config(void) {
  clear_dwconv_config(f16_dwconv_config, XNN_MAX_F16_DWCONV_UKERNELS);
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_3p16c__neonfp16arith);
      f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[0].channel_tile = 16;
      f16_dwconv_config[0].primary_tile = 3;

      f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_4p16c__neonfp16arith);
      f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[1].channel_tile = 16;
      f16_dwconv_config[1].primary_tile = 4;

      f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_9p8c__neonfp16arith);
      f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[2].channel_tile = 8;
      f16_dwconv_config[2].primary_tile = 9;

      f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_25p8c__neonfp16arith_acc2);
      f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[3].channel_tile = 8;
      f16_dwconv_config[3].primary_tile = 25;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_3p16c__neonfp16arith);
      f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[0].channel_tile = 16;
      f16_dwconv_config[0].primary_tile = 3;

      f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_4p16c__neonfp16arith);
      f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[1].channel_tile = 16;
      f16_dwconv_config[1].primary_tile = 4;

      f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_9p16c__neonfp16arith);
      f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[2].channel_tile = 16;
      f16_dwconv_config[2].primary_tile = 9;

      f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_25p8c__neonfp16arith_acc2);
      f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[3].channel_tile = 8;
      f16_dwconv_config[3].primary_tile = 25;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512FP16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
        f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_3p32c__avx512fp16);
        f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[0].channel_tile = 32;
        f16_dwconv_config[0].primary_tile = 3;

        f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_4p32c__avx512fp16);
        f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[1].channel_tile = 32;
        f16_dwconv_config[1].primary_tile = 4;

        f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_9p32c__avx512fp16);
        f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[2].channel_tile = 32;
        f16_dwconv_config[2].primary_tile = 9;

        f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_25p32c__avx512fp16_acc2);
        f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[3].channel_tile = 32;
        f16_dwconv_config[3].primary_tile = 25;
      } else
    #endif  // XNN_ENABLE_AVX512FP16
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_3p16c__fma3);
        f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[0].channel_tile = 16;
        f16_dwconv_config[0].primary_tile = 3;

        f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_4p16c__fma3);
        f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[1].channel_tile = 16;
        f16_dwconv_config[1].primary_tile = 4;

        f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_9p16c__fma3);
        f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[2].channel_tile = 16;
        f16_dwconv_config[2].primary_tile = 9;

        f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_25p8c__fma3_acc2);
        f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[3].channel_tile = 8;
        f16_dwconv_config[3].primary_tile = 25;
      } else
    #endif  // XNN_ENABLE_FMA3
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_3p16c__f16c);
        f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[0].channel_tile = 16;
        f16_dwconv_config[0].primary_tile = 3;

        f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_4p16c__f16c);
        f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[1].channel_tile = 16;
        f16_dwconv_config[1].primary_tile = 4;

        f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_9p16c__f16c);
        f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[2].channel_tile = 16;
        f16_dwconv_config[2].primary_tile = 9;

        f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_25p8c__f16c_acc2);
        f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
        f16_dwconv_config[3].channel_tile = 8;
        f16_dwconv_config[3].primary_tile = 25;
      } else
    #endif  // XNN_ENABLE_F16C
    {
    }
  #elif XNN_ARCH_WASMRELAXEDSIMDFP16
    f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_3p1c__scalar_acc2);
    f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
    f16_dwconv_config[0].channel_tile = 1;
    f16_dwconv_config[0].primary_tile = 3;

    f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_4p1c__scalar_acc2);
    f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
    f16_dwconv_config[1].channel_tile = 1;
    f16_dwconv_config[1].primary_tile = 4;

    f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_9p8c__wasmrelaxedsimd);
    f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
    f16_dwconv_config[2].channel_tile = 8;
    f16_dwconv_config[2].primary_tile = 9;

    f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_25p8c__wasmrelaxedsimd_acc2);
    f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
    f16_dwconv_config[3].channel_tile = 8;
    f16_dwconv_config[3].primary_tile = 25;
  #elif XNN_ARCH_WASMRELAXEDSIMD
    f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_3p1c__scalar_acc2);
    f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
    f16_dwconv_config[0].channel_tile = 1;
    f16_dwconv_config[0].primary_tile = 3;

    f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_4p1c__scalar_acc2);
    f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
    f16_dwconv_config[1].channel_tile = 1;
    f16_dwconv_config[1].primary_tile = 4;

    f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_9p8c__wasmrelaxedsimd);
    f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
    f16_dwconv_config[2].channel_tile = 8;
    f16_dwconv_config[2].primary_tile = 9;

    f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_25p8c__wasmrelaxedsimd_acc2);
    f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
    f16_dwconv_config[3].channel_tile = 8;
    f16_dwconv_config[3].primary_tile = 25;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_3p8vc__rvvfp16arith);
      f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[0].channel_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_dwconv_config[0].primary_tile = 3;

      f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_4p8vc__rvvfp16arith);
      f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[1].channel_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_dwconv_config[1].primary_tile = 4;

      f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_9p8vc__rvvfp16arith);
      f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[2].channel_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_dwconv_config[2].primary_tile = 9;

      f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_dwconv_minmax_ukernel_25p8vc__rvvfp16arith);
      f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[3].channel_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_dwconv_config[3].primary_tile = 25;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f16_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_3p128c__hvx);
      f16_dwconv_config[0].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[0].channel_tile = 128;
      f16_dwconv_config[0].primary_tile = 3;

      f16_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_4p128c__hvx);
      f16_dwconv_config[1].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[1].channel_tile = 128;
      f16_dwconv_config[1].primary_tile = 4;

      f16_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_9p128c__hvx);
      f16_dwconv_config[2].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[2].channel_tile = 128;
      f16_dwconv_config[2].primary_tile = 9;

      f16_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f16_f32acc_dwconv_minmax_ukernel_25p128c__hvx);
      f16_dwconv_config[3].init.f16 = xnn_init_f16_minmax_scalar_params;
      f16_dwconv_config[3].channel_tile = 128;
      f16_dwconv_config[3].primary_tile = 25;
    }
  #endif
}

static void init_f32_dwconv_config(void) {
  clear_dwconv_config(f32_dwconv_config, XNN_MAX_F32_DWCONV_UKERNELS);
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p8c__neon);
      f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[0].channel_tile = 8;
      f32_dwconv_config[0].primary_tile = 3;

      f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p8c__neon);
      f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[1].channel_tile = 8;
      f32_dwconv_config[1].primary_tile = 4;

      f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p8c__neon);
      f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[2].channel_tile = 8;
      f32_dwconv_config[2].primary_tile = 9;

      f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p8c__neon);
      f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[3].channel_tile = 8;
      f32_dwconv_config[3].primary_tile = 25;
    } else {
      f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p1c__scalar_acc2);
      f32_dwconv_config[0].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p1c__scalar_acc2);
      f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[0].channel_tile = 1;
      f32_dwconv_config[0].primary_tile = 3;

      f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p1c__scalar_acc2);
      f32_dwconv_config[1].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p1c__scalar_acc2);
      f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[1].channel_tile = 1;
      f32_dwconv_config[1].primary_tile = 4;

      f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p1c__scalar_acc2);
      f32_dwconv_config[2].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p1c__scalar_acc2);
      f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[2].channel_tile = 1;
      f32_dwconv_config[2].primary_tile = 9;

      f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p2c__scalar_acc2);
      f32_dwconv_config[3].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_25p2c__scalar_acc2);
      f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[3].channel_tile = 2;
      f32_dwconv_config[3].primary_tile = 25;
    }
  #elif XNN_ARCH_ARM64
    f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p8c__neonfma);
    f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
    f32_dwconv_config[0].channel_tile = 8;
    f32_dwconv_config[0].primary_tile = 3;

    f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p8c__neonfma);
    f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
    f32_dwconv_config[1].channel_tile = 8;
    f32_dwconv_config[1].primary_tile = 4;

    #if XNN_PLATFORM_IOS || XNN_PLATFORM_MAC || XNN_PLATFORM_WINDOWS
      const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
      assert(hardware_config != NULL);
      (void) hardware_config;  // May be unused.
      f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p8c__neonfma);
      f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[2].channel_tile = 8;
      f32_dwconv_config[2].primary_tile = 9;
    #else  // !XNN_PLATFORM_IOS && !XNN_PLATFORM_MAC
      const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
      assert(hardware_config != NULL);
      (void) hardware_config;  // May be unused.
      switch (hardware_config->uarch[0]) {
        case xnn_uarch_kryo:
          f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p8c__neonfma);
          f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
          f32_dwconv_config[2].channel_tile = 8;
          f32_dwconv_config[2].primary_tile = 9;
          break;
        #if XNN_ENABLE_ASSEMBLY
          case xnn_uarch_cortex_a53:
          case xnn_uarch_cortex_a55r0:
          case xnn_uarch_cortex_a55:
            f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p4c__asm_aarch64_neonfma_cortex_a55);
            f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
            f32_dwconv_config[2].channel_tile = 4;
            f32_dwconv_config[2].primary_tile = 9;
            break;
        #endif  // XNN_ENABLE_ASSEMBLY
        default:
          f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p8c__neonfma);
          f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
          f32_dwconv_config[2].channel_tile = 8;
          f32_dwconv_config[2].primary_tile = 9;
          break;
      }
    #endif  // XNN_PLATFORM_IOS && XNN_PLATFORM_MAC

    #if (XNN_PLATFORM_MAC || XNN_PLATFORM_IOS) && XNN_ENABLE_ARM_SME_ACLE && XNN_ENABLE_ARM_SME2
      if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
        f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p1vc__sme2);
        f32_dwconv_config[2].linear = NULL;
        f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[2].channel_tile = xnn_f32_dwconv_minmax_ukernel_9p1vc__sme2_get_channel_tile();
        f32_dwconv_config[2].primary_tile = 9;
      }
    #endif

    f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p8c__neonfma_acc2);
    f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
    f32_dwconv_config[3].channel_tile = 8;
    f32_dwconv_config[3].primary_tile = 25;

  #elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && (XNN_ENABLE_AVX512F || XNN_ENABLE_FMA3 || XNN_ENABLE_AVX || XNN_ENABLE_SSE)
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p16c__avx512f);
        f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[0].channel_tile = 16;
        f32_dwconv_config[0].primary_tile = 3;

        f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p16c__avx512f);
        f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[1].channel_tile = 16;
        f32_dwconv_config[1].primary_tile = 4;

        f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p16c__avx512f);
        f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[2].channel_tile = 16;
        f32_dwconv_config[2].primary_tile = 9;

        f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p16c__avx512f);
        f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[3].channel_tile = 16;
        f32_dwconv_config[3].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p16c__fma3);
        f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[0].channel_tile = 16;
        f32_dwconv_config[0].primary_tile = 3;

        f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p16c__fma3);
        f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[1].channel_tile = 16;
        f32_dwconv_config[1].primary_tile = 4;

        f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p16c__fma3);
        f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[2].channel_tile = 16;
        f32_dwconv_config[2].primary_tile = 9;

        f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p16c__fma3);
        f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[3].channel_tile = 16;
        f32_dwconv_config[3].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p16c__avx);
        f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[0].channel_tile = 16;
        f32_dwconv_config[0].primary_tile = 3;

        f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p16c__avx);
        f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[1].channel_tile = 16;
        f32_dwconv_config[1].primary_tile = 4;

        f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p16c__avx);
        f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[2].channel_tile = 16;
        f32_dwconv_config[2].primary_tile = 9;

        f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p16c__avx);
        f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[3].channel_tile = 16;
        f32_dwconv_config[3].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_SSE
      {
        f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p8c__sse);
        f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[0].channel_tile = 8;
        f32_dwconv_config[0].primary_tile = 3;

        f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p8c__sse);
        f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[1].channel_tile = 8;
        f32_dwconv_config[1].primary_tile = 4;

        f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p8c__sse);
        f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[2].channel_tile = 8;
        f32_dwconv_config[2].primary_tile = 9;

        f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p8c__sse);
        f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[3].channel_tile = 8;
        f32_dwconv_config[3].primary_tile = 25;
      }
    #else
      {
        xnn_log_warning("No supported x86 f32 dwconv microkernel available (XNN_ENABLE_SSE=0).");
      }
    #endif

  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    #if XNN_ARCH_WASMRELAXEDSIMD
      f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p8c__wasmrelaxedsimd_fma);
      f32_dwconv_config[0].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p8c__wasmrelaxedsimd_fma);
      f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[0].channel_tile = 8;
      f32_dwconv_config[0].primary_tile = 3;

      f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p8c__wasmrelaxedsimd_fma);
      f32_dwconv_config[1].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p8c__wasmrelaxedsimd_fma);
      f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[1].channel_tile = 8;
      f32_dwconv_config[1].primary_tile = 4;

      f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p8c__wasmrelaxedsimd_fma);
      f32_dwconv_config[2].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p8c__wasmrelaxedsimd_fma);
      f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[2].channel_tile = 8;
      f32_dwconv_config[2].primary_tile = 9;
    #else
      const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
      assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
      if (hardware_config->is_x86) {
        f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p8c__wasmsimd_x86);
        f32_dwconv_config[0].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p8c__wasmsimd);
        f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[0].channel_tile = 8;
        f32_dwconv_config[0].primary_tile = 3;

        f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p8c__wasmsimd_x86);
        f32_dwconv_config[1].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p8c__wasmsimd);
        f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[1].channel_tile = 8;
        f32_dwconv_config[1].primary_tile = 4;

        f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p8c__wasmsimd_x86);
        f32_dwconv_config[2].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p8c__wasmsimd);
        f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[2].channel_tile = 8;
        f32_dwconv_config[2].primary_tile = 9;
      } else {
        f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p4c__wasmsimd_arm);
        f32_dwconv_config[0].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p4c__wasmsimd);
        f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[0].channel_tile = 4;
        f32_dwconv_config[0].primary_tile = 3;

        f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p4c__wasmsimd_arm);
        f32_dwconv_config[1].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p4c__wasmsimd);
        f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[1].channel_tile = 4;
        f32_dwconv_config[1].primary_tile = 4;

        f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p4c__wasmsimd_arm);
        f32_dwconv_config[2].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p4c__wasmsimd);
        f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        f32_dwconv_config[2].channel_tile = 4;
        f32_dwconv_config[2].primary_tile = 9;
      }
    #endif

    #if XNN_ARCH_WASMRELAXEDSIMD
      f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p8c__wasmrelaxedsimd_fma);
      f32_dwconv_config[3].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_25p8c__wasmrelaxedsimd_fma);
      f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[3].channel_tile = 8;
      f32_dwconv_config[3].primary_tile = 25;
    #else
      f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p4c__wasmsimd_arm);
      f32_dwconv_config[3].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_25p4c__wasmsimd);
      f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[3].channel_tile = 4;
      f32_dwconv_config[3].primary_tile = 25;
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      size_t lmul = 4;
      const int element_size = 4;  // size of float

      f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p4vc__rvv);
      f32_dwconv_config[0].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p4vc__rvv);
      f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[0].channel_tile = hardware_config->vlenb / element_size * lmul;
      f32_dwconv_config[0].primary_tile = 3;

      f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p4vc__rvv);
      f32_dwconv_config[1].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p4vc__rvv);
      f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[1].channel_tile = hardware_config->vlenb / element_size * lmul;
      f32_dwconv_config[1].primary_tile = 4;

      f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p4vc__rvv);
      f32_dwconv_config[2].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p4vc__rvv);
      f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[2].channel_tile = hardware_config->vlenb / element_size * lmul;
      f32_dwconv_config[2].primary_tile = 9;

      f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p4vc__rvv);
      f32_dwconv_config[3].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_25p4vc__rvv);
      f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[3].channel_tile = hardware_config->vlenb / element_size * lmul;
      f32_dwconv_config[3].primary_tile = 25;

      lmul = 8;

      f32_dwconv_config[4].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p8vc__rvv);
      f32_dwconv_config[4].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p8vc__rvv);
      f32_dwconv_config[4].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[4].channel_tile = hardware_config->vlenb / element_size * lmul;
      f32_dwconv_config[4].primary_tile = 3;

      f32_dwconv_config[5].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p8vc__rvv);
      f32_dwconv_config[5].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p8vc__rvv);
      f32_dwconv_config[5].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[5].channel_tile = hardware_config->vlenb / element_size * lmul;
      f32_dwconv_config[5].primary_tile = 4;

      f32_dwconv_config[6].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p8vc__rvv);
      f32_dwconv_config[6].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p8vc__rvv);
      f32_dwconv_config[6].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[6].channel_tile = hardware_config->vlenb / element_size * lmul;
      f32_dwconv_config[6].primary_tile = 9;

      f32_dwconv_config[7].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p8vc__rvv);
      f32_dwconv_config[7].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_25p8vc__rvv);
      f32_dwconv_config[7].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[7].channel_tile = hardware_config->vlenb / element_size * lmul;
      f32_dwconv_config[7].primary_tile = 25;
    } else {
      f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p1c__scalar_acc2);
      f32_dwconv_config[0].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p1c__scalar_acc2);
      f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[0].channel_tile = 1;
      f32_dwconv_config[0].primary_tile = 3;

      f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p1c__scalar_acc2);
      f32_dwconv_config[1].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p1c__scalar_acc2);
      f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[1].channel_tile = 1;
      f32_dwconv_config[1].primary_tile = 4;

      f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p1c__scalar_acc2);
      f32_dwconv_config[2].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p1c__scalar_acc2);
      f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[2].channel_tile = 1;
      f32_dwconv_config[2].primary_tile = 9;

      f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p2c__scalar_acc2);
      f32_dwconv_config[3].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_25p2c__scalar_acc2);
      f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[3].channel_tile = 2;
      f32_dwconv_config[3].primary_tile = 25;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p64c__hvx_acc2);
      f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[0].channel_tile = 64;
      f32_dwconv_config[0].primary_tile = 3;

      f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p64c__hvx_acc2);
      f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[1].channel_tile = 64;
      f32_dwconv_config[1].primary_tile = 4;

      f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p64c__hvx_acc2);
      f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[2].channel_tile = 64;
      f32_dwconv_config[2].primary_tile = 9;

      f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p64c__hvx_acc2);
      f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[3].channel_tile = 64;
      f32_dwconv_config[3].primary_tile = 25;
    } else {
      f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p1c__scalar_acc2);
      f32_dwconv_config[0].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p1c__scalar_acc2);
      f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[0].channel_tile = 1;
      f32_dwconv_config[0].primary_tile = 3;

      f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p1c__scalar_acc2);
      f32_dwconv_config[1].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p1c__scalar_acc2);
      f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[1].channel_tile = 1;
      f32_dwconv_config[1].primary_tile = 4;

      f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p1c__scalar_acc2);
      f32_dwconv_config[2].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p1c__scalar_acc2);
      f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[2].channel_tile = 1;
      f32_dwconv_config[2].primary_tile = 9;

      f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p2c__scalar_acc2);
      f32_dwconv_config[3].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_25p2c__scalar_acc2);
      f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
      f32_dwconv_config[3].channel_tile = 2;
      f32_dwconv_config[3].primary_tile = 25;
    }
  #else
    f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_3p1c__scalar_acc2);
    f32_dwconv_config[0].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_3p1c__scalar_acc2);
    f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
    f32_dwconv_config[0].channel_tile = 1;
    f32_dwconv_config[0].primary_tile = 3;

    f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_4p1c__scalar_acc2);
    f32_dwconv_config[1].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_4p1c__scalar_acc2);
    f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
    f32_dwconv_config[1].channel_tile = 1;
    f32_dwconv_config[1].primary_tile = 4;

    f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_9p1c__scalar_acc2);
    f32_dwconv_config[2].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_9p1c__scalar_acc2);
    f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
    f32_dwconv_config[2].channel_tile = 1;
    f32_dwconv_config[2].primary_tile = 9;

    f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_minmax_ukernel_25p2c__scalar_acc2);
    f32_dwconv_config[3].linear = XNN_INIT_DWCONV_UKERNEL(xnn_f32_dwconv_ukernel_25p2c__scalar_acc2);
    f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
    f32_dwconv_config[3].channel_tile = 2;
    f32_dwconv_config[3].primary_tile = 25;
  #endif
}

static void init_bf16_f32_dwconv_config(void) {
  clear_dwconv_config(bf16_f32_dwconv_config, XNN_MAX_BF16_F32_DWCONV_UKERNELS);
  #if XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_bf16_f32_dwconv_minmax_ukernel_3p8c__neonbf16);
        bf16_f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
        bf16_f32_dwconv_config[0].channel_tile = 8;
        bf16_f32_dwconv_config[0].primary_tile = 3;

        bf16_f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_bf16_f32_dwconv_minmax_ukernel_4p8c__neonbf16);
        bf16_f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
        bf16_f32_dwconv_config[1].channel_tile = 8;
        bf16_f32_dwconv_config[1].primary_tile = 4;

        bf16_f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_bf16_f32_dwconv_minmax_ukernel_9p8c__neonbf16);
        bf16_f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        bf16_f32_dwconv_config[2].channel_tile = 8;
        bf16_f32_dwconv_config[2].primary_tile = 9;

        bf16_f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_bf16_f32_dwconv_minmax_ukernel_25p8c__neonbf16_acc2);
        bf16_f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
        bf16_f32_dwconv_config[3].channel_tile = 8;
        bf16_f32_dwconv_config[3].primary_tile = 25;
      }
    #endif  // XNN_ENABLE_ARM_BF16
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        bf16_f32_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_bf16_f32_dwconv_minmax_ukernel_3p16c__avx512skx);
        bf16_f32_dwconv_config[0].init.f32 = xnn_init_f32_minmax_scalar_params;
        bf16_f32_dwconv_config[0].channel_tile = 16;
        bf16_f32_dwconv_config[0].primary_tile = 3;

        bf16_f32_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_bf16_f32_dwconv_minmax_ukernel_4p16c__avx512skx);
        bf16_f32_dwconv_config[1].init.f32 = xnn_init_f32_minmax_scalar_params;
        bf16_f32_dwconv_config[1].channel_tile = 16;
        bf16_f32_dwconv_config[1].primary_tile = 4;

        bf16_f32_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_bf16_f32_dwconv_minmax_ukernel_9p16c__avx512skx);
        bf16_f32_dwconv_config[2].init.f32 = xnn_init_f32_minmax_scalar_params;
        bf16_f32_dwconv_config[2].channel_tile = 16;
        bf16_f32_dwconv_config[2].primary_tile = 9;

        bf16_f32_dwconv_config[3].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_bf16_f32_dwconv_minmax_ukernel_25p16c__avx512skx_acc2);
        bf16_f32_dwconv_config[3].init.f32 = xnn_init_f32_minmax_scalar_params;
        bf16_f32_dwconv_config[3].channel_tile = 16;
        bf16_f32_dwconv_config[3].primary_tile = 25;
      }
    #endif
  #endif  // XNN_ARCH_X86 || XNN_ARCH_X86_64
}

static void init_qs8_qc8w_dwconv_config(void) {
  clear_dwconv_config(qs8_qc8w_dwconv_config, XNN_MAX_QC8_DWCONV_UKERNELS);
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_v8) {
        qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p16c__neonv8_mla8_ld64);
        qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neonv8_params;
        qs8_qc8w_dwconv_config[0].channel_tile = 16;
        qs8_qc8w_dwconv_config[0].primary_tile = 3;
        qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p16c__neonv8_mla8_ld64);
        qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neonv8_params;
        qs8_qc8w_dwconv_config[1].channel_tile = 16;
        qs8_qc8w_dwconv_config[1].primary_tile = 9;
        qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p8c__neonv8_mla8_ld64);
        qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neonv8_params;
        qs8_qc8w_dwconv_config[2].channel_tile = 8;
        qs8_qc8w_dwconv_config[2].primary_tile = 25;
      } else {
        qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p16c__neon_mla8_ld128);
        qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neon_params;
        qs8_qc8w_dwconv_config[0].channel_tile = 16;
        qs8_qc8w_dwconv_config[0].primary_tile = 3;
        qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p16c__neon_mla8_ld64);
        qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neon_params;
        qs8_qc8w_dwconv_config[1].channel_tile = 16;
        qs8_qc8w_dwconv_config[1].primary_tile = 9;
        qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p8c__neon_mla8_ld64);
        qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neon_params;
        qs8_qc8w_dwconv_config[2].channel_tile = 8;
        qs8_qc8w_dwconv_config[2].primary_tile = 25;
      }
    } else {
      qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p1c__scalar_fmagic);
      qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[0].channel_tile = 1;
      qs8_qc8w_dwconv_config[0].primary_tile = 3;
      qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p1c__scalar_fmagic);
      qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[1].channel_tile = 1;
      qs8_qc8w_dwconv_config[1].primary_tile = 9;
      qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p1c__scalar_fmagic);
      qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[2].channel_tile = 1;
      qs8_qc8w_dwconv_config[2].primary_tile = 25;
    }
  #elif XNN_ARCH_ARM64
    qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p16c__neonv8_mla8_ld128);
    qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neonv8_params;
    qs8_qc8w_dwconv_config[0].channel_tile = 16;
    qs8_qc8w_dwconv_config[0].primary_tile = 3;
    qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p16c__neonv8_mla8_ld64);
    qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neonv8_params;
    qs8_qc8w_dwconv_config[1].channel_tile = 16;
    qs8_qc8w_dwconv_config[1].primary_tile = 9;
    qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p16c__neonv8_mla8_ld64);
    qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_neonv8_params;
    qs8_qc8w_dwconv_config[2].channel_tile = 16;
    qs8_qc8w_dwconv_config[2].primary_tile = 25;
  #elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && (XNN_ENABLE_AVX512SKX || XNN_ENABLE_AVX2 || XNN_ENABLE_AVX || XNN_ENABLE_SSE41 || XNN_ENABLE_SSE2)
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p32c__avx512skx_mul32);
        qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[0].channel_tile = 32;
        qs8_qc8w_dwconv_config[0].primary_tile = 3;
        qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p32c__avx512skx_mul32);
        qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[1].channel_tile = 32;
        qs8_qc8w_dwconv_config[1].primary_tile = 9;
        qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p32c__avx512skx_mul32);
        qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[2].channel_tile = 32;
        qs8_qc8w_dwconv_config[2].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p16c__avx2_mul32);
        qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[0].channel_tile = 16;
        qs8_qc8w_dwconv_config[0].primary_tile = 3;
        qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p16c__avx2_mul32);
        qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[1].channel_tile = 16;
        qs8_qc8w_dwconv_config[1].primary_tile = 9;
        qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p16c__avx2_mul32);
        qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[2].channel_tile = 16;
        qs8_qc8w_dwconv_config[2].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p16c__avx_mul16_add16);
        qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[0].channel_tile = 16;
        qs8_qc8w_dwconv_config[0].primary_tile = 3;
        qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p16c__avx_mul16_add16);
        qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[1].channel_tile = 16;
        qs8_qc8w_dwconv_config[1].primary_tile = 9;
        qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p16c__avx_mul16_add16);
        qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[2].channel_tile = 16;
        qs8_qc8w_dwconv_config[2].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p8c__sse41_mul16);
        qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[0].channel_tile = 8;
        qs8_qc8w_dwconv_config[0].primary_tile = 3;
        qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p8c__sse41_mul16);
        qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[1].channel_tile = 8;
        qs8_qc8w_dwconv_config[1].primary_tile = 9;
        qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p8c__sse41_mul16);
        qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[2].channel_tile = 8;
        qs8_qc8w_dwconv_config[2].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      {
        qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p8c__sse2_mul16);
        qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[0].channel_tile = 8;
        qs8_qc8w_dwconv_config[0].primary_tile = 3;
        qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p8c__sse2_mul16);
        qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[1].channel_tile = 8;
        qs8_qc8w_dwconv_config[1].primary_tile = 9;
        qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p8c__sse2_mul16);
        qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
        qs8_qc8w_dwconv_config[2].channel_tile = 8;
        qs8_qc8w_dwconv_config[2].primary_tile = 25;
      }
    #else
      {
        xnn_log_warning("No supported x86 qs8_qc8w dwconv microkernel available (XNN_ENABLE_SSE2=0).");
      }
    #endif
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p16c__wasmsimd_mul16_add16);
    qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
    qs8_qc8w_dwconv_config[0].channel_tile = 16;
    qs8_qc8w_dwconv_config[0].primary_tile = 3;
    qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p16c__wasmsimd_mul16_add16);
    qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
    qs8_qc8w_dwconv_config[1].channel_tile = 16;
    qs8_qc8w_dwconv_config[1].primary_tile = 9;
    qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p16c__wasmsimd_mul16_add16);
    qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
    qs8_qc8w_dwconv_config[2].channel_tile = 16;
    qs8_qc8w_dwconv_config[2].primary_tile = 25;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p8vc__rvv);
      qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[0].channel_tile = 8 * hardware_config->vlenb / sizeof(int32_t);
      qs8_qc8w_dwconv_config[0].primary_tile = 3;
      qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p8vc__rvv);
      qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[1].channel_tile = 8 * hardware_config->vlenb / sizeof(int32_t);
      qs8_qc8w_dwconv_config[1].primary_tile = 9;
      qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p8vc__rvv);
      qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[2].channel_tile = 8 * hardware_config->vlenb / sizeof(int32_t);
      qs8_qc8w_dwconv_config[2].primary_tile = 25;
    } else {
      qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p2c__scalar_lrintf);
      qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[0].channel_tile = 2;
      qs8_qc8w_dwconv_config[0].primary_tile = 3;
      qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p2c__scalar_lrintf);
      qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[1].channel_tile = 2;
      qs8_qc8w_dwconv_config[1].primary_tile = 9;
      qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p2c__scalar_lrintf);
      qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[2].channel_tile = 2;
      qs8_qc8w_dwconv_config[2].primary_tile = 25;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p32c__hvx);
      qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[0].channel_tile = 32;
      qs8_qc8w_dwconv_config[0].primary_tile = 3;
      qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p32c__hvx);
      qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[1].channel_tile = 32;
      qs8_qc8w_dwconv_config[1].primary_tile = 9;
      qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p32c__hvx);
      qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[2].channel_tile = 32;
      qs8_qc8w_dwconv_config[2].primary_tile = 25;
    } else {
      qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p2c__scalar_lrintf);
      qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[0].channel_tile = 2;
      qs8_qc8w_dwconv_config[0].primary_tile = 3;
      qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p2c__scalar_lrintf);
      qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[1].channel_tile = 2;
      qs8_qc8w_dwconv_config[1].primary_tile = 9;
      qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p2c__scalar_lrintf);
      qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
      qs8_qc8w_dwconv_config[2].channel_tile = 2;
      qs8_qc8w_dwconv_config[2].primary_tile = 25;
    }
  #else
    qs8_qc8w_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_3p2c__scalar_lrintf);
    qs8_qc8w_dwconv_config[0].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
    qs8_qc8w_dwconv_config[0].channel_tile = 2;
    qs8_qc8w_dwconv_config[0].primary_tile = 3;
    qs8_qc8w_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_9p2c__scalar_lrintf);
    qs8_qc8w_dwconv_config[1].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
    qs8_qc8w_dwconv_config[1].channel_tile = 2;
    qs8_qc8w_dwconv_config[1].primary_tile = 9;
    qs8_qc8w_dwconv_config[2].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_qc8w_dwconv_minmax_fp32_ukernel_25p2c__scalar_lrintf);
    qs8_qc8w_dwconv_config[2].init.qs8_qc8w = xnn_init_qs8_qc8w_conv_minmax_fp32_scalar_params;
    qs8_qc8w_dwconv_config[2].channel_tile = 2;
    qs8_qc8w_dwconv_config[2].primary_tile = 25;
  #endif
}

static void init_qs8_dwconv_config(void) {
  clear_dwconv_config(qs8_dwconv_config, XNN_MAX_QS8_DWCONV_UKERNELS);
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_rndnu_ukernel_9p16c__neon_mla8_ld64);
      qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_rndnu_neon_params;
      qs8_dwconv_config[0].channel_tile = 16;
      qs8_dwconv_config[0].primary_tile = 9;
      qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_rndnu_ukernel_25p8c__neon_mla8_ld64);
      qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_rndnu_neon_params;
      qs8_dwconv_config[1].channel_tile = 8;
      qs8_dwconv_config[1].primary_tile = 25;
    } else {
      qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p1c__scalar_fmagic);
      qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
      qs8_dwconv_config[0].channel_tile = 1;
      qs8_dwconv_config[0].primary_tile = 9;
      qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p1c__scalar_fmagic);
      qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
      qs8_dwconv_config[1].channel_tile = 1;
      qs8_dwconv_config[1].primary_tile = 25;
    }
  #elif XNN_ARCH_ARM64
    qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_rndnu_ukernel_9p16c__neon_mla8_ld64);
    qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_rndnu_neon_params;
    qs8_dwconv_config[0].channel_tile = 16;
    qs8_dwconv_config[0].primary_tile = 9;
    qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_rndnu_ukernel_25p16c__neon_mla8_ld64);
    qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_rndnu_neon_params;
    qs8_dwconv_config[1].channel_tile = 16;
    qs8_dwconv_config[1].primary_tile = 25;
  #elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && (XNN_ENABLE_AVX512SKX || XNN_ENABLE_AVX2 || XNN_ENABLE_AVX || XNN_ENABLE_SSE41 || XNN_ENABLE_SSE2)
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p32c__avx512skx_mul32);
        qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[0].channel_tile = 32;
        qs8_dwconv_config[0].primary_tile = 9;
        qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p32c__avx512skx_mul32);
        qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[1].channel_tile = 32;
        qs8_dwconv_config[1].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p16c__avx2_mul32);
        qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[0].channel_tile = 16;
        qs8_dwconv_config[0].primary_tile = 9;
        qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p16c__avx2_mul32);
        qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[1].channel_tile = 16;
        qs8_dwconv_config[1].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p16c__avx_mul16_add16);
        qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[0].channel_tile = 16;
        qs8_dwconv_config[0].primary_tile = 9;
        qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p16c__avx_mul16_add16);
        qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[1].channel_tile = 16;
        qs8_dwconv_config[1].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p8c__sse41_mul16_add16);
        qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[0].channel_tile = 8;
        qs8_dwconv_config[0].primary_tile = 9;
        qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p8c__sse41_mul16_add16);
        qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[1].channel_tile = 8;
        qs8_dwconv_config[1].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      {
        qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p8c__sse2_mul16_add16);
        qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[0].channel_tile = 8;
        qs8_dwconv_config[0].primary_tile = 9;
        qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p8c__sse2_mul16_add16);
        qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
        qs8_dwconv_config[1].channel_tile = 8;
        qs8_dwconv_config[1].primary_tile = 25;
      }
    #else
      {
        xnn_log_warning("No supported x86 qs8 dwconv microkernel available (XNN_ENABLE_SSE2=0).");
      }
    #endif
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p16c__wasmsimd_mul16_add16);
    qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
    qs8_dwconv_config[0].channel_tile = 16;
    qs8_dwconv_config[0].primary_tile = 9;
    qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p16c__wasmsimd_mul16_add16);
    qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
    qs8_dwconv_config[1].channel_tile = 16;
    qs8_dwconv_config[1].primary_tile = 25;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p8vc__rvv);
      qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
      qs8_dwconv_config[0].channel_tile = 8 * hardware_config->vlenb / sizeof(int32_t);
      qs8_dwconv_config[0].primary_tile = 9;
      qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p8vc__rvv);
      qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
      qs8_dwconv_config[1].channel_tile = 8 * hardware_config->vlenb / sizeof(int32_t);
      qs8_dwconv_config[1].primary_tile = 25;
    } else {
      qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p2c__scalar_lrintf);
      qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
      qs8_dwconv_config[0].channel_tile = 2;
      qs8_dwconv_config[0].primary_tile = 9;
      qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p2c__scalar_lrintf);
      qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
      qs8_dwconv_config[1].channel_tile = 2;
      qs8_dwconv_config[1].primary_tile = 25;
    }
  #else
    qs8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_9p2c__scalar_lrintf);
    qs8_dwconv_config[0].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
    qs8_dwconv_config[0].channel_tile = 2;
    qs8_dwconv_config[0].primary_tile = 9;
    qs8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qs8_dwconv_minmax_fp32_ukernel_25p2c__scalar_lrintf);
    qs8_dwconv_config[1].init.qs8 = xnn_init_qs8_conv_minmax_fp32_scalar_params;
    qs8_dwconv_config[1].channel_tile = 2;
    qs8_dwconv_config[1].primary_tile = 25;
  #endif
}

static void init_qu8_dwconv_config(void) {
  clear_dwconv_config(qu8_dwconv_config, XNN_MAX_QU8_DWCONV_UKERNELS);
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_rndnu_ukernel_9p16c__neon_mul8);
      qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_rndnu_neon_params;
      qu8_dwconv_config[0].channel_tile = 16;
      qu8_dwconv_config[0].primary_tile = 9;
      qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_rndnu_ukernel_25p8c__neon_mul8);
      qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_rndnu_neon_params;
      qu8_dwconv_config[1].channel_tile = 8;
      qu8_dwconv_config[1].primary_tile = 25;
    } else {
      qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p1c__scalar_fmagic);
      qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
      qu8_dwconv_config[0].channel_tile = 1;
      qu8_dwconv_config[0].primary_tile = 9;
      qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p1c__scalar_fmagic);
      qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
      qu8_dwconv_config[1].channel_tile = 1;
      qu8_dwconv_config[1].primary_tile = 25;
    }
  #elif XNN_ARCH_ARM64
    qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_rndnu_ukernel_9p16c__neon_mul8);
    qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_rndnu_neon_params;
    qu8_dwconv_config[0].channel_tile = 16;
    qu8_dwconv_config[0].primary_tile = 9;
    qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_rndnu_ukernel_25p8c__neon_mul8);
    qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_rndnu_neon_params;
    qu8_dwconv_config[1].channel_tile = 8;
    qu8_dwconv_config[1].primary_tile = 25;
  #elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && (XNN_ENABLE_AVX512SKX || XNN_ENABLE_AVX2 || XNN_ENABLE_AVX || XNN_ENABLE_SSE41 || XNN_ENABLE_SSE2)
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p32c__avx512skx_mul32);
        qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[0].channel_tile = 32;
        qu8_dwconv_config[0].primary_tile = 9;
        qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p32c__avx512skx_mul32);
        qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[1].channel_tile = 32;
        qu8_dwconv_config[1].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p16c__avx2_mul32);
        qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[0].channel_tile = 16;
        qu8_dwconv_config[0].primary_tile = 9;
        qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p16c__avx2_mul32);
        qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[1].channel_tile = 16;
        qu8_dwconv_config[1].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p16c__avx_mul16);
        qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[0].channel_tile = 16;
        qu8_dwconv_config[0].primary_tile = 9;
        qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p16c__avx_mul16);
        qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[1].channel_tile = 16;
        qu8_dwconv_config[1].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p8c__sse41_mul16);
        qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[0].channel_tile = 8;
        qu8_dwconv_config[0].primary_tile = 9;
        qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p8c__sse41_mul16);
        qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[1].channel_tile = 8;
        qu8_dwconv_config[1].primary_tile = 25;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      {
        qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p8c__sse2_mul16);
        qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[0].channel_tile = 8;
        qu8_dwconv_config[0].primary_tile = 9;
        qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p8c__sse2_mul16);
        qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
        qu8_dwconv_config[1].channel_tile = 8;
        qu8_dwconv_config[1].primary_tile = 25;
      }
    #else
      {
        xnn_log_warning("No supported x86 qu8 dwconv microkernel available (XNN_ENABLE_SSE2=0).");
      }
    #endif
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p8c__wasmsimd_mul16);
    qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
    qu8_dwconv_config[0].channel_tile = 8;
    qu8_dwconv_config[0].primary_tile = 9;
    qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p8c__wasmsimd_mul16);
    qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
    qu8_dwconv_config[1].channel_tile = 8;
    qu8_dwconv_config[1].primary_tile = 25;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p8vc__rvv);
      qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
      qu8_dwconv_config[0].channel_tile = 8 * hardware_config->vlenb / sizeof(int32_t);
      qu8_dwconv_config[0].primary_tile = 9;
      qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p8vc__rvv);
      qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
      qu8_dwconv_config[1].channel_tile = 8 * hardware_config->vlenb / sizeof(int32_t);
      qu8_dwconv_config[1].primary_tile = 25;
    } else {
      qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p2c__scalar_lrintf);
      qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
      qu8_dwconv_config[0].channel_tile = 2;
      qu8_dwconv_config[0].primary_tile = 9;
      qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p2c__scalar_lrintf);
      qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
      qu8_dwconv_config[1].channel_tile = 2;
      qu8_dwconv_config[1].primary_tile = 25;
    }
  #else
    qu8_dwconv_config[0].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_9p2c__scalar_lrintf);
    qu8_dwconv_config[0].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
    qu8_dwconv_config[0].channel_tile = 2;
    qu8_dwconv_config[0].primary_tile = 9;
    qu8_dwconv_config[1].minmax = XNN_INIT_DWCONV_UKERNEL(xnn_qu8_dwconv_minmax_fp32_ukernel_25p2c__scalar_lrintf);
    qu8_dwconv_config[1].init.qu8 = xnn_init_qu8_conv_minmax_fp32_scalar_params;
    qu8_dwconv_config[1].channel_tile = 2;
    qu8_dwconv_config[1].primary_tile = 25;
  #endif
}

static void init_kai_f32_dwconv_config(void) {
  const struct xnn_kai_dwconv_config empty = {0};
  kai_f32_dwconv_config = empty;
#if XNN_ARCH_ARM64 && ((XNN_ENABLE_KLEIDIAI && XNN_ENABLE_ARM_SME2) || \
                       (XNN_ENABLE_ARM_SME_ACLE &&                     \
                        (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2)))
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
#if XNN_ENABLE_KLEIDIAI && XNN_ENABLE_ARM_SME2
  if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
    kai_f32_dwconv_config.ukernel =
        xnn_kai_f32_dwconv_minmax_ukernel_9pvc__neonsme2;
    kai_f32_dwconv_config.init = xnn_init_f32_minmax_scalar_params;
    kai_f32_dwconv_config.channel_tile =
        xnn_f32_dwconv_minmax_ukernel_9pvc__neonsme2_get_channel_tile();
    kai_f32_dwconv_config.primary_tile = 9;
    kai_f32_dwconv_config.output_height_tile =
        xnn_f32_dwconv_minmax_ukernel_9pvc__neonsme2_get_output_height_tile();
    xnn_log_info("Using dwconv microkernel '%s'.",
                 "xnn_kai_f32_dwconv_minmax_ukernel_9pvc__neonsme2");
    return;
  }
#endif  // XNN_ENABLE_KLEIDIAI && XNN_ENABLE_ARM_SME2
#if XNN_ENABLE_ARM_SME_ACLE && XNN_ENABLE_ARM_SME2
  if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
    kai_f32_dwconv_config.ukernel = xnn_f32_dwconv_minmax_ukernel_9p4xvc__sme2;
    kai_f32_dwconv_config.init = xnn_init_f32_minmax_scalar_params;
    kai_f32_dwconv_config.channel_tile =
        xnn_f32_dwconv_minmax_ukernel_9p4xvc__sme2_get_channel_tile();
    kai_f32_dwconv_config.primary_tile = 9;
    kai_f32_dwconv_config.output_height_tile =
        xnn_f32_dwconv_minmax_ukernel_9p4xvc__sme2_get_output_height_tile();
    xnn_log_info("Using dwconv microkernel '%s'.",
                 "xnn_f32_dwconv_minmax_ukernel_9p4xvc__sme2");
    return;
  }
#endif  // XNN_ENABLE_ARM_SME_ACLE && XNN_ENABLE_ARM_SME2
#if XNN_ENABLE_ARM_SME_ACLE && XNN_ENABLE_ARM_SME
  if (hardware_config->arch_flags & xnn_arch_arm_sme) {
    kai_f32_dwconv_config.ukernel = xnn_f32_dwconv_minmax_ukernel_9p4xvc__sme;
    kai_f32_dwconv_config.init = xnn_init_f32_minmax_scalar_params;
    kai_f32_dwconv_config.channel_tile =
        xnn_f32_dwconv_minmax_ukernel_9p4xvc__sme_get_channel_tile();
    kai_f32_dwconv_config.primary_tile = 9;
    kai_f32_dwconv_config.output_height_tile =
        xnn_f32_dwconv_minmax_ukernel_9p4xvc__sme_get_output_height_tile();
    xnn_log_info("Using dwconv microkernel '%s'.",
                 "xnn_f32_dwconv_minmax_ukernel_9p4xvc__sme");
    return;
  }
#endif  // XNN_ENABLE_ARM_SME_ACLE && XNN_ENABLE_ARM_SME
#endif  // XNN_ARCH_ARM64 && ((XNN_ENABLE_KLEIDIAI && XNN_ENABLE_ARM_SME2) ||
        // (XNN_ENABLE_ARM_SME_ACLE && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2)))
}

const struct xnn_dwconv_config* xnn_init_f16_dwconv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  #if !XNN_ARCH_WASMRELAXEDSIMD
  if (!xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  #endif  // !XNN_ARCH_WASMRELAXEDSIMD
  XNN_INIT_ONCE(f16_dwconv);
  return f16_dwconv_config[0].minmax != NULL ? f16_dwconv_config : NULL;
}

const struct xnn_dwconv_config* xnn_init_f32_dwconv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_dwconv);
  return f32_dwconv_config[0].minmax != NULL ? f32_dwconv_config : NULL;
}

const struct xnn_kai_dwconv_config* xnn_init_kai_f32_dwconv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(kai_f32_dwconv);
  return kai_f32_dwconv_config.init != NULL ? &kai_f32_dwconv_config : NULL;
}

const struct xnn_dwconv_config* xnn_init_bf16_f32_dwconv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_f32_dwconv);
  return bf16_f32_dwconv_config[0].minmax != NULL ? bf16_f32_dwconv_config
                                                  : NULL;
}

const struct xnn_dwconv_config* xnn_init_qs8_qc8w_dwconv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_qc8w_dwconv);
  return qs8_qc8w_dwconv_config[0].minmax != NULL ? qs8_qc8w_dwconv_config : NULL;
}

const struct xnn_dwconv_config* xnn_init_qs8_dwconv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_dwconv);
  return qs8_dwconv_config[0].minmax != NULL ? qs8_dwconv_config : NULL;
}

const struct xnn_dwconv_config* xnn_init_qu8_dwconv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qu8_dwconv);
  return qu8_dwconv_config[0].minmax != NULL ? qu8_dwconv_config : NULL;
}
