// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/init-once.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/vbinary.h"

static struct xnn_binary_elementwise_config bf16_vadd_config = {0};
static struct xnn_binary_elementwise_config bf16_vdiv_config = {0};
static struct xnn_binary_elementwise_config bf16_vmax_config = {0};
static struct xnn_binary_elementwise_config bf16_vmin_config = {0};
static struct xnn_binary_elementwise_config bf16_vmul_config = {0};
static struct xnn_binary_elementwise_config bf16_vprelu_config = {0};
static struct xnn_binary_elementwise_config bf16_vsub_config = {0};
static struct xnn_binary_elementwise_config bf16_vsqrdiff_config = {0};

static struct xnn_binary_elementwise_config f16_vadd_config = {0};
static struct xnn_binary_elementwise_config f16_vdiv_config = {0};
static struct xnn_binary_elementwise_config f16_vmax_config = {0};
static struct xnn_binary_elementwise_config f16_vmin_config = {0};
static struct xnn_binary_elementwise_config f16_vmul_config = {0};
static struct xnn_binary_elementwise_config f16_vprelu_config = {0};
static struct xnn_binary_elementwise_config f16_vsub_config = {0};
static struct xnn_binary_elementwise_config f16_vsqrdiff_config = {0};

static struct xnn_binary_elementwise_config f32_vadd_config = {0};
static struct xnn_binary_elementwise_config f32_vcopysign_config = {0};
static struct xnn_binary_elementwise_config f32_vdiv_config = {0};
static struct xnn_binary_elementwise_config f32_vmax_config = {0};
static struct xnn_binary_elementwise_config f32_vmin_config = {0};
static struct xnn_binary_elementwise_config f32_vmul_config = {0};
static struct xnn_binary_elementwise_config f32_vprelu_config = {0};
static struct xnn_binary_elementwise_config f32_vsub_config = {0};
static struct xnn_binary_elementwise_config f32_vsqrdiff_config = {0};

static struct xnn_binary_elementwise_config qs8_vadd_config = {0};
static struct xnn_binary_elementwise_config qs8_vmul_config = {0};
static struct xnn_binary_elementwise_config qs8_vprelu_config = {0};

static struct xnn_binary_elementwise_config qu8_vadd_config = {0};
static struct xnn_binary_elementwise_config qu8_vmul_config = {0};
static struct xnn_binary_elementwise_config qu8_vprelu_config = {0};

XNN_INIT_ONCE_GUARD(bf16_vadd);
XNN_INIT_ONCE_GUARD(bf16_vdiv);
XNN_INIT_ONCE_GUARD(bf16_vmax);
XNN_INIT_ONCE_GUARD(bf16_vmin);
XNN_INIT_ONCE_GUARD(bf16_vmul);
XNN_INIT_ONCE_GUARD(bf16_vprelu);
XNN_INIT_ONCE_GUARD(bf16_vsub);
XNN_INIT_ONCE_GUARD(bf16_vsqrdiff);
XNN_INIT_ONCE_GUARD(f16_vadd);
XNN_INIT_ONCE_GUARD(f16_vdiv);
XNN_INIT_ONCE_GUARD(f16_vmax);
XNN_INIT_ONCE_GUARD(f16_vmin);
XNN_INIT_ONCE_GUARD(f16_vmul);
XNN_INIT_ONCE_GUARD(f16_vprelu);
XNN_INIT_ONCE_GUARD(f16_vsub);
XNN_INIT_ONCE_GUARD(f16_vsqrdiff);
XNN_INIT_ONCE_GUARD(f32_vadd);
XNN_INIT_ONCE_GUARD(f32_vcopysign);
XNN_INIT_ONCE_GUARD(f32_vdiv);
XNN_INIT_ONCE_GUARD(f32_vmax);
XNN_INIT_ONCE_GUARD(f32_vmin);
XNN_INIT_ONCE_GUARD(f32_vmul);
XNN_INIT_ONCE_GUARD(f32_vprelu);
XNN_INIT_ONCE_GUARD(f32_vsub);
XNN_INIT_ONCE_GUARD(f32_vsqrdiff);
XNN_INIT_ONCE_GUARD(qs8_vadd);
XNN_INIT_ONCE_GUARD(qs8_vmul);
XNN_INIT_ONCE_GUARD(qs8_vprelu);
XNN_INIT_ONCE_GUARD(qu8_vadd);
XNN_INIT_ONCE_GUARD(qu8_vmul);
XNN_INIT_ONCE_GUARD(qu8_vprelu);

// Macros to log the microkernel names if and when they are registered.
#define XNN_INIT_BINARY_UKERNEL(ukernel) \
  ukernel;                               \
  xnn_log_info("Using binary microkernel '%s'.", #ukernel);

static void init_bf16_vadd_config(void) {
  bf16_vadd_config.op_ukernel = NULL;
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ARCH_ARM64
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vadd_ukernel__neonbf16_u16);
        bf16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vaddc_ukernel__neonbf16_u16);
        bf16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vaddc_ukernel__neonbf16_u16);
        bf16_vadd_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vadd_ukernel__neon_u16);
      bf16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vaddc_ukernel__neon_u16);
      bf16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vaddc_ukernel__neon_u16);
      bf16_vadd_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        bf16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vadd_ukernel__avx512bf16_u32);
        bf16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vaddc_ukernel__avx512bf16_u32);
        bf16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vaddc_ukernel__avx512bf16_u32);
        bf16_vadd_config.element_tile = 32;
      } else
    #endif
    {
      #if XNN_ENABLE_AVX512SKX
        if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
          bf16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vadd_ukernel__avx512skx_u32);
          bf16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vaddc_ukernel__avx512skx_u32);
          bf16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vaddc_ukernel__avx512skx_u32);
          bf16_vadd_config.element_tile = 32;
        }
      #endif
    }
  #endif
}

static void init_bf16_vdiv_config(void) {
  bf16_vdiv_config.op_ukernel = NULL;
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ARCH_ARM64
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vdiv_ukernel__neonbf16_u16);
        bf16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vdivc_ukernel__neonbf16_u16);
        bf16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrdivc_ukernel__neonbf16_u16);
        bf16_vdiv_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vdiv_ukernel__aarch64_neon_u16);
      bf16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vdivc_ukernel__aarch64_neon_u16);
      bf16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrdivc_ukernel__aarch64_neon_u16);
      bf16_vdiv_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        bf16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vdiv_ukernel__avx512bf16_u32);
        bf16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vdivc_ukernel__avx512bf16_u32);
        bf16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrdivc_ukernel__avx512bf16_u32);
        bf16_vdiv_config.element_tile = 32;
      } else
    #endif
    {
      #if XNN_ENABLE_AVX512SKX
        if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
          bf16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vdiv_ukernel__avx512skx_u32);
          bf16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vdivc_ukernel__avx512skx_u32);
          bf16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrdivc_ukernel__avx512skx_u32);
          bf16_vdiv_config.element_tile = 32;
        }
      #endif
    }
  #endif
}

static void init_bf16_vmax_config(void) {
  bf16_vmax_config.op_ukernel = NULL;
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ARCH_ARM64
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmax_ukernel__neonbf16_u16);
        bf16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmaxc_ukernel__neonbf16_u16);
        bf16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmaxc_ukernel__neonbf16_u16);
        bf16_vmax_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmax_ukernel__neon_u16);
      bf16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmaxc_ukernel__neon_u16);
      bf16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmaxc_ukernel__neon_u16);
      bf16_vmax_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        bf16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmax_ukernel__avx512bf16_u32);
        bf16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmaxc_ukernel__avx512bf16_u32);
        bf16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmaxc_ukernel__avx512bf16_u32);
        bf16_vmax_config.element_tile = 32;
      } else
    #endif
    {
      #if XNN_ENABLE_AVX512SKX
        if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
          bf16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmax_ukernel__avx512skx_u32);
          bf16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmaxc_ukernel__avx512skx_u32);
          bf16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmaxc_ukernel__avx512skx_u32);
          bf16_vmax_config.element_tile = 32;
        }
      #endif
    }
  #endif
}

static void init_bf16_vmin_config(void) {
  bf16_vmin_config.op_ukernel = NULL;
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ARCH_ARM64
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmin_ukernel__neonbf16_u16);
        bf16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vminc_ukernel__neonbf16_u16);
        bf16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vminc_ukernel__neonbf16_u16);
        bf16_vmin_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmin_ukernel__neon_u16);
      bf16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vminc_ukernel__neon_u16);
      bf16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vminc_ukernel__neon_u16);
      bf16_vmin_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        bf16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmin_ukernel__avx512bf16_u32);
        bf16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vminc_ukernel__avx512bf16_u32);
        bf16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vminc_ukernel__avx512bf16_u32);
        bf16_vmin_config.element_tile = 32;
      } else
    #endif
    {
      #if XNN_ENABLE_AVX512SKX
        if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
          bf16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmin_ukernel__avx512skx_u32);
          bf16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vminc_ukernel__avx512skx_u32);
          bf16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vminc_ukernel__avx512skx_u32);
          bf16_vmin_config.element_tile = 32;
        }
      #endif
    }
  #endif
}

static void init_bf16_vmul_config(void) {
  bf16_vmul_config.op_ukernel = NULL;
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ARCH_ARM64
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmul_ukernel__neonbf16_u16);
        bf16_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmulc_ukernel__neonbf16_u16);
        bf16_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmulc_ukernel__neonbf16_u16);
        bf16_vmul_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmul_ukernel__neon_u16);
      bf16_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmulc_ukernel__neon_u16);
      bf16_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmulc_ukernel__neon_u16);
      bf16_vmul_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        bf16_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmul_ukernel__avx512bf16_u32);
        bf16_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmulc_ukernel__avx512bf16_u32);
        bf16_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmulc_ukernel__avx512bf16_u32);
        bf16_vmul_config.element_tile = 32;
      } else
    #endif
    {
      #if XNN_ENABLE_AVX512SKX
        if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
          bf16_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmul_ukernel__avx512skx_u32);
          bf16_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmulc_ukernel__avx512skx_u32);
          bf16_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vmulc_ukernel__avx512skx_u32);
          bf16_vmul_config.element_tile = 32;
        }
      #endif
    }
  #endif
}

static void init_bf16_vprelu_config(void) {
  bf16_vprelu_config.op_ukernel = NULL;
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ARCH_ARM64
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vprelu_ukernel__neonbf16_u16);
        bf16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vpreluc_ukernel__neonbf16_u16);
        bf16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrpreluc_ukernel__neonbf16_u16);
        bf16_vprelu_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vprelu_ukernel__neon_u16);
      bf16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vpreluc_ukernel__neon_u16);
      bf16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrpreluc_ukernel__neon_u16);
      bf16_vprelu_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        bf16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vprelu_ukernel__avx512bf16_u32);
        bf16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vpreluc_ukernel__avx512bf16_u32);
        bf16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrpreluc_ukernel__avx512bf16_u32);
        bf16_vprelu_config.element_tile = 32;
      } else
    #endif
    {
      #if XNN_ENABLE_AVX512SKX
        if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
          bf16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vprelu_ukernel__avx512skx_u32);
          bf16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vpreluc_ukernel__avx512skx_u32);
          bf16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrpreluc_ukernel__avx512skx_u32);
          bf16_vprelu_config.element_tile = 32;
        }
      #endif
    }
  #endif
}

static void init_bf16_vsub_config(void) {
  bf16_vsub_config.op_ukernel = NULL;
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ARCH_ARM64
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsub_ukernel__neonbf16_u16);
        bf16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsubc_ukernel__neonbf16_u16);
        bf16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrsubc_ukernel__neonbf16_u16);
        bf16_vsub_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsub_ukernel__neon_u16);
      bf16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsubc_ukernel__neon_u16);
      bf16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrsubc_ukernel__neon_u16);
      bf16_vsub_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        bf16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsub_ukernel__avx512bf16_u32);
        bf16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsubc_ukernel__avx512bf16_u32);
        bf16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrsubc_ukernel__avx512bf16_u32);
        bf16_vsub_config.element_tile = 32;
      } else
    #endif
    {
      #if XNN_ENABLE_AVX512SKX
        if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
          bf16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsub_ukernel__avx512skx_u32);
          bf16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsubc_ukernel__avx512skx_u32);
          bf16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vrsubc_ukernel__avx512skx_u32);
          bf16_vsub_config.element_tile = 32;
        }
      #endif
    }
  #endif
}

static void init_bf16_vsqrdiff_config(void) {
  bf16_vsqrdiff_config.op_ukernel = NULL;
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ARCH_ARM64
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        bf16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiff_ukernel__neonbf16_u16);
        bf16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiffc_ukernel__neonbf16_u16);
        bf16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiffc_ukernel__neonbf16_u16);
        bf16_vsqrdiff_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiff_ukernel__neon_u16);
      bf16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiffc_ukernel__neon_u16);
      bf16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiffc_ukernel__neon_u16);
      bf16_vsqrdiff_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        bf16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiff_ukernel__avx512bf16_u32);
        bf16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiffc_ukernel__avx512bf16_u32);
        bf16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiffc_ukernel__avx512bf16_u32);
        bf16_vsqrdiff_config.element_tile = 32;
      } else
    #endif
    {
      #if XNN_ENABLE_AVX512SKX
        if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
          bf16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiff_ukernel__avx512skx_u32);
          bf16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiffc_ukernel__avx512skx_u32);
          bf16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_bf16_vsqrdiffc_ukernel__avx512skx_u32);
          bf16_vsqrdiff_config.element_tile = 32;
        }
      #endif
    }
  #endif
}

static void init_f16_vadd_config(void) {
  f16_vadd_config.op_ukernel = NULL;
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vadd_ukernel__neonfp16arith_u16);
      f16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__neonfp16arith_u16);
      f16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__neonfp16arith_u16);
      f16_vadd_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vadd_ukernel__neonfp16arith_u16);
      f16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__neonfp16arith_u16);
      f16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__neonfp16arith_u16);
      f16_vadd_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512FP16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
        f16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vadd_ukernel__avx512fp16_u64);
        f16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__avx512fp16_u64);
        f16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__avx512fp16_u64);
        f16_vadd_config.element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vadd_ukernel__f16c_u16);
        f16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__f16c_u16);
        f16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__f16c_u16);
        f16_vadd_config.element_tile = 16;
      } else
    #endif
    ;  // no f16 support
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) &&
        hardware_config->vlenb >= sizeof(xnn_float16)) {
      f16_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vadd_ukernel__rvvfp16arith_u8v);
      f16_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__rvvfp16arith_u8v);
      f16_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__rvvfp16arith_u8v);
      f16_vadd_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
#elif XNN_ARCH_WASMRELAXEDSIMDFP16
  f16_vadd_config.op_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_vadd_ukernel__wasmrelaxedsimdfp16_u8);
  f16_vadd_config.opc_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__wasmrelaxedsimdfp16_u8);
  f16_vadd_config.ropc_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__wasmrelaxedsimdfp16_u8);
  f16_vadd_config.element_tile = 8;
#elif XNN_ARCH_WASMRELAXEDSIMD
  f16_vadd_config.op_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vadd_ukernel__wasmrelaxedsimd_u8);
  f16_vadd_config.opc_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vaddc_ukernel__wasmrelaxedsimd_u8);
  f16_vadd_config.ropc_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vaddc_ukernel__wasmrelaxedsimd_u8);
  f16_vadd_config.element_tile = 8;
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f16_vadd_config.op_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vadd_ukernel__hvx_u128);
    f16_vadd_config.opc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vaddc_ukernel__hvx_u128);
    f16_vadd_config.ropc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vaddc_ukernel__hvx_u128);
    f16_vadd_config.element_tile = 128;
  }
#endif
    if (f16_vadd_config.op_ukernel == NULL) {
      f16_vadd_config.op_ukernel =
          XNN_INIT_BINARY_UKERNEL(xnn_f16_vadd_ukernel__scalar_u1);
      f16_vadd_config.opc_ukernel =
          XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__scalar_u1);
      f16_vadd_config.ropc_ukernel =
          XNN_INIT_BINARY_UKERNEL(xnn_f16_vaddc_ukernel__scalar_u1);
      f16_vadd_config.element_tile = 1;
    }
}

static void init_f16_vdiv_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdiv_ukernel__fp16arith_u2);
      f16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdivc_ukernel__fp16arith_u2);
      f16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrdivc_ukernel__fp16arith_u2);
      f16_vdiv_config.element_tile = 2;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdiv_ukernel__aarch64_neonfp16arith_u8);
      f16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdivc_ukernel__aarch64_neonfp16arith_u8);
      f16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrdivc_ukernel__aarch64_neonfp16arith_u8);
      f16_vdiv_config.element_tile = 8;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512FP16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
        f16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdiv_ukernel__avx512fp16_u64);
        f16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdivc_ukernel__avx512fp16_u64);
        f16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrdivc_ukernel__avx512fp16_u64);
        f16_vdiv_config.element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdiv_ukernel__f16c_u8);
        f16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdivc_ukernel__f16c_u8);
        f16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrdivc_ukernel__f16c_u8);
        f16_vdiv_config.element_tile = 8;
      } else
    #endif
    ;  // no f16 support
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) &&
        hardware_config->vlenb >= sizeof(xnn_float16)) {
      f16_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdiv_ukernel__rvvfp16arith_u8v);
      f16_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vdivc_ukernel__rvvfp16arith_u8v);
      f16_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrdivc_ukernel__rvvfp16arith_u8v);
      f16_vdiv_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_vmax_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmax_ukernel__neonfp16arith_u16);
      f16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__neonfp16arith_u16);
      f16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__neonfp16arith_u16);
      f16_vmax_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmax_ukernel__neonfp16arith_u16);
      f16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__neonfp16arith_u16);
      f16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__neonfp16arith_u16);
      f16_vmax_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512FP16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
        f16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmax_ukernel__avx512fp16_u64);
        f16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__avx512fp16_u64);
        f16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__avx512fp16_u64);
        f16_vmax_config.element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmax_ukernel__f16c_u16);
        f16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__f16c_u16);
        f16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__f16c_u16);
        f16_vmax_config.element_tile = 16;
      } else
    #endif
    ;  // no f16 support
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) &&
        hardware_config->vlenb >= sizeof(xnn_float16)) {
      f16_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmax_ukernel__rvvfp16arith_u8v);
      f16_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__rvvfp16arith_u8v);
      f16_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmaxc_ukernel__rvvfp16arith_u8v);
      f16_vmax_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_vmin_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmin_ukernel__neonfp16arith_u16);
      f16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__neonfp16arith_u16);
      f16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__neonfp16arith_u16);
      f16_vmin_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmin_ukernel__neonfp16arith_u16);
      f16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__neonfp16arith_u16);
      f16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__neonfp16arith_u16);
      f16_vmin_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512FP16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
        f16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmin_ukernel__avx512fp16_u64);
        f16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__avx512fp16_u64);
        f16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__avx512fp16_u64);
        f16_vmin_config.element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmin_ukernel__f16c_u16);
        f16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__f16c_u16);
        f16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__f16c_u16);
        f16_vmin_config.element_tile = 16;
      } else
    #endif
    ;  // no f16 support
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) &&
        hardware_config->vlenb >= sizeof(xnn_float16)) {
      f16_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vmin_ukernel__rvvfp16arith_u8v);
      f16_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__rvvfp16arith_u8v);
      f16_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vminc_ukernel__rvvfp16arith_u8v);
      f16_vmin_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_vmul_config(void) {
  f16_vmul_config.op_ukernel = NULL;
#if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;  // May be unused.
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    f16_vmul_config.op_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmul_ukernel__neonfp16arith_u16);
    f16_vmul_config.opc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__neonfp16arith_u16);
    f16_vmul_config.ropc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__neonfp16arith_u16);
    f16_vmul_config.element_tile = 16;
  }
#elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;  // May be unused.
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    f16_vmul_config.op_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmul_ukernel__neonfp16arith_u16);
    f16_vmul_config.opc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__neonfp16arith_u16);
    f16_vmul_config.ropc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__neonfp16arith_u16);
    f16_vmul_config.element_tile = 16;
  }
#elif XNN_ARCH_X86 || XNN_ARCH_X86_64
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;  // May be unused.
#if XNN_ENABLE_AVX512FP16
  if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
    f16_vmul_config.op_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmul_ukernel__avx512fp16_u64);
    f16_vmul_config.opc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__avx512fp16_u64);
    f16_vmul_config.ropc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__avx512fp16_u64);
    f16_vmul_config.element_tile = 64;
  } else
#endif
#if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
    f16_vmul_config.op_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmul_ukernel__f16c_u16);
    f16_vmul_config.opc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__f16c_u16);
    f16_vmul_config.ropc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__f16c_u16);
    f16_vmul_config.element_tile = 16;
  } else
#endif
    ;  // no f16 support
#elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config != NULL &&
      (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) &&
      hardware_config->vlenb >= sizeof(xnn_float16)) {
    f16_vmul_config.op_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmul_ukernel__rvvfp16arith_u8v);
    f16_vmul_config.opc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__rvvfp16arith_u8v);
    f16_vmul_config.ropc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__rvvfp16arith_u8v);
    f16_vmul_config.element_tile =
        8 * hardware_config->vlenb / sizeof(xnn_float16);
  }
#elif XNN_ARCH_WASMRELAXEDSIMDFP16
  f16_vmul_config.op_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_vmul_ukernel__wasmrelaxedsimdfp16_u8);
  f16_vmul_config.opc_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__wasmrelaxedsimdfp16_u8);
  f16_vmul_config.ropc_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__wasmrelaxedsimdfp16_u8);
  f16_vmul_config.element_tile = 8;
#elif XNN_ARCH_WASMRELAXEDSIMD
  f16_vmul_config.op_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vmul_ukernel__wasmrelaxedsimd_u8);
  f16_vmul_config.opc_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vmulc_ukernel__wasmrelaxedsimd_u8);
  f16_vmul_config.ropc_ukernel =
      XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vmulc_ukernel__wasmrelaxedsimd_u8);
  f16_vmul_config.element_tile = 8;
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f16_vmul_config.op_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vmul_ukernel__hvx_u128);
    f16_vmul_config.opc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vmulc_ukernel__hvx_u128);
    f16_vmul_config.ropc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_f32acc_vmulc_ukernel__hvx_u128);
    f16_vmul_config.element_tile = 128;
  }
#endif
  if (f16_vmul_config.op_ukernel == NULL) {
    f16_vmul_config.op_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmul_ukernel__scalar_u1);
    f16_vmul_config.opc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__scalar_u1);
    f16_vmul_config.ropc_ukernel =
        XNN_INIT_BINARY_UKERNEL(xnn_f16_vmulc_ukernel__scalar_u1);
    f16_vmul_config.element_tile = 1;
  }
}

static void init_f16_vprelu_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vprelu_ukernel__neonfp16arith_u16);
      f16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vpreluc_ukernel__neonfp16arith_u16);
      f16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrpreluc_ukernel__neonfp16arith_u16);
      f16_vprelu_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vprelu_ukernel__neonfp16arith_u16);
      f16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vpreluc_ukernel__neonfp16arith_u16);
      f16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrpreluc_ukernel__neonfp16arith_u16);
      f16_vprelu_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512FP16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
        f16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vprelu_ukernel__avx512fp16_u64);
        f16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vpreluc_ukernel__avx512fp16_u64);
        f16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrpreluc_ukernel__avx512fp16_u64);
        f16_vprelu_config.element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vprelu_ukernel__f16c_u16);
        f16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vpreluc_ukernel__f16c_u16);
        f16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrpreluc_ukernel__f16c_u16);
        f16_vprelu_config.element_tile = 16;
      } else
    #endif
    ;  // no f16 support
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) &&
        hardware_config->vlenb >= sizeof(xnn_float16)) {
      f16_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vprelu_ukernel__rvvfp16arith_u8v);
      f16_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vpreluc_ukernel__rvvfp16arith_u8v);
      f16_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrpreluc_ukernel__rvvfp16arith_u8v);
      f16_vprelu_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_vsub_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsub_ukernel__neonfp16arith_u16);
      f16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsubc_ukernel__neonfp16arith_u16);
      f16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrsubc_ukernel__neonfp16arith_u16);
      f16_vsub_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsub_ukernel__neonfp16arith_u16);
      f16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsubc_ukernel__neonfp16arith_u16);
      f16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrsubc_ukernel__neonfp16arith_u16);
      f16_vsub_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512FP16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
        f16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsub_ukernel__avx512fp16_u64);
        f16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsubc_ukernel__avx512fp16_u64);
        f16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrsubc_ukernel__avx512fp16_u64);
        f16_vsub_config.element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsub_ukernel__f16c_u16);
        f16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsubc_ukernel__f16c_u16);
        f16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrsubc_ukernel__f16c_u16);
        f16_vsub_config.element_tile = 16;
      } else
    #endif
    ;  // no f16 support
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) &&
        hardware_config->vlenb >= sizeof(xnn_float16)) {
      f16_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsub_ukernel__rvvfp16arith_u8v);
      f16_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsubc_ukernel__rvvfp16arith_u8v);
      f16_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vrsubc_ukernel__rvvfp16arith_u8v);
      f16_vsub_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_vsqrdiff_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiff_ukernel__neonfp16arith_u16);
      f16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__neonfp16arith_u16);
      f16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__neonfp16arith_u16);
      f16_vsqrdiff_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiff_ukernel__neonfp16arith_u16);
      f16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__neonfp16arith_u16);
      f16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__neonfp16arith_u16);
      f16_vsqrdiff_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512FP16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
        f16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiff_ukernel__avx512fp16_u64);
        f16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__avx512fp16_u64);
        f16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__avx512fp16_u64);
        f16_vsqrdiff_config.element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiff_ukernel__f16c_u16);
        f16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__f16c_u16);
        f16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__f16c_u16);
        f16_vsqrdiff_config.element_tile = 16;
      } else
    #endif
    ;  // no f16 support
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) &&
        hardware_config->vlenb >= sizeof(xnn_float16)) {
      f16_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiff_ukernel__rvvfp16arith_u8v);
      f16_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__rvvfp16arith_u8v);
      f16_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f16_vsqrdiffc_ukernel__rvvfp16arith_u8v);
      f16_vsqrdiff_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f32_vadd_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__neon_u8);
      f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__neon_u8);
      f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__neon_u8);
      f32_vadd_config.element_tile = 8;
    } else {
      f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__scalar_u8);
      f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__scalar_u8);
      f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__scalar_u8);
      f32_vadd_config.element_tile = 8;
    }
  #elif XNN_ARCH_ARM64
    f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__neon_u8);
    f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__neon_u8);
    f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__neon_u8);
    f32_vadd_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__avx512f_u32);
        f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__avx512f_u32);
        f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__avx512f_u32);
        f32_vadd_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__avx_u16);
        f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__avx_u16);
        f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__avx_u16);
        f32_vadd_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE
      if (hardware_config->arch_flags & xnn_arch_x86_sse) {
        f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__sse_u8);
        f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__sse_u8);
        f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__sse_u8);
        f32_vadd_config.element_tile = 8;
      } else
    #endif
    {
      f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__scalar_u8);
      f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__scalar_u8);
      f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__scalar_u8);
      f32_vadd_config.element_tile = 8;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__wasmsimd_u16);
    f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__wasmsimd_u16);
    f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__wasmsimd_u16);
    f32_vadd_config.element_tile = 16;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__rvv_u8v);
      f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__rvv_u8v);
      f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__rvv_u8v);
      f32_vadd_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__scalar_u8);
      f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__scalar_u8);
      f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__scalar_u8);
      f32_vadd_config.element_tile = 8;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__hvx_u128);
      f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__hvx_u128);
      f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__hvx_u128);
      f32_vadd_config.element_tile = 128;
    }
  #else
    f32_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vadd_ukernel__scalar_u8);
    f32_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__scalar_u8);
    f32_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vaddc_ukernel__scalar_u8);
    f32_vadd_config.element_tile = 8;
  #endif
}

static void init_f32_vcopysign_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__neon_u8);
      f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__neon_u8);
      f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__neon_u8);
      f32_vcopysign_config.element_tile = 8;
    } else {
      f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__scalar_u2);
      f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__scalar_u2);
      f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__scalar_u2);
      f32_vcopysign_config.element_tile = 8;
    }
  #elif XNN_ARCH_ARM64
    f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__neon_u8);
    f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__neon_u8);
    f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__neon_u8);
    f32_vcopysign_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__avx512f_u32);
        f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__avx512f_u32);
        f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__avx512f_u32);
        f32_vcopysign_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__avx_u16);
        f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__avx_u16);
        f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__avx_u16);
        f32_vcopysign_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__sse2_u8);
        f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__sse2_u8);
        f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__sse2_u8);
        f32_vcopysign_config.element_tile = 8;
      } else
    #endif
    {
      f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__scalar_u2);
      f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__scalar_u2);
      f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__scalar_u2);
      f32_vcopysign_config.element_tile = 2;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__wasmsimd_u16);
    f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__wasmsimd_u16);
    f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__wasmsimd_u16);
    f32_vcopysign_config.element_tile = 16;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__hvx_u128);
      f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__hvx_u128);
      f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__hvx_u128);
      f32_vcopysign_config.element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__rvv_u8v);
      f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__rvv_u8v);
      f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__rvv_u8v);
      f32_vcopysign_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__scalar_u2);
      f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__scalar_u2);
      f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__scalar_u2);
      f32_vcopysign_config.element_tile = 8;
    }
  #else
    f32_vcopysign_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysign_ukernel__scalar_u2);
    f32_vcopysign_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vcopysignc_ukernel__scalar_u2);
    f32_vcopysign_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrcopysignc_ukernel__scalar_u2);
    f32_vcopysign_config.element_tile = 2;
  #endif
}

static void init_f32_vdiv_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__scalar_u2);
      f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__scalar_u2);
      f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__scalar_u2);
      f32_vdiv_config.element_tile = 2;
    } else {
      f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__scalar_u2);
      f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__scalar_u2);
      f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__scalar_u2);
      f32_vdiv_config.element_tile = 2;
    }
  #elif XNN_ARCH_ARM64
    f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__aarch64_neon_u8);
    f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__aarch64_neon_u8);
    f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__aarch64_neon_u8);
    f32_vdiv_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__avx512f_u32);
        f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__avx512f_u32);
        f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__avx512f_u32);
        f32_vdiv_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__avx_u16);
        f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__avx_u16);
        f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__avx_u16);
        f32_vdiv_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE
      if (hardware_config->arch_flags & xnn_arch_x86_sse) {
        f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__sse_u8);
        f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__sse_u8);
        f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__sse_u8);
        f32_vdiv_config.element_tile = 8;
      } else
    #endif
    {
      f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__scalar_u2);
      f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__scalar_u2);
      f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__scalar_u2);
      f32_vdiv_config.element_tile = 2;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__wasmsimd_u16);
    f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__wasmsimd_u16);
    f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__wasmsimd_u16);
    f32_vdiv_config.element_tile = 16;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__rvv_u8v);
      f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__rvv_u8v);
      f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__rvv_u8v);
      f32_vdiv_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__scalar_u2);
      f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__scalar_u2);
      f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__scalar_u2);
      f32_vdiv_config.element_tile = 2;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__hvx_u128);
      f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__hvx_u128);
      f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__hvx_u128);
      f32_vdiv_config.element_tile = 128;
    }
  #else
    f32_vdiv_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdiv_ukernel__scalar_u2);
    f32_vdiv_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vdivc_ukernel__scalar_u2);
    f32_vdiv_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrdivc_ukernel__scalar_u2);
    f32_vdiv_config.element_tile = 2;
  #endif
}

static void init_f32_vmax_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__neon_u8);
      f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__neon_u8);
      f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__neon_u8);
      f32_vmax_config.element_tile = 8;
    } else {
      f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__scalar_u8);
      f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__scalar_u8);
      f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__scalar_u8);
      f32_vmax_config.element_tile = 8;
    }
  #elif XNN_ARCH_ARM64
    f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__neon_u8);
    f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__neon_u8);
    f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__neon_u8);
    f32_vmax_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__avx512f_u32);
        f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__avx512f_u32);
        f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__avx512f_u32);
        f32_vmax_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__avx_u16);
        f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__avx_u16);
        f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__avx_u16);
        f32_vmax_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE
      if (hardware_config->arch_flags & xnn_arch_x86_sse) {
        f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__sse_u8);
        f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__sse_u8);
        f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__sse_u8);
        f32_vmax_config.element_tile = 8;
      } else
    #endif
    {
      f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__scalar_u8);
      f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__scalar_u8);
      f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__scalar_u8);
      f32_vmax_config.element_tile = 8;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->is_x86) {
      f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__wasmsimd_x86_u16);
      f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__wasmsimd_x86_u16);
      f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__wasmsimd_x86_u16);
      f32_vmax_config.element_tile = 16;
    } else {
      f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__wasmsimd_arm_u16);
      f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__wasmsimd_arm_u16);
      f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__wasmsimd_arm_u16);
      f32_vmax_config.element_tile = 16;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__rvv_u8v);
      f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__rvv_u8v);
      f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__rvv_u8v);
      f32_vmax_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__scalar_u8);
      f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__scalar_u8);
      f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__scalar_u8);
      f32_vmax_config.element_tile = 8;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__hvx_u128);
      f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__hvx_u128);
      f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__hvx_u128);
      f32_vmax_config.element_tile = 128;
    }
  #else
    f32_vmax_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmax_ukernel__scalar_u8);
    f32_vmax_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__scalar_u8);
    f32_vmax_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmaxc_ukernel__scalar_u8);
    f32_vmax_config.element_tile = 8;
  #endif
}

static void init_f32_vmin_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__neon_u8);
      f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__neon_u8);
      f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__neon_u8);
      f32_vmin_config.element_tile = 8;
    } else {
      f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__scalar_u8);
      f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__scalar_u8);
      f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__scalar_u8);
      f32_vmin_config.element_tile = 8;
    }
  #elif XNN_ARCH_ARM64
    f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__neon_u8);
    f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__neon_u8);
    f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__neon_u8);
    f32_vmin_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__avx512f_u32);
        f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__avx512f_u32);
        f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__avx512f_u32);
        f32_vmin_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__avx_u16);
        f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__avx_u16);
        f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__avx_u16);
        f32_vmin_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE
      if (hardware_config->arch_flags & xnn_arch_x86_sse) {
        f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__sse_u8);
        f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__sse_u8);
        f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__sse_u8);
        f32_vmin_config.element_tile = 8;
      } else
    #endif
    {
      f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__scalar_u8);
      f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__scalar_u8);
      f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__scalar_u8);
      f32_vmin_config.element_tile = 8;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->is_x86) {
      f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__wasmsimd_x86_u16);
      f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__wasmsimd_x86_u16);
      f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__wasmsimd_x86_u16);
      f32_vmin_config.element_tile = 16;
    } else {
      f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__wasmsimd_arm_u16);
      f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__wasmsimd_arm_u16);
      f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__wasmsimd_arm_u16);
      f32_vmin_config.element_tile = 16;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__rvv_u8v);
      f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__rvv_u8v);
      f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__rvv_u8v);
      f32_vmin_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__scalar_u8);
      f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__scalar_u8);
      f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__scalar_u8);
      f32_vmin_config.element_tile = 8;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__hvx_u128);
      f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__hvx_u128);
      f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__hvx_u128);
      f32_vmin_config.element_tile = 128;
    }
  #else
    f32_vmin_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmin_ukernel__scalar_u8);
    f32_vmin_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__scalar_u8);
    f32_vmin_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vminc_ukernel__scalar_u8);
    f32_vmin_config.element_tile = 8;
  #endif
}

static void init_f32_vmul_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__neon_u8);
      f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__neon_u8);
      f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__neon_u8);
      f32_vmul_config.element_tile = 8;
    } else {
      f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__scalar_u8);
      f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__scalar_u8);
      f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__scalar_u8);
      f32_vmul_config.element_tile = 8;
    }
  #elif XNN_ARCH_ARM64
    f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__neon_u8);
    f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__neon_u8);
    f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__neon_u8);
    f32_vmul_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__avx512f_u32);
        f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__avx512f_u32);
        f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__avx512f_u32);
        f32_vmul_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__avx_u16);
        f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__avx_u16);
        f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__avx_u16);
        f32_vmul_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE
      if (hardware_config->arch_flags & xnn_arch_x86_sse) {
        f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__sse_u8);
        f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__sse_u8);
        f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__sse_u8);
        f32_vmul_config.element_tile = 8;
      } else
    #endif
    {
      f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__scalar_u8);
      f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__scalar_u8);
      f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__scalar_u8);
      f32_vmul_config.element_tile = 8;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__wasmsimd_u16);
    f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__wasmsimd_u16);
    f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__wasmsimd_u16);
    f32_vmul_config.element_tile = 16;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__rvv_u8v);
      f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__rvv_u8v);
      f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__rvv_u8v);
      f32_vmul_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__scalar_u8);
      f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__scalar_u8);
      f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__scalar_u8);
      f32_vmul_config.element_tile = 8;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__hvx_u128);
      f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__hvx_u128);
      f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__hvx_u128);
      f32_vmul_config.element_tile = 128;
    }
  #else
    f32_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmul_ukernel__scalar_u8);
    f32_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__scalar_u8);
    f32_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vmulc_ukernel__scalar_u8);
    f32_vmul_config.element_tile = 8;
  #endif
}

static void init_f32_vprelu_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__neon_u8);
      f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__neon_u8);
      f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__neon_u8);
      f32_vprelu_config.element_tile = 8;
    } else {
      f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__scalar_u8);
      f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__scalar_u8);
      f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__scalar_u8);
      f32_vprelu_config.element_tile = 8;
    }
  #elif XNN_ARCH_ARM64
    f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__neon_u8);
    f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__neon_u8);
    f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__neon_u8);
    f32_vprelu_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__avx512f_u32);
        f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__avx512f_u32);
        f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__avx512f_u32);
        f32_vprelu_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__avx_u16);
        f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__avx_u16);
        f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__avx_u16);
        f32_vprelu_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__sse2_u8);
        f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__sse2_u8);
        f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__sse2_u8);
        f32_vprelu_config.element_tile = 8;
      } else
    #endif
    {
      f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__scalar_u8);
      f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__scalar_u8);
      f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__scalar_u8);
      f32_vprelu_config.element_tile = 8;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__wasmsimd_u16);
    f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__wasmsimd_u16);
    f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__wasmsimd_u16);
    f32_vprelu_config.element_tile = 16;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__rvv_u8v);
      f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__rvv_u8v);
      f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__rvv_u8v);
      f32_vprelu_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__scalar_u8);
      f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__scalar_u8);
      f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__scalar_u8);
      f32_vprelu_config.element_tile = 8;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__hvx_u128);
      f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__hvx_u128);
      f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__hvx_u128);
      f32_vprelu_config.element_tile = 128;
    }
  #else
    f32_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vprelu_ukernel__scalar_u8);
    f32_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vpreluc_ukernel__scalar_u8);
    f32_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrpreluc_ukernel__scalar_u8);
    f32_vprelu_config.element_tile = 8;
  #endif
}

static void init_f32_vsub_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__neon_u8);
      f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__neon_u8);
      f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__neon_u8);
      f32_vsub_config.element_tile = 8;
    } else {
      f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__scalar_u8);
      f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__scalar_u8);
      f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__scalar_u8);
      f32_vsub_config.element_tile = 8;
    }
  #elif XNN_ARCH_ARM64
    f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__neon_u8);
    f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__neon_u8);
    f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__neon_u8);
    f32_vsub_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__avx512f_u32);
        f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__avx512f_u32);
        f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__avx512f_u32);
        f32_vsub_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__avx_u16);
        f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__avx_u16);
        f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__avx_u16);
        f32_vsub_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE
      if (hardware_config->arch_flags & xnn_arch_x86_sse) {
        f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__sse_u8);
        f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__sse_u8);
        f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__sse_u8);
        f32_vsub_config.element_tile = 8;
      } else
    #endif
    {
      f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__scalar_u8);
      f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__scalar_u8);
      f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__scalar_u8);
      f32_vsub_config.element_tile = 8;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__wasmsimd_u16);
    f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__wasmsimd_u16);
    f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__wasmsimd_u16);
    f32_vsub_config.element_tile = 16;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__rvv_u8v);
      f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__rvv_u8v);
      f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__rvv_u8v);
      f32_vsub_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__scalar_u8);
      f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__scalar_u8);
      f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__scalar_u8);
      f32_vsub_config.element_tile = 8;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__hvx_u128);
      f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__hvx_u128);
      f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__hvx_u128);
      f32_vsub_config.element_tile = 128;
    }
  #else
    f32_vsub_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsub_ukernel__scalar_u8);
    f32_vsub_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsubc_ukernel__scalar_u8);
    f32_vsub_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vrsubc_ukernel__scalar_u8);
    f32_vsub_config.element_tile = 8;
  #endif
}

static void init_f32_vsqrdiff_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__neon_u8);
      f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__neon_u8);
      f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__neon_u8);
      f32_vsqrdiff_config.element_tile = 8;
    } else {
      f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__scalar_u8);
      f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__scalar_u8);
      f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__scalar_u8);
      f32_vsqrdiff_config.element_tile = 8;
    }
  #elif XNN_ARCH_ARM64
    f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__neon_u8);
    f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__neon_u8);
    f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__neon_u8);
    f32_vsqrdiff_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__avx512f_u32);
        f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__avx512f_u32);
        f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__avx512f_u32);
        f32_vsqrdiff_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__avx_u16);
        f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__avx_u16);
        f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__avx_u16);
        f32_vsqrdiff_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE
      if (hardware_config->arch_flags & xnn_arch_x86_sse) {
        f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__sse_u8);
        f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__sse_u8);
        f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__sse_u8);
        f32_vsqrdiff_config.element_tile = 8;
      } else
    #endif
    {
      f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__scalar_u8);
      f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__scalar_u8);
      f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__scalar_u8);
      f32_vsqrdiff_config.element_tile = 8;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__wasmsimd_u16);
    f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__wasmsimd_u16);
    f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__wasmsimd_u16);
    f32_vsqrdiff_config.element_tile = 16;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(float)) {
      f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__rvv_u8v);
      f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__rvv_u8v);
      f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__rvv_u8v);
      f32_vsqrdiff_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__scalar_u8);
      f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__scalar_u8);
      f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__scalar_u8);
      f32_vsqrdiff_config.element_tile = 8;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__hvx_u128);
      f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__hvx_u128);
      f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__hvx_u128);
      f32_vsqrdiff_config.element_tile = 128;
    }
  #else
    f32_vsqrdiff_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiff_ukernel__scalar_u8);
    f32_vsqrdiff_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__scalar_u8);
    f32_vsqrdiff_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_f32_vsqrdiffc_ukernel__scalar_u8);
    f32_vsqrdiff_config.element_tile = 8;
  #endif
}

static void init_qs8_vadd_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__neon_ld64_u16);
      qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__neon_ld64_u16);
      qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__neon_ld64_u16);
      qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
      qs8_vadd_config.element_tile = 16;
    } else {
      qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__scalar_u1);
      qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__scalar_u1);
      qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__scalar_u1);
      qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
      qs8_vadd_config.element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__neon_ld64_u32);
    qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__neon_ld64_u32);
    qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__neon_ld64_u32);
    qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
    qs8_vadd_config.element_tile = 32;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__avx512skx_mul32_ld128_u16);
        qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__avx512skx_mul32_ld128_u16);
        qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__avx512skx_mul32_ld128_u16);
        qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
        qs8_vadd_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__avx2_mul32_ld64_u16);
        qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__avx2_mul32_ld64_u16);
        qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__avx2_mul32_ld64_u16);
        qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
        qs8_vadd_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__avx_mul32_ld32_u8);
        qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__avx_mul32_ld32_u8);
        qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__avx_mul32_ld32_u8);
        qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
        qs8_vadd_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__sse41_mul16_ld64_u8);
        qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__sse41_mul16_ld64_u8);
        qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__sse41_mul16_ld64_u8);
        qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
        qs8_vadd_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__sse2_mul16_ld64_u8);
        qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__sse2_mul16_ld64_u8);
        qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__sse2_mul16_ld64_u8);
        qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
        qs8_vadd_config.element_tile = 8;
      } else
    #endif
    {
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__wasmsimd_u32);
    qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__wasmsimd_u32);
    qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__wasmsimd_u32);
    qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
    qs8_vadd_config.element_tile = 32;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(int8_t)) {
      qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__rvv_u2v);
      qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__rvv_u2v);
      qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__rvv_u2v);
      qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
      qs8_vadd_config.element_tile = 2 * hardware_config->vlenb / sizeof(int8_t);
    } else {
      qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__scalar_u4);
      qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__scalar_u4);
      qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__scalar_u4);
      qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
      qs8_vadd_config.element_tile = 4;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__hvx_u128);
      qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__hvx_u128);
      qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__hvx_u128);
      qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
      qs8_vadd_config.element_tile = 128;
    }
  #else
    qs8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vadd_minmax_ukernel__scalar_u4);
    qs8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__scalar_u4);
    qs8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vaddc_minmax_ukernel__scalar_u4);
    qs8_vadd_config.init = xnn_init_qs8_add_minmax_scalar_params;
    qs8_vadd_config.element_tile = 4;
  #endif
}

static void init_qs8_vmul_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_rndnu_ukernel__neon_ld64_u16);
      qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_rndnu_ukernel__neon_ld64_u16);
      qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_rndnu_ukernel__neon_ld64_u16);
      qs8_vmul_config.init = xnn_init_qs8_mul_minmax_rndnu_neon_params;
      qs8_vmul_config.element_tile = 16;
    } else {
      qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_fp32_ukernel__scalar_u4);
      qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__scalar_u4);
      qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__scalar_u4);
      qs8_vmul_config.init = xnn_init_qs8_mul_minmax_scalar_params;
      qs8_vmul_config.element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_rndnu_ukernel__neon_ld64_u16);
    qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_rndnu_ukernel__neon_ld64_u16);
    qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_rndnu_ukernel__neon_ld64_u16);
    qs8_vmul_config.init = xnn_init_qs8_mul_minmax_rndnu_neon_params;
    qs8_vmul_config.element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_fp32_ukernel__avx_mul16_ld64_u16);
        qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__avx_mul16_ld64_u16);
        qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__avx_mul16_ld64_u16);
        qs8_vmul_config.init = xnn_init_qs8_mul_minmax_scalar_params;
        qs8_vmul_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_fp32_ukernel__sse41_mul16_ld64_u16);
        qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__sse41_mul16_ld64_u16);
        qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__sse41_mul16_ld64_u16);
        qs8_vmul_config.init = xnn_init_qs8_mul_minmax_scalar_params;
        qs8_vmul_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_fp32_ukernel__sse2_mul16_ld64_u8);
        qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__sse2_mul16_ld64_u8);
        qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__sse2_mul16_ld64_u8);
        qs8_vmul_config.init = xnn_init_qs8_mul_minmax_scalar_params;
        qs8_vmul_config.element_tile = 8;
      } else
    #endif
    {
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_fp32_ukernel__wasmsimd_mul32_ld64_u8);
    qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__wasmsimd_mul32_ld64_u8);
    qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__wasmsimd_mul32_ld64_u8);
    qs8_vmul_config.init = xnn_init_qs8_mul_minmax_scalar_params;
    qs8_vmul_config.element_tile = 8;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(int8_t)) {
      qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_fp32_ukernel__rvv_u2v);
      qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__rvv_u2v);
      qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__rvv_u2v);
      qs8_vmul_config.init = xnn_init_qs8_mul_minmax_scalar_params;
      qs8_vmul_config.element_tile = 2 * hardware_config->vlenb / sizeof(int8_t);
    } else {
      qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_fp32_ukernel__scalar_u4);
      qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__scalar_u4);
      qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__scalar_u4);
      qs8_vmul_config.init = xnn_init_qs8_mul_minmax_scalar_params;
      qs8_vmul_config.element_tile = 4;
    }
  #else
    qs8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmul_minmax_fp32_ukernel__scalar_u4);
    qs8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__scalar_u4);
    qs8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vmulc_minmax_fp32_ukernel__scalar_u4);
    qs8_vmul_config.init = xnn_init_qs8_mul_minmax_scalar_params;
    qs8_vmul_config.element_tile = 4;
  #endif
}

static void init_qs8_vprelu_config(void) {
  #if XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qs8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vprelu_ukernel__avx2_u16);
        qs8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vpreluc_ukernel__avx2_u16);
        qs8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vrpreluc_ukernel__avx2_u16);
        qs8_vprelu_config.init = xnn_init_qs8_vprelu_scalar_params;
        qs8_vprelu_config.element_tile = 16;
      } else
    #endif
    {
      qs8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vprelu_ukernel__scalar_u8);
      qs8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vpreluc_ukernel__scalar_u8);
      qs8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vrpreluc_ukernel__scalar_u8);
      qs8_vprelu_config.init = xnn_init_qs8_vprelu_scalar_params;
      qs8_vprelu_config.element_tile = 8;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qs8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vprelu_ukernel__rvv_u8v);
      qs8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vpreluc_ukernel__rvv_u8v);
      qs8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vrpreluc_ukernel__rvv_u8v);
      qs8_vprelu_config.init = xnn_init_qs8_vprelu_scalar_params;
      qs8_vprelu_config.element_tile = 2 * hardware_config->vlenb / sizeof(int8_t);
    } else {
      qs8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vprelu_ukernel__scalar_u8);
      qs8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vpreluc_ukernel__scalar_u8);
      qs8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vrpreluc_ukernel__scalar_u8);
      qs8_vprelu_config.init = xnn_init_qs8_vprelu_scalar_params;
      qs8_vprelu_config.element_tile = 8;
    }
  #else
    qs8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vprelu_ukernel__scalar_u8);
    qs8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vpreluc_ukernel__scalar_u8);
    qs8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qs8_vrpreluc_ukernel__scalar_u8);
    qs8_vprelu_config.init = xnn_init_qs8_vprelu_scalar_params;
    qs8_vprelu_config.element_tile = 8;
  #endif
}

static void init_qu8_vadd_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__neon_ld64_u16);
      qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__neon_ld64_u16);
      qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__neon_ld64_u16);
      qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
      qu8_vadd_config.element_tile = 8;
    } else {
      qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__scalar_u1);
      qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__scalar_u1);
      qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__scalar_u1);
      qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
      qu8_vadd_config.element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__neon_ld64_u32);
    qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__neon_ld64_u32);
    qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__neon_ld64_u32);
    qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
    qu8_vadd_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__avx512skx_mul32_ld128_u16);
        qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__avx512skx_mul32_ld128_u16);
        qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__avx512skx_mul32_ld128_u16);
        qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
        qu8_vadd_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__avx2_mul32_ld64_u16);
        qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__avx2_mul32_ld64_u16);
        qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__avx2_mul32_ld64_u16);
        qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
        qu8_vadd_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__avx_mul32_ld32_u8);
        qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__avx_mul32_ld32_u8);
        qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__avx_mul32_ld32_u8);
        qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
        qu8_vadd_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__sse41_mul16_ld64_u8);
        qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__sse41_mul16_ld64_u8);
        qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__sse41_mul16_ld64_u8);
        qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
        qu8_vadd_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__sse2_mul16_ld64_u8);
        qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__sse2_mul16_ld64_u8);
        qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__sse2_mul16_ld64_u8);
        qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
        qu8_vadd_config.element_tile = 8;
      } else
    #endif
    {
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__wasmsimd_u32);
    qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__wasmsimd_u32);
    qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__wasmsimd_u32);
    qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
    qu8_vadd_config.element_tile = 32;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(uint8_t)) {
      qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__rvv_u2v);
      qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__rvv_u2v);
      qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__rvv_u2v);
      qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
      qu8_vadd_config.element_tile = 2 * hardware_config->vlenb / sizeof(uint8_t);
    } else {
      qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__scalar_u4);
      qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__scalar_u4);
      qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__scalar_u4);
      qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
      qu8_vadd_config.element_tile = 4;
    }
  #else
    qu8_vadd_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vadd_minmax_ukernel__scalar_u4);
    qu8_vadd_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__scalar_u4);
    qu8_vadd_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vaddc_minmax_ukernel__scalar_u4);
    qu8_vadd_config.init = xnn_init_qu8_add_minmax_scalar_params;
    qu8_vadd_config.element_tile = 4;
  #endif
}

static void init_qu8_vmul_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon){
      qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_rndnu_ukernel__neon_ld64_u16);
      qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_rndnu_ukernel__neon_ld64_u16);
      qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_rndnu_ukernel__neon_ld64_u16);
      qu8_vmul_config.init = xnn_init_qu8_mul_minmax_rndnu_neon_params;
      qu8_vmul_config.element_tile = 16;
    } else {
      qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_fp32_ukernel__scalar_u4);
      qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__scalar_u4);
      qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__scalar_u4);
      qu8_vmul_config.init = xnn_init_qu8_mul_minmax_scalar_params;
      qu8_vmul_config.element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_rndnu_ukernel__neon_ld64_u16);
    qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_rndnu_ukernel__neon_ld64_u16);
    qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_rndnu_ukernel__neon_ld64_u16);
    qu8_vmul_config.init = xnn_init_qu8_mul_minmax_rndnu_neon_params;
    qu8_vmul_config.element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_fp32_ukernel__avx_mul16_ld64_u16);
        qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__avx_mul16_ld64_u16);
        qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__avx_mul16_ld64_u16);
        qu8_vmul_config.init = xnn_init_qu8_mul_minmax_scalar_params;
        qu8_vmul_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_fp32_ukernel__sse41_mul16_ld64_u16);
        qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__sse41_mul16_ld64_u16);
        qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__sse41_mul16_ld64_u16);
        qu8_vmul_config.init = xnn_init_qu8_mul_minmax_scalar_params;
        qu8_vmul_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_fp32_ukernel__sse2_mul16_ld64_u8);
        qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__sse2_mul16_ld64_u8);
        qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__sse2_mul16_ld64_u8);
        qu8_vmul_config.init = xnn_init_qu8_mul_minmax_scalar_params;
        qu8_vmul_config.element_tile = 8;
      } else
    #endif
    {
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_fp32_ukernel__wasmsimd_mul32_ld64_u8);
    qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__wasmsimd_mul32_ld64_u8);
    qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__wasmsimd_mul32_ld64_u8);
    qu8_vmul_config.init = xnn_init_qu8_mul_minmax_scalar_params;
    qu8_vmul_config.element_tile = 8;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(uint8_t)) {
      qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_fp32_ukernel__rvv_u2v);
      qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__rvv_u2v);
      qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__rvv_u2v);
      qu8_vmul_config.init = xnn_init_qu8_mul_minmax_scalar_params;
      qu8_vmul_config.element_tile = 2 * hardware_config->vlenb / sizeof(uint8_t);
    } else {
      qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_fp32_ukernel__scalar_u4);
      qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__scalar_u4);
      qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__scalar_u4);
      qu8_vmul_config.init = xnn_init_qu8_mul_minmax_scalar_params;
      qu8_vmul_config.element_tile = 4;
    }
  #else
    qu8_vmul_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmul_minmax_fp32_ukernel__scalar_u4);
    qu8_vmul_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__scalar_u4);
    qu8_vmul_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vmulc_minmax_fp32_ukernel__scalar_u4);
    qu8_vmul_config.init = xnn_init_qu8_mul_minmax_scalar_params;
    qu8_vmul_config.element_tile = 4;
  #endif
}

static void init_qu8_vprelu_config(void) {
  #if XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qu8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vprelu_ukernel__avx2_u16);
        qu8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vpreluc_ukernel__avx2_u16);
        qu8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vrpreluc_ukernel__avx2_u16);
        qu8_vprelu_config.init = xnn_init_qu8_vprelu_scalar_params;
        qu8_vprelu_config.element_tile = 16;
    } else
    #endif
    {
      qu8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vprelu_ukernel__scalar_u8);
      qu8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vpreluc_ukernel__scalar_u8);
      qu8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vrpreluc_ukernel__scalar_u8);
      qu8_vprelu_config.init = xnn_init_qu8_vprelu_scalar_params;
      qu8_vprelu_config.element_tile = 8;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config != NULL &&
        (hardware_config->arch_flags & xnn_arch_riscv_vector) &&
        hardware_config->vlenb >= sizeof(uint8_t)) {
      qu8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vprelu_ukernel__rvv_u8v);
      qu8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vpreluc_ukernel__rvv_u8v);
      qu8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vrpreluc_ukernel__rvv_u8v);
      qu8_vprelu_config.init = xnn_init_qu8_vprelu_scalar_params;
      qu8_vprelu_config.element_tile = 2 * hardware_config->vlenb / sizeof(int8_t);
    } else {
      qu8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vprelu_ukernel__scalar_u8);
      qu8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vpreluc_ukernel__scalar_u8);
      qu8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vrpreluc_ukernel__scalar_u8);
      qu8_vprelu_config.init = xnn_init_qu8_vprelu_scalar_params;
      qu8_vprelu_config.element_tile = 8;
    }
  #else
    qu8_vprelu_config.op_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vprelu_ukernel__scalar_u8);
    qu8_vprelu_config.opc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vpreluc_ukernel__scalar_u8);
    qu8_vprelu_config.ropc_ukernel = XNN_INIT_BINARY_UKERNEL(xnn_qu8_vrpreluc_ukernel__scalar_u8);
    qu8_vprelu_config.init = xnn_init_qu8_vprelu_scalar_params;
    qu8_vprelu_config.element_tile = 8;
  #endif
}

const struct xnn_binary_elementwise_config* xnn_init_bf16_vadd_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_vadd);
  return bf16_vadd_config.op_ukernel != NULL &&
                 bf16_vadd_config.opc_ukernel != NULL &&
                 bf16_vadd_config.ropc_ukernel != NULL
             ? &bf16_vadd_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_bf16_vdiv_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_vdiv);
  return bf16_vdiv_config.op_ukernel != NULL &&
                 bf16_vdiv_config.opc_ukernel != NULL &&
                 bf16_vdiv_config.ropc_ukernel != NULL
             ? &bf16_vdiv_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_bf16_vmax_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_vmax);
  return bf16_vmax_config.op_ukernel != NULL &&
                 bf16_vmax_config.opc_ukernel != NULL &&
                 bf16_vmax_config.ropc_ukernel != NULL
             ? &bf16_vmax_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_bf16_vmin_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_vmin);
  return bf16_vmin_config.op_ukernel != NULL &&
                 bf16_vmin_config.opc_ukernel != NULL &&
                 bf16_vmin_config.ropc_ukernel != NULL
             ? &bf16_vmin_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_bf16_vmul_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_vmul);
  return bf16_vmul_config.op_ukernel != NULL &&
                 bf16_vmul_config.opc_ukernel != NULL &&
                 bf16_vmul_config.ropc_ukernel != NULL
             ? &bf16_vmul_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_bf16_vprelu_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_vprelu);
  return bf16_vprelu_config.op_ukernel != NULL &&
                 bf16_vprelu_config.opc_ukernel != NULL &&
                 bf16_vprelu_config.ropc_ukernel != NULL
             ? &bf16_vprelu_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_bf16_vsub_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_vsub);
  return bf16_vsub_config.op_ukernel != NULL &&
                 bf16_vsub_config.opc_ukernel != NULL &&
                 bf16_vsub_config.ropc_ukernel != NULL
             ? &bf16_vsub_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_bf16_vsqrdiff_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_vsqrdiff);
  return bf16_vsqrdiff_config.op_ukernel != NULL &&
                 bf16_vsqrdiff_config.opc_ukernel != NULL &&
                 bf16_vsqrdiff_config.ropc_ukernel != NULL
             ? &bf16_vsqrdiff_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_f16_vadd_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_vadd);
  return f16_vadd_config.op_ukernel != NULL &&
                 f16_vadd_config.opc_ukernel != NULL &&
                 f16_vadd_config.ropc_ukernel != NULL
             ? &f16_vadd_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_f16_vdiv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_vdiv);
  return &f16_vdiv_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f16_vmax_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_vmax);
  return &f16_vmax_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f16_vmin_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_vmin);
  return &f16_vmin_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f16_vmul_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_vmul);
  return f16_vmul_config.op_ukernel != NULL &&
                 f16_vmul_config.opc_ukernel != NULL &&
                 f16_vmul_config.ropc_ukernel != NULL
             ? &f16_vmul_config
             : NULL;
}

const struct xnn_binary_elementwise_config* xnn_init_f16_vprelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_vprelu);
  return &f16_vprelu_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f16_vsub_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_vsub);
  return &f16_vsub_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f16_vsqrdiff_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_vsqrdiff);
  return &f16_vsqrdiff_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vadd_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vadd);
  return &f32_vadd_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vcopysign_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vcopysign);
  return &f32_vcopysign_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vdiv_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vdiv);
  return &f32_vdiv_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vmax_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vmax);
  return &f32_vmax_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vmin_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vmin);
  return &f32_vmin_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vmul_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vmul);
  return &f32_vmul_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vprelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vprelu);
  return &f32_vprelu_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vsub_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vsub);
  return &f32_vsub_config;
}

const struct xnn_binary_elementwise_config* xnn_init_f32_vsqrdiff_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_vsqrdiff);
  return &f32_vsqrdiff_config;
}

const struct xnn_binary_elementwise_config* xnn_init_qs8_vadd_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_vadd);
  return &qs8_vadd_config;
}

const struct xnn_binary_elementwise_config* xnn_init_qs8_vmul_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_vmul);
  return &qs8_vmul_config;
}

const struct xnn_binary_elementwise_config* xnn_init_qs8_vprelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_vprelu);
  return &qs8_vprelu_config;
}

const struct xnn_binary_elementwise_config* xnn_init_qu8_vadd_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qu8_vadd);
  return &qu8_vadd_config;
}

const struct xnn_binary_elementwise_config* xnn_init_qu8_vmul_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qu8_vmul);
  return &qu8_vmul_config;
}

const struct xnn_binary_elementwise_config* xnn_init_qu8_vprelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qu8_vprelu);
  return &qu8_vprelu_config;
}
