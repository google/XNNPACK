// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/init-once.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/packq.h"
#include "src/xnnpack/vcvt.h"
#include "src/xnnpack/vunary.h"

static const int default_config = 0;
static const int consistent_config = 1;

static struct xnn_unary_elementwise_config bf16_to_f32_cvt_config = {0};
static struct xnn_unary_elementwise_config bf16_to_qs8_cvt_config = {0};
static struct xnn_unary_elementwise_config bf16_to_qu8_cvt_config = {0};
static struct xnn_unary_elementwise_config bf16_rsqrt_config = {0};
static struct xnn_unary_elementwise_config bf16_sigmoid_config = {0};
static struct xnn_unary_elementwise_config bf16_sqr_config = {0};
static struct xnn_unary_elementwise_config f16_abs_config = {0};
static struct xnn_unary_elementwise_config f16_approxgelu_config[2] = {0};
static struct xnn_unary_elementwise_config f16_clamp_config = {0};
static struct xnn_unary_elementwise_config f16_cosine_config = {0};
static struct xnn_unary_elementwise_config f16_elu_config = {0};
static struct xnn_unary_elementwise_config f16_exp_config = {0};
static struct xnn_unary_elementwise_config f16_gelu_config = {0};
static struct xnn_unary_elementwise_config f16_hswish_config = {0};
static struct xnn_unary_elementwise_config f16_log_config = {0};
static struct xnn_unary_elementwise_config f16_lrelu_config = {0};
static struct xnn_unary_elementwise_config f16_neg_config = {0};
static struct xnn_unary_elementwise_config f16_rndd_config = {0};
static struct xnn_unary_elementwise_config f16_rndne_config = {0};
static struct xnn_unary_elementwise_config f16_rndu_config = {0};
static struct xnn_unary_elementwise_config f16_rndz_config = {0};
static struct xnn_unary_elementwise_config f16_rsqrt_config[2] = {0};
static struct xnn_unary_elementwise_config f16_sigmoid_config = {0};
static struct xnn_unary_elementwise_config f16_sine_config = {0};
static struct xnn_unary_elementwise_config f16_sqr_config = {0};
static struct xnn_unary_elementwise_config f16_sqrt_config[2] = {0};
static struct xnn_unary_elementwise_config f16_tanh_config[2] = {0};
static struct xnn_unary_elementwise_config f16_to_f32_cvt_config = {0};
static struct xnn_unary_elementwise_config f16_to_qs8_cvt_config = {0};
static struct xnn_unary_elementwise_config f16_to_qu8_cvt_config = {0};
static struct xnn_unary_elementwise_config f32_abs_config = {0};
static struct xnn_unary_elementwise_config f32_approxgelu_config[2] = {0};
static struct xnn_unary_elementwise_config f32_cbrt_config[2] = {0};
static struct xnn_unary_elementwise_config f32_clamp_config = {0};
static struct xnn_unary_elementwise_config f32_cosine_config[2] = {0};
static struct xnn_unary_elementwise_config f32_elu_config = {0};
static struct xnn_unary_elementwise_config f32_exp_config[2] = {0};
static struct xnn_unary_elementwise_config f32_gelu_config[2] = {0};
static struct xnn_unary_elementwise_config f32_hswish_config[2] = {0};
static struct xnn_unary_elementwise_config f32_log_config[2] = {0};
static struct xnn_unary_elementwise_config f32_lrelu_config = {0};
static struct xnn_unary_elementwise_config f32_neg_config = {0};
static struct xnn_unary_elementwise_config f32_rndd_config = {0};
static struct xnn_unary_elementwise_config f32_rndne_config = {0};
static struct xnn_unary_elementwise_config f32_rndu_config = {0};
static struct xnn_unary_elementwise_config f32_rndz_config = {0};
static struct xnn_unary_elementwise_config f32_rsqrt_config[2] = {0};
static struct xnn_unary_elementwise_config f32_sigmoid_config[2] = {0};
static struct xnn_unary_elementwise_config f32_sine_config[2] = {0};
static struct xnn_unary_elementwise_config f32_sqr_config = {0};
static struct xnn_unary_elementwise_config f32_sqrt_config[2] = {0};
static struct xnn_unary_elementwise_config f32_tanh_config[2] = {0};
static struct xnn_unary_elementwise_config f32_to_bf16_cvt_config = {0};
static struct xnn_unary_elementwise_config f32_to_f16_cvt_config = {0};
static struct xnn_unary_elementwise_config f32_to_qp8_cvt_config = {0};
static struct xnn_unary_elementwise_config f32_to_qs8_cvt_config = {0};
static struct xnn_unary_elementwise_config f32_to_qu8_cvt_config = {0};
static struct xnn_unary_elementwise_config qs8_cvt_config = {0};
static struct xnn_unary_elementwise_config qs8_lrelu_config = {0};
static struct xnn_unary_elementwise_config qs8_to_f16_cvt_config = {0};
static struct xnn_unary_elementwise_config qs8_to_f32_cvt_config = {0};
static struct xnn_unary_elementwise_config qu8_cvt_config = {0};
static struct xnn_unary_elementwise_config qu8_lrelu_config = {0};
static struct xnn_unary_elementwise_config qu8_to_f32_cvt_config = {0};
static struct xnn_unary_elementwise_config s8_clamp_config = {0};
static struct xnn_unary_elementwise_config u8_clamp_config = {0};
static struct xnn_unary_elementwise_config xx_copy_config = {0};


XNN_INIT_ONCE_GUARD(bf16_to_f32_cvt);
XNN_INIT_ONCE_GUARD(bf16_to_qs8_cvt);
XNN_INIT_ONCE_GUARD(bf16_to_qu8_cvt);
XNN_INIT_ONCE_GUARD(bf16_rsqrt);
XNN_INIT_ONCE_GUARD(bf16_sigmoid);
XNN_INIT_ONCE_GUARD(bf16_sqr);
XNN_INIT_ONCE_GUARD(f16_abs);
XNN_INIT_ONCE_GUARD(f16_approxgelu);
XNN_INIT_ONCE_GUARD(f16_clamp);
XNN_INIT_ONCE_GUARD(f16_cosine);
XNN_INIT_ONCE_GUARD(f16_elu);
XNN_INIT_ONCE_GUARD(f16_exp);
XNN_INIT_ONCE_GUARD(f16_gelu);
XNN_INIT_ONCE_GUARD(f16_hswish);
XNN_INIT_ONCE_GUARD(f16_log);
XNN_INIT_ONCE_GUARD(f16_lrelu);
XNN_INIT_ONCE_GUARD(f16_neg);
XNN_INIT_ONCE_GUARD(f16_rndd);
XNN_INIT_ONCE_GUARD(f16_rndne);
XNN_INIT_ONCE_GUARD(f16_rndu);
XNN_INIT_ONCE_GUARD(f16_rndz);
XNN_INIT_ONCE_GUARD(f16_rsqrt);
XNN_INIT_ONCE_GUARD(f16_sigmoid);
XNN_INIT_ONCE_GUARD(f16_sine);
XNN_INIT_ONCE_GUARD(f16_sqr);
XNN_INIT_ONCE_GUARD(f16_sqrt);
XNN_INIT_ONCE_GUARD(f16_tanh);
XNN_INIT_ONCE_GUARD(f16_to_f32_cvt);
XNN_INIT_ONCE_GUARD(f16_to_qs8_cvt);
XNN_INIT_ONCE_GUARD(f16_to_qu8_cvt);
XNN_INIT_ONCE_GUARD(f32_abs);
XNN_INIT_ONCE_GUARD(f32_approxgelu);
XNN_INIT_ONCE_GUARD(f32_cbrt);
XNN_INIT_ONCE_GUARD(f32_clamp);
XNN_INIT_ONCE_GUARD(f32_cosine);
XNN_INIT_ONCE_GUARD(f32_elu);
XNN_INIT_ONCE_GUARD(f32_exp);
XNN_INIT_ONCE_GUARD(f32_gelu);
XNN_INIT_ONCE_GUARD(f32_hswish);
XNN_INIT_ONCE_GUARD(f32_log);
XNN_INIT_ONCE_GUARD(f32_lrelu);
XNN_INIT_ONCE_GUARD(f32_neg);
XNN_INIT_ONCE_GUARD(f32_rndd);
XNN_INIT_ONCE_GUARD(f32_rndne);
XNN_INIT_ONCE_GUARD(f32_rndu);
XNN_INIT_ONCE_GUARD(f32_rndz);
XNN_INIT_ONCE_GUARD(f32_rsqrt);
XNN_INIT_ONCE_GUARD(f32_sigmoid);
XNN_INIT_ONCE_GUARD(f32_sine);
XNN_INIT_ONCE_GUARD(f32_sqr);
XNN_INIT_ONCE_GUARD(f32_sqrt);
XNN_INIT_ONCE_GUARD(f32_tanh);
XNN_INIT_ONCE_GUARD(f32_to_bf16_cvt);
XNN_INIT_ONCE_GUARD(f32_to_f16_cvt);
XNN_INIT_ONCE_GUARD(f32_to_qp8_cvt);
XNN_INIT_ONCE_GUARD(f32_to_qs8_cvt);
XNN_INIT_ONCE_GUARD(f32_to_qu8_cvt);
XNN_INIT_ONCE_GUARD(qs8_cvt);
XNN_INIT_ONCE_GUARD(qs8_lrelu);
XNN_INIT_ONCE_GUARD(qs8_to_f16_cvt);
XNN_INIT_ONCE_GUARD(qs8_to_f32_cvt);
XNN_INIT_ONCE_GUARD(qu8_cvt);
XNN_INIT_ONCE_GUARD(qu8_lrelu);
XNN_INIT_ONCE_GUARD(qu8_to_f32_cvt);
XNN_INIT_ONCE_GUARD(s8_clamp);
XNN_INIT_ONCE_GUARD(u8_clamp);
XNN_INIT_ONCE_GUARD(xx_copy);

// Macros to log the microkernel names if and when they are registered.
#define XNN_INIT_UNARY_UKERNEL(ukernel) \
  ukernel;                              \
  xnn_log_info("Using unary microkernel '%s'.", #ukernel);

static void init_bf16_to_f32_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      bf16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__neon_u8);
      bf16_to_f32_cvt_config.element_tile = 8;
    } else {
      bf16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__scalar_u2);
      bf16_to_f32_cvt_config.element_tile = 2;
    }
  #elif XNN_ARCH_ARM64
    bf16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__neon_u8);
    bf16_to_f32_cvt_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        bf16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__avx512skx_u16);
        bf16_to_f32_cvt_config.element_tile = 16;
      } else
#endif
#if XNN_ENABLE_AVX2
          if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        bf16_to_f32_cvt_config.ukernel =
            XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__avx2_u16);
        bf16_to_f32_cvt_config.element_tile = 16;
      } else
#endif
      {
        bf16_to_f32_cvt_config.ukernel =
            XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__scalar_u2);
        bf16_to_f32_cvt_config.element_tile = 2;
      }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    bf16_to_f32_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__hvx_u128);
    bf16_to_f32_cvt_config.element_tile = 128;
  } else {
    bf16_to_f32_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__scalar_u2);
    bf16_to_f32_cvt_config.element_tile = 2;
  }
#else
  bf16_to_f32_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_f32_vcvt_ukernel__scalar_u2);
  bf16_to_f32_cvt_config.element_tile = 2;
#endif
}

static void init_bf16_rsqrt_config(void) {
  bf16_rsqrt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_vrsqrt_ukernel__scalar_u4);
  bf16_rsqrt_config.element_tile = 4;
#if XNN_ARCH_ARM
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon) {
    bf16_rsqrt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_vrsqrt_ukernel__neon_u8);
    bf16_rsqrt_config.element_tile = 8;
  }
#elif XNN_ARCH_ARM64
  bf16_rsqrt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_vrsqrt_ukernel__neon_u8);
  bf16_rsqrt_config.element_tile = 8;
#elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX512SKX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
    bf16_rsqrt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_vrsqrt_ukernel__avx512skx_u32);
    bf16_rsqrt_config.element_tile = 32;
  }
#endif
}

static void init_bf16_sigmoid_config(void) {
  bf16_sigmoid_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_vsigmoid_ukernel__scalar_u4);
  bf16_sigmoid_config.element_tile = 4;
#if XNN_ARCH_ARM
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon) {
    bf16_sigmoid_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_vsigmoid_ukernel__neon_u8);
    bf16_sigmoid_config.element_tile = 8;
  }
#elif XNN_ARCH_ARM64
  bf16_sigmoid_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_vsigmoid_ukernel__neon_u8);
  bf16_sigmoid_config.element_tile = 8;
#elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX512SKX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
    bf16_sigmoid_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_vsigmoid_ukernel__avx512skx_u32);
    bf16_sigmoid_config.element_tile = 32;
  }
#endif
}

static void init_bf16_sqr_config(void) {
  bf16_sqr_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_vsqr_ukernel__scalar_u4);
  bf16_sqr_config.element_tile = 4;
#if XNN_ARCH_ARM
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon) {
    bf16_sqr_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_vsqr_ukernel__neon_u8);
    bf16_sqr_config.element_tile = 8;
  }
#elif XNN_ARCH_ARM64
  bf16_sqr_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_vsqr_ukernel__neon_u8);
  bf16_sqr_config.element_tile = 8;
#elif (XNN_ARCH_X86 || XNN_ARCH_X86_64) && XNN_ENABLE_AVX512SKX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
    bf16_sqr_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_vsqr_ukernel__avx512skx_u32);
    bf16_sqr_config.element_tile = 32;
  }
#endif
}

static void init_f16_abs_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR
      if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
        f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__neonfp16arith_u16);
        f16_abs_config.element_tile = 16;
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__neon_u16);
      f16_abs_config.element_tile = 16;
    } else {
      f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__scalar_u4);
      f16_abs_config.element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_ARM_FP16_VECTOR
      if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
        f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__neonfp16arith_u16);
        f16_abs_config.element_tile = 16;
      } else
    #endif
    {
      f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__neon_u16);
      f16_abs_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__avx512skx_u64);
        f16_abs_config.element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__avx2_u32);
        f16_abs_config.element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__sse2_u16);
        f16_abs_config.element_tile = 16;
      } else
    #endif
    {
      f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__scalar_u4);
      f16_abs_config.element_tile = 4;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__wasmsimd_u16);
    f16_abs_config.element_tile = 16;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_RISCV_FP16_VECTOR
      if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
        f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__rvvfp16arith_u8v);
        f16_abs_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      } else
    #endif
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__rvv_u8v);
      f16_abs_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    } else {
      f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__scalar_u4);
      f16_abs_config.element_tile = 4;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__hvx_u256);
      f16_abs_config.element_tile = 256;
    } else {
      f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__scalar_u4);
      f16_abs_config.element_tile = 4;
    }
  #else
    f16_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vabs_ukernel__scalar_u4);
    f16_abs_config.element_tile = 4;
  #endif
}

static void init_f16_approxgelu_config_impl(
    struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  *config = (struct xnn_unary_elementwise_config){0};
  (void) consistent_arithmetic;
#if (XNN_ARCH_ARM && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ENABLE_ARM_FP16_SCALAR) || \
    (XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vapproxgelu_ukernel__neonfp16arith_rational_6_4_div_u16);
    config->element_tile = 16;
  } else if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__neonfp16_rational_6_4_div_u16);
    config->element_tile = 16;
  } else {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__scalar_rational_6_4_div_u4);
    config->element_tile = 4;
  }
#elif XNN_ARCH_X86 || XNN_ARCH_X86_64
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ENABLE_AVX512FP16
    if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_avx512fp16)) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vapproxgelu_ukernel__avx512fp16_rational_6_4_div_u32);
      config->element_tile = 32;
    } else
  #endif
  #if XNN_ENABLE_AVX512F
    if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_avx512f)) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__avx512f_rational_6_4_div_u32);
      config->element_tile = 32;
    } else
  #endif
  #if XNN_ENABLE_F16C
    if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__f16c_rational_6_4_div_u16);
      config->element_tile = 16;
    } else
  #endif
  {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__scalar_rational_6_4_div_u4);
    config->element_tile = 4;
  }
#elif XNN_ARCH_WASMRELAXEDSIMDFP16
  config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vapproxgelu_ukernel__wasmrelaxedsimd_rational_6_4_div_u16);
  config->element_tile = 16;
#elif XNN_ARCH_WASMRELAXEDSIMD
  config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__wasmrelaxedsimd_rational_6_4_div_u16);
  config->element_tile = 16;
#elif (XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vapproxgelu_ukernel__rvvfp16arith_rational_6_4_div_u4v);
    config->element_tile = 4 * hardware_config->vlenb / sizeof(xnn_float16);
  } else {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__scalar_rational_6_4_div_u4);
    config->element_tile = 4;
  }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__hvx_rational_6_4_div_u128);
    config->element_tile = 128;
  } else {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__scalar_rational_6_4_div_u4);
    config->element_tile = 4;
  }
#else
  config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vapproxgelu_ukernel__scalar_rational_6_4_div_u4);
  config->element_tile = 4;
#endif
}

static void init_f16_approxgelu_config(void) {
  init_f16_approxgelu_config_impl(&f16_approxgelu_config[default_config], false);
  init_f16_approxgelu_config_impl(&f16_approxgelu_config[consistent_config], true);
}

static void init_f16_clamp_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vclamp_ukernel__neonfp16arith_u16);
      f16_clamp_config.element_tile = 16;
      f16_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_clamp_scalar_params;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vclamp_ukernel__neonfp16arith_u16);
      f16_clamp_config.element_tile = 16;
      f16_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_clamp_scalar_params;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vclamp_ukernel__f16c_u16);
        f16_clamp_config.element_tile = 16;
        f16_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_clamp_scalar_params;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vclamp_ukernel__rvvfp16arith_u8v);
      f16_clamp_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_clamp_scalar_params;
    }
  #endif
}

static void init_f16_cosine_config(void) {
#if (XNN_ARCH_ARM && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ENABLE_ARM_FP16_SCALAR) || \
    (XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vcos_ukernel__neonfp16arith_poly_3_u16);
    f16_cosine_config.element_tile = 16;
  } else if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16) {
    f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__neonfp16_poly_3_u8);
    f16_cosine_config.element_tile = 8;
  } else {
    f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__scalar_poly_3_u4);
    f16_cosine_config.element_tile = 4;
  }
#elif XNN_ARCH_X86 || XNN_ARCH_X86_64
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ENABLE_AVX512FP16
    if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
      f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vcos_ukernel__avx512fp16_poly_3_u64);
      f16_cosine_config.element_tile = 64;
    } else
  #endif
  #if XNN_ENABLE_AVX512F
    if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
      f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__avx512f_poly_3_u32);
      f16_cosine_config.element_tile = 32;
    } else
  #endif
  #if XNN_ENABLE_F16C
    if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
      f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__f16c_poly_3_u16);
      f16_cosine_config.element_tile = 16;
    } else
  #endif
  {
    f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__scalar_poly_3_u4);
    f16_cosine_config.element_tile = 4;
  }
#elif XNN_ARCH_WASMRELAXEDSIMDFP16
  f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vcos_ukernel__wasmrelaxedsimd_poly_3_u16);
  f16_cosine_config.element_tile = 16;
#elif XNN_ARCH_WASMRELAXEDSIMD
  f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__wasmrelaxedsimd_poly_3_u8);
  f16_cosine_config.element_tile = 8;
#elif (XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
    f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vcos_ukernel__rvvfp16arith_poly_3_u4v);
    f16_cosine_config.element_tile = 4 * hardware_config->vlenb / sizeof(xnn_float16);
  } else {
    f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__scalar_poly_3_u4);
    f16_cosine_config.element_tile = 4;
  }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__hvx_poly_3_u64);
    f16_cosine_config.element_tile = 64;
  } else {
    f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__scalar_poly_3_u4);
    f16_cosine_config.element_tile = 4;
  }
#else
  f16_cosine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vcos_ukernel__scalar_poly_3_u4);
  f16_cosine_config.element_tile = 4;
#endif
}

static void init_f16_elu_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_velu_ukernel__neonfp16arith_rr1_p3_u16);
      f16_elu_config.element_tile = 16;
      f16_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_elu_scalar_params;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_velu_ukernel__neonfp16arith_rr1_p3_u16);
      f16_elu_config.element_tile = 16;
      f16_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_elu_scalar_params;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        f16_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_velu_ukernel__avx2_rr1_p3_u16);
        f16_elu_config.element_tile = 16;
        f16_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_elu_scalar_params;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_velu_ukernel__rvvfp16arith_rr1_p3_u2v);
      f16_elu_config.element_tile = 2 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_elu_scalar_params;
    }
  #endif
}

static void init_f16_exp_config(void) {
#if (XNN_ARCH_ARM && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ENABLE_ARM_FP16_SCALAR) || \
    (XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vexp_ukernel__neonfp16arith_poly_3_u32);
    f16_exp_config.element_tile = 32;
  } else if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16) {
    f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__neonfp16_poly_3_u16);
    f16_exp_config.element_tile = 16;
  } else {
    f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__scalar_poly_3_u4);
    f16_exp_config.element_tile = 4;
  }
#elif XNN_ARCH_X86 || XNN_ARCH_X86_64
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ENABLE_AVX512FP16
    if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
      f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vexp_ukernel__avx512fp16_poly_3_u128);
      f16_exp_config.element_tile = 128;
    } else
  #endif
  #if XNN_ENABLE_AVX512F
    if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
      f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__avx512f_poly_3_u64);
      f16_exp_config.element_tile = 64;
    } else
  #endif
  #if XNN_ENABLE_F16C
    if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
      f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__f16c_poly_3_u32);
      f16_exp_config.element_tile = 32;
    } else
  #endif
  {
    f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__scalar_poly_3_u4);
    f16_exp_config.element_tile = 4;
  }
#elif XNN_ARCH_WASMRELAXEDSIMDFP16
  f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vexp_ukernel__wasmrelaxedsimd_poly_3_u32);
  f16_exp_config.element_tile = 32;
#elif XNN_ARCH_WASMRELAXEDSIMD
  f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__wasmrelaxedsimd_poly_3_u16);
  f16_exp_config.element_tile = 16;
#elif (XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
    f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vexp_ukernel__rvvfp16arith_poly_3_u8v);
    f16_exp_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
  } else {
    f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__scalar_poly_3_u4);
    f16_exp_config.element_tile = 4;
  }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__hvx_poly_3_u128);
    f16_exp_config.element_tile = 128;
  } else {
    f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__scalar_poly_3_u4);
    f16_exp_config.element_tile = 4;
  }
#else
  f16_exp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vexp_ukernel__scalar_poly_3_u4);
  f16_exp_config.element_tile = 4;
#endif
}

static void init_f16_gelu_config(void) {
#if (XNN_ARCH_ARM && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ENABLE_ARM_FP16_SCALAR) || \
    (XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    f16_gelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vgelu_ukernel__neonfp16arith_rational_6_4_div_u16);
    f16_gelu_config.element_tile = 16;
  }
#elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
    f16_gelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vgelu_ukernel__rvvfp16arith_rational_6_4_div_u2v);
    f16_gelu_config.element_tile = 2 * hardware_config->vlenb / sizeof(xnn_float16);
  } else {
    f16_gelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vgelu_ukernel__scalar_rational_6_4_div_u4);
    f16_gelu_config.element_tile = 4;
  }
#else
  f16_gelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vgelu_ukernel__scalar_rational_6_4_div_u4);
  f16_gelu_config.element_tile = 4;
#endif
}

static void init_f16_hswish_config(void) {
  f16_hswish_config.ukernel = NULL;
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_hswish_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vhswish_ukernel__neonfp16arith_u16);
      f16_hswish_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_hswish_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vhswish_ukernel__neonfp16arith_u16);
      f16_hswish_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_hswish_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vhswish_ukernel__f16c_u16);
        f16_hswish_config.element_tile = 16;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_hswish_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vhswish_ukernel__rvvfp16arith_u8v);
      f16_hswish_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #elif XNN_ARCH_WASMRELAXEDSIMDFP16
    f16_hswish_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vhswish_ukernel__wasmrelaxedsimdfp16_u8);
    f16_hswish_config.element_tile = 8;
  #elif XNN_ARCH_WASMRELAXEDSIMD
    f16_hswish_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vhswish_ukernel__wasmrelaxedsimd_u8);
    f16_hswish_config.element_tile = 8;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f16_hswish_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vhswish_ukernel__hvx_u128);
      f16_hswish_config.element_tile = 128;
    }
  #endif
  if (f16_hswish_config.ukernel == NULL) {
    f16_hswish_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vhswish_ukernel__scalar_u1);
    f16_hswish_config.element_tile = 1;
  }
}

static void init_f16_log_config(void) {
#if (XNN_ARCH_ARM && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ENABLE_ARM_FP16_SCALAR) || \
    (XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vlog_ukernel__neonfp16arith_rational_1_3_div_u16);
    f16_log_config.element_tile = 16;
  } else if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16) {
    f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__neonfp16_rational_1_3_div_u16);
    f16_log_config.element_tile = 16;
  } else {
    f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__scalar_rational_1_3_div_u4);
    f16_log_config.element_tile = 4;
  }
#elif XNN_ARCH_X86 || XNN_ARCH_X86_64
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ENABLE_AVX512FP16
    if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
      f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vlog_ukernel__avx512fp16_rational_1_3_div_u32);
      f16_log_config.element_tile = 32;
    } else
  #endif
  #if XNN_ENABLE_AVX512F
    if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
      f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__avx512f_rational_1_3_div_u32);
      f16_log_config.element_tile = 32;
    } else
  #endif
  #if XNN_ENABLE_F16C
    if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
      f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__f16c_rational_1_3_div_u16);
      f16_log_config.element_tile = 16;
    } else
  #endif
  {
    f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__scalar_rational_1_3_div_u4);
    f16_log_config.element_tile = 4;
  }
#elif XNN_ARCH_WASMRELAXEDSIMDFP16
  f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vlog_ukernel__wasmrelaxedsimd_rational_1_3_div_u16);
  f16_log_config.element_tile = 16;
#elif XNN_ARCH_WASMRELAXEDSIMD
  f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__wasmrelaxedsimd_rational_1_3_div_u16);
  f16_log_config.element_tile = 16;
#elif (XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
    f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vlog_ukernel__rvvfp16arith_rational_1_3_div_u8v);
    f16_log_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
  } else {
    f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__scalar_rational_1_3_div_u4);
    f16_log_config.element_tile = 4;
  }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__hvx_rational_1_3_div_u128);
    f16_log_config.element_tile = 128;
  } else {
    f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__scalar_rational_1_3_div_u4);
    f16_log_config.element_tile = 4;
  }
#else
  f16_log_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vlog_ukernel__scalar_rational_1_3_div_u4);
  f16_log_config.element_tile = 4;
#endif
}


static void init_f16_lrelu_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vlrelu_ukernel__neonfp16arith_u16);
      f16_lrelu_config.element_tile = 16;
      f16_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_lrelu_scalar_params;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vlrelu_ukernel__neonfp16arith_u16);
      f16_lrelu_config.element_tile = 16;
      f16_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_lrelu_scalar_params;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vlrelu_ukernel__f16c_u16);
        f16_lrelu_config.element_tile = 16;
        f16_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_lrelu_scalar_params;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vlrelu_ukernel__rvvfp16arith_u8v);
      f16_lrelu_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_lrelu_scalar_params;
    }
  #endif
}

static void init_f16_neg_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vneg_ukernel__neonfp16arith_u16);
      f16_neg_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vneg_ukernel__neonfp16arith_u16);
      f16_neg_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f16_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vneg_ukernel__sse2_u16);
        f16_neg_config.element_tile = 16;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vneg_ukernel__rvvfp16arith_u8v);
      f16_neg_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_rndd_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndd_ukernel__neonfp16arith_u16);
      f16_rndd_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndd_ukernel__neonfp16arith_u16);
      f16_rndd_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndd_ukernel__f16c_u16);
        f16_rndd_config.element_tile = 16;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndd_ukernel__rvvfp16arith_u8v);
      f16_rndd_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_rndne_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndne_ukernel__neonfp16arith_u16);
      f16_rndne_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndne_ukernel__neonfp16arith_u16);
      f16_rndne_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndne_ukernel__f16c_u16);
        f16_rndne_config.element_tile = 16;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndne_ukernel__rvvfp16arith_u8v);
      f16_rndne_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_rndu_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndu_ukernel__neonfp16arith_u16);
      f16_rndu_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndu_ukernel__neonfp16arith_u16);
      f16_rndu_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndu_ukernel__f16c_u16);
        f16_rndu_config.element_tile = 16;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndu_ukernel__rvvfp16arith_u8v);
      f16_rndu_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_rndz_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndz_ukernel__neonfp16arith_u16);
      f16_rndz_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndz_ukernel__neonfp16arith_u16);
      f16_rndz_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndz_ukernel__f16c_u16);
        f16_rndz_config.element_tile = 16;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrndz_ukernel__rvvfp16arith_u8v);
      f16_rndz_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_rsqrt_config_impl(
    struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  *config = (struct xnn_unary_elementwise_config){0};
  (void) consistent_arithmetic;
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrsqrt_ukernel__neonfp16arith_rsqrt_u16);
      config->element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrsqrt_ukernel__neonfp16arith_rsqrt_u16);
      config->element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_f16c)) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrsqrt_ukernel__f16c_rsqrt_u32);
        config->element_tile = 32;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vrsqrt_ukernel__rvvfp16arith_rsqrt_u4v);
      config->element_tile = 4 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_rsqrt_config(void) {
  init_f16_rsqrt_config_impl(&f16_rsqrt_config[default_config], false);
  init_f16_rsqrt_config_impl(&f16_rsqrt_config[consistent_config], true);
}

static void init_f16_sigmoid_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_sigmoid_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsigmoid_ukernel__neonfp16arith_rr2_p2_nr1recps_u16);
      f16_sigmoid_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_sigmoid_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsigmoid_ukernel__neonfp16arith_rr2_p2_nr1fma_u32);
      f16_sigmoid_config.element_tile = 32;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        f16_sigmoid_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsigmoid_ukernel__avx2_rr1_p2_rcp_u32);
        f16_sigmoid_config.element_tile = 32;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_sigmoid_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsigmoid_ukernel__rvvfp16arith_rr2_p2_u2v);
      f16_sigmoid_config.element_tile = 2 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_sine_config(void) {
#if (XNN_ARCH_ARM && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ENABLE_ARM_FP16_SCALAR) || \
    (XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsin_ukernel__neonfp16arith_poly_3_u16);
    f16_sine_config.element_tile = 16;
  } else if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16) {
    f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__neonfp16_poly_3_u8);
    f16_sine_config.element_tile = 8;
  } else {
    f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__scalar_poly_3_u4);
    f16_sine_config.element_tile = 4;
  }
#elif XNN_ARCH_X86 || XNN_ARCH_X86_64
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ENABLE_AVX512FP16
    if (hardware_config->arch_flags & xnn_arch_x86_avx512fp16) {
      f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsin_ukernel__avx512fp16_poly_3_u64);
      f16_sine_config.element_tile = 64;
    } else
  #endif
  #if XNN_ENABLE_AVX512F
    if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
      f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__avx512f_poly_3_u32);
      f16_sine_config.element_tile = 32;
    } else
  #endif
  #if XNN_ENABLE_F16C
    if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
      f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__f16c_poly_3_u16);
      f16_sine_config.element_tile = 16;
    } else
  #endif
  {
    f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__scalar_poly_3_u4);
    f16_sine_config.element_tile = 4;
  }
#elif XNN_ARCH_WASMRELAXEDSIMDFP16
  f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsin_ukernel__wasmrelaxedsimd_poly_3_u16);
  f16_sine_config.element_tile = 16;
#elif XNN_ARCH_WASMRELAXEDSIMD
  f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__wasmrelaxedsimd_poly_3_u8);
  f16_sine_config.element_tile = 8;
#elif (XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
    f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsin_ukernel__rvvfp16arith_poly_3_u4v);
    f16_sine_config.element_tile = 4 * hardware_config->vlenb / sizeof(xnn_float16);
  } else {
    f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__scalar_poly_3_u4);
    f16_sine_config.element_tile = 4;
  }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__hvx_poly_3_u64);
    f16_sine_config.element_tile = 64;
  } else {
    f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__scalar_poly_3_u4);
    f16_sine_config.element_tile = 4;
  }
#else
  f16_sine_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vsin_ukernel__scalar_poly_3_u4);
  f16_sine_config.element_tile = 4;
#endif
}

static void init_f16_sqr_config(void) {
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqr_ukernel__neonfp16arith_u16);
      f16_sqr_config.element_tile = 16;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      f16_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqr_ukernel__neonfp16arith_u16);
      f16_sqr_config.element_tile = 16;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqr_ukernel__f16c_u16);
        f16_sqr_config.element_tile = 16;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqr_ukernel__rvvfp16arith_u8v);
      f16_sqr_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    }
  #endif
}

static void init_f16_sqrt_config_impl(
    struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  *config = (struct xnn_unary_elementwise_config){0};
  (void) consistent_arithmetic;
  #if XNN_ENABLE_ARM_FP16_SCALAR && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__neonfp16arith_nr1fma1adj_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__scalar_sqrt_u4);
      config->element_tile = 4;
    }
  #elif XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__aarch64_neonfp16arith_sqrt_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__scalar_sqrt_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_F16C
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_f16c)) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__f16c_rsqrt_u32);
        config->element_tile = 32;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__scalar_sqrt_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_WASMRELAXEDSIMDFP16
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__wasmrelaxedsimd_sqrt_u32);
    config->element_tile = 32;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__rvvfp16arith_sqrt_u8v);
      config->element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__scalar_sqrt_u4);
      config->element_tile = 4;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vsqrt_ukernel__scalar_sqrt_u4);
    config->element_tile = 4;
  #endif
}

static void init_f16_sqrt_config(void) {
  init_f16_sqrt_config_impl(&f16_sqrt_config[default_config], false);
  init_f16_sqrt_config_impl(&f16_sqrt_config[consistent_config], true);
}

static void init_f16_tanh_config_impl(
    struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  *config = (struct xnn_unary_elementwise_config){0};
  (void) consistent_arithmetic;
#if (XNN_ARCH_ARM && XNN_ENABLE_ARM_FP16_VECTOR && XNN_ENABLE_ARM_FP16_SCALAR) || \
    (XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vtanh_ukernel__neonfp16arith_rational_5_4_div_u32);
    config->element_tile = 32;
  } else if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__neonfp16_rational_5_4_div_u16);
    config->element_tile = 16;
  } else {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__scalar_rational_5_4_div_u4);
    config->element_tile = 4;
  }
#elif XNN_ARCH_X86 || XNN_ARCH_X86_64
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void) hardware_config;  // May be unused.
  #if XNN_ENABLE_AVX512FP16
    if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_avx512fp16)) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vtanh_ukernel__avx512fp16_rational_5_4_div_u128);
      config->element_tile = 128;
    } else
  #endif
  #if XNN_ENABLE_AVX512F
    if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_avx512f)) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__avx512f_rational_5_4_div_u64);
      config->element_tile = 64;
    } else
  #endif
  #if XNN_ENABLE_F16C
    if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__f16c_rational_5_4_div_u32);
      config->element_tile = 32;
    } else
  #endif
  {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__scalar_rational_5_4_div_u4);
    config->element_tile = 4;
  }
#elif XNN_ARCH_WASMRELAXEDSIMDFP16
  config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vtanh_ukernel__wasmrelaxedsimd_rational_5_4_div_u32);
  config->element_tile = 32;
#elif XNN_ARCH_WASMRELAXEDSIMD
  config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__wasmrelaxedsimd_rational_5_4_div_u16);
  config->element_tile = 16;
#elif (XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR)
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_vtanh_ukernel__rvvfp16arith_rational_5_4_div_u8v);
    config->element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
  } else {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__scalar_rational_5_4_div_u4);
    config->element_tile = 4;
  }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__hvx_rational_5_4_div_u128);
    config->element_tile = 128;
  } else {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__scalar_rational_5_4_div_u4);
    config->element_tile = 4;
  }
#else
  config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32acc_vtanh_ukernel__scalar_rational_5_4_div_u4);
  config->element_tile = 4;
#endif
}

static void init_f16_tanh_config(void) {
  init_f16_tanh_config_impl(&f16_tanh_config[default_config], false);
  init_f16_tanh_config_impl(&f16_tanh_config[consistent_config], true);
}

static void init_bf16_to_qs8_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if ((hardware_config->arch_flags & xnn_arch_arm_neon) &&
        (hardware_config->arch_flags & xnn_arch_arm_neon_v8)) {
      bf16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qs8_vcvt_ukernel__neonv8_u32);
      bf16_to_qs8_cvt_config.element_tile = 32;
      bf16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qs8_cvt_scalar_params;
    } else {
      bf16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qs8_vcvt_ukernel__scalar_imagic_u4);
      bf16_to_qs8_cvt_config.element_tile = 4;
      bf16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qs8_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    bf16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qs8_vcvt_ukernel__neonv8_u32);
    bf16_to_qs8_cvt_config.element_tile = 32;
    bf16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qs8_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        bf16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qs8_vcvt_ukernel__avx512skx_u128);
        bf16_to_qs8_cvt_config.element_tile = 128;
        bf16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qs8_cvt_scalar_params;
      } else
    #endif
    {
      bf16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qs8_vcvt_ukernel__scalar_imagic_u4);
      bf16_to_qs8_cvt_config.element_tile = 4;
      bf16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qs8_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    bf16_to_qs8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_qs8_vcvt_ukernel__hvx_u128);
    bf16_to_qs8_cvt_config.element_tile = 128;
    bf16_to_qs8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_bf16_qs8_cvt_scalar_params;
  } else {
    bf16_to_qs8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_qs8_vcvt_ukernel__scalar_imagic_u4);
    bf16_to_qs8_cvt_config.element_tile = 4;
    bf16_to_qs8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_bf16_qs8_cvt_scalar_params;
  }
#else
  bf16_to_qs8_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_qs8_vcvt_ukernel__scalar_imagic_u4);
  bf16_to_qs8_cvt_config.element_tile = 4;
  bf16_to_qs8_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_bf16_qs8_cvt_scalar_params;
#endif
}

static void init_bf16_to_qu8_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if ((hardware_config->arch_flags & xnn_arch_arm_neon) &&
        (hardware_config->arch_flags & xnn_arch_arm_neon_v8)) {
      bf16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qu8_vcvt_ukernel__neonv8_u32);
      bf16_to_qu8_cvt_config.element_tile = 32;
      bf16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qu8_cvt_scalar_params;
    } else {
      bf16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qu8_vcvt_ukernel__scalar_imagic_u4);
      bf16_to_qu8_cvt_config.element_tile = 4;
      bf16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qu8_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    bf16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qu8_vcvt_ukernel__neonv8_u32);
    bf16_to_qu8_cvt_config.element_tile = 32;
    bf16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qu8_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        bf16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qu8_vcvt_ukernel__avx512skx_u128);
        bf16_to_qu8_cvt_config.element_tile = 128;
        bf16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qu8_cvt_scalar_params;
      } else
    #endif
    {
      bf16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_bf16_qu8_vcvt_ukernel__scalar_imagic_u4);
      bf16_to_qu8_cvt_config.element_tile = 4;
      bf16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_bf16_qu8_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    bf16_to_qu8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_qu8_vcvt_ukernel__hvx_u128);
    bf16_to_qu8_cvt_config.element_tile = 128;
    bf16_to_qu8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_bf16_qu8_cvt_scalar_params;
  } else {
    bf16_to_qu8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_bf16_qu8_vcvt_ukernel__scalar_imagic_u4);
    bf16_to_qu8_cvt_config.element_tile = 4;
    bf16_to_qu8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_bf16_qu8_cvt_scalar_params;
  }
#else
  bf16_to_qu8_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_bf16_qu8_vcvt_ukernel__scalar_imagic_u4);
  bf16_to_qu8_cvt_config.element_tile = 4;
  bf16_to_qu8_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_bf16_qu8_cvt_scalar_params;
#endif
}

static void init_f16_to_f32_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16) {
        f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__neonfp16_u16);
        f16_to_f32_cvt_config.element_tile = 16;
      } else {
        f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__neon_int16_u16);
        f16_to_f32_cvt_config.element_tile = 16;
      }
    } else {
      f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__scalar_u4);
      f16_to_f32_cvt_config.element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__neonfp16_u16);
    f16_to_f32_cvt_config.element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__avx512skx_u16);
        f16_to_f32_cvt_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__f16c_u16);
        f16_to_f32_cvt_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__avx_int16_u16);
        f16_to_f32_cvt_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__sse41_int16_u16);
        f16_to_f32_cvt_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__sse2_int16_u32);
        f16_to_f32_cvt_config.element_tile = 32;
      } else
    #endif
    {
      f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__scalar_u4);
      f16_to_f32_cvt_config.element_tile = 4;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    #if XNN_ARCH_WASMRELAXEDSIMD
      f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__wasmrelaxedsimd_int16_u16);
      f16_to_f32_cvt_config.element_tile = 16;
    #else
      f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__wasmsimd_int16_u16);
      f16_to_f32_cvt_config.element_tile = 16;
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__rvvfp16arith_u4v);
      f16_to_f32_cvt_config.element_tile = 4 * hardware_config->vlenb / sizeof(xnn_float16);
    } else {
      f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__scalar_u4);
      f16_to_f32_cvt_config.element_tile = 4;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__hvx_u128);
      f16_to_f32_cvt_config.element_tile = 128;
    } else {
      f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__scalar_u4);
      f16_to_f32_cvt_config.element_tile = 4;
    }
  #else
    f16_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_f32_vcvt_ukernel__scalar_u4);
    f16_to_f32_cvt_config.element_tile = 4;
  #endif
}

static void init_f16_to_qu8_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if ((hardware_config->arch_flags & xnn_arch_arm_neon) &&
        (hardware_config->arch_flags & xnn_arch_arm_neon_v8)) {
      f16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__neonv8_u32);
      f16_to_qu8_cvt_config.element_tile = 32;
      f16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qu8_cvt_scalar_params;
    } else {
      f16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__scalar_imagic_u4);
      f16_to_qu8_cvt_config.element_tile = 4;
      f16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qu8_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    f16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__neonv8_u32);
    f16_to_qu8_cvt_config.element_tile = 32;
    f16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qu8_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        f16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__avx512skx_u128);
        f16_to_qu8_cvt_config.element_tile = 128;
        f16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qu8_cvt_scalar_params;
      } else
    #endif
    {
      f16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__scalar_imagic_u4);
      f16_to_qu8_cvt_config.element_tile = 4;
      f16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qu8_cvt_scalar_params;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__rvvfp16arith_u8v);
      f16_to_qu8_cvt_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qu8_cvt_scalar_params;
    } else {
      f16_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__scalar_imagic_u4);
      f16_to_qu8_cvt_config.element_tile = 4;
      f16_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qu8_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f16_to_qu8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__hvx_u128);
    f16_to_qu8_cvt_config.element_tile = 128;
    f16_to_qu8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_f16_qu8_cvt_scalar_params;
  } else {
    f16_to_qu8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__scalar_imagic_u4);
    f16_to_qu8_cvt_config.element_tile = 4;
    f16_to_qu8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_f16_qu8_cvt_scalar_params;
  }
#else
  f16_to_qu8_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_f16_qu8_vcvt_ukernel__scalar_imagic_u4);
  f16_to_qu8_cvt_config.element_tile = 4;
  f16_to_qu8_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_f16_qu8_cvt_scalar_params;
#endif
}

static void init_f16_to_qs8_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_ARM_FP16_VECTOR
      if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
        f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__neonfp16arith_u32);
        f16_to_qs8_cvt_config.element_tile = 32;
        f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
      } else
    #endif
      if ((hardware_config->arch_flags & xnn_arch_arm_neon) &&
          (hardware_config->arch_flags & xnn_arch_arm_neon_v8)) {
        f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__neonv8_u32);
        f16_to_qs8_cvt_config.element_tile = 32;
        f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
      } else {
        f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__scalar_imagic_u4);
        f16_to_qs8_cvt_config.element_tile = 4;
        f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
      }
  #elif XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_ARM_FP16_VECTOR
      if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
        f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__neonfp16arith_u32);
        f16_to_qs8_cvt_config.element_tile = 32;
        f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
      } else
    #endif
      {
        f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__neonv8_u32);
        f16_to_qs8_cvt_config.element_tile = 32;
        f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
      }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__avx512skx_u128);
        f16_to_qs8_cvt_config.element_tile = 128;
        f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
      } else
    #endif
    {
      f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__scalar_imagic_u4);
      f16_to_qs8_cvt_config.element_tile = 4;
      f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__rvvfp16arith_u8v);
      f16_to_qs8_cvt_config.element_tile = 8 * hardware_config->vlenb / sizeof(xnn_float16);
      f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
    } else {
      f16_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__scalar_imagic_u4);
      f16_to_qs8_cvt_config.element_tile = 4;
      f16_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f16_qs8_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f16_to_qs8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__hvx_u128);
    f16_to_qs8_cvt_config.element_tile = 128;
    f16_to_qs8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_f16_qs8_cvt_scalar_params;
  } else {
    f16_to_qs8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__scalar_imagic_u4);
    f16_to_qs8_cvt_config.element_tile = 4;
    f16_to_qs8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_f16_qs8_cvt_scalar_params;
  }
#else
  f16_to_qs8_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_f16_qs8_vcvt_ukernel__scalar_imagic_u4);
  f16_to_qs8_cvt_config.element_tile = 4;
  f16_to_qs8_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_f16_qs8_cvt_scalar_params;
#endif
}

static void init_f32_abs_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__neon_u8);
      f32_abs_config.element_tile = 8;
    } else {
      f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__scalar_u4);
      f32_abs_config.element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__neon_u8);
    f32_abs_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__avx512f_u16);
        f32_abs_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__avx_u16);
        f32_abs_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__sse2_u8);
        f32_abs_config.element_tile = 8;
      } else
    #endif
    {
      f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__scalar_u4);
      f32_abs_config.element_tile = 4;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__wasmsimd_u8);
    f32_abs_config.element_tile = 8;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__rvv_u8v);
      f32_abs_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__scalar_u4);
      f32_abs_config.element_tile = 4;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__hvx_u128);
      f32_abs_config.element_tile = 128;
    }
  #else
    f32_abs_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vabs_ukernel__scalar_u4);
    f32_abs_config.element_tile = 4;
  #endif
}

static void init_f32_approxgelu_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__neon_rational_12_10_div_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__scalar_rational_12_10_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__neon_rational_12_10_div_u8);
    config->element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__avx512f_rational_12_10_div_u32);
        config->element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__fma3_rational_12_10_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (!consistent_arithmetic && hardware_config->arch_flags & xnn_arch_x86_avx) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__avx_rational_12_10_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__sse2_rational_12_10_div_u12);
          config->element_tile = 12;
      } else if (consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__sse2fma_rational_12_10_div_u8);
          config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__scalar_rational_12_10_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__wasmsimd_rational_12_10_div_u12);
    config->element_tile = 12;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__hvx_rational_12_10_div_u128);
      config->element_tile = 128;
    }
  #elif XNN_ARCH_RISCV
    #if XNN_ENABLE_RISCV_VECTOR
      const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
      assert(hardware_config != NULL);
      if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__rvv_rational_12_10_div_u4v);
        config->element_tile = 4 * hardware_config->vlenb / sizeof(float);
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__scalar_rational_12_10_div_u1);
      config->element_tile = 1;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vapproxgelu_ukernel__scalar_rational_12_10_div_u1);
    config->element_tile = 1;
  #endif
}

static void init_f32_approxgelu_config() {
  init_f32_approxgelu_config_impl(&f32_approxgelu_config[default_config], false);
  init_f32_approxgelu_config_impl(&f32_approxgelu_config[consistent_config], true);
}

static void init_f32_clamp_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__neon_u16);
      f32_clamp_config.element_tile = 16;
      f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
    } else {
      f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__scalar_u4);
      f32_clamp_config.element_tile = 4;
      f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__neon_u16);
    f32_clamp_config.element_tile = 16;
    f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__avx512f_u32);
        f32_clamp_config.element_tile = 32;
        f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__avx_u16);
        f32_clamp_config.element_tile = 16;
        f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__sse2_u8);
        f32_clamp_config.element_tile = 8;
        f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
      } else
    #endif
    {
      f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__scalar_u4);
      f32_clamp_config.element_tile = 4;
      f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
    }
  #elif XNN_ARCH_WASMRELAXEDSIMD
    f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__wasmrelaxedsimd_u8);
    f32_clamp_config.element_tile = 8;
    f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
  #elif XNN_ARCH_WASMSIMD
    f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__wasmsimd_u8);
    f32_clamp_config.element_tile = 8;
    f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__rvv_u8v);
      f32_clamp_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
      f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
    } else {
      f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__scalar_u4);
      f32_clamp_config.element_tile = 4;
      f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__hvx_u128);
      f32_clamp_config.element_tile = 128;
      f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
    }
  #else
    f32_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vclamp_ukernel__scalar_u4);
    f32_clamp_config.element_tile = 4;
    f32_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_clamp_scalar_params;
  #endif
}

static void init_f32_cosine_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__neon_rational_5_4_div_u16);
      config->element_tile = 16;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__scalar_rational_5_4_div_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__neon_rational_5_4_div_u16);
    config->element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__avx512f_rational_5_4_div_u32);
        config->element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__fma3_rational_5_4_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (!consistent_arithmetic && hardware_config->arch_flags & xnn_arch_x86_avx) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__avx_rational_5_4_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__sse2_rational_5_4_div_u8);
          config->element_tile = 8;
      } else if (consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__sse2fma_rational_5_4_div_u8);
          config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__scalar_rational_5_4_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->is_x86) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__wasmsimd_rational_5_4_div_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__wasmsimd_rational_5_4_div_u16);
      config->element_tile = 16;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__hvx_rational_5_4_div_u128);
      config->element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__rvv_rational_5_4_div_u8v);
      config->element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__scalar_rational_5_4_div_u1);
      config->element_tile = 1;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vcos_ukernel__scalar_rational_5_4_div_u1);
    config->element_tile = 1;
  #endif
}

static void init_f32_cosine_config() {
  init_f32_cosine_config_impl(&f32_cosine_config[default_config], false);
  init_f32_cosine_config_impl(&f32_cosine_config[consistent_config], true);
}

static void init_f32_elu_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_fma) {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__neonfma_rr1_p6_u8);
        f32_elu_config.element_tile = 8;
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      } else {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__neon_rr2_lut16_p3_u8);
        f32_elu_config.element_tile = 8;
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      }
    } else {
      f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__scalar_rr2_lut16_p3_u4);
      f32_elu_config.element_tile = 4;
      f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__neonfma_rr1_p6_u16);
    f32_elu_config.element_tile = 16;
    f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__avx512f_rr1_p6_u64);
        f32_elu_config.element_tile = 64;
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__avx2_rr1_lut4_p4_perm_u32);
        f32_elu_config.element_tile = 32;
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__avx_rr2_lut4_p4_perm_u32);
        f32_elu_config.element_tile = 32;
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__sse2_rr2_lut16_p3_u12);
        f32_elu_config.element_tile = 12;
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      } else
    #endif
    {
      f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__scalar_rr2_lut16_p3_u4);
      f32_elu_config.element_tile = 4;
      f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    #if XNN_ARCH_WASMRELAXEDSIMD
      f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__wasmrelaxedsimd_fma_rr2_p6_u16);
      f32_elu_config.element_tile = 16;
      f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
    #else
      const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
      assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
      if (hardware_config->is_x86) {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__wasmsimd_x86_rr2_p6_u16);
        f32_elu_config.element_tile = 16;
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      } else {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__wasmsimd_arm_rr2_p6_u16);
        f32_elu_config.element_tile = 16;
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      }
    #endif
  #elif XNN_ARCH_RISCV
    #if XNN_ENABLE_RISCV_VECTOR
      const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
      assert(hardware_config != NULL);
      if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
        f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__rvv_rr2_p6_u4v);
        f32_elu_config.element_tile = 4 * hardware_config->vlenb / sizeof(float);
        f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
      } else
    #endif
    {
      f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__scalar_rr2_lut16_p3_u4);
      f32_elu_config.element_tile = 4;
      f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
    }
  #else
    f32_elu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_velu_ukernel__scalar_rr2_lut16_p3_u4);
    f32_elu_config.element_tile = 4;
    f32_elu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_elu_scalar_params;
  #endif
}

static void init_f32_gelu_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__neon_rational_12_10_div_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__scalar_rational_12_10_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__neon_rational_12_10_div_u8);
    config->element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__avx512f_rational_12_10_div_u32);
        config->element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__fma3_rational_12_10_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (!consistent_arithmetic && hardware_config->arch_flags & xnn_arch_x86_avx) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__avx_rational_12_10_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__sse2_rational_12_10_div_u12);
          config->element_tile = 12;
      } else if (consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__sse2fma_rational_12_10_div_u8);
          config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__scalar_rational_12_10_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__wasmsimd_rational_12_10_div_u12);
    config->element_tile = 12;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__hvx_rational_12_10_div_u128);
      config->element_tile = 128;
    }
  #elif XNN_ARCH_RISCV
    #if XNN_ENABLE_RISCV_VECTOR
      const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
      assert(hardware_config != NULL);
      if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__rvv_rational_12_10_div_u4v);
        config->element_tile = 4 * hardware_config->vlenb / sizeof(float);
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__scalar_rational_12_10_div_u1);
      config->element_tile = 1;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vgelu_ukernel__scalar_rational_12_10_div_u1);
    config->element_tile = 1;
  #endif
}

static void init_f32_gelu_config() {
  init_f32_gelu_config_impl(&f32_gelu_config[default_config], false);
  init_f32_gelu_config_impl(&f32_gelu_config[consistent_config], true);
}

static void init_f32_hswish_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__neon_u16);
      config->element_tile = 16;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__scalar_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__neon_u16);
    config->element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__avx512f_u32);
        config->element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__fma3_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (!consistent_arithmetic && hardware_config->arch_flags & xnn_arch_x86_avx) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__avx_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__sse2_u8);
          config->element_tile = 8;
      } else if (consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__sse2fma_u8);
          config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__scalar_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_WASMRELAXEDSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__wasmrelaxedsimd_u4);
    config->element_tile = 4;
  #elif XNN_ARCH_WASMSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__wasmsimd_u8);
    config->element_tile = 8;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__rvv_u4v);
      config->element_tile = 4 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__scalar_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__hvx_u128);
      config->element_tile = 128;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vhswish_ukernel__scalar_u4);
    config->element_tile = 4;
  #endif
}

static void init_f32_hswish_config() {
  init_f32_hswish_config_impl(&f32_hswish_config[default_config], false);
  init_f32_hswish_config_impl(&f32_hswish_config[consistent_config], true);
}

static void init_f32_exp_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_arm_neon) {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__neon_rational_3_2_div_u16);
    config->element_tile = 16;
  } else {
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__scalar_rational_3_2_div_u4);
    config->element_tile = 4;
  }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__neon_rational_3_2_div_u16);
    config->element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__avx512f_rational_3_2_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__fma3_rational_3_2_div_u32);
        config->element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (!consistent_arithmetic && hardware_config->arch_flags & xnn_arch_x86_avx) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__avx_rational_3_2_div_u24);
        config->element_tile = 24;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__sse2_rational_3_2_div_u16);
          config->element_tile = 16;
      } else if (consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__sse2fma_rational_3_2_div_u8);
          config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__scalar_rational_3_2_div_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__wasmsimd_rational_3_2_div_u12);
    config->element_tile = 12;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__hvx_rational_3_2_div_u128);
      config->element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__rvv_rational_3_2_div_u8v);
      config->element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__scalar_rational_3_2_div_u4);
      config->element_tile = 4;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vexp_ukernel__scalar_rational_3_2_div_u4);
    config->element_tile = 4;
  #endif
}

static void init_f32_exp_config() {
  init_f32_exp_config_impl(&f32_exp_config[default_config], false);
  init_f32_exp_config_impl(&f32_exp_config[consistent_config], true);
}

static void init_f32_log_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__neon_rational_3_3_div_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__scalar_rational_3_3_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__neon_rational_3_3_div_u8);
    config->element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__avx512f_rational_3_3_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__fma3_rational_3_3_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (!consistent_arithmetic && hardware_config->arch_flags & xnn_arch_x86_avx2) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__avx2_rational_3_3_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__sse2_rational_3_3_div_u8);
          config->element_tile = 8;
      } else if (consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__sse2fma_rational_3_3_div_u8);
          config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__scalar_rational_3_3_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__wasmsimd_rational_3_3_div_u8);
    config->element_tile = 8;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__hvx_rational_3_3_div_u128);
      config->element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__rvv_rational_3_3_div_u8v);
      config->element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__scalar_rational_3_3_div_u1);
      config->element_tile = 1;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlog_ukernel__scalar_rational_3_3_div_u1);
    config->element_tile = 1;
  #endif
}

static void init_f32_log_config() {
  init_f32_log_config_impl(&f32_log_config[default_config], false);
  init_f32_log_config_impl(&f32_log_config[consistent_config], true);
}

static void init_f32_lrelu_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__neon_u8);
      f32_lrelu_config.element_tile = 8;
      f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
    } else {
      f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__scalar_u4);
      f32_lrelu_config.element_tile = 4;
      f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__neon_u8);
    f32_lrelu_config.element_tile = 8;
    f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__avx512f_u16);
        f32_lrelu_config.element_tile = 16;
        f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__avx_u16);
        f32_lrelu_config.element_tile = 16;
        f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__sse41_u8);
        f32_lrelu_config.element_tile = 8;
        f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE
      if (hardware_config->arch_flags & xnn_arch_x86_sse) {
        f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__sse_u8);
        f32_lrelu_config.element_tile = 8;
        f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
      } else
    #endif
    {
      f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__scalar_u4);
      f32_lrelu_config.element_tile = 4;
      f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ARCH_WASMRELAXEDSIMD
      if (hardware_config->is_x86) {
        f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__wasmrelaxedsimd_iminmax_u4);
        f32_lrelu_config.element_tile = 4;
        f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
      } else {
        f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__wasmrelaxedsimd_laneselect_u4);
        f32_lrelu_config.element_tile = 4;
        f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
      }
    #else
      if (hardware_config->is_x86) {
        f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__wasmsimd_iminmax_u8);
        f32_lrelu_config.element_tile = 8;
        f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
      } else {
        f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__wasmsimd_laneselect_u8);
        f32_lrelu_config.element_tile = 8;
        f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__rvv_u4v);
      f32_lrelu_config.element_tile = 4 * hardware_config->vlenb / sizeof(float);
      f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
    } else {
      f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__scalar_u4);
      f32_lrelu_config.element_tile = 4;
      f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__hvx_u128);
      f32_lrelu_config.element_tile = 128;
      f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
    } else {
      f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__scalar_u4);
      f32_lrelu_config.element_tile = 4;
      f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
    }
  #else
    f32_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vlrelu_ukernel__scalar_u4);
    f32_lrelu_config.element_tile = 4;
    f32_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_lrelu_scalar_params;
  #endif
}

static void init_f32_neg_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__neon_u8);
      f32_neg_config.element_tile = 8;
    } else {
      f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__scalar_u4);
      f32_neg_config.element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__neon_u8);
    f32_neg_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__avx512f_u16);
        f32_neg_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__avx_u16);
        f32_neg_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__sse2_u8);
        f32_neg_config.element_tile = 8;
      } else
    #endif
    {
      f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__scalar_u4);
      f32_neg_config.element_tile = 4;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__wasmsimd_u8);
    f32_neg_config.element_tile = 8;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__rvv_u8v);
      f32_neg_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__scalar_u4);
      f32_neg_config.element_tile = 4;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__hvx_u128);
      f32_neg_config.element_tile = 128;
    }
  #else
    f32_neg_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vneg_ukernel__scalar_u4);
    f32_neg_config.element_tile = 4;
  #endif
}

static void init_f32_rndd_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_v8) {
        f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__neonv8_u8);
        f32_rndd_config.element_tile = 8;
      } else {
        f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__neon_u8);
        f32_rndd_config.element_tile = 8;
      }
    } else {
      f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__scalar_libm_u1);
      f32_rndd_config.element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__neonv8_u8);
    f32_rndd_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__avx512f_u16);
        f32_rndd_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__avx_u16);
        f32_rndd_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__sse41_u8);
        f32_rndd_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__sse2_u8);
        f32_rndd_config.element_tile = 8;
      } else
    #endif
    {
      f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__scalar_libm_u1);
      f32_rndd_config.element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__wasmsimd_u8);
    f32_rndd_config.element_tile = 8;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__hvx_u128);
      f32_rndd_config.element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__rvv_u4v);
      f32_rndd_config.element_tile = 4 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__scalar_libm_u1);
      f32_rndd_config.element_tile = 1;
    }
  #else
    f32_rndd_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndd_ukernel__scalar_libm_u1);
    f32_rndd_config.element_tile = 1;
  #endif
}

static void init_f32_rndne_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_v8) {
        f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__neonv8_u8);
        f32_rndne_config.element_tile = 8;
      } else {
        f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__neon_u8);
        f32_rndne_config.element_tile = 8;
      }
    } else {
      f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__scalar_libm_u1);
      f32_rndne_config.element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__neonv8_u8);
    f32_rndne_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__avx512f_u16);
        f32_rndne_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
            f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__avx_u16);
            f32_rndne_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__sse41_u8);
        f32_rndne_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__sse2_u8);
        f32_rndne_config.element_tile = 8;
      } else
    #endif
    {
      f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__scalar_libm_u1);
      f32_rndne_config.element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__wasmsimd_u8);
    f32_rndne_config.element_tile = 8;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__hvx_u128);
      f32_rndne_config.element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__rvv_u4v);
      f32_rndne_config.element_tile = 4 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__scalar_libm_u1);
      f32_rndne_config.element_tile = 1;
    }
  #else
    f32_rndne_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndne_ukernel__scalar_libm_u1);
    f32_rndne_config.element_tile = 1;
  #endif
}

static void init_f32_rndu_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_v8) {
        f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__neonv8_u8);
        f32_rndu_config.element_tile = 8;
      } else {
        f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__neon_u8);
        f32_rndu_config.element_tile = 8;
      }
    } else {
      f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__scalar_libm_u1);
      f32_rndu_config.element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__neonv8_u8);
    f32_rndu_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__avx512f_u16);
        f32_rndu_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__avx_u16);
        f32_rndu_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__sse41_u8);
        f32_rndu_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__sse2_u8);
        f32_rndu_config.element_tile = 8;
      } else
    #endif
    {
      f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__scalar_libm_u1);
      f32_rndu_config.element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__wasmsimd_u8);
    f32_rndu_config.element_tile = 8;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__hvx_u128);
      f32_rndu_config.element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__rvv_u4v);
      f32_rndu_config.element_tile = 4 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__scalar_libm_u1);
      f32_rndu_config.element_tile = 1;
    }
  #else
    f32_rndu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndu_ukernel__scalar_libm_u1);
    f32_rndu_config.element_tile = 1;
  #endif
}

static void init_f32_rndz_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_v8) {
        f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__neonv8_u8);
        f32_rndz_config.element_tile = 8;
      } else {
        f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__neon_u8);
        f32_rndz_config.element_tile = 8;
      }
    } else {
      f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__scalar_libm_u1);
      f32_rndz_config.element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__neonv8_u8);
    f32_rndz_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__avx512f_u16);
        f32_rndz_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__avx_u16);
        f32_rndz_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__sse41_u8);
        f32_rndz_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
          f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__sse2_u8);
          f32_rndz_config.element_tile = 8;
      } else
    #endif
    {
      f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__scalar_libm_u1);
      f32_rndz_config.element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__wasmsimd_u8);
    f32_rndz_config.element_tile = 8;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__hvx_u128);
      f32_rndz_config.element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__rvv_u4v);
      f32_rndz_config.element_tile = 4 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__scalar_libm_u1);
      f32_rndz_config.element_tile = 1;
    }
  #else
    f32_rndz_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrndz_ukernel__scalar_libm_u1);
    f32_rndz_config.element_tile = 1;
  #endif
}

static void init_f32_sigmoid_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__neon_rr2_lut64_p2_nr2recps_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__scalar_rr2_lut64_p2_div_u2);
      config->element_tile = 2;
    }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__aarch64_neonfma_rr1_p5_div_u16);
    config->element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_avx512f)) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__avx512f_rr2_lut32_p2_perm2_scalef_div_u64);
        config->element_tile = 64;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_avx2)) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__avx2_rr1_p5_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__avx_rr2_p5_div_u16);
        config->element_tile = 16;
      } else
      #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        if (!consistent_arithmetic) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__sse41_rr2_lut64_p2_div_u8);
        } else {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__sse41_rr2_p5_div_u8);
        }
        config->element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        if (!consistent_arithmetic) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__sse2_rr2_lut64_p2_div_u8);
        } else {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__sse2_rr2_p5_div_u8);
        }
        config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__scalar_rr2_lut64_p2_div_u2);
      config->element_tile = 2;
    }
  #elif XNN_ARCH_WASMRELAXEDSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__wasmrelaxedsimd_fma_rr2_p5_div_u16);
    config->element_tile = 16;
  #elif XNN_ARCH_WASMSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__wasmsimd_rr2_p5_div_u16);
    config->element_tile = 16;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__rvv_rr2_p5_div_u8v);
      config->element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__scalar_rr2_lut64_p2_div_u2);
      config->element_tile = 2;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsigmoid_ukernel__scalar_rr2_lut64_p2_div_u2);
    config->element_tile = 2;
  #endif
}

static void init_f32_sigmoid_config() {
  init_f32_sigmoid_config_impl(&f32_sigmoid_config[default_config], false);
  init_f32_sigmoid_config_impl(&f32_sigmoid_config[consistent_config], true);
}

const struct xnn_unary_elementwise_config* xnn_init_f16_silu_config(void) {
#if XNN_ENABLE_ARM_FP16_VECTOR && XNN_ARCH_ARM64
  static const struct xnn_unary_elementwise_config config = {
      .ukernel = xnn_f16_vsilu_ukernel__neonfp16arith_rr2_p2_nr1fma_u32,
      .element_tile = 32,
  };
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config != NULL &&
      xnn_is_f16_compatible_config(hardware_config)) {
    return &config;
  }
#endif
  return NULL;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_silu_config(void) {
#if XNN_ARCH_ARM64
  static const struct xnn_unary_elementwise_config config = {
      .ukernel = xnn_f32_vsilu_ukernel__aarch64_neonfma_rr1_p5_div_u16,
      .element_tile = 16,
  };
  return &config;
#else
  return NULL;
#endif
}

static void init_f32_sqr_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__neon_u8);
      f32_sqr_config.element_tile = 8;
    } else {
      f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__scalar_u4);
      f32_sqr_config.element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__neon_u8);
    f32_sqr_config.element_tile = 8;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__avx512f_u16);
        f32_sqr_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__avx_u16);
        f32_sqr_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__sse2_u8);
        f32_sqr_config.element_tile = 8;
      } else
    #endif
    {
      f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__scalar_u4);
      f32_sqr_config.element_tile = 4;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__wasmsimd_u8);
    f32_sqr_config.element_tile = 8;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__rvv_u8v);
      f32_sqr_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__scalar_u4);
      f32_sqr_config.element_tile = 4;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__hvx_u128);
      f32_sqr_config.element_tile = 128;
    }
  #else
    f32_sqr_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqr_ukernel__scalar_u4);
    f32_sqr_config.element_tile = 4;
  #endif
}

static void init_f32_cbrt_config_impl(
    struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  (void)consistent_arithmetic;
#if XNN_ARCH_ARM
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;  // May be unused.
  if (hardware_config->arch_flags & xnn_arch_arm_neon) {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__neon_rcbrt_u16);
    config->element_tile = 16;
  } else {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__scalar_rcbrt_u1);
    config->element_tile = 1;
  }
#elif XNN_ARCH_ARM64
  config->ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__neon_rcbrt_u16);
  config->element_tile = 16;
#elif XNN_ARCH_X86 || XNN_ARCH_X86_64
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;  // May be unused.
#if XNN_ENABLE_AVX512F
  if (!consistent_arithmetic &&
      (hardware_config->arch_flags & xnn_arch_x86_avx512f)) {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__avx512f_rcbrt_u32);
    config->element_tile = 32;
  } else
#endif
#if XNN_ENABLE_AVX2
      if (!consistent_arithmetic &&
          (hardware_config->arch_flags & xnn_arch_x86_avx2) &&
          (hardware_config->arch_flags & xnn_arch_x86_fma3)) {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__avx2_rcbrt_u32);
    config->element_tile = 32;
  } else
#endif
  {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__scalar_rcbrt_u1);
    config->element_tile = 1;
  }
#elif XNN_ARCH_WASMRELAXEDSIMD
  config->ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__wasmrelaxedsimd_rcbrt_u4);
  config->element_tile = 4;
#elif XNN_ARCH_WASMSIMD
  config->ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__wasmsimd_rcbrt_u4);
  config->element_tile = 4;
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__hvx_rcbrt_u128);
    config->element_tile = 128;
  } else {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__scalar_rcbrt_u1);
    config->element_tile = 1;
  }
#elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__rvv_rcbrt_u4v);
    config->element_tile = 4 * hardware_config->vlenb / sizeof(float);
  } else {
    config->ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__scalar_rcbrt_u1);
    config->element_tile = 1;
  }
#else
  config->ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_f32_vcbrt_ukernel__scalar_rcbrt_u1);
  config->element_tile = 1;
#endif
}

static void init_f32_cbrt_config() {
  init_f32_cbrt_config_impl(&f32_cbrt_config[default_config], false);
  init_f32_cbrt_config_impl(&f32_cbrt_config[consistent_config], true);
}

static void init_f32_sqrt_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__aarch64_neon_sqrt_u4);
    config->element_tile = 4;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (!consistent_arithmetic) {
      #if XNN_ENABLE_AVX512F
        if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__avx512f_rsqrt_u16);
          config->element_tile = 16;
        } else
      #endif
      #if XNN_ENABLE_AVX
        if (hardware_config->arch_flags & xnn_arch_x86_avx) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__avx_rsqrt_u16);
          config->element_tile = 16;
        } else
      #endif
      #if XNN_ENABLE_SSE2
        if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__sse2_rsqrt_u8);
          config->element_tile = 8;
        } else
      #endif
      {
      }
    } else {
      #if XNN_ENABLE_AVX
        if (hardware_config->arch_flags & xnn_arch_x86_avx) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__avx_sqrt_u8);
          config->element_tile = 8;
        } else
      #endif
      #if XNN_ENABLE_SSE2
        if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__sse2_sqrt_u8);
          config->element_tile = 8;
        } else
      #endif
      {
      }
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__wasmsimd_sqrt_u8);
    config->element_tile = 8;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__rvv_sqrt_u8v);
      config->element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__scalar_sqrt_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__hvx_rsqrt_u128);
      config->element_tile = 128;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__scalar_sqrt_u1);
      config->element_tile = 1;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsqrt_ukernel__scalar_sqrt_u1);
    config->element_tile = 1;
  #endif
}

static void init_f32_sqrt_config() {
  init_f32_sqrt_config_impl(&f32_sqrt_config[default_config], false);
  init_f32_sqrt_config_impl(&f32_sqrt_config[consistent_config], true);
}

static void init_f32_rsqrt_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__neon_rsqrt_u16);
      config->element_tile = 16;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__scalar_rsqrt_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_ARM64
    if (!consistent_arithmetic) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__neon_rsqrt_u16);
      config->element_tile = 16;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__scalar_sqrt_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (!consistent_arithmetic) {
      #if XNN_ENABLE_AVX512F
        if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__avx512f_rsqrt_u32);
          config->element_tile = 32;
        } else
      #endif
      #if XNN_ENABLE_AVX
        if (hardware_config->arch_flags & xnn_arch_x86_avx) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__avx_rsqrt_u16);
          config->element_tile = 16;
        } else
      #endif
      #if XNN_ENABLE_SSE2
        if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__sse2_rsqrt_u8);
          config->element_tile = 8;
        } else
      #endif
      {
      }
    } else
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__avx512f_sqrt_u48);
        config->element_tile = 48;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__avx_sqrt_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__sse2_sqrt_u8);
        config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__scalar_sqrt_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__rvv_rsqrt_u4v);
      config->element_tile = 4 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__scalar_sqrt_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__hvx_rsqrt_u128);
      config->element_tile = 128;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__scalar_sqrt_u4);
      config->element_tile = 4;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vrsqrt_ukernel__scalar_sqrt_u4);
    config->element_tile = 4;
  #endif
}

static void init_f32_rsqrt_config() {
  init_f32_rsqrt_config_impl(&f32_rsqrt_config[default_config], false);
  init_f32_rsqrt_config_impl(&f32_rsqrt_config[consistent_config], true);
}

static void init_f32_sine_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__neon_rational_5_4_div_u16);
      config->element_tile = 16;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__scalar_rational_5_4_div_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__neon_rational_5_4_div_u16);
    config->element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__avx512f_rational_5_4_div_u32);
        config->element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__fma3_rational_5_4_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_avx)) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__avx_rational_5_4_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__sse2_rational_5_4_div_u8);
          config->element_tile = 8;
      } else if (consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__sse2fma_rational_5_4_div_u8);
          config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__scalar_rational_5_4_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->is_x86) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__wasmsimd_rational_5_4_div_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__wasmsimd_rational_5_4_div_u16);
      config->element_tile = 16;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__hvx_rational_5_4_div_u128);
      config->element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__rvv_rational_5_4_div_u8v);
      config->element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__scalar_rational_5_4_div_u1);
      config->element_tile = 1;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vsin_ukernel__scalar_rational_5_4_div_u1);
    config->element_tile = 1;
  #endif
}

static void init_f32_sine_config() {
  init_f32_sine_config_impl(&f32_sine_config[default_config], false);
  init_f32_sine_config_impl(&f32_sine_config[consistent_config], true);
}

static void init_f32_tanh_config_impl(struct xnn_unary_elementwise_config* config, bool consistent_arithmetic) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__neon_rational_9_8_div_u16);
      config->element_tile = 16;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__scalar_rational_9_8_div_u4);
      config->element_tile = 4;
    }
  #elif XNN_ARCH_ARM64
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__neon_rational_9_8_div_u16);
    config->element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512F
      if (hardware_config->arch_flags & xnn_arch_x86_avx512f) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__avx512f_rational_9_8_div_u32);
        config->element_tile = 32;
      } else
    #endif
    #if XNN_ENABLE_FMA3
      if (hardware_config->arch_flags & xnn_arch_x86_fma3) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__fma3_rational_9_8_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_avx)) {
        config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__avx_rational_9_8_div_u16);
        config->element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (!consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__sse2_rational_9_8_div_u8);
          config->element_tile = 8;
      } else if (consistent_arithmetic && (hardware_config->arch_flags & xnn_arch_x86_sse2)) {
          config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__sse2fma_rational_9_8_div_u8);
          config->element_tile = 8;
      } else
    #endif
    {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__scalar_rational_9_8_div_u1);
      config->element_tile = 1;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->is_x86) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__wasmsimd_rational_9_8_div_u8);
      config->element_tile = 8;
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__wasmsimd_rational_9_8_div_u16);
      config->element_tile = 16;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__hvx_rational_9_8_div_u128);
      config->element_tile = 128;
    }
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__rvv_rational_9_8_div_u8v);
      config->element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__scalar_rational_9_8_div_u1);
      config->element_tile = 1;
    }
  #else
    config->ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_vtanh_ukernel__scalar_rational_9_8_div_u1);
    config->element_tile = 1;
  #endif
}

static void init_f32_tanh_config() {
  init_f32_tanh_config_impl(&f32_tanh_config[default_config], false);
  init_f32_tanh_config_impl(&f32_tanh_config[consistent_config], true);
}

static void init_f32_to_f16_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16) {
        f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__neonfp16_u16);
        f32_to_f16_cvt_config.element_tile = 16;
      } else {
        f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__neon_u8);
        f32_to_f16_cvt_config.element_tile = 8;
      }
    } else {
      f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__scalar_fabsf_u2);
      f32_to_f16_cvt_config.element_tile = 2;
    }
  #elif XNN_ARCH_ARM64
    f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__neonfp16_u16);
    f32_to_f16_cvt_config.element_tile = 16;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__avx512skx_u16);
        f32_to_f16_cvt_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_F16C
      if (hardware_config->arch_flags & xnn_arch_x86_f16c) {
        f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__f16c_u16);
        f32_to_f16_cvt_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__avx_u24);
        f32_to_f16_cvt_config.element_tile = 24;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__sse41_u8);
        f32_to_f16_cvt_config.element_tile = 8;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__sse2_u16);
        f32_to_f16_cvt_config.element_tile = 16;
      } else
    #endif
    {
      f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__scalar_fabsf_u2);
      f32_to_f16_cvt_config.element_tile = 2;
    }
  #elif XNN_ARCH_WASMRELAXEDSIMD
    f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__wasmrelaxedsimd_u24);
    f32_to_f16_cvt_config.element_tile = 24;
  #elif XNN_ARCH_WASMSIMD
    f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__wasmsimd_u24);
    f32_to_f16_cvt_config.element_tile = 24;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__rvvfp16arith_u8v);
      f32_to_f16_cvt_config.element_tile = 8 * hardware_config->vlenb / sizeof(float);
    } else {
      f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__scalar_fabsf_u2);
      f32_to_f16_cvt_config.element_tile = 2;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__hvx_u128);
      f32_to_f16_cvt_config.element_tile = 128;
    } else {
      f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__scalar_fabsf_u2);
      f32_to_f16_cvt_config.element_tile = 2;
    }
  #else
    f32_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_f16_vcvt_ukernel__scalar_fabsf_u2);
    f32_to_f16_cvt_config.element_tile = 2;
  #endif
}

static void init_f32_to_bf16_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      #if XNN_ENABLE_ARM_BF16
        if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
          f32_to_bf16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__neonbf16_u16);
          f32_to_bf16_cvt_config.element_tile = 16;
        } else
      #endif
      {
        f32_to_bf16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__neon_u8);
        f32_to_bf16_cvt_config.element_tile = 8;
      }
    } else {
      f32_to_bf16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__scalar_u2);
      f32_to_bf16_cvt_config.element_tile = 2;
    }
  #elif XNN_ARCH_ARM64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_ARM_BF16
      if (hardware_config->arch_flags & xnn_arch_arm_neon_bf16) {
        f32_to_bf16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__neonbf16_u16);
        f32_to_bf16_cvt_config.element_tile = 16;
      } else
    #endif
    {
      f32_to_bf16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__neon_u8);
      f32_to_bf16_cvt_config.element_tile = 8;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512BF16
      if (hardware_config->arch_flags & xnn_arch_x86_avx512bf16) {
        f32_to_bf16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__avx512bf16_u16);
        f32_to_bf16_cvt_config.element_tile = 16;
      } else
    #endif
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        f32_to_bf16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__avx512skx_u16);
        f32_to_bf16_cvt_config.element_tile = 16;
      } else
    #endif
    {
      f32_to_bf16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__scalar_u2);
      f32_to_bf16_cvt_config.element_tile = 2;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f32_to_bf16_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__hvx_u128);
    f32_to_bf16_cvt_config.element_tile = 128;
  } else {
    f32_to_bf16_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__scalar_u2);
    f32_to_bf16_cvt_config.element_tile = 2;
  }
#else
  f32_to_bf16_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_f32_bf16_vcvt_ukernel__scalar_u2);
  f32_to_bf16_cvt_config.element_tile = 2;
#endif
}

static void init_f32_to_qp8_cvt_config(void) {
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  f32_to_qp8_cvt_config.ukernel = (xnn_vunary_ukernel_fn) XNN_INIT_UNARY_UKERNEL(xnn_x8_packq_f32qp8_ukernel__aarch64_neon_u2);
  f32_to_qp8_cvt_config.element_tile = 2;
#else
  f32_to_qp8_cvt_config.ukernel = (xnn_vunary_ukernel_fn) XNN_INIT_UNARY_UKERNEL(xnn_x8_packq_f32qp8_ukernel__scalar_u1);
  f32_to_qp8_cvt_config.element_tile = 1;
#endif
}

static void init_f32_to_qs8_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_v8) {
        f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__neonv8_u32);
        f32_to_qs8_cvt_config.element_tile = 32;
        f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
      } else {
        f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__neon_u32);
        f32_to_qs8_cvt_config.element_tile = 32;
        f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
      }
    } else {
      f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__scalar_imagic_u4);
      f32_to_qs8_cvt_config.element_tile = 4;
      f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__neonv8_u32);
    f32_to_qs8_cvt_config.element_tile = 32;
    f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__avx512skx_u128);
        f32_to_qs8_cvt_config.element_tile = 128;
        f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__avx2_u64);
        f32_to_qs8_cvt_config.element_tile = 64;
        f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__avx_u32);
        f32_to_qs8_cvt_config.element_tile = 32;
        f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__sse41_u32);
        f32_to_qs8_cvt_config.element_tile = 32;
        f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__sse2_u32);
        f32_to_qs8_cvt_config.element_tile = 32;
        f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
      } else
    #endif
    {
      f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__scalar_lrintf_u4);
      f32_to_qs8_cvt_config.element_tile = 4;
      f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__wasmsimd_magic_u32);
    f32_to_qs8_cvt_config.element_tile = 32;
    f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__rvv_u2v);
      f32_to_qs8_cvt_config.element_tile = 2 * hardware_config->vlenb / sizeof(float);
      f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
    } else {
      f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__scalar_lrintf_u4);
      f32_to_qs8_cvt_config.element_tile = 4;
      f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
    }
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__hvx_u256);
      f32_to_qs8_cvt_config.element_tile = 256;
      f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
    }
  #else
    f32_to_qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qs8_vcvt_ukernel__scalar_lrintf_u4);
    f32_to_qs8_cvt_config.element_tile = 4;
    f32_to_qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qs8_cvt_scalar_params;
  #endif
}

static void init_f32_to_qu8_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      if (hardware_config->arch_flags & xnn_arch_arm_neon_v8) {
        f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__neonv8_u32);
        f32_to_qu8_cvt_config.element_tile = 32;
        f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
      } else {
        f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__neon_u32);
        f32_to_qu8_cvt_config.element_tile = 32;
        f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
      }
    } else {
      f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__scalar_imagic_u4);
      f32_to_qu8_cvt_config.element_tile = 4;
      f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__neonv8_u32);
    f32_to_qu8_cvt_config.element_tile = 32;
    f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__avx512skx_u128);
        f32_to_qu8_cvt_config.element_tile = 128;
        f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__avx2_u64);
        f32_to_qu8_cvt_config.element_tile = 64;
        f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__avx_u32);
        f32_to_qu8_cvt_config.element_tile = 32;
        f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__sse2_u32);
        f32_to_qu8_cvt_config.element_tile = 32;
        f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
      } else
    #endif
    {
      f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__scalar_lrintf_u4);
      f32_to_qu8_cvt_config.element_tile = 4;
      f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__wasmsimd_magic_u32);
    f32_to_qu8_cvt_config.element_tile = 32;
    f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      f32_to_qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__rvv_u2v);
      f32_to_qu8_cvt_config.element_tile = 2 * hardware_config->vlenb / sizeof(float);
      f32_to_qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_f32_qu8_cvt_scalar_params;
    } else {
      f32_to_qu8_cvt_config.ukernel =
          XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__scalar_lrintf_u4);
      f32_to_qu8_cvt_config.element_tile = 4;
      f32_to_qu8_cvt_config.init =
          (xnn_init_unary_uparams_fn)xnn_init_f32_qu8_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    f32_to_qu8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__hvx_u256);
    f32_to_qu8_cvt_config.element_tile = 256;
    f32_to_qu8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_f32_qu8_cvt_scalar_params;
  } else {
    f32_to_qu8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__scalar_lrintf_u4);
    f32_to_qu8_cvt_config.element_tile = 4;
    f32_to_qu8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_f32_qu8_cvt_scalar_params;
  }
#else
  f32_to_qu8_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_f32_qu8_vcvt_ukernel__scalar_lrintf_u4);
  f32_to_qu8_cvt_config.element_tile = 4;
  f32_to_qu8_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_f32_qu8_cvt_scalar_params;
#endif
}

static void init_qs8_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_v8) {
      qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__neon_u32);
      qs8_cvt_config.element_tile = 32;
      qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
    } else {
      qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__armsimd32_u8);
      qs8_cvt_config.element_tile = 8;
      qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__neon_u32);
    qs8_cvt_config.element_tile = 32;
    qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__avx2_u32);
        qs8_cvt_config.element_tile = 32;
        qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
    } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__avx_u32);
        qs8_cvt_config.element_tile = 32;
        qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__sse41_u32);
        qs8_cvt_config.element_tile = 32;
        qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSSE3
      if (hardware_config->arch_flags & xnn_arch_x86_ssse3) {
        qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__ssse3_u32);
        qs8_cvt_config.element_tile = 32;
        qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__sse2_u32);
        qs8_cvt_config.element_tile = 32;
        qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
      } else
    #endif
    {
      qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__scalar_u4);
      qs8_cvt_config.element_tile = 4;
      qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    #if XNN_ARCH_WASMRELAXEDSIMD
      qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__wasmrelaxedsimd_u32);
      qs8_cvt_config.element_tile = 32;
      qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
    #else
      qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__wasmsimd_u16);
      qs8_cvt_config.element_tile = 16;
      qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qs8_cvt_config.ukernel = xnn_qs8_vcvt_ukernel__rvv_u4v;
      qs8_cvt_config.element_tile = 4 * hardware_config->vlenb / sizeof(int8_t);
      qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
    } else {
      qs8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__scalar_u4);
      qs8_cvt_config.element_tile = 4;
      qs8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    qs8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__hvx_u128);
    qs8_cvt_config.element_tile = 128;
    qs8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qs8_cvt_scalar_params;
  } else {
    qs8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__scalar_u4);
    qs8_cvt_config.element_tile = 4;
    qs8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qs8_cvt_scalar_params;
  }
#else
  qs8_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_qs8_vcvt_ukernel__scalar_u4);
  qs8_cvt_config.element_tile = 4;
  qs8_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_qs8_cvt_scalar_params;
#endif
}

static void init_qs8_lrelu_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__neon_u32);
      qs8_lrelu_config.element_tile = 32;
      qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
    } else {
      qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__armsimd32_u4);
      qs8_lrelu_config.element_tile = 4;
      qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__neon_u32);
    qs8_lrelu_config.element_tile = 32;
    qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__avx2_u32);
        qs8_lrelu_config.element_tile = 32;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__avx_u32);
        qs8_lrelu_config.element_tile = 32;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__sse41_u32);
        qs8_lrelu_config.element_tile = 32;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSSE3
      if (hardware_config->arch_flags & xnn_arch_x86_ssse3) {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__ssse3_u32);
        qs8_lrelu_config.element_tile = 32;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__sse2_u32);
        qs8_lrelu_config.element_tile = 32;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      } else
    #endif
    {
      qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__scalar_andxor_u4);
      qs8_lrelu_config.element_tile = 4;
      qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ARCH_WASMRELAXEDSIMD
      if (hardware_config->is_x86) {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__wasmrelaxedsimd_x86_u32);
        qs8_lrelu_config.element_tile = 32;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      } else {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__wasmrelaxedsimd_arm_u32);
        qs8_lrelu_config.element_tile = 32;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      }
    #else
      if (hardware_config->is_x86) {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__wasmsimd_x86_u16);
        qs8_lrelu_config.element_tile = 16;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      } else {
        qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__wasmsimd_arm_u32);
        qs8_lrelu_config.element_tile = 32;
        qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__rvv_u2v);
      qs8_lrelu_config.element_tile = 2 * hardware_config->vlenb / sizeof(int8_t);
      qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
    } else {
      qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__scalar_andxor_u4);
      qs8_lrelu_config.element_tile = 4;
      qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
    }
  #else
    qs8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_vlrelu_ukernel__scalar_andxor_u4);
    qs8_lrelu_config.element_tile = 4;
    qs8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_lrelu_scalar_params;
  #endif
}

static void init_qs8_to_f16_cvt_config(void) {
  #if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon_fp16_arith) {
      qs8_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f16_vcvt_ukernel__neonfp16arith_u32);
      qs8_to_f16_cvt_config.element_tile = 32;
      qs8_to_f16_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f16_cvt_scalar_params;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qs8_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f16_vcvt_ukernel__avx2_u16);
        qs8_to_f16_cvt_config.element_tile = 16;
        qs8_to_f16_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f16_cvt_scalar_params;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR && XNN_ENABLE_RISCV_FP16_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector_fp16_arith) {
      qs8_to_f16_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f16_vcvt_ukernel__rvvfp16arith_u2v);
      qs8_to_f16_cvt_config.element_tile = 2 * hardware_config->vlenb / sizeof(int8_t);
      qs8_to_f16_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f16_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    qs8_to_f16_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qs8_f16_vcvt_ukernel__hvx_u128);
    qs8_to_f16_cvt_config.element_tile = 128;
    qs8_to_f16_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qs8_f16_cvt_scalar_params;
  }
#endif
}

static void init_qs8_to_f32_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__neon_u32);
      qs8_to_f32_cvt_config.element_tile = 32;
      qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
    } else {
      qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__scalar_u4);
      qs8_to_f32_cvt_config.element_tile = 4;
      qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__neon_u32);
    qs8_to_f32_cvt_config.element_tile = 32;
    qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__avx512skx_u32);
        qs8_to_f32_cvt_config.element_tile = 32;
        qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__avx2_u16);
        qs8_to_f32_cvt_config.element_tile = 16;
        qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__avx_u32);
        qs8_to_f32_cvt_config.element_tile = 32;
        qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__sse41_u16);
        qs8_to_f32_cvt_config.element_tile = 16;
        qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__sse2_u32);
        qs8_to_f32_cvt_config.element_tile = 32;
        qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
      } else
    #endif
    {
      qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__scalar_u4);
      qs8_to_f32_cvt_config.element_tile = 4;
      qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__wasmsimd_u32);
    qs8_to_f32_cvt_config.element_tile = 32;
    qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qs8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__rvv_u2v);
      qs8_to_f32_cvt_config.element_tile = 2 * hardware_config->vlenb / sizeof(int8_t);
      qs8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_f32_cvt_scalar_params;
    } else {
      qs8_to_f32_cvt_config.ukernel =
          XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__scalar_u4);
      qs8_to_f32_cvt_config.element_tile = 4;
      qs8_to_f32_cvt_config.init =
          (xnn_init_unary_uparams_fn)xnn_init_qs8_f32_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    qs8_to_f32_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__hvx_u128);
    qs8_to_f32_cvt_config.element_tile = 128;
    qs8_to_f32_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qs8_f32_cvt_scalar_params;
  } else {
    qs8_to_f32_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__scalar_u4);
    qs8_to_f32_cvt_config.element_tile = 4;
    qs8_to_f32_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qs8_f32_cvt_scalar_params;
  }
#else
  qs8_to_f32_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_qs8_f32_vcvt_ukernel__scalar_u4);
  qs8_to_f32_cvt_config.element_tile = 4;
  qs8_to_f32_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_qs8_f32_cvt_scalar_params;
#endif
}

static void init_qu8_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__neon_u32);
      qu8_cvt_config.element_tile = 32;
      qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
    } else {
      qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__armsimd32_u8);
      qu8_cvt_config.element_tile = 8;
      qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__neon_u32);
    qu8_cvt_config.element_tile = 32;
    qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__avx2_u32);
        qu8_cvt_config.element_tile = 32;
        qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__avx_u32);
        qu8_cvt_config.element_tile = 32;
        qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__sse41_u32);
        qu8_cvt_config.element_tile = 32;
        qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSSE3
      if (hardware_config->arch_flags & xnn_arch_x86_ssse3) {
        qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__ssse3_u32);
        qu8_cvt_config.element_tile = 32;
        qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__sse2_u32);
        qu8_cvt_config.element_tile = 32;
        qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
      } else
    #endif
    {
      qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__scalar_u4);
      qu8_cvt_config.element_tile = 4;
      qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
    }
  #elif XNN_ARCH_WASMRELAXEDSIMD
    qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__wasmrelaxedsimd_u32);
    qu8_cvt_config.element_tile = 32;
    qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
  #elif XNN_ARCH_WASMSIMD
    qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__wasmsimd_u16);
    qu8_cvt_config.element_tile = 16;
    qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__rvv_u4v);
      qu8_cvt_config.element_tile = 4 * hardware_config->vlenb / sizeof(uint8_t);
      qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
    } else {
      qu8_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__scalar_u4);
      qu8_cvt_config.element_tile = 4;
      qu8_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    qu8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__hvx_u128);
    qu8_cvt_config.element_tile = 128;
    qu8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qu8_cvt_scalar_params;
  } else {
    qu8_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__scalar_u4);
    qu8_cvt_config.element_tile = 4;
    qu8_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qu8_cvt_scalar_params;
  }
#else
  qu8_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_qu8_vcvt_ukernel__scalar_u4);
  qu8_cvt_config.element_tile = 4;
  qu8_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_qu8_cvt_scalar_params;
#endif
}

static void init_qu8_lrelu_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__neon_u32);
      qu8_lrelu_config.element_tile = 32;
      qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
    } else {
      qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__armsimd32_u4);
      qu8_lrelu_config.element_tile = 4;
      qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__neon_u32);
    qu8_lrelu_config.element_tile = 32;
    qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__avx2_u32);
        qu8_lrelu_config.element_tile = 32;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__avx_u32);
        qu8_lrelu_config.element_tile = 32;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__sse41_u32);
        qu8_lrelu_config.element_tile = 32;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSSE3
      if (hardware_config->arch_flags & xnn_arch_x86_ssse3) {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__ssse3_u32);
        qu8_lrelu_config.element_tile = 32;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__sse2_u32);
        qu8_lrelu_config.element_tile = 32;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      } else
    #endif
    {
      qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__scalar_andxor_u4);
      qu8_lrelu_config.element_tile = 4;
      qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ARCH_WASMRELAXEDSIMD
      if (hardware_config->is_x86) {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__wasmrelaxedsimd_x86_u32);
        qu8_lrelu_config.element_tile = 32;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      } else {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__wasmrelaxedsimd_arm_u32);
        qu8_lrelu_config.element_tile = 32;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      }
    #else
      if (hardware_config->is_x86) {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__wasmsimd_x86_u16);
        qu8_lrelu_config.element_tile = 16;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      } else {
        qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__wasmsimd_arm_u32);
        qu8_lrelu_config.element_tile = 32;
        qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
      }
    #endif
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__rvv_u2v);
      qu8_lrelu_config.element_tile = 2 * hardware_config->vlenb / sizeof(uint8_t);
      qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
    } else {
      qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__scalar_andxor_u4);
      qu8_lrelu_config.element_tile = 4;
      qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
    }
  #else
    qu8_lrelu_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_vlrelu_ukernel__scalar_andxor_u4);
    qu8_lrelu_config.element_tile = 4;
    qu8_lrelu_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_lrelu_scalar_params;
  #endif
}

static void init_qu8_to_f32_cvt_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__neon_u32);
      qu8_to_f32_cvt_config.element_tile = 32;
      qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
    } else {
      qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__scalar_u4);
      qu8_to_f32_cvt_config.element_tile = 4;
      qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__neon_u32);
    qu8_to_f32_cvt_config.element_tile = 32;
    qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__avx512skx_u32);
        qu8_to_f32_cvt_config.element_tile = 32;
        qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__avx2_u16);
        qu8_to_f32_cvt_config.element_tile = 16;
        qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX
      if (hardware_config->arch_flags & xnn_arch_x86_avx) {
        qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__avx_u32);
        qu8_to_f32_cvt_config.element_tile = 32;
        qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__sse41_u16);
        qu8_to_f32_cvt_config.element_tile = 16;
        qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__sse2_u32);
        qu8_to_f32_cvt_config.element_tile = 32;
        qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
      } else
    #endif
    {
      qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__scalar_u4);
      qu8_to_f32_cvt_config.element_tile = 4;
      qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__wasmsimd_u32);
    qu8_to_f32_cvt_config.element_tile = 32;
    qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      qu8_to_f32_cvt_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__rvv_u2v);
      qu8_to_f32_cvt_config.element_tile = 2 * hardware_config->vlenb / sizeof(uint8_t);
      qu8_to_f32_cvt_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_f32_cvt_scalar_params;
    } else {
      qu8_to_f32_cvt_config.ukernel =
          XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__scalar_u4);
      qu8_to_f32_cvt_config.element_tile = 4;
      qu8_to_f32_cvt_config.init =
          (xnn_init_unary_uparams_fn)xnn_init_qu8_f32_cvt_scalar_params;
    }
#elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_hvx) {
    qu8_to_f32_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__hvx_u128);
    qu8_to_f32_cvt_config.element_tile = 128;
    qu8_to_f32_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qu8_f32_cvt_scalar_params;
  } else {
    qu8_to_f32_cvt_config.ukernel =
        XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__scalar_u4);
    qu8_to_f32_cvt_config.element_tile = 4;
    qu8_to_f32_cvt_config.init =
        (xnn_init_unary_uparams_fn)xnn_init_qu8_f32_cvt_scalar_params;
  }
#else
  qu8_to_f32_cvt_config.ukernel =
      XNN_INIT_UNARY_UKERNEL(xnn_qu8_f32_vcvt_ukernel__scalar_u4);
  qu8_to_f32_cvt_config.element_tile = 4;
  qu8_to_f32_cvt_config.init =
      (xnn_init_unary_uparams_fn)xnn_init_qu8_f32_cvt_scalar_params;
#endif
}

static void init_s8_clamp_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__neon_u64);
      s8_clamp_config.element_tile = 64;
      s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
    } else {
      s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__scalar_u4);
      s8_clamp_config.element_tile = 4;
      s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__neon_u64);
    s8_clamp_config.element_tile = 64;
    s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__rvv_u4v);
      s8_clamp_config.element_tile = 4 * hardware_config->vlenb / sizeof(int8_t);
      s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
    } else {
      s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__scalar_u4);
      s8_clamp_config.element_tile = 4;
      s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__avx512skx_u256);
        s8_clamp_config.element_tile = 256;
        s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__avx2_u128);
        s8_clamp_config.element_tile = 128;
        s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE41
      if (hardware_config->arch_flags & xnn_arch_x86_sse4_1) {
        s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__sse41_u64);
        s8_clamp_config.element_tile = 64;
        s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__sse2_u64);
        s8_clamp_config.element_tile = 64;
        s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
      } else
    #endif
    {
      s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__scalar_u4);
      s8_clamp_config.element_tile = 4;
      s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__wasmsimd_u64);
    s8_clamp_config.element_tile = 64;
    s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
  #elif XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_hvx) {
      s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__hvx_u256);
      s8_clamp_config.element_tile = 256;
      s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
    }
  #else
    s8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_s8_vclamp_ukernel__scalar_u4);
    s8_clamp_config.element_tile = 4;
    s8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qs8_clamp_scalar_params;
  #endif
}

static void init_u8_clamp_config(void) {
  #if XNN_ARCH_ARM
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    if (hardware_config->arch_flags & xnn_arch_arm_neon) {
      u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__neon_u64);
      u8_clamp_config.element_tile = 64;
      u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
    } else {
      u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__scalar_u4);
      u8_clamp_config.element_tile = 4;
      u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
    }
  #elif XNN_ARCH_ARM64
    u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__neon_u64);
    u8_clamp_config.element_tile = 64;
    u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
  #elif XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    if (hardware_config->arch_flags & xnn_arch_riscv_vector) {
      u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__rvv_u4v);
      u8_clamp_config.element_tile = 4 * hardware_config->vlenb / sizeof(uint8_t);
      u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
    } else {
      u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__scalar_u4);
      u8_clamp_config.element_tile = 4;
      u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
    }
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
    assert(hardware_config != NULL);
    (void) hardware_config;  // May be unused.
    #if XNN_ENABLE_AVX512SKX
      if (hardware_config->arch_flags & xnn_arch_x86_avx512skx) {
        u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__avx512skx_u256);
        u8_clamp_config.element_tile = 256;
        u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_AVX2
      if (hardware_config->arch_flags & xnn_arch_x86_avx2) {
        u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__avx2_u128);
        u8_clamp_config.element_tile = 128;
        u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
      } else
    #endif
    #if XNN_ENABLE_SSE2
      if (hardware_config->arch_flags & xnn_arch_x86_sse2) {
        u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__sse2_u64);
        u8_clamp_config.element_tile = 64;
        u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
      } else
    #endif
    {
      u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__scalar_u4);
      u8_clamp_config.element_tile = 4;
      u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
    }
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__wasmsimd_u64);
    u8_clamp_config.element_tile = 64;
    u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
  #elif XNN_ARCH_RISCV
    u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__scalar_u4);
    u8_clamp_config.element_tile = 4;
    u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
  #else
    u8_clamp_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_u8_vclamp_ukernel__scalar_u4);
    u8_clamp_config.element_tile = 4;
    u8_clamp_config.init = (xnn_init_unary_uparams_fn) xnn_init_qu8_clamp_scalar_params;
  #endif
}

static void init_xx_copy_config(void) {
  #if XNN_ARCH_ARM
    xx_copy_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_xx_copy_ukernel__scalar_memcpy);
  #elif XNN_ARCH_ARM64
    xx_copy_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_xx_copy_ukernel__scalar_memcpy);
  #elif XNN_ARCH_X86 || XNN_ARCH_X86_64
    xx_copy_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_xx_copy_ukernel__scalar_memcpy);
  #elif XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
    xx_copy_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_xx_copy_ukernel__scalar_memcpy);
  #else
    xx_copy_config.ukernel = XNN_INIT_UNARY_UKERNEL(xnn_xx_copy_ukernel__scalar_memcpy);
  #endif
}

const struct xnn_unary_elementwise_config* xnn_init_bf16_to_f32_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_to_f32_cvt);
  return &bf16_to_f32_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_bf16_rsqrt_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_rsqrt);
  return &bf16_rsqrt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_bf16_sigmoid_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_sigmoid);
  return &bf16_sigmoid_config;
}

const struct xnn_unary_elementwise_config* xnn_init_bf16_sqr_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_sqr);
  return &bf16_sqr_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_abs_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_abs);
  return &f16_abs_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_approxgelu_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_approxgelu);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f16_approxgelu_config[consistent_config];
  } else {
    return &f16_approxgelu_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f16_clamp_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_clamp);
  return &f16_clamp_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_cosine_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_cosine);
  return &f16_cosine_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_elu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_elu);
  return &f16_elu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_exp_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_exp);
  return &f16_exp_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_gelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_gelu);
  return &f16_gelu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_hswish_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_hswish);
  return f16_hswish_config.ukernel != NULL ? &f16_hswish_config : NULL;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_log_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_log);
  return &f16_log_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_lrelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_lrelu);
  return &f16_lrelu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_neg_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_neg);
  return &f16_neg_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_rndd_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_rndd);
  return &f16_rndd_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_rndne_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_rndne);
  return &f16_rndne_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_rndu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_rndu);
  return &f16_rndu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_rndz_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_rndz);
  return &f16_rndz_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_rsqrt_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_rsqrt);
  const struct xnn_unary_elementwise_config* config =
      (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC)
          ? &f16_rsqrt_config[consistent_config]
          : &f16_rsqrt_config[default_config];
  return config->ukernel != NULL ? config : NULL;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_sigmoid_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_sigmoid);
  return &f16_sigmoid_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_sine_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_sine);
  return &f16_sine_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_sqr_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_sqr);
  return &f16_sqr_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_sqrt_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_sqrt);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f16_sqrt_config[consistent_config];
  } else {
    return &f16_sqrt_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f16_tanh_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_tanh);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f16_tanh_config[consistent_config];
  } else {
    return &f16_tanh_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_bf16_to_qs8_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_to_qs8_cvt);
  return &bf16_to_qs8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_bf16_to_qu8_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(bf16_to_qu8_cvt);
  return &bf16_to_qu8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_to_f32_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_to_f32_cvt);
  return &f16_to_f32_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_to_qu8_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_to_qu8_cvt);
  return &f16_to_qu8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f16_to_qs8_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(f16_to_qs8_cvt);
  return &f16_to_qs8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_abs_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_abs);
  return &f32_abs_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_approxgelu_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_approxgelu);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_approxgelu_config[consistent_config];
  } else {
    return &f32_approxgelu_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_clamp_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_clamp);
  return &f32_clamp_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_elu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_elu);
  return &f32_elu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_exp_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_exp);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_exp_config[consistent_config];
  } else {
    return &f32_exp_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_gelu_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_gelu);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_gelu_config[consistent_config];
  } else {
    return &f32_gelu_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_hswish_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_hswish);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_hswish_config[consistent_config];
  } else {
    return &f32_hswish_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_log_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_log);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_log_config[consistent_config];
  } else {
    return &f32_log_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_lrelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_lrelu);
  return &f32_lrelu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_neg_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_neg);
  return &f32_neg_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_rndd_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_rndd);
  return &f32_rndd_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_rndne_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_rndne);
  return &f32_rndne_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_rndu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_rndu);
  return &f32_rndu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_rndz_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_rndz);
  return &f32_rndz_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_rsqrt_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_rsqrt);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_rsqrt_config[consistent_config];
  } else {
    return &f32_rsqrt_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_sigmoid_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_sigmoid);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_sigmoid_config[consistent_config];
  } else {
    return &f32_sigmoid_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_sine_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_sine);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_sine_config[consistent_config];
  } else {
    return &f32_sine_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_cosine_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_cosine);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_cosine_config[consistent_config];
  } else {
    return &f32_cosine_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_sqr_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_sqr);
  return &f32_sqr_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_cbrt_config(
    uint32_t flags) {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_cbrt);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_cbrt_config[consistent_config];
  } else {
    return &f32_cbrt_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_sqrt_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_sqrt);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_sqrt_config[consistent_config];
  } else {
    return &f32_sqrt_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_tanh_config(uint32_t flags) {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_tanh);
  if (flags & XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC) {
    return &f32_tanh_config[consistent_config];
  } else {
    return &f32_tanh_config[default_config];
  }
}

const struct xnn_unary_elementwise_config* xnn_init_f32_to_bf16_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_to_bf16_cvt);
  return &f32_to_bf16_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_to_f16_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_to_f16_cvt);
  return &f32_to_f16_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_to_qp8_cvt_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_to_qp8_cvt);
  return &f32_to_qp8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_to_qs8_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_to_qs8_cvt);
  return &f32_to_qs8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_f32_to_qu8_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(f32_to_qu8_cvt);
  return &f32_to_qu8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_qs8_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_cvt);
  return &qs8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_qs8_lrelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_lrelu);
  return &qs8_lrelu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_qs8_to_f16_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL || !xnn_is_f16_compatible_config(hardware_config)) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_to_f16_cvt);
  return &qs8_to_f16_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_qs8_to_f32_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qs8_to_f32_cvt);
  return &qs8_to_f32_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_qu8_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qu8_cvt);
  return &qu8_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_qu8_lrelu_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qu8_lrelu);
  return &qu8_lrelu_config;
}

const struct xnn_unary_elementwise_config* xnn_init_qu8_to_f32_cvt_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qu8_to_f32_cvt);
  return &qu8_to_f32_cvt_config;
}

const struct xnn_unary_elementwise_config* xnn_init_s8_clamp_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(s8_clamp);
  return &s8_clamp_config;
}

const struct xnn_unary_elementwise_config* xnn_init_u8_clamp_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(u8_clamp);
  return &u8_clamp_config;
}

const struct xnn_unary_elementwise_config* xnn_init_xx_copy_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(xx_copy);
  return &xx_copy_config;
}
