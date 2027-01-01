// Copyright 2024 Google LLC
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/pack-lh.h"
#include "src/xnnpack/packq.h"

static struct xnn_pack_lh_config qp8_pack_lh_config = {0};
static struct xnn_pack_lh_config qp8_f16_pack_lh_config = {0};
static struct xnn_pack_lh_config x8_pack_lh_config = {0};
static struct xnn_pack_lh_config x16_pack_lh_config = {0};
static struct xnn_pack_lh_config x32_pack_lh_config = {0};
static struct xnn_pack_lh_config x8_igemm_pack_lh_config = {0};
static struct xnn_pack_lh_config x32_igemm_pack_lh_config = {0};
static struct xnn_pack_lh_config x16_igemm_pack_lh_config = {0};

XNN_INIT_ONCE_GUARD(qp8_pack_lh);
XNN_INIT_ONCE_GUARD(qp8_f16_pack_lh);
XNN_INIT_ONCE_GUARD(x8_pack_lh);
XNN_INIT_ONCE_GUARD(x16_pack_lh);
XNN_INIT_ONCE_GUARD(x32_pack_lh);
XNN_INIT_ONCE_GUARD(x32_igemm_pack_lh);
XNN_INIT_ONCE_GUARD(x8_igemm_pack_lh);
XNN_INIT_ONCE_GUARD(x16_igemm_pack_lh);

static void init_qp8_pack_lh_config(void) {
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  // TODO(fbarchard): Wire an SME2 f32->qp8 packq kernel (assembly, or ACLE
  // behind XNN_ENABLE_ARM_SME_ACLE once m == mr stays in SME2 streaming mode
  // and CME arbitration counts are verified on shared-CME hardware) and lift
  // the SME2 qp8 inline-packing guard in batch-matrix-multiply-nc.c (and
  // enable for fully-connected-nc.c).
  qp8_pack_lh_config.pack_lh_fn =
      xnn_x8_packq_f32qp8_ukernel__aarch64_neon_u2;
#elif XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE
  qp8_pack_lh_config.pack_lh_fn = xnn_x8_packq_f32qp8_ukernel__aarch64_neon_u2;
#if defined(__APPLE__) && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2)
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;
#if XNN_ENABLE_ARM_SME
  if (hardware_config->arch_flags & xnn_arch_arm_sme) {
    qp8_pack_lh_config.pack_lh_fn = xnn_x8_packq_f32qp8_ukernel__sme;
  }
#endif  // XNN_ENABLE_ARM_SME
#if XNN_ENABLE_ARM_SME2
  if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
    qp8_pack_lh_config.pack_lh_fn = xnn_x8_packq_f32qp8_ukernel__sme2;
  }
#endif  // XNN_ENABLE_ARM_SME2
#endif  // defined(__APPLE__) && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2)
#else
  qp8_pack_lh_config.pack_lh_fn =
      xnn_x8_packq_f32qp8_ukernel__scalar_u1;
#if XNN_ARCH_X86_64 && XNN_ENABLE_ACE
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  if (hardware_config->arch_flags & xnn_arch_x86_ace) {
    qp8_pack_lh_config.pack_lh_fn =
        xnn_x8_packq_f32qp8_ukernel__ace_u16;
  }
#endif  // XNN_ARCH_X86_64 && XNN_ENABLE_ACE
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  qp8_pack_lh_config.size_fn =
      xnn_x8_packq_f32qp8_packed_size;
  qp8_pack_lh_config.offset_fn =
      xnn_x8_packq_f32qp8_packed_offset;
  qp8_pack_lh_config.log2_input_element_size = XNN_LOG2_SIZEOF_FLOAT;
  qp8_pack_lh_config.log2_packed_element_size = 0;
}

const struct xnn_pack_lh_config* xnn_init_qp8_pack_lh_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qp8_pack_lh);
  return &qp8_pack_lh_config;
}

static void init_qp8_f16_pack_lh_config(void) {
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  qp8_f16_pack_lh_config.pack_lh_fn =
      xnn_x8_packq_f16qp8_ukernel__aarch64_neon_u2;
  qp8_f16_pack_lh_config.size_fn =
      xnn_x8_packq_f32qp8_packed_size;
  qp8_f16_pack_lh_config.offset_fn =
      xnn_x8_packq_f32qp8_packed_offset;
  qp8_f16_pack_lh_config.log2_input_element_size = XNN_LOG2_SIZEOF_FLOAT16;
  qp8_f16_pack_lh_config.log2_packed_element_size = 0;
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
}

const struct xnn_pack_lh_config* xnn_init_qp8_f16_pack_lh_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(qp8_f16_pack_lh);
  if (qp8_f16_pack_lh_config.pack_lh_fn == NULL) {
    return NULL;
  }
  return &qp8_f16_pack_lh_config;
}

static void init_x32_pack_lh_config(void) {
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;
#if XNN_ENABLE_ARM_SME2
  if ((hardware_config->arch_flags & xnn_arch_arm_sme2)) {
    x32_pack_lh_config.pack_lh_fn =
        xnn_x32_pack_lh_ukernel__neonsme2;
    x32_pack_lh_config.size_fn =
        xnn_x32_pack_lh_size__neonsme2;
    x32_pack_lh_config.offset_fn =
        xnn_x32_pack_lh_offset__neonsme2;
  }
#endif  // XNN_ENABLE_ARM_SME2
#if XNN_ENABLE_ARM_SME
  if ((hardware_config->arch_flags & xnn_arch_arm_sme) &&
      x32_pack_lh_config.pack_lh_fn == NULL) {
    x32_pack_lh_config.pack_lh_fn =
        xnn_x32_pack_lh_ukernel__neonsme;
    x32_pack_lh_config.size_fn =
        xnn_x32_pack_lh_size__neonsme;
    x32_pack_lh_config.offset_fn =
        xnn_x32_pack_lh_offset__neonsme;
  }
#endif  // XNN_ENABLE_ARM_SME
#elif XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;
#if XNN_ENABLE_ARM_SME2
  if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
    x32_pack_lh_config.pack_lh_fn = xnn_x32_pack_lh_ukernel__sme2;
    x32_pack_lh_config.size_fn = xnn_x32_pack_lh_size__sme2;
    x32_pack_lh_config.offset_fn = xnn_x32_pack_lh_offset__sme2;
  }
#endif  // XNN_ENABLE_ARM_SME2
#if XNN_ENABLE_ARM_SME
  if ((hardware_config->arch_flags & xnn_arch_arm_sme) &&
      x32_pack_lh_config.pack_lh_fn == NULL) {
    x32_pack_lh_config.pack_lh_fn = xnn_x32_pack_lh_ukernel__sme;
    x32_pack_lh_config.size_fn = xnn_x32_pack_lh_size__sme;
    x32_pack_lh_config.offset_fn = xnn_x32_pack_lh_offset__sme;
  }
#endif  // XNN_ENABLE_ARM_SME
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  x32_pack_lh_config.log2_input_element_size = 2;
  x32_pack_lh_config.log2_packed_element_size = 2;
  x32_pack_lh_config.gemv_noop = true;
}

const struct xnn_pack_lh_config* xnn_init_x32_pack_lh_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(x32_pack_lh);
  return &x32_pack_lh_config;
}

static void init_x32_igemm_pack_lh_config(void) {
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;
#if XNN_ENABLE_ARM_SME2
    if ((hardware_config->arch_flags & xnn_arch_arm_sme2)) {
        x32_igemm_pack_lh_config.pack_lh_for_igemm_fn  = xnn_x32_pack_lh_ukernel__igemm_neonsme2;
        x32_igemm_pack_lh_config.size_for_igemm_fn  = xnn_x32_pack_lh_size__igemm_neonsme2;
        x32_igemm_pack_lh_config.offset_for_igemm_fn  = xnn_x32_pack_lh_offset__igemm_neonsme2;
    }
#endif  // XNN_ENABLE_ARM_SME2
#if XNN_ENABLE_ARM_SME
    if ((hardware_config->arch_flags & xnn_arch_arm_sme) &&
        x32_igemm_pack_lh_config.pack_lh_for_igemm_fn == NULL) {
        x32_igemm_pack_lh_config.pack_lh_for_igemm_fn  = xnn_x32_pack_lh_ukernel__igemm_neonsme;
        x32_igemm_pack_lh_config.size_for_igemm_fn  = xnn_x32_pack_lh_size__igemm_neonsme;
        x32_igemm_pack_lh_config.offset_for_igemm_fn  = xnn_x32_pack_lh_offset__igemm_neonsme;
    }
#endif  // XNN_ENABLE_ARM_SME
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  x32_igemm_pack_lh_config.log2_input_element_size = 2;
  x32_igemm_pack_lh_config.log2_packed_element_size = 2;
  x32_igemm_pack_lh_config.gemv_noop = true;
}

const struct xnn_pack_lh_config* xnn_init_x32_igemm_pack_lh_config() {
  const struct xnn_hardware_config* hardware_config = xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(x32_igemm_pack_lh);
  return &x32_igemm_pack_lh_config;
}

static void init_x16_pack_lh_config(void) {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
#if XNN_ENABLE_ARM_SME
  if ((hardware_config->arch_flags & xnn_arch_arm_sme)) {
    x16_pack_lh_config.pack_lh_fn =
        xnn_x16_pack_lh_ukernel__neonsme;
    x16_pack_lh_config.size_fn =
        xnn_x16_pack_lh_size__neonsme;
    x16_pack_lh_config.offset_fn =
        xnn_x16_pack_lh_offset__neonsme;
  }
#endif  // XNN_ENABLE_ARM_SME
#if XNN_ENABLE_ARM_SME2
  if ((hardware_config->arch_flags & xnn_arch_arm_sme2)) {
/* IGEMM SME packer is not used for generic x16 pack_lh. */
    x16_pack_lh_config.pack_lh_fn =
        xnn_x16_pack_lh_ukernel__neonsme2;
    x16_pack_lh_config.size_fn =
        xnn_x16_pack_lh_size__neonsme2;
    x16_pack_lh_config.offset_fn =
        xnn_x16_pack_lh_offset__neonsme2;
  }
#endif  // XNN_ENABLE_ARM_SME2
#elif XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE
#if XNN_ENABLE_ARM_SME2
  if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
    x16_pack_lh_config.pack_lh_fn = xnn_x16_pack_lh_ukernel__sme2;
    x16_pack_lh_config.size_fn = xnn_x16_pack_lh_size__sme2;
    x16_pack_lh_config.offset_fn = xnn_x16_pack_lh_offset__sme2;
  }
#endif  // XNN_ENABLE_ARM_SME2
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  x16_pack_lh_config.log2_input_element_size = 1;
  x16_pack_lh_config.log2_packed_element_size = 1;
  x16_pack_lh_config.gemv_noop = true;
}

const struct xnn_pack_lh_config* xnn_init_x16_pack_lh_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(x16_pack_lh);
  return &x16_pack_lh_config;
}

static void init_x8_pack_lh_config(void) {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
#if XNN_ENABLE_ARM_SME
  if ((hardware_config->arch_flags & xnn_arch_arm_sme)) {
    x8_pack_lh_config.pack_lh_fn = xnn_x8_pack_lh_ukernel__neonsme;
    x8_pack_lh_config.size_fn = xnn_x8_pack_lh_size__neonsme;
    x8_pack_lh_config.offset_fn = xnn_x8_pack_lh_offset__neonsme;
  }
#endif  // XNN_ENABLE_ARM_SME
#if XNN_ENABLE_ARM_SME2
  if ((hardware_config->arch_flags & xnn_arch_arm_sme2)) {
    x8_pack_lh_config.pack_lh_fn = xnn_x8_pack_lh_ukernel__neonsme2;
    x8_pack_lh_config.size_fn = xnn_x8_pack_lh_size__neonsme2;
    x8_pack_lh_config.offset_fn = xnn_x8_pack_lh_offset__neonsme2;
  }
#endif  // XNN_ENABLE_ARM_SME2
#elif XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE
#if XNN_ENABLE_ARM_SME
  if (hardware_config->arch_flags & xnn_arch_arm_sme) {
    x8_pack_lh_config.pack_lh_fn = xnn_x8_pack_lh_ukernel__sme;
    x8_pack_lh_config.size_fn = xnn_x8_pack_lh_size__sme;
    x8_pack_lh_config.offset_fn = xnn_x8_pack_lh_offset__sme;
  }
#endif  // XNN_ENABLE_ARM_SME
#if XNN_ENABLE_ARM_SME2
  if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
    x8_pack_lh_config.pack_lh_fn = xnn_x8_pack_lh_ukernel__sme2;
    x8_pack_lh_config.size_fn = xnn_x8_pack_lh_size__sme2;
    x8_pack_lh_config.offset_fn = xnn_x8_pack_lh_offset__sme2;
  }
#endif  // XNN_ENABLE_ARM_SME2
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  x8_pack_lh_config.log2_input_element_size = 0;
  x8_pack_lh_config.log2_packed_element_size = 0;
  x8_pack_lh_config.gemv_noop = true;
}

const struct xnn_pack_lh_config* xnn_init_x8_pack_lh_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(x8_pack_lh);
  return &x8_pack_lh_config;
}

static void init_x8_igemm_pack_lh_config(void) {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
#if XNN_ENABLE_ARM_SME2
  if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
    x8_igemm_pack_lh_config.pack_lh_for_igemm_fn =
        xnn_x8_pack_lh_ukernel__igemm_neonsme2;
    x8_igemm_pack_lh_config.size_for_igemm_fn =
        xnn_x8_pack_lh_size__igemm_neonsme2;
    x8_igemm_pack_lh_config.offset_for_igemm_fn =
        xnn_x8_pack_lh_offset__igemm_neonsme2;
  } else
#endif  // XNN_ENABLE_ARM_SME2
#if XNN_ENABLE_ARM_SME
  if (hardware_config->arch_flags & xnn_arch_arm_sme) {
    x8_igemm_pack_lh_config.pack_lh_for_igemm_fn = xnn_x8_pack_lh_ukernel__igemm_neonsme;
    x8_igemm_pack_lh_config.size_for_igemm_fn = xnn_x8_pack_lh_size__igemm_neonsme;
    x8_igemm_pack_lh_config.offset_for_igemm_fn = xnn_x8_pack_lh_offset__igemm_neonsme;
  } else
#endif  // XNN_ENABLE_ARM_SME
  {}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  x8_igemm_pack_lh_config.log2_input_element_size = 0;
  x8_igemm_pack_lh_config.log2_packed_element_size = 0;
}

const struct xnn_pack_lh_config* xnn_init_x8_igemm_pack_lh_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(x8_igemm_pack_lh);
  return &x8_igemm_pack_lh_config;
}

static void init_x16_igemm_pack_lh_config(void) {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  assert(hardware_config != NULL);
  (void)hardware_config;
#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
#if XNN_ENABLE_ARM_SME2
  if (hardware_config->arch_flags & xnn_arch_arm_sme2) {
    x16_igemm_pack_lh_config.pack_lh_for_igemm_fn =
        xnn_x16_pack_lh_ukernel__igemm_neonsme2;
    x16_igemm_pack_lh_config.size_for_igemm_fn =
        xnn_x16_pack_lh_size__igemm_neonsme2;
    x16_igemm_pack_lh_config.offset_for_igemm_fn =
        xnn_x16_pack_lh_offset__igemm_neonsme2;
  } else
#endif  // XNN_ENABLE_ARM_SME2
#if XNN_ENABLE_ARM_SME
  if (hardware_config->arch_flags & xnn_arch_arm_sme) {
    x16_igemm_pack_lh_config.pack_lh_for_igemm_fn =
        xnn_x16_pack_lh_ukernel__igemm_neonsme;
    x16_igemm_pack_lh_config.size_for_igemm_fn =
        xnn_x16_pack_lh_size__igemm_neonsme;
    x16_igemm_pack_lh_config.offset_for_igemm_fn =
        xnn_x16_pack_lh_offset__igemm_neonsme;
  } else
#endif  // XNN_ENABLE_ARM_SME
  {}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
  x16_igemm_pack_lh_config.log2_input_element_size = 1;
  x16_igemm_pack_lh_config.log2_packed_element_size = 1;
}

const struct xnn_pack_lh_config* xnn_init_x16_igemm_pack_lh_config() {
  const struct xnn_hardware_config* hardware_config =
      xnn_init_hardware_config();
  if (hardware_config == NULL) {
    return NULL;
  }
  XNN_INIT_ONCE(x16_igemm_pack_lh);
  return &x16_igemm_pack_lh_config;
}
