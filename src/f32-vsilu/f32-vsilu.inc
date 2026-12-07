// clang-format off
// Copyright (c) 2026 Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#if XNN_ARCH_ARM64
XNN_UKERNEL(xnn_arch_arm_neon_fma, xnn_f32_vsilu_ukernel__aarch64_neonfma_rr1_p5_div_u4, 4, false, float, struct xnn_f32_default_params, NULL)
XNN_UKERNEL(xnn_arch_arm_neon_fma, xnn_f32_vsilu_ukernel__aarch64_neonfma_rr1_p5_div_u8, 8, false, float, struct xnn_f32_default_params, NULL)
XNN_UKERNEL(xnn_arch_arm_neon_fma, xnn_f32_vsilu_ukernel__aarch64_neonfma_rr1_p5_div_u16, 16, false, float, struct xnn_f32_default_params, NULL)
#endif  // XNN_ARCH_ARM64
