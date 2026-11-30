// clang-format off
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#if XNN_ENABLE_ARM_BF16 && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
XNN_UKERNEL(xnn_arch_arm_neon_bf16, xnn_bf16_f32acc_rsum2_ukernel__neonbf16_u8, 8, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_bf16, xnn_bf16_f32acc_rsum2_ukernel__neonbf16_u16_acc2, 16, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_bf16, xnn_bf16_f32acc_rsum2_ukernel__neonbf16_u32_acc4, 32, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ENABLE_ARM_BF16 && (XNN_ARCH_ARM || XNN_ARCH_ARM64)

#if XNN_ARCH_ARM || XNN_ARCH_ARM64
XNN_UKERNEL(xnn_arch_arm_neon, xnn_bf16_f32acc_rsum2_ukernel__neon_u8, 8, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_bf16_f32acc_rsum2_ukernel__neon_u16_acc2, 16, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_bf16_f32acc_rsum2_ukernel__neon_u32_acc4, 32, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ARCH_ARM || XNN_ARCH_ARM64

#if XNN_ENABLE_SSE2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_sse2, xnn_bf16_f32acc_rsum2_ukernel__sse2_u8, 8, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_sse2, xnn_bf16_f32acc_rsum2_ukernel__sse2_u16_acc2, 16, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_sse2, xnn_bf16_f32acc_rsum2_ukernel__sse2_u32_acc4, 32, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ENABLE_SSE2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_avx2, xnn_bf16_f32acc_rsum2_ukernel__avx2_u8, 8, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx2, xnn_bf16_f32acc_rsum2_ukernel__avx2_u16_acc2, 16, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx2, xnn_bf16_f32acc_rsum2_ukernel__avx2_u32_acc4, 32, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ENABLE_AVX512F && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_avx512f, xnn_bf16_f32acc_rsum2_ukernel__avx512f_u16, 16, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512f, xnn_bf16_f32acc_rsum2_ukernel__avx512f_u32_acc2, 32, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512f, xnn_bf16_f32acc_rsum2_ukernel__avx512f_u64_acc4, 64, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ENABLE_AVX512F && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ENABLE_AVX512BF16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_avx512bf16, xnn_bf16_f32acc_rsum2_ukernel__avx512bf16_u32, 32, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512bf16, xnn_bf16_f32acc_rsum2_ukernel__avx512bf16_u64_acc2, 64, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512bf16, xnn_bf16_f32acc_rsum2_ukernel__avx512bf16_u128_acc4, 128, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ENABLE_AVX512BF16 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
XNN_UKERNEL(xnn_arch_hvx, xnn_bf16_f32acc_rsum2_ukernel__hvx_u64, 64, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_hvx, xnn_bf16_f32acc_rsum2_ukernel__hvx_u128_acc2, 128, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_hvx, xnn_bf16_f32acc_rsum2_ukernel__hvx_u256_acc4, 256, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ARCH_HEXAGON && XNN_ENABLE_HVX

#if XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR
XNN_UKERNEL(xnn_arch_riscv_vector, xnn_bf16_f32acc_rsum2_ukernel__rvv_u2v, 2, true, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_riscv_vector, xnn_bf16_f32acc_rsum2_ukernel__rvv_u4v, 4, true, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ARCH_RISCV && XNN_ENABLE_RISCV_VECTOR

#if XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
XNN_UKERNEL(xnn_arch_none, xnn_bf16_f32acc_rsum2_ukernel__wasmsimd_u8, 8, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_none, xnn_bf16_f32acc_rsum2_ukernel__wasmsimd_u16_acc2, 16, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_none, xnn_bf16_f32acc_rsum2_ukernel__wasmsimd_u32_acc4, 32, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
#endif  // XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD

XNN_UKERNEL(xnn_arch_none, xnn_bf16_f32acc_rsum2_ukernel__scalar_u1, 1, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_none, xnn_bf16_f32acc_rsum2_ukernel__scalar_u2_acc2, 2, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
XNN_UKERNEL(xnn_arch_none, xnn_bf16_f32acc_rsum2_ukernel__scalar_u4_acc4, 4, false, xnn_bfloat16, float, struct xnn_f32_scale_params, xnn_init_f32_scale_scalar_params)
