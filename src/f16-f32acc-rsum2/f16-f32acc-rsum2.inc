// clang-format off
// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.


#if XNN_ARCH_ARM || XNN_ARCH_ARM64
XNN_UKERNEL(xnn_arch_arm_neon_fp16, xnn_f16_f32acc_rsum2_ukernel__neonfp16_u32_acc4, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif  // XNN_ARCH_ARM || XNN_ARCH_ARM64

#if XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u8, 8, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u16, 16, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u24, 24, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u32, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u8_acc2, 8, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u16_acc2, 16, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u24_acc3, 24, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u32_acc2, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u16_acc4, 16, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u32_acc4, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u24_acc6, 24, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__neonfp16arith_u32_acc8, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif  // XNN_ENABLE_ARM_FP16_VECTOR && (XNN_ARCH_ARM || XNN_ARCH_ARM64)

#if XNN_ENABLE_ARM_FP16_FMLAL && XNN_ARCH_ARM64
XNN_UKERNEL(xnn_arch_arm_neon_fp16_fmlal, xnn_f16_f32acc_rsum2_ukernel__neonfp16fmlal_u8_acc2, 8, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_fmlal, xnn_f16_f32acc_rsum2_ukernel__neonfp16fmlal_u16_acc4, 16, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_arm_neon_fp16_fmlal, xnn_f16_f32acc_rsum2_ukernel__neonfp16fmlal_u32_acc8, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif  // XNN_ENABLE_ARM_FP16_FMLAL && XNN_ARCH_ARM64

#if XNN_ARCH_WASMSIMD || XNN_ARCH_WASMRELAXEDSIMD
XNN_UKERNEL(xnn_arch_none, xnn_f16_f32acc_rsum2_ukernel__wasmsimd_u32_acc4, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif

#if XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__f16c_u8, 8, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__f16c_u16, 16, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__f16c_u24, 24, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__f16c_u32, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__f16c_u16_acc2, 16, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__f16c_u24_acc3, 24, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__f16c_u32_acc2, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__f16c_u32_acc4, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif  // XNN_ENABLE_F16C && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ENABLE_FMA3 && XNN_ENABLE_F16C && XNN_ARCH_X86_64
XNN_UKERNEL(xnn_arch_x86_fma3 | xnn_arch_x86_f16c, xnn_f16_f32acc_rsum2_ukernel__fma3_u64_acc8, 64, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif

#if XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u16, 16, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u32, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u48, 48, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u64, 64, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u128, 128, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u128_acc2, 128, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u32_acc2, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u48_acc3, 48, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u64_acc2, 64, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u64_acc4, 64, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_f16_f32acc_rsum2_ukernel__avx512skx_u128_acc4, 128, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif  // XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR
XNN_UKERNEL(xnn_arch_riscv_vector_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__rvvfp16arith_u2v, 2, true, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_riscv_vector_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__rvvfp16arith_u4v, 4, true, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_riscv_vector_fp16_arith, xnn_f16_f32acc_rsum2_ukernel__rvvfp16arith_unordered_u4v, 4, true, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif  // XNN_ARCH_RISCV && XNN_ENABLE_RISCV_FP16_VECTOR

#if XNN_ENABLE_AVX10_2 && XNN_ARCH_X86_64
XNN_UKERNEL(xnn_arch_x86_avx10_2, xnn_f16_f32acc_rsum2_ukernel__avx10_2_u32, 32, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx10_2, xnn_f16_f32acc_rsum2_ukernel__avx10_2_u64_acc2, 64, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_x86_avx10_2, xnn_f16_f32acc_rsum2_ukernel__avx10_2_u128_acc4, 128, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif  // XNN_ENABLE_AVX10_2 && XNN_ARCH_X86_64

#if XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
XNN_UKERNEL(xnn_arch_hvx, xnn_f16_f32acc_rsum2_ukernel__hvx_u64, 64, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_hvx, xnn_f16_f32acc_rsum2_ukernel__hvx_u128_acc2, 128, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_hvx, xnn_f16_f32acc_rsum2_ukernel__hvx_u256_acc4, 256, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
#endif  // XNN_ARCH_HEXAGON && XNN_ENABLE_HVX

XNN_UKERNEL(xnn_arch_none, xnn_f16_f32acc_rsum2_ukernel__scalar_u1, 1, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_none, xnn_f16_f32acc_rsum2_ukernel__scalar_u2_acc2, 2, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
XNN_UKERNEL(xnn_arch_none, xnn_f16_f32acc_rsum2_ukernel__scalar_u4_acc4, 4, false, xnn_float16, float, struct xnn_f16_f32acc_scale_params, xnn_init_f16_f32acc_scale_scalar_params)
