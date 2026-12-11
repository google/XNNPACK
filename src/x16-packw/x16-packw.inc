// clang-format off
// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// Arguments are:
// XNN_UKERNEL(arch, ukernel, nr, kr, sr, kblock, nr_scale)

XNN_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_goi_ukernel_x8__scalar_int_u4, 8, 1, 1, 4, 1)
XNN_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_goi_ukernel_x16__scalar_int_u4, 16, 1, 1, 4, 1)
XNN_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_goi_ukernel_x32__scalar_int_u4, 32, 1, 1, 4, 1)
XNN_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_goi_ukernel_x64__scalar_int_u4, 64, 1, 1, 4, 1)

XNN_GIO_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_gio_ukernel_x2__scalar, 2, 1, 1, 1, 1)
XNN_GIO_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_gio_ukernel_x4__scalar, 4, 1, 1, 1, 1)
XNN_GIO_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_gio_ukernel_x8__scalar, 8, 1, 1, 1, 1)
XNN_GIO_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_gio_ukernel_x16__scalar, 16, 1, 1, 1, 1)
XNN_GIO_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_gio_ukernel_x32__scalar, 32, 1, 1, 1, 1)
XNN_GIO_UKERNEL(xnn_arch_none, xnn_x16_packw_gemm_gio_ukernel_x64__scalar, 64, 1, 1, 1, 1)

#if XNN_ARCH_ARM || XNN_ARCH_ARM64
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u4, 8, 1, 1, 4, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u4_prfm, 8, 1, 1, 4, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8, 8, 1, 1, 8, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u8_prfm, 8, 1, 1, 8, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u12, 8, 1, 1, 12, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u12_prfm, 8, 1, 1, 12, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u16, 8, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x8__neon_ld4lane_u16_prfm, 8, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u4, 16, 1, 1, 4, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u4_prfm, 16, 1, 1, 4, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8, 16, 1, 1, 8, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u8_prfm, 16, 1, 1, 8, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u12, 16, 1, 1, 12, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u12_prfm, 16, 1, 1, 12, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u16, 16, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_x16_packw_gemm_goi_ukernel_x16__neon_ld4lane_u16_prfm, 16, 1, 1, 16, 1)
#endif  // XNN_ARCH_ARM || XNN_ARCH_ARM64

#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86_64 || XNN_ARCH_X86)
XNN_UKERNEL(xnn_arch_x86_avx2, xnn_x16_packw_gemm_goi_ukernel_x8__avx2_u16, 8, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx2, xnn_x16_packw_gemm_goi_ukernel_x8__avx2_u16_prfm, 8, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx2, xnn_x16_packw_gemm_goi_ukernel_x16__avx2_u16, 16, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx2, xnn_x16_packw_gemm_goi_ukernel_x16__avx2_u16_prfm, 16, 1, 1, 16, 1)
#endif  // XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ENABLE_AVX256SKX && (XNN_ARCH_X86_64 || XNN_ARCH_X86)
XNN_UKERNEL(xnn_arch_x86_avx256skx, xnn_x16_packw_gemm_goi_ukernel_x8__avx256skx_u16, 8, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx256skx, xnn_x16_packw_gemm_goi_ukernel_x8__avx256skx_u16_prfm, 8, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx256skx, xnn_x16_packw_gemm_goi_ukernel_x16__avx256skx_u16, 16, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx256skx, xnn_x16_packw_gemm_goi_ukernel_x16__avx256skx_u16_prfm, 16, 1, 1, 16, 1)
#endif  // XNN_ENABLE_AVX256SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86_64 || XNN_ARCH_X86)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16, 32, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x32__avx512skx_u16_prfm, 32, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x64__avx512skx_u16, 64, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x64__avx512skx_u16_prfm, 64, 1, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x16c2__avx512skx_u16, 16, 2, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x16c2__avx512skx_u16_prfm, 16, 2, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x32c2__avx512skx_u16, 32, 2, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x32c2__avx512skx_u16_prfm, 32, 2, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x64c2__avx512skx_u16, 64, 2, 1, 16, 1)
XNN_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_goi_ukernel_x64c2__avx512skx_u16_prfm, 64, 2, 1, 16, 1)
XNN_GIO_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_gio_ukernel_x16c2__avx512skx_u2, 16, 2, 1, 2, 1)
XNN_GIO_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_gio_ukernel_x16c2__avx512skx_u2_prfm, 16, 2, 1, 2, 1)
XNN_GIO_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_gio_ukernel_x32c2__avx512skx_u2, 32, 2, 1, 2, 1)
XNN_GIO_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_gio_ukernel_x32c2__avx512skx_u2_prfm, 32, 2, 1, 2, 1)
XNN_GIO_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_gio_ukernel_x64c2__avx512skx_u2, 64, 2, 1, 2, 1)
XNN_GIO_UKERNEL(xnn_arch_x86_avx512skx, xnn_x16_packw_gemm_gio_ukernel_x64c2__avx512skx_u2_prfm, 64, 2, 1, 2, 1)
#endif  // XNN_ENABLE_AVX512SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)

#if XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
XNN_UKERNEL(xnn_arch_hvx, xnn_x16_packw_gemm_goi_ukernel_x64c2__hvx, 64, 2, 1, 2, 1)
XNN_GIO_UKERNEL(xnn_arch_hvx, xnn_x16_packw_gemm_gio_ukernel_x64c2__hvx, 64, 2, 1, 2, 1)
#endif  // XNN_ARCH_HEXAGON && XNN_ENABLE_HVX
