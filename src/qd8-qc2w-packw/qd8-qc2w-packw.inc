// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// clang-format off

// Arguments are:
// XNN_UKERNEL(arch, ukernel, nr, kr, sr, kblock, nr_scale, izp)
// kblock is in 2 bit elements (crumbs).

#if XNN_ENABLE_AVX2 && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_avx2, xnn_qd8_qc2w_packw_gemm_goi_ukernel_x8c8__avx2_prfm, 8, 8, 1, 128, 1, 1)
#endif

#if XNN_ENABLE_AVX256SKX && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_avx256skx, xnn_qd8_qc2w_packw_gemm_goi_ukernel_x16c8__avx256skx_prfm, 16, 8, 1, 128, 1, 1)
#endif

#if XNN_ENABLE_AVX256VNNI && (XNN_ARCH_X86 || XNN_ARCH_X86_64)
XNN_UKERNEL(xnn_arch_x86_avx256vnni, xnn_qd8_qc2w_packw_gemm_goi_ukernel_x64c4__avx256vnni_prfm, 64, 4, 1, 128, 1, 1)
#endif

#if XNN_ARCH_ARM || XNN_ARCH_ARM64
XNN_UKERNEL(xnn_arch_arm_neon, xnn_qd8_qc2w_packw_gemm_goi_ukernel_x8c4__neon_prfm, 8, 4, 1, 128, 1, 1)
XNN_UKERNEL(xnn_arch_arm_neon, xnn_qd8_qc2w_packw_gemm_goi_ukernel_x8c8__neon_prfm, 8, 8, 1, 128, 1, 1)
#endif

#if XNN_ENABLE_HVX && XNN_ARCH_HEXAGON
XNN_UKERNEL(xnn_arch_hvx, xnn_qd8_qc2w_packw_gemm_goi_ukernel_x64c4__hvx_prfm, 64, 4, 1, 512, 1, 1)
XNN_UKERNEL(xnn_arch_hvx, xnn_qd8_qc2w_packw_gemm_goi_ukernel_x128c4__hvx_prfm, 128, 4, 1, 512, 1, 1)
#endif
