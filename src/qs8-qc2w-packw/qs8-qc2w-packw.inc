// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// clang-format off

// Arguments are:
// XNN_UKERNEL(arch, ukernel, nr, kr, sr, kblock, nr_scale, izp)
// kblock is in 2 bit elements (crumbs).

#if XNN_ARCH_ARM || XNN_ARCH_ARM64
XNN_UKERNEL(xnn_arch_arm_neon, xnn_qs8_qc2w_packw_gemm_goi_ukernel_x8c4__neon_prfm, 8, 4, 1, 128, 1, 0)
#endif
