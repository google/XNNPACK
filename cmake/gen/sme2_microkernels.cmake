# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Description: microkernel filename lists for sme2
#
# Auto-generated file. Do not edit!
#   Generator: tools/update-microkernels.py


SET(PROD_SME2_MICROKERNEL_SRCS
  src/f32-dwconv/f32-dwconv-9p1vc-minmax-sme2.c
  src/f32-dwconv/f32-dwconv-9p4xvc-minmax-sme2.c
  src/pqd8-f32-qc8w-igemm/pqd8-f32-qc8w-igemm-32x32c4-minmax-sme2.c)

SET(NON_PROD_SME2_MICROKERNEL_SRCS
  src/pf16-f16-f16-igemm/pf16-f16-f16-igemm-32x32c2-minmax-sme2.c
  src/pf16-gemm/pf16-gemm-1x32c2-minmax-sme2.c
  src/pf16-gemm/pf16-gemm-32x32c2-minmax-sme2.c
  src/pf32-gemm/pf32-gemm-1x32-minmax-sme2.c
  src/pf32-gemm/pf32-gemm-32x32-minmax-sme2.c
  src/pf32-igemm/pf32-igemm-32x32-minmax-sme2.c
  src/pf32-qc4w-gemm/pf32-qc4w-gemm-1x32-minmax-sme2.c
  src/pf32-qc4w-gemm/pf32-qc4w-gemm-32x32-minmax-sme2.c
  src/pf32-qc8w-gemm/pf32-qc8w-gemm-1x32-minmax-sme2.c
  src/pf32-qc8w-gemm/pf32-qc8w-gemm-32x32-minmax-sme2.c
  src/pqs8-f32-qc8w-igemm/pqs8-f32-qc8w-igemm-32x32c4-minmax-sme2.c
  src/pqs8-qc4w-gemm/pqs8-qc4w-gemm-1x32c4-minmax-sme2.c
  src/pqs8-qc4w-gemm/pqs8-qc4w-gemm-32x32c4-minmax-sme2.c
  src/pqs8-qc8w-gemm/pqs8-qc8w-gemm-1x32c4-minmax-sme2.c
  src/pqs8-qc8w-gemm/pqs8-qc8w-gemm-32x32c4-minmax-sme2.c
  src/qp8-f32-qb4w-gemm/qp8-f32-qb4w-gemm-32x16c8s2-minmax-sme2.c
  src/qp8-f32-qc4w-gemm/qp8-f32-qc4w-gemm-1x32c4-minmax-sme2.c
  src/qp8-f32-qc4w-gemm/qp8-f32-qc4w-gemm-32x32c4-minmax-sme2.c
  src/qp8-f32-qc8w-gemm/qp8-f32-qc8w-gemm-1x32c4-minmax-sme2.c
  src/qp8-f32-qc8w-gemm/qp8-f32-qc8w-gemm-32x32c4-minmax-sme2.c
  src/x8-pack-lh/x8-packlh-sme2.c
  src/x8-packq/x8-packq-f32qp8-sme2.c
  src/x16-pack-lh/x16-packlh-sme2.c
  src/x32-pack-lh/x32-packlh-sme2.c)

SET(ALL_SME2_MICROKERNEL_SRCS ${PROD_SME2_MICROKERNEL_SRCS} ${NON_PROD_SME2_MICROKERNEL_SRCS})
