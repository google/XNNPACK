# Copyright 2022 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Description: microkernel filename lists for sme
#
# Auto-generated file. Do not edit!
#   Generator: tools/update-microkernels.py


SET(PROD_SME_MICROKERNEL_SRCS
  src/f32-dwconv/f32-dwconv-9p4xvc-minmax-sme.c
  src/pqd8-f32-qc8w-igemm/pqd8-f32-qc8w-igemm-32x32c4-minmax-sme.c)

SET(NON_PROD_SME_MICROKERNEL_SRCS
  src/f32-dwconv/f32-dwconv-9p1vc-minmax-sme.c
  src/pf32-qc4w-gemm/pf32-qc4w-gemm-1x32-minmax-sme.c
  src/pf32-qc4w-gemm/pf32-qc4w-gemm-32x32-minmax-sme.c
  src/pf32-qc8w-gemm/pf32-qc8w-gemm-1x32-minmax-sme.c
  src/pf32-qc8w-gemm/pf32-qc8w-gemm-32x32-minmax-sme.c
  src/pqs8-f32-qc8w-igemm/pqs8-f32-qc8w-igemm-32x32c4-minmax-sme.c
  src/pqs8-qc4w-gemm/pqs8-qc4w-gemm-1x32c4-minmax-sme.c
  src/pqs8-qc4w-gemm/pqs8-qc4w-gemm-32x32c4-minmax-sme.c
  src/pqs8-qc8w-gemm/pqs8-qc8w-gemm-1x32c4-minmax-sme.c
  src/pqs8-qc8w-gemm/pqs8-qc8w-gemm-32x32c4-minmax-sme.c
  src/qp8-f32-qb4w-gemm/qp8-f32-qb4w-gemm-1x16c8s2-minmax-sme.c
  src/qp8-f32-qb4w-gemm/qp8-f32-qb4w-gemm-32x16c8s2-minmax-sme.c
  src/x8-pack-lh/x8-packlh-igemm-sme.c
  src/x8-pack-lh/x8-packlh-sme.c
  src/x8-packq/x8-packq-f32qp8-sme.c
  src/x16-pack-lh/x16-packlh-igemm-sme.c
  src/x32-pack-lh/x32-packlh-igemm-sme.c
  src/x32-pack-lh/x32-packlh-sme.c)

SET(ALL_SME_MICROKERNEL_SRCS ${PROD_SME_MICROKERNEL_SRCS} ${NON_PROD_SME_MICROKERNEL_SRCS})
