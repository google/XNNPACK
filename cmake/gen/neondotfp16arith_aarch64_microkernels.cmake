# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Description: microkernel filename lists for neondotfp16arith_aarch64
#
# Auto-generated file. Do not edit!
#   Generator: tools/update-microkernels.py


SET(PROD_NEONDOTFP16ARITH_AARCH64_ASM_MICROKERNEL_SRCS
  src/qd8-f16-qc8w-gemm/gen/qd8-f16-qc8w-gemm-4x16c4-minmax-asm-aarch64-neondot-ld128.S
  src/qd8-f16-qc8w-gemm/gen/qd8-f16-qc8w-gemm-4x16c4-minmax-asm-aarch64-neondotfp16arith-cortex-a55.S
  src/qd8-f16-qc8w-igemm/gen/qd8-f16-qc8w-igemm-4x16c4-minmax-asm-aarch64-neondot-cortex-a55.S
  src/qd8-f16-qc8w-igemm/gen/qd8-f16-qc8w-igemm-4x16c4-minmax-asm-aarch64-neondot-ld128.S)

SET(NON_PROD_NEONDOTFP16ARITH_AARCH64_ASM_MICROKERNEL_SRCS)

SET(ALL_NEONDOTFP16ARITH_AARCH64_ASM_MICROKERNEL_SRCS ${PROD_NEONDOTFP16ARITH_AARCH64_ASM_MICROKERNEL_SRCS} ${NON_PROD_NEONDOTFP16ARITH_AARCH64_ASM_MICROKERNEL_SRCS})
