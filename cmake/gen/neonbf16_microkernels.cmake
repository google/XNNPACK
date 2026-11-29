# Copyright 2022 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Description: microkernel filename lists for neonbf16
#
# Auto-generated file. Do not edit!
#   Generator: tools/update-microkernels.py


SET(PROD_NEONBF16_MICROKERNEL_SRCS
  src/bf16-f32-dwconv/gen/bf16-f32-dwconv-3p8c-minmax-neonbf16.c
  src/bf16-f32-dwconv/gen/bf16-f32-dwconv-4p8c-minmax-neonbf16.c
  src/bf16-f32-dwconv/gen/bf16-f32-dwconv-9p8c-minmax-neonbf16.c
  src/bf16-f32-dwconv/gen/bf16-f32-dwconv-25p8c-minmax-neonbf16-acc2.c
  src/bf16-f32-gemm/gen/bf16-f32-gemm-1x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32-gemm/gen/bf16-f32-gemm-6x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32-igemm/gen/bf16-f32-igemm-1x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32-igemm/gen/bf16-f32-igemm-6x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-neonbf16.c
  src/bf16-vbinary/gen/bf16-vadd-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vaddc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vdiv-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vdivc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vmax-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vmaxc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vmin-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vminc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vmul-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vmulc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vprelu-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vpreluc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vrdivc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vrpreluc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vrsubc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vsqrdiff-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vsqrdiffc-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vsub-neonbf16-u16.c
  src/bf16-vbinary/gen/bf16-vsubc-neonbf16-u16.c
  src/f32-bf16-vcvt/gen/f32-bf16-vcvt-neonbf16-u16.c)

SET(NON_PROD_NEONBF16_MICROKERNEL_SRCS
  src/bf16-f32-dwconv/gen/bf16-f32-dwconv-3p16c-minmax-neonbf16.c
  src/bf16-f32-dwconv/gen/bf16-f32-dwconv-4p16c-minmax-neonbf16.c
  src/bf16-f32-dwconv/gen/bf16-f32-dwconv-9p16c-minmax-neonbf16.c
  src/bf16-f32-dwconv/gen/bf16-f32-dwconv-25p16c-minmax-neonbf16-acc2.c
  src/bf16-f32-gemm/gen/bf16-f32-gemm-1x16c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32-gemm/gen/bf16-f32-gemm-4x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32-gemm/gen/bf16-f32-gemm-4x16c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32-igemm/gen/bf16-f32-igemm-1x16c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32-igemm/gen/bf16-f32-igemm-4x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-f32-igemm/gen/bf16-f32-igemm-4x16c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-gemm/gen/bf16-gemm-1x4c8-minmax-neonbf16-bfdot.c
  src/bf16-gemm/gen/bf16-gemm-1x4c8-minmax-neonbf16-bfmlal.c
  src/bf16-gemm/gen/bf16-gemm-1x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-gemm/gen/bf16-gemm-2x4c8-minmax-neonbf16-bfdot.c
  src/bf16-gemm/gen/bf16-gemm-2x4c8-minmax-neonbf16-bfmlal.c
  src/bf16-gemm/gen/bf16-gemm-3x4c8-minmax-neonbf16-bfdot.c
  src/bf16-gemm/gen/bf16-gemm-3x4c8-minmax-neonbf16-bfmlal.c
  src/bf16-gemm/gen/bf16-gemm-4x4c8-minmax-neonbf16-bfdot.c
  src/bf16-gemm/gen/bf16-gemm-4x4c8-minmax-neonbf16-bfmlal.c
  src/bf16-gemm/gen/bf16-gemm-4x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-gemm/gen/bf16-gemm-5x4c8-minmax-neonbf16-bfdot.c
  src/bf16-gemm/gen/bf16-gemm-5x4c8-minmax-neonbf16-bfmlal.c
  src/bf16-gemm/gen/bf16-gemm-5x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-gemm/gen/bf16-gemm-6x8c2-minmax-neonbf16-bfdot-lane-ld128.c
  src/bf16-vbinary/gen/bf16-vadd-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vaddc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vdiv-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vdivc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vmax-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vmaxc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vmin-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vminc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vmul-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vmulc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vprelu-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vpreluc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vrdivc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vrpreluc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vrsubc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vsqrdiff-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vsqrdiffc-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vsub-neonbf16-u8.c
  src/bf16-vbinary/gen/bf16-vsubc-neonbf16-u8.c
  src/f32-bf16-vcvt/gen/f32-bf16-vcvt-neonbf16-u8.c)

SET(ALL_NEONBF16_MICROKERNEL_SRCS ${PROD_NEONBF16_MICROKERNEL_SRCS} ${NON_PROD_NEONBF16_MICROKERNEL_SRCS})
