#
# Microkernel filenames lists for avx10_2.
#
# Auto-generated file. Do not edit!
#   Generator: tools/update-microkernels.py
#

# buildifier: disable=module-docstring
PROD_AVX10_2_MICROKERNEL_SRCS = [
    "src/f16-gemm/gen/f16-gemm-1x32c2-minmax-avx10_2-broadcast-acc2.c",
    "src/f16-gemm/gen/f16-gemm-1x64c2-minmax-avx10_2-broadcast-acc2.c",
    "src/f16-gemm/gen/f16-gemm-4x32c2-minmax-avx10_2-broadcast.c",
    "src/f16-gemm/gen/f16-gemm-10x32c2-minmax-avx10_2-broadcast.c",
    "src/f16-igemm/gen/f16-igemm-1x32c2-minmax-avx10_2-broadcast-acc2.c",
    "src/f16-igemm/gen/f16-igemm-1x64c2-minmax-avx10_2-broadcast-acc2.c",
    "src/f16-igemm/gen/f16-igemm-4x32c2-minmax-avx10_2-broadcast.c",
    "src/f16-igemm/gen/f16-igemm-4x64c2-minmax-avx10_2-broadcast.c",
    "src/f16-igemm/gen/f16-igemm-8x64c2-minmax-avx10_2-broadcast.c",
    "src/f16-igemm/gen/f16-igemm-10x32c2-minmax-avx10_2-broadcast.c",
]

NON_PROD_AVX10_2_MICROKERNEL_SRCS = [
]

ALL_AVX10_2_MICROKERNEL_SRCS = PROD_AVX10_2_MICROKERNEL_SRCS + NON_PROD_AVX10_2_MICROKERNEL_SRCS
