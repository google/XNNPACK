#!/bin/sh
# Copyright 2023-2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

################################# ARM NEONFP16 ################################
tools/xngen src/f16-f32acc-rsum2/neonfp16arith.c.in -D BATCH_TILES=8,16,24,32 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-neonfp16arith.c &

################################## ARM SVE2.1 #################################
tools/xngen src/f16-f32acc-rsum2/sve2p1.c.in -D VECS_LIST=1,2,4 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-sve2p1.c &

################################### ARM SME2 ##################################
tools/xngen src/f16-f32acc-rsum2/sme2.c.in -D VECS_LIST=1,2,4 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-sme2.c &

################################### x86 F16C ##################################
tools/xngen src/f16-f32acc-rsum2/f16c.c.in -D BATCH_TILES=8,16,24,32 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-f16c.c &

################################## x86 AVX512 #################################
tools/xngen src/f16-f32acc-rsum2/avx512skx.c.in -D BATCH_TILES=16,32,48,64,128 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-avx512skx.c &

################################# x86 AVX10.2 #################################
tools/xngen src/f16-f32acc-rsum2/avx10_2.c.in -D BATCH_TILES=32,64,128 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-avx10_2.c &

################################# Hexagon HVX #################################
tools/xngen src/f16-f32acc-rsum2/hvx.c.in -D BATCH_TILES=64,128,256 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-hvx.c &

################################## RISC-V Vector ##############################
tools/xngen src/f16-f32acc-rsum2/rvv.c.in -D LMUL=2 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-rvvfp16arith-u2v.c &
tools/xngen src/f16-f32acc-rsum2/rvv.c.in -D LMUL=4 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-rvvfp16arith-u4v.c &

#################################### Scalar ###################################
tools/xngen src/f16-f32acc-rsum2/scalar.c.in -D BATCH_TILES=1,2,4 -o src/f16-f32acc-rsum2/gen/f16-f32acc-rsum2-scalar.c &

wait
