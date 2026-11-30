#!/bin/sh
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

################################# ARM NEONBF16 ################################
tools/xngen src/bf16-f32acc-rsum2/neonbf16.c.in -D BATCH_TILES=8,16,32 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-neonbf16.c &

################################### ARM NEON ##################################
tools/xngen src/bf16-f32acc-rsum2/neon.c.in -D BATCH_TILES=8,16,32 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-neon.c &

################################### x86 SSE2 ##################################
tools/xngen src/bf16-f32acc-rsum2/sse2.c.in -D BATCH_TILES=8,16,32 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-sse2.c &

################################### x86 AVX2 ##################################
tools/xngen src/bf16-f32acc-rsum2/avx2.c.in -D BATCH_TILES=8,16,32 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-avx2.c &

################################## x86 AVX512F ################################
tools/xngen src/bf16-f32acc-rsum2/avx512f.c.in -D BATCH_TILES=16,32,64 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-avx512f.c &

################################ x86 AVX512BF16 ###############################
tools/xngen src/bf16-f32acc-rsum2/avx512bf16.c.in -D BATCH_TILES=32,64,128 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-avx512bf16.c &

################################# Hexagon HVX #################################
tools/xngen src/bf16-f32acc-rsum2/hvx.c.in -D BATCH_TILES=64,128,256 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-hvx.c &

################################## RISC-V Vector ##############################
tools/xngen src/bf16-f32acc-rsum2/rvv.c.in -D LMUL=2 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-rvv-u2v.c &
tools/xngen src/bf16-f32acc-rsum2/rvv.c.in -D LMUL=4 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-rvv-u4v.c &

################################### Wasm SIMD #################################
tools/xngen src/bf16-f32acc-rsum2/wasmsimd.c.in -D BATCH_TILES=8,16,32 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-wasmsimd.c &

#################################### Scalar ###################################
tools/xngen src/bf16-f32acc-rsum2/scalar.c.in -D BATCH_TILES=1,2,4 -o src/bf16-f32acc-rsum2/gen/bf16-f32acc-rsum2-scalar.c &

wait
