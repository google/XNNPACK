#!/bin/sh
# Copyright 2024-2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

#################################### NEON #####################################
tools/xngen src/f16-f32acc-rdsum2/neon.c.in -D ARCH=neonfp16arith -D CHANNELS_BATCHES=16,32,64 -D ACCUMULATORS=7 -o src/f16-f32acc-rdsum2/gen/f16-f32acc-rdsum2-7p7x-minmax-neonfp16arith.c &
tools/xngen src/f16-f32acc-rdsum2/neon.c.in -D ARCH=neonfp16 -D CHANNELS_BATCHES=16 -D ACCUMULATORS=7 -o src/f16-f32acc-rdsum2/gen/f16-f32acc-rdsum2-7p7x-neonfp16.c &

################################## x86 AVX ####################################
tools/xngen src/f16-f32acc-rdsum2/avx.c.in -D CHANNELS_BATCHES=16,32,64,128 -D ACCUMULATORS=7 -o src/f16-f32acc-rdsum2/gen/f16-f32acc-rdsum2-7p7x-f16c.c &

################################## x86 AVX512 #################################
tools/xngen src/f16-f32acc-rdsum2/avx512skx.c.in -D CHANNELS_BATCHES=16,32,64,128 -D ACCUMULATORS=7 -o src/f16-f32acc-rdsum2/gen/f16-f32acc-rdsum2-7p7x-avx512skx.c &

################################## RISC-V Vector ##############################
tools/xngen src/f16-f32acc-rdsum2/rvv.c.in -D LMUL=2 -D ACCUMULATORS=7 -o src/f16-f32acc-rdsum2/gen/f16-f32acc-rdsum2-7p7x-minmax-rvvfp16arith-u2v.c &
tools/xngen src/f16-f32acc-rdsum2/rvv.c.in -D LMUL=4 -D ACCUMULATORS=7 -o src/f16-f32acc-rdsum2/gen/f16-f32acc-rdsum2-7p7x-minmax-rvvfp16arith-u4v.c &

#################################### Scalar ###################################
tools/xngen src/f16-f32acc-rdsum2/scalar.c.in -D CHANNELS=4 -D ACCUMULATORS=7 -o src/f16-f32acc-rdsum2/gen/f16-f32acc-rdsum2-7p7x-scalar-u4.c &

wait
