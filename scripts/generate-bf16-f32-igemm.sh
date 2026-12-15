#!/bin/sh
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

#################################### Scalar ###################################
tools/xngen src/bf16-f32-igemm/scalar.c.in -D MR=1 -D NR=4 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-1x4c2-minmax-scalar.c &
tools/xngen src/bf16-f32-igemm/scalar.c.in -D MR=4 -D NR=4 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-4x4c2-minmax-scalar.c &

################################# ARM NEON BF16 ###############################
tools/xngen src/bf16-f32-igemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=1 -D NR=8 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-1x8c2-minmax-neonbf16-bfdot-lane-ld128.c &
tools/xngen src/bf16-f32-igemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=4 -D NR=8 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-4x8c2-minmax-neonbf16-bfdot-lane-ld128.c &
tools/xngen src/bf16-f32-igemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=6 -D NR=8 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-6x8c2-minmax-neonbf16-bfdot-lane-ld128.c &
tools/xngen src/bf16-f32-igemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=1 -D NR=16 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-1x16c2-minmax-neonbf16-bfdot-lane-ld128.c &
tools/xngen src/bf16-f32-igemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=4 -D NR=16 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-4x16c2-minmax-neonbf16-bfdot-lane-ld128.c &

################################## AVX512BF16 #################################
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=1 -D NR=16 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-1x16c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=1 -D NR=32 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-1x32c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=4 -D NR=16 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-4x16c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=4 -D NR=32 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-4x32c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=5 -D NR=16 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-5x16c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=5 -D NR=32 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-5x32c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=6 -D NR=16 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-6x16c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=6 -D NR=32 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-6x32c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=7 -D NR=16 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-7x16c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=7 -D NR=32 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-7x32c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=8 -D NR=16 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-8x16c2-minmax-avx512bf16-broadcast.c &
tools/xngen src/bf16-f32-igemm/avx512bf16-broadcast.c.in -D MR=8 -D NR=32 -o src/bf16-f32-igemm/gen/bf16-f32-igemm-8x32c2-minmax-avx512bf16-broadcast.c &

wait
