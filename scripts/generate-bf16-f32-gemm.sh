#!/bin/sh
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

################################### ARM NEON ##################################
tools/xngen src/bf16-f32-gemm/neonfma-lane.c.in -D MR=1 -D NR=8 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-1x8-minmax-aarch64-neonfma-lane-ld64.c &
tools/xngen src/bf16-f32-gemm/neonfma-lane.c.in -D MR=4 -D NR=8 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-4x8-minmax-aarch64-neonfma-lane-ld64.c &
tools/xngen src/bf16-f32-gemm/neonfma-lane.c.in -D MR=6 -D NR=8 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-6x8-minmax-aarch64-neonfma-lane-ld64.c &
tools/xngen src/bf16-f32-gemm/neonfma-lane.c.in -D MR=1 -D NR=16 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-1x16-minmax-aarch64-neonfma-lane-ld64.c &
tools/xngen src/bf16-f32-gemm/neonfma-lane.c.in -D MR=4 -D NR=16 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-4x16-minmax-aarch64-neonfma-lane-ld64.c &

################################# ARM NEON BF16 ###############################
tools/xngen src/bf16-f32-gemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=1 -D NR=8 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-1x8c2-minmax-neonbf16-bfdot-lane-ld128.c &
tools/xngen src/bf16-f32-gemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=4 -D NR=8 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-4x8c2-minmax-neonbf16-bfdot-lane-ld128.c &
tools/xngen src/bf16-f32-gemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=6 -D NR=8 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-6x8c2-minmax-neonbf16-bfdot-lane-ld128.c &
tools/xngen src/bf16-f32-gemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=1 -D NR=16 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-1x16c2-minmax-neonbf16-bfdot-lane-ld128.c &
tools/xngen src/bf16-f32-gemm/c2-neonbf16-bfdot-lane-ld128.c.in -D MR=4 -D NR=16 -o src/bf16-f32-gemm/gen/bf16-f32-gemm-4x16c2-minmax-neonbf16-bfdot-lane-ld128.c &

wait
