#!/bin/sh
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

################################# SIMD wrappers ###############################
tools/xngen src/f32-vcbrt/simd-rcbrt.c.in -D ARCH=scalar          -D BATCH_TILES=1    -o src/f32-vcbrt/gen/f32-vcbrt-scalar-rcbrt.c &
tools/xngen src/f32-vcbrt/simd-rcbrt.c.in -D ARCH=avx2            -D BATCH_TILES=32   -o src/f32-vcbrt/gen/f32-vcbrt-avx2-rcbrt.c &
tools/xngen src/f32-vcbrt/simd-rcbrt.c.in -D ARCH=avx512f         -D BATCH_TILES=32   -o src/f32-vcbrt/gen/f32-vcbrt-avx512f-rcbrt.c &
tools/xngen src/f32-vcbrt/simd-rcbrt.c.in -D ARCH=neon            -D BATCH_TILES=16   -o src/f32-vcbrt/gen/f32-vcbrt-neon-rcbrt.c &
tools/xngen src/f32-vcbrt/wasmsimd-rcbrt.c.in -D ARCH=wasmsimd        -D BATCH_TILES=4    -o src/f32-vcbrt/gen/f32-vcbrt-wasmsimd-rcbrt.c &
tools/xngen src/f32-vcbrt/wasmsimd-rcbrt.c.in -D ARCH=wasmrelaxedsimd -D BATCH_TILES=4    -o src/f32-vcbrt/gen/f32-vcbrt-wasmrelaxedsimd-rcbrt.c &
tools/xngen src/f32-vcbrt/simd-rcbrt.c.in -D ARCH=hvx             -D BATCH_TILES=128  -o src/f32-vcbrt/gen/f32-vcbrt-hvx-rcbrt.c &

################################### RISC-V Vector #############################
tools/xngen src/f32-vcbrt/rvv-rcbrt.c.in -D LMUL=4 -o src/f32-vcbrt/gen/f32-vcbrt-rvv-rcbrt-u4v.c &

wait
