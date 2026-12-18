#!/bin/sh
# Copyright 2023 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

#################################### Scalar ###################################
### Generic C micro-kernels
tools/xngen src/x8-packw/scalar.c.in -D NR=2  -D KBLOCK=2 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x2-gemm-goi-scalar-u2.c &
tools/xngen src/x8-packw/scalar.c.in -D NR=4  -D KBLOCK=2 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x4-gemm-goi-scalar-u2.c &
tools/xngen src/x8-packw/scalar.c.in -D NR=8  -D KBLOCK=2 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x8-gemm-goi-scalar-u2.c &
tools/xngen src/x8-packw/scalar.c.in -D NR=16 -D KBLOCK=2 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x16-gemm-goi-scalar-u2.c &
tools/xngen src/x8-packw/scalar.c.in -D NR=32 -D KBLOCK=2 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x32-gemm-goi-scalar-u2.c &

tools/xngen src/x8-packw/scalar.c.in -D NR=2  -D KBLOCK=4 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x2-gemm-goi-scalar-u4.c &
tools/xngen src/x8-packw/scalar.c.in -D NR=4  -D KBLOCK=4 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x4-gemm-goi-scalar-u4.c &
tools/xngen src/x8-packw/scalar.c.in -D NR=8  -D KBLOCK=4 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x8-gemm-goi-scalar-u4.c &
tools/xngen src/x8-packw/scalar.c.in -D NR=16 -D KBLOCK=4 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x16-gemm-goi-scalar-u4.c &
tools/xngen src/x8-packw/scalar.c.in -D NR=32 -D KBLOCK=4 -D TYPE=int8_t -o src/x8-packw/gen/x8-packw-x32-gemm-goi-scalar-u4.c &

### C4 packing
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=8   -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x8c4-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=16  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x16c4-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=32  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x32c4-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=64  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x64c4-gemm-goi-scalar.c &
# The following file names limit these microkernels to hexagon
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=96  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x96c4-gemm-goi-hvx.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=128 -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x128c4-gemm-goi-hvx-scalar.c &

### C8 packing
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=4  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x4c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-scalar.c &

tools/xngen src/x8-packw/kr-scalar.c.in -D NR=4  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x4c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x8c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x16c8-gemm-goi-scalar.c &

### C8 GIO packing
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=8   -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -o src/x8-packw/gen/x8-packw-x8c8-gemm-gio-scalar.c &

tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=8   -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x8c4-gemm-gio-scalar.c &
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=16  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x16c4-gemm-gio-scalar.c &
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=32  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x32c4-gemm-gio-scalar.c &
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=64  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x64c4-gemm-gio-scalar.c &
# The following file names limit these microkernels to hexagon
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=96  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x96c4-gemm-gio-hvx.c &
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=128 -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x128c4-gemm-gio-hvx-scalar.c &

tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=4  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x4c8-gemm-gio-scalar.c &
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-gio-scalar.c &
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-gio-scalar.c &

tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=4  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128   -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x4c8-gemm-gio-scalar.c &
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128   -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x8c8-gemm-gio-scalar.c &
tools/xngen src/x8-packw/kr-gio-scalar.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128   -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x16c8-gemm-gio-scalar.c &

### QC4W Scalar packing
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=4  -D KR=8 -D DATATYPE=QS4 -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x4c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x8c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x16c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=32 -D KR=8 -D DATATYPE=QS4 -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x32c8-gemm-goi-scalar.c &

tools/xngen src/x8-packw/kr-scalar.c.in -D NR=4  -D KR=8 -D DATATYPE=QS4 -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x4c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x8c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x16c8-gemm-goi-scalar.c &

### QC4UW Scalar packing
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=4  -D KR=8 -D DATATYPE=QC4UW -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4uw-packw-x4c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=8  -D KR=8 -D DATATYPE=QC4UW -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4uw-packw-x8c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=16 -D KR=8 -D DATATYPE=QC4UW -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4uw-packw-x16c8-gemm-goi-scalar.c &

tools/xngen src/x8-packw/kr-scalar.c.in -D NR=4  -D KR=8 -D DATATYPE=QC4UW -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4uw-packw-x4c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=8  -D KR=8 -D DATATYPE=QC4UW -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4uw-packw-x8c8-gemm-goi-scalar.c &
tools/xngen src/x8-packw/kr-scalar.c.in -D NR=16 -D KR=8 -D DATATYPE=QC4UW -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4uw-packw-x16c8-gemm-goi-scalar.c &

### QC4W SSE2 packing
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=4  -D KR=8 -D DATATYPE=QS4 -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x4c8-gemm-goi-sse2.c &
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x8c8-gemm-goi-sse2.c &
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x16c8-gemm-goi-sse2.c &

tools/xngen src/x8-packw/kr-sse2.c.in -D NR=4  -D KR=8 -D DATATYPE=QS4 -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x4c8-gemm-goi-sse2.c &
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x8c8-gemm-goi-sse2.c &
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x16c8-gemm-goi-sse2.c &

### QC4UW SSE2 packing
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=4  -D KR=8 -D DATATYPE=QC4UW -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4uw-packw-x4c8-gemm-goi-sse2.c &
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=8  -D KR=8 -D DATATYPE=QC4UW -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4uw-packw-x8c8-gemm-goi-sse2.c &
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=16 -D KR=8 -D DATATYPE=QC4UW -D IZP=0   -o src/qs8-qc4w-packw/gen/qs8-qc4uw-packw-x16c8-gemm-goi-sse2.c &

tools/xngen src/x8-packw/kr-sse2.c.in -D NR=4  -D KR=8 -D DATATYPE=QC4UW -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4uw-packw-x4c8-gemm-goi-sse2.c &
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=8  -D KR=8 -D DATATYPE=QC4UW -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4uw-packw-x8c8-gemm-goi-sse2.c &
tools/xngen src/x8-packw/kr-sse2.c.in -D NR=16 -D KR=8 -D DATATYPE=QC4UW -D IZP=128 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4uw-packw-x16c8-gemm-goi-sse2.c &


### AVXVNNI micro-kernels
### C4 packing for AMX
tools/xngen src/x8-packw/c4-avxvnni.c.in -D NR=64 -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-packw/gen/qs8-packw-x64c4-gemm-goi-avx256vnni-prfm.c &

### C8 packing
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-avxvnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-avxvnni-prfm.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x8c8-gemm-goi-avxvnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x8c8-gemm-goi-avxvnni-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-avx256vnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-avx256vnni-prfm.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x8c8-gemm-goi-avx256vnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x8c8-gemm-goi-avx256vnni-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-avxvnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-avxvnni-prfm.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x16c8-gemm-goi-avxvnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x16c8-gemm-goi-avxvnni-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-avx256vnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-avx256vnni-prfm.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x16c8-gemm-goi-avx256vnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=128 -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x16c8-gemm-goi-avx256vnni-prfm.c &

### GIO packing
tools/xngen src/x8-packw/kr-gio-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -D AVX=2 -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-gio-avxvnni.c &
tools/xngen src/x8-packw/kr-gio-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -D AVX=2 -D PREFETCH=1 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-gio-avxvnni-prfm.c &

# X8 packing
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/x8-packw/gen/x8-packw-x8c8-gemm-goi-avx2.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/x8-packw/gen/x8-packw-x8c8-gemm-goi-avx2-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/x8-packw/gen/x8-packw-x8c8-gemm-goi-avx256skx.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/x8-packw/gen/x8-packw-x8c8-gemm-goi-avx256skx-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/x8-packw/gen/x8-packw-x16c8-gemm-goi-avx2.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/x8-packw/gen/x8-packw-x16c8-gemm-goi-avx2-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/x8-packw/gen/x8-packw-x16c8-gemm-goi-avx256skx.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/x8-packw/gen/x8-packw-x16c8-gemm-goi-avx256skx-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=MADD -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-avx2-madd.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=MADD -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-avx256skx-madd.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=MADD -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-avx2-madd.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=MADD -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-avx256skx-madd.c &

# QC4W
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x8c8-gemm-goi-avxvnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x8c8-gemm-goi-avxvnni-prfm.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=128  -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x8c8-gemm-goi-avxvnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=128  -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x8c8-gemm-goi-avxvnni-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x8c8-gemm-goi-avx256vnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x8c8-gemm-goi-avx256vnni-prfm.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=128  -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x8c8-gemm-goi-avx256vnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=128  -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x8c8-gemm-goi-avx256vnni-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x16c8-gemm-goi-avxvnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x16c8-gemm-goi-avxvnni-prfm.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=128  -D AVX=2  -D VARIANT=     -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x16c8-gemm-goi-avxvnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=128  -D AVX=2  -D VARIANT=     -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x16c8-gemm-goi-avxvnni-prfm.c &

tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x16c8-gemm-goi-avx256vnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x16c8-gemm-goi-avx256vnni-prfm.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=128  -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x16c8-gemm-goi-avx256vnni.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D TYPE=int8_t -D IZP=128  -D AVX=10 -D VARIANT=     -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-to-qu8-qc4w-packw-x16c8-gemm-goi-avx256vnni-prfm.c &

### QD8 QC2W C8 packing
tools/xngen src/x8-packw/kr-avx2-qc2w.c.in -D NR=8  -D KR=8 -D DATATYPE=QD8 -D AVX=2  -D PREFETCH=1 -o src/qd8-qc2w-packw/gen/qd8-qc2w-packw-x8c8-gemm-goi-avx2-prfm.c &
tools/xngen src/x8-packw/kr-avx2-qc2w.c.in -D NR=16 -D KR=8 -D DATATYPE=QD8 -D AVX=10 -D PREFETCH=1 -o src/qd8-qc2w-packw/gen/qd8-qc2w-packw-x16c8-gemm-goi-avx256skx-prfm.c &
tools/xngen src/x8-packw/c4-avxvnni-qc2w.c.in -D NR=64 -D KR=4 -D DATATYPE=QD8 -D PREFETCH=1 -o src/qd8-qc2w-packw/gen/qd8-qc2w-packw-x64c4-gemm-goi-avx256vnni-prfm.c &

### QS8 QC2W C8 packing
tools/xngen src/x8-packw/kr-avx2-qc2w.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8_TO_QU8 -D AVX=2  -D PREFETCH=1 -o src/qs8-qc2w-packw/gen/qs8-to-qu8-qc2w-packw-x8c8-gemm-goi-avx2-prfm.c &

### QU8 C8 packing
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=8  -D KR=8 -D DATATYPE=QU8 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=MADD -D PREFETCH=0 -o src/qu8-packw/gen/qu8-packw-x8c8-gemm-goi-avx2-madd.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QU8 -D TYPE=int8_t -D IZP=0   -D AVX=2  -D VARIANT=MADD -D PREFETCH=0 -o src/qu8-packw/gen/qu8-packw-x16c8-gemm-goi-avx2-madd.c &
tools/xngen src/x8-packw/kr-avxvnni.c.in -D NR=16 -D KR=8 -D DATATYPE=QU8 -D TYPE=int8_t -D IZP=0   -D AVX=10 -D VARIANT=     -D PREFETCH=0 -o src/qu8-packw/gen/qu8-packw-x16c8-gemm-goi-avx256vnni.c &

### Wasm Relaxed SIMD
### C8 packing
tools/xngen src/x8-packw/kr-wasmdot.c.in -D NR=8  -D KR=8 -D TYPE=int8_t -D IZP=0   -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-wasmrelaxedsimd.c &
tools/xngen src/x8-packw/kr-wasmdot.c.in -D NR=8  -D KR=8 -D TYPE=int8_t -D IZP=128 -o src/qs8-qu8-packw/gen/qs8-qu8-packw-x8c8-gemm-goi-wasmrelaxedsimd.c &

################################### GIO Scalar ###################################
tools/xngen src/x8-packw/gio-scalar.c.in -D NR=2  -o src/x8-packw/gen/x8-packw-x2-gemm-gio-scalar.c &
tools/xngen src/x8-packw/gio-scalar.c.in -D NR=4  -o src/x8-packw/gen/x8-packw-x4-gemm-gio-scalar.c &
tools/xngen src/x8-packw/gio-scalar.c.in -D NR=8  -o src/x8-packw/gen/x8-packw-x8-gemm-gio-scalar.c &
tools/xngen src/x8-packw/gio-scalar.c.in -D NR=16 -o src/x8-packw/gen/x8-packw-x16-gemm-gio-scalar.c &
tools/xngen src/x8-packw/gio-scalar.c.in -D NR=32 -o src/x8-packw/gen/x8-packw-x32-gemm-gio-scalar.c &
tools/xngen src/x8-packw/gio-scalar.c.in -D NR=64 -o src/x8-packw/gen/x8-packw-x64-gemm-gio-scalar.c &

################################## ARM NEON ###################################
tools/xngen src/x8-packw/neon.c.in -D NR=8  -D PREFETCH=0 -D KBLOCK=8  -o src/x8-packw/gen/x8-packw-x8-gemm-goi-neon-u8.c &
tools/xngen src/x8-packw/neon.c.in -D NR=8  -D PREFETCH=1 -D KBLOCK=8  -o src/x8-packw/gen/x8-packw-x8-gemm-goi-neon-u8-prfm.c &
tools/xngen src/x8-packw/neon.c.in -D NR=8  -D PREFETCH=0 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x8-gemm-goi-neon-u16.c &
tools/xngen src/x8-packw/neon.c.in -D NR=8  -D PREFETCH=1 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x8-gemm-goi-neon-u16-prfm.c &
tools/xngen src/x8-packw/neon.c.in -D NR=16 -D PREFETCH=0 -D KBLOCK=8  -o src/x8-packw/gen/x8-packw-x16-gemm-goi-neon-u8.c &
tools/xngen src/x8-packw/neon.c.in -D NR=16 -D PREFETCH=1 -D KBLOCK=8  -o src/x8-packw/gen/x8-packw-x16-gemm-goi-neon-u8-prfm.c &
tools/xngen src/x8-packw/neon.c.in -D NR=16 -D PREFETCH=0 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x16-gemm-goi-neon-u16.c &
tools/xngen src/x8-packw/neon.c.in -D NR=16 -D PREFETCH=1 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x16-gemm-goi-neon-u16-prfm.c &

tools/xngen src/x8-packw/gio-simd.c.in -D BATCH_TILES=16,32,48,64 -D PREFETCH=0 -D KBLOCK=2 -D ARCH=neon -o src/x8-packw/gen/x8-packw-gio-neon-u2.c &

### NEON C4 micro-kernels
tools/xngen src/x8-packw/c4-neon.c.in -D NR=8  -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x8c4-gemm-goi-neondot.c &
tools/xngen src/x8-packw/c4-neon.c.in -D NR=16 -D KR=4 -D DATATYPE=QS8 -D TYPE=int8_t -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x16c4-gemm-goi-neondot.c &

tools/xngen src/x8-packw/c4-neon.c.in -D NR=8  -D KR=4 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0 -o src/x8-packw/gen/x8-packw-x8c4-gemm-goi-neon.c &
tools/xngen src/x8-packw/c4-neon.c.in -D NR=16 -D KR=4 -D DATATYPE=X8  -D TYPE=int8_t -D IZP=0 -o src/x8-packw/gen/x8-packw-x16c4-gemm-goi-neon.c &

tools/xngen src/x8-packw/c4-neon-qc2w.c.in -D NR=8 -D KR=4 -D DATATYPE=QD8 -D PREFETCH=1 -o src/qd8-qc2w-packw/gen/qd8-qc2w-packw-x8c4-gemm-goi-neon-prfm.c &
tools/xngen src/x8-packw/c4-neon-qc2w.c.in -D NR=8 -D KR=4 -D DATATYPE=QS8 -D PREFETCH=1 -o src/qs8-qc2w-packw/gen/qs8-qc2w-packw-x8c4-gemm-goi-neon-prfm.c &

### NEON C8 micro-kernels
tools/xngen src/x8-packw/c8-neon.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D IZP=0 -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-neon.c &
tools/xngen src/x8-packw/c8-neon.c.in -D NR=8  -D KR=8 -D DATATYPE=QS8 -D IZP=0 -D PREFETCH=1 -o src/qs8-packw/gen/qs8-packw-x8c8-gemm-goi-neon-prfm.c &
tools/xngen src/x8-packw/c8-neon.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D IZP=0 -D PREFETCH=0 -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-neon.c &
tools/xngen src/x8-packw/c8-neon.c.in -D NR=16 -D KR=8 -D DATATYPE=QS8 -D IZP=0 -D PREFETCH=1 -o src/qs8-packw/gen/qs8-packw-x16c8-gemm-goi-neon-prfm.c &

tools/xngen src/x8-packw/c8-neon.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D IZP=0 -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x8c8-gemm-goi-neon.c &
tools/xngen src/x8-packw/c8-neon.c.in -D NR=8  -D KR=8 -D DATATYPE=QS4 -D IZP=0 -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x8c8-gemm-goi-neon-prfm.c &
tools/xngen src/x8-packw/c8-neon.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D IZP=0 -D PREFETCH=0 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x16c8-gemm-goi-neon.c &
tools/xngen src/x8-packw/c8-neon.c.in -D NR=16 -D KR=8 -D DATATYPE=QS4 -D IZP=0 -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x16c8-gemm-goi-neon-prfm.c &

################################### X86 AVX2 ##################################
tools/xngen src/x8-packw/avx2.c.in -D NR=8  -D AVX=2  -D PREFETCH=0 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x8-gemm-goi-avx2-u16.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=8  -D AVX=2  -D PREFETCH=1 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x8-gemm-goi-avx2-u16-prfm.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=16 -D AVX=2  -D PREFETCH=0 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x16-gemm-goi-avx2-u16.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=16 -D AVX=2  -D PREFETCH=1 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x16-gemm-goi-avx2-u16-prfm.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=32 -D AVX=2  -D PREFETCH=0 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x32-gemm-goi-avx2-u16.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=32 -D AVX=2  -D PREFETCH=1 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x32-gemm-goi-avx2-u16-prfm.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=8  -D AVX=10 -D PREFETCH=0 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x8-gemm-goi-avx256skx-u16.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=8  -D AVX=10 -D PREFETCH=1 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x8-gemm-goi-avx256skx-u16-prfm.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=16 -D AVX=10 -D PREFETCH=0 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x16-gemm-goi-avx256skx-u16.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=16 -D AVX=10 -D PREFETCH=1 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x16-gemm-goi-avx256skx-u16-prfm.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=32 -D AVX=10 -D PREFETCH=0 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x32-gemm-goi-avx256skx-u16.c &
tools/xngen src/x8-packw/avx2.c.in -D NR=32 -D AVX=10 -D PREFETCH=1 -D KBLOCK=16 -o src/x8-packw/gen/x8-packw-x32-gemm-goi-avx256skx-u16-prfm.c &

################################## Wasm SIMD ##################################
tools/xngen src/x8-packw/gio-simd.c.in -D BATCH_TILES=16,32,48,64 -D PREFETCH=0 -D KBLOCK=2 -D ARCH=wasmsimd -o src/x8-packw/gen/x8-packw-gio-wasmsimd-u2.c &

################################## Hexagon HVX #################################
tools/xngen src/x8-packw/gio-simd.c.in -D BATCH_TILES=128,256 -D PREFETCH=0 -D KBLOCK=2 -D ARCH=hvx -o src/x8-packw/gen/x8-packw-gio-hvx-u2.c &

tools/xngen src/x8-packw/c4-hvx.c.in -D NR=64  -D KR=4 -D DATATYPE=QS8 -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x64c4-gemm-goi-hvx.c &
tools/xngen src/x8-packw/c4-hvx.c.in -D NR=128 -D KR=4 -D DATATYPE=QS8 -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x128c4-gemm-goi-hvx.c &

tools/xngen src/x8-packw/c4-gio-hvx.c.in -D NR=64  -D KR=4 -D DATATYPE=QS8 -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x64c4-gemm-gio-hvx.c &
tools/xngen src/x8-packw/c4-gio-hvx.c.in -D NR=128 -D KR=4 -D DATATYPE=QS8 -D IZP=0 -o src/qs8-packw/gen/qs8-packw-x128c4-gemm-gio-hvx.c &

tools/xngen src/x8-packw/c4-hvx-qc2w.c.in -D NR=64  -D KR=4 -D DATATYPE=QD8 -D PREFETCH=1 -o src/qd8-qc2w-packw/gen/qd8-qc2w-packw-x64c4-gemm-goi-hvx-prfm.c &
tools/xngen src/x8-packw/c4-hvx-qc2w.c.in -D NR=128 -D KR=4 -D DATATYPE=QD8 -D PREFETCH=1 -o src/qd8-qc2w-packw/gen/qd8-qc2w-packw-x128c4-gemm-goi-hvx-prfm.c &
tools/xngen src/x8-packw/c4-hvx-qc2w.c.in -D NR=64  -D KR=4 -D DATATYPE=QS8 -D PREFETCH=1 -o src/qs8-qc2w-packw/gen/qs8-qc2w-packw-x64c4-gemm-goi-hvx-prfm.c &
tools/xngen src/x8-packw/c4-hvx-qc2w.c.in -D NR=128 -D KR=4 -D DATATYPE=QS8 -D PREFETCH=1 -o src/qs8-qc2w-packw/gen/qs8-qc2w-packw-x128c4-gemm-goi-hvx-prfm.c &

tools/xngen src/x8-packw/c4-hvx-qc4w.c.in -D NR=64  -D KR=4 -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x64c4-gemm-goi-hvx-prfm.c &
tools/xngen src/x8-packw/c4-hvx-qc4w.c.in -D NR=128 -D KR=4 -D PREFETCH=1 -o src/qs8-qc4w-packw/gen/qs8-qc4w-packw-x128c4-gemm-goi-hvx-prfm.c &

wait
