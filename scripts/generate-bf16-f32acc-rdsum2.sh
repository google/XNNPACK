#!/bin/sh
# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

#################################### Scalar ###################################
tools/xngen src/bf16-f32acc-rdsum2/scalar.c.in -D CHANNELS=4 -D ACCUMULATORS=7 -o src/bf16-f32acc-rdsum2/gen/bf16-f32acc-rdsum2-7p7x-scalar-u4.c &

wait
