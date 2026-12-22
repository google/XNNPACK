// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/s8-rminmax/simd.c.in
//   Generator: tools/xngen
//
// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

// Architecture-specific headers.
#include "src/xnnpack/simd/u8-scalar.h"

// XNNPACK headers.
#include "src/xnnpack/common.h"
#include "src/xnnpack/reduce.h"

void xnn_u8_rminmax_ukernel__scalar_u4_acc4(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* params)
{
  const uint8_t* input = (const uint8_t*) input_ptr;
  uint8_t* output = (uint8_t*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(uint8_t) == 0);
  assert(input != NULL);
  assert(output != NULL);
  assert(xnn_simd_size_u8 == 1);

  xnn_simd_u8_t vmin0 = xnn_set1_u8(output[0]);
  xnn_simd_u8_t vmax0 = xnn_set1_u8(output[1]);
  xnn_simd_u8_t vmin1 = vmin0;
  xnn_simd_u8_t vmax1 = vmax0;
  xnn_simd_u8_t vmin2 = vmin0;
  xnn_simd_u8_t vmax2 = vmax0;
  xnn_simd_u8_t vmin3 = vmin0;
  xnn_simd_u8_t vmax3 = vmax0;

  for (; batch >= 4 * sizeof(uint8_t); batch -= 4 * sizeof(uint8_t)) {
    xnn_simd_u8_t vt0 = xnn_loadu_u8(input + 0 * xnn_simd_size_u8);
    xnn_simd_u8_t vt1 = xnn_loadu_u8(input + 1 * xnn_simd_size_u8);
    xnn_simd_u8_t vt2 = xnn_loadu_u8(input + 2 * xnn_simd_size_u8);
    xnn_simd_u8_t vt3 = xnn_loadu_u8(input + 3 * xnn_simd_size_u8);
    input += 4 * xnn_simd_size_u8;

    vmin0 = xnn_min_u8(vmin0, vt0);
    vmax0 = xnn_max_u8(vmax0, vt0);
    vmin1 = xnn_min_u8(vmin1, vt1);
    vmax1 = xnn_max_u8(vmax1, vt1);
    vmin2 = xnn_min_u8(vmin2, vt2);
    vmax2 = xnn_max_u8(vmax2, vt2);
    vmin3 = xnn_min_u8(vmin3, vt3);
    vmax3 = xnn_max_u8(vmax3, vt3);
  }
  vmin0 = xnn_min_u8(vmin0, vmin1);
  vmax0 = xnn_max_u8(vmax0, vmax1);
  vmin2 = xnn_min_u8(vmin2, vmin3);
  vmax2 = xnn_max_u8(vmax2, vmax3);
  vmin0 = xnn_min_u8(vmin0, vmin2);
  vmax0 = xnn_max_u8(vmax0, vmax2);

  for (; batch >= xnn_simd_bytes_u8; batch -= xnn_simd_bytes_u8) {
    xnn_simd_u8_t vt = xnn_loadu_u8(input);
    input += xnn_simd_size_u8;

    vmin0 = xnn_min_u8(vmin0, vt);
    vmax0 = xnn_max_u8(vmax0, vt);
  }

  uint8_t min0 = xnn_reduce_min_u8(vmin0);
  uint8_t max0 = xnn_reduce_max_u8(vmax0);

  if XNN_UNLIKELY(batch != 0) {
    do {
      const uint8_t vt = *input++;

      min0 = vt > min0 ? min0 : vt;
      max0 = vt > max0 ? vt : max0;
    } while (--batch != 0);
  }

  *output = min0;
  output += sizeof(uint8_t);
  *output = max0;
}
