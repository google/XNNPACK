// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-raddstoreexpminusmax/rr1-p2.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/raddstoreexpminusmax.h"

#include "src/xnnpack/simd/f32-wasmrelaxedsimd.h"

// Avoid -Wmacro-redefined: the FP16 header defines its own FMA capability.
#undef XNN_SIMD_HAS_NATIVE_FMA
#include "src/xnnpack/simd/f16-wasmrelaxedsimd.h"


static XNN_INLINE xnn_simd_f32_t load_f16_f32(const xnn_float16* input) {
  return xnn_cvt_f32_f16(xnn_loadu_f16(input));
}

static XNN_INLINE xnn_simd_f32_t load_tail_f16_f32(
    const xnn_float16* input, size_t elements)
{
  return xnn_cvt_f32_f16(xnn_load_tail_f16(input, elements));
}

static XNN_INLINE void store_f32_f16(
    xnn_float16* output, xnn_simd_f32_t value)
{
  const xnn_simd_f16_t rounded = xnn_cvt_f16_f32(value);
  xnn_store_tail_f16(output, rounded, xnn_simd_size_f32);
}

static XNN_INLINE void store_tail_f32_f16(
    xnn_float16* output, xnn_simd_f32_t value, size_t elements)
{
  const xnn_simd_f16_t rounded = xnn_cvt_f16_f32(value);
  xnn_store_tail_f16(output, rounded, elements);
}

static XNN_INLINE xnn_simd_f32_t expminusmax_f32(
    xnn_simd_f32_t vx, xnn_simd_f32_t vmax)
{
  XNN_SIMD_CONST_F32(vlog2e, 0x1.715476p+0f);
  XNN_SIMD_CONST_F32(vmagic_bias, 0x1.8000FEp23f);
  XNN_SIMD_CONST_F32(vminus_ln2, -0x1.62E43p-1f);
  XNN_SIMD_CONST_F32(vc2, 0x1.FF3A32p-2f);
  XNN_SIMD_CONST_F32(vc1, 0x1.039E10p+0f);
  XNN_SIMD_CONST_F32(vdenorm_cutoff, -0x1.368000p+3f);

  vx = xnn_sub_f32(vx, vmax);
  const xnn_simd_f32_t vclamped = xnn_max_f32(vx, vdenorm_cutoff);
  const xnn_simd_f32_t vmask = xnn_cmpeq_f32(vclamped, vx);
  vx = vclamped;
  xnn_simd_f32_t vn = xnn_fmadd_f32(vx, vlog2e, vmagic_bias);
  const xnn_simd_f32_t vs = xnn_sll_f32(vn, 23);
  vn = xnn_sub_f32(vn, vmagic_bias);

  xnn_simd_f32_t vt = xnn_fmadd_f32(vn, vminus_ln2, vx);
  const xnn_simd_f32_t vp = xnn_fmadd_f32(vc2, vt, vc1);

  vt = xnn_mul_f32(vt, vs);
  return xnn_and_f32(vmask, xnn_fmadd_f32(vt, vp, vs));
}

void xnn_f16_f32acc_raddstoreexpminusmax_ukernel__wasmrelaxedsimd_rr1_p2_u16_acc4(
    size_t batch,
    const void* input_ptr,
    const void* max_ptr,
    void* output_ptr,
    float* sum,
    const void* params)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  const xnn_float16* max = (const xnn_float16*) max_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(max != NULL);
  assert(output != NULL);
  assert(sum != NULL);

  const xnn_simd_f32_t vmax = xnn_set1_f32(xnn_float16_to_float(*max));
  xnn_simd_f32_t vacc0 = xnn_zero_f32();
  xnn_simd_f32_t vacc1 = xnn_zero_f32();
  xnn_simd_f32_t vacc2 = xnn_zero_f32();
  xnn_simd_f32_t vacc3 = xnn_zero_f32();
  for (; batch >= 16 * sizeof(xnn_float16);
       batch -= 16 * sizeof(xnn_float16)) {
    const xnn_simd_f32_t vf0 =
        expminusmax_f32(load_f16_f32(input + 0), vmax);
    store_f32_f16(output + 0, vf0);
    vacc0 =
        xnn_add_f32(vacc0, vf0);
    const xnn_simd_f32_t vf1 =
        expminusmax_f32(load_f16_f32(input + 4), vmax);
    store_f32_f16(output + 4, vf1);
    vacc1 =
        xnn_add_f32(vacc1, vf1);
    const xnn_simd_f32_t vf2 =
        expminusmax_f32(load_f16_f32(input + 8), vmax);
    store_f32_f16(output + 8, vf2);
    vacc2 =
        xnn_add_f32(vacc2, vf2);
    const xnn_simd_f32_t vf3 =
        expminusmax_f32(load_f16_f32(input + 12), vmax);
    store_f32_f16(output + 12, vf3);
    vacc3 =
        xnn_add_f32(vacc3, vf3);
    input += 16;
    output += 16;
  }

  for (; batch >= 4 * sizeof(xnn_float16);
       batch -= 4 * sizeof(xnn_float16)) {
    const xnn_simd_f32_t vf = expminusmax_f32(load_f16_f32(input), vmax);
    input += 4;
    store_f32_f16(output, vf);
    output += 4;
    vacc0 = xnn_add_f32(vacc0, vf);
  }

  vacc0 = xnn_add_f32(vacc0, vacc1);
  vacc2 = xnn_add_f32(vacc2, vacc3);
  vacc0 = xnn_add_f32(vacc0, vacc2);
  float vsum = xnn_reduce_add_f32(vacc0);
  if XNN_UNLIKELY(batch != 0) {
    const size_t num_elements = batch / sizeof(xnn_float16);
    const xnn_simd_f32_t vf =
        expminusmax_f32(load_tail_f16_f32(input, num_elements), vmax);
    store_tail_f32_f16(output, vf, num_elements);

    XNN_ALIGN(64) float values[xnn_simd_size_f32];
    xnn_storeu_f32(values, vf);
    for (size_t i = 0; i < num_elements; i++) {
      vsum += values[i];
    }
  }
  *sum = vsum;
}
