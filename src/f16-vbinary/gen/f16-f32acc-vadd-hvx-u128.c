// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-vbinary/f16-f32acc-vop.c.in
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
#include "src/xnnpack/simd/f32-hvx.h"
#include "src/xnnpack/vbinary.h"



static XNN_INLINE xnn_simd_f32_t vadd_f32(
    xnn_simd_f32_t a, xnn_simd_f32_t b)
{
#if __HVX_ARCH__ >= 81
  return xnn_add_f32(a, b);
#else
  // On HVX < v79, Q6_Wqf32_vmpy_VhfVhf widening of negative FP16 values and
  // Q6_Vqf32_vadd_VsfVsf(x, -x) can leave a 1-LSB (2^(exp-23)) residual.
  // Snap finite widened FP16 inputs back to the exact 10-bit mantissa grid,
  // zero exact finite cancellation lanes, and pass NaN / (+Inf + -Inf)
  // through as canonical qNaN.
  const HVX_Vector vabs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
  const HVX_Vector vinf = Q6_V_vsplat_R(0x7F800000);
  const HVX_Vector vround = Q6_V_vsplat_R(0x00001000);
  const HVX_Vector vmask = Q6_V_vsplat_R(0xFFFFE000);
  const HVX_Vector va_abs = Q6_V_vand_VV(a, vabs_mask);
  const HVX_Vector vb_abs = Q6_V_vand_VV(b, vabs_mask);
  const HVX_VectorPred q_a_finite = Q6_Q_vcmp_gt_VwVw(vinf, va_abs);
  const HVX_VectorPred q_b_finite = Q6_Q_vcmp_gt_VwVw(vinf, vb_abs);
  a = Q6_V_vmux_QVV(q_a_finite,
                    Q6_V_vand_VV(Q6_Vw_vadd_VwVw(a, vround), vmask), a);
  b = Q6_V_vmux_QVV(q_b_finite,
                    Q6_V_vand_VV(Q6_Vw_vadd_VwVw(b, vround), vmask), b);
  const HVX_VectorPred q_opp =
      Q6_Q_vcmp_eq_VwVw(Q6_V_vxor_VV(a, b), Q6_V_vsplat_R(0x80000000));
  const HVX_VectorPred q_cancel = Q6_Q_and_QQ(q_a_finite, q_opp);
  const HVX_VectorPred q_nan = Q6_Q_or_QQ(
      Q6_Q_or_QQ(Q6_Q_vcmp_gt_VwVw(va_abs, vinf),
                 Q6_Q_vcmp_gt_VwVw(vb_abs, vinf)),
      Q6_Q_and_QQ(Q6_Q_vcmp_eq_VwVw(va_abs, vinf), q_opp));
  const HVX_Vector vres =
      Q6_V_vmux_QVV(q_cancel, Q6_V_vzero(), xnn_add_f32(a, b));
  return Q6_V_vmux_QVV(q_nan, Q6_V_vsplat_R(0x7FC00000), vres);
#endif
}
static XNN_INLINE xnn_simd_f32_t load_f16_f32(const xnn_float16* input) {
  return xnn_cvt_f32_f16(xnn_loadu_f16(input));
}

static XNN_INLINE xnn_simd_f32_t load_tail_f16_f32(
    const xnn_float16* input, size_t num_elements)
{
  return xnn_cvt_f32_f16(xnn_load_tail_f16(input, num_elements));
}

static XNN_INLINE void store_f32_f16(
    xnn_float16* output, xnn_simd_f32_t value)
{
  xnn_store_tail_f16(output, xnn_cvt_f16_f32(value), xnn_simd_size_f32);
}

static XNN_INLINE void store_tail_f32_f16(
    xnn_float16* output, xnn_simd_f32_t value, size_t num_elements)
{
  xnn_store_tail_f16(output, xnn_cvt_f16_f32(value), num_elements);
}

void xnn_f16_f32acc_vadd_ukernel__hvx_u128(
    size_t batch,
    const void* restrict input_a_ptr,
    const void* restrict input_b_ptr,
    void* restrict output_ptr,
    const void* restrict params) XNN_OOB_READS
{
  const xnn_float16* input_a = (const xnn_float16*) input_a_ptr;
  const xnn_float16* input_b = (const xnn_float16*) input_b_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input_a != NULL);
  assert(input_b != NULL);
  assert(output != NULL);

  for (; batch >= 128 * sizeof(xnn_float16);
       batch -= 128 * sizeof(xnn_float16)) {
    const HVX_VectorPair vwa0 =
        xnn_cvt_w_f32_f16(xnn_loadu_f16(input_a + 0));
    const HVX_VectorPair vwb0 =
        xnn_cvt_w_f32_f16(xnn_loadu_f16(input_b + 0));
    const HVX_VectorPair vwa1 =
        xnn_cvt_w_f32_f16(xnn_loadu_f16(input_a + 64));
    const HVX_VectorPair vwb1 =
        xnn_cvt_w_f32_f16(xnn_loadu_f16(input_b + 64));
    input_a += 128;
    input_b += 128;
    const xnn_simd_f32_t vy0 =
        vadd_f32(Q6_V_lo_W(vwa0), Q6_V_lo_W(vwb0));
    const xnn_simd_f32_t vy1 =
        vadd_f32(Q6_V_hi_W(vwa0), Q6_V_hi_W(vwb0));
    const xnn_simd_f32_t vy2 =
        vadd_f32(Q6_V_lo_W(vwa1), Q6_V_lo_W(vwb1));
    const xnn_simd_f32_t vy3 =
        vadd_f32(Q6_V_hi_W(vwa1), Q6_V_hi_W(vwb1));
    xnn_storeu_f16(output + 0,
                   xnn_cvt_f16_f32_f32(vy0, vy1));
    xnn_storeu_f16(output + 64,
                   xnn_cvt_f16_f32_f32(vy2, vy3));
    output += 128;
  }

  if (batch >= 64 * sizeof(xnn_float16)) {
    const HVX_VectorPair vwa = xnn_cvt_w_f32_f16(xnn_loadu_f16(input_a));
    input_a += 64;
    const HVX_VectorPair vwb = xnn_cvt_w_f32_f16(xnn_loadu_f16(input_b));
    input_b += 64;
    const xnn_simd_f32_t vy0 = vadd_f32(Q6_V_lo_W(vwa), Q6_V_lo_W(vwb));
    const xnn_simd_f32_t vy1 = vadd_f32(Q6_V_hi_W(vwa), Q6_V_hi_W(vwb));
    xnn_storeu_f16(output, xnn_cvt_f16_f32_f32(vy0, vy1));
    output += 64;
    batch -= 64 * sizeof(xnn_float16);
  }

  for (; batch >= 32 * sizeof(xnn_float16);
       batch -= 32 * sizeof(xnn_float16)) {
    const xnn_simd_f32_t va = load_f16_f32(input_a);
    input_a += 32;
    const xnn_simd_f32_t vb = load_f16_f32(input_b);
    input_b += 32;
    store_f32_f16(output, vadd_f32(va, vb));
    output += 32;
  }

  if XNN_UNLIKELY(batch != 0) {
    const size_t num_elements = batch / sizeof(xnn_float16);
    const xnn_simd_f32_t va = load_tail_f16_f32(input_a, num_elements);
    const xnn_simd_f32_t vb = load_tail_f16_f32(input_b, num_elements);
    store_tail_f32_f16(output, vadd_f32(va, vb), num_elements);
  }
}
