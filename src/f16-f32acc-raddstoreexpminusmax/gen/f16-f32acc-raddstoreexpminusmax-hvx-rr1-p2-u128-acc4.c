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

#include "src/xnnpack/simd/f32-hvx.h"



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
  XNN_SIMD_CONST_F32(vminus_ln2, -0x1.62E43p-1f);
  XNN_SIMD_CONST_F32(vc2, 0x1.FF3A32p-2f);
  XNN_SIMD_CONST_F32(vc1, 0x1.039E10p+0f);
  #if __HVX_ARCH__ >= 81
    XNN_SIMD_CONST_F32(vdenorm_cutoff, -0x1.368000p+3f);
  #else
    // Halfway between 0xC8DA (-9.703125) and 0xC8DB (-9.7109375) so 1-ULP
    // Vqf32 rounding on HVX < v79 does not zero out 0xC8DA.
    XNN_SIMD_CONST_F32(vdenorm_cutoff, -0x1.369000p+3f);
  #endif

  vx = xnn_sub_f32(vx, vmax);
  const xnn_simd_f32_t vclamped = xnn_max_f32(vx, vdenorm_cutoff);
  const xnn_simd_f32_t vmask = xnn_cmpeq_f32(vclamped, vx);
  vx = vclamped;
  #if __HVX_ARCH__ >= 81
    XNN_SIMD_CONST_F32(vmagic_bias, 0x1.8000FEp23f);
    xnn_simd_f32_t vn = xnn_fmadd_f32(vx, vlog2e, vmagic_bias);
    const xnn_simd_f32_t vs = xnn_sll_f32(vn, 23);
    vn = xnn_sub_f32(vn, vmagic_bias);
  #elif __HVX_ARCH__ >= 73
    // On HVX v73-v79, Vqf32 addition with vmagic_bias does not round to
    // nearest-even; use exact float<->int32 conversion for range reduction.
    const xnn_simd_f32_t vz = xnn_mul_f32(vx, vlog2e);
    XNN_SIMD_CONST_F32(vhalf, 0.5f);
    XNN_SIMD_CONST_F32(vminus_half, -0.5f);
    const HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), vz);
    const xnn_simd_f32_t vbias = Q6_V_vmux_QVV(q_neg, vminus_half, vhalf);
    const HVX_Vector vn_int = Q6_Vw_equals_Vsf(xnn_add_f32(vz, vbias));
    const xnn_simd_f32_t vs =
        Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vn_int, Q6_V_vsplat_R(127)), 23);
    const xnn_simd_f32_t vn = Q6_Vsf_equals_Vw(vn_int);
  #else
    // V6_vconv_w_sf and V6_vconv_sf_w require HVX >= v73.
    const xnn_simd_f32_t vz = xnn_mul_f32(vx, vlog2e);
    XNN_ALIGN(128) float z_buf[xnn_simd_size_f32];
    XNN_ALIGN(128) int32_t n_int_buf[xnn_simd_size_f32];
    XNN_ALIGN(128) float n_buf[xnn_simd_size_f32];
    *((HVX_Vector*) z_buf) = vz;
    for (size_t k = 0; k < xnn_simd_size_f32; ++k) {
      const int32_t ni =
          (int32_t) (z_buf[k] + (z_buf[k] < 0.0f ? -0.5f : 0.5f));
      n_int_buf[k] = ni;
      n_buf[k] = (float) ni;
    }
    const HVX_Vector vn_int = *((HVX_Vector*) n_int_buf);
    const xnn_simd_f32_t vs =
        Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vn_int, Q6_V_vsplat_R(127)), 23);
    const xnn_simd_f32_t vn = *((HVX_Vector*) n_buf);
  #endif

  xnn_simd_f32_t vt = xnn_fmadd_f32(vn, vminus_ln2, vx);
  const xnn_simd_f32_t vp = xnn_fmadd_f32(vc2, vt, vc1);

  vt = xnn_mul_f32(vt, vs);
  return xnn_and_f32(vmask, xnn_fmadd_f32(vt, vp, vs));
}

void xnn_f16_f32acc_raddstoreexpminusmax_ukernel__hvx_rr1_p2_u128_acc4(
    size_t batch,
    const void* input_ptr,
    const void* max_ptr,
    void* output_ptr,
    float* sum,
    const void* params) XNN_OOB_READS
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
  for (; batch >= 128 * sizeof(xnn_float16);
       batch -= 128 * sizeof(xnn_float16)) {
    const HVX_VectorPair vw0 =
        xnn_cvt_w_f32_f16(xnn_loadu_f16(input + 0));
    const HVX_VectorPair vw1 =
        xnn_cvt_w_f32_f16(xnn_loadu_f16(input + 64));
    input += 128;
    const xnn_simd_f32_t vf0 =
        expminusmax_f32(Q6_V_lo_W(vw0), vmax);
    const xnn_simd_f32_t vf1 =
        expminusmax_f32(Q6_V_hi_W(vw0), vmax);
    xnn_storeu_f16(output + 0,
                   xnn_cvt_f16_f32_f32(vf0, vf1));
    vacc0 =
        xnn_add_f32(vacc0, vf0);
    vacc1 =
        xnn_add_f32(vacc1, vf1);
    const xnn_simd_f32_t vf2 =
        expminusmax_f32(Q6_V_lo_W(vw1), vmax);
    const xnn_simd_f32_t vf3 =
        expminusmax_f32(Q6_V_hi_W(vw1), vmax);
    xnn_storeu_f16(output + 64,
                   xnn_cvt_f16_f32_f32(vf2, vf3));
    vacc2 =
        xnn_add_f32(vacc2, vf2);
    vacc3 =
        xnn_add_f32(vacc3, vf3);
    output += 128;
  }

  if (batch >= 64 * sizeof(xnn_float16)) {
    const HVX_VectorPair vw = xnn_cvt_w_f32_f16(xnn_loadu_f16(input));
    input += 64;
    const xnn_simd_f32_t vf0 = expminusmax_f32(Q6_V_lo_W(vw), vmax);
    const xnn_simd_f32_t vf1 = expminusmax_f32(Q6_V_hi_W(vw), vmax);
    xnn_storeu_f16(output, xnn_cvt_f16_f32_f32(vf0, vf1));
    output += 64;
    vacc0 = xnn_add_f32(vacc0, vf0);
    vacc1 = xnn_add_f32(vacc1, vf1);
    batch -= 64 * sizeof(xnn_float16);
  }

  for (; batch >= 32 * sizeof(xnn_float16);
       batch -= 32 * sizeof(xnn_float16)) {
    const xnn_simd_f32_t vf = expminusmax_f32(load_f16_f32(input), vmax);
    input += 32;
    store_f32_f16(output, vf);
    output += 32;
    vacc0 = xnn_add_f32(vacc0, vf);
  }

  vacc0 = xnn_add_f32(vacc0, vacc1);
  vacc2 = xnn_add_f32(vacc2, vacc3);
  vacc0 = xnn_add_f32(vacc0, vacc2);
  float vsum = xnn_reduce_add_f32(vacc0);
  #if __HVX_ARCH__ < 81
    // On HVX < v81, Vqf32 horizontal reduction of all-zero lanes can yield
    // a tiny float32 subnormal; flush subnormals since every non-zero
    // exp(x - max) above vdenorm_cutoff is >= 6e-5.
    if (vsum < 0x1.0p-126f) {
      vsum = 0.0f;
    }
  #endif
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
