// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-vcbrt/simd-rcbrt.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/simd/f32-hvx.h"
#include "src/xnnpack/vunary.h"


static XNN_INLINE xnn_simd_f32_t xnn_select_f32(
    xnn_simd_f32_t vmask, xnn_simd_f32_t va, xnn_simd_f32_t vb) {
  return xnn_or_f32(xnn_and_f32(vmask, va), xnn_andnot_f32(vmask, vb));
}

void xnn_f32_vcbrt_ukernel__hvx_rcbrt_u128(
    size_t batch,
    const void* input_ptr,
    void* output_ptr,
    const void* unused_params)
{
  const float* input = (const float*) input_ptr;
  float* output = (float*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(float) == 0);
  assert(input != NULL);
  assert(output != NULL);
  assert(xnn_simd_size_f32 == 32);

  // Division-free reciprocal cube root (x^(-1/3)) with 1 residual
  // Newton-Raphson step and a residual finalizer (max error <= 1 ULP across
  // all finite FP32 inputs, including subnormals under FTZ/DAZ).
  XNN_SIMD_CONST_F32(vsign_mask, -0.0f);
  XNN_SIMD_CONST_F32_FROM_INT32(vexp_mask, 0x7F800000);
  XNN_SIMD_CONST_F32(v256, 256.0f);
  XNN_SIMD_CONST_F32(vone, 1.0f);
  XNN_SIMD_CONST_F32(vthree, 3.0f);
  XNN_SIMD_CONST_F32(vmagic_exp, 8388863.0f);  // 2^23 + 127 + 128.
  XNN_SIMD_CONST_F32(vthird, 1.0f / 3.0f);
  XNN_SIMD_CONST_F32(vtwo_thirds, 2.0f / 3.0f);
  XNN_SIMD_CONST_F32_FROM_INT32(vsub_unscale, 0x2A800000);  // 2^-42.

  // Exact quadratic interpolation of 2^(-(r_b + 1) / 3) on r_b in {-1, 0, 1}.
  XNN_SIMD_CONST_F32(vc_rem_0, 0.7937005259840998f);
  XNN_SIMD_CONST_F32(vc_rem_1, -0.1850197375262817f);
  XNN_SIMD_CONST_F32(vc_rem_2, 0.0212797364896185f);

  // Degree-2 Chebyshev seed for m^(-1/3) on [1, 2).
  XNN_SIMD_CONST_F32(vc_m_0, 1.3835059193f);
  XNN_SIMD_CONST_F32(vc_m_1, -0.4768420564f);
  XNN_SIMD_CONST_F32(vc_m_2, 0.0912611689f);

  const xnn_simd_f32_t vzero = xnn_zero_f32();

  for (; batch >= 128 * sizeof(float); batch -= 128 * sizeof(float)) {
    const xnn_simd_f32_t vx_0 = xnn_loadu_f32(input + 0 * xnn_simd_size_f32);
    const xnn_simd_f32_t vx_1 = xnn_loadu_f32(input + 1 * xnn_simd_size_f32);
    const xnn_simd_f32_t vx_2 = xnn_loadu_f32(input + 2 * xnn_simd_size_f32);
    const xnn_simd_f32_t vx_3 = xnn_loadu_f32(input + 3 * xnn_simd_size_f32);
    input += 128;

    const xnn_simd_f32_t vsign_0 = xnn_and_f32(vx_0, vsign_mask);
    const xnn_simd_f32_t vsign_1 = xnn_and_f32(vx_1, vsign_mask);
    const xnn_simd_f32_t vsign_2 = xnn_and_f32(vx_2, vsign_mask);
    const xnn_simd_f32_t vsign_3 = xnn_and_f32(vx_3, vsign_mask);
    const xnn_simd_f32_t vax_0 = xnn_andnot_f32(vsign_mask, vx_0);
    const xnn_simd_f32_t vax_1 = xnn_andnot_f32(vsign_mask, vx_1);
    const xnn_simd_f32_t vax_2 = xnn_andnot_f32(vsign_mask, vx_2);
    const xnn_simd_f32_t vax_3 = xnn_andnot_f32(vsign_mask, vx_3);
    const xnn_simd_f32_t vexp_bits_0 = xnn_and_f32(vax_0, vexp_mask);
    const xnn_simd_f32_t vexp_bits_1 = xnn_and_f32(vax_1, vexp_mask);
    const xnn_simd_f32_t vexp_bits_2 = xnn_and_f32(vax_2, vexp_mask);
    const xnn_simd_f32_t vexp_bits_3 = xnn_and_f32(vax_3, vexp_mask);

    // Scale subnormals by 2^126 using bit-OR + sub so FTZ/DAZ never flushes.
    const xnn_simd_f32_t vis_sub_0 = xnn_cmpeq_f32(vexp_bits_0, vzero);
    const xnn_simd_f32_t vis_sub_1 = xnn_cmpeq_f32(vexp_bits_1, vzero);
    const xnn_simd_f32_t vis_sub_2 = xnn_cmpeq_f32(vexp_bits_2, vzero);
    const xnn_simd_f32_t vis_sub_3 = xnn_cmpeq_f32(vexp_bits_3, vzero);
    const xnn_simd_f32_t vxs_sub_0 = xnn_sub_f32(xnn_or_f32(vax_0, vone), vone);
    const xnn_simd_f32_t vxs_sub_1 = xnn_sub_f32(xnn_or_f32(vax_1, vone), vone);
    const xnn_simd_f32_t vxs_sub_2 = xnn_sub_f32(xnn_or_f32(vax_2, vone), vone);
    const xnn_simd_f32_t vxs_sub_3 = xnn_sub_f32(xnn_or_f32(vax_3, vone), vone);
    const xnn_simd_f32_t vxs_0 = xnn_select_f32(vis_sub_0, vxs_sub_0, vax_0);
    const xnn_simd_f32_t vxs_1 = xnn_select_f32(vis_sub_1, vxs_sub_1, vax_1);
    const xnn_simd_f32_t vxs_2 = xnn_select_f32(vis_sub_2, vxs_sub_2, vax_2);
    const xnn_simd_f32_t vxs_3 = xnn_select_f32(vis_sub_3, vxs_sub_3, vax_3);

    const xnn_simd_f32_t veb_0 = xnn_or_f32(xnn_srl_f32(xnn_and_f32(vxs_0, vexp_mask), 8), v256);
    const xnn_simd_f32_t veb_1 = xnn_or_f32(xnn_srl_f32(xnn_and_f32(vxs_1, vexp_mask), 8), v256);
    const xnn_simd_f32_t veb_2 = xnn_or_f32(xnn_srl_f32(xnn_and_f32(vxs_2, vexp_mask), 8), v256);
    const xnn_simd_f32_t veb_3 = xnn_or_f32(xnn_srl_f32(xnn_and_f32(vxs_3, vexp_mask), 8), v256);
    const xnn_simd_f32_t vm_0 = xnn_or_f32(xnn_andnot_f32(vexp_mask, vxs_0), vone);
    const xnn_simd_f32_t vm_1 = xnn_or_f32(xnn_andnot_f32(vexp_mask, vxs_1), vone);
    const xnn_simd_f32_t vm_2 = xnn_or_f32(xnn_andnot_f32(vexp_mask, vxs_2), vone);
    const xnn_simd_f32_t vm_3 = xnn_or_f32(xnn_andnot_f32(vexp_mask, vxs_3), vone);

    const xnn_simd_f32_t vpow2_bits_0 = xnn_fnmadd_f32(veb_0, vthird, vmagic_exp);
    const xnn_simd_f32_t vpow2_bits_1 = xnn_fnmadd_f32(veb_1, vthird, vmagic_exp);
    const xnn_simd_f32_t vpow2_bits_2 = xnn_fnmadd_f32(veb_2, vthird, vmagic_exp);
    const xnn_simd_f32_t vpow2_bits_3 = xnn_fnmadd_f32(veb_3, vthird, vmagic_exp);
    const xnn_simd_f32_t vpow2_nq_0 = xnn_sll_f32(vpow2_bits_0, 23);
    const xnn_simd_f32_t vpow2_nq_1 = xnn_sll_f32(vpow2_bits_1, 23);
    const xnn_simd_f32_t vpow2_nq_2 = xnn_sll_f32(vpow2_bits_2, 23);
    const xnn_simd_f32_t vpow2_nq_3 = xnn_sll_f32(vpow2_bits_3, 23);
    const xnn_simd_f32_t vq_biased_0 = xnn_sub_f32(vmagic_exp, vpow2_bits_0);
    const xnn_simd_f32_t vq_biased_1 = xnn_sub_f32(vmagic_exp, vpow2_bits_1);
    const xnn_simd_f32_t vq_biased_2 = xnn_sub_f32(vmagic_exp, vpow2_bits_2);
    const xnn_simd_f32_t vq_biased_3 = xnn_sub_f32(vmagic_exp, vpow2_bits_3);
    const xnn_simd_f32_t vrb_0 = xnn_fnmadd_f32(vthree, vq_biased_0, veb_0);
    const xnn_simd_f32_t vrb_1 = xnn_fnmadd_f32(vthree, vq_biased_1, veb_1);
    const xnn_simd_f32_t vrb_2 = xnn_fnmadd_f32(vthree, vq_biased_2, veb_2);
    const xnn_simd_f32_t vrb_3 = xnn_fnmadd_f32(vthree, vq_biased_3, veb_3);

    const xnn_simd_f32_t vr_m_0 = xnn_fmadd_f32(vm_0, xnn_fmadd_f32(vm_0, vc_m_2, vc_m_1), vc_m_0);
    const xnn_simd_f32_t vr_m_1 = xnn_fmadd_f32(vm_1, xnn_fmadd_f32(vm_1, vc_m_2, vc_m_1), vc_m_0);
    const xnn_simd_f32_t vr_m_2 = xnn_fmadd_f32(vm_2, xnn_fmadd_f32(vm_2, vc_m_2, vc_m_1), vc_m_0);
    const xnn_simd_f32_t vr_m_3 = xnn_fmadd_f32(vm_3, xnn_fmadd_f32(vm_3, vc_m_2, vc_m_1), vc_m_0);
    const xnn_simd_f32_t vr_rem_0 = xnn_fmadd_f32(vrb_0, xnn_fmadd_f32(vrb_0, vc_rem_2, vc_rem_1), vc_rem_0);
    const xnn_simd_f32_t vr_rem_1 = xnn_fmadd_f32(vrb_1, xnn_fmadd_f32(vrb_1, vc_rem_2, vc_rem_1), vc_rem_0);
    const xnn_simd_f32_t vr_rem_2 = xnn_fmadd_f32(vrb_2, xnn_fmadd_f32(vrb_2, vc_rem_2, vc_rem_1), vc_rem_0);
    const xnn_simd_f32_t vr_rem_3 = xnn_fmadd_f32(vrb_3, xnn_fmadd_f32(vrb_3, vc_rem_2, vc_rem_1), vc_rem_0);
    xnn_simd_f32_t vr_0 = xnn_mul_f32(xnn_mul_f32(vpow2_nq_0, vr_m_0), vr_rem_0);
    xnn_simd_f32_t vr_1 = xnn_mul_f32(xnn_mul_f32(vpow2_nq_1, vr_m_1), vr_rem_1);
    xnn_simd_f32_t vr_2 = xnn_mul_f32(xnn_mul_f32(vpow2_nq_2, vr_m_2), vr_rem_2);
    xnn_simd_f32_t vr_3 = xnn_mul_f32(xnn_mul_f32(vpow2_nq_3, vr_m_3), vr_rem_3);

    // 1 residual Newton-Raphson step for r ~= xs^(-1/3).
    const xnn_simd_f32_t verr1_0 = xnn_fmsub_f32(xnn_mul_f32(vxs_0, vr_0), xnn_mul_f32(vr_0, vr_0), vone);
    const xnn_simd_f32_t verr1_1 = xnn_fmsub_f32(xnn_mul_f32(vxs_1, vr_1), xnn_mul_f32(vr_1, vr_1), vone);
    const xnn_simd_f32_t verr1_2 = xnn_fmsub_f32(xnn_mul_f32(vxs_2, vr_2), xnn_mul_f32(vr_2, vr_2), vone);
    const xnn_simd_f32_t verr1_3 = xnn_fmsub_f32(xnn_mul_f32(vxs_3, vr_3), xnn_mul_f32(vr_3, vr_3), vone);
    vr_0 = xnn_fnmadd_f32(xnn_mul_f32(vr_0, vthird), verr1_0, vr_0);
    vr_1 = xnn_fnmadd_f32(xnn_mul_f32(vr_1, vthird), verr1_1, vr_1);
    vr_2 = xnn_fnmadd_f32(xnn_mul_f32(vr_2, vthird), verr1_2, vr_2);
    vr_3 = xnn_fnmadd_f32(xnn_mul_f32(vr_3, vthird), verr1_3, vr_3);

    // Residual finalizer for y ~= xs^(1/3).
    const xnn_simd_f32_t vy0_0 = xnn_mul_f32(xnn_mul_f32(vr_0, vr_0), vxs_0);
    const xnn_simd_f32_t vy0_1 = xnn_mul_f32(xnn_mul_f32(vr_1, vr_1), vxs_1);
    const xnn_simd_f32_t vy0_2 = xnn_mul_f32(xnn_mul_f32(vr_2, vr_2), vxs_2);
    const xnn_simd_f32_t vy0_3 = xnn_mul_f32(xnn_mul_f32(vr_3, vr_3), vxs_3);
    const xnn_simd_f32_t verr2_0 = xnn_fmsub_f32(vy0_0, vr_0, vone);
    const xnn_simd_f32_t verr2_1 = xnn_fmsub_f32(vy0_1, vr_1, vone);
    const xnn_simd_f32_t verr2_2 = xnn_fmsub_f32(vy0_2, vr_2, vone);
    const xnn_simd_f32_t verr2_3 = xnn_fmsub_f32(vy0_3, vr_3, vone);
    xnn_simd_f32_t vy_0 = xnn_fnmadd_f32(xnn_mul_f32(vy0_0, vtwo_thirds), verr2_0, vy0_0);
    xnn_simd_f32_t vy_1 = xnn_fnmadd_f32(xnn_mul_f32(vy0_1, vtwo_thirds), verr2_1, vy0_1);
    xnn_simd_f32_t vy_2 = xnn_fnmadd_f32(xnn_mul_f32(vy0_2, vtwo_thirds), verr2_2, vy0_2);
    xnn_simd_f32_t vy_3 = xnn_fnmadd_f32(xnn_mul_f32(vy0_3, vtwo_thirds), verr2_3, vy0_3);

    const xnn_simd_f32_t vscale_0 = xnn_select_f32(vis_sub_0, vsub_unscale, vone);
    const xnn_simd_f32_t vscale_1 = xnn_select_f32(vis_sub_1, vsub_unscale, vone);
    const xnn_simd_f32_t vscale_2 = xnn_select_f32(vis_sub_2, vsub_unscale, vone);
    const xnn_simd_f32_t vscale_3 = xnn_select_f32(vis_sub_3, vsub_unscale, vone);
    vy_0 = xnn_mul_f32(vy_0, vscale_0);
    vy_1 = xnn_mul_f32(vy_1, vscale_1);
    vy_2 = xnn_mul_f32(vy_2, vscale_2);
    vy_3 = xnn_mul_f32(vy_3, vscale_3);

    // Preserve +/-0, +/-Inf, and NaN.
    const xnn_simd_f32_t vis_special_0 = xnn_or_f32(xnn_cmpeq_f32(vxs_0, vzero), xnn_cmpeq_f32(vexp_bits_0, vexp_mask));
    const xnn_simd_f32_t vis_special_1 = xnn_or_f32(xnn_cmpeq_f32(vxs_1, vzero), xnn_cmpeq_f32(vexp_bits_1, vexp_mask));
    const xnn_simd_f32_t vis_special_2 = xnn_or_f32(xnn_cmpeq_f32(vxs_2, vzero), xnn_cmpeq_f32(vexp_bits_2, vexp_mask));
    const xnn_simd_f32_t vis_special_3 = xnn_or_f32(xnn_cmpeq_f32(vxs_3, vzero), xnn_cmpeq_f32(vexp_bits_3, vexp_mask));
    vy_0 = xnn_or_f32(xnn_select_f32(vis_special_0, vax_0, vy_0), vsign_0);
    vy_1 = xnn_or_f32(xnn_select_f32(vis_special_1, vax_1, vy_1), vsign_1);
    vy_2 = xnn_or_f32(xnn_select_f32(vis_special_2, vax_2, vy_2), vsign_2);
    vy_3 = xnn_or_f32(xnn_select_f32(vis_special_3, vax_3, vy_3), vsign_3);

    xnn_storeu_f32(output + 0 * xnn_simd_size_f32, vy_0);
    xnn_storeu_f32(output + 1 * xnn_simd_size_f32, vy_1);
    xnn_storeu_f32(output + 2 * xnn_simd_size_f32, vy_2);
    xnn_storeu_f32(output + 3 * xnn_simd_size_f32, vy_3);
    output += 128;
  }
  for (; batch >= xnn_simd_bytes_f32; batch -= xnn_simd_bytes_f32) {
    const xnn_simd_f32_t vx = xnn_loadu_f32(input);
    input += xnn_simd_size_f32;

    const xnn_simd_f32_t vsign = xnn_and_f32(vx, vsign_mask);
    const xnn_simd_f32_t vax = xnn_andnot_f32(vsign_mask, vx);
    const xnn_simd_f32_t vexp_bits = xnn_and_f32(vax, vexp_mask);

    const xnn_simd_f32_t vis_sub = xnn_cmpeq_f32(vexp_bits, vzero);
    const xnn_simd_f32_t vxs_sub = xnn_sub_f32(xnn_or_f32(vax, vone), vone);
    const xnn_simd_f32_t vxs = xnn_select_f32(vis_sub, vxs_sub, vax);

    const xnn_simd_f32_t veb = xnn_or_f32(xnn_srl_f32(xnn_and_f32(vxs, vexp_mask), 8), v256);
    const xnn_simd_f32_t vm = xnn_or_f32(xnn_andnot_f32(vexp_mask, vxs), vone);

    const xnn_simd_f32_t vpow2_bits = xnn_fnmadd_f32(veb, vthird, vmagic_exp);
    const xnn_simd_f32_t vpow2_nq = xnn_sll_f32(vpow2_bits, 23);
    const xnn_simd_f32_t vq_biased = xnn_sub_f32(vmagic_exp, vpow2_bits);
    const xnn_simd_f32_t vrb = xnn_fnmadd_f32(vthree, vq_biased, veb);

    const xnn_simd_f32_t vr_m = xnn_fmadd_f32(vm, xnn_fmadd_f32(vm, vc_m_2, vc_m_1), vc_m_0);
    const xnn_simd_f32_t vr_rem = xnn_fmadd_f32(vrb, xnn_fmadd_f32(vrb, vc_rem_2, vc_rem_1), vc_rem_0);
    xnn_simd_f32_t vr = xnn_mul_f32(xnn_mul_f32(vpow2_nq, vr_m), vr_rem);

    const xnn_simd_f32_t verr1 = xnn_fmsub_f32(xnn_mul_f32(vxs, vr), xnn_mul_f32(vr, vr), vone);
    vr = xnn_fnmadd_f32(xnn_mul_f32(vr, vthird), verr1, vr);

    const xnn_simd_f32_t vy0 = xnn_mul_f32(xnn_mul_f32(vr, vr), vxs);
    const xnn_simd_f32_t verr2 = xnn_fmsub_f32(vy0, vr, vone);
    xnn_simd_f32_t vy = xnn_fnmadd_f32(xnn_mul_f32(vy0, vtwo_thirds), verr2, vy0);

    const xnn_simd_f32_t vscale = xnn_select_f32(vis_sub, vsub_unscale, vone);
    vy = xnn_mul_f32(vy, vscale);

    const xnn_simd_f32_t vis_special = xnn_or_f32(xnn_cmpeq_f32(vxs, vzero), xnn_cmpeq_f32(vexp_bits, vexp_mask));
    vy = xnn_or_f32(xnn_select_f32(vis_special, vax, vy), vsign);

    xnn_storeu_f32(output, vy);
    output += xnn_simd_size_f32;
  }
  if XNN_UNLIKELY(batch != 0) {
    const xnn_simd_f32_t vx = xnn_load_tail_f32(input, batch >> XNN_LOG2_SIZEOF_FLOAT);

    const xnn_simd_f32_t vsign = xnn_and_f32(vx, vsign_mask);
    const xnn_simd_f32_t vax = xnn_andnot_f32(vsign_mask, vx);
    const xnn_simd_f32_t vexp_bits = xnn_and_f32(vax, vexp_mask);

    const xnn_simd_f32_t vis_sub = xnn_cmpeq_f32(vexp_bits, vzero);
    const xnn_simd_f32_t vxs_sub = xnn_sub_f32(xnn_or_f32(vax, vone), vone);
    const xnn_simd_f32_t vxs = xnn_select_f32(vis_sub, vxs_sub, vax);

    const xnn_simd_f32_t veb = xnn_or_f32(xnn_srl_f32(xnn_and_f32(vxs, vexp_mask), 8), v256);
    const xnn_simd_f32_t vm = xnn_or_f32(xnn_andnot_f32(vexp_mask, vxs), vone);

    const xnn_simd_f32_t vpow2_bits = xnn_fnmadd_f32(veb, vthird, vmagic_exp);
    const xnn_simd_f32_t vpow2_nq = xnn_sll_f32(vpow2_bits, 23);
    const xnn_simd_f32_t vq_biased = xnn_sub_f32(vmagic_exp, vpow2_bits);
    const xnn_simd_f32_t vrb = xnn_fnmadd_f32(vthree, vq_biased, veb);

    const xnn_simd_f32_t vr_m = xnn_fmadd_f32(vm, xnn_fmadd_f32(vm, vc_m_2, vc_m_1), vc_m_0);
    const xnn_simd_f32_t vr_rem = xnn_fmadd_f32(vrb, xnn_fmadd_f32(vrb, vc_rem_2, vc_rem_1), vc_rem_0);
    xnn_simd_f32_t vr = xnn_mul_f32(xnn_mul_f32(vpow2_nq, vr_m), vr_rem);

    const xnn_simd_f32_t verr1 = xnn_fmsub_f32(xnn_mul_f32(vxs, vr), xnn_mul_f32(vr, vr), vone);
    vr = xnn_fnmadd_f32(xnn_mul_f32(vr, vthird), verr1, vr);

    const xnn_simd_f32_t vy0 = xnn_mul_f32(xnn_mul_f32(vr, vr), vxs);
    const xnn_simd_f32_t verr2 = xnn_fmsub_f32(vy0, vr, vone);
    xnn_simd_f32_t vy = xnn_fnmadd_f32(xnn_mul_f32(vy0, vtwo_thirds), verr2, vy0);

    const xnn_simd_f32_t vscale = xnn_select_f32(vis_sub, vsub_unscale, vone);
    vy = xnn_mul_f32(vy, vscale);

    const xnn_simd_f32_t vis_special = xnn_or_f32(xnn_cmpeq_f32(vxs, vzero), xnn_cmpeq_f32(vexp_bits, vexp_mask));
    vy = xnn_or_f32(xnn_select_f32(vis_special, vax, vy), vsign);

    xnn_store_tail_f32(output, vy, batch >> XNN_LOG2_SIZEOF_FLOAT);
  }
}
