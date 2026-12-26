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
#include "src/xnnpack/simd/f32-scalar.h"
#include "src/xnnpack/vunary.h"


static XNN_INLINE xnn_simd_f32_t xnn_select_f32(
    xnn_simd_f32_t vmask, xnn_simd_f32_t va, xnn_simd_f32_t vb) {
  return xnn_or_f32(xnn_and_f32(vmask, va), xnn_andnot_f32(vmask, vb));
}

void xnn_f32_vcbrt_ukernel__scalar_rcbrt_u1(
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
  assert(xnn_simd_size_f32 == 1);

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
}
