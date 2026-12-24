// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <riscv_vector.h>

#include <cstddef>
#include <cstdint>

#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/base.h"
#include "ynnpack/kernels/unary/unary.h"

namespace ynn {

namespace {

YNN_ALWAYS_INLINE vfloat32m4_t
cbrt_rvv_m4(vfloat32m4_t vx, vfloat32m4_t vmagic_exp, vfloat32m4_t vneg_one,
            vfloat32m4_t vr_rem_0, vfloat32m4_t vr_rem_1, vfloat32m4_t vr_m_0,
            vfloat32m4_t vr_m_1, size_t vl) {
  constexpr uint32_t exp_mask = 0x7F800000u;
  constexpr uint32_t mantissa_mask = 0x007FFFFFu;
  constexpr uint32_t one_bits = 0x3F800000u;
  constexpr uint32_t bias_256_bits = 0x43800000u;
  constexpr float third = 1.0f / 3.0f;
  constexpr float two_thirds = 2.0f / 3.0f;
  constexpr float sub_unscale = 2.2737367544323206e-13f;  // 2^-42.
  constexpr float r_rem_2 = 0.0212797364896185f;
  constexpr float r_m_2 = 0.0912611689f;

  const vfloat32m4_t vax = __riscv_vfabs(vx, vl);
  const vuint32m4_t vax_u32 = __riscv_vreinterpret_u32m4(vax);
  const vuint32m4_t vexp_bits = __riscv_vand(vax_u32, exp_mask, vl);

  // Scale subnormals by 2^126 using bit-OR + sub so FTZ/DAZ never flushes.
  const vbool8_t vis_sub = __riscv_vmseq(vexp_bits, 0u, vl);
  const vfloat32m4_t vxs_sub = __riscv_vfsub(
      __riscv_vreinterpret_f32m4(__riscv_vor(vax_u32, one_bits, vl)), 1.0f, vl);
  const vfloat32m4_t vxs = __riscv_vmerge(vax, vxs_sub, vis_sub, vl);

  const vuint32m4_t vxs_u32 = __riscv_vreinterpret_u32m4(vxs);
  const vfloat32m4_t veb = __riscv_vreinterpret_f32m4(
      __riscv_vor(__riscv_vsrl(__riscv_vand(vxs_u32, exp_mask, vl), 8, vl),
                  bias_256_bits, vl));
  const vfloat32m4_t vm = __riscv_vreinterpret_f32m4(
      __riscv_vor(__riscv_vand(vxs_u32, mantissa_mask, vl), one_bits, vl));

  const vfloat32m4_t vpow2_bits = __riscv_vfnmsac(vmagic_exp, third, veb, vl);
  const vfloat32m4_t vpow2_nq = __riscv_vreinterpret_f32m4(
      __riscv_vsll(__riscv_vreinterpret_u32m4(vpow2_bits), 23, vl));
  const vfloat32m4_t vq_biased = __riscv_vfsub(vmagic_exp, vpow2_bits, vl);
  const vfloat32m4_t vrb = __riscv_vfnmsac(veb, 3.0f, vq_biased, vl);

  vfloat32m4_t vr_m = __riscv_vfmacc(vr_m_1, r_m_2, vm, vl);
  vr_m = __riscv_vfmacc(vr_m_0, vm, vr_m, vl);

  vfloat32m4_t vr_rem = __riscv_vfmacc(vr_rem_1, r_rem_2, vrb, vl);
  vr_rem = __riscv_vfmacc(vr_rem_0, vrb, vr_rem, vl);

  vfloat32m4_t vr =
      __riscv_vfmul(__riscv_vfmul(vpow2_nq, vr_m, vl), vr_rem, vl);

  // 1 residual Newton-Raphson step for r ~= xs^(-1/3).
  const vfloat32m4_t verr1 = __riscv_vfmacc(
      vneg_one, __riscv_vfmul(vxs, vr, vl), __riscv_vfmul(vr, vr, vl), vl);
  vr = __riscv_vfnmsac(vr, __riscv_vfmul(vr, third, vl), verr1, vl);

  // Residual finalizer for y ~= xs^(1/3).
  const vfloat32m4_t vy0 = __riscv_vfmul(__riscv_vfmul(vr, vr, vl), vxs, vl);
  const vfloat32m4_t verr2 = __riscv_vfmacc(vneg_one, vy0, vr, vl);
  vfloat32m4_t vy =
      __riscv_vfnmsac(vy0, __riscv_vfmul(vy0, two_thirds, vl), verr2, vl);

  vy = __riscv_vfmul_mu(vis_sub, vy, vy, sub_unscale, vl);

  // Preserve +/-0, +/-Inf, and NaN.
  const vbool8_t vis_special = __riscv_vmor(
      __riscv_vmfeq(vxs, 0.0f, vl), __riscv_vmseq(vexp_bits, exp_mask, vl), vl);
  vy = __riscv_vmerge(vy, vax, vis_special, vl);
  return __riscv_vfsgnj(vy, vx, vl);
}

}  // namespace

void cbrt_fp32_riscv_rvv(size_t m, size_t n, size_t stride_a_m, const void* a,
                         size_t stride_x_m, void* x, const unary_params*) {
  const size_t vlmax = __riscv_vsetvlmax_e32m4();
  const vfloat32m4_t vmagic_exp = __riscv_vfmv_v_f_f32m4(8388863.0f, vlmax);
  const vfloat32m4_t vneg_one = __riscv_vfmv_v_f_f32m4(-1.0f, vlmax);
  const vfloat32m4_t vr_rem_0 =
      __riscv_vfmv_v_f_f32m4(0.7937005259840998f, vlmax);
  const vfloat32m4_t vr_rem_1 =
      __riscv_vfmv_v_f_f32m4(-0.1850197375262817f, vlmax);
  const vfloat32m4_t vr_m_0 = __riscv_vfmv_v_f_f32m4(1.3835059193f, vlmax);
  const vfloat32m4_t vr_m_1 = __riscv_vfmv_v_f_f32m4(-0.4768420564f, vlmax);

  for (size_t i = 0; i < m; ++i) {
    const float* a_row = reinterpret_cast<const float*>(a);
    float* x_row = reinterpret_cast<float*>(x);
    size_t rem = n;
    if (rem >= vlmax) {
      const size_t vl = vlmax;
      do {
        const vfloat32m4_t vx = __riscv_vle32_v_f32m4(a_row, vl);
        a_row += vl;
        const vfloat32m4_t vy = cbrt_rvv_m4(vx, vmagic_exp, vneg_one, vr_rem_0,
                                            vr_rem_1, vr_m_0, vr_m_1, vl);
        __riscv_vse32(x_row, vy, vl);
        x_row += vl;
        rem -= vl;
      } while (rem >= vl);
    }
    if (rem != 0) {
      const size_t vl = __riscv_vsetvl_e32m4(rem);
      const vfloat32m4_t vx = __riscv_vle32_v_f32m4(a_row, vl);
      const vfloat32m4_t vy = cbrt_rvv_m4(vx, vmagic_exp, vneg_one, vr_rem_0,
                                          vr_rem_1, vr_m_0, vr_m_1, vl);
      __riscv_vse32(x_row, vy, vl);
    }
    a = offset_bytes(a, stride_a_m);
    x = offset_bytes(x, stride_x_m);
  }
}

}  // namespace ynn
