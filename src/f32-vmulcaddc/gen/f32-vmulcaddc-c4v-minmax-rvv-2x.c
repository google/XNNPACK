// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-vmulcaddc/rvv.c.in
//   Generator: tools/xngen
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <riscv_vector.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/vmulcaddc.h"


void xnn_f32_vmulcaddc_minmax_ukernel_c4v__rvv_2x(
    size_t rows,
    size_t channels,
    const void* restrict input_ptr,
    size_t input_stride,
    const void* restrict weights_ptr,
    void* restrict output_ptr,
    size_t output_stride,
    const void* restrict params_ptr)
{
  const float* input = (const float*) input_ptr;
  const float* weights = (const float*) weights_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f32_minmax_params* params = (const struct xnn_f32_minmax_params*) params_ptr;
  assert(rows != 0);
  assert(channels != 0);
  assert(channels % sizeof(float) == 0);

  const float* i0 = input;
  float* o0 = output;
  const float* i1 = (const float*) ((uintptr_t) i0 + input_stride);
  float* o1 = (float*) ((uintptr_t) o0 + output_stride);

  const size_t input_increment = input_stride * 2 - channels;
  const size_t output_increment = output_stride * 2 - channels;

  const float min_val = params->scalar.min;
  const float max_val = params->scalar.max;

  do {
    if XNN_UNPREDICTABLE(rows < 2) {
      i1 = i0;
      o1 = o0;
    }

    const float* w = weights;
    size_t c = channels / sizeof(float);
    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    size_t vl = vlmax;

    while (c > 0) {
      if XNN_UNLIKELY(c < vlmax) {
        vl = __riscv_vsetvl_e32m4(c);
      }

      vfloat32m4_t vscale = __riscv_vle32_v_f32m4(w, vl);
      vfloat32m4_t vbias = __riscv_vle32_v_f32m4(w + vlmax, vl);
      w += 2 * vlmax;

      vfloat32m4_t vacc0 = __riscv_vle32_v_f32m4(i0, vl); i0 += vl;
      vfloat32m4_t vacc1 = __riscv_vle32_v_f32m4(i1, vl); i1 += vl;

      vacc0 = __riscv_vfmadd_vv_f32m4(vacc0, vscale, vbias, vl);
      vacc1 = __riscv_vfmadd_vv_f32m4(vacc1, vscale, vbias, vl);

      vacc0 = __riscv_vfmax_vf_f32m4(vacc0, min_val, vl);
      vacc1 = __riscv_vfmax_vf_f32m4(vacc1, min_val, vl);

      vacc0 = __riscv_vfmin_vf_f32m4(vacc0, max_val, vl);
      vacc1 = __riscv_vfmin_vf_f32m4(vacc1, max_val, vl);

      __riscv_vse32_v_f32m4(o0, vacc0, vl); o0 += vl;
      __riscv_vse32_v_f32m4(o1, vacc1, vl); o1 += vl;

      c -= vl;
    }

    i0 = (const float*) ((uintptr_t) i0 + input_increment);
    o0 = (float*) ((uintptr_t) o0 + output_increment);
    i1 = (const float*) ((uintptr_t) i1 + input_increment);
    o1 = (float*) ((uintptr_t) o1 + output_increment);
    rows = doz(rows, 2);
  } while (rows != 0);
}
