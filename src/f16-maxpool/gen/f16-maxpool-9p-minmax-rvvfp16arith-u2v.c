// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-maxpool/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <math.h>
#include "src/xnnpack/maxpool.h"
#include <riscv_vector.h>


static XNN_INLINE vfloat16m2_t max_nan(
    vfloat16m2_t a, vfloat16m2_t b, size_t vl) {
  const vbool8_t unordered =
      __riscv_vmor(__riscv_vmfne(a, a, vl), __riscv_vmfne(b, b, vl), vl);
  return __riscv_vfmerge(__riscv_vfmax(a, b, vl), (xnn_float16) NAN, unordered, vl);
}

void xnn_f16_maxpool_minmax_ukernel_9p__rvvfp16arith_u2v(
    size_t output_pixels,
    size_t kernel_elements,
    size_t channels,
    const void** input_ptr,
    size_t input_offset,
    size_t input_pixel_stride,
    void* output_ptr,
    size_t input_increment,
    size_t output_increment,
    const void* restrict params_ptr)
{
  const xnn_float16** input = (const xnn_float16**) input_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;
  const struct xnn_f16_minmax_params* params = (const struct xnn_f16_minmax_params*) params_ptr;
  assert(output_pixels != 0);
  assert(kernel_elements != 0);
  assert(channels != 0);

  const xnn_float16 output_min = params->scalar.min;
  const xnn_float16 output_max = params->scalar.max;
  do {
    const xnn_float16** i = input;

    // First pass: load the inputs, store the max pool in the output.
    const xnn_float16* i0 = *i++;
    const xnn_float16* i1 = 1 < kernel_elements ? *i++ : i0;
    const xnn_float16* i2 = 2 < kernel_elements ? *i++ : i0;
    const xnn_float16* i3 = 3 < kernel_elements ? *i++ : i0;
    const xnn_float16* i4 = 4 < kernel_elements ? *i++ : i0;
    const xnn_float16* i5 = 5 < kernel_elements ? *i++ : i0;
    const xnn_float16* i6 = 6 < kernel_elements ? *i++ : i0;
    const xnn_float16* i7 = 7 < kernel_elements ? *i++ : i0;
    const xnn_float16* i8 = 8 < kernel_elements ? *i++ : i0;
    i0 = (const xnn_float16*) ((uintptr_t) i0 + input_offset);
    i1 = (const xnn_float16*) ((uintptr_t) i1 + input_offset);
    i2 = (const xnn_float16*) ((uintptr_t) i2 + input_offset);
    i3 = (const xnn_float16*) ((uintptr_t) i3 + input_offset);
    i4 = (const xnn_float16*) ((uintptr_t) i4 + input_offset);
    i5 = (const xnn_float16*) ((uintptr_t) i5 + input_offset);
    i6 = (const xnn_float16*) ((uintptr_t) i6 + input_offset);
    i7 = (const xnn_float16*) ((uintptr_t) i7 + input_offset);
    i8 = (const xnn_float16*) ((uintptr_t) i8 + input_offset);

    xnn_float16* o = output;
    size_t c = channels;
    do {
      size_t vl = __riscv_vsetvl_e16m2(c);
      vfloat16m2_t vi0 = __riscv_vle16_v_f16m2(i0, vl); i0 += vl;
      vfloat16m2_t vi1 = __riscv_vle16_v_f16m2(i1, vl); i1 += vl;
      vfloat16m2_t vi2 = __riscv_vle16_v_f16m2(i2, vl); i2 += vl;
      vfloat16m2_t vi3 = __riscv_vle16_v_f16m2(i3, vl); i3 += vl;
      vfloat16m2_t vi4 = __riscv_vle16_v_f16m2(i4, vl); i4 += vl;
      vfloat16m2_t vi5 = __riscv_vle16_v_f16m2(i5, vl); i5 += vl;
      vfloat16m2_t vi6 = __riscv_vle16_v_f16m2(i6, vl); i6 += vl;
      vfloat16m2_t vi7 = __riscv_vle16_v_f16m2(i7, vl); i7 += vl;
      vfloat16m2_t vi8 = __riscv_vle16_v_f16m2(i8, vl); i8 += vl;

      vfloat16m2_t vmax01 = max_nan(vi0, vi1, vl);
      vfloat16m2_t vmax23 = max_nan(vi2, vi3, vl);
      vfloat16m2_t vmax45 = max_nan(vi4, vi5, vl);
      vfloat16m2_t vmax67 = max_nan(vi6, vi7, vl);
      vfloat16m2_t vmax018 = max_nan(vmax01, vi8, vl);

      vfloat16m2_t vmax2345 = max_nan(vmax23, vmax45, vl);
      vfloat16m2_t vmax01678 = max_nan(vmax67, vmax018, vl);
      vfloat16m2_t vacc = max_nan(vmax2345, vmax01678, vl);

      vacc = __riscv_vfmax_mu(__riscv_vmfeq(vacc, vacc, vl), vacc, vacc, output_min, vl);
      vacc = __riscv_vfmin_mu(__riscv_vmfeq(vacc, vacc, vl), vacc, vacc, output_max, vl);
      __riscv_vse16_v_f16m2(o, vacc, vl); o += vl;

      c -= vl;
    } while (c != 0);

    // Passes 1 - n: Max more inputs to the output.
    for (ptrdiff_t k = (ptrdiff_t) kernel_elements - 9; k > 0; k -= 9) {
      const xnn_float16* i0 = *i++;
      const xnn_float16* i1 = 1 < k ? *i++ : i0;
      const xnn_float16* i2 = 2 < k ? *i++ : i0;
      const xnn_float16* i3 = 3 < k ? *i++ : i0;
      const xnn_float16* i4 = 4 < k ? *i++ : i0;
      const xnn_float16* i5 = 5 < k ? *i++ : i0;
      const xnn_float16* i6 = 6 < k ? *i++ : i0;
      const xnn_float16* i7 = 7 < k ? *i++ : i0;
      const xnn_float16* i8 = 8 < k ? *i++ : i0;
      i0 = (const xnn_float16*) ((uintptr_t) i0 + input_offset);
      i1 = (const xnn_float16*) ((uintptr_t) i1 + input_offset);
      i2 = (const xnn_float16*) ((uintptr_t) i2 + input_offset);
      i3 = (const xnn_float16*) ((uintptr_t) i3 + input_offset);
      i4 = (const xnn_float16*) ((uintptr_t) i4 + input_offset);
      i5 = (const xnn_float16*) ((uintptr_t) i5 + input_offset);
      i6 = (const xnn_float16*) ((uintptr_t) i6 + input_offset);
      i7 = (const xnn_float16*) ((uintptr_t) i7 + input_offset);
      i8 = (const xnn_float16*) ((uintptr_t) i8 + input_offset);

      o = output;
      size_t c = channels;
      do {
        size_t vl = __riscv_vsetvl_e16m2(c);

        vfloat16m2_t vi0 = __riscv_vle16_v_f16m2(i0, vl); i0 += vl;
        vfloat16m2_t vi1 = __riscv_vle16_v_f16m2(i1, vl); i1 += vl;
        vfloat16m2_t vi2 = __riscv_vle16_v_f16m2(i2, vl); i2 += vl;
        vfloat16m2_t vi3 = __riscv_vle16_v_f16m2(i3, vl); i3 += vl;
        vfloat16m2_t vi4 = __riscv_vle16_v_f16m2(i4, vl); i4 += vl;
        vfloat16m2_t vi5 = __riscv_vle16_v_f16m2(i5, vl); i5 += vl;
        vfloat16m2_t vi6 = __riscv_vle16_v_f16m2(i6, vl); i6 += vl;
        vfloat16m2_t vi7 = __riscv_vle16_v_f16m2(i7, vl); i7 += vl;
        vfloat16m2_t vi8 = __riscv_vle16_v_f16m2(i8, vl); i8 += vl;

        vfloat16m2_t vprev = __riscv_vle16_v_f16m2(o, vl);

        vfloat16m2_t vmax01 = max_nan(vi0, vi1, vl);
        vfloat16m2_t vmax23 = max_nan(vi2, vi3, vl);
        vfloat16m2_t vmax45 = max_nan(vi4, vi5, vl);
        vfloat16m2_t vmax67 = max_nan(vi6, vi7, vl);
        vfloat16m2_t vmax018 = max_nan(vmax01, vi8, vl);

        vfloat16m2_t vmax2345 = max_nan(vmax23, vmax45, vl);
        vfloat16m2_t vmax01678 = max_nan(vmax67, vmax018, vl);
        vfloat16m2_t vmax012345678 = max_nan(vmax2345, vmax01678, vl);

        vfloat16m2_t vacc = max_nan(vprev, vmax012345678, vl);
        vacc = __riscv_vfmin_mu(__riscv_vmfeq(vacc, vacc, vl), vacc, vacc, output_max, vl);
        __riscv_vse16_v_f16m2(o, vacc, vl); o += vl;

        c -= vl;
      } while (c != 0);
    }
    input = (const xnn_float16**) ((uintptr_t) input + input_increment);
    input_offset += input_pixel_stride;
    output = (xnn_float16*) ((uintptr_t) output + output_increment);
  } while (--output_pixels != 0);
}
