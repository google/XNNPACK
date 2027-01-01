// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-avgpool/avgpool.c.in
//   Generator: tools/xngen
//
// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/simd/f32-hvx.h"

static XNN_INLINE xnn_simd_f32_t clamp_f32(xnn_simd_f32_t x, xnn_simd_f32_t min, xnn_simd_f32_t max) {
  const xnn_simd_f32_t clamped = xnn_min_f32(xnn_max_f32(x, min), max);
  const HVX_VectorPred nan = Q6_Q_vcmp_gt_VuwVuw(xnn_abs_f32(x), Q6_V_vsplat_R(0x7F800000));
  return Q6_V_vmux_QVV(nan, x, clamped);
}
void xnn_f32_avgpool_minmax_ukernel_9p__hvx_u32(
    size_t output_pixels,
    size_t kernel_elements,
    size_t channels,
    const void** input_ptr,
    size_t input_offset,
    size_t input_pixel_stride,
    const void* zero_ptr,
    const void* multiplier_ptr,
    void* output_ptr,
    size_t input_increment,
    size_t output_increment,
    const void* restrict params_ptr)
{
  const float** input = (const float**) input_ptr;
  const float* zero = (const float*) zero_ptr;
  const float* multiplier = (const float*) multiplier_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f32_scaleminmax_params* params = (const struct xnn_f32_scaleminmax_params*) params_ptr;
  assert(output_pixels != 0);
  assert(channels != 0);

  const xnn_simd_f32_t vmin = xnn_set1_f32(params->scalar.min);
  const xnn_simd_f32_t vmax = xnn_set1_f32(params->scalar.max);
  XNN_FORCE_REALIZATION(vmin);
  XNN_FORCE_REALIZATION(vmax);

  xnn_simd_f32_t vscale = xnn_set1_f32(params->scalar.scale);

  do {
    // Start with the previous output as the zero buffer.
    const float* prev_output = zero;

    const float** i = input;

    // Passes 0 - n-1: load the output, add 9 inputs.
    size_t k = kernel_elements;
    for (; k > 9; k -= 9) {
      const float* i0 = *i++;
      assert(i0 != NULL);
      if XNN_UNPREDICTABLE(i0 != zero) {
        i0 = (const float*) ((uintptr_t) i0 + input_offset);
      }
      const float* i1 = *i++;
      assert(i1 != NULL);
      if XNN_UNPREDICTABLE(i1 != zero) {
        i1 = (const float*) ((uintptr_t) i1 + input_offset);
      }
      const float* i2 = *i++;
      assert(i2 != NULL);
      if XNN_UNPREDICTABLE(i2 != zero) {
        i2 = (const float*) ((uintptr_t) i2 + input_offset);
      }
      const float* i3 = *i++;
      assert(i3 != NULL);
      if XNN_UNPREDICTABLE(i3 != zero) {
        i3 = (const float*) ((uintptr_t) i3 + input_offset);
      }
      const float* i4 = *i++;
      assert(i4 != NULL);
      if XNN_UNPREDICTABLE(i4 != zero) {
        i4 = (const float*) ((uintptr_t) i4 + input_offset);
      }
      const float* i5 = *i++;
      assert(i5 != NULL);
      if XNN_UNPREDICTABLE(i5 != zero) {
        i5 = (const float*) ((uintptr_t) i5 + input_offset);
      }
      const float* i6 = *i++;
      assert(i6 != NULL);
      if XNN_UNPREDICTABLE(i6 != zero) {
        i6 = (const float*) ((uintptr_t) i6 + input_offset);
      }
      const float* i7 = *i++;
      assert(i7 != NULL);
      if XNN_UNPREDICTABLE(i7 != zero) {
        i7 = (const float*) ((uintptr_t) i7 + input_offset);
      }
      const float* i8 = *i++;
      assert(i8 != NULL);
      if XNN_UNPREDICTABLE(i8 != zero) {
        i8 = (const float*) ((uintptr_t) i8 + input_offset);
      }

      float* o = output;
      size_t c = channels;
      for (; c >= 32; c -= 32) {
        const xnn_simd_f32_t vi0 = xnn_loadu_f32(i0); i0 += 32;
        const xnn_simd_f32_t vi1 = xnn_loadu_f32(i1); i1 += 32;
        const xnn_simd_f32_t vi2 = xnn_loadu_f32(i2); i2 += 32;
        const xnn_simd_f32_t vi3 = xnn_loadu_f32(i3); i3 += 32;
        const xnn_simd_f32_t vi4 = xnn_loadu_f32(i4); i4 += 32;
        const xnn_simd_f32_t vi5 = xnn_loadu_f32(i5); i5 += 32;
        const xnn_simd_f32_t vi6 = xnn_loadu_f32(i6); i6 += 32;
        const xnn_simd_f32_t vi7 = xnn_loadu_f32(i7); i7 += 32;
        const xnn_simd_f32_t vi8 = xnn_loadu_f32(i8); i8 += 32;
        const xnn_simd_f32_t vprev = xnn_loadu_f32(prev_output); prev_output += 32;

        const xnn_simd_f32_t vsum018 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(vi0, vi1), vi8);
        const xnn_simd_f32_t vsum23 = Q6_Vsf_vadd_VsfVsf(vi2, vi3);
        const xnn_simd_f32_t vsum45 = Q6_Vsf_vadd_VsfVsf(vi4, vi5);
        const xnn_simd_f32_t vsum67 = Q6_Vsf_vadd_VsfVsf(vi6, vi7);

        const xnn_simd_f32_t vsum2345 = Q6_Vsf_vadd_VsfVsf(vsum23, vsum45);
        const xnn_simd_f32_t vsum01678 = Q6_Vsf_vadd_VsfVsf(vsum018, vsum67);
        const xnn_simd_f32_t vsum012345678 = Q6_Vsf_vadd_VsfVsf(vsum2345, vsum01678);
        const xnn_simd_f32_t vacc = Q6_Vsf_vadd_VsfVsf(vprev, vsum012345678);
        xnn_storeu_f32(o, vacc); o += 32;
      }
      if (c > 0) {
        const xnn_simd_f32_t vi0 = xnn_load_tail_f32(i0, c);
        const xnn_simd_f32_t vi1 = xnn_load_tail_f32(i1, c);
        const xnn_simd_f32_t vi2 = xnn_load_tail_f32(i2, c);
        const xnn_simd_f32_t vi3 = xnn_load_tail_f32(i3, c);
        const xnn_simd_f32_t vi4 = xnn_load_tail_f32(i4, c);
        const xnn_simd_f32_t vi5 = xnn_load_tail_f32(i5, c);
        const xnn_simd_f32_t vi6 = xnn_load_tail_f32(i6, c);
        const xnn_simd_f32_t vi7 = xnn_load_tail_f32(i7, c);
        const xnn_simd_f32_t vi8 = xnn_load_tail_f32(i8, c);
        const xnn_simd_f32_t vprev = xnn_load_tail_safe_f32(prev_output, c);

        const xnn_simd_f32_t vsum018 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(vi0, vi1), vi8);
        const xnn_simd_f32_t vsum23 = Q6_Vsf_vadd_VsfVsf(vi2, vi3);
        const xnn_simd_f32_t vsum45 = Q6_Vsf_vadd_VsfVsf(vi4, vi5);
        const xnn_simd_f32_t vsum67 = Q6_Vsf_vadd_VsfVsf(vi6, vi7);

        const xnn_simd_f32_t vsum2345 = Q6_Vsf_vadd_VsfVsf(vsum23, vsum45);
        const xnn_simd_f32_t vsum01678 = Q6_Vsf_vadd_VsfVsf(vsum018, vsum67);
        const xnn_simd_f32_t vsum012345678 = Q6_Vsf_vadd_VsfVsf(vsum2345, vsum01678);
        const xnn_simd_f32_t vacc = Q6_Vsf_vadd_VsfVsf(vprev, vsum012345678);
        xnn_store_tail_f32(o, vacc, c);
      }

      // Subsequent passes read from the previous output.
      prev_output = output;
    }

    // Final pass: load the output, add remaining kernel elements, apply scaling/min/max
    const float* i0 = 0 < k ? *i++ : zero;
    assert(i0 != NULL);
    if XNN_UNPREDICTABLE(i0 != zero) {
      i0 = (const float*) ((uintptr_t) i0 + input_offset);
    }
    const float* i1 = 1 < k ? *i++ : zero;
    assert(i1 != NULL);
    if XNN_UNPREDICTABLE(i1 != zero) {
      i1 = (const float*) ((uintptr_t) i1 + input_offset);
    }
    const float* i2 = 2 < k ? *i++ : zero;
    assert(i2 != NULL);
    if XNN_UNPREDICTABLE(i2 != zero) {
      i2 = (const float*) ((uintptr_t) i2 + input_offset);
    }
    const float* i3 = 3 < k ? *i++ : zero;
    assert(i3 != NULL);
    if XNN_UNPREDICTABLE(i3 != zero) {
      i3 = (const float*) ((uintptr_t) i3 + input_offset);
    }
    const float* i4 = 4 < k ? *i++ : zero;
    assert(i4 != NULL);
    if XNN_UNPREDICTABLE(i4 != zero) {
      i4 = (const float*) ((uintptr_t) i4 + input_offset);
    }
    const float* i5 = 5 < k ? *i++ : zero;
    assert(i5 != NULL);
    if XNN_UNPREDICTABLE(i5 != zero) {
      i5 = (const float*) ((uintptr_t) i5 + input_offset);
    }
    const float* i6 = 6 < k ? *i++ : zero;
    assert(i6 != NULL);
    if XNN_UNPREDICTABLE(i6 != zero) {
      i6 = (const float*) ((uintptr_t) i6 + input_offset);
    }
    const float* i7 = 7 < k ? *i++ : zero;
    assert(i7 != NULL);
    if XNN_UNPREDICTABLE(i7 != zero) {
      i7 = (const float*) ((uintptr_t) i7 + input_offset);
    }
    const float* i8 = 8 < k ? *i++ : zero;
    assert(i8 != NULL);
    if XNN_UNPREDICTABLE(i8 != zero) {
      i8 = (const float*) ((uintptr_t) i8 + input_offset);
    }

    if (multiplier != NULL) {
      vscale = xnn_set1_f32(*multiplier++);
    }
    float* o = output;
    size_t c = channels;
    for (; c >= 32; c -= 32) {
      const xnn_simd_f32_t vi0 = xnn_loadu_f32(i0); i0 += 32;
      const xnn_simd_f32_t vi1 = xnn_loadu_f32(i1); i1 += 32;
      const xnn_simd_f32_t vi2 = xnn_loadu_f32(i2); i2 += 32;
      const xnn_simd_f32_t vi3 = xnn_loadu_f32(i3); i3 += 32;
      const xnn_simd_f32_t vi4 = xnn_loadu_f32(i4); i4 += 32;
      const xnn_simd_f32_t vi5 = xnn_loadu_f32(i5); i5 += 32;
      const xnn_simd_f32_t vi6 = xnn_loadu_f32(i6); i6 += 32;
      const xnn_simd_f32_t vi7 = xnn_loadu_f32(i7); i7 += 32;
      const xnn_simd_f32_t vi8 = xnn_loadu_f32(i8); i8 += 32;
      const xnn_simd_f32_t vprev = xnn_loadu_f32(prev_output); prev_output += 32;

      const xnn_simd_f32_t vsum018 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(vi0, vi1), vi8);
      const xnn_simd_f32_t vsum23 = Q6_Vsf_vadd_VsfVsf(vi2, vi3);
      const xnn_simd_f32_t vsum45 = Q6_Vsf_vadd_VsfVsf(vi4, vi5);
      const xnn_simd_f32_t vsum67 = Q6_Vsf_vadd_VsfVsf(vi6, vi7);

      const xnn_simd_f32_t vsum2345 = Q6_Vsf_vadd_VsfVsf(vsum23, vsum45);
      const xnn_simd_f32_t vsum01678 = Q6_Vsf_vadd_VsfVsf(vsum018, vsum67);
      const xnn_simd_f32_t vsum012345678 = Q6_Vsf_vadd_VsfVsf(vsum2345, vsum01678);

      xnn_simd_f32_t vacc = Q6_Vsf_vadd_VsfVsf(vprev, vsum012345678);

      vacc = Q6_Vsf_vmpy_VsfVsf(vacc, vscale);
      vacc = clamp_f32(vacc, vmin, vmax);

      xnn_storeu_f32(o, vacc); o += 32;
    }
    if (c > 0) {
      const xnn_simd_f32_t vi0 = xnn_load_tail_f32(i0, c);
      const xnn_simd_f32_t vi1 = xnn_load_tail_f32(i1, c);
      const xnn_simd_f32_t vi2 = xnn_load_tail_f32(i2, c);
      const xnn_simd_f32_t vi3 = xnn_load_tail_f32(i3, c);
      const xnn_simd_f32_t vi4 = xnn_load_tail_f32(i4, c);
      const xnn_simd_f32_t vi5 = xnn_load_tail_f32(i5, c);
      const xnn_simd_f32_t vi6 = xnn_load_tail_f32(i6, c);
      const xnn_simd_f32_t vi7 = xnn_load_tail_f32(i7, c);
      const xnn_simd_f32_t vi8 = xnn_load_tail_f32(i8, c);
      const xnn_simd_f32_t vprev = xnn_load_tail_safe_f32(prev_output, c);

      const xnn_simd_f32_t vsum018 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(vi0, vi1), vi8);
      const xnn_simd_f32_t vsum23 = Q6_Vsf_vadd_VsfVsf(vi2, vi3);
      const xnn_simd_f32_t vsum45 = Q6_Vsf_vadd_VsfVsf(vi4, vi5);
      const xnn_simd_f32_t vsum67 = Q6_Vsf_vadd_VsfVsf(vi6, vi7);

      const xnn_simd_f32_t vsum2345 = Q6_Vsf_vadd_VsfVsf(vsum23, vsum45);
      const xnn_simd_f32_t vsum01678 = Q6_Vsf_vadd_VsfVsf(vsum018, vsum67);
      const xnn_simd_f32_t vsum012345678 = Q6_Vsf_vadd_VsfVsf(vsum2345, vsum01678);

      xnn_simd_f32_t vacc = Q6_Vsf_vadd_VsfVsf(vprev, vsum012345678);

      vacc = Q6_Vsf_vmpy_VsfVsf(vacc, vscale);
      vacc = clamp_f32(vacc, vmin, vmax);

      xnn_store_tail_f32(o, vacc, c); o += c;
    }

    input = (const float**) ((uintptr_t) input + input_increment);
    input_offset += input_pixel_stride;
    output = (float*) ((uintptr_t) output + output_increment);
  } while (--output_pixels != 0);
}
