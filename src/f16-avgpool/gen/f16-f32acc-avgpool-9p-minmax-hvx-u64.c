// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-avgpool/avgpool-f16-f32acc.c.in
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
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/simd/f32-hvx.h"


static XNN_INLINE xnn_simd_f32_t xnn_loadu_f16_f32(
    const xnn_float16* input)
{
  return xnn_cvt_f32_f16(xnn_loadu_f16(input));
}

static XNN_INLINE xnn_simd_f32_t xnn_load_tail_f16_f32(
    const xnn_float16* input, size_t elements)
{
  return xnn_cvt_f32_f16(xnn_load_tail_f16(input, elements));
}

static XNN_INLINE void xnn_store_f32_f16(
    xnn_float16* output, xnn_simd_f32_t value)
{
  xnn_store_tail_f16(output, xnn_cvt_f16_f32(value), xnn_simd_size_f32);
}

static XNN_INLINE void xnn_store_tail_f32_f16(
    xnn_float16* output, xnn_simd_f32_t value, size_t elements)
{
  xnn_store_tail_f16(output, xnn_cvt_f16_f32(value), elements);
}


void xnn_f16_f32acc_avgpool_minmax_ukernel_9p__hvx_u64(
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
    const void* restrict params_ptr) XNN_OOB_READS
{
  const xnn_float16** input = (const xnn_float16**) input_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  const xnn_float16* multiplier = (const xnn_float16*) multiplier_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;
  const struct xnn_f16_scaleminmax_params* params = (const struct xnn_f16_scaleminmax_params*) params_ptr;
  assert(output_pixels != 0);
  assert(channels != 0);
  assert(xnn_simd_size_f32 == 32);

  const xnn_simd_f32_t vmin =
      xnn_set1_f32(xnn_float16_to_float(params->scalar.min));
  const xnn_simd_f32_t vmax =
      xnn_set1_f32(xnn_float16_to_float(params->scalar.max));
  XNN_FORCE_REALIZATION(vmin);
  XNN_FORCE_REALIZATION(vmax);

  xnn_simd_f32_t vscale =
      xnn_set1_f32(xnn_float16_to_float(params->scalar.scale));

  do {
    // Start with the previous output as the zero buffer.
    const xnn_float16* prev_output = zero;

    const xnn_float16** i = input;

    // Passes 0 - n-1: load the output, add 9 inputs.
    size_t k = kernel_elements;
    for (; k > 9; k -= 9) {
      const xnn_float16* i0 = *i++;
      assert(i0 != NULL);
      if XNN_UNPREDICTABLE(i0 != zero) {
        i0 = (const xnn_float16*) ((uintptr_t) i0 + input_offset);
      }
      const xnn_float16* i1 = *i++;
      assert(i1 != NULL);
      if XNN_UNPREDICTABLE(i1 != zero) {
        i1 = (const xnn_float16*) ((uintptr_t) i1 + input_offset);
      }
      const xnn_float16* i2 = *i++;
      assert(i2 != NULL);
      if XNN_UNPREDICTABLE(i2 != zero) {
        i2 = (const xnn_float16*) ((uintptr_t) i2 + input_offset);
      }
      const xnn_float16* i3 = *i++;
      assert(i3 != NULL);
      if XNN_UNPREDICTABLE(i3 != zero) {
        i3 = (const xnn_float16*) ((uintptr_t) i3 + input_offset);
      }
      const xnn_float16* i4 = *i++;
      assert(i4 != NULL);
      if XNN_UNPREDICTABLE(i4 != zero) {
        i4 = (const xnn_float16*) ((uintptr_t) i4 + input_offset);
      }
      const xnn_float16* i5 = *i++;
      assert(i5 != NULL);
      if XNN_UNPREDICTABLE(i5 != zero) {
        i5 = (const xnn_float16*) ((uintptr_t) i5 + input_offset);
      }
      const xnn_float16* i6 = *i++;
      assert(i6 != NULL);
      if XNN_UNPREDICTABLE(i6 != zero) {
        i6 = (const xnn_float16*) ((uintptr_t) i6 + input_offset);
      }
      const xnn_float16* i7 = *i++;
      assert(i7 != NULL);
      if XNN_UNPREDICTABLE(i7 != zero) {
        i7 = (const xnn_float16*) ((uintptr_t) i7 + input_offset);
      }
      const xnn_float16* i8 = *i++;
      assert(i8 != NULL);
      if XNN_UNPREDICTABLE(i8 != zero) {
        i8 = (const xnn_float16*) ((uintptr_t) i8 + input_offset);
      }

      xnn_float16* o = output;
      size_t c = channels;
      for (; c >= 64; c -= 64) {
        const HVX_VectorPair vw0 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i0)); i0 += 64;
        const HVX_VectorPair vw1 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i1)); i1 += 64;
        const HVX_VectorPair vw8 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i8)); i8 += 64;
        const xnn_simd_f32_t vlo018 = xnn_add_f32(xnn_add_f32(Q6_V_lo_W(vw0), Q6_V_lo_W(vw1)), Q6_V_lo_W(vw8));
        const xnn_simd_f32_t vhi018 = xnn_add_f32(xnn_add_f32(Q6_V_hi_W(vw0), Q6_V_hi_W(vw1)), Q6_V_hi_W(vw8));

        const HVX_VectorPair vw2 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i2)); i2 += 64;
        const HVX_VectorPair vw3 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i3)); i3 += 64;
        const xnn_simd_f32_t vlo23 = xnn_add_f32(Q6_V_lo_W(vw2), Q6_V_lo_W(vw3));
        const xnn_simd_f32_t vhi23 = xnn_add_f32(Q6_V_hi_W(vw2), Q6_V_hi_W(vw3));

        const HVX_VectorPair vw4 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i4)); i4 += 64;
        const HVX_VectorPair vw5 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i5)); i5 += 64;
        const xnn_simd_f32_t vlo45 = xnn_add_f32(Q6_V_lo_W(vw4), Q6_V_lo_W(vw5));
        const xnn_simd_f32_t vhi45 = xnn_add_f32(Q6_V_hi_W(vw4), Q6_V_hi_W(vw5));

        const HVX_VectorPair vw6 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i6)); i6 += 64;
        const HVX_VectorPair vw7 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i7)); i7 += 64;
        const xnn_simd_f32_t vlo67 = xnn_add_f32(Q6_V_lo_W(vw6), Q6_V_lo_W(vw7));
        const xnn_simd_f32_t vhi67 = xnn_add_f32(Q6_V_hi_W(vw6), Q6_V_hi_W(vw7));

        const HVX_VectorPair vwprev = xnn_cvt_w_f32_f16(xnn_loadu_f16(prev_output)); prev_output += 64;
        const xnn_simd_f32_t vlo = xnn_add_f32(
            Q6_V_lo_W(vwprev),
            xnn_add_f32(xnn_add_f32(vlo23, vlo45), xnn_add_f32(vlo018, vlo67)));
        const xnn_simd_f32_t vhi = xnn_add_f32(
            Q6_V_hi_W(vwprev),
            xnn_add_f32(xnn_add_f32(vhi23, vhi45), xnn_add_f32(vhi018, vhi67)));
        xnn_storeu_f16(o, xnn_cvt_f16_f32_f32(vlo, vhi)); o += 64;
      }
      for (; c >= 32; c -= 32) {
        const xnn_simd_f32_t vi0 = xnn_loadu_f16_f32(i0); i0 += 32;
        const xnn_simd_f32_t vi1 = xnn_loadu_f16_f32(i1); i1 += 32;
        const xnn_simd_f32_t vi2 = xnn_loadu_f16_f32(i2); i2 += 32;
        const xnn_simd_f32_t vi3 = xnn_loadu_f16_f32(i3); i3 += 32;
        const xnn_simd_f32_t vi4 = xnn_loadu_f16_f32(i4); i4 += 32;
        const xnn_simd_f32_t vi5 = xnn_loadu_f16_f32(i5); i5 += 32;
        const xnn_simd_f32_t vi6 = xnn_loadu_f16_f32(i6); i6 += 32;
        const xnn_simd_f32_t vi7 = xnn_loadu_f16_f32(i7); i7 += 32;
        const xnn_simd_f32_t vi8 = xnn_loadu_f16_f32(i8); i8 += 32;
        const xnn_simd_f32_t vprev = xnn_load_tail_f16_f32(prev_output, 32); prev_output += 32;

        const xnn_simd_f32_t vsum018 = xnn_add_f32(xnn_add_f32(vi0, vi1), vi8);
        const xnn_simd_f32_t vsum23 = xnn_add_f32(vi2, vi3);
        const xnn_simd_f32_t vsum45 = xnn_add_f32(vi4, vi5);
        const xnn_simd_f32_t vsum67 = xnn_add_f32(vi6, vi7);

        const xnn_simd_f32_t vsum2345 = xnn_add_f32(vsum23, vsum45);
        const xnn_simd_f32_t vsum01678 = xnn_add_f32(vsum018, vsum67);
        const xnn_simd_f32_t vsum012345678 = xnn_add_f32(vsum2345, vsum01678);
        const xnn_simd_f32_t vacc = xnn_add_f32(vprev, vsum012345678);
        xnn_store_f32_f16(o, vacc); o += 32;
      }
      if (c > 0) {
        const xnn_simd_f32_t vi0 = xnn_load_tail_f16_f32(i0, c);
        const xnn_simd_f32_t vi1 = xnn_load_tail_f16_f32(i1, c);
        const xnn_simd_f32_t vi2 = xnn_load_tail_f16_f32(i2, c);
        const xnn_simd_f32_t vi3 = xnn_load_tail_f16_f32(i3, c);
        const xnn_simd_f32_t vi4 = xnn_load_tail_f16_f32(i4, c);
        const xnn_simd_f32_t vi5 = xnn_load_tail_f16_f32(i5, c);
        const xnn_simd_f32_t vi6 = xnn_load_tail_f16_f32(i6, c);
        const xnn_simd_f32_t vi7 = xnn_load_tail_f16_f32(i7, c);
        const xnn_simd_f32_t vi8 = xnn_load_tail_f16_f32(i8, c);
        const xnn_simd_f32_t vprev = xnn_load_tail_f16_f32(prev_output, c);

        const xnn_simd_f32_t vsum018 = xnn_add_f32(xnn_add_f32(vi0, vi1), vi8);
        const xnn_simd_f32_t vsum23 = xnn_add_f32(vi2, vi3);
        const xnn_simd_f32_t vsum45 = xnn_add_f32(vi4, vi5);
        const xnn_simd_f32_t vsum67 = xnn_add_f32(vi6, vi7);

        const xnn_simd_f32_t vsum2345 = xnn_add_f32(vsum23, vsum45);
        const xnn_simd_f32_t vsum01678 = xnn_add_f32(vsum018, vsum67);
        const xnn_simd_f32_t vsum012345678 = xnn_add_f32(vsum2345, vsum01678);
        const xnn_simd_f32_t vacc = xnn_add_f32(vprev, vsum012345678);
        xnn_store_tail_f32_f16(o, vacc, c);
      }

      // Subsequent passes read from the previous output.
      prev_output = output;
    }

    // Final pass: add remaining kernel elements, then scale and clamp.
    const xnn_float16* i0 = 0 < k ? *i++ : zero;
    assert(i0 != NULL);
    if XNN_UNPREDICTABLE(i0 != zero) {
      i0 = (const xnn_float16*) ((uintptr_t) i0 + input_offset);
    }
    const xnn_float16* i1 = 1 < k ? *i++ : zero;
    assert(i1 != NULL);
    if XNN_UNPREDICTABLE(i1 != zero) {
      i1 = (const xnn_float16*) ((uintptr_t) i1 + input_offset);
    }
    const xnn_float16* i2 = 2 < k ? *i++ : zero;
    assert(i2 != NULL);
    if XNN_UNPREDICTABLE(i2 != zero) {
      i2 = (const xnn_float16*) ((uintptr_t) i2 + input_offset);
    }
    const xnn_float16* i3 = 3 < k ? *i++ : zero;
    assert(i3 != NULL);
    if XNN_UNPREDICTABLE(i3 != zero) {
      i3 = (const xnn_float16*) ((uintptr_t) i3 + input_offset);
    }
    const xnn_float16* i4 = 4 < k ? *i++ : zero;
    assert(i4 != NULL);
    if XNN_UNPREDICTABLE(i4 != zero) {
      i4 = (const xnn_float16*) ((uintptr_t) i4 + input_offset);
    }
    const xnn_float16* i5 = 5 < k ? *i++ : zero;
    assert(i5 != NULL);
    if XNN_UNPREDICTABLE(i5 != zero) {
      i5 = (const xnn_float16*) ((uintptr_t) i5 + input_offset);
    }
    const xnn_float16* i6 = 6 < k ? *i++ : zero;
    assert(i6 != NULL);
    if XNN_UNPREDICTABLE(i6 != zero) {
      i6 = (const xnn_float16*) ((uintptr_t) i6 + input_offset);
    }
    const xnn_float16* i7 = 7 < k ? *i++ : zero;
    assert(i7 != NULL);
    if XNN_UNPREDICTABLE(i7 != zero) {
      i7 = (const xnn_float16*) ((uintptr_t) i7 + input_offset);
    }
    const xnn_float16* i8 = 8 < k ? *i++ : zero;
    assert(i8 != NULL);
    if XNN_UNPREDICTABLE(i8 != zero) {
      i8 = (const xnn_float16*) ((uintptr_t) i8 + input_offset);
    }

    if (multiplier != NULL) {
      vscale = xnn_set1_f32(xnn_float16_to_float(*multiplier++));
    }
    xnn_float16* o = output;
    size_t c = channels;
    for (; c >= 64; c -= 64) {
      const HVX_VectorPair vw0 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i0)); i0 += 64;
      const HVX_VectorPair vw1 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i1)); i1 += 64;
      const HVX_VectorPair vw8 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i8)); i8 += 64;
      const xnn_simd_f32_t vlo018 = xnn_add_f32(xnn_add_f32(Q6_V_lo_W(vw0), Q6_V_lo_W(vw1)), Q6_V_lo_W(vw8));
      const xnn_simd_f32_t vhi018 = xnn_add_f32(xnn_add_f32(Q6_V_hi_W(vw0), Q6_V_hi_W(vw1)), Q6_V_hi_W(vw8));

      const HVX_VectorPair vw2 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i2)); i2 += 64;
      const HVX_VectorPair vw3 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i3)); i3 += 64;
      const xnn_simd_f32_t vlo23 = xnn_add_f32(Q6_V_lo_W(vw2), Q6_V_lo_W(vw3));
      const xnn_simd_f32_t vhi23 = xnn_add_f32(Q6_V_hi_W(vw2), Q6_V_hi_W(vw3));

      const HVX_VectorPair vw4 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i4)); i4 += 64;
      const HVX_VectorPair vw5 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i5)); i5 += 64;
      const xnn_simd_f32_t vlo45 = xnn_add_f32(Q6_V_lo_W(vw4), Q6_V_lo_W(vw5));
      const xnn_simd_f32_t vhi45 = xnn_add_f32(Q6_V_hi_W(vw4), Q6_V_hi_W(vw5));

      const HVX_VectorPair vw6 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i6)); i6 += 64;
      const HVX_VectorPair vw7 = xnn_cvt_w_f32_f16(xnn_loadu_f16(i7)); i7 += 64;
      const xnn_simd_f32_t vlo67 = xnn_add_f32(Q6_V_lo_W(vw6), Q6_V_lo_W(vw7));
      const xnn_simd_f32_t vhi67 = xnn_add_f32(Q6_V_hi_W(vw6), Q6_V_hi_W(vw7));

      const HVX_VectorPair vwprev = xnn_cvt_w_f32_f16(xnn_loadu_f16(prev_output)); prev_output += 64;
      xnn_simd_f32_t vlo = xnn_add_f32(
          Q6_V_lo_W(vwprev),
          xnn_add_f32(xnn_add_f32(vlo23, vlo45), xnn_add_f32(vlo018, vlo67)));
      vlo = xnn_mul_f32(vlo, vscale);
      vlo = xnn_max_f32(vlo, vmin);
      vlo = xnn_min_f32(vlo, vmax);

      xnn_simd_f32_t vhi = xnn_add_f32(
          Q6_V_hi_W(vwprev),
          xnn_add_f32(xnn_add_f32(vhi23, vhi45), xnn_add_f32(vhi018, vhi67)));
      vhi = xnn_mul_f32(vhi, vscale);
      vhi = xnn_max_f32(vhi, vmin);
      vhi = xnn_min_f32(vhi, vmax);

      xnn_storeu_f16(o, xnn_cvt_f16_f32_f32(vlo, vhi)); o += 64;
    }
    for (; c >= 32; c -= 32) {
      const xnn_simd_f32_t vi0 = xnn_loadu_f16_f32(i0); i0 += 32;
      const xnn_simd_f32_t vi1 = xnn_loadu_f16_f32(i1); i1 += 32;
      const xnn_simd_f32_t vi2 = xnn_loadu_f16_f32(i2); i2 += 32;
      const xnn_simd_f32_t vi3 = xnn_loadu_f16_f32(i3); i3 += 32;
      const xnn_simd_f32_t vi4 = xnn_loadu_f16_f32(i4); i4 += 32;
      const xnn_simd_f32_t vi5 = xnn_loadu_f16_f32(i5); i5 += 32;
      const xnn_simd_f32_t vi6 = xnn_loadu_f16_f32(i6); i6 += 32;
      const xnn_simd_f32_t vi7 = xnn_loadu_f16_f32(i7); i7 += 32;
      const xnn_simd_f32_t vi8 = xnn_loadu_f16_f32(i8); i8 += 32;
      const xnn_simd_f32_t vprev = xnn_load_tail_f16_f32(prev_output, 32); prev_output += 32;

      const xnn_simd_f32_t vsum018 = xnn_add_f32(xnn_add_f32(vi0, vi1), vi8);
      const xnn_simd_f32_t vsum23 = xnn_add_f32(vi2, vi3);
      const xnn_simd_f32_t vsum45 = xnn_add_f32(vi4, vi5);
      const xnn_simd_f32_t vsum67 = xnn_add_f32(vi6, vi7);

      const xnn_simd_f32_t vsum2345 = xnn_add_f32(vsum23, vsum45);
      const xnn_simd_f32_t vsum01678 = xnn_add_f32(vsum018, vsum67);
      const xnn_simd_f32_t vsum012345678 = xnn_add_f32(vsum2345, vsum01678);

      xnn_simd_f32_t vacc = xnn_add_f32(vprev, vsum012345678);
      vacc = xnn_mul_f32(vacc, vscale);
      vacc = xnn_max_f32(vacc, vmin);
      vacc = xnn_min_f32(vacc, vmax);

      xnn_store_f32_f16(o, vacc); o += 32;
    }
    if (c > 0) {
      const xnn_simd_f32_t vi0 = xnn_load_tail_f16_f32(i0, c);
      const xnn_simd_f32_t vi1 = xnn_load_tail_f16_f32(i1, c);
      const xnn_simd_f32_t vi2 = xnn_load_tail_f16_f32(i2, c);
      const xnn_simd_f32_t vi3 = xnn_load_tail_f16_f32(i3, c);
      const xnn_simd_f32_t vi4 = xnn_load_tail_f16_f32(i4, c);
      const xnn_simd_f32_t vi5 = xnn_load_tail_f16_f32(i5, c);
      const xnn_simd_f32_t vi6 = xnn_load_tail_f16_f32(i6, c);
      const xnn_simd_f32_t vi7 = xnn_load_tail_f16_f32(i7, c);
      const xnn_simd_f32_t vi8 = xnn_load_tail_f16_f32(i8, c);
      const xnn_simd_f32_t vprev = xnn_load_tail_f16_f32(prev_output, c);

      const xnn_simd_f32_t vsum018 = xnn_add_f32(xnn_add_f32(vi0, vi1), vi8);
      const xnn_simd_f32_t vsum23 = xnn_add_f32(vi2, vi3);
      const xnn_simd_f32_t vsum45 = xnn_add_f32(vi4, vi5);
      const xnn_simd_f32_t vsum67 = xnn_add_f32(vi6, vi7);

      const xnn_simd_f32_t vsum2345 = xnn_add_f32(vsum23, vsum45);
      const xnn_simd_f32_t vsum01678 = xnn_add_f32(vsum018, vsum67);
      const xnn_simd_f32_t vsum012345678 = xnn_add_f32(vsum2345, vsum01678);

      xnn_simd_f32_t vacc = xnn_add_f32(vprev, vsum012345678);
      vacc = xnn_mul_f32(vacc, vscale);
      vacc = xnn_max_f32(vacc, vmin);
      vacc = xnn_min_f32(vacc, vmax);

      xnn_store_tail_f32_f16(o, vacc, c); o += c;
    }

    input = (const xnn_float16**) ((uintptr_t) input + input_increment);
    input_offset += input_pixel_stride;
    output = (xnn_float16*) ((uintptr_t) output + output_increment);
  } while (--output_pixels != 0);
}
