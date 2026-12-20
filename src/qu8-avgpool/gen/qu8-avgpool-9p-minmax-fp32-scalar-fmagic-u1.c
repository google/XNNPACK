// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-avgpool/scalar.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/avgpool.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"


void xnn_qu8_avgpool_minmax_fp32_ukernel_9p__scalar_fmagic_u1(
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
  const uint8_t** input = (const uint8_t**) input_ptr;
  const uint8_t* zero = (const uint8_t*) zero_ptr;
  const float* multiplier = (const float*) multiplier_ptr;
  uint8_t* output = (uint8_t*) output_ptr;
  const struct xnn_qu8_avgpool_minmax_params* params = (const struct xnn_qu8_avgpool_minmax_params*) params_ptr;
  assert(output_pixels != 0);
  assert(kernel_elements != 0);
  assert(channels != 0);

  const int32_t vinit_bias = params->scalar.init_bias;
  float vscale = params->scalar.scale;
  const float voutput_min_less_zero_point =
      (float) ((int32_t) params->scalar.output_min - (int32_t) params->scalar.output_zero_point);
  const float voutput_max_less_zero_point =
      (float) ((int32_t) params->scalar.output_max - (int32_t) params->scalar.output_zero_point);
  const float vmagic_bias = 12582912.0f;
  const int32_t vmagic_bias_less_output_zero_point =
      INT32_C(0x4B400000) - (int32_t) params->scalar.output_zero_point;

  do {
    if (multiplier != NULL) {
      vscale = *multiplier++;
    }

    uint8_t* o = output;
    size_t c_offset = 0;
    size_t c = channels;
    do {
      const uint8_t** i = input;
      size_t k = kernel_elements;
      int32_t vacc = 0;
      do {
        vacc += vinit_bias;
        const uint8_t* i0 = 0 < k ? *i++ : zero;
        assert(i0 != NULL);
        if XNN_UNPREDICTABLE(i0 != zero) {
          i0 = (const uint8_t*) ((uintptr_t) i0 + input_offset);
        }
        vacc += (int32_t) i0[c_offset];
        const uint8_t* i1 = 1 < k ? *i++ : zero;
        assert(i1 != NULL);
        if XNN_UNPREDICTABLE(i1 != zero) {
          i1 = (const uint8_t*) ((uintptr_t) i1 + input_offset);
        }
        vacc += (int32_t) i1[c_offset];
        const uint8_t* i2 = 2 < k ? *i++ : zero;
        assert(i2 != NULL);
        if XNN_UNPREDICTABLE(i2 != zero) {
          i2 = (const uint8_t*) ((uintptr_t) i2 + input_offset);
        }
        vacc += (int32_t) i2[c_offset];
        const uint8_t* i3 = 3 < k ? *i++ : zero;
        assert(i3 != NULL);
        if XNN_UNPREDICTABLE(i3 != zero) {
          i3 = (const uint8_t*) ((uintptr_t) i3 + input_offset);
        }
        vacc += (int32_t) i3[c_offset];
        const uint8_t* i4 = 4 < k ? *i++ : zero;
        assert(i4 != NULL);
        if XNN_UNPREDICTABLE(i4 != zero) {
          i4 = (const uint8_t*) ((uintptr_t) i4 + input_offset);
        }
        vacc += (int32_t) i4[c_offset];
        const uint8_t* i5 = 5 < k ? *i++ : zero;
        assert(i5 != NULL);
        if XNN_UNPREDICTABLE(i5 != zero) {
          i5 = (const uint8_t*) ((uintptr_t) i5 + input_offset);
        }
        vacc += (int32_t) i5[c_offset];
        const uint8_t* i6 = 6 < k ? *i++ : zero;
        assert(i6 != NULL);
        if XNN_UNPREDICTABLE(i6 != zero) {
          i6 = (const uint8_t*) ((uintptr_t) i6 + input_offset);
        }
        vacc += (int32_t) i6[c_offset];
        const uint8_t* i7 = 7 < k ? *i++ : zero;
        assert(i7 != NULL);
        if XNN_UNPREDICTABLE(i7 != zero) {
          i7 = (const uint8_t*) ((uintptr_t) i7 + input_offset);
        }
        vacc += (int32_t) i7[c_offset];
        const uint8_t* i8 = 8 < k ? *i++ : zero;
        assert(i8 != NULL);
        if XNN_UNPREDICTABLE(i8 != zero) {
          i8 = (const uint8_t*) ((uintptr_t) i8 + input_offset);
        }
        vacc += (int32_t) i8[c_offset];
        k = doz(k, 9);
      } while (k != 0);

      float vfpacc = (float) vacc * vscale;
      vfpacc = math_max_f32(vfpacc, voutput_min_less_zero_point);
      vfpacc = math_min_f32(vfpacc, voutput_max_less_zero_point);
      vfpacc += vmagic_bias;
      int32_t vout = (int32_t) float_as_uint32(vfpacc) - vmagic_bias_less_output_zero_point;
      *o++ = (uint8_t) vout;
      c_offset += 1;
    } while (--c != 0);

    input = (const uint8_t**) ((uintptr_t) input + input_increment);
    input_offset += input_pixel_stride;
    output = (uint8_t*) ((uintptr_t) output + output_increment);
  } while (--output_pixels != 0);
}
