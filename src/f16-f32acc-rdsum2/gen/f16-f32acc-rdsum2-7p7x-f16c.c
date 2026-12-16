// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-rdsum2/avx.c.in
//   Generator: tools/xngen
//
// Copyright 2024-2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <immintrin.h>

#include "src/xnnpack/microparams.h"
#include "src/xnnpack/unaligned.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/reduce.h"
#include "src/xnnpack/math.h"


void xnn_f16_f32acc_rdsum2_ukernel_7p7x__f16c_u16(
    size_t channels,
    size_t k1,
    size_t k2,
    size_t k3,
    const void* input_ptr,
    size_t input_stride1,
    size_t input_stride2,
    size_t input_stride3,
    const void* zero_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(k1 != 0);
  assert(channels != 0);
  assert(input != NULL);
  assert(output != NULL);

  const __m256 vscale = _mm256_set1_ps(params->scalar.scale);
  float* original_output = output;
  size_t original_channels = channels;

  for (size_t k = 0; k < k3; ++k) {
    for (size_t j = 0; j < k2; ++j) {
      const xnn_float16* input_row = (const xnn_float16*)((uintptr_t)input + j * input_stride2 + k * input_stride3);
      output = original_output;
      channels = original_channels;

      assert(input_row != NULL);

      size_t input_increment = 7 * input_stride1;
      for (; channels >= 16; channels -= 16) {
        const uint16_t* i0 = (const uint16_t*) input_row;
        const uint16_t* i1 = (const uint16_t*) ((uintptr_t) input_row + 1 * input_stride1);
        const uint16_t* i2 = (const uint16_t*) ((uintptr_t) input_row + 2 * input_stride1);
        const uint16_t* i3 = (const uint16_t*) ((uintptr_t) input_row + 3 * input_stride1);
        const uint16_t* i4 = (const uint16_t*) ((uintptr_t) input_row + 4 * input_stride1);
        const uint16_t* i5 = (const uint16_t*) ((uintptr_t) input_row + 5 * input_stride1);
        const uint16_t* i6 = (const uint16_t*) ((uintptr_t) input_row + 6 * input_stride1);

        __m256 vacc0 = _mm256_setzero_ps();
        __m256 vacc1 = _mm256_setzero_ps();

        for (int r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = (const uint16_t*) zero;
          }
          __m256 vin0;
          __m256 vin1;
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[8])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[8])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[8])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[8])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[8])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[8])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[8])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          i0 = (const uint16_t*) ((uintptr_t) i0 + input_increment);
          i1 = (const uint16_t*) ((uintptr_t) i1 + input_increment);
          i2 = (const uint16_t*) ((uintptr_t) i2 + input_increment);
          i3 = (const uint16_t*) ((uintptr_t) i3 + input_increment);
          i4 = (const uint16_t*) ((uintptr_t) i4 + input_increment);
          i5 = (const uint16_t*) ((uintptr_t) i5 + input_increment);
          i6 = (const uint16_t*) ((uintptr_t) i6 + input_increment);
        }
        vacc0 = _mm256_mul_ps(vacc0, vscale);
        vacc1 = _mm256_mul_ps(vacc1, vscale);

        const float* o = output;
        __m256 vo0 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo1 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        vacc0 = _mm256_add_ps(vo0, vacc0);
        vacc1 = _mm256_add_ps(vo1, vacc1);
        _mm256_storeu_ps(output, vacc0); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc1); output = (void*) ((uintptr_t) output + 8 * sizeof(float));

        input_row = (const xnn_float16*) ((uintptr_t) input_row + 16 * sizeof(xnn_float16));
      }
      if (channels != 0) {
        input_increment = 7 * input_stride1;
        const uint16_t* i0 = (const uint16_t*) input_row;
        const uint16_t* i1 = (const uint16_t*) ((uintptr_t) input_row + 1 * input_stride1);
        const uint16_t* i2 = (const uint16_t*) ((uintptr_t) input_row + 2 * input_stride1);
        const uint16_t* i3 = (const uint16_t*) ((uintptr_t) input_row + 3 * input_stride1);
        const uint16_t* i4 = (const uint16_t*) ((uintptr_t) input_row + 4 * input_stride1);
        const uint16_t* i5 = (const uint16_t*) ((uintptr_t) input_row + 5 * input_stride1);
        const uint16_t* i6 = (const uint16_t*) ((uintptr_t) input_row + 6 * input_stride1);
        __m256 vacc[2];
        vacc[0] = _mm256_setzero_ps();
        vacc[1] = _mm256_setzero_ps();

        const size_t num_full_chunks = channels >> 3;
        const size_t num_chunks = round_up_po2(channels, 8) >> 3;
        const size_t remainder = channels & 0x7;
        for (int r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = (const uint16_t*) zero;
          }
          for (int i = 0; i < num_full_chunks; ++i) {
            __m256 vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i0[i*8]));
            __m256 vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i1[i*8]));
            __m256 vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i2[i*8]));
            __m256 vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i3[i*8]));
            __m256 vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i4[i*8]));
            __m256 vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i5[i*8]));
            __m256 vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i6[i*8]));
            vin0 = _mm256_mul_ps(vin0, vin0);
            vin1 = _mm256_mul_ps(vin1, vin1);
            vin2 = _mm256_mul_ps(vin2, vin2);
            vin3 = _mm256_mul_ps(vin3, vin3);
            vin4 = _mm256_mul_ps(vin4, vin4);
            vin5 = _mm256_mul_ps(vin5, vin5);
            vin6 = _mm256_mul_ps(vin6, vin6);
            vacc[i] = _mm256_add_ps(vin0, vacc[i]);
            vacc[i] = _mm256_add_ps(vin1, vacc[i]);
            vacc[i] = _mm256_add_ps(vin2, vacc[i]);
            vacc[i] = _mm256_add_ps(vin3, vacc[i]);
            vacc[i] = _mm256_add_ps(vin4, vacc[i]);
            vacc[i] = _mm256_add_ps(vin5, vacc[i]);
            vacc[i] = _mm256_add_ps(vin6, vacc[i]);
          }

          if (remainder) {
            __m256 vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i0[num_full_chunks*8]));
            __m256 vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i1[num_full_chunks*8]));
            __m256 vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i2[num_full_chunks*8]));
            __m256 vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i3[num_full_chunks*8]));
            __m256 vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i4[num_full_chunks*8]));
            __m256 vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i5[num_full_chunks*8]));
            __m256 vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i6[num_full_chunks*8]));
            vin0 = _mm256_mul_ps(vin0, vin0);
            vin1 = _mm256_mul_ps(vin1, vin1);
            vin2 = _mm256_mul_ps(vin2, vin2);
            vin3 = _mm256_mul_ps(vin3, vin3);
            vin4 = _mm256_mul_ps(vin4, vin4);
            vin5 = _mm256_mul_ps(vin5, vin5);
            vin6 = _mm256_mul_ps(vin6, vin6);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin0);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin1);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin2);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin3);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin4);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin5);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin6);
          }
          i0 = (const uint16_t*) ((uintptr_t) i0 + input_increment);
          i1 = (const uint16_t*) ((uintptr_t) i1 + input_increment);
          i2 = (const uint16_t*) ((uintptr_t) i2 + input_increment);
          i3 = (const uint16_t*) ((uintptr_t) i3 + input_increment);
          i4 = (const uint16_t*) ((uintptr_t) i4 + input_increment);
          i5 = (const uint16_t*) ((uintptr_t) i5 + input_increment);
          i6 = (const uint16_t*) ((uintptr_t) i6 + input_increment);
        }
        for (size_t i = 0; i < num_chunks; ++i) {
          vacc[i] = _mm256_mul_ps(vacc[i], vscale);
        }

        __m256 vo[2];
        const float* o = output;
        for (int i = 0; i < num_full_chunks; ++i) {
          vo[i] = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        }
        for (int i = 0; i < num_full_chunks; ++i) {
          vacc[i] = _mm256_add_ps(vo[i], vacc[i]);
        }
        for (int i = 0; i < num_full_chunks; ++i) {
          _mm256_storeu_ps(output, vacc[i]); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        }
        if (remainder) {
          __m256 vout = vacc[num_full_chunks];
          __m128 vout_low = _mm256_castps256_ps128(vout);
          if (channels & 4) {
            __m128 vo =  _mm_loadu_ps(output);
            vo = _mm_add_ps(vout_low, vo);
            _mm_storeu_ps(output, vo);
            vout_low  = _mm256_castps256_ps128(_mm256_permute2f128_ps(vout, vout, 1));
            output = (void*) ((uintptr_t) output + 4 * sizeof(float));
          }
          if (channels & 2) {
            __m128 vo =  _mm_castsi128_ps(_mm_loadl_epi64((__m128i*) output));
            vo = _mm_add_ps(vout_low, vo);
            _mm_storel_pi((__m64*) output, vo);
            vout_low = _mm_movehl_ps(vout_low, vout_low);
            output = (void*) ((uintptr_t) output + 2 * sizeof(float));
          }
          if (channels & 1) {
            __m128 vo = _mm_castsi128_ps(_mm_cvtsi32_si128(unaligned_load_s32(output)));
            vo = _mm_add_ps(vout_low, vo);
            _mm_store_ss(output, vo);
          }
        }
      }
    }
  }
}

void xnn_f16_f32acc_rdsum2_ukernel_7p7x__f16c_u32(
    size_t channels,
    size_t k1,
    size_t k2,
    size_t k3,
    const void* input_ptr,
    size_t input_stride1,
    size_t input_stride2,
    size_t input_stride3,
    const void* zero_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(k1 != 0);
  assert(channels != 0);
  assert(input != NULL);
  assert(output != NULL);

  const __m256 vscale = _mm256_set1_ps(params->scalar.scale);
  float* original_output = output;
  size_t original_channels = channels;

  for (size_t k = 0; k < k3; ++k) {
    for (size_t j = 0; j < k2; ++j) {
      const xnn_float16* input_row = (const xnn_float16*)((uintptr_t)input + j * input_stride2 + k * input_stride3);
      output = original_output;
      channels = original_channels;

      assert(input_row != NULL);

      size_t input_increment = 7 * input_stride1;
      for (; channels >= 32; channels -= 32) {
        const uint16_t* i0 = (const uint16_t*) input_row;
        const uint16_t* i1 = (const uint16_t*) ((uintptr_t) input_row + 1 * input_stride1);
        const uint16_t* i2 = (const uint16_t*) ((uintptr_t) input_row + 2 * input_stride1);
        const uint16_t* i3 = (const uint16_t*) ((uintptr_t) input_row + 3 * input_stride1);
        const uint16_t* i4 = (const uint16_t*) ((uintptr_t) input_row + 4 * input_stride1);
        const uint16_t* i5 = (const uint16_t*) ((uintptr_t) input_row + 5 * input_stride1);
        const uint16_t* i6 = (const uint16_t*) ((uintptr_t) input_row + 6 * input_stride1);

        __m256 vacc0 = _mm256_setzero_ps();
        __m256 vacc1 = _mm256_setzero_ps();
        __m256 vacc2 = _mm256_setzero_ps();
        __m256 vacc3 = _mm256_setzero_ps();

        for (int r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = (const uint16_t*) zero;
          }
          __m256 vin0;
          __m256 vin1;
          __m256 vin2;
          __m256 vin3;
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[24])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[24])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[24])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[24])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[24])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[24])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[24])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          i0 = (const uint16_t*) ((uintptr_t) i0 + input_increment);
          i1 = (const uint16_t*) ((uintptr_t) i1 + input_increment);
          i2 = (const uint16_t*) ((uintptr_t) i2 + input_increment);
          i3 = (const uint16_t*) ((uintptr_t) i3 + input_increment);
          i4 = (const uint16_t*) ((uintptr_t) i4 + input_increment);
          i5 = (const uint16_t*) ((uintptr_t) i5 + input_increment);
          i6 = (const uint16_t*) ((uintptr_t) i6 + input_increment);
        }
        vacc0 = _mm256_mul_ps(vacc0, vscale);
        vacc1 = _mm256_mul_ps(vacc1, vscale);
        vacc2 = _mm256_mul_ps(vacc2, vscale);
        vacc3 = _mm256_mul_ps(vacc3, vscale);

        const float* o = output;
        __m256 vo0 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo1 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo2 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo3 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        vacc0 = _mm256_add_ps(vo0, vacc0);
        vacc1 = _mm256_add_ps(vo1, vacc1);
        vacc2 = _mm256_add_ps(vo2, vacc2);
        vacc3 = _mm256_add_ps(vo3, vacc3);
        _mm256_storeu_ps(output, vacc0); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc1); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc2); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc3); output = (void*) ((uintptr_t) output + 8 * sizeof(float));

        input_row = (const xnn_float16*) ((uintptr_t) input_row + 32 * sizeof(xnn_float16));
      }
      if (channels != 0) {
        input_increment = 7 * input_stride1;
        const uint16_t* i0 = (const uint16_t*) input_row;
        const uint16_t* i1 = (const uint16_t*) ((uintptr_t) input_row + 1 * input_stride1);
        const uint16_t* i2 = (const uint16_t*) ((uintptr_t) input_row + 2 * input_stride1);
        const uint16_t* i3 = (const uint16_t*) ((uintptr_t) input_row + 3 * input_stride1);
        const uint16_t* i4 = (const uint16_t*) ((uintptr_t) input_row + 4 * input_stride1);
        const uint16_t* i5 = (const uint16_t*) ((uintptr_t) input_row + 5 * input_stride1);
        const uint16_t* i6 = (const uint16_t*) ((uintptr_t) input_row + 6 * input_stride1);
        __m256 vacc[4];
        vacc[0] = _mm256_setzero_ps();
        vacc[1] = _mm256_setzero_ps();
        vacc[2] = _mm256_setzero_ps();
        vacc[3] = _mm256_setzero_ps();

        const size_t num_full_chunks = channels >> 3;
        const size_t num_chunks = round_up_po2(channels, 8) >> 3;
        const size_t remainder = channels & 0x7;
        for (int r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = (const uint16_t*) zero;
          }
          for (int i = 0; i < num_full_chunks; ++i) {
            __m256 vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i0[i*8]));
            __m256 vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i1[i*8]));
            __m256 vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i2[i*8]));
            __m256 vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i3[i*8]));
            __m256 vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i4[i*8]));
            __m256 vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i5[i*8]));
            __m256 vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i6[i*8]));
            vin0 = _mm256_mul_ps(vin0, vin0);
            vin1 = _mm256_mul_ps(vin1, vin1);
            vin2 = _mm256_mul_ps(vin2, vin2);
            vin3 = _mm256_mul_ps(vin3, vin3);
            vin4 = _mm256_mul_ps(vin4, vin4);
            vin5 = _mm256_mul_ps(vin5, vin5);
            vin6 = _mm256_mul_ps(vin6, vin6);
            vacc[i] = _mm256_add_ps(vin0, vacc[i]);
            vacc[i] = _mm256_add_ps(vin1, vacc[i]);
            vacc[i] = _mm256_add_ps(vin2, vacc[i]);
            vacc[i] = _mm256_add_ps(vin3, vacc[i]);
            vacc[i] = _mm256_add_ps(vin4, vacc[i]);
            vacc[i] = _mm256_add_ps(vin5, vacc[i]);
            vacc[i] = _mm256_add_ps(vin6, vacc[i]);
          }

          if (remainder) {
            __m256 vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i0[num_full_chunks*8]));
            __m256 vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i1[num_full_chunks*8]));
            __m256 vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i2[num_full_chunks*8]));
            __m256 vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i3[num_full_chunks*8]));
            __m256 vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i4[num_full_chunks*8]));
            __m256 vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i5[num_full_chunks*8]));
            __m256 vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i6[num_full_chunks*8]));
            vin0 = _mm256_mul_ps(vin0, vin0);
            vin1 = _mm256_mul_ps(vin1, vin1);
            vin2 = _mm256_mul_ps(vin2, vin2);
            vin3 = _mm256_mul_ps(vin3, vin3);
            vin4 = _mm256_mul_ps(vin4, vin4);
            vin5 = _mm256_mul_ps(vin5, vin5);
            vin6 = _mm256_mul_ps(vin6, vin6);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin0);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin1);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin2);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin3);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin4);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin5);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin6);
          }
          i0 = (const uint16_t*) ((uintptr_t) i0 + input_increment);
          i1 = (const uint16_t*) ((uintptr_t) i1 + input_increment);
          i2 = (const uint16_t*) ((uintptr_t) i2 + input_increment);
          i3 = (const uint16_t*) ((uintptr_t) i3 + input_increment);
          i4 = (const uint16_t*) ((uintptr_t) i4 + input_increment);
          i5 = (const uint16_t*) ((uintptr_t) i5 + input_increment);
          i6 = (const uint16_t*) ((uintptr_t) i6 + input_increment);
        }
        for (size_t i = 0; i < num_chunks; ++i) {
          vacc[i] = _mm256_mul_ps(vacc[i], vscale);
        }

        __m256 vo[4];
        const float* o = output;
        for (int i = 0; i < num_full_chunks; ++i) {
          vo[i] = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        }
        for (int i = 0; i < num_full_chunks; ++i) {
          vacc[i] = _mm256_add_ps(vo[i], vacc[i]);
        }
        for (int i = 0; i < num_full_chunks; ++i) {
          _mm256_storeu_ps(output, vacc[i]); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        }
        if (remainder) {
          __m256 vout = vacc[num_full_chunks];
          __m128 vout_low = _mm256_castps256_ps128(vout);
          if (channels & 4) {
            __m128 vo =  _mm_loadu_ps(output);
            vo = _mm_add_ps(vout_low, vo);
            _mm_storeu_ps(output, vo);
            vout_low  = _mm256_castps256_ps128(_mm256_permute2f128_ps(vout, vout, 1));
            output = (void*) ((uintptr_t) output + 4 * sizeof(float));
          }
          if (channels & 2) {
            __m128 vo =  _mm_castsi128_ps(_mm_loadl_epi64((__m128i*) output));
            vo = _mm_add_ps(vout_low, vo);
            _mm_storel_pi((__m64*) output, vo);
            vout_low = _mm_movehl_ps(vout_low, vout_low);
            output = (void*) ((uintptr_t) output + 2 * sizeof(float));
          }
          if (channels & 1) {
            __m128 vo = _mm_castsi128_ps(_mm_cvtsi32_si128(unaligned_load_s32(output)));
            vo = _mm_add_ps(vout_low, vo);
            _mm_store_ss(output, vo);
          }
        }
      }
    }
  }
}

void xnn_f16_f32acc_rdsum2_ukernel_7p7x__f16c_u64(
    size_t channels,
    size_t k1,
    size_t k2,
    size_t k3,
    const void* input_ptr,
    size_t input_stride1,
    size_t input_stride2,
    size_t input_stride3,
    const void* zero_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(k1 != 0);
  assert(channels != 0);
  assert(input != NULL);
  assert(output != NULL);

  const __m256 vscale = _mm256_set1_ps(params->scalar.scale);
  float* original_output = output;
  size_t original_channels = channels;

  for (size_t k = 0; k < k3; ++k) {
    for (size_t j = 0; j < k2; ++j) {
      const xnn_float16* input_row = (const xnn_float16*)((uintptr_t)input + j * input_stride2 + k * input_stride3);
      output = original_output;
      channels = original_channels;

      assert(input_row != NULL);

      size_t input_increment = 7 * input_stride1;
      for (; channels >= 64; channels -= 64) {
        const uint16_t* i0 = (const uint16_t*) input_row;
        const uint16_t* i1 = (const uint16_t*) ((uintptr_t) input_row + 1 * input_stride1);
        const uint16_t* i2 = (const uint16_t*) ((uintptr_t) input_row + 2 * input_stride1);
        const uint16_t* i3 = (const uint16_t*) ((uintptr_t) input_row + 3 * input_stride1);
        const uint16_t* i4 = (const uint16_t*) ((uintptr_t) input_row + 4 * input_stride1);
        const uint16_t* i5 = (const uint16_t*) ((uintptr_t) input_row + 5 * input_stride1);
        const uint16_t* i6 = (const uint16_t*) ((uintptr_t) input_row + 6 * input_stride1);

        __m256 vacc0 = _mm256_setzero_ps();
        __m256 vacc1 = _mm256_setzero_ps();
        __m256 vacc2 = _mm256_setzero_ps();
        __m256 vacc3 = _mm256_setzero_ps();
        __m256 vacc4 = _mm256_setzero_ps();
        __m256 vacc5 = _mm256_setzero_ps();
        __m256 vacc6 = _mm256_setzero_ps();
        __m256 vacc7 = _mm256_setzero_ps();

        for (int r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = (const uint16_t*) zero;
          }
          __m256 vin0;
          __m256 vin1;
          __m256 vin2;
          __m256 vin3;
          __m256 vin4;
          __m256 vin5;
          __m256 vin6;
          __m256 vin7;
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[56])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[56])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[56])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[56])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[56])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[56])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[56])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          i0 = (const uint16_t*) ((uintptr_t) i0 + input_increment);
          i1 = (const uint16_t*) ((uintptr_t) i1 + input_increment);
          i2 = (const uint16_t*) ((uintptr_t) i2 + input_increment);
          i3 = (const uint16_t*) ((uintptr_t) i3 + input_increment);
          i4 = (const uint16_t*) ((uintptr_t) i4 + input_increment);
          i5 = (const uint16_t*) ((uintptr_t) i5 + input_increment);
          i6 = (const uint16_t*) ((uintptr_t) i6 + input_increment);
        }
        vacc0 = _mm256_mul_ps(vacc0, vscale);
        vacc1 = _mm256_mul_ps(vacc1, vscale);
        vacc2 = _mm256_mul_ps(vacc2, vscale);
        vacc3 = _mm256_mul_ps(vacc3, vscale);
        vacc4 = _mm256_mul_ps(vacc4, vscale);
        vacc5 = _mm256_mul_ps(vacc5, vscale);
        vacc6 = _mm256_mul_ps(vacc6, vscale);
        vacc7 = _mm256_mul_ps(vacc7, vscale);

        const float* o = output;
        __m256 vo0 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo1 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo2 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo3 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo4 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo5 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo6 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo7 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        vacc0 = _mm256_add_ps(vo0, vacc0);
        vacc1 = _mm256_add_ps(vo1, vacc1);
        vacc2 = _mm256_add_ps(vo2, vacc2);
        vacc3 = _mm256_add_ps(vo3, vacc3);
        vacc4 = _mm256_add_ps(vo4, vacc4);
        vacc5 = _mm256_add_ps(vo5, vacc5);
        vacc6 = _mm256_add_ps(vo6, vacc6);
        vacc7 = _mm256_add_ps(vo7, vacc7);
        _mm256_storeu_ps(output, vacc0); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc1); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc2); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc3); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc4); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc5); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc6); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc7); output = (void*) ((uintptr_t) output + 8 * sizeof(float));

        input_row = (const xnn_float16*) ((uintptr_t) input_row + 64 * sizeof(xnn_float16));
      }
      if (channels != 0) {
        input_increment = 7 * input_stride1;
        const uint16_t* i0 = (const uint16_t*) input_row;
        const uint16_t* i1 = (const uint16_t*) ((uintptr_t) input_row + 1 * input_stride1);
        const uint16_t* i2 = (const uint16_t*) ((uintptr_t) input_row + 2 * input_stride1);
        const uint16_t* i3 = (const uint16_t*) ((uintptr_t) input_row + 3 * input_stride1);
        const uint16_t* i4 = (const uint16_t*) ((uintptr_t) input_row + 4 * input_stride1);
        const uint16_t* i5 = (const uint16_t*) ((uintptr_t) input_row + 5 * input_stride1);
        const uint16_t* i6 = (const uint16_t*) ((uintptr_t) input_row + 6 * input_stride1);
        __m256 vacc[8];
        vacc[0] = _mm256_setzero_ps();
        vacc[1] = _mm256_setzero_ps();
        vacc[2] = _mm256_setzero_ps();
        vacc[3] = _mm256_setzero_ps();
        vacc[4] = _mm256_setzero_ps();
        vacc[5] = _mm256_setzero_ps();
        vacc[6] = _mm256_setzero_ps();
        vacc[7] = _mm256_setzero_ps();

        const size_t num_full_chunks = channels >> 3;
        const size_t num_chunks = round_up_po2(channels, 8) >> 3;
        const size_t remainder = channels & 0x7;
        for (int r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = (const uint16_t*) zero;
          }
          for (int i = 0; i < num_full_chunks; ++i) {
            __m256 vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i0[i*8]));
            __m256 vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i1[i*8]));
            __m256 vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i2[i*8]));
            __m256 vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i3[i*8]));
            __m256 vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i4[i*8]));
            __m256 vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i5[i*8]));
            __m256 vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i6[i*8]));
            vin0 = _mm256_mul_ps(vin0, vin0);
            vin1 = _mm256_mul_ps(vin1, vin1);
            vin2 = _mm256_mul_ps(vin2, vin2);
            vin3 = _mm256_mul_ps(vin3, vin3);
            vin4 = _mm256_mul_ps(vin4, vin4);
            vin5 = _mm256_mul_ps(vin5, vin5);
            vin6 = _mm256_mul_ps(vin6, vin6);
            vacc[i] = _mm256_add_ps(vin0, vacc[i]);
            vacc[i] = _mm256_add_ps(vin1, vacc[i]);
            vacc[i] = _mm256_add_ps(vin2, vacc[i]);
            vacc[i] = _mm256_add_ps(vin3, vacc[i]);
            vacc[i] = _mm256_add_ps(vin4, vacc[i]);
            vacc[i] = _mm256_add_ps(vin5, vacc[i]);
            vacc[i] = _mm256_add_ps(vin6, vacc[i]);
          }

          if (remainder) {
            __m256 vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i0[num_full_chunks*8]));
            __m256 vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i1[num_full_chunks*8]));
            __m256 vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i2[num_full_chunks*8]));
            __m256 vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i3[num_full_chunks*8]));
            __m256 vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i4[num_full_chunks*8]));
            __m256 vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i5[num_full_chunks*8]));
            __m256 vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i6[num_full_chunks*8]));
            vin0 = _mm256_mul_ps(vin0, vin0);
            vin1 = _mm256_mul_ps(vin1, vin1);
            vin2 = _mm256_mul_ps(vin2, vin2);
            vin3 = _mm256_mul_ps(vin3, vin3);
            vin4 = _mm256_mul_ps(vin4, vin4);
            vin5 = _mm256_mul_ps(vin5, vin5);
            vin6 = _mm256_mul_ps(vin6, vin6);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin0);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin1);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin2);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin3);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin4);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin5);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin6);
          }
          i0 = (const uint16_t*) ((uintptr_t) i0 + input_increment);
          i1 = (const uint16_t*) ((uintptr_t) i1 + input_increment);
          i2 = (const uint16_t*) ((uintptr_t) i2 + input_increment);
          i3 = (const uint16_t*) ((uintptr_t) i3 + input_increment);
          i4 = (const uint16_t*) ((uintptr_t) i4 + input_increment);
          i5 = (const uint16_t*) ((uintptr_t) i5 + input_increment);
          i6 = (const uint16_t*) ((uintptr_t) i6 + input_increment);
        }
        for (size_t i = 0; i < num_chunks; ++i) {
          vacc[i] = _mm256_mul_ps(vacc[i], vscale);
        }

        __m256 vo[8];
        const float* o = output;
        for (int i = 0; i < num_full_chunks; ++i) {
          vo[i] = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        }
        for (int i = 0; i < num_full_chunks; ++i) {
          vacc[i] = _mm256_add_ps(vo[i], vacc[i]);
        }
        for (int i = 0; i < num_full_chunks; ++i) {
          _mm256_storeu_ps(output, vacc[i]); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        }
        if (remainder) {
          __m256 vout = vacc[num_full_chunks];
          __m128 vout_low = _mm256_castps256_ps128(vout);
          if (channels & 4) {
            __m128 vo =  _mm_loadu_ps(output);
            vo = _mm_add_ps(vout_low, vo);
            _mm_storeu_ps(output, vo);
            vout_low  = _mm256_castps256_ps128(_mm256_permute2f128_ps(vout, vout, 1));
            output = (void*) ((uintptr_t) output + 4 * sizeof(float));
          }
          if (channels & 2) {
            __m128 vo =  _mm_castsi128_ps(_mm_loadl_epi64((__m128i*) output));
            vo = _mm_add_ps(vout_low, vo);
            _mm_storel_pi((__m64*) output, vo);
            vout_low = _mm_movehl_ps(vout_low, vout_low);
            output = (void*) ((uintptr_t) output + 2 * sizeof(float));
          }
          if (channels & 1) {
            __m128 vo = _mm_castsi128_ps(_mm_cvtsi32_si128(unaligned_load_s32(output)));
            vo = _mm_add_ps(vout_low, vo);
            _mm_store_ss(output, vo);
          }
        }
      }
    }
  }
}

void xnn_f16_f32acc_rdsum2_ukernel_7p7x__f16c_u128(
    size_t channels,
    size_t k1,
    size_t k2,
    size_t k3,
    const void* input_ptr,
    size_t input_stride1,
    size_t input_stride2,
    size_t input_stride3,
    const void* zero_ptr,
    void* output_ptr,
    const void* restrict params_ptr)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  float* output = (float*) output_ptr;
  const struct xnn_f16_f32acc_scale_params* params = (const struct xnn_f16_f32acc_scale_params*) params_ptr;
  assert(k1 != 0);
  assert(channels != 0);
  assert(input != NULL);
  assert(output != NULL);

  const __m256 vscale = _mm256_set1_ps(params->scalar.scale);
  float* original_output = output;
  size_t original_channels = channels;

  for (size_t k = 0; k < k3; ++k) {
    for (size_t j = 0; j < k2; ++j) {
      const xnn_float16* input_row = (const xnn_float16*)((uintptr_t)input + j * input_stride2 + k * input_stride3);
      output = original_output;
      channels = original_channels;

      assert(input_row != NULL);

      size_t input_increment = 7 * input_stride1;
      for (; channels >= 128; channels -= 128) {
        const uint16_t* i0 = (const uint16_t*) input_row;
        const uint16_t* i1 = (const uint16_t*) ((uintptr_t) input_row + 1 * input_stride1);
        const uint16_t* i2 = (const uint16_t*) ((uintptr_t) input_row + 2 * input_stride1);
        const uint16_t* i3 = (const uint16_t*) ((uintptr_t) input_row + 3 * input_stride1);
        const uint16_t* i4 = (const uint16_t*) ((uintptr_t) input_row + 4 * input_stride1);
        const uint16_t* i5 = (const uint16_t*) ((uintptr_t) input_row + 5 * input_stride1);
        const uint16_t* i6 = (const uint16_t*) ((uintptr_t) input_row + 6 * input_stride1);

        __m256 vacc0 = _mm256_setzero_ps();
        __m256 vacc1 = _mm256_setzero_ps();
        __m256 vacc2 = _mm256_setzero_ps();
        __m256 vacc3 = _mm256_setzero_ps();
        __m256 vacc4 = _mm256_setzero_ps();
        __m256 vacc5 = _mm256_setzero_ps();
        __m256 vacc6 = _mm256_setzero_ps();
        __m256 vacc7 = _mm256_setzero_ps();
        __m256 vacc8 = _mm256_setzero_ps();
        __m256 vacc9 = _mm256_setzero_ps();
        __m256 vacc10 = _mm256_setzero_ps();
        __m256 vacc11 = _mm256_setzero_ps();
        __m256 vacc12 = _mm256_setzero_ps();
        __m256 vacc13 = _mm256_setzero_ps();
        __m256 vacc14 = _mm256_setzero_ps();
        __m256 vacc15 = _mm256_setzero_ps();

        for (int r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = (const uint16_t*) zero;
          }
          __m256 vin0;
          __m256 vin1;
          __m256 vin2;
          __m256 vin3;
          __m256 vin4;
          __m256 vin5;
          __m256 vin6;
          __m256 vin7;
          __m256 vin8;
          __m256 vin9;
          __m256 vin10;
          __m256 vin11;
          __m256 vin12;
          __m256 vin13;
          __m256 vin14;
          __m256 vin15;
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[56])));
          vin8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[64])));
          vin9 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[72])));
          vin10 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[80])));
          vin11 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[88])));
          vin12 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[96])));
          vin13 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[104])));
          vin14 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[112])));
          vin15 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i0[120])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vin8 = _mm256_mul_ps(vin8, vin8);
          vin9 = _mm256_mul_ps(vin9, vin9);
          vin10 = _mm256_mul_ps(vin10, vin10);
          vin11 = _mm256_mul_ps(vin11, vin11);
          vin12 = _mm256_mul_ps(vin12, vin12);
          vin13 = _mm256_mul_ps(vin13, vin13);
          vin14 = _mm256_mul_ps(vin14, vin14);
          vin15 = _mm256_mul_ps(vin15, vin15);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vacc8 = _mm256_add_ps(vin8, vacc8);
          vacc9 = _mm256_add_ps(vin9, vacc9);
          vacc10 = _mm256_add_ps(vin10, vacc10);
          vacc11 = _mm256_add_ps(vin11, vacc11);
          vacc12 = _mm256_add_ps(vin12, vacc12);
          vacc13 = _mm256_add_ps(vin13, vacc13);
          vacc14 = _mm256_add_ps(vin14, vacc14);
          vacc15 = _mm256_add_ps(vin15, vacc15);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[56])));
          vin8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[64])));
          vin9 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[72])));
          vin10 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[80])));
          vin11 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[88])));
          vin12 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[96])));
          vin13 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[104])));
          vin14 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[112])));
          vin15 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i1[120])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vin8 = _mm256_mul_ps(vin8, vin8);
          vin9 = _mm256_mul_ps(vin9, vin9);
          vin10 = _mm256_mul_ps(vin10, vin10);
          vin11 = _mm256_mul_ps(vin11, vin11);
          vin12 = _mm256_mul_ps(vin12, vin12);
          vin13 = _mm256_mul_ps(vin13, vin13);
          vin14 = _mm256_mul_ps(vin14, vin14);
          vin15 = _mm256_mul_ps(vin15, vin15);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vacc8 = _mm256_add_ps(vin8, vacc8);
          vacc9 = _mm256_add_ps(vin9, vacc9);
          vacc10 = _mm256_add_ps(vin10, vacc10);
          vacc11 = _mm256_add_ps(vin11, vacc11);
          vacc12 = _mm256_add_ps(vin12, vacc12);
          vacc13 = _mm256_add_ps(vin13, vacc13);
          vacc14 = _mm256_add_ps(vin14, vacc14);
          vacc15 = _mm256_add_ps(vin15, vacc15);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[56])));
          vin8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[64])));
          vin9 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[72])));
          vin10 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[80])));
          vin11 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[88])));
          vin12 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[96])));
          vin13 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[104])));
          vin14 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[112])));
          vin15 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i2[120])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vin8 = _mm256_mul_ps(vin8, vin8);
          vin9 = _mm256_mul_ps(vin9, vin9);
          vin10 = _mm256_mul_ps(vin10, vin10);
          vin11 = _mm256_mul_ps(vin11, vin11);
          vin12 = _mm256_mul_ps(vin12, vin12);
          vin13 = _mm256_mul_ps(vin13, vin13);
          vin14 = _mm256_mul_ps(vin14, vin14);
          vin15 = _mm256_mul_ps(vin15, vin15);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vacc8 = _mm256_add_ps(vin8, vacc8);
          vacc9 = _mm256_add_ps(vin9, vacc9);
          vacc10 = _mm256_add_ps(vin10, vacc10);
          vacc11 = _mm256_add_ps(vin11, vacc11);
          vacc12 = _mm256_add_ps(vin12, vacc12);
          vacc13 = _mm256_add_ps(vin13, vacc13);
          vacc14 = _mm256_add_ps(vin14, vacc14);
          vacc15 = _mm256_add_ps(vin15, vacc15);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[56])));
          vin8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[64])));
          vin9 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[72])));
          vin10 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[80])));
          vin11 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[88])));
          vin12 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[96])));
          vin13 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[104])));
          vin14 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[112])));
          vin15 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i3[120])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vin8 = _mm256_mul_ps(vin8, vin8);
          vin9 = _mm256_mul_ps(vin9, vin9);
          vin10 = _mm256_mul_ps(vin10, vin10);
          vin11 = _mm256_mul_ps(vin11, vin11);
          vin12 = _mm256_mul_ps(vin12, vin12);
          vin13 = _mm256_mul_ps(vin13, vin13);
          vin14 = _mm256_mul_ps(vin14, vin14);
          vin15 = _mm256_mul_ps(vin15, vin15);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vacc8 = _mm256_add_ps(vin8, vacc8);
          vacc9 = _mm256_add_ps(vin9, vacc9);
          vacc10 = _mm256_add_ps(vin10, vacc10);
          vacc11 = _mm256_add_ps(vin11, vacc11);
          vacc12 = _mm256_add_ps(vin12, vacc12);
          vacc13 = _mm256_add_ps(vin13, vacc13);
          vacc14 = _mm256_add_ps(vin14, vacc14);
          vacc15 = _mm256_add_ps(vin15, vacc15);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[56])));
          vin8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[64])));
          vin9 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[72])));
          vin10 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[80])));
          vin11 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[88])));
          vin12 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[96])));
          vin13 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[104])));
          vin14 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[112])));
          vin15 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i4[120])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vin8 = _mm256_mul_ps(vin8, vin8);
          vin9 = _mm256_mul_ps(vin9, vin9);
          vin10 = _mm256_mul_ps(vin10, vin10);
          vin11 = _mm256_mul_ps(vin11, vin11);
          vin12 = _mm256_mul_ps(vin12, vin12);
          vin13 = _mm256_mul_ps(vin13, vin13);
          vin14 = _mm256_mul_ps(vin14, vin14);
          vin15 = _mm256_mul_ps(vin15, vin15);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vacc8 = _mm256_add_ps(vin8, vacc8);
          vacc9 = _mm256_add_ps(vin9, vacc9);
          vacc10 = _mm256_add_ps(vin10, vacc10);
          vacc11 = _mm256_add_ps(vin11, vacc11);
          vacc12 = _mm256_add_ps(vin12, vacc12);
          vacc13 = _mm256_add_ps(vin13, vacc13);
          vacc14 = _mm256_add_ps(vin14, vacc14);
          vacc15 = _mm256_add_ps(vin15, vacc15);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[56])));
          vin8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[64])));
          vin9 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[72])));
          vin10 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[80])));
          vin11 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[88])));
          vin12 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[96])));
          vin13 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[104])));
          vin14 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[112])));
          vin15 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i5[120])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vin8 = _mm256_mul_ps(vin8, vin8);
          vin9 = _mm256_mul_ps(vin9, vin9);
          vin10 = _mm256_mul_ps(vin10, vin10);
          vin11 = _mm256_mul_ps(vin11, vin11);
          vin12 = _mm256_mul_ps(vin12, vin12);
          vin13 = _mm256_mul_ps(vin13, vin13);
          vin14 = _mm256_mul_ps(vin14, vin14);
          vin15 = _mm256_mul_ps(vin15, vin15);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vacc8 = _mm256_add_ps(vin8, vacc8);
          vacc9 = _mm256_add_ps(vin9, vacc9);
          vacc10 = _mm256_add_ps(vin10, vacc10);
          vacc11 = _mm256_add_ps(vin11, vacc11);
          vacc12 = _mm256_add_ps(vin12, vacc12);
          vacc13 = _mm256_add_ps(vin13, vacc13);
          vacc14 = _mm256_add_ps(vin14, vacc14);
          vacc15 = _mm256_add_ps(vin15, vacc15);
          vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[0])));
          vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[8])));
          vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[16])));
          vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[24])));
          vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[32])));
          vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[40])));
          vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[48])));
          vin7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[56])));
          vin8 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[64])));
          vin9 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[72])));
          vin10 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[80])));
          vin11 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[88])));
          vin12 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[96])));
          vin13 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[104])));
          vin14 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[112])));
          vin15 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (&i6[120])));
          vin0 = _mm256_mul_ps(vin0, vin0);
          vin1 = _mm256_mul_ps(vin1, vin1);
          vin2 = _mm256_mul_ps(vin2, vin2);
          vin3 = _mm256_mul_ps(vin3, vin3);
          vin4 = _mm256_mul_ps(vin4, vin4);
          vin5 = _mm256_mul_ps(vin5, vin5);
          vin6 = _mm256_mul_ps(vin6, vin6);
          vin7 = _mm256_mul_ps(vin7, vin7);
          vin8 = _mm256_mul_ps(vin8, vin8);
          vin9 = _mm256_mul_ps(vin9, vin9);
          vin10 = _mm256_mul_ps(vin10, vin10);
          vin11 = _mm256_mul_ps(vin11, vin11);
          vin12 = _mm256_mul_ps(vin12, vin12);
          vin13 = _mm256_mul_ps(vin13, vin13);
          vin14 = _mm256_mul_ps(vin14, vin14);
          vin15 = _mm256_mul_ps(vin15, vin15);
          vacc0 = _mm256_add_ps(vin0, vacc0);
          vacc1 = _mm256_add_ps(vin1, vacc1);
          vacc2 = _mm256_add_ps(vin2, vacc2);
          vacc3 = _mm256_add_ps(vin3, vacc3);
          vacc4 = _mm256_add_ps(vin4, vacc4);
          vacc5 = _mm256_add_ps(vin5, vacc5);
          vacc6 = _mm256_add_ps(vin6, vacc6);
          vacc7 = _mm256_add_ps(vin7, vacc7);
          vacc8 = _mm256_add_ps(vin8, vacc8);
          vacc9 = _mm256_add_ps(vin9, vacc9);
          vacc10 = _mm256_add_ps(vin10, vacc10);
          vacc11 = _mm256_add_ps(vin11, vacc11);
          vacc12 = _mm256_add_ps(vin12, vacc12);
          vacc13 = _mm256_add_ps(vin13, vacc13);
          vacc14 = _mm256_add_ps(vin14, vacc14);
          vacc15 = _mm256_add_ps(vin15, vacc15);
          i0 = (const uint16_t*) ((uintptr_t) i0 + input_increment);
          i1 = (const uint16_t*) ((uintptr_t) i1 + input_increment);
          i2 = (const uint16_t*) ((uintptr_t) i2 + input_increment);
          i3 = (const uint16_t*) ((uintptr_t) i3 + input_increment);
          i4 = (const uint16_t*) ((uintptr_t) i4 + input_increment);
          i5 = (const uint16_t*) ((uintptr_t) i5 + input_increment);
          i6 = (const uint16_t*) ((uintptr_t) i6 + input_increment);
        }
        vacc0 = _mm256_mul_ps(vacc0, vscale);
        vacc1 = _mm256_mul_ps(vacc1, vscale);
        vacc2 = _mm256_mul_ps(vacc2, vscale);
        vacc3 = _mm256_mul_ps(vacc3, vscale);
        vacc4 = _mm256_mul_ps(vacc4, vscale);
        vacc5 = _mm256_mul_ps(vacc5, vscale);
        vacc6 = _mm256_mul_ps(vacc6, vscale);
        vacc7 = _mm256_mul_ps(vacc7, vscale);
        vacc8 = _mm256_mul_ps(vacc8, vscale);
        vacc9 = _mm256_mul_ps(vacc9, vscale);
        vacc10 = _mm256_mul_ps(vacc10, vscale);
        vacc11 = _mm256_mul_ps(vacc11, vscale);
        vacc12 = _mm256_mul_ps(vacc12, vscale);
        vacc13 = _mm256_mul_ps(vacc13, vscale);
        vacc14 = _mm256_mul_ps(vacc14, vscale);
        vacc15 = _mm256_mul_ps(vacc15, vscale);

        const float* o = output;
        __m256 vo0 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo1 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo2 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo3 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo4 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo5 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo6 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo7 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo8 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo9 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo10 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo11 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo12 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo13 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo14 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        __m256 vo15 = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        vacc0 = _mm256_add_ps(vo0, vacc0);
        vacc1 = _mm256_add_ps(vo1, vacc1);
        vacc2 = _mm256_add_ps(vo2, vacc2);
        vacc3 = _mm256_add_ps(vo3, vacc3);
        vacc4 = _mm256_add_ps(vo4, vacc4);
        vacc5 = _mm256_add_ps(vo5, vacc5);
        vacc6 = _mm256_add_ps(vo6, vacc6);
        vacc7 = _mm256_add_ps(vo7, vacc7);
        vacc8 = _mm256_add_ps(vo8, vacc8);
        vacc9 = _mm256_add_ps(vo9, vacc9);
        vacc10 = _mm256_add_ps(vo10, vacc10);
        vacc11 = _mm256_add_ps(vo11, vacc11);
        vacc12 = _mm256_add_ps(vo12, vacc12);
        vacc13 = _mm256_add_ps(vo13, vacc13);
        vacc14 = _mm256_add_ps(vo14, vacc14);
        vacc15 = _mm256_add_ps(vo15, vacc15);
        _mm256_storeu_ps(output, vacc0); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc1); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc2); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc3); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc4); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc5); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc6); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc7); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc8); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc9); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc10); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc11); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc12); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc13); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc14); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        _mm256_storeu_ps(output, vacc15); output = (void*) ((uintptr_t) output + 8 * sizeof(float));

        input_row = (const xnn_float16*) ((uintptr_t) input_row + 128 * sizeof(xnn_float16));
      }
      if (channels != 0) {
        input_increment = 7 * input_stride1;
        const uint16_t* i0 = (const uint16_t*) input_row;
        const uint16_t* i1 = (const uint16_t*) ((uintptr_t) input_row + 1 * input_stride1);
        const uint16_t* i2 = (const uint16_t*) ((uintptr_t) input_row + 2 * input_stride1);
        const uint16_t* i3 = (const uint16_t*) ((uintptr_t) input_row + 3 * input_stride1);
        const uint16_t* i4 = (const uint16_t*) ((uintptr_t) input_row + 4 * input_stride1);
        const uint16_t* i5 = (const uint16_t*) ((uintptr_t) input_row + 5 * input_stride1);
        const uint16_t* i6 = (const uint16_t*) ((uintptr_t) input_row + 6 * input_stride1);
        __m256 vacc[16];
        vacc[0] = _mm256_setzero_ps();
        vacc[1] = _mm256_setzero_ps();
        vacc[2] = _mm256_setzero_ps();
        vacc[3] = _mm256_setzero_ps();
        vacc[4] = _mm256_setzero_ps();
        vacc[5] = _mm256_setzero_ps();
        vacc[6] = _mm256_setzero_ps();
        vacc[7] = _mm256_setzero_ps();
        vacc[8] = _mm256_setzero_ps();
        vacc[9] = _mm256_setzero_ps();
        vacc[10] = _mm256_setzero_ps();
        vacc[11] = _mm256_setzero_ps();
        vacc[12] = _mm256_setzero_ps();
        vacc[13] = _mm256_setzero_ps();
        vacc[14] = _mm256_setzero_ps();
        vacc[15] = _mm256_setzero_ps();

        const size_t num_full_chunks = channels >> 3;
        const size_t num_chunks = round_up_po2(channels, 8) >> 3;
        const size_t remainder = channels & 0x7;
        for (int r = k1; r > 0; r -= 7) {
          if XNN_UNPREDICTABLE(r < 2) {
            i1 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 2) {
            i2 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 4) {
            i3 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 4) {
            i4 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r < 6) {
            i5 = (const uint16_t*) zero;
          }
          if XNN_UNPREDICTABLE(r <= 6) {
            i6 = (const uint16_t*) zero;
          }
          for (int i = 0; i < num_full_chunks; ++i) {
            __m256 vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i0[i*8]));
            __m256 vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i1[i*8]));
            __m256 vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i2[i*8]));
            __m256 vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i3[i*8]));
            __m256 vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i4[i*8]));
            __m256 vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i5[i*8]));
            __m256 vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) &i6[i*8]));
            vin0 = _mm256_mul_ps(vin0, vin0);
            vin1 = _mm256_mul_ps(vin1, vin1);
            vin2 = _mm256_mul_ps(vin2, vin2);
            vin3 = _mm256_mul_ps(vin3, vin3);
            vin4 = _mm256_mul_ps(vin4, vin4);
            vin5 = _mm256_mul_ps(vin5, vin5);
            vin6 = _mm256_mul_ps(vin6, vin6);
            vacc[i] = _mm256_add_ps(vin0, vacc[i]);
            vacc[i] = _mm256_add_ps(vin1, vacc[i]);
            vacc[i] = _mm256_add_ps(vin2, vacc[i]);
            vacc[i] = _mm256_add_ps(vin3, vacc[i]);
            vacc[i] = _mm256_add_ps(vin4, vacc[i]);
            vacc[i] = _mm256_add_ps(vin5, vacc[i]);
            vacc[i] = _mm256_add_ps(vin6, vacc[i]);
          }

          if (remainder) {
            __m256 vin0 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i0[num_full_chunks*8]));
            __m256 vin1 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i1[num_full_chunks*8]));
            __m256 vin2 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i2[num_full_chunks*8]));
            __m256 vin3 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i3[num_full_chunks*8]));
            __m256 vin4 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i4[num_full_chunks*8]));
            __m256 vin5 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i5[num_full_chunks*8]));
            __m256 vin6 = _mm256_cvtph_ps(_mm_loadu_si128((const  __m128i*) &i6[num_full_chunks*8]));
            vin0 = _mm256_mul_ps(vin0, vin0);
            vin1 = _mm256_mul_ps(vin1, vin1);
            vin2 = _mm256_mul_ps(vin2, vin2);
            vin3 = _mm256_mul_ps(vin3, vin3);
            vin4 = _mm256_mul_ps(vin4, vin4);
            vin5 = _mm256_mul_ps(vin5, vin5);
            vin6 = _mm256_mul_ps(vin6, vin6);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin0);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin1);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin2);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin3);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin4);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin5);
            vacc[num_full_chunks] = _mm256_add_ps(vacc[num_full_chunks],  vin6);
          }
          i0 = (const uint16_t*) ((uintptr_t) i0 + input_increment);
          i1 = (const uint16_t*) ((uintptr_t) i1 + input_increment);
          i2 = (const uint16_t*) ((uintptr_t) i2 + input_increment);
          i3 = (const uint16_t*) ((uintptr_t) i3 + input_increment);
          i4 = (const uint16_t*) ((uintptr_t) i4 + input_increment);
          i5 = (const uint16_t*) ((uintptr_t) i5 + input_increment);
          i6 = (const uint16_t*) ((uintptr_t) i6 + input_increment);
        }
        for (size_t i = 0; i < num_chunks; ++i) {
          vacc[i] = _mm256_mul_ps(vacc[i], vscale);
        }

        __m256 vo[16];
        const float* o = output;
        for (int i = 0; i < num_full_chunks; ++i) {
          vo[i] = _mm256_loadu_ps(o); o = (const void*) ((uintptr_t) o + 8 * sizeof(float));
        }
        for (int i = 0; i < num_full_chunks; ++i) {
          vacc[i] = _mm256_add_ps(vo[i], vacc[i]);
        }
        for (int i = 0; i < num_full_chunks; ++i) {
          _mm256_storeu_ps(output, vacc[i]); output = (void*) ((uintptr_t) output + 8 * sizeof(float));
        }
        if (remainder) {
          __m256 vout = vacc[num_full_chunks];
          __m128 vout_low = _mm256_castps256_ps128(vout);
          if (channels & 4) {
            __m128 vo =  _mm_loadu_ps(output);
            vo = _mm_add_ps(vout_low, vo);
            _mm_storeu_ps(output, vo);
            vout_low  = _mm256_castps256_ps128(_mm256_permute2f128_ps(vout, vout, 1));
            output = (void*) ((uintptr_t) output + 4 * sizeof(float));
          }
          if (channels & 2) {
            __m128 vo =  _mm_castsi128_ps(_mm_loadl_epi64((__m128i*) output));
            vo = _mm_add_ps(vout_low, vo);
            _mm_storel_pi((__m64*) output, vo);
            vout_low = _mm_movehl_ps(vout_low, vout_low);
            output = (void*) ((uintptr_t) output + 2 * sizeof(float));
          }
          if (channels & 1) {
            __m128 vo = _mm_castsi128_ps(_mm_cvtsi32_si128(unaligned_load_s32(output)));
            vo = _mm_add_ps(vout_low, vo);
            _mm_store_ss(output, vo);
          }
        }
      }
    }
  }
}
