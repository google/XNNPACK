// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qs8-gemm/c4-avx512amx.c.in
//   Generator: tools/xngen
//
// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__has_feature)
  #if __has_feature(memory_sanitizer)
    #include <sanitizer/msan_interface.h>
  #endif
#endif

#include <immintrin.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/prefetch.h"


void xnn_qd8_f32_qc4w_gemm_minmax_ukernel_16x32c4__avx512amx_prfm(
    size_t mr,
    size_t nc,
    size_t kc,
    const void* restrict a_ptr,
    size_t a_stride,
    const void* restrict w,
    void* restrict c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    const void* restrict params_ptr,
    const struct xnn_qd8_quantization_params* restrict quantization_params)
{
  assert(mr != 0);
  assert(mr <= 16);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(int8_t) == 0);
  assert(a_ptr != NULL);
  assert(w != NULL);
  assert(c_ptr != NULL);

// AMX is only available for __x86_64__
#if XNN_ARCH_X86_64
  const int8_t* a = (const int8_t*) a_ptr;
  float* c = (float*) c_ptr;
  const struct xnn_f32_qc4w_minmax_params* params = (const struct xnn_f32_qc4w_minmax_params*) params_ptr;

  // Define tile config data structure
  struct __tile_config {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[8];
    uint16_t reserved_1[8];
    uint8_t rows[8];
    uint8_t reserved_2[8];
  };

  XNN_ALIGN(64) struct __tile_config tile_data = {0};
  XNN_ALIGN(64) int32_t res[2][16 * 16];
  XNN_ALIGN(64) int8_t weight_buffer[2][16 * 64];

  const size_t kremainder = (kc & 63) ? (kc & 63) : 64;
  const size_t kremainder_colsb = round_up_po2(kremainder, 4 * sizeof(int8_t));
  const __mmask64 kremainder_mask = _cvtu64_mask64((UINT64_C(1) << (kc & 63)) - 1);

  tile_data.palette_id = 1;
  tile_data.rows[0] = mr;              // tmm0 = res[0]
  tile_data.rows[1] = mr;              // tmm1 = res[1]
  tile_data.rows[2] = mr;              // tmm2 = res[2]
  tile_data.rows[3] = mr;              // tmm3 = res[3]
  tile_data.rows[4] = mr;              // tmm4 = input
  tile_data.rows[5] = 16;                    // tmm5 = weights
  tile_data.rows[6] = mr;              // tmm6 = input remainder
  tile_data.rows[7] = kremainder_colsb >> 2; // tmm7 = weights remainder
  tile_data.colsb[0] = 64;                   // tmm0 = res[0]
  tile_data.colsb[1] = 64;                   // tmm1 = res[1]
  tile_data.colsb[2] = 64;                   // tmm2 = res[2]
  tile_data.colsb[3] = 64;                   // tmm3 = res[3]
  tile_data.colsb[4] = 64;                   // tmm4 = input
  tile_data.colsb[5] = 64;                   // tmm5 = weights
  tile_data.colsb[6] = kremainder_colsb;     // tmm6 = input remainder
  tile_data.colsb[7] = 64;                   // tmm7 = weights remainder
  _tile_loadconfig(&tile_data);

  const __m512 voutput_min = _mm512_set1_ps(params->scalar.min);
  const __m512 voutput_max = _mm512_set1_ps(params->scalar.max);
  const __m512i vmask = _mm512_set1_epi8(0xF0);
  const __m512i vshl4 = _mm512_set1_epi64(0x01020408);
  XNN_FORCE_REALIZATION(vmask);
  XNN_FORCE_REALIZATION(vshl4);

  do {
    const __m512i vksum0 = _mm512_load_epi32((const int32_t*) w + 0);
    const __m512i vksum1 = _mm512_load_epi32((const int32_t*) w + 16);
    w = (const int32_t*) w + 32;

    // Zero tile accumulator
    _tile_zero(0);
    _tile_zero(1);

    size_t k = kc;
    while (k >= 64 * sizeof(int8_t)) {
      const __m512i vb0x0 = _mm512_load_epi32((const int8_t*) w + 0);
      const __m512i vb1x0 = _mm512_load_epi32((const int8_t*) w + 128);
      const __m512i vb2x0 = _mm512_load_epi32((const int8_t*) w + 256);
      const __m512i vb3x0 = _mm512_load_epi32((const int8_t*) w + 384);
      const __m512i vb4x0 = _mm512_load_epi32((const int8_t*) w + 512);
      const __m512i vb5x0 = _mm512_load_epi32((const int8_t*) w + 640);
      const __m512i vb6x0 = _mm512_load_epi32((const int8_t*) w + 768);
      const __m512i vb7x0 = _mm512_load_epi32((const int8_t*) w + 896);
      const __m512i vl0x0 = _mm512_gf2p8affine_epi64_epi8(vb0x0, vshl4, 0);
      const __m512i vh0x0 = _mm512_and_si512(vb0x0, vmask);
      const __m512i vl1x0 = _mm512_gf2p8affine_epi64_epi8(vb1x0, vshl4, 0);
      const __m512i vh1x0 = _mm512_and_si512(vb1x0, vmask);
      const __m512i vl2x0 = _mm512_gf2p8affine_epi64_epi8(vb2x0, vshl4, 0);
      const __m512i vh2x0 = _mm512_and_si512(vb2x0, vmask);
      const __m512i vl3x0 = _mm512_gf2p8affine_epi64_epi8(vb3x0, vshl4, 0);
      const __m512i vh3x0 = _mm512_and_si512(vb3x0, vmask);
      const __m512i vl4x0 = _mm512_gf2p8affine_epi64_epi8(vb4x0, vshl4, 0);
      const __m512i vh4x0 = _mm512_and_si512(vb4x0, vmask);
      const __m512i vl5x0 = _mm512_gf2p8affine_epi64_epi8(vb5x0, vshl4, 0);
      const __m512i vh5x0 = _mm512_and_si512(vb5x0, vmask);
      const __m512i vl6x0 = _mm512_gf2p8affine_epi64_epi8(vb6x0, vshl4, 0);
      const __m512i vh6x0 = _mm512_and_si512(vb6x0, vmask);
      const __m512i vl7x0 = _mm512_gf2p8affine_epi64_epi8(vb7x0, vshl4, 0);
      const __m512i vh7x0 = _mm512_and_si512(vb7x0, vmask);
      _mm512_store_epi32(weight_buffer[0] + 0, vl0x0);
      _mm512_store_epi32(weight_buffer[0] + 64, vh0x0);
      _mm512_store_epi32(weight_buffer[0] + 128, vl1x0);
      _mm512_store_epi32(weight_buffer[0] + 192, vh1x0);
      _mm512_store_epi32(weight_buffer[0] + 256, vl2x0);
      _mm512_store_epi32(weight_buffer[0] + 320, vh2x0);
      _mm512_store_epi32(weight_buffer[0] + 384, vl3x0);
      _mm512_store_epi32(weight_buffer[0] + 448, vh3x0);
      _mm512_store_epi32(weight_buffer[0] + 512, vl4x0);
      _mm512_store_epi32(weight_buffer[0] + 576, vh4x0);
      _mm512_store_epi32(weight_buffer[0] + 640, vl5x0);
      _mm512_store_epi32(weight_buffer[0] + 704, vh5x0);
      _mm512_store_epi32(weight_buffer[0] + 768, vl6x0);
      _mm512_store_epi32(weight_buffer[0] + 832, vh6x0);
      _mm512_store_epi32(weight_buffer[0] + 896, vl7x0);
      _mm512_store_epi32(weight_buffer[0] + 960, vh7x0);
      _tile_loadd(4, a, a_stride);
      a += 64;
      _tile_loadd(5, weight_buffer[0], 64);
      _tile_dpbssd(0, 4, 5);
      if XNN_LIKELY(nc > 16) {
        const __m512i vb0x1 = _mm512_load_epi32((const int8_t*) w + 64);
        const __m512i vb1x1 = _mm512_load_epi32((const int8_t*) w + 192);
        const __m512i vb2x1 = _mm512_load_epi32((const int8_t*) w + 320);
        const __m512i vb3x1 = _mm512_load_epi32((const int8_t*) w + 448);
        const __m512i vb4x1 = _mm512_load_epi32((const int8_t*) w + 576);
        const __m512i vb5x1 = _mm512_load_epi32((const int8_t*) w + 704);
        const __m512i vb6x1 = _mm512_load_epi32((const int8_t*) w + 832);
        const __m512i vb7x1 = _mm512_load_epi32((const int8_t*) w + 960);
        const __m512i vl0x1 = _mm512_gf2p8affine_epi64_epi8(vb0x1, vshl4, 0);
        const __m512i vh0x1 = _mm512_and_si512(vb0x1, vmask);
        const __m512i vl1x1 = _mm512_gf2p8affine_epi64_epi8(vb1x1, vshl4, 0);
        const __m512i vh1x1 = _mm512_and_si512(vb1x1, vmask);
        const __m512i vl2x1 = _mm512_gf2p8affine_epi64_epi8(vb2x1, vshl4, 0);
        const __m512i vh2x1 = _mm512_and_si512(vb2x1, vmask);
        const __m512i vl3x1 = _mm512_gf2p8affine_epi64_epi8(vb3x1, vshl4, 0);
        const __m512i vh3x1 = _mm512_and_si512(vb3x1, vmask);
        const __m512i vl4x1 = _mm512_gf2p8affine_epi64_epi8(vb4x1, vshl4, 0);
        const __m512i vh4x1 = _mm512_and_si512(vb4x1, vmask);
        const __m512i vl5x1 = _mm512_gf2p8affine_epi64_epi8(vb5x1, vshl4, 0);
        const __m512i vh5x1 = _mm512_and_si512(vb5x1, vmask);
        const __m512i vl6x1 = _mm512_gf2p8affine_epi64_epi8(vb6x1, vshl4, 0);
        const __m512i vh6x1 = _mm512_and_si512(vb6x1, vmask);
        const __m512i vl7x1 = _mm512_gf2p8affine_epi64_epi8(vb7x1, vshl4, 0);
        const __m512i vh7x1 = _mm512_and_si512(vb7x1, vmask);
        _mm512_store_epi32(weight_buffer[1] + 0, vl0x1);
        _mm512_store_epi32(weight_buffer[1] + 64, vh0x1);
        _mm512_store_epi32(weight_buffer[1] + 128, vl1x1);
        _mm512_store_epi32(weight_buffer[1] + 192, vh1x1);
        _mm512_store_epi32(weight_buffer[1] + 256, vl2x1);
        _mm512_store_epi32(weight_buffer[1] + 320, vh2x1);
        _mm512_store_epi32(weight_buffer[1] + 384, vl3x1);
        _mm512_store_epi32(weight_buffer[1] + 448, vh3x1);
        _mm512_store_epi32(weight_buffer[1] + 512, vl4x1);
        _mm512_store_epi32(weight_buffer[1] + 576, vh4x1);
        _mm512_store_epi32(weight_buffer[1] + 640, vl5x1);
        _mm512_store_epi32(weight_buffer[1] + 704, vh5x1);
        _mm512_store_epi32(weight_buffer[1] + 768, vl6x1);
        _mm512_store_epi32(weight_buffer[1] + 832, vh6x1);
        _mm512_store_epi32(weight_buffer[1] + 896, vl7x1);
        _mm512_store_epi32(weight_buffer[1] + 960, vh7x1);
        _tile_loadd(5, weight_buffer[1], 64);
        _tile_dpbssd(1, 4, 5);
      }
      xnn_prefetch_to_l1((const int8_t*) w + 4096);
      xnn_prefetch_to_l1((const int8_t*) w + 4160);
      xnn_prefetch_to_l1((const int8_t*) w + 4224);
      xnn_prefetch_to_l1((const int8_t*) w + 4288);
      xnn_prefetch_to_l1((const int8_t*) w + 4352);
      xnn_prefetch_to_l1((const int8_t*) w + 4416);
      xnn_prefetch_to_l1((const int8_t*) w + 4480);
      xnn_prefetch_to_l1((const int8_t*) w + 4544);
      xnn_prefetch_to_l1((const int8_t*) w + 4608);
      xnn_prefetch_to_l1((const int8_t*) w + 4672);
      xnn_prefetch_to_l1((const int8_t*) w + 4736);
      xnn_prefetch_to_l1((const int8_t*) w + 4800);
      xnn_prefetch_to_l1((const int8_t*) w + 4864);
      xnn_prefetch_to_l1((const int8_t*) w + 4928);
      xnn_prefetch_to_l1((const int8_t*) w + 4992);
      xnn_prefetch_to_l1((const int8_t*) w + 5056);
      xnn_prefetch_to_l1((const int8_t*) w + 5120);
      xnn_prefetch_to_l1((const int8_t*) w + 5184);
      xnn_prefetch_to_l1((const int8_t*) w + 5248);
      xnn_prefetch_to_l1((const int8_t*) w + 5312);
      xnn_prefetch_to_l1((const int8_t*) w + 5376);
      xnn_prefetch_to_l1((const int8_t*) w + 5440);
      xnn_prefetch_to_l1((const int8_t*) w + 5504);
      xnn_prefetch_to_l1((const int8_t*) w + 5568);
      xnn_prefetch_to_l1((const int8_t*) w + 5632);
      xnn_prefetch_to_l1((const int8_t*) w + 5696);
      xnn_prefetch_to_l1((const int8_t*) w + 5760);
      xnn_prefetch_to_l1((const int8_t*) w + 5824);
      xnn_prefetch_to_l1((const int8_t*) w + 5888);
      xnn_prefetch_to_l1((const int8_t*) w + 5952);
      xnn_prefetch_to_l1((const int8_t*) w + 6016);
      xnn_prefetch_to_l1((const int8_t*) w + 6080);
      xnn_prefetch_to_l1((const int8_t*) w + 6144);
      xnn_prefetch_to_l1((const int8_t*) w + 6208);
      xnn_prefetch_to_l1((const int8_t*) w + 6272);
      xnn_prefetch_to_l1((const int8_t*) w + 6336);
      xnn_prefetch_to_l1((const int8_t*) w + 6400);
      xnn_prefetch_to_l1((const int8_t*) w + 6464);
      xnn_prefetch_to_l1((const int8_t*) w + 6528);
      xnn_prefetch_to_l1((const int8_t*) w + 6592);
      xnn_prefetch_to_l1((const int8_t*) w + 6656);
      xnn_prefetch_to_l1((const int8_t*) w + 6720);
      xnn_prefetch_to_l1((const int8_t*) w + 6784);
      xnn_prefetch_to_l1((const int8_t*) w + 6848);
      xnn_prefetch_to_l1((const int8_t*) w + 6912);
      xnn_prefetch_to_l1((const int8_t*) w + 6976);
      xnn_prefetch_to_l1((const int8_t*) w + 7040);
      xnn_prefetch_to_l1((const int8_t*) w + 7104);

      w = (const int8_t*) w + 1024;
      k -= 64 * sizeof(int8_t);
    }

    if XNN_UNLIKELY(k != 0) {
      const int8_t* a0 = a;
      for (size_t m = 0; m < mr; ++m) {
        const __m512i vin = _mm512_maskz_loadu_epi8(kremainder_mask, a0);
        a0 = (const int8_t*) ((uintptr_t) a0 + a_stride);
        _mm512_store_epi32(&res[0][m * 16], vin);
      }
      _tile_loadd(6, &res[0][0], 64);
      a += kremainder;
      for (size_t k = 0; k < ((kremainder_colsb + 7) >> 3); ++k) {
        const __m512i vb0 = _mm512_load_epi32((const int8_t*) w + 0 + 128 * k);
        const __m512i vl0 = _mm512_gf2p8affine_epi64_epi8(vb0, vshl4, 0);
        const __m512i vh0 = _mm512_and_si512(vb0, vmask);
        _mm512_store_epi32(weight_buffer[0] + 128 * k + 0, vl0);
        _mm512_store_epi32(weight_buffer[0] + 128 * k + 64, vh0);
      }
      _tile_loadd(7, weight_buffer[0], 64);
      _tile_dpbssd(0, 6, 7);
      if XNN_LIKELY(nc > 16) {
        for (size_t k = 0; k < ((kremainder_colsb + 7) >> 3); ++k) {
          const __m512i vb1 = _mm512_load_epi32((const int8_t*) w + 64 + 128 * k);
          const __m512i vl1 = _mm512_gf2p8affine_epi64_epi8(vb1, vshl4, 0);
          const __m512i vh1 = _mm512_and_si512(vb1, vmask);
          _mm512_store_epi32(weight_buffer[0] + 128 * k + 0, vl1);
          _mm512_store_epi32(weight_buffer[0] + 128 * k + 64, vh1);
        }
        _tile_loadd(7, weight_buffer[0], 64);
        _tile_dpbssd(1, 6, 7);
      }

      w = (const int8_t*) w + ((kremainder_colsb + 7) >> 3) * 128;
      k -= kremainder * sizeof(int8_t);
    }

    _tile_stored(0, &res[0][0], 64);
    if XNN_LIKELY(nc > 16) {
      _tile_stored(1, &res[1][0], 64);
    }

    // MSan does not instrument AMX _tile_stored; unpoison materialized tile buffer.
    #if defined(__has_feature)
      #if __has_feature(memory_sanitizer)
        __msan_unpoison(res, sizeof(res));
      #endif
    #endif

    // Quantize 1 row at a time across all tiles.
    const __m512 vfilter_output_scale0 = _mm512_load_ps((const float*) w + 0);
    const __m512 vfilter_output_scale1 = _mm512_load_ps((const float*) w + 16);
    w = (const int32_t*) w + 32;
    const __m512 vbias0 = _mm512_load_ps((const float*) w + 0);
    const __m512 vbias1 = _mm512_load_ps((const float*) w + 16);
    w = (const int32_t*) w + 32;

    float* c0 = c;
    for (size_t m = 0; m < mr; ++m)
    {
      const __m512i vzero_point = _mm512_set1_epi32((int) quantization_params[m].zero_point);
      const __m512 vinv_scale = _mm512_set1_ps(quantization_params[m].inv_scale);
      if XNN_LIKELY(nc >= 32) {
        __m512i vacc0 = _mm512_mullo_epi32(vksum0, vzero_point);
        __m512i vacc1 = _mm512_mullo_epi32(vksum1, vzero_point);
        // Add tile to bias
        vacc0 = _mm512_add_epi32(vacc0, _mm512_load_epi32(&res[0][0] + m * 16));
        vacc1 = _mm512_add_epi32(vacc1, _mm512_load_epi32(&res[1][0] + m * 16));

        vacc0 = _mm512_srai_epi32(vacc0, 4);
        vacc1 = _mm512_srai_epi32(vacc1, 4);
        __m512 vscaled0 = _mm512_cvtepi32_ps(vacc0);
        __m512 vscaled1 = _mm512_cvtepi32_ps(vacc1);

        vscaled0 = _mm512_mul_ps(vscaled0, vinv_scale);
        vscaled1 = _mm512_mul_ps(vscaled1, vinv_scale);
        vscaled0 = _mm512_fmadd_ps(vscaled0, vfilter_output_scale0, vbias0);
        vscaled1 = _mm512_fmadd_ps(vscaled1, vfilter_output_scale1, vbias1);
        vscaled0 = _mm512_max_ps(vscaled0, voutput_min);
        vscaled1 = _mm512_max_ps(vscaled1, voutput_min);
        vscaled0 = _mm512_min_ps(vscaled0, voutput_max);
        vscaled1 = _mm512_min_ps(vscaled1, voutput_max);

        _mm512_storeu_ps(c0 + 0, vscaled0);
        _mm512_storeu_ps(c0 + 16, vscaled1);
      } else {
        __m512i vacc0 = _mm512_mullo_epi32(vksum0, vzero_point);
        vacc0 = _mm512_add_epi32(vacc0, _mm512_load_epi32(&res[0][0] + m * 16));
        vacc0 = _mm512_srai_epi32(vacc0, 4);
        __m512 vscaled0 = _mm512_cvtepi32_ps(vacc0);
        vscaled0 = _mm512_mul_ps(vscaled0, vinv_scale);
        vscaled0 = _mm512_fmadd_ps(vscaled0, vfilter_output_scale0, vbias0);
        vscaled0 = _mm512_max_ps(vscaled0, voutput_min);
        vscaled0 = _mm512_min_ps(vscaled0, voutput_max);
        const __mmask16 vmask0 = _cvtu32_mask16((uint32_t) ((((UINT64_C(1) << nc) - 1) >> 0) & 0xFFFF));
        _mm512_mask_storeu_ps(c0 + 0, vmask0, vscaled0);
        if (nc > 16) {
        __m512i vacc1 = _mm512_mullo_epi32(vksum1, vzero_point);
        vacc1 = _mm512_add_epi32(vacc1, _mm512_load_epi32(&res[1][0] + m * 16));
        vacc1 = _mm512_srai_epi32(vacc1, 4);
        __m512 vscaled1 = _mm512_cvtepi32_ps(vacc1);
        vscaled1 = _mm512_mul_ps(vscaled1, vinv_scale);
        vscaled1 = _mm512_fmadd_ps(vscaled1, vfilter_output_scale1, vbias1);
        vscaled1 = _mm512_max_ps(vscaled1, voutput_min);
        vscaled1 = _mm512_min_ps(vscaled1, voutput_max);
        const __mmask16 vmask1 = _cvtu32_mask16((uint32_t) ((((UINT64_C(1) << nc) - 1) >> 16) & 0xFFFF));
        _mm512_mask_storeu_ps(c0 + 16, vmask1, vscaled1);
        }
      }
      c0 = (float*) ((uintptr_t) c0 + cm_stride);
    }
    if XNN_LIKELY(nc >= 32) {
      c = (float*) ((uintptr_t) c + cn_stride);
      a -= kc;
      nc -= 32;
    } else {
      nc = 0;
    }
  } while (nc != 0);
  // Release tile config
  _tile_release();
  #endif  // defined(__x86_64__)
}
