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


void xnn_qd8_f32_qc4w_gemm_minmax_ukernel_16x64c4__avx512amx_prfm(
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
  XNN_ALIGN(64) int32_t res[4][16 * 16];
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
    const __m512i vksum2 = _mm512_load_epi32((const int32_t*) w + 32);
    const __m512i vksum3 = _mm512_load_epi32((const int32_t*) w + 48);
    w = (const int32_t*) w + 64;

    // Zero tile accumulator
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);

    size_t k = kc;
    while (k >= 64 * sizeof(int8_t)) {
      const __m512i vb0x0 = _mm512_load_epi32((const int8_t*) w + 0);
      const __m512i vb1x0 = _mm512_load_epi32((const int8_t*) w + 256);
      const __m512i vb2x0 = _mm512_load_epi32((const int8_t*) w + 512);
      const __m512i vb3x0 = _mm512_load_epi32((const int8_t*) w + 768);
      const __m512i vb4x0 = _mm512_load_epi32((const int8_t*) w + 1024);
      const __m512i vb5x0 = _mm512_load_epi32((const int8_t*) w + 1280);
      const __m512i vb6x0 = _mm512_load_epi32((const int8_t*) w + 1536);
      const __m512i vb7x0 = _mm512_load_epi32((const int8_t*) w + 1792);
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
        const __m512i vb1x1 = _mm512_load_epi32((const int8_t*) w + 320);
        const __m512i vb2x1 = _mm512_load_epi32((const int8_t*) w + 576);
        const __m512i vb3x1 = _mm512_load_epi32((const int8_t*) w + 832);
        const __m512i vb4x1 = _mm512_load_epi32((const int8_t*) w + 1088);
        const __m512i vb5x1 = _mm512_load_epi32((const int8_t*) w + 1344);
        const __m512i vb6x1 = _mm512_load_epi32((const int8_t*) w + 1600);
        const __m512i vb7x1 = _mm512_load_epi32((const int8_t*) w + 1856);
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
      if XNN_LIKELY(nc > 32) {
        const __m512i vb0x2 = _mm512_load_epi32((const int8_t*) w + 128);
        const __m512i vb1x2 = _mm512_load_epi32((const int8_t*) w + 384);
        const __m512i vb2x2 = _mm512_load_epi32((const int8_t*) w + 640);
        const __m512i vb3x2 = _mm512_load_epi32((const int8_t*) w + 896);
        const __m512i vb4x2 = _mm512_load_epi32((const int8_t*) w + 1152);
        const __m512i vb5x2 = _mm512_load_epi32((const int8_t*) w + 1408);
        const __m512i vb6x2 = _mm512_load_epi32((const int8_t*) w + 1664);
        const __m512i vb7x2 = _mm512_load_epi32((const int8_t*) w + 1920);
        const __m512i vl0x2 = _mm512_gf2p8affine_epi64_epi8(vb0x2, vshl4, 0);
        const __m512i vh0x2 = _mm512_and_si512(vb0x2, vmask);
        const __m512i vl1x2 = _mm512_gf2p8affine_epi64_epi8(vb1x2, vshl4, 0);
        const __m512i vh1x2 = _mm512_and_si512(vb1x2, vmask);
        const __m512i vl2x2 = _mm512_gf2p8affine_epi64_epi8(vb2x2, vshl4, 0);
        const __m512i vh2x2 = _mm512_and_si512(vb2x2, vmask);
        const __m512i vl3x2 = _mm512_gf2p8affine_epi64_epi8(vb3x2, vshl4, 0);
        const __m512i vh3x2 = _mm512_and_si512(vb3x2, vmask);
        const __m512i vl4x2 = _mm512_gf2p8affine_epi64_epi8(vb4x2, vshl4, 0);
        const __m512i vh4x2 = _mm512_and_si512(vb4x2, vmask);
        const __m512i vl5x2 = _mm512_gf2p8affine_epi64_epi8(vb5x2, vshl4, 0);
        const __m512i vh5x2 = _mm512_and_si512(vb5x2, vmask);
        const __m512i vl6x2 = _mm512_gf2p8affine_epi64_epi8(vb6x2, vshl4, 0);
        const __m512i vh6x2 = _mm512_and_si512(vb6x2, vmask);
        const __m512i vl7x2 = _mm512_gf2p8affine_epi64_epi8(vb7x2, vshl4, 0);
        const __m512i vh7x2 = _mm512_and_si512(vb7x2, vmask);
        _mm512_store_epi32(weight_buffer[0] + 0, vl0x2);
        _mm512_store_epi32(weight_buffer[0] + 64, vh0x2);
        _mm512_store_epi32(weight_buffer[0] + 128, vl1x2);
        _mm512_store_epi32(weight_buffer[0] + 192, vh1x2);
        _mm512_store_epi32(weight_buffer[0] + 256, vl2x2);
        _mm512_store_epi32(weight_buffer[0] + 320, vh2x2);
        _mm512_store_epi32(weight_buffer[0] + 384, vl3x2);
        _mm512_store_epi32(weight_buffer[0] + 448, vh3x2);
        _mm512_store_epi32(weight_buffer[0] + 512, vl4x2);
        _mm512_store_epi32(weight_buffer[0] + 576, vh4x2);
        _mm512_store_epi32(weight_buffer[0] + 640, vl5x2);
        _mm512_store_epi32(weight_buffer[0] + 704, vh5x2);
        _mm512_store_epi32(weight_buffer[0] + 768, vl6x2);
        _mm512_store_epi32(weight_buffer[0] + 832, vh6x2);
        _mm512_store_epi32(weight_buffer[0] + 896, vl7x2);
        _mm512_store_epi32(weight_buffer[0] + 960, vh7x2);
        _tile_loadd(5, weight_buffer[0], 64);
        _tile_dpbssd(2, 4, 5);
      }
      if XNN_LIKELY(nc > 48) {
        const __m512i vb0x3 = _mm512_load_epi32((const int8_t*) w + 192);
        const __m512i vb1x3 = _mm512_load_epi32((const int8_t*) w + 448);
        const __m512i vb2x3 = _mm512_load_epi32((const int8_t*) w + 704);
        const __m512i vb3x3 = _mm512_load_epi32((const int8_t*) w + 960);
        const __m512i vb4x3 = _mm512_load_epi32((const int8_t*) w + 1216);
        const __m512i vb5x3 = _mm512_load_epi32((const int8_t*) w + 1472);
        const __m512i vb6x3 = _mm512_load_epi32((const int8_t*) w + 1728);
        const __m512i vb7x3 = _mm512_load_epi32((const int8_t*) w + 1984);
        const __m512i vl0x3 = _mm512_gf2p8affine_epi64_epi8(vb0x3, vshl4, 0);
        const __m512i vh0x3 = _mm512_and_si512(vb0x3, vmask);
        const __m512i vl1x3 = _mm512_gf2p8affine_epi64_epi8(vb1x3, vshl4, 0);
        const __m512i vh1x3 = _mm512_and_si512(vb1x3, vmask);
        const __m512i vl2x3 = _mm512_gf2p8affine_epi64_epi8(vb2x3, vshl4, 0);
        const __m512i vh2x3 = _mm512_and_si512(vb2x3, vmask);
        const __m512i vl3x3 = _mm512_gf2p8affine_epi64_epi8(vb3x3, vshl4, 0);
        const __m512i vh3x3 = _mm512_and_si512(vb3x3, vmask);
        const __m512i vl4x3 = _mm512_gf2p8affine_epi64_epi8(vb4x3, vshl4, 0);
        const __m512i vh4x3 = _mm512_and_si512(vb4x3, vmask);
        const __m512i vl5x3 = _mm512_gf2p8affine_epi64_epi8(vb5x3, vshl4, 0);
        const __m512i vh5x3 = _mm512_and_si512(vb5x3, vmask);
        const __m512i vl6x3 = _mm512_gf2p8affine_epi64_epi8(vb6x3, vshl4, 0);
        const __m512i vh6x3 = _mm512_and_si512(vb6x3, vmask);
        const __m512i vl7x3 = _mm512_gf2p8affine_epi64_epi8(vb7x3, vshl4, 0);
        const __m512i vh7x3 = _mm512_and_si512(vb7x3, vmask);
        _mm512_store_epi32(weight_buffer[1] + 0, vl0x3);
        _mm512_store_epi32(weight_buffer[1] + 64, vh0x3);
        _mm512_store_epi32(weight_buffer[1] + 128, vl1x3);
        _mm512_store_epi32(weight_buffer[1] + 192, vh1x3);
        _mm512_store_epi32(weight_buffer[1] + 256, vl2x3);
        _mm512_store_epi32(weight_buffer[1] + 320, vh2x3);
        _mm512_store_epi32(weight_buffer[1] + 384, vl3x3);
        _mm512_store_epi32(weight_buffer[1] + 448, vh3x3);
        _mm512_store_epi32(weight_buffer[1] + 512, vl4x3);
        _mm512_store_epi32(weight_buffer[1] + 576, vh4x3);
        _mm512_store_epi32(weight_buffer[1] + 640, vl5x3);
        _mm512_store_epi32(weight_buffer[1] + 704, vh5x3);
        _mm512_store_epi32(weight_buffer[1] + 768, vl6x3);
        _mm512_store_epi32(weight_buffer[1] + 832, vh6x3);
        _mm512_store_epi32(weight_buffer[1] + 896, vl7x3);
        _mm512_store_epi32(weight_buffer[1] + 960, vh7x3);
        _tile_loadd(5, weight_buffer[1], 64);
        _tile_dpbssd(3, 4, 5);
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
      xnn_prefetch_to_l1((const int8_t*) w + 7168);
      xnn_prefetch_to_l1((const int8_t*) w + 7232);
      xnn_prefetch_to_l1((const int8_t*) w + 7296);
      xnn_prefetch_to_l1((const int8_t*) w + 7360);
      xnn_prefetch_to_l1((const int8_t*) w + 7424);
      xnn_prefetch_to_l1((const int8_t*) w + 7488);
      xnn_prefetch_to_l1((const int8_t*) w + 7552);
      xnn_prefetch_to_l1((const int8_t*) w + 7616);
      xnn_prefetch_to_l1((const int8_t*) w + 7680);
      xnn_prefetch_to_l1((const int8_t*) w + 7744);
      xnn_prefetch_to_l1((const int8_t*) w + 7808);
      xnn_prefetch_to_l1((const int8_t*) w + 7872);
      xnn_prefetch_to_l1((const int8_t*) w + 7936);
      xnn_prefetch_to_l1((const int8_t*) w + 8000);
      xnn_prefetch_to_l1((const int8_t*) w + 8064);
      xnn_prefetch_to_l1((const int8_t*) w + 8128);
      xnn_prefetch_to_l1((const int8_t*) w + 8192);
      xnn_prefetch_to_l1((const int8_t*) w + 8256);
      xnn_prefetch_to_l1((const int8_t*) w + 8320);
      xnn_prefetch_to_l1((const int8_t*) w + 8384);
      xnn_prefetch_to_l1((const int8_t*) w + 8448);
      xnn_prefetch_to_l1((const int8_t*) w + 8512);
      xnn_prefetch_to_l1((const int8_t*) w + 8576);
      xnn_prefetch_to_l1((const int8_t*) w + 8640);
      xnn_prefetch_to_l1((const int8_t*) w + 8704);
      xnn_prefetch_to_l1((const int8_t*) w + 8768);
      xnn_prefetch_to_l1((const int8_t*) w + 8832);
      xnn_prefetch_to_l1((const int8_t*) w + 8896);
      xnn_prefetch_to_l1((const int8_t*) w + 8960);
      xnn_prefetch_to_l1((const int8_t*) w + 9024);
      xnn_prefetch_to_l1((const int8_t*) w + 9088);
      xnn_prefetch_to_l1((const int8_t*) w + 9152);

      w = (const int8_t*) w + 2048;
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
        const __m512i vb0 = _mm512_load_epi32((const int8_t*) w + 0 + 256 * k);
        const __m512i vl0 = _mm512_gf2p8affine_epi64_epi8(vb0, vshl4, 0);
        const __m512i vh0 = _mm512_and_si512(vb0, vmask);
        _mm512_store_epi32(weight_buffer[0] + 128 * k + 0, vl0);
        _mm512_store_epi32(weight_buffer[0] + 128 * k + 64, vh0);
      }
      _tile_loadd(7, weight_buffer[0], 64);
      _tile_dpbssd(0, 6, 7);
      if XNN_LIKELY(nc > 16) {
        for (size_t k = 0; k < ((kremainder_colsb + 7) >> 3); ++k) {
          const __m512i vb1 = _mm512_load_epi32((const int8_t*) w + 64 + 256 * k);
          const __m512i vl1 = _mm512_gf2p8affine_epi64_epi8(vb1, vshl4, 0);
          const __m512i vh1 = _mm512_and_si512(vb1, vmask);
          _mm512_store_epi32(weight_buffer[0] + 128 * k + 0, vl1);
          _mm512_store_epi32(weight_buffer[0] + 128 * k + 64, vh1);
        }
        _tile_loadd(7, weight_buffer[0], 64);
        _tile_dpbssd(1, 6, 7);
      }
      if XNN_LIKELY(nc > 32) {
        for (size_t k = 0; k < ((kremainder_colsb + 7) >> 3); ++k) {
          const __m512i vb2 = _mm512_load_epi32((const int8_t*) w + 128 + 256 * k);
          const __m512i vl2 = _mm512_gf2p8affine_epi64_epi8(vb2, vshl4, 0);
          const __m512i vh2 = _mm512_and_si512(vb2, vmask);
          _mm512_store_epi32(weight_buffer[0] + 128 * k + 0, vl2);
          _mm512_store_epi32(weight_buffer[0] + 128 * k + 64, vh2);
        }
        _tile_loadd(7, weight_buffer[0], 64);
        _tile_dpbssd(2, 6, 7);
      }
      if XNN_LIKELY(nc > 48) {
        for (size_t k = 0; k < ((kremainder_colsb + 7) >> 3); ++k) {
          const __m512i vb3 = _mm512_load_epi32((const int8_t*) w + 192 + 256 * k);
          const __m512i vl3 = _mm512_gf2p8affine_epi64_epi8(vb3, vshl4, 0);
          const __m512i vh3 = _mm512_and_si512(vb3, vmask);
          _mm512_store_epi32(weight_buffer[0] + 128 * k + 0, vl3);
          _mm512_store_epi32(weight_buffer[0] + 128 * k + 64, vh3);
        }
        _tile_loadd(7, weight_buffer[0], 64);
        _tile_dpbssd(3, 6, 7);
      }

      w = (const int8_t*) w + ((kremainder_colsb + 7) >> 3) * 256;
      k -= kremainder * sizeof(int8_t);
    }

    _tile_stored(0, &res[0][0], 64);
    if XNN_LIKELY(nc > 16) {
      _tile_stored(1, &res[1][0], 64);
    }
    if XNN_LIKELY(nc > 32) {
      _tile_stored(2, &res[2][0], 64);
    }
    if XNN_LIKELY(nc > 48) {
      _tile_stored(3, &res[3][0], 64);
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
    const __m512 vfilter_output_scale2 = _mm512_load_ps((const float*) w + 32);
    const __m512 vfilter_output_scale3 = _mm512_load_ps((const float*) w + 48);
    w = (const int32_t*) w + 64;
    const __m512 vbias0 = _mm512_load_ps((const float*) w + 0);
    const __m512 vbias1 = _mm512_load_ps((const float*) w + 16);
    const __m512 vbias2 = _mm512_load_ps((const float*) w + 32);
    const __m512 vbias3 = _mm512_load_ps((const float*) w + 48);
    w = (const int32_t*) w + 64;

    float* c0 = c;
    for (size_t m = 0; m < mr; ++m)
    {
      const __m512i vzero_point = _mm512_set1_epi32((int) quantization_params[m].zero_point);
      const __m512 vinv_scale = _mm512_set1_ps(quantization_params[m].inv_scale);
      if XNN_LIKELY(nc >= 64) {
        __m512i vacc0 = _mm512_mullo_epi32(vksum0, vzero_point);
        __m512i vacc1 = _mm512_mullo_epi32(vksum1, vzero_point);
        __m512i vacc2 = _mm512_mullo_epi32(vksum2, vzero_point);
        __m512i vacc3 = _mm512_mullo_epi32(vksum3, vzero_point);
        // Add tile to bias
        vacc0 = _mm512_add_epi32(vacc0, _mm512_load_epi32(&res[0][0] + m * 16));
        vacc1 = _mm512_add_epi32(vacc1, _mm512_load_epi32(&res[1][0] + m * 16));
        vacc2 = _mm512_add_epi32(vacc2, _mm512_load_epi32(&res[2][0] + m * 16));
        vacc3 = _mm512_add_epi32(vacc3, _mm512_load_epi32(&res[3][0] + m * 16));

        vacc0 = _mm512_srai_epi32(vacc0, 4);
        vacc1 = _mm512_srai_epi32(vacc1, 4);
        vacc2 = _mm512_srai_epi32(vacc2, 4);
        vacc3 = _mm512_srai_epi32(vacc3, 4);
        __m512 vscaled0 = _mm512_cvtepi32_ps(vacc0);
        __m512 vscaled1 = _mm512_cvtepi32_ps(vacc1);
        __m512 vscaled2 = _mm512_cvtepi32_ps(vacc2);
        __m512 vscaled3 = _mm512_cvtepi32_ps(vacc3);

        vscaled0 = _mm512_mul_ps(vscaled0, vinv_scale);
        vscaled1 = _mm512_mul_ps(vscaled1, vinv_scale);
        vscaled2 = _mm512_mul_ps(vscaled2, vinv_scale);
        vscaled3 = _mm512_mul_ps(vscaled3, vinv_scale);
        vscaled0 = _mm512_fmadd_ps(vscaled0, vfilter_output_scale0, vbias0);
        vscaled1 = _mm512_fmadd_ps(vscaled1, vfilter_output_scale1, vbias1);
        vscaled2 = _mm512_fmadd_ps(vscaled2, vfilter_output_scale2, vbias2);
        vscaled3 = _mm512_fmadd_ps(vscaled3, vfilter_output_scale3, vbias3);
        vscaled0 = _mm512_max_ps(vscaled0, voutput_min);
        vscaled1 = _mm512_max_ps(vscaled1, voutput_min);
        vscaled2 = _mm512_max_ps(vscaled2, voutput_min);
        vscaled3 = _mm512_max_ps(vscaled3, voutput_min);
        vscaled0 = _mm512_min_ps(vscaled0, voutput_max);
        vscaled1 = _mm512_min_ps(vscaled1, voutput_max);
        vscaled2 = _mm512_min_ps(vscaled2, voutput_max);
        vscaled3 = _mm512_min_ps(vscaled3, voutput_max);

        _mm512_storeu_ps(c0 + 0, vscaled0);
        _mm512_storeu_ps(c0 + 16, vscaled1);
        _mm512_storeu_ps(c0 + 32, vscaled2);
        _mm512_storeu_ps(c0 + 48, vscaled3);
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
        if (nc > 32) {
        __m512i vacc2 = _mm512_mullo_epi32(vksum2, vzero_point);
        vacc2 = _mm512_add_epi32(vacc2, _mm512_load_epi32(&res[2][0] + m * 16));
        vacc2 = _mm512_srai_epi32(vacc2, 4);
        __m512 vscaled2 = _mm512_cvtepi32_ps(vacc2);
        vscaled2 = _mm512_mul_ps(vscaled2, vinv_scale);
        vscaled2 = _mm512_fmadd_ps(vscaled2, vfilter_output_scale2, vbias2);
        vscaled2 = _mm512_max_ps(vscaled2, voutput_min);
        vscaled2 = _mm512_min_ps(vscaled2, voutput_max);
        const __mmask16 vmask2 = _cvtu32_mask16((uint32_t) ((((UINT64_C(1) << nc) - 1) >> 32) & 0xFFFF));
        _mm512_mask_storeu_ps(c0 + 32, vmask2, vscaled2);
        }
        if (nc > 48) {
        __m512i vacc3 = _mm512_mullo_epi32(vksum3, vzero_point);
        vacc3 = _mm512_add_epi32(vacc3, _mm512_load_epi32(&res[3][0] + m * 16));
        vacc3 = _mm512_srai_epi32(vacc3, 4);
        __m512 vscaled3 = _mm512_cvtepi32_ps(vacc3);
        vscaled3 = _mm512_mul_ps(vscaled3, vinv_scale);
        vscaled3 = _mm512_fmadd_ps(vscaled3, vfilter_output_scale3, vbias3);
        vscaled3 = _mm512_max_ps(vscaled3, voutput_min);
        vscaled3 = _mm512_min_ps(vscaled3, voutput_max);
        const __mmask16 vmask3 = _cvtu32_mask16((uint32_t) ((((UINT64_C(1) << nc) - 1) >> 48) & 0xFFFF));
        _mm512_mask_storeu_ps(c0 + 48, vmask3, vscaled3);
        }
      }
      c0 = (float*) ((uintptr_t) c0 + cm_stride);
    }
    if XNN_LIKELY(nc >= 64) {
      c = (float*) ((uintptr_t) c + cn_stride);
      a -= kc;
      nc -= 64;
    } else {
      nc = 0;
    }
  } while (nc != 0);
  // Release tile config
  _tile_release();
  #endif  // defined(__x86_64__)
}
