// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "ynnpack/kernels/lut/lut.h"

namespace ynn {

bool lut_u8_u8_avx512vbmi(size_t n, const void* idx, size_t lut_size,
                          const void* lut, void* out) {
  if (lut_size <= 255) {
    return lut_u8_u8(n, idx, lut_size, lut, out);
  }
  if (n == 0) {
    return true;
  }

  const uint8_t* idx_ptr = static_cast<const uint8_t*>(idx);
  const uint8_t* lut_ptr = static_cast<const uint8_t*>(lut);
  uint8_t* out_ptr = static_cast<uint8_t*>(out);

  const __m512i vtable0 =
      _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lut_ptr));
  const __m512i vtable1 =
      _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lut_ptr + 64));
  const __m512i vtable2 =
      _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lut_ptr + 128));
  const __m512i vtable3 =
      _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lut_ptr + 192));

  while (n >= 128) {
    const __m512i vx0 =
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(idx_ptr));
    const __m512i vx1 =
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(idx_ptr + 64));
    idx_ptr += 128;

    __m512i vy0 = _mm512_permutex2var_epi8(vtable0, vx0, vtable1);
    const __mmask64 vm0 = _mm512_movepi8_mask(vx0);
    __m512i vy1 = _mm512_permutex2var_epi8(vtable0, vx1, vtable1);
    const __mmask64 vm1 = _mm512_movepi8_mask(vx1);

    const __m512i vt0 = _mm512_permutex2var_epi8(vtable2, vx0, vtable3);
    const __m512i vt1 = _mm512_permutex2var_epi8(vtable2, vx1, vtable3);

    vy0 = _mm512_mask_mov_epi8(vy0, vm0, vt0);
    vy1 = _mm512_mask_mov_epi8(vy1, vm1, vt1);

    _mm512_storeu_si512(reinterpret_cast<__m512i*>(out_ptr), vy0);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(out_ptr + 64), vy1);
    out_ptr += 128;
    n -= 128;
  }

  while (n >= 64) {
    const __m512i vx =
        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(idx_ptr));
    idx_ptr += 64;

    __m512i vy = _mm512_permutex2var_epi8(vtable0, vx, vtable1);
    const __mmask64 vm = _mm512_movepi8_mask(vx);
    const __m512i vt = _mm512_permutex2var_epi8(vtable2, vx, vtable3);
    vy = _mm512_mask_mov_epi8(vy, vm, vt);

    _mm512_storeu_si512(reinterpret_cast<__m512i*>(out_ptr), vy);
    out_ptr += 64;
    n -= 64;
  }

  if (n > 0) {
    const __mmask64 vmask =
        static_cast<__mmask64>((uint64_t{1} << n) - uint64_t{1});
    const __m512i vx = _mm512_maskz_loadu_epi8(vmask, idx_ptr);

    __m512i vy = _mm512_permutex2var_epi8(vtable0, vx, vtable1);
    const __mmask64 vm = _mm512_movepi8_mask(vx);
    const __m512i vt = _mm512_permutex2var_epi8(vtable2, vx, vtable3);
    vy = _mm512_mask_mov_epi8(vy, vm, vt);

    _mm512_mask_storeu_epi8(out_ptr, vmask, vy);
  }

  return true;
}

}  // namespace ynn
