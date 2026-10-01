// Copyright (c) Facebook, Inc. and its affiliates.
// All rights reserved.
//
// Copyright 2019 Google LLC
//
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "include/xnnpack.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/unaligned.h"

#if XNN_ENABLE_KLEIDIAI
#include "kai/ukernels/matmul/kai_matmul_pack_rhs.h"
#include "kai/ukernels/matmul/kai_matmul_pack_rhs_types.h"
#include "kai/ukernels/matmul/pack/kai_rhs_imatmul_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_imatmul_pack_kxn_x16p2vlx2b_x16_x16_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_imatmul_pack_kxn_x32p2vlx1b_x32_x32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi4cxp_qs4cxs1s0.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi8cxp_qsi8cx_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_x16p2vlx2b_x16_x16_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi8cxp_qsi8cx_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsu2cxp4vlx4_qsu2cx_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_x16p2vlx2b_x16_x16_sme.h"
#include "src/xnnpack/allocator.h"
#endif  // XNN_ENABLE_KLEIDIAI

#ifndef KLEIDI_PACKBUG
#define KLEIDI_PACKBUG 1
#endif

#if XNN_ARCH_ARM64
#include <arm_neon.h>
#endif  // XNN_ARCH_ARM64

#if XNN_ARCH_ARM64 && (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE)
#include "src/xnnpack/pack-neon.h"
#include "src/xnnpack/prefetch.h"
#endif  // XNN_ARCH_ARM64 && (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE)

class unaligned_int32_t {
 public:
  XNN_INLINE unaligned_int32_t(  // NOLINT(google-explicit-constructor)
      int32_t v) {
    memcpy(value_, &v, sizeof(v));
  }

  XNN_INLINE operator int32_t() const {  // NOLINT(google-explicit-constructor)
    int32_t v;
    memcpy(&v, value_, sizeof(v));
    return v;
  }

 private:
  char value_[sizeof(int32_t)];
};

template <typename Src, typename Dst>
void copy_bias(const Src* b, size_t b_offset, size_t n, Dst* packed_b) {
  if (b) {
    std::copy_n(b + b_offset, n, packed_b);
  } else {
    std::fill_n(packed_b, n, static_cast<Dst>(0));
  }
}

template <typename Src, typename Dst>
void copy_bias(const Src* b, size_t b_offset, size_t n, Dst* packed_b,
               Src zero_point) {
  if (b) {
    for (size_t i = 0; i < n; ++i) {
      *packed_b++ = zero_point + b[b_offset + i];
    }
  } else {
    std::fill_n(packed_b, n, zero_point);
  }
}

template <typename Src, typename Dst>
int32_t copy_n_and_sum(const Src* src, size_t n, Dst* dst) {
  int32_t sum = 0;
  for (size_t i = 0; i < n; ++i) {
    const auto v = *src++;
    sum += (int32_t)v;
    *dst++ = v;
  }
  return sum;
}

extern "C" {

void xnn_pack_f32_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                             size_t kr, size_t sr, size_t n_stride,
                             const void* k_ptr, const void* b_ptr,
                             const void* scale, void* packed_weights_ptr,
                             size_t extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          float* end = packed_weights + kr;
          if (kc_begin < kc_end) {
            std::copy_n(
                &k[(nr_block_start + nr_block_offset) * n_stride + kc_begin],
                kc_end - kc_begin, packed_weights);
            packed_weights += kc_end - kc_begin;
          }
          std::fill(packed_weights, end, 0.0f);
          packed_weights = end;
        }
        packed_weights += (nr - nr_block_size) * kr;
      }
      packed_weights = (float*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * n_stride;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_bf16_f32_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t n_stride,
                                  const void* k_ptr, const void* bias_ptr,
                                  const void* scale, void* packed_weights,
                                  size_t extra_bytes, const void* params) {
  const xnn_bfloat16* k = static_cast<const xnn_bfloat16*>(k_ptr);
  const float* bias = static_cast<const float*>(bias_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      float* packed_weights_float = (float*)packed_weights;
      copy_bias(bias, nr_block_start, nr_block_size, packed_weights_float);
      packed_weights = (void*)((uintptr_t)packed_weights + nr * sizeof(float));

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          xnn_bfloat16* end = (xnn_bfloat16*)packed_weights + kr;
          if (kc_begin < kc_end) {
            std::copy_n(
                &k[(nr_block_start + nr_block_offset) * n_stride + kc_begin],
                kc_end - kc_begin, (xnn_bfloat16*)packed_weights);
            packed_weights = (xnn_bfloat16*)packed_weights + kc_end - kc_begin;
          }
          std::fill((xnn_bfloat16*)packed_weights, end, xnn_bfloat16(0.0f));
          packed_weights = end;
        }
        packed_weights = (void*)((uintptr_t)packed_weights +
                                 (nr - nr_block_size) * kr * sizeof(uint16_t));
      }
      packed_weights = (void*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * n_stride;
    if XNN_UNPREDICTABLE (bias != nullptr) {
      bias += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f16_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                             size_t kr, size_t sr, size_t n_stride,
                             const void* k_ptr, const void* b_ptr,
                             const void* scale, void* packed_weights_ptr,
                             size_t extra_bytes, const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          uint16_t* end = packed_weights + kr;
          if (kc_begin < kc_end) {
            std::copy_n(
                &k[(nr_block_start + nr_block_offset) * n_stride + kc_begin],
                kc_end - kc_begin, packed_weights);
            packed_weights += kc_end - kc_begin;
          }
          std::fill(packed_weights, end, 0);
          packed_weights = end;
        }
        packed_weights += (nr - nr_block_size) * kr;
      }
      packed_weights = (uint16_t*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * n_stride;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f32_to_f16_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                    size_t kr, size_t sr, size_t n_stride,
                                    const void* k_ptr, const void* b_ptr,
                                    const void* scale, void* packed_weights_ptr,
                                    size_t extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          xnn_float16* end = packed_weights + kr;
          if (kc_begin < kc_end) {
            std::copy_n(
                &k[(nr_block_start + nr_block_offset) * n_stride + kc_begin],
                kc_end - kc_begin, packed_weights);
            packed_weights += kc_end - kc_begin;
          }
          std::fill(packed_weights, end, xnn_float16(0.0f));
          packed_weights = end;
        }
        packed_weights += (nr - nr_block_size) * kr;
      }
      packed_weights = (xnn_float16*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * n_stride;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qu8_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                             size_t kr, size_t sr, size_t n_stride,
                             const void* k_ptr, const void* b_ptr,
                             const void* scale, void* packed_weights,
                             size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qu8_packing_params* params =
      static_cast<const struct xnn_qu8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const int32_t izp = (int32_t)params->input_zero_point;
  const int32_t bzp = (int32_t)kc * izp * (int32_t)params->kernel_zero_point;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b, bzp);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          uint8_t* end = (uint8_t*)packed_weights + kr;
          if (kc_begin < kc_end) {
            int32_t ksum = copy_n_and_sum(
                &k[(nr_block_start + nr_block_offset) * n_stride + kc_begin],
                kc_end - kc_begin, (uint8_t*)packed_weights);
            packed_weights = (int8_t*)packed_weights + kc_end - kc_begin;
            packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          }
          std::fill((uint8_t*)packed_weights, end, params->kernel_zero_point);
          packed_weights = end;
        }
        packed_weights = (uint8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * n_stride;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qs8_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                             size_t kr, size_t sr, size_t n_stride,
                             const void* k_ptr, const void* b_ptr,
                             const void* scale, void* packed_weights,
                             size_t extra_bytes, const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const uint32_t izp = (uint32_t)params->input_zero_point;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          int8_t* end = (int8_t*)packed_weights + kr;
          if (kc_begin < kc_end) {
            uint32_t ksum = copy_n_and_sum(
                &k[(nr_block_start + nr_block_offset) * n_stride + kc_begin],
                kc_end - kc_begin, (int8_t*)packed_weights);
            packed_weights = (int8_t*)packed_weights + kc_end - kc_begin;
            packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          }
          std::fill((int8_t*)packed_weights, end, INT8_C(0));
          packed_weights = end;
        }
        packed_weights = (int8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * n_stride;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qs8_to_qu8_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                    size_t kr, size_t sr, size_t n_stride,
                                    const void* k_ptr, const void* b_ptr,
                                    const void* scale, void* packed_weights,
                                    size_t extra_bytes,
                                    const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const uint32_t izp = (uint32_t)params->input_zero_point + 128;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          int8_t* end = (int8_t*)packed_weights + kr;
          if (kc_begin < kc_end) {
            uint32_t ksum = copy_n_and_sum(
                &k[(nr_block_start + nr_block_offset) * n_stride + kc_begin],
                kc_end - kc_begin, (int8_t*)packed_weights);
            packed_weights = (int8_t*)packed_weights + kc_end - kc_begin;
            packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          }
          std::fill((int8_t*)packed_weights, end, INT8_C(0));
          packed_weights = end;
        }
        packed_weights = (int8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * n_stride;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

namespace {

// Packs the weights so as to maximize performance in kernels.
static int8_t sign_extend_int4(int8_t value) { return (value ^ 0x8) - 8; }

static int8_t sign_extend_int2(int8_t value) { return (value ^ 0x2) - 2; }

void pack_qs8_qc4w_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                              size_t kr, size_t sr, size_t n_stride,
                              const uint8_t* k, const int32_t* b,
                              const float* scale, void* packed_weights,
                              size_t extra_bytes, uint32_t izp,
                              uint32_t kernel_zero_point) {
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(kernel_zero_point == 8 || kernel_zero_point == 0);

  const size_t skr = sr * kr;
  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      if (b) {
        for (size_t i = 0; i < nr_block_size; ++i) {
          packed_b[i] = b[nr_block_start + i] * 16;
        }
      } else {
        std::fill_n(packed_b, nr_block_size, 0);
      }
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 2);
           kr_block_start += kr * 2) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          int32_t ksum_lo = 0;
          int32_t ksum_hi = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const size_t k_offset =
                (nr_block_start + nr_block_offset) * n_stride + kc_idx;
            const size_t kh_offset = k_offset + kr;
            if (kernel_zero_point == 0) {
              int8_t kv_lo = 0;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              int8_t kv_hi = 0;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              const int8_t kv = (kv_lo | (kv_hi << 4));
              kv_lo = sign_extend_int4(kv_lo);
              kv_hi = sign_extend_int4(kv_hi);
              ksum_lo += kv_lo;
              ksum_hi += kv_hi;
              ((int8_t*)packed_weights)[kr_block_offset] = kv;
            } else {
              uint8_t kv_lo = kernel_zero_point;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              uint8_t kv_hi = kernel_zero_point;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              const uint8_t kv = (kv_lo | (kv_hi << 4)) ^ 0x88;
              ksum_lo += kv_lo - kernel_zero_point;
              ksum_hi += kv_hi - kernel_zero_point;
              ((uint8_t*)packed_weights)[kr_block_offset] = kv;
            }
          }
          packed_b[nr_block_offset] =
              packed_b[nr_block_offset] - (ksum_lo + ksum_hi) * izp * 16;
          packed_weights = (uint8_t*)packed_weights + kr;  // kr * 2 nibbles
        }
        packed_weights = (uint8_t*)packed_weights +
                         (nr - nr_block_size) * kr;  // skip NR remainder
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * ((n_stride + 1) / 2);
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

}  // namespace

void xnn_pack_qs8_qc4w_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t n_stride,
                                  const void* k_ptr, const void* b_ptr,
                                  const void* scale_ptr, void* packed_weights,
                                  size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  pack_qs8_qc4w_gemm_goi_w(g, nc, kc, nr, kr, sr, n_stride, k, b, scale,
                           packed_weights, extra_bytes,
                           params->input_zero_point, params->kernel_zero_point);
}

void xnn_pack_qs8_to_qu8_qc4w_gemm_goi_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  uint32_t input_zero_point = (int32_t)params->input_zero_point + 0x80;
  pack_qs8_qc4w_gemm_goi_w(g, nc, kc, nr, kr, sr, n_stride, k, b, scale,
                           packed_weights, extra_bytes, input_zero_point,
                           params->kernel_zero_point);
}

void pack_qs8_qc2w_gemm_gio_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t k_stride, const uint8_t* k, const int32_t* b, const float* scale,
    void* packed_weights, size_t extra_bytes, uint32_t izp,
    const struct xnn_qs8_qc2w_packing_params* params) {
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(params != nullptr);
  assert(params->kernel_zero_point == 0);

  // row sums, weights, extra data
  const size_t skr = sr * kr;
  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b =
          static_cast<unaligned_int32_t*>(packed_weights);
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = static_cast<int32_t*>(packed_weights) + nr;

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 4);
           kr_block_start += kr * 4) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             ++nr_block_offset) {
          int32_t ksum = 0;

          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               ++kr_block_offset) {
            const size_t kc_idx =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + kr_block_offset + nr_block_offset * kr) &
                 (skr - 1));
            const size_t oc = nr_block_start + nr_block_offset;

            int8_t kv_0 = 0, kv_1 = 0, kv_2 = 0, kv_3 = 0;

            if (kc_idx < kc) {
              const size_t k_element_offset = kc_idx * k_stride + oc;
              const int crumb_shift = (k_element_offset & 3) * 2;
              kv_0 = (k[k_element_offset >> 2] >> crumb_shift) & 0x3;
            }
            if (kc_idx + kr < kc) {
              const size_t k_element_offset = (kc_idx + kr) * k_stride + oc;
              const int crumb_shift = (k_element_offset & 3) * 2;
              kv_1 = (k[k_element_offset >> 2] >> crumb_shift) & 0x3;
            }
            if (kc_idx + 2 * kr < kc) {
              const size_t k_element_offset = (kc_idx + 2 * kr) * k_stride + oc;
              const int crumb_shift = (k_element_offset & 3) * 2;
              kv_2 = (k[k_element_offset >> 2] >> crumb_shift) & 0x3;
            }
            if (kc_idx + 3 * kr < kc) {
              const size_t k_element_offset = (kc_idx + 3 * kr) * k_stride + oc;
              const int crumb_shift = (k_element_offset & 3) * 2;
              kv_3 = (k[k_element_offset >> 2] >> crumb_shift) & 0x3;
            }
            const int8_t kv = (kv_0 | (kv_1 << 2) | (kv_2 << 4) | (kv_3 << 6));
            kv_0 = sign_extend_int2(kv_0);
            kv_1 = sign_extend_int2(kv_1);
            kv_2 = sign_extend_int2(kv_2);
            kv_3 = sign_extend_int2(kv_3);

            ksum += kv_0 + kv_1 + kv_2 + kv_3;
            static_cast<int8_t*>(packed_weights)[kr_block_offset] = kv;
          }

          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          // kr * 4 crumbs
          packed_weights = static_cast<uint8_t*>(packed_weights) + kr;
        }
        packed_weights =
            static_cast<uint8_t*>(packed_weights) + (nr - nr_block_size) * kr;
      }
      packed_weights = reinterpret_cast<void*>(
          reinterpret_cast<uintptr_t>(packed_weights) + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * kc;  // kc * 4 crumbs
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void pack_qs8_qc2w_gemm_goi_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, const uint8_t* k, const int32_t* b, const float* scale,
    void* packed_weights, size_t extra_bytes, uint32_t izp,
    bool make_weights_unsigned,
    const struct xnn_qs8_qc2w_packing_params* params) {
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(params != nullptr);
  assert(params->kernel_zero_point == 0);

  const size_t skr = sr * kr;
  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b =
          static_cast<unaligned_int32_t*>(packed_weights);
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = static_cast<int32_t*>(packed_weights) + nr;

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 4);
           kr_block_start += kr * 4) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             ++nr_block_offset) {
          int32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));

          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               ++kr_block_offset) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const size_t k_offset =
                (nr_block_start + nr_block_offset) * n_stride + kc_idx;

            int8_t kv_0 = 0, kv_1 = 0, kv_2 = 0, kv_3 = 0;

            if (kc_idx < kc) {
              kv_0 = (k[k_offset >> 2] >> ((k_offset & 3) * 2)) & 0x3;
            }
            if (kc_idx + kr < kc) {
              const size_t offset = k_offset + kr;
              kv_1 = (k[offset >> 2] >> ((offset & 3) * 2)) & 0x3;
            }
            if (kc_idx + 2 * kr < kc) {
              const size_t offset = k_offset + 2 * kr;
              kv_2 = (k[offset >> 2] >> ((offset & 3) * 2)) & 0x3;
            }
            if (kc_idx + 3 * kr < kc) {
              const size_t offset = k_offset + 3 * kr;
              kv_3 = (k[offset >> 2] >> ((offset & 3) * 2)) & 0x3;
            }
            const int8_t kv = (kv_0 | (kv_1 << 2) | (kv_2 << 4) | (kv_3 << 6));
            kv_0 = sign_extend_int2(kv_0);
            kv_1 = sign_extend_int2(kv_1);
            kv_2 = sign_extend_int2(kv_2);
            kv_3 = sign_extend_int2(kv_3);

            ksum += kv_0 + kv_1 + kv_2 + kv_3;
            if (make_weights_unsigned) {
              static_cast<int8_t*>(packed_weights)[kr_block_offset] = kv ^ 0xAA;
            } else {
              static_cast<int8_t*>(packed_weights)[kr_block_offset] = kv;
            }
          }

          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          // kr * 4 crumbs
          packed_weights = static_cast<uint8_t*>(packed_weights) + kr;
        }
        packed_weights = static_cast<uint8_t*>(packed_weights) +
                         (nr - nr_block_size) * kr;  // skip NR remainder
      }
      packed_weights = reinterpret_cast<void*>(
          reinterpret_cast<uintptr_t>(packed_weights) + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * ((n_stride + 3) / 4);
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qs8_qc2w_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t k_stride,
                                  const void* k_ptr, const void* b_ptr,
                                  const void* scale_ptr, void* packed_weights,
                                  size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc2w_packing_params* params =
      static_cast<const struct xnn_qs8_qc2w_packing_params*>(params_ptr);
  assert(params != nullptr);
  pack_qs8_qc2w_gemm_gio_w(g, nc, kc, nr, kr, sr, k_stride, k, b, scale,
                           packed_weights, extra_bytes,
                           params->input_zero_point, params);
}

void xnn_pack_qs8_qc2w_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t n_stride,
                                  const void* k_ptr, const void* b_ptr,
                                  const void* scale_ptr, void* packed_weights,
                                  size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc2w_packing_params* params =
      static_cast<const struct xnn_qs8_qc2w_packing_params*>(params_ptr);
  assert(params != nullptr);
  pack_qs8_qc2w_gemm_goi_w(g, nc, kc, nr, kr, sr, n_stride, k, b, scale,
                           packed_weights, extra_bytes,
                           params->input_zero_point,
                           /*make_weights_unsigned=*/false, params);
}

void xnn_pack_qs8_to_qu8_qc2w_gemm_gio_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t k_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc2w_packing_params* params =
      static_cast<const struct xnn_qs8_qc2w_packing_params*>(params_ptr);
  assert(params != nullptr);
  uint32_t input_zero_point = (int32_t)params->input_zero_point + 0x80;
  pack_qs8_qc2w_gemm_gio_w(g, nc, kc, nr, kr, sr, k_stride, k, b, scale,
                           packed_weights, extra_bytes, input_zero_point,
                           params);
}

void xnn_pack_qs8_to_qu8_qc2w_gemm_goi_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc2w_packing_params* params =
      static_cast<const struct xnn_qs8_qc2w_packing_params*>(params_ptr);
  assert(params != nullptr);
  uint32_t input_zero_point = (int32_t)params->input_zero_point + 0x80;
  pack_qs8_qc2w_gemm_goi_w(g, nc, kc, nr, kr, sr, n_stride, k, b, scale,
                           packed_weights, extra_bytes, input_zero_point,
                           /*make_weights_unsigned=*/true, params);
}

void xnn_pack_qd8_qc2w_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t n_stride,
                                  const void* k_ptr, const void* b_ptr,
                                  const void* scale, void* packed_weights,
                                  size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qd8_qc2w_packing_params* params =
      static_cast<const struct xnn_qd8_qc2w_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(params != nullptr);

  const size_t skr = sr * kr;
  const size_t k4 = round_up_po2(kc, 4);
  const int32_t izp = static_cast<int32_t>(params->input_zero_point);
  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b =
          static_cast<unaligned_int32_t*>(packed_weights);
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = static_cast<int32_t*>(packed_weights) + nr;

      for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
           ++nr_block_offset) {
        unaligned_store_f32(
            packed_weights,
            params->kernel_zero_point == nullptr
                ? 0.0f
                : params->kernel_zero_point[nr_block_start + nr_block_offset]);
        packed_weights = static_cast<float*>(packed_weights) + 1;
      }
      packed_weights =
          static_cast<float*>(packed_weights) + (nr - nr_block_size);

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 4);
           kr_block_start += kr * 4) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             ++nr_block_offset) {
          int32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));

          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               ++kr_block_offset) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const size_t k_offset =
                (nr_block_start + nr_block_offset) * n_stride + kc_idx;

            uint8_t u2_0 = 0, u2_1 = 0, u2_2 = 0, u2_3 = 0;

            if (kc_idx < kc) {
              const int8_t raw_0 =
                  (k[k_offset >> 2] >> ((k_offset & 3) * 2)) & 0x3;
              ksum += sign_extend_int2(raw_0);
              u2_0 = static_cast<uint8_t>(raw_0 ^ 0x2);
            } else if (kc_idx < k4) {
              u2_0 = 2;
            }
            if (kc_idx + kr < kc) {
              const size_t offset = k_offset + kr;
              const int8_t raw_1 = (k[offset >> 2] >> ((offset & 3) * 2)) & 0x3;
              ksum += sign_extend_int2(raw_1);
              u2_1 = static_cast<uint8_t>(raw_1 ^ 0x2);
            } else if (kc_idx + kr < k4) {
              u2_1 = 2;
            }
            if (kc_idx + 2 * kr < kc) {
              const size_t offset = k_offset + 2 * kr;
              const int8_t raw_2 = (k[offset >> 2] >> ((offset & 3) * 2)) & 0x3;
              ksum += sign_extend_int2(raw_2);
              u2_2 = static_cast<uint8_t>(raw_2 ^ 0x2);
            } else if (kc_idx + 2 * kr < k4) {
              u2_2 = 2;
            }
            if (kc_idx + 3 * kr < kc) {
              const size_t offset = k_offset + 3 * kr;
              const int8_t raw_3 = (k[offset >> 2] >> ((offset & 3) * 2)) & 0x3;
              ksum += sign_extend_int2(raw_3);
              u2_3 = static_cast<uint8_t>(raw_3 ^ 0x2);
            } else if (kc_idx + 3 * kr < k4) {
              u2_3 = 2;
            }

            static_cast<uint8_t*>(packed_weights)[kr_block_offset] =
                u2_0 | (u2_1 << 2) | (u2_2 << 4) | (u2_3 << 6);
          }

          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          // kr * 4 crumbs
          packed_weights = static_cast<uint8_t*>(packed_weights) + kr;
        }
        packed_weights =
            static_cast<uint8_t*>(packed_weights) + (nr - nr_block_size) * kr;
      }
      packed_weights = reinterpret_cast<void*>(
          reinterpret_cast<uintptr_t>(packed_weights) + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * ((n_stride + 3) / 4);
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qd8_qc2w_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t k_stride,
                                  const void* k_ptr, const void* b_ptr,
                                  const void* scale, void* packed_weights,
                                  size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qd8_qc2w_packing_params* params =
      static_cast<const struct xnn_qd8_qc2w_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(params != nullptr);

  // row sums, weights, zero points, extra data
  const size_t skr = sr * kr;
  const size_t k4 = round_up_po2(kc, 4);
  const int32_t izp = static_cast<int32_t>(params->input_zero_point);
  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b =
          static_cast<unaligned_int32_t*>(packed_weights);
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = static_cast<int32_t*>(packed_weights) + nr;

      // Skip another nr for the float zero points
      for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
           ++nr_block_offset) {
        unaligned_store_f32(
            packed_weights,
            params->kernel_zero_point == nullptr
                ? 0.0f
                : params->kernel_zero_point[nr_block_start + nr_block_offset]);
        packed_weights = static_cast<float*>(packed_weights) + 1;
      }
      packed_weights =
          static_cast<float*>(packed_weights) + (nr - nr_block_size);

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 4);
           kr_block_start += kr * 4) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             ++nr_block_offset) {
          int32_t ksum = 0;

          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               ++kr_block_offset) {
            const size_t kc_idx =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + kr_block_offset + nr_block_offset * kr) &
                 (skr - 1));
            const size_t oc = nr_block_start + nr_block_offset;

            uint8_t u2_0 = 0, u2_1 = 0, u2_2 = 0, u2_3 = 0;

            if (kc_idx < kc) {
              const size_t k_element_offset = kc_idx * k_stride + oc;
              const int crumb_shift = (k_element_offset & 3) * 2;
              const int8_t raw_0 =
                  (k[k_element_offset >> 2] >> crumb_shift) & 0x3;
              ksum += sign_extend_int2(raw_0);
              u2_0 = static_cast<uint8_t>(raw_0 ^ 0x2);
            } else if (kc_idx < k4) {
              u2_0 = 2;
            }
            if (kc_idx + kr < kc) {
              const size_t k_element_offset = (kc_idx + kr) * k_stride + oc;
              const int crumb_shift = (k_element_offset & 3) * 2;
              const int8_t raw_1 =
                  (k[k_element_offset >> 2] >> crumb_shift) & 0x3;
              ksum += sign_extend_int2(raw_1);
              u2_1 = static_cast<uint8_t>(raw_1 ^ 0x2);
            } else if (kc_idx + kr < k4) {
              u2_1 = 2;
            }
            if (kc_idx + 2 * kr < kc) {
              const size_t k_element_offset = (kc_idx + 2 * kr) * k_stride + oc;
              const int crumb_shift = (k_element_offset & 3) * 2;
              const int8_t raw_2 =
                  (k[k_element_offset >> 2] >> crumb_shift) & 0x3;
              ksum += sign_extend_int2(raw_2);
              u2_2 = static_cast<uint8_t>(raw_2 ^ 0x2);
            } else if (kc_idx + 2 * kr < k4) {
              u2_2 = 2;
            }
            if (kc_idx + 3 * kr < kc) {
              const size_t k_element_offset = (kc_idx + 3 * kr) * k_stride + oc;
              const int crumb_shift = (k_element_offset & 3) * 2;
              const int8_t raw_3 =
                  (k[k_element_offset >> 2] >> crumb_shift) & 0x3;
              ksum += sign_extend_int2(raw_3);
              u2_3 = static_cast<uint8_t>(raw_3 ^ 0x2);
            } else if (kc_idx + 3 * kr < k4) {
              u2_3 = 2;
            }

            static_cast<uint8_t*>(packed_weights)[kr_block_offset] =
                u2_0 | (u2_1 << 2) | (u2_2 << 4) | (u2_3 << 6);
          }

          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          // kr * 4 crumbs
          packed_weights = static_cast<uint8_t*>(packed_weights) + kr;
        }
        packed_weights = static_cast<uint8_t*>(packed_weights) +
                         (nr - nr_block_size) * kr;  // skip NR remainder
      }
      packed_weights = reinterpret_cast<void*>(
          reinterpret_cast<uintptr_t>(packed_weights) + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * kc;  // kc * 4 crumbs
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

namespace {

// Packs the weights so as to minimize register usage in kernels.
// For example:
// 0 1
// 2 3
// 4 5
// 6 7
// 8 9
// A B
// C D
// E F
//
// is packed for a Mx8c4 microkernel as:
// (row sums) 1 5 9 13 17 21 2 29 | (packed weights) 08 19 00 00 | 2A 3B 00 00 |
// 4C 5D 00 | 6E 7F 00 00 The row sums are packed first. In contrast to planar
// packing which packs the weights from the same channel side by side, so
// position + kr. The register bytes parameter is needed so that we know the
// offset between each weight's load.
void xnn_pack_qs8_qc4w_gemm_goi_w_non_planar(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, size_t register_bytes, const uint8_t* k, const int32_t* b,
    const float* scale, void* packed_weights, size_t extra_bytes,
    uint32_t input_zero_point, uint32_t kernel_zero_point) {
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(kernel_zero_point == 8 || kernel_zero_point == 0);

  const size_t skr = sr * kr;
  int row_offset = register_bytes / kr;
  do {
    size_t nr_block_start = 0;
    do {
      size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      if (b) {
        for (size_t i = 0; i < nr_block_size; ++i) {
          packed_b[i] = b[nr_block_start + i] * 16;
        }
      } else {
        std::fill_n(packed_b, nr_block_size, 0);
      }
      packed_weights = (int32_t*)packed_weights + nr;

      size_t num_k_blocks = round_up_po2(kc, skr * 1);
      for (size_t kr_block_start = 0; kr_block_start < num_k_blocks;
           kr_block_start += kr * 1) {
        void* pw = packed_weights;
        for (size_t nr_block_offset_ = 0; nr_block_offset_ < nr_block_size;
             nr_block_offset_ += row_offset * 2) {
          for (size_t inner_nr_block_offset = 0;
               inner_nr_block_offset < row_offset; inner_nr_block_offset += 1) {
            size_t actual_nr_block_offset =
                inner_nr_block_offset + nr_block_offset_;
            int32_t ksum_lo = 0;
            int32_t ksum_hi = 0;
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + actual_nr_block_offset * kr) & (skr - 1));
            for (size_t kr_block_offset = 0; kr_block_offset < kr;
                 kr_block_offset++) {
              const size_t kc_idx = kc_begin + kr_block_offset;
              const size_t k_offset =
                  (nr_block_start + actual_nr_block_offset) * n_stride + kc_idx;
              const size_t kh_offset =
                  (nr_block_start + actual_nr_block_offset + row_offset) *
                      n_stride +
                  kc_idx;
              if (kernel_zero_point == 0) {
                int8_t kv_lo = 0;
                if ((nr_block_start + actual_nr_block_offset) < nc) {
                  if (kc_idx < kc) {
                    kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                            : (k[k_offset >> 1] & 0xF));
                  }
                }
                int8_t kv_hi = 0;
                if ((nr_block_start + actual_nr_block_offset + row_offset) <
                    nc) {
                  if (kc_idx < kc) {
                    kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                             : (k[kh_offset >> 1] & 0xF));
                  }
                }
                // Pack and flip the sign bit.
                const int8_t kv = (kv_lo | (kv_hi << 4));
                kv_lo = sign_extend_int4(kv_lo);
                kv_hi = sign_extend_int4(kv_hi);
                ksum_lo += kv_lo;
                ksum_hi += kv_hi;
                ((uint8_t*)pw)[kr_block_offset] = kv;
              } else {
                uint8_t kv_lo = kernel_zero_point;
                if ((nr_block_start + actual_nr_block_offset) < nc) {
                  if (kc_idx < kc) {
                    kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                            : (k[k_offset >> 1] & 0xF));
                  }
                }
                uint8_t kv_hi = kernel_zero_point;
                if ((nr_block_start + actual_nr_block_offset + row_offset) <
                    nc) {
                  if (kc_idx < kc) {
                    kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                             : (k[kh_offset >> 1] & 0xF));
                  }
                }
                // Pack and flip the sign bit.
                const uint8_t kv = (kv_lo | (kv_hi << 4)) ^ 0x88;
                ksum_lo += kv_lo - kernel_zero_point;
                ksum_hi += kv_hi - kernel_zero_point;
                ((uint8_t*)pw)[kr_block_offset] = kv;
              }
            }
            packed_b[actual_nr_block_offset] =
                packed_b[actual_nr_block_offset] -
                ksum_lo * input_zero_point * 16;
            packed_b[actual_nr_block_offset + row_offset] =
                packed_b[actual_nr_block_offset + row_offset] -
                ksum_hi * input_zero_point * 16;
            pw = (uint8_t*)pw + kr;  // kr * 2 nibbles
          }
        }
        packed_weights =
            (uint8_t*)packed_weights + nr * kr / 2;  // skip NR remainder
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * ((n_stride + 1) / 2);
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

}  // namespace

void xnn_pack_qs8_qc4w_gemm_goi_w_non_planar_scalar(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  xnn_pack_qs8_qc4w_gemm_goi_w_non_planar(
      g, nc, kc, nr, kr, sr, n_stride,
      /*register_bytes=*/1, k, b, scale, packed_weights, extra_bytes,
      params->input_zero_point, params->kernel_zero_point);
}

void xnn_pack_qs8_qc4w_gemm_goi_w_non_planar_aarch64(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  xnn_pack_qs8_qc4w_gemm_goi_w_non_planar(
      g, nc, kc, nr, kr, sr, n_stride,
      /*register_bytes=*/16, k, b, scale, packed_weights, extra_bytes,
      params->input_zero_point, params->kernel_zero_point);
}

void xnn_pack_qs8_qc4w_gemm_goi_w_non_planar_avx512(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  xnn_pack_qs8_qc4w_gemm_goi_w_non_planar(
      g, nc, kc, nr, kr, sr, n_stride,
      /*register_bytes=*/64, k, b, scale, packed_weights, extra_bytes,
      params->input_zero_point, params->kernel_zero_point);
}

void xnn_pack_qs8_to_qu8_qc4w_gemm_goi_w_non_planar_avx512(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  uint32_t input_zero_point = (int32_t)params->input_zero_point + 0x80;
  xnn_pack_qs8_qc4w_gemm_goi_w_non_planar(
      g, nc, kc, nr, kr, sr, n_stride,
      /*register_bytes=*/64, k, b, scale, packed_weights, extra_bytes,
      input_zero_point, params->kernel_zero_point);
}

// Same as qc4w but unsigned 4 bit output
// Applies kv ^ 0x88 to convert int4 to uint4
// Does not multiply bias by 16
static void pack_qs8_qc4uw_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                      size_t kr, size_t sr, size_t n_stride,
                                      const uint8_t* k, const int32_t* b,
                                      const float* scale, void* packed_weights,
                                      size_t extra_bytes, uint32_t izp,
                                      uint32_t kernel_zero_point) {
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(kernel_zero_point == 8 || kernel_zero_point == 0);

  const size_t skr = sr * kr;
  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 2);
           kr_block_start += kr * 2) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          int32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            // Rows are n_stride nibbles, which is even so rows are byte
            // aligned.  When kc is odd the padding nibble is ignored.
            const size_t k_offset =
                (nr_block_start + nr_block_offset) * n_stride + kc_idx;
            const size_t kh_offset = k_offset + kr;
            if (kernel_zero_point == 0) {
              int8_t kv_lo = 0;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              int8_t kv_hi = 0;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              const int8_t kv = (kv_lo | (kv_hi << 4));
              kv_lo = sign_extend_int4(kv_lo);
              kv_hi = sign_extend_int4(kv_hi);
              ksum += kv_lo + kv_hi;
              ((int8_t*)packed_weights)[kr_block_offset] =
                  kv ^ 0x88;  // Convert to uint4
            } else {
              uint8_t kv_lo = kernel_zero_point;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              uint8_t kv_hi = kernel_zero_point;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              const uint8_t kv = (kv_lo | (kv_hi << 4)) ^ 0x88;
              ksum += kv_lo + kv_hi -
                      2 * kernel_zero_point;  // subtract 2 zero points
              ((uint8_t*)packed_weights)[kr_block_offset] =
                  kv ^ 0x88;  // Convert to uint4
            }
          }
          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          packed_weights = (uint8_t*)packed_weights + kr;  // kr * 2 nibbles
        }
        packed_weights = (uint8_t*)packed_weights +
                         (nr - nr_block_size) * kr;  // skip NR remainder
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * ((n_stride + 1) / 2);  // n_stride nibbles per row -> bytes
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

// For qd8_qc4w madd
void xnn_pack_qs8_qc4uw_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                   size_t kr, size_t sr, size_t n_stride,
                                   const void* k_ptr, const void* b_ptr,
                                   const void* scale_ptr, void* packed_weights,
                                   size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  pack_qs8_qc4uw_gemm_goi_w(
      g, nc, kc, nr, kr, sr, n_stride, k, b, scale, packed_weights, extra_bytes,
      params->input_zero_point, params->kernel_zero_point);
}

// For qs8_qc4w madd
void xnn_pack_qs8_to_qu8_qc4uw_gemm_goi_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t n_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  pack_qs8_qc4uw_gemm_goi_w(
      g, nc, kc, nr, kr, sr, n_stride, k, b, scale, packed_weights, extra_bytes,
      params->input_zero_point + 0x80, params->kernel_zero_point);
}

void xnn_pack_qs8_qb4w_gemm_goi_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t bl,  // blocksize
    size_t n_stride,
    const void* k_ptr,  // kernel
    const void* bias, const void* scale_ptr, void* packed_weights,
    size_t extra_bytes_bl,  // extra bytes per block
    size_t extra_bytes_n,   // extra bytes per n
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const xnn_bfloat16* scale = static_cast<const xnn_bfloat16*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(params != nullptr);
  assert(params->kernel_zero_point == 8 || params->kernel_zero_point == 0);
  assert(bias == nullptr);  // Not used here. Must be updated outside.

  const size_t skr = sr * kr;

  // Constraints for blocksize
  // These need to be reevaluated in the future.
  assert(bl != 0);
  assert(round_up_po2(kc, skr) % bl ==
         0);              // must be round number of blocks inside a column
  assert(bl % skr == 0);  // must be round number of kr * sr
  assert(bl <= round_up_po2(kc, skr));  // must not be larger than K
  assert(2 * skr <=
         bl);  // must be at least two skr to avoid back-to-back extra_bytes

  const size_t num_blocks = round_up_po2(kc, skr) / bl;
  const int32_t izp = (int32_t)params->input_zero_point;
  const uint32_t kernel_zero_point = (uint32_t)params->kernel_zero_point;

  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      float* packed_b = (float*)packed_weights;
      std::fill_n(packed_b, nr, 0.0f);
      packed_weights = (float*)packed_weights + nr;

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 2);
           kr_block_start += kr * 2) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          int32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const size_t k_offset =
                (nr_block_start + nr_block_offset) * n_stride + kc_idx;
            const size_t kh_offset = k_offset + kr;
            if (kernel_zero_point == 0) {
              int8_t kv_lo = 0;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              int8_t kv_hi = 0;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              const int8_t kv = (kv_lo | (kv_hi << 4));
              kv_lo = sign_extend_int4(kv_lo);
              kv_hi = sign_extend_int4(kv_hi);
              ksum += kv_lo + kv_hi;
              ((int8_t*)packed_weights)[kr_block_offset] = kv;
            } else {
              uint8_t kv_lo = 8;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              uint8_t kv_hi = 8;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              ksum += kv_lo + kv_hi - 16;  // subtract 2 zero points (8)
              const uint8_t kv = (kv_lo | (kv_hi << 4)) ^ 0x88;
              ((uint8_t*)packed_weights)[kr_block_offset] = kv;
            }
          }

          size_t block_index = kr_block_start / bl;
          size_t scale_index =
              (nr_block_start + nr_block_offset) * num_blocks + block_index;
          unaligned_indexed_store_f32(
              packed_b, nr_block_offset,
              unaligned_indexed_load_f32(packed_b, nr_block_offset) -
                  (float)ksum * izp *
                      xnn_bfloat16_to_float(scale[scale_index]));
          packed_weights = (uint8_t*)packed_weights + kr;  // kr * 2 nibbles
        }
        if (((2 * kr) + kr_block_start) % bl == 0) {
          packed_weights = (void*)((uintptr_t)packed_weights + extra_bytes_bl);
        }

        packed_weights = (uint8_t*)packed_weights +
                         (nr - nr_block_size) * kr;  // skip NR remainder
      }
      packed_weights = (void*)((uintptr_t)packed_weights + extra_bytes_n);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * ((n_stride + 1) / 2);  // n_stride nibbles per row -> bytes
  } while (--g != 0);
}

void xnn_pack_qs8_qb4w_gemm_gio_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t k_stride,
    size_t bl,          // block size
    const void* k_ptr,  // kernel
    const void* bias,
    const void* scale_ptr,  // block scales (bf16 format)
    void* packed_weights,
    size_t extra_bytes_bl,  // extra bytes per block
    size_t extra_bytes_n,   // extra bytes per n
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const xnn_bfloat16* scale = static_cast<const xnn_bfloat16*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(params != nullptr);
  assert(params->kernel_zero_point == 8);
  assert(bias == nullptr);  // Not used here. Must be updated outside.

  const size_t skr = sr * kr;

  // Constraints for blocksize
  // These need to be reevaluated in the future.
  assert(bl != 0);
  assert(round_up_po2(kc, skr) % bl ==
         0);              // must be round number of blocks inside a column
  assert(bl % skr == 0);  // must be round number of kr * sr
  assert(bl <= round_up_po2(kc, skr));  // must not be larger than K
  assert(2 * skr <=
         bl);  // must be at least two skr to avoid back-to-back extra_bytes

  const size_t num_blocks = round_up_po2(kc, skr) / bl;
  const int32_t izp = (int32_t)params->input_zero_point;

  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      int32_t* packed_b = (int32_t*)packed_weights;
      std::fill_n(packed_b, nr, 0);
      packed_weights = (float*)packed_weights + nr;

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 2);
           kr_block_start += kr * 2) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          int32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const size_t k_offset =
                (nr_block_start + nr_block_offset + kc_idx * k_stride);
            const size_t kh_offset = k_offset + (kr * k_stride);
            uint8_t kv_lo = 8;
            if (kc_idx < kc) {
              kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                      : (k[k_offset >> 1] & 0xF));
            }
            uint8_t kv_hi = 8;
            if ((kc_idx + kr) < kc) {
              kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                       : (k[kh_offset >> 1] & 0xF));
            }
            ksum += kv_lo + kv_hi - 16;  // subtract 2 zero points (8)
            const uint8_t kv = (kv_lo | (kv_hi << 4)) ^ 0x88;
            ((uint8_t*)packed_weights)[kr_block_offset] = kv;
          }

          size_t block_index = kr_block_start / bl;
          size_t scale_index =
              (nr_block_start + nr_block_offset) * num_blocks + block_index;
          unaligned_indexed_store_f32(
              packed_b, nr_block_offset,
              unaligned_indexed_load_f32(packed_b, nr_block_offset) -
                  (float)ksum * izp *
                      xnn_bfloat16_to_float(scale[scale_index]));
          packed_weights = (uint8_t*)packed_weights + kr;  // kr * 2 nibbles
        }
        if (((2 * kr) + kr_block_start) % bl == 0) {
          packed_weights = (void*)((uintptr_t)packed_weights + extra_bytes_bl);
        }

        packed_weights = (uint8_t*)packed_weights +
                         (nr - nr_block_size) * kr;  // skip NR remainder
      }
      packed_weights = (void*)((uintptr_t)packed_weights + extra_bytes_n);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * kc;  // kc * 2 nibbles
  } while (--g != 0);
}

void xnn_pack_qs8_qc4w_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t k_stride,
                                  const void* k_ptr, const void* b_ptr,
                                  const void* scale, void* packed_weights,
                                  size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(params != nullptr);
  assert(params->kernel_zero_point == 8 || params->kernel_zero_point == 0);

  const size_t skr = sr * kr;
  const uint32_t izp = (uint32_t)params->input_zero_point;
  const uint32_t kernel_zero_point = (uint32_t)params->kernel_zero_point;
  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      if (b) {
        for (size_t i = 0; i < nr_block_size; ++i) {
          packed_b[i] = b[nr_block_start + i] * 16;
        }
      } else {
        std::fill_n(packed_b, nr_block_size, 0);
      }
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 2);
           kr_block_start += kr * 2) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          int32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const size_t k_offset =
                kc_idx * k_stride + (nr_block_start + nr_block_offset);
            const size_t kh_offset =
                (kc_idx + kr) * k_stride + (nr_block_start + nr_block_offset);
            if (kernel_zero_point == 0) {
              int8_t kv_lo = 0;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              int8_t kv_hi = 0;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              const int8_t kv = (kv_lo | (kv_hi << 4));
              kv_lo = sign_extend_int4(kv_lo);
              kv_hi = sign_extend_int4(kv_hi);
              ksum += kv_lo + kv_hi;
              ((int8_t*)packed_weights)[kr_block_offset] = kv;
            } else {
              uint8_t kv_lo = kernel_zero_point;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              uint8_t kv_hi = kernel_zero_point;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              ksum += kv_lo + kv_hi -
                      2 * kernel_zero_point;  // subtract 2 zero points
              const uint8_t kv = (kv_lo | (kv_hi << 4)) ^ 0x88;
              ((uint8_t*)packed_weights)[kr_block_offset] = kv;
            }
          }
          packed_b[nr_block_offset] =
              packed_b[nr_block_offset] - ksum * izp * 16;
          packed_weights = (uint8_t*)packed_weights + kr;  // kr * 2 nibbles
        }
        packed_weights = (uint8_t*)packed_weights +
                         (nr - nr_block_size) * kr;  // skip NR remainder
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * kc;  // kc * 2 nibbles
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

// Same as qc4w but unsigned 4 bit output
// Applies kv ^ 0x88 to convert int4 to uint4
// Does not multiply bias by 16
static void pack_qs8_qc4uw_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                      size_t kr, size_t sr, size_t k_stride,
                                      const uint8_t* k, const int32_t* b,
                                      const float* scale, void* packed_weights,
                                      size_t extra_bytes, uint32_t izp,
                                      uint32_t kernel_zero_point) {
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr >= sr);
  assert(kr >= 1 && kr <= 16);
  assert(sr >= 1 && sr <= 16);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(kernel_zero_point == 8 || kernel_zero_point == 0);

  const size_t skr = sr * kr;
  do {
    size_t nr_block_start = 0;
    do {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0;
           kr_block_start < round_up_po2(kc, skr * 2);
           kr_block_start += kr * 2) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          int32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const size_t k_offset =
                kc_idx * k_stride + (nr_block_start + nr_block_offset);
            const size_t kh_offset =
                (kc_idx + kr) * k_stride + (nr_block_start + nr_block_offset);
            if (kernel_zero_point == 0) {
              int8_t kv_lo = 0;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              int8_t kv_hi = 0;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              const int8_t kv = (kv_lo | (kv_hi << 4));
              kv_lo = sign_extend_int4(kv_lo);
              kv_hi = sign_extend_int4(kv_hi);
              ksum += kv_lo + kv_hi;
              ((int8_t*)packed_weights)[kr_block_offset] =
                  kv ^ 0x88;  // Convert to uint4
            } else {
              uint8_t kv_lo = kernel_zero_point;
              if (kc_idx < kc) {
                kv_lo = ((k_offset & 1) ? (k[k_offset >> 1] >> 4)
                                        : (k[k_offset >> 1] & 0xF));
              }
              uint8_t kv_hi = kernel_zero_point;
              if ((kc_idx + kr) < kc) {
                kv_hi = ((kh_offset & 1) ? (k[kh_offset >> 1] >> 4)
                                         : (k[kh_offset >> 1] & 0xF));
              }
              ksum += kv_lo + kv_hi -
                      2 * kernel_zero_point;  // subtract 2 zero points
              const uint8_t kv = (kv_lo | (kv_hi << 4)) ^ 0x88;
              ((uint8_t*)packed_weights)[kr_block_offset] =
                  kv ^ 0x88;  // Convert to uint4
            }
          }
          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          packed_weights = (uint8_t*)packed_weights + kr;  // kr * 2 nibbles
        }
        packed_weights = (uint8_t*)packed_weights +
                         (nr - nr_block_size) * kr;  // skip NR remainder
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
      nr_block_start += nr;
    } while (nr_block_start < nc);
    k += nc * kc;  // kc * 2 nibbles
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qs8_qc4uw_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                   size_t kr, size_t sr, size_t k_stride,
                                   const void* k_ptr, const void* b_ptr,
                                   const void* scale_ptr, void* packed_weights,
                                   size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  pack_qs8_qc4uw_gemm_gio_w(
      g, nc, kc, nr, kr, sr, k_stride, k, b, scale, packed_weights, extra_bytes,
      params->input_zero_point, params->kernel_zero_point);
}
// For qs8_qc4w madd
void xnn_pack_qs8_to_qu8_qc4uw_gemm_gio_w(
    size_t g, size_t nc, size_t kc, size_t nr, size_t kr, size_t sr,
    size_t k_stride, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_qc4w_packing_params* params =
      static_cast<const struct xnn_qs8_qc4w_packing_params*>(params_ptr);
  assert(params != nullptr);
  pack_qs8_qc4uw_gemm_gio_w(
      g, nc, kc, nr, kr, sr, k_stride, k, b, scale, packed_weights, extra_bytes,
      params->input_zero_point + 0x80, params->kernel_zero_point);
}
void xnn_pack_f32_qs8w_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t n_stride,
                                  const void* k_ptr, const void* bias_ptr,
                                  const void* scale, void* packed_weights,
                                  size_t extra_bytes, const void* params) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const float* bias = static_cast<const float*>(bias_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const int32_t* b = (const int32_t*)bias;
  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          int8_t* end = (int8_t*)packed_weights + kr;
          if (kc_begin < kc_end) {
            std::copy_n(
                &k[(nr_block_start + nr_block_offset) * n_stride + kc_begin],
                kc_end - kc_begin, (int8_t*)packed_weights);
            packed_weights = (int8_t*)packed_weights + kc_end - kc_begin;
          }
          std::fill((int8_t*)packed_weights, end, INT8_C(0));
          packed_weights = end;
        }
        packed_weights = (int8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * n_stride;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

// qs4 packs 2 columns into 2 rows.
// kc can be odd.  assume k values in a row are padded to a byte boundary
void xnn_pack_f32_qc4w_gemm_goi_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t n_stride,
                                  const void* k,  // 4 bit values
                                  const void* bias_ptr, const void* scale,
                                  void* packed_weights, size_t extra_bytes,
                                  const void* params) {
  const float* bias = static_cast<const float*>(bias_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  kc = (kc + 1) >> 1;
  n_stride = (n_stride + 1) >> 1;
  const int32_t* b = (const int32_t*)bias;
  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          const size_t kc_end = std::min(kc, kc_begin + kr);
          uint8_t* end = (uint8_t*)packed_weights + kr;
          if (kc_begin < kc_end) {
            std::copy_n(&((const uint8_t*)
                              k)[(nr_block_start + nr_block_offset) * n_stride +
                                 kc_begin],
                        kc_end - kc_begin, (uint8_t*)packed_weights);
            packed_weights = (uint8_t*)packed_weights + kc_end - kc_begin;
          }
          std::fill((uint8_t*)packed_weights, end, UINT8_C(0));
          packed_weights = end;
        }
        packed_weights = (uint8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k = (const uint8_t*)k + nc * n_stride;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f32_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                             size_t kr, size_t sr, size_t k_stride,
                             const void* k_ptr, const void* b_ptr,
                             const void* scale, void* packed_weights_ptr,
                             size_t extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      // Special case for trivial packings.
      if (skr == 1) {
        for (size_t kr_block_start = 0; kr_block_start < kc; kr_block_start++) {
          const size_t kc_idx = round_down_po2(kr_block_start, skr);
          if (kc_idx < kc) {
            std::copy_n(&k[kc_idx * k_stride + nr_block_start], nr_block_size,
                        packed_weights);
          }
          packed_weights += nr;
        }

      } else {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            for (size_t kr_block_offset = 0; kr_block_offset < kr;
                 kr_block_offset++) {
              const size_t kc_idx = kc_begin + kr_block_offset;
              packed_weights[kr_block_offset] =
                  kc_idx < kc
                      ? k[kc_idx * k_stride + nr_block_start + nr_block_offset]
                      : 0.0f;
            }
            packed_weights += kr;
          }
          packed_weights += (nr - nr_block_size) * kr;
        }
      }
      packed_weights = (float*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * kc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_bf16_f32_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t k_stride,
                                  const void* k_ptr, const void* b_ptr,
                                  const void* scale, void* packed_weights,
                                  size_t extra_bytes, const void* params) {
  const xnn_bfloat16* k = static_cast<const xnn_bfloat16*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, (float*)packed_weights);
      packed_weights = (float*)packed_weights + nr;

      // Special case for trivial packings.
      if (skr == 1) {
        for (size_t kr_block_start = 0; kr_block_start < kc; kr_block_start++) {
          const size_t kc_idx = round_down_po2(kr_block_start, skr);
          if (kc_idx < kc) {
            std::copy_n(&k[kc_idx * k_stride + nr_block_start], nr_block_size,
                        (xnn_bfloat16*)packed_weights);
          }
          packed_weights = (xnn_bfloat16*)packed_weights + nr;
        }

      } else {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            for (size_t kr_block_offset = 0; kr_block_offset < kr;
                 kr_block_offset++) {
              const size_t kc_idx = kc_begin + kr_block_offset;
              ((xnn_bfloat16*)packed_weights)[kr_block_offset] =
                  kc_idx < kc
                      ? k[kc_idx * k_stride + nr_block_start + nr_block_offset]
                      : static_cast<xnn_bfloat16>(0.0f);
            }
            packed_weights = (xnn_bfloat16*)packed_weights + kr;
          }
          packed_weights =
              (xnn_bfloat16*)packed_weights + (nr - nr_block_size) * kr;
        }
      }
      packed_weights = (float*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * kc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f16_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                             size_t kr, size_t sr, size_t k_stride,
                             const void* k_ptr, const void* b_ptr,
                             const void* scale, void* packed_weights_ptr,
                             size_t extra_bytes, const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      // Special case for trivial packings.
      if (skr == 1) {
        for (size_t kr_block_start = 0; kr_block_start < kc; kr_block_start++) {
          const size_t kc_idx = round_down_po2(kr_block_start, skr);
          if (kc_idx < kc) {
            std::copy_n(&k[kc_idx * k_stride + nr_block_start], nr_block_size,
                        packed_weights);
          }
          packed_weights += nr;
        }

      } else {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            for (size_t kr_block_offset = 0; kr_block_offset < kr;
                 kr_block_offset++) {
              const size_t kc_idx = kc_begin + kr_block_offset;
              packed_weights[kr_block_offset] =
                  kc_idx < kc
                      ? k[kc_idx * k_stride + nr_block_start + nr_block_offset]
                      : UINT16_C(0);
            }
            packed_weights += kr;
          }
          packed_weights += (nr - nr_block_size) * kr;
        }
      }
      packed_weights = (uint16_t*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * kc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f32_to_f16_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                    size_t kr, size_t sr, size_t k_stride,
                                    const void* k_ptr, const void* b_ptr,
                                    const void* scale, void* packed_weights_ptr,
                                    size_t extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            packed_weights[kr_block_offset] =
                kc_idx < kc
                    ? k[kc_idx * k_stride + nr_block_start + nr_block_offset]
                    : 0.0f;
          }
          packed_weights += kr;
        }
        packed_weights += (nr - nr_block_size) * kr;
      }
      packed_weights = (xnn_float16*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * kc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qu8_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                             size_t kr, size_t sr, size_t k_stride,
                             const void* k_ptr, const void* b_ptr,
                             const void* scale, void* packed_weights,
                             size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qu8_packing_params* params =
      static_cast<const struct xnn_qu8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const int32_t izp = (int32_t)params->input_zero_point;
  const int32_t bzp = (int32_t)kc * izp * (int32_t)params->kernel_zero_point;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b, bzp);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          int32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            if (kc_idx < kc) {
              const uint8_t kv =
                  k[kc_idx * k_stride + (nr_block_start + nr_block_offset)];
              ksum += (int32_t)kv;
              ((uint8_t*)packed_weights)[kr_block_offset] = kv;
            } else {
              ((uint8_t*)packed_weights)[kr_block_offset] =
                  params->kernel_zero_point;
            }
          }
          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          packed_weights = (uint8_t*)packed_weights + kr;
        }
        packed_weights = (uint8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * kc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qs8_to_qu8_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                    size_t kr, size_t sr, size_t k_stride,
                                    const void* k_ptr, const void* b_ptr,
                                    const void* scale, void* packed_weights,
                                    size_t extra_bytes,
                                    const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const uint32_t izp = (uint32_t)params->input_zero_point + 128;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (uint32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          uint32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const int8_t kv =
                kc_idx < kc
                    ? k[kc_idx * k_stride + (nr_block_start + nr_block_offset)]
                    : INT8_C(0);
            ksum += (uint32_t)kv;
            ((int8_t*)packed_weights)[kr_block_offset] = kv;
          }
          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          packed_weights = (int8_t*)packed_weights + kr;
        }
        packed_weights = (int8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * kc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qs8_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                             size_t kr, size_t sr, size_t k_stride,
                             const void* k_ptr, const void* b_ptr,
                             const void* scale, void* packed_weights,
                             size_t extra_bytes, const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const uint32_t izp = (uint32_t)params->input_zero_point;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (uint32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          uint32_t ksum = 0;
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const int8_t kv =
                kc_idx < kc
                    ? k[kc_idx * k_stride + (nr_block_start + nr_block_offset)]
                    : INT8_C(0);
            ksum += (uint32_t)kv;
            ((int8_t*)packed_weights)[kr_block_offset] = kv;
          }
          packed_b[nr_block_offset] = packed_b[nr_block_offset] - ksum * izp;
          packed_weights = (int8_t*)packed_weights + kr;
        }
        packed_weights = (int8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * kc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

static void pack_weights_and_biases(
    uint32_t flags,                                 //
    const struct xnn_gemm_config* gemm_config,      //
    size_t input_channels,                          //
    size_t output_channels,                         //
    size_t groups,                                  //
    size_t unused_block_size,                       //
    size_t weights_stride,                          //
    xnn_packw_gemm_gio_ukernel_fn pack_gemm_gio_w,  //
    xnn_packw_gemm_goi_ukernel_fn pack_gemm_goi_w,  //
    const void* accumulator_init,                   //
    const void* weights,                            //
    xnn_init_scale_params_fn init_extra_data0_fn,   //
    const void* extra_data0,                        //
    size_t extra_data0_element_size,                //
    xnn_init_scale_params_fn init_extra_data1_fn,   //
    const void* extra_data1,                        //
    size_t extra_data1_element_size,                //
    void* packed_weights_ptr,                       //
    size_t extra_bytes,                             //
    const void* params) {
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const size_t n_stride = round_up(output_channels, nr);
  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    pack_gemm_gio_w(groups, output_channels, input_channels, nr, kr, sr,
                    output_channels, weights, accumulator_init,
                    /*scale=*/nullptr, packed_weights_ptr, nr * extra_bytes,
                    params);
  } else {
    const size_t n_stride =
        (pack_gemm_goi_w == xnn_pack_qs8_qc4w_gemm_goi_w ||
         pack_gemm_goi_w == xnn_pack_qs8_to_qu8_qc4w_gemm_goi_w)
            ? round_up_po2(input_channels, 2)
            : ((pack_gemm_goi_w == xnn_pack_qs8_qc2w_gemm_goi_w ||
                pack_gemm_goi_w == xnn_pack_qs8_to_qu8_qc2w_gemm_goi_w)
                   ? round_up_po2(input_channels, 4)
                   : input_channels);
    pack_gemm_goi_w(groups, output_channels, input_channels, nr, kr, sr,
                    n_stride, weights, accumulator_init,
                    /*scale=*/nullptr, packed_weights_ptr, nr * extra_bytes,
                    params);
  }
  if (extra_data1 != nullptr) {
    assert(init_extra_data1_fn != nullptr);

    for (size_t group = 0; group < groups; group++) {
      void* packed_group_ptr = (void*)((char*)packed_weights_ptr +
                                       group * n_stride * weights_stride);
      void* weights = (void*)((uintptr_t)packed_group_ptr +
                              nr * (weights_stride - extra_bytes));
      void* extra_data_ptr =
          (void*)((uintptr_t)extra_data1 +
                  extra_data1_element_size * output_channels * group);
      init_extra_data1_fn(output_channels, nr, nr * weights_stride,
                          extra_data_ptr, weights);
    }
  }

  if (extra_data0 != nullptr) {
    assert(init_extra_data0_fn != nullptr);
    for (size_t group = 0; group < groups; group++) {
      void* packed_group_ptr = (void*)((char*)packed_weights_ptr +
                                       group * n_stride * weights_stride);
      void* weights = (void*)((uintptr_t)packed_group_ptr +
                              nr * (weights_stride - extra_bytes));
      if (extra_data1 != nullptr) {
        weights = (void*)((uintptr_t)weights + nr * sizeof(float));
      }
      void* extra_data_ptr =
          (void*)((uintptr_t)extra_data0 +
                  extra_data0_element_size * output_channels * group);
      init_extra_data0_fn(output_channels, nr, nr * weights_stride,
                          extra_data_ptr, weights);
    }
  }
}

size_t xnn_packed_stride_qs8_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t unused_k,
    size_t unused_block_size, size_t k_stride, size_t extra_bytes) {
  const size_t bias_element_size = sizeof(int32_t);
  const size_t log2_filter_element_size = XNN_LOG2_SIZEOF_INT8_T;
  return (k_stride << log2_filter_element_size) + bias_element_size +
         extra_bytes;
}

void xnn_pack_qs8_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t unused_k_stride,
    const void* accumulator_init, const void* weights,
    xnn_init_scale_params_fn init_extra_data0_fn, const void* extra_data0,
    size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const size_t packed_k_stride = round_up_po2(input_channels, kr * sr);
  const size_t extra_bytes =
      extra_data0_element_size + extra_data1_element_size;
  const size_t weights_stride = xnn_packed_stride_qs8_weights_and_biases(
      gemm_config, input_channels, unused_block_size, packed_k_stride,
      extra_bytes);
  return pack_weights_and_biases(
      flags, gemm_config, input_channels, output_channels, groups,
      unused_block_size, weights_stride, xnn_pack_qs8_gemm_gio_w,
      xnn_pack_qs8_gemm_goi_w, accumulator_init, weights, init_extra_data0_fn,
      extra_data0, extra_data0_element_size, init_extra_data1_fn, extra_data1,
      extra_data1_element_size, packed_weights_ptr, extra_bytes, params);
}

size_t xnn_packed_stride_qs4_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t unused_k,
    size_t unused_block_size, size_t k_stride, size_t extra_bytes) {
  const size_t bias_element_size = sizeof(int32_t);
  const size_t log2_filter_element_size = XNN_LOG2_SIZEOF_INT8_T;
  return (k_stride << log2_filter_element_size) + bias_element_size +
         extra_bytes;
}

void xnn_pack_qs4_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t unused_k_stride,
    const void* accumulator_init, const void* weights,
    xnn_init_scale_params_fn init_extra_data0_fn, const void* extra_data0,
    size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const uint32_t planes = gemm_config->planes;
  size_t k_stride = round_up_po2(input_channels, kr * sr * planes);
  k_stride = round_up_po2(k_stride, 2) >> 1;
  const size_t extra_bytes =
      extra_data0_element_size + extra_data1_element_size;
  const size_t weights_stride = xnn_packed_stride_qs8_weights_and_biases(
      gemm_config, input_channels, unused_block_size, k_stride, extra_bytes);
  return pack_weights_and_biases(
      flags, gemm_config, input_channels, output_channels, groups,
      unused_block_size, weights_stride, xnn_pack_qs8_qc4w_gemm_gio_w,
      xnn_pack_qs8_qc4w_gemm_goi_w, accumulator_init, weights,
      init_extra_data0_fn, extra_data0, extra_data0_element_size,
      init_extra_data1_fn, extra_data1, extra_data1_element_size,
      packed_weights_ptr, extra_bytes, params);
}

size_t xnn_packed_stride_qb4_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t k, size_t block_size,
    size_t k_stride, size_t extra_bytes) {
  const size_t planes = gemm_config->planes;
  size_t input_channels = round_up_po2(k, planes);

  size_t block_scale_bytes = 0;
  size_t num_blocks = 0;
  const bool block_wise = (block_size != 0);
  if (block_wise) {
    num_blocks = input_channels / block_size;
    block_scale_bytes += num_blocks * sizeof(uint16_t);
  }

  const size_t bias_element_size = sizeof(int32_t);
  const size_t log2_filter_element_size = XNN_LOG2_SIZEOF_INT8_T;
  return (k_stride << log2_filter_element_size) + bias_element_size +
         extra_bytes + block_scale_bytes;
}

void xnn_pack_qb4_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t block_size, size_t unused_k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const uint32_t planes = gemm_config->planes;
  size_t k_stride = round_up_po2(input_channels, kr * sr * planes);
  k_stride = round_up_po2(k_stride, 2) >> 1;

  const size_t extra_bytes_bl = sizeof(uint16_t);
  const size_t extra_bytes_n = sizeof(uint32_t);
  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    // In the transposed (GIO) layout the source kernel is
    // [input_channels][output_channels] nibbles, so the source row stride is
    // output_channels; `k_stride` above is the packed-output stride and would
    // read out of bounds here.
    xnn_pack_qs8_qb4w_gemm_gio_w(
        /*g=*/groups,
        /*nc=*/output_channels,
        /*kc=*/input_channels,
        /*nr=*/nr,
        /*kr=*/kr,
        /*sr=*/sr,
        /*k_stride=*/output_channels,
        /*bl=*/block_size,
        /*kernel=*/(const uint8_t*)weights,
        /*bias=*/nullptr,
        /*scale=*/(const xnn_bfloat16*)extra_data1,
        /*packed_weights=*/packed_weights_ptr,
        /*extra_bytes_bl=*/nr * extra_bytes_bl,
        /*extra_bytes_n=*/nr * extra_bytes_n,
        /*params*/ (const struct xnn_qs8_qc4w_packing_params*)params);
  } else {
    bool has_fast_packing_ukernel = gemm_config->pack_gemm_goi_bl != nullptr;
    xnn_packw_gemm_goi_bl_ukernel_fn pack_gemm_goi =
        has_fast_packing_ukernel ? gemm_config->pack_gemm_goi_bl
                                 : xnn_pack_qs8_qb4w_gemm_goi_w;
    // Fast Packing ukernel initializes scales and bias, so we pass in
    // bias to packing fn if we use the fast packing ukernel, nullptr otherwise
    pack_gemm_goi(
        /*g=*/groups,
        /*nc=*/output_channels,
        /*kc=*/input_channels,
        /*nr=*/nr,
        /*kr=*/kr,
        /*sr=*/sr,
        /*bl=*/block_size,
        /*n_stride=*/input_channels,
        /*kernel=*/(const uint8_t*)weights,
        /*bias=*/
        has_fast_packing_ukernel ? (const int32_t*)accumulator_init : nullptr,
        /*scale=*/(const xnn_bfloat16*)extra_data1,
        /*packed_weights=*/packed_weights_ptr,
        /*extra_bytes_bl=*/nr * extra_bytes_bl,
        /*extra_bytes_n=*/nr * extra_bytes_n,
        /*params*/ (const struct xnn_qs8_qc4w_packing_params*)params);
    if (has_fast_packing_ukernel) {
      // Fast Packing UKernel initializes scales and bias, so can early exit
      return;
    }
  }

  // fill in kernel scales
  const size_t num_blocks = input_channels / block_size;
  const size_t weights_stride = xnn_packed_stride_qb4_weights_and_biases(
      gemm_config, input_channels, block_size, k_stride, extra_bytes_n);
  void* weights_start =
      (void*)((uintptr_t)packed_weights_ptr +
              nr * (sizeof(float) + (block_size * sizeof(int8_t) / 2)));

  const size_t block_stride = /*weights*/ block_size / 2 + sizeof(uint16_t);
  xnn_init_blockwise_scale_bf16_params(
      output_channels, nr, nr * weights_stride,
      /*num_blocks=*/num_blocks,
      /*block_stride=*/gemm_config->nr * block_stride,
      (const xnn_bfloat16*)extra_data1, weights_start);

  // fill in bias if not null
  if (accumulator_init != nullptr) {
    weights_start = (void*)((uintptr_t)packed_weights_ptr +
                            gemm_config->nr * (weights_stride - sizeof(float)));
    xnn_init_qs8_qc8w_scale_fp32_params(
        output_channels, gemm_config->nr, gemm_config->nr * weights_stride,
        (const float*)accumulator_init, weights_start);
  }
}

size_t xnn_packed_stride_qu8_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t unused_k,
    size_t unused_block_size, size_t k_stride, size_t extra_bytes) {
  const size_t bias_element_size = sizeof(int32_t);
  const size_t log2_filter_element_size = XNN_LOG2_SIZEOF_INT8_T;
  return (k_stride << log2_filter_element_size) + bias_element_size +
         extra_bytes;
}

void xnn_pack_qu8_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t unused_k_stride,
    const void* accumulator_init, const void* weights,
    xnn_init_scale_params_fn init_extra_data0_fn, const void* extra_data0,
    size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const size_t packed_k_stride = round_up_po2(input_channels, kr * sr);
  const size_t extra_bytes =
      extra_data0_element_size + extra_data1_element_size;
  const size_t weights_stride = xnn_packed_stride_qs8_weights_and_biases(
      gemm_config, input_channels, unused_block_size, packed_k_stride,
      extra_bytes);
  return pack_weights_and_biases(
      flags, gemm_config, input_channels, output_channels, groups,
      unused_block_size, weights_stride, xnn_pack_qu8_gemm_gio_w,
      gemm_config->pack_gemm_goi ? gemm_config->pack_gemm_goi
                                 : xnn_pack_qu8_gemm_goi_w,
      accumulator_init, weights, init_extra_data0_fn, extra_data0,
      extra_data0_element_size, init_extra_data1_fn, extra_data1,
      extra_data1_element_size, packed_weights_ptr, extra_bytes, params);
}

#if XNN_ARCH_ARM64 && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2) && \
    ((XNN_ENABLE_KLEIDIAI && KLEIDI_PACKBUG) ||                      \
     (!XNN_ENABLE_KLEIDIAI && XNN_ENABLE_ARM_SME_ACLE))
static void xnn_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsx4cx_f32_i32(
    size_t n, size_t k, size_t nr, size_t rhs_stride_row, size_t packed_stride,
    const uint8_t* rhs_ptr, const int32_t* bias_ptr, const float* scale_ptr,
    uint8_t* packed_ptr, int32_t k_sum_scale, float scale_multiplier,
    int32_t rhs_zero_point) {
  assert(rhs_ptr != nullptr);
  assert(packed_ptr != nullptr);
  assert(bias_ptr != nullptr);
  assert(scale_ptr != nullptr);

  enum {
    BIAS_ELEM_BYTES = sizeof(int32_t),
    SCALE_ELEM_BYTES = sizeof(float),
    NR_TILE = 4,
    K_MULTIPLE = 32,
    MAX_NR = 128,
  };

  assert(nr > 0);
  assert(nr <= MAX_NR);
  assert(rhs_zero_point == 0 || rhs_zero_point == 8);

  if (n == 0 || k == 0) {
    return;
  }

  const size_t rounded_k = round_up_po2(k, K_MULTIPLE);

  for (size_t n_base = 0; n_base < n; n_base += nr) {
    const size_t block_width = std::min(n - n_base, nr);
    int32_t sums[MAX_NR];
    for (size_t group = 0; group < block_width; ++group) {
      sums[group] = 0;
    }

    uint8_t* payload = packed_ptr + nr * BIAS_ELEM_BYTES;
    const size_t slice_stride = nr * 2;

    for (size_t k_base = 0; k_base < rounded_k; k_base += 32) {
      uint8_t* group_out = payload + k_base * nr / 2;
      size_t group = 0;

      for (; group + NR_TILE <= block_width; group += NR_TILE) {
        uint8x16_t src[4];
        for (size_t row_idx = 0; row_idx < NR_TILE; ++row_idx) {
          const uint8_t* row =
              rhs_ptr + (n_base + group + row_idx) * rhs_stride_row;
          if (k_base + 32 <= k) {
            const uint8x16_t input = vld1q_u8(row + k_base / 2);
            const uint8x16_t sign_bits = vdupq_n_u8(0x88);
            const uint8x16_t signed_src =
                rhs_zero_point == 0 ? veorq_u8(input, sign_bits) : input;
            const uint8x16_t low = vandq_u8(signed_src, vdupq_n_u8(0x0F));
            const uint8x16_t high = vshrq_n_u8(signed_src, 4);
            sums[group + row_idx] +=
                static_cast<int32_t>(vaddlvq_u8(vaddq_u8(low, high))) - 32 * 8;
            src[row_idx] =
                rhs_zero_point == 0 ? input : veorq_u8(input, sign_bits);
          } else {
            uint8x8_t src_half[2];
            for (size_t half = 0; half < 2; ++half) {
              uint64_t packed_src = 0;
              const size_t half_k_base = k_base + half * 16;
              for (size_t pair_idx = 0; pair_idx < 8; ++pair_idx) {
                const size_t k_idx = half_k_base + pair_idx * 2;
                uint8_t low = static_cast<uint8_t>(rhs_zero_point);
                uint8_t high = static_cast<uint8_t>(rhs_zero_point);
                if (k_idx < k) {
                  const uint8_t input = row[k_idx / 2];
                  low = input & 0x0F;
                  sums[group + row_idx] +=
                      rhs_zero_point == 0 ? static_cast<int32_t>(low ^ 0x08) - 8
                                          : static_cast<int32_t>(low) - 8;
                  if (k_idx + 1 < k) {
                    high = input >> 4;
                    sums[group + row_idx] +=
                        rhs_zero_point == 0
                            ? static_cast<int32_t>(high ^ 0x08) - 8
                            : static_cast<int32_t>(high) - 8;
                  }
                }
                uint8_t output = low | static_cast<uint8_t>(high << 4);
                if (rhs_zero_point != 0) {
                  output ^= 0x88;
                }
                packed_src |= static_cast<uint64_t>(output) << (pair_idx * 8);
              }
              src_half[half] = vcreate_u8(packed_src);
            }
            src[row_idx] = vcombine_u8(src_half[0], src_half[1]);
          }
        }

        uint8_t* dst = group_out + group * 2;
        const uint16x8_t src0_u16 = vreinterpretq_u16_u8(src[0]);
        const uint16x8_t src1_u16 = vreinterpretq_u16_u8(src[1]);
        const uint16x8_t src2_u16 = vreinterpretq_u16_u8(src[2]);
        const uint16x8_t src3_u16 = vreinterpretq_u16_u8(src[3]);

        const uint32x4_t src01_lo =
            vreinterpretq_u32_u16(vzip1q_u16(src0_u16, src1_u16));
        const uint32x4_t src23_lo =
            vreinterpretq_u32_u16(vzip1q_u16(src2_u16, src3_u16));
        const uint32x4_t src01_hi =
            vreinterpretq_u32_u16(vzip2q_u16(src0_u16, src1_u16));
        const uint32x4_t src23_hi =
            vreinterpretq_u32_u16(vzip2q_u16(src2_u16, src3_u16));

        const uint8x16_t str01 =
            vreinterpretq_u8_u32(vzip1q_u32(src01_lo, src23_lo));
        const uint8x16_t str23 =
            vreinterpretq_u8_u32(vzip2q_u32(src01_lo, src23_lo));
        const uint8x16_t str45 =
            vreinterpretq_u8_u32(vzip1q_u32(src01_hi, src23_hi));
        const uint8x16_t str67 =
            vreinterpretq_u8_u32(vzip2q_u32(src01_hi, src23_hi));

        vst1_u8(dst, vget_low_u8(str01));
        vst1_u8(dst + slice_stride, vget_high_u8(str01));
        vst1_u8(dst + slice_stride * 2, vget_low_u8(str23));
        vst1_u8(dst + slice_stride * 3, vget_high_u8(str23));
        vst1_u8(dst + slice_stride * 4, vget_low_u8(str45));
        vst1_u8(dst + slice_stride * 5, vget_high_u8(str45));
        vst1_u8(dst + slice_stride * 6, vget_low_u8(str67));
        vst1_u8(dst + slice_stride * 7, vget_high_u8(str67));
      }

      for (; group < block_width; ++group) {
        const uint8_t* row = rhs_ptr + (n_base + group) * rhs_stride_row;
        uint8x16_t src;
        if (k_base + 32 <= k) {
          const uint8x16_t input = vld1q_u8(row + k_base / 2);
          const uint8x16_t sign_bits = vdupq_n_u8(0x88);
          const uint8x16_t signed_src =
              rhs_zero_point == 0 ? veorq_u8(input, sign_bits) : input;
          const uint8x16_t low = vandq_u8(signed_src, vdupq_n_u8(0x0F));
          const uint8x16_t high = vshrq_n_u8(signed_src, 4);
          sums[group] +=
              static_cast<int32_t>(vaddlvq_u8(vaddq_u8(low, high))) - 32 * 8;
          src = rhs_zero_point == 0 ? input : veorq_u8(input, sign_bits);
        } else {
          uint8x8_t src_half[2];
          for (size_t half = 0; half < 2; ++half) {
            uint64_t packed_src = 0;
            const size_t half_k_base = k_base + half * 16;
            for (size_t pair_idx = 0; pair_idx < 8; ++pair_idx) {
              const size_t k_idx = half_k_base + pair_idx * 2;
              uint8_t low = static_cast<uint8_t>(rhs_zero_point);
              uint8_t high = static_cast<uint8_t>(rhs_zero_point);
              if (k_idx < k) {
                const uint8_t input = row[k_idx / 2];
                low = input & 0x0F;
                sums[group] += rhs_zero_point == 0
                                   ? static_cast<int32_t>(low ^ 0x08) - 8
                                   : static_cast<int32_t>(low) - 8;
                if (k_idx + 1 < k) {
                  high = input >> 4;
                  sums[group] += rhs_zero_point == 0
                                     ? static_cast<int32_t>(high ^ 0x08) - 8
                                     : static_cast<int32_t>(high) - 8;
                }
              }
              uint8_t output = low | static_cast<uint8_t>(high << 4);
              if (rhs_zero_point != 0) {
                output ^= 0x88;
              }
              packed_src |= static_cast<uint64_t>(output) << (pair_idx * 8);
            }
            src_half[half] = vcreate_u8(packed_src);
          }
          src = vcombine_u8(src_half[0], src_half[1]);
        }
        const uint64x2_t src_u64 = vreinterpretq_u64_u8(src);
        const uint64_t packed_src_lo = vgetq_lane_u64(src_u64, 0);
        const uint64_t packed_src_hi = vgetq_lane_u64(src_u64, 1);
        uint8_t* dst = group_out + group * 2;

        for (size_t slice = 0; slice < 8; ++slice) {
          const uint64_t packed_src = slice < 4 ? packed_src_lo : packed_src_hi;
          const uint16_t pair =
              static_cast<uint16_t>(packed_src >> ((slice % 4) * 16));
          uint8_t* slice_out = dst + slice * slice_stride;
          slice_out[0] = static_cast<uint8_t>(pair);
          slice_out[1] = static_cast<uint8_t>(pair >> 8);
        }
      }
    }

    uint8_t* scale_out = payload + rounded_k * nr / 2;
    size_t group = 0;
    for (; group + NR_TILE <= block_width; group += NR_TILE) {
      const int32x4_t input_bias = vld1q_s32(bias_ptr + n_base + group);
      const int32x4_t rhs_sums = vld1q_s32(sums + group);
      const int32x4_t packed_bias =
          vmlaq_n_s32(input_bias, rhs_sums, k_sum_scale);
      vst1q_u8(packed_ptr + group * BIAS_ELEM_BYTES,
               vreinterpretq_u8_s32(packed_bias));

      const float32x4_t input_scale = vld1q_f32(scale_ptr + n_base + group);
      const float32x4_t packed_scale =
          vmulq_n_f32(input_scale, scale_multiplier);
      vst1q_u8(scale_out + group * SCALE_ELEM_BYTES,
               vreinterpretq_u8_f32(packed_scale));
    }

    for (; group < block_width; ++group) {
      const int32_t packed_bias =
          static_cast<int32_t>(static_cast<uint32_t>(bias_ptr[n_base + group]) +
                               static_cast<uint32_t>(k_sum_scale) *
                                   static_cast<uint32_t>(sums[group]));
      unaligned_store_s32(packed_ptr + group * BIAS_ELEM_BYTES, packed_bias);
      unaligned_store_f32(scale_out + group * SCALE_ELEM_BYTES,
                          scale_ptr[n_base + group] * scale_multiplier);
    }

    for (; group < nr; ++group) {
      unaligned_store_s32(packed_ptr + group * BIAS_ELEM_BYTES, 0);
      unaligned_store_f32(scale_out + group * SCALE_ELEM_BYTES, 0.0F);
      for (size_t k_base = 0; k_base < rounded_k; k_base += 32) {
        uint8_t* group_out = payload + k_base * nr / 2;
        uint8_t* dst = group_out + group * 2;
        for (size_t slice = 0; slice < 8; ++slice) {
          uint8_t* slice_out = dst + slice * slice_stride;
          slice_out[0] = 0;
          slice_out[1] = 0;
        }
      }
    }

    packed_ptr += packed_stride;
  }
}
#endif  // XNN_ARCH_ARM64 && ...

#if XNN_ARCH_ARM64 && (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE)
extern "C++" {

XNN_INLINE static const int8_t* clamped_row(const int8_t* rhs, size_t n,
                                            size_t output_channels,
                                            size_t rhs_row_stride) {
  return rhs + std::min(n, output_channels - 1) * rhs_row_stride;
}

XNN_NOINLINE static int32x4_t pack_4x32_tail(
    uint32_t kr, const int8_t* s0, const int8_t* s1, const int8_t* s2,
    const int8_t* s3, size_t input_channels, size_t k_rem, uint8x16_t tbl_idx,
    void* dst) {
  int8x16_t lo[4], hi[4];
  xnn_neon_load_4x32_tail_s8(s0, s1, s2, s3, input_channels, k_rem, tbl_idx, lo,
                             hi);
  if (kr == 8) {
    int64_t* dst64 = static_cast<int64_t*>(dst);
    xnn_neon_store_4x16_k8_s64(dst64, lo[0], lo[1], lo[2], lo[3]);
    xnn_neon_store_4x16_k8_s64(dst64 + 8, hi[0], hi[1], hi[2], hi[3]);
  } else {
    int8_t* dst8 = static_cast<int8_t*>(dst);
    xnn_neon_store_4x16_k4_s8(dst8, lo[0], lo[1], lo[2], lo[3]);
    xnn_neon_store_4x16_k4_s8(dst8 + 64, hi[0], hi[1], hi[2], hi[3]);
  }
  return xnn_neon_reduce_4_s16_to_s32(vpadalq_s8(vpaddlq_s8(lo[0]), hi[0]),
                                      vpadalq_s8(vpaddlq_s8(lo[1]), hi[1]),
                                      vpadalq_s8(vpaddlq_s8(lo[2]), hi[2]),
                                      vpadalq_s8(vpaddlq_s8(lo[3]), hi[3]));
}

XNN_NOINLINE static void store_scales_and_biases_4_tail(
    uint8_t* scales_out, uint8_t* bias_out, const float* scale,
    const float* bias, float scale_multiplier, size_t n_start,
    size_t output_channels) {
  for (size_t i = 0; i < 4; ++i) {
    const size_t n = std::min(n_start + i, output_channels - 1);
    if (scale != nullptr && scale_multiplier == 1.0f) {
      unaligned_indexed_store_u32(scales_out, i,
                                  unaligned_indexed_load_u32(scale, n));
    } else {
      const float s =
          scale != nullptr ? unaligned_indexed_load_f32(scale, n) : 1.0f;
      unaligned_store_f32(scales_out + i * sizeof(float), s * scale_multiplier);
    }
    unaligned_indexed_store_u32(bias_out, i,
                                bias ? unaligned_indexed_load_u32(bias, n) : 0);
  }
}

XNN_INLINE static void store_metadata_4(uint8_t* sums_out, uint8_t* scales_out,
                                        uint8_t* bias_out, int32x4_t row_sums,
                                        int32_t lhs_zero_point,
                                        const float* scale, const float* bias,
                                        float scale_multiplier, size_t n_start,
                                        size_t output_channels) {
  vst1q_u8(sums_out, vreinterpretq_u8_u32(
                         vmulq_n_u32(vreinterpretq_u32_s32(row_sums),
                                     static_cast<uint32_t>(lhs_zero_point))));
  if (XNN_LIKELY(n_start + 4 <= output_channels)) {
    if (XNN_LIKELY(scale != nullptr && scale_multiplier == 1.0f)) {
      vst1q_u8(scales_out,
               vld1q_u8(reinterpret_cast<const uint8_t*>(scale + n_start)));
    } else {
      const float32x4_t vscale =
          scale != nullptr
              ? vreinterpretq_f32_u8(
                    vld1q_u8(reinterpret_cast<const uint8_t*>(scale + n_start)))
              : vdupq_n_f32(1.0f);
      vst1q_u8(scales_out,
               vreinterpretq_u8_f32(vmulq_n_f32(vscale, scale_multiplier)));
    }
    vst1q_u8(bias_out,
             bias == nullptr
                 ? vdupq_n_u8(0)
                 : vld1q_u8(reinterpret_cast<const uint8_t*>(bias + n_start)));
  } else {
    store_scales_and_biases_4_tail(scales_out, bias_out, scale, bias,
                                   scale_multiplier, n_start, output_channels);
  }
}

[[maybe_unused]] XNN_NOINLINE static void store_sme_qc8w_metadata_tail(
    uint8_t* bias_out, uint8_t* scales_out, int32x4_t row_sums,
    int32_t lhs_zero_point, const int32_t* bias, const float* scale,
    size_t n_start, size_t output_channels) {
  alignas(16) int32_t sums[4];
  vst1q_s32(sums, row_sums);
  for (size_t i = 0; i < 4; ++i) {
    if (n_start + i < output_channels) {
      const size_t n = n_start + i;
      const int32_t b_val =
          bias != nullptr ? unaligned_indexed_load_s32(bias, n) : 0;
      const int32_t packed_bias = static_cast<int32_t>(
          static_cast<uint32_t>(b_val) - static_cast<uint32_t>(lhs_zero_point) *
                                             static_cast<uint32_t>(sums[i]));
      unaligned_store_s32(bias_out + i * sizeof(int32_t), packed_bias);
      unaligned_store_f32(
          scales_out + i * sizeof(float),
          scale != nullptr ? unaligned_indexed_load_f32(scale, n) : 1.0f);
    } else {
      unaligned_store_s32(bias_out + i * sizeof(int32_t), 0);
      unaligned_store_f32(scales_out + i * sizeof(float), 0.0f);
    }
  }
}

XNN_INLINE static void store_sme_qc8w_metadata_4(
    uint8_t* bias_out, uint8_t* scales_out, int32x4_t row_sums,
    int32_t lhs_zero_point, const int32_t* bias, const float* scale,
    size_t n_start, size_t output_channels) {
  if (XNN_LIKELY(n_start + 4 <= output_channels)) {
    const uint32x4_t vbias =
        bias != nullptr ? vreinterpretq_u32_u8(vld1q_u8(
                              reinterpret_cast<const uint8_t*>(bias + n_start)))
                        : vdupq_n_u32(0);
    const uint32x4_t vpacked_bias =
        vmlsq_n_u32(vbias, vreinterpretq_u32_s32(row_sums),
                    static_cast<uint32_t>(lhs_zero_point));
    vst1q_u8(bias_out, vreinterpretq_u8_u32(vpacked_bias));
    vst1q_u8(scales_out,
             scale != nullptr
                 ? vld1q_u8(reinterpret_cast<const uint8_t*>(scale + n_start))
                 : vreinterpretq_u8_f32(vdupq_n_f32(1.0f)));
  } else {
    store_sme_qc8w_metadata_tail(bias_out, scales_out, row_sums, lhs_zero_point,
                                 bias, scale, n_start, output_channels);
  }
}

// Vectorized NEON equivalent of KleidiAI's
// kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon for nr == 4 and kr in {4, 8}.
// Requires rhs_packed to be 8-byte aligned when kKr == 8 (kKr == 4 uses
// vst1q_s8_x4 and works on any alignment).
template <uint32_t kKr>
XNN_NOINLINE static void pack_kai_qs8_nxk_nr4_neon(
    size_t output_channels, size_t input_channels, size_t rhs_row_stride,
    const int8_t* rhs, const float* bias, const float* scale, void* rhs_packed,
    int32_t lhs_zero_point, float scale_multiplier) {
  static_assert(kKr == 4 || kKr == 8, "kKr must be 4 or 8");
  if constexpr (kKr == 8) {
    assert((reinterpret_cast<uintptr_t>(rhs_packed) & 7) == 0);
  }
  const size_t k_internal = round_up_po2(input_channels, 32);
  const size_t k_full32 = input_channels & ~size_t{31};
  const size_t k_rem = input_channels - k_full32;
  const size_t n_padded = round_up_po2(output_channels, 4);
  const size_t panel_weight_bytes = 4 * k_internal;
  const size_t panel_stride =
      4 * (k_internal + sizeof(int32_t) + 2 * sizeof(float));
  const uint8x16_t tbl_idx = xnn_neon_make_tail_tbl_idx_u8(k_rem);

  uint8_t* out_panel = reinterpret_cast<uint8_t*>(rhs_packed);
  for (size_t n_base = 0; n_base < n_padded; n_base += 4) {
    const int8_t* r[4];
    for (size_t i = 0; i < 4; ++i) {
      r[i] = clamped_row(rhs, n_base + i, output_channels, rhs_row_stride);
    }
    const int8_t *s0 = r[0], *s1 = r[1], *s2 = r[2], *s3 = r[3];

    uint8_t* dst = out_panel;
    int32x4_t acc32_0 = vdupq_n_s32(0), acc32_1 = vdupq_n_s32(0);
    int32x4_t acc32_2 = vdupq_n_s32(0), acc32_3 = vdupq_n_s32(0);

    // Fold int16x8_t sums into int32x4_t every <= 1024 bytes (max |lane| =
    // 16384) so baseline ARMv8.0-A vpadalq_s8 never overflows.
    for (size_t k_remaining = k_full32; k_remaining != 0;) {
      size_t chunk_bytes = std::min(k_remaining, size_t{1024});
      k_remaining -= chunk_bytes;
      int16x8_t a0 = vdupq_n_s16(0), a1 = vdupq_n_s16(0);
      int16x8_t a2 = vdupq_n_s16(0), a3 = vdupq_n_s16(0);
      for (; chunk_bytes >= 64; chunk_bytes -= 64) {
        if (k_remaining + chunk_bytes > 384) {
          xnn_prefetch_to_l1(s0 + 384);
          xnn_prefetch_to_l1(s1 + 384);
          xnn_prefetch_to_l1(s2 + 384);
          xnn_prefetch_to_l1(s3 + 384);
        }
        if constexpr (kKr == 8) {
          xnn_neon_pack_4x32_k8_s64(s0, s1, s2, s3,
                                    reinterpret_cast<int64_t*>(dst), &a0, &a1,
                                    &a2, &a3);
          xnn_neon_pack_4x32_k8_s64(s0 + 32, s1 + 32, s2 + 32, s3 + 32,
                                    reinterpret_cast<int64_t*>(dst + 128), &a0,
                                    &a1, &a2, &a3);
        } else {
          xnn_neon_pack_4x32_k4_s8(s0, s1, s2, s3,
                                   reinterpret_cast<int8_t*>(dst), &a0, &a1,
                                   &a2, &a3);
          xnn_neon_pack_4x32_k4_s8(s0 + 32, s1 + 32, s2 + 32, s3 + 32,
                                   reinterpret_cast<int8_t*>(dst + 128), &a0,
                                   &a1, &a2, &a3);
        }
        s0 += 64;
        s1 += 64;
        s2 += 64;
        s3 += 64;
        dst += 256;
      }
      if (chunk_bytes != 0) {
        if constexpr (kKr == 8) {
          xnn_neon_pack_4x32_k8_s64(s0, s1, s2, s3,
                                    reinterpret_cast<int64_t*>(dst), &a0, &a1,
                                    &a2, &a3);
        } else {
          xnn_neon_pack_4x32_k4_s8(s0, s1, s2, s3,
                                   reinterpret_cast<int8_t*>(dst), &a0, &a1,
                                   &a2, &a3);
        }
        s0 += 32;
        s1 += 32;
        s2 += 32;
        s3 += 32;
        dst += 128;
      }
      acc32_0 = vpadalq_s16(acc32_0, a0);
      acc32_1 = vpadalq_s16(acc32_1, a1);
      acc32_2 = vpadalq_s16(acc32_2, a2);
      acc32_3 = vpadalq_s16(acc32_3, a3);
    }

    int32x4_t row_sums =
        vpaddq_s32(vpaddq_s32(acc32_0, acc32_1), vpaddq_s32(acc32_2, acc32_3));
    if (XNN_UNLIKELY(k_rem != 0)) {
      row_sums = vaddq_s32(
          row_sums, pack_4x32_tail(kKr, s0, s1, s2, s3, input_channels, k_rem,
                                   tbl_idx, dst));
    }

    uint8_t* sums_out = out_panel + panel_weight_bytes;
    store_metadata_4(sums_out, sums_out + 16, sums_out + 32, row_sums,
                     lhs_zero_point, scale, bias, scale_multiplier, n_base,
                     output_channels);
    out_panel += panel_stride;
  }
}

template <size_t kGroups, bool kUnroll = false>
XNN_INLINE static void flush_kr4_strips_n(int8_t* dst, size_t strip_stride,
                                          const int8_t tmp[8][256],
                                          size_t num_strips) {
  if constexpr (kUnroll) {
    XNN_PRAGMA_CLANG("clang loop unroll_count(2)")
    for (size_t s = 0; s < num_strips; ++s) {
      for (size_t g = 0; g < kGroups; ++g) {
        vst1q_s8(dst + g * 16, vld1q_s8(&tmp[g][s * 16]));
      }
      dst += strip_stride;
    }
  } else {
    XNN_PRAGMA_CLANG("clang loop unroll(disable)")
    for (size_t s = 0; s < num_strips; ++s) {
      for (size_t g = 0; g < kGroups; ++g) {
        vst1q_s8(dst + g * 16, vld1q_s8(&tmp[g][s * 16]));
      }
      dst += strip_stride;
    }
  }
}

XNN_NOINLINE static void flush_kr4_strips_other(int8_t* dst,
                                                size_t strip_stride,
                                                const int8_t tmp[8][256],
                                                size_t num_groups,
                                                size_t num_strips) {
  switch (num_groups) {
    case 1:
      flush_kr4_strips_n<1>(dst, strip_stride, tmp, num_strips);
      break;
    case 2:
      flush_kr4_strips_n<2>(dst, strip_stride, tmp, num_strips);
      break;
    case 3:
      flush_kr4_strips_n<3>(dst, strip_stride, tmp, num_strips);
      break;
    case 4:
      flush_kr4_strips_n<4>(dst, strip_stride, tmp, num_strips);
      break;
    case 5:
      flush_kr4_strips_n<5>(dst, strip_stride, tmp, num_strips);
      break;
    case 6:
      flush_kr4_strips_n<6>(dst, strip_stride, tmp, num_strips);
      break;
    case 7:
      flush_kr4_strips_n<7>(dst, strip_stride, tmp, num_strips);
      break;
    default:
      flush_kr4_strips_n<8>(dst, strip_stride, tmp, num_strips);
      break;
  }
}

// Wide-nr (nr >= 4, multiple of 4) NxK packer for kr == 4. Stages 16 rows
// (when nr % 16 == 0) or up to 32 rows (otherwise) x 64B through an aligned L1
// stack tile via vst1q_s8_x4 so strided stores coalesce into full 64-byte cache
// lines without RFO stalls.
//
// When kSmeQc8w == false, packs the qp8 qsi8cxp layout (K rounded to 32,
// clamping N padding, trailing sums/scales/biases).
// When kSmeQc8w == true, packs the pqs8 qsi8cxp2vlx4sb layout (leading fused
// int32 biases, K rounded to 4, zero N padding, trailing float scales).
template <bool kSmeQc8w>
XNN_NOINLINE static void pack_kai_qs8_nxk_wide_kr4_neon(
    size_t output_channels, size_t input_channels, uint32_t nr,
    size_t rhs_row_stride, const int8_t* rhs, const void* bias,
    const float* scale, void* rhs_packed, int32_t lhs_zero_point,
    [[maybe_unused]] float scale_multiplier) {
  const size_t panel_nr = nr;
  const size_t k_padded = kSmeQc8w ? round_up_po2(input_channels, 4)
                                   : round_up_po2(input_channels, 32);
  const size_t k_full64 = input_channels & ~size_t{63};
  const size_t k_rem = input_channels & size_t{31};
  const size_t num_panels = divide_round_up(output_channels, panel_nr);
  const size_t strip_stride = panel_nr * 4;
  const size_t panel_weight_bytes = panel_nr * k_padded;
  const size_t panel_stride =
      kSmeQc8w ? panel_nr * (sizeof(int32_t) + k_padded + sizeof(float))
               : panel_nr * (k_padded + sizeof(int32_t) + 2 * sizeof(float));
  const uint8x16_t tbl_idx = xnn_neon_make_tail_tbl_idx_u8(k_rem);
  const size_t nr_step = (panel_nr % 16 == 0) ? size_t{16} : size_t{32};
  const size_t max_groups = nr_step / 4;

  alignas(64) int8_t tmp[8][256];

  uint8_t* out_panel = reinterpret_cast<uint8_t*>(rhs_packed);
  for (size_t panel = 0; panel < num_panels; ++panel) {
    const size_t n_base = panel * panel_nr;
    uint8_t* panel_weights =
        kSmeQc8w ? (out_panel + panel_nr * sizeof(int32_t)) : out_panel;
    uint8_t* sums_or_bias_out =
        kSmeQc8w ? out_panel : (out_panel + panel_weight_bytes);
    uint8_t* scales_out = kSmeQc8w
                              ? (panel_weights + panel_weight_bytes)
                              : (sums_or_bias_out + panel_nr * sizeof(int32_t));

    for (size_t nr_idx = 0; nr_idx < panel_nr; nr_idx += nr_step) {
      const size_t num_groups = std::min(max_groups, (panel_nr - nr_idx) / 4);
      const int8_t* row_ptrs[32];
      [[maybe_unused]] size_t row_k_mask[32];
      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t i = 0; i < num_groups * 4; ++i) {
        const size_t n_idx = n_base + nr_idx + i;
        if constexpr (kSmeQc8w) {
          static const int8_t kZeroRow[80] = {};
          if (n_idx < output_channels) {
            row_ptrs[i] = rhs + n_idx * rhs_row_stride;
            row_k_mask[i] = ~size_t{0};
          } else {
            // Offset by 16 so overlapping tail loads (k_rem - 16) stay inside
            // kZeroRow[80].
            row_ptrs[i] = kZeroRow + 16;
            row_k_mask[i] = 0;
          }
        } else {
          row_ptrs[i] =
              clamped_row(rhs, n_idx, output_channels, rhs_row_stride);
        }
      }
      int32x4_t sum32[8] = {};

      int8_t* dst = reinterpret_cast<int8_t*>(panel_weights) + nr_idx * 4;
      for (size_t k_base = 0; k_base < k_full64; k_base += 64) {
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t g = 0; g < num_groups; ++g) {
          const int8_t* s0 =
              row_ptrs[g * 4 + 0] +
              (kSmeQc8w ? (k_base & row_k_mask[g * 4 + 0]) : k_base);
          const int8_t* s1 =
              row_ptrs[g * 4 + 1] +
              (kSmeQc8w ? (k_base & row_k_mask[g * 4 + 1]) : k_base);
          const int8_t* s2 =
              row_ptrs[g * 4 + 2] +
              (kSmeQc8w ? (k_base & row_k_mask[g * 4 + 2]) : k_base);
          const int8_t* s3 =
              row_ptrs[g * 4 + 3] +
              (kSmeQc8w ? (k_base & row_k_mask[g * 4 + 3]) : k_base);
          if (input_channels - k_base > 128) {
            xnn_prefetch_to_l1(
                s0 + (kSmeQc8w ? (128 & row_k_mask[g * 4 + 0]) : 128));
            xnn_prefetch_to_l1(
                s1 + (kSmeQc8w ? (128 & row_k_mask[g * 4 + 1]) : 128));
            xnn_prefetch_to_l1(
                s2 + (kSmeQc8w ? (128 & row_k_mask[g * 4 + 2]) : 128));
            xnn_prefetch_to_l1(
                s3 + (kSmeQc8w ? (128 & row_k_mask[g * 4 + 3]) : 128));
          }

          int16x8_t a0 = vdupq_n_s16(0), a1 = vdupq_n_s16(0);
          int16x8_t a2 = vdupq_n_s16(0), a3 = vdupq_n_s16(0);
          xnn_neon_pack_4x32_k4_s8(s0, s1, s2, s3, &tmp[g][0], &a0, &a1, &a2,
                                   &a3);
          xnn_neon_pack_4x32_k4_s8(s0 + 32, s1 + 32, s2 + 32, s3 + 32,
                                   &tmp[g][128], &a0, &a1, &a2, &a3);
          sum32[g] =
              vaddq_s32(sum32[g], xnn_neon_reduce_4_s16_to_s32(a0, a1, a2, a3));
        }
        if (XNN_LIKELY(num_groups == 4)) {
          flush_kr4_strips_n<4, /*kUnroll=*/true>(dst, strip_stride, tmp, 16);
        } else if (num_groups == 2) {
          flush_kr4_strips_n<2, /*kUnroll=*/true>(dst, strip_stride, tmp, 16);
        } else {
          flush_kr4_strips_other(dst, strip_stride, tmp, num_groups, 16);
        }
        dst += 16 * strip_stride;
      }

      for (size_t k_off = k_full64; k_off < input_channels; k_off += 32) {
        const size_t rem = input_channels - k_off;
        XNN_PRAGMA_CLANG("clang loop unroll(disable)")
        for (size_t g = 0; g < num_groups; ++g) {
          const int8_t* s0 =
              row_ptrs[g * 4 + 0] +
              (kSmeQc8w ? (k_off & row_k_mask[g * 4 + 0]) : k_off);
          const int8_t* s1 =
              row_ptrs[g * 4 + 1] +
              (kSmeQc8w ? (k_off & row_k_mask[g * 4 + 1]) : k_off);
          const int8_t* s2 =
              row_ptrs[g * 4 + 2] +
              (kSmeQc8w ? (k_off & row_k_mask[g * 4 + 2]) : k_off);
          const int8_t* s3 =
              row_ptrs[g * 4 + 3] +
              (kSmeQc8w ? (k_off & row_k_mask[g * 4 + 3]) : k_off);
          if (rem >= 32) {
            int16x8_t a0 = vdupq_n_s16(0), a1 = vdupq_n_s16(0);
            int16x8_t a2 = vdupq_n_s16(0), a3 = vdupq_n_s16(0);
            xnn_neon_pack_4x32_k4_s8(s0, s1, s2, s3, &tmp[g][0], &a0, &a1, &a2,
                                     &a3);
            sum32[g] = vaddq_s32(sum32[g],
                                 xnn_neon_reduce_4_s16_to_s32(a0, a1, a2, a3));
          } else {
            sum32[g] =
                vaddq_s32(sum32[g], pack_4x32_tail(/*kr=*/4, s0, s1, s2, s3,
                                                   input_channels, rem, tbl_idx,
                                                   &tmp[g][0]));
          }
        }
        const size_t num_strips =
            (rem >= 32 || !kSmeQc8w) ? size_t{8} : divide_round_up(rem, 4);
        flush_kr4_strips_other(dst, strip_stride, tmp, num_groups, num_strips);
        dst += num_strips * strip_stride;
      }

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t g = 0; g < num_groups; ++g) {
        const size_t idx = nr_idx + g * 4;
        if constexpr (kSmeQc8w) {
          store_sme_qc8w_metadata_4(sums_or_bias_out + idx * sizeof(int32_t),
                                    scales_out + idx * sizeof(float), sum32[g],
                                    lhs_zero_point,
                                    reinterpret_cast<const int32_t*>(bias),
                                    scale, n_base + idx, output_channels);
        } else {
          uint8_t* qp8_bias_out = scales_out + panel_nr * sizeof(float);
          store_metadata_4(sums_or_bias_out + idx * sizeof(int32_t),
                           scales_out + idx * sizeof(float),
                           qp8_bias_out + idx * sizeof(float), sum32[g],
                           lhs_zero_point, scale,
                           reinterpret_cast<const float*>(bias),
                           scale_multiplier, n_base + idx, output_channels);
        }
      }
    }

    out_panel += panel_stride;
  }
}

XNN_NOINLINE static int32x4_t pack_kr8_4rows_tail(
    const int8_t* s0, const int8_t* s1, const int8_t* s2, const int8_t* s3,
    size_t input_channels, size_t k_rem, uint8x16_t tbl_idx, int8_t* dst,
    size_t strip_stride) {
  int8x16_t lo[4], hi[4];
  xnn_neon_load_4x32_tail_s8(s0, s1, s2, s3, input_channels, k_rem, tbl_idx, lo,
                             hi);
  int16x8_t a01 = vdupq_n_s16(0), a23 = vdupq_n_s16(0);
  xnn_neon_pack_4x16_k8_strided_s8(lo[0], lo[1], lo[2], lo[3], dst,
                                   dst + strip_stride, &a01, &a23);
  xnn_neon_pack_4x16_k8_strided_s8(hi[0], hi[1], hi[2], hi[3],
                                   dst + 2 * strip_stride,
                                   dst + 3 * strip_stride, &a01, &a23);
  return vpaddq_s32(vpaddlq_s16(a01), vpaddlq_s16(a23));
}

XNN_NOINLINE static int32x4_t pack_kr8_4rows_strided(
    const int8_t* rhs, size_t n_start, size_t output_channels,
    size_t input_channels, size_t rhs_row_stride, size_t k_full32, size_t k_rem,
    uint8x16_t tbl_idx, int8_t* dst, size_t strip_stride) {
  const int8_t* r[4];
  for (size_t i = 0; i < 4; ++i) {
    r[i] = clamped_row(rhs, n_start + i, output_channels, rhs_row_stride);
  }
  int32x4_t acc32_01 = vdupq_n_s32(0), acc32_23 = vdupq_n_s32(0);
  XNN_PRAGMA_CLANG("clang loop unroll(disable)")
  for (size_t k = 0; k < k_full32; k += 16) {
    if ((k & 63) == 0 && k_full32 - k > 128) {
      xnn_prefetch_to_l1(r[0] + k + 128);
      xnn_prefetch_to_l1(r[1] + k + 128);
      xnn_prefetch_to_l1(r[2] + k + 128);
      xnn_prefetch_to_l1(r[3] + k + 128);
    }
    int16x8_t a01 = vdupq_n_s16(0), a23 = vdupq_n_s16(0);
    xnn_neon_pack_4x16_k8_strided_s8(vld1q_s8(r[0] + k), vld1q_s8(r[1] + k),
                                     vld1q_s8(r[2] + k), vld1q_s8(r[3] + k),
                                     dst, dst + strip_stride, &a01, &a23);
    acc32_01 = vpadalq_s16(acc32_01, a01);
    acc32_23 = vpadalq_s16(acc32_23, a23);
    dst += 2 * strip_stride;
  }
  int32x4_t sums = vpaddq_s32(acc32_01, acc32_23);
  if (XNN_UNLIKELY(k_rem != 0)) {
    sums = vaddq_s32(sums, pack_kr8_4rows_tail(r[0] + k_full32, r[1] + k_full32,
                                               r[2] + k_full32, r[3] + k_full32,
                                               input_channels, k_rem, tbl_idx,
                                               dst, strip_stride));
  }
  return sums;
}

// Wide-nr (nr >= 4, multiple of 4) packer for kr == 8. Packs 8 rows at a time
// so each strip writes a full 64-byte cache line directly without staging, and
// uses 1-byte-aligned vst1q_s8 stores (also handling unaligned nr == 4).
XNN_NOINLINE static void pack_kai_qs8_nxk_wide_kr8_neon(
    size_t output_channels, size_t input_channels, uint32_t nr,
    size_t rhs_row_stride, const int8_t* rhs, const float* bias,
    const float* scale, void* rhs_packed, int32_t lhs_zero_point,
    float scale_multiplier) {
  const size_t panel_nr = nr;
  const size_t k_internal = round_up_po2(input_channels, 32);
  const size_t k_full32 = input_channels & ~size_t{31};
  const size_t k_rem = input_channels - k_full32;
  const size_t num_panels = divide_round_up(output_channels, panel_nr);
  const size_t strip_stride = panel_nr * 8;
  const size_t panel_weight_bytes = panel_nr * k_internal;
  const size_t panel_stride =
      panel_nr * (k_internal + sizeof(int32_t) + 2 * sizeof(float));
  const uint8x16_t tbl_idx = xnn_neon_make_tail_tbl_idx_u8(k_rem);

  uint8_t* out_panel = reinterpret_cast<uint8_t*>(rhs_packed);
  for (size_t panel = 0; panel < num_panels; ++panel) {
    const size_t n_base = panel * panel_nr;
    uint8_t* sums_out = out_panel + panel_weight_bytes;
    uint8_t* scales_out = sums_out + panel_nr * sizeof(int32_t);
    uint8_t* bias_out = scales_out + panel_nr * sizeof(float);

    size_t nr_idx = 0;
    for (; nr_idx + 8 <= panel_nr; nr_idx += 8) {
      const int8_t* r[8];
      for (size_t i = 0; i < 8; ++i) {
        r[i] = clamped_row(rhs, n_base + nr_idx + i, output_channels,
                           rhs_row_stride);
      }
      const int8_t *s0 = r[0], *s1 = r[1], *s2 = r[2], *s3 = r[3];
      const int8_t *s4 = r[4], *s5 = r[5], *s6 = r[6], *s7 = r[7];

      int8_t* dst = reinterpret_cast<int8_t*>(out_panel) + nr_idx * 8;
      // Zipped accumulators hold 2 rows per vector: [r0, r0, r1, r1].
      int32x4_t acc32_01 = vdupq_n_s32(0), acc32_23 = vdupq_n_s32(0);
      int32x4_t acc32_45 = vdupq_n_s32(0), acc32_67 = vdupq_n_s32(0);

      // Each 16B step adds 4 bytes per int16 lane; folding every <= 512 bytes
      // keeps |lane| <= 16384.
      for (size_t k_remaining = k_full32; k_remaining != 0;) {
        const size_t chunk_bytes = std::min(k_remaining, size_t{512});
        k_remaining -= chunk_bytes;
        int16x8_t acc16_01 = vdupq_n_s16(0), acc16_23 = vdupq_n_s16(0);
        int16x8_t acc16_45 = vdupq_n_s16(0), acc16_67 = vdupq_n_s16(0);
        for (size_t k = 0; k < chunk_bytes; k += 16) {
          if ((k & 63) == 0 && k_remaining + chunk_bytes - k > 128) {
            xnn_prefetch_to_l1(s0 + k + 128);
            xnn_prefetch_to_l1(s1 + k + 128);
            xnn_prefetch_to_l1(s2 + k + 128);
            xnn_prefetch_to_l1(s3 + k + 128);
            xnn_prefetch_to_l1(s4 + k + 128);
            xnn_prefetch_to_l1(s5 + k + 128);
            xnn_prefetch_to_l1(s6 + k + 128);
            xnn_prefetch_to_l1(s7 + k + 128);
          }
          int8_t* dst1 = dst + strip_stride;
          xnn_neon_pack_4x16_k8_strided_s8(
              vld1q_s8(s0 + k), vld1q_s8(s1 + k), vld1q_s8(s2 + k),
              vld1q_s8(s3 + k), dst + 0, dst1 + 0, &acc16_01, &acc16_23);
          xnn_neon_pack_4x16_k8_strided_s8(
              vld1q_s8(s4 + k), vld1q_s8(s5 + k), vld1q_s8(s6 + k),
              vld1q_s8(s7 + k), dst + 32, dst1 + 32, &acc16_45, &acc16_67);
          dst += 2 * strip_stride;
        }
        s0 += chunk_bytes;
        s1 += chunk_bytes;
        s2 += chunk_bytes;
        s3 += chunk_bytes;
        s4 += chunk_bytes;
        s5 += chunk_bytes;
        s6 += chunk_bytes;
        s7 += chunk_bytes;
        acc32_01 = vpadalq_s16(acc32_01, acc16_01);
        acc32_23 = vpadalq_s16(acc32_23, acc16_23);
        acc32_45 = vpadalq_s16(acc32_45, acc16_45);
        acc32_67 = vpadalq_s16(acc32_67, acc16_67);
      }

      int32x4_t sums[2] = {vpaddq_s32(acc32_01, acc32_23),
                           vpaddq_s32(acc32_45, acc32_67)};
      if (XNN_UNLIKELY(k_rem != 0)) {
        sums[0] = vaddq_s32(
            sums[0], pack_kr8_4rows_tail(s0, s1, s2, s3, input_channels, k_rem,
                                         tbl_idx, dst + 0, strip_stride));
        sums[1] = vaddq_s32(
            sums[1], pack_kr8_4rows_tail(s4, s5, s6, s7, input_channels, k_rem,
                                         tbl_idx, dst + 32, strip_stride));
      }

      XNN_PRAGMA_CLANG("clang loop unroll(disable)")
      for (size_t g = 0; g < 2; ++g) {
        const size_t idx = nr_idx + g * 4;
        store_metadata_4(sums_out + idx * 4, scales_out + idx * 4,
                         bias_out + idx * 4, sums[g], lhs_zero_point, scale,
                         bias, scale_multiplier, n_base + idx, output_channels);
      }
    }

    if (XNN_UNLIKELY(nr_idx < panel_nr)) {
      const int32x4_t sums = pack_kr8_4rows_strided(
          rhs, n_base + nr_idx, output_channels, input_channels, rhs_row_stride,
          k_full32, k_rem, tbl_idx,
          reinterpret_cast<int8_t*>(out_panel) + nr_idx * 8, strip_stride);
      store_metadata_4(sums_out + nr_idx * 4, scales_out + nr_idx * 4,
                       bias_out + nr_idx * 4, sums, lhs_zero_point, scale, bias,
                       scale_multiplier, n_base + nr_idx, output_channels);
    }

    out_panel += panel_stride;
  }
}

XNN_INLINE static void pack_kai_qs8_nxk_qp8_neon(
    size_t output_channels, size_t input_channels, uint32_t nr, uint32_t kr,
    size_t rhs_row_stride, const int8_t* rhs, const float* bias,
    const float* scale, void* rhs_packed, int32_t lhs_zero_point,
    float scale_multiplier) {
  if (kr == 8) {
    if (nr == 4 && (reinterpret_cast<uintptr_t>(rhs_packed) & 7) == 0) {
      pack_kai_qs8_nxk_nr4_neon</*kKr=*/8>(
          output_channels, input_channels, rhs_row_stride, rhs, bias, scale,
          rhs_packed, lhs_zero_point, scale_multiplier);
    } else {
      pack_kai_qs8_nxk_wide_kr8_neon(
          output_channels, input_channels, nr, rhs_row_stride, rhs, bias, scale,
          rhs_packed, lhs_zero_point, scale_multiplier);
    }
  } else if (nr == 4) {
    pack_kai_qs8_nxk_nr4_neon</*kKr=*/4>(
        output_channels, input_channels, rhs_row_stride, rhs, bias, scale,
        rhs_packed, lhs_zero_point, scale_multiplier);
  } else {
    pack_kai_qs8_nxk_wide_kr4_neon</*kSmeQc8w=*/false>(
        output_channels, input_channels, nr, rhs_row_stride, rhs, bias, scale,
        rhs_packed, lhs_zero_point, scale_multiplier);
  }
}

[[maybe_unused]] XNN_INLINE static void pack_kai_qs8_qc8w_nxk_sme_neon(
    size_t output_channels, size_t input_channels, size_t groups, uint32_t nr,
    size_t k_stride, const void* accumulator_init, const void* weights,
    const void* extra_data0, size_t extra_data0_element_size,
    void* packed_weights_ptr, int32_t lhs_zero_point) {
  const size_t rhs_row_stride = k_stride != 0 ? k_stride : input_channels;
  const size_t weights_group_stride = output_channels * rhs_row_stride;
  const size_t k_rounded = round_up_po2(input_channels, 4);
  const size_t packed_group_stride =
      round_up(output_channels, nr) *
      (sizeof(int32_t) + k_rounded + sizeof(float));
  for (size_t group = 0; group < groups; ++group) {
    const int8_t* rhs =
        reinterpret_cast<const int8_t*>(weights) + group * weights_group_stride;
    const int32_t* bias =
        accumulator_init != nullptr
            ? reinterpret_cast<const int32_t*>(accumulator_init) +
                  group * output_channels
            : nullptr;
    const float* scale =
        extra_data0 != nullptr
            ? reinterpret_cast<const float*>(
                  static_cast<const uint8_t*>(extra_data0) +
                  group * output_channels * extra_data0_element_size)
            : nullptr;
    uint8_t* packed =
        static_cast<uint8_t*>(packed_weights_ptr) + group * packed_group_stride;
    pack_kai_qs8_nxk_wide_kr4_neon</*kSmeQc8w=*/true>(
        output_channels, input_channels, nr, rhs_row_stride, rhs, bias, scale,
        packed, lhs_zero_point, /*scale_multiplier=*/1.0f);
  }
}

}  // extern "C++"
#endif  // XNN_ARCH_ARM64 && (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE)

#if XNN_ENABLE_KLEIDIAI
size_t xnn_packed_stride_kai_qs4_weights_and_biases_sme(
    const struct xnn_gemm_config* gemm_config, size_t k, size_t unused_k_stride,
    size_t unused_block_size, size_t extra_bytes) {
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  return kai_get_rhs_packed_stride_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon(
      k, /*nr=*/1, kr, sr);
}

void xnn_pack_kai_qs4_weights_and_biases_sme(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t unused_k_stride,
    const void* accumulator_init, const void* weights,
    xnn_init_scale_params_fn init_extra_data0_fn, const void* extra_data0,
    size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const struct xnn_qs8_qc4w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc4w_packing_params*>(params);

  struct kai_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon_params kai_params;
  kai_params.lhs_zero_point = xnn_params->input_zero_point;
  kai_params.rhs_zero_point = xnn_params->kernel_zero_point;

  bool free_accumulator_init = false;
  if (extra_data0 == nullptr) {
    size_t bias_bytes = 0;
    if (!xnn_safe_mul(output_channels, sizeof(float), &bias_bytes)) {
      xnn_log_error(
          "failed to allocate bias substitute buffer for KleidiAI QS4: "
          "integer overflow");
      return;
    }
    extra_data0 = xnn_allocate_zero_memory(bias_bytes);
    if (extra_data0 == nullptr) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI QS4 bias substitute "
          "buffer",
          bias_bytes);
      assert(false);
      return;
    }
    free_accumulator_init = true;
  }
  kai_run_rhs_pack_nxk_qsi4cxps1s0_qsu4cxs1s0_neon(
      groups, output_channels, input_channels, nr, kr, sr,
      /*rhs=*/reinterpret_cast<const uint8_t*>(weights),
      /*bias=*/reinterpret_cast<const float*>(extra_data0),
      /*scale=*/reinterpret_cast<const float*>(extra_data1),
      /*rhs_packed=*/packed_weights_ptr,
      /*extra_bytes=*/0, &kai_params);
  if (free_accumulator_init) {
    xnn_release_memory((void*)extra_data0);
  }
}

size_t xnn_packed_stride_kai_qs4_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  return kai_get_rhs_packed_stride_rhs_pack_kxn_qsi4cxp_qs4cxs1s0(k, /*nr=*/1,
                                                                  kr, sr);
}

void xnn_pack_kai_qs4_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const struct xnn_qs8_qc4w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc4w_packing_params*>(params);

  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    // Repack the packing params.
    struct kai_rhs_pack_kxn_qsi4cxp_qs4cxs1s0_params kai_params;
    kai_params.lhs_zero_point = xnn_params->input_zero_point;
    kai_params.rhs_zero_point = xnn_params->kernel_zero_point;

    kai_run_rhs_pack_kxn_qsi4cxp_qs4cxs1s0(
        groups, output_channels, input_channels, nr, kr, sr,
        /*rhs=*/reinterpret_cast<const uint8_t*>(weights),
        /*bias=*/reinterpret_cast<const float*>(extra_data0),
        /*scale=*/reinterpret_cast<const float*>(extra_data1),
        /*rhs_packed=*/packed_weights_ptr,
        /*extra_bytes=*/0, &kai_params);
  } else {
    // Repack the packing params.
    struct kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0_params kai_params;
    kai_params.lhs_zero_point = xnn_params->input_zero_point;
    kai_params.rhs_zero_point = xnn_params->kernel_zero_point;

    kai_run_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(
        groups, output_channels, input_channels, nr, kr, sr,
        /*rhs=*/reinterpret_cast<const uint8_t*>(weights),
        /*bias=*/reinterpret_cast<const float*>(extra_data0),
        /*scale=*/reinterpret_cast<const float*>(extra_data1),
        /*rhs_packed=*/packed_weights_ptr,
        /*extra_bytes=*/0, &kai_params);
  }
}

#if XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI
size_t xnn_packed_stride_kai_qs2_weights_and_biases_sme2(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  (void)unused_block_size;
  (void)unused_k_stride;
  (void)extra_bytes;
  const size_t nr = gemm_config->nr;
  return kai_get_rhs_packed_stride_rhs_pack_nxk_qsu2cxp4vlx4_qsu2cx_neon(
             k, nr, UINT32_C(1) << gemm_config->log2_kr,
             UINT32_C(1) << gemm_config->log2_sr) /
         nr;
}

void xnn_pack_kai_qs2_weights_and_biases_sme2(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  (void)unused_block_size;
  (void)init_extra_data0_fn;
  (void)extra_data0;
  (void)extra_data0_element_size;
  (void)init_extra_data1_fn;
  (void)params;

  if ((flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0) {
    xnn_log_error("KleidiAI QP8/F32/QC2W SME2 packing requires NxK weights");
    return;
  }
  if (input_channels % 32 != 0) {
    xnn_log_error(
        "KleidiAI QP8/F32/QC2W SME2 packing requires K to be a multiple "
        "of 32, got %zu",
        input_channels);
    return;
  }
  if (extra_data1 == nullptr) {
    xnn_log_error("KleidiAI QP8/F32/QC2W SME2 packing requires scales");
    return;
  }

  const size_t nr = gemm_config->nr;
  const size_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const size_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const size_t packed_group_size =
      kai_get_rhs_packed_size_rhs_pack_nxk_qsu2cxp4vlx4_qsu2cx_neon(
          output_channels, input_channels, nr, kr, sr);
  size_t rhs_group_stride = 0;
  if (!xnn_safe_mul(output_channels, (k_stride + 3) / 4, &rhs_group_stride)) {
    xnn_log_error("failed to calculate rhs_group_stride: integer overflow");
    return;
  }
  size_t scale_group_stride = 0;
  if (!xnn_safe_mul(output_channels, extra_data1_element_size,
                    &scale_group_stride)) {
    xnn_log_error("failed to calculate scale_group_stride: integer overflow");
    return;
  }
  const int32_t xnn_qc2w_signed_lut[4] = {0, 1, -2, -1};
  struct kai_rhs_pack_nxk_qsu2cxp4vlx4_qsu2cx_neon_params kai_params;
  kai_params.lhs_zero_point = 1;
  kai_params.rhs_zero_point = 2;

  for (size_t group = 0; group < groups; group++) {
    const uint8_t* group_rhs =
        static_cast<const uint8_t*>(weights) + group * rhs_group_stride;
    const float* group_bias =
        accumulator_init == nullptr
            ? nullptr
            : static_cast<const float*>(accumulator_init) +
                  group * output_channels;
    const float* group_scale = reinterpret_cast<const float*>(
        static_cast<const uint8_t*>(extra_data1) + group * scale_group_stride);
    kai_run_rhs_pack_nxk_qsu2cxp4vlx4_qsu2cx_neon(
        /*num_groups=*/1, output_channels, input_channels, nr, kr, sr,
        group_rhs, group_bias, group_scale,
        static_cast<uint8_t*>(packed_weights_ptr) + group * packed_group_size,
        /*extra_bytes=*/0, &kai_params, xnn_qc2w_signed_lut);
  }
}

#endif  // XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI

#if XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2
size_t xnn_packed_stride_kai_qs8_qc4w_weights_and_biases_sme2(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  struct kai_matmul_pack_rhs_uker_config config = {};
  config.format.nr = gemm_config->nr;
  config.format.kr = UINT32_C(1) << gemm_config->log2_kr;
  config.format.sr = UINT32_C(1) << gemm_config->log2_sr;
  const struct kai_matmul_pack_rhs_uker_api api =
      kai_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme();
  struct kai_matmul_pack_rhs_uker_rhs_packed_dim_args shape = {};
  shape.k = k;
  const size_t n_step = api.get_step(&config).n;
  return api.get_rhs_packed_stride(&config, &shape).n / n_step;
}

void xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  (void)init_extra_data0_fn;
  (void)init_extra_data1_fn;
  (void)extra_data1;
  (void)extra_data1_element_size;
  const struct xnn_qs8_qc4w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc4w_packing_params*>(params);

  if (xnn_params->kernel_zero_point != 0 &&
      xnn_params->kernel_zero_point != 8) {
    xnn_log_error(
        "KleidiAI QS8 QC4W SME2 RHS packing requires a kernel zero point of "
        "0 (signed weights) or 8 (unsigned weights)");
    return;
  }

  if (extra_data0 == NULL) {
    xnn_log_error("KleidiAI QS8 QC4W SME2 RHS packing requires scale data");
    return;
  }

  if ((flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0) {
    assert((flags & XNN_FLAG_TRANSPOSE_WEIGHTS) == 0);
    xnn_log_error("KleidiAI QS8 QC4W SME2 RHS packing requires NxK weights");
    return;
  }

  if (accumulator_init == NULL) {
    xnn_log_error("KleidiAI QS8 QC4W SME2 RHS packing requires bias data");
    return;
  }

  const uint8_t* rhs = (const uint8_t*)weights;
  struct kai_matmul_pack_rhs_uker_config config = {};
  config.format.nr = gemm_config->nr;
  config.format.kr = UINT32_C(1) << gemm_config->log2_kr;
  config.format.sr = UINT32_C(1) << gemm_config->log2_sr;
  struct kai_matmul_pack_rhs_uker_api api;
  if (xnn_params->kernel_zero_point == 0) {
    api = kai_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsi4cx_f32_i32_sme();
  } else {
    api = kai_matmul_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsu4cx_f32_i32_sme();
  }
  struct kai_matmul_pack_rhs_uker_rhs_packed_dim_args packed_shape = {};
  packed_shape.n = output_channels;
  packed_shape.k = input_channels;
  const struct kai_matmul_pack_rhs_uker_rhs_packed_stride_args packed_stride =
      api.get_rhs_packed_stride(&config, &packed_shape);
  const size_t packed_group_size =
      api.get_rhs_packed_size(&config, &packed_shape, &packed_stride);
  const size_t rhs_stride_row = (k_stride + 1) / 2;
  size_t rhs_group_stride = 0;
  if (!xnn_safe_mul(output_channels, rhs_stride_row, &rhs_group_stride)) {
    xnn_log_error("failed to calculate rhs_group_stride: integer overflow");
    return;
  }
  size_t bias_group_stride = 0;
  if (!xnn_safe_mul(output_channels, sizeof(int32_t), &bias_group_stride)) {
    xnn_log_error("failed to calculate bias_group_stride: integer overflow");
    return;
  }
  size_t scale_group_stride = 0;
  if (!xnn_safe_mul(output_channels, extra_data0_element_size,
                    &scale_group_stride)) {
    xnn_log_error("failed to calculate scale_group_stride: integer overflow");
    return;
  }
  // KleidiAI adds k_sum_scale * sum(weights) to each packed bias.
  const int32_t k_sum_scale = -(int32_t)xnn_params->input_zero_point;
  const float scale_multiplier = 1.0f;
#if XNN_ARCH_ARM64 && KLEIDI_PACKBUG
  const size_t nr = api.get_step(&config).n;
#endif

  for (size_t group = 0; group < groups; group++) {
    const uint8_t* group_rhs = rhs + group * rhs_group_stride;
    const void* group_accumulator_init =
        (const uint8_t*)accumulator_init + group * bias_group_stride;
    const void* group_extra_data0 =
        (const uint8_t*)extra_data0 + group * scale_group_stride;

    struct kai_matmul_pack_rhs_uker_args args = {};
    args.shape.n = output_channels;
    args.shape.k = input_channels;
    args.operand.rhs.ptr = group_rhs;
    args.operand.rhs.stride.n = rhs_stride_row;
    args.operand.rhs_packed.ptr =
        (uint8_t*)packed_weights_ptr + group * packed_group_size;
    args.operand.rhs_packed.stride = packed_stride;
    args.operand.bias_n.ptr = group_accumulator_init;
    args.operand.k_sum_scale_global.ptr = &k_sum_scale;
    args.operand.scale_n.ptr = group_extra_data0;
    args.operand.scale_global.ptr = &scale_multiplier;
#if XNN_ARCH_ARM64 && KLEIDI_PACKBUG
    xnn_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsx4cx_f32_i32(
        output_channels, input_channels, nr != 0 ? nr : 8, rhs_stride_row,
        packed_stride.n, group_rhs,
        static_cast<const int32_t*>(group_accumulator_init),
        static_cast<const float*>(group_extra_data0),
        static_cast<uint8_t*>(packed_weights_ptr) + group * packed_group_size,
        k_sum_scale, scale_multiplier, xnn_params->kernel_zero_point);
#else
    api.run(&config, &args);
#endif
  }
}
#endif  // XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2

size_t xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  size_t ret_val =
      kai_get_rhs_packed_stride_rhs_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme(
          k) /
      kai_get_n_step_rhs_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme();
  return ret_val;
}

void transpose_weights_x8(const int8_t* in, int8_t* out, size_t height,
                          size_t width) {
  for (size_t i = 0; i < height; ++i) {
    for (size_t j = 0; j < width; ++j) {
      out[j * height + i] = in[i * width + j];
    }
  }
}

static void transpose_weights_x16(const uint16_t* in, uint16_t* out,
                                  size_t height, size_t width) {
  for (size_t j = 0; j < width; ++j) {
    for (size_t i = 0; i < height; ++i) {
      out[j * height + i] = in[i * width + j];
    }
  }
}

void xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
#if XNN_ARCH_ARM64
  if (!(flags & XNN_FLAG_TRANSPOSE_WEIGHTS) && sr == 1 && kr == 4 && nr != 0 &&
      (nr % 4) == 0 && output_channels > 0 && input_channels > 0 &&
      groups > 0) {
    const struct xnn_qs8_packing_params* xnn_params =
        reinterpret_cast<const struct xnn_qs8_packing_params*>(params);
    pack_kai_qs8_qc8w_nxk_sme_neon(
        output_channels, input_channels, groups, nr, k_stride, accumulator_init,
        weights, extra_data0, extra_data0_element_size, packed_weights_ptr,
        xnn_params->input_zero_point);
    return;
  }
#endif  // XNN_ARCH_ARM64
  size_t rhs_stride = 0;
  if (!xnn_safe_mul(output_channels, sizeof(int8_t), &rhs_stride)) {
    xnn_log_error("failed to calculate rhs_stride: integer overflow");
    return;
  }

  size_t bias_bytes = 0;
  if (!xnn_safe_mul(output_channels, sizeof(int32_t), &bias_bytes)) {
    xnn_log_error(
        "failed to allocate bias substitute buffer for KleidiAI SME: "
        "integer overflow in output_channels");
    return;
  }

  // Some packing kernels assume that the bias is non-null. Allocate a zero
  // initialized array as a workaround if bias is null.
  bool free_accumulator_init = false;
  if (accumulator_init == NULL) {
    accumulator_init = xnn_allocate_zero_memory(bias_bytes);
    if (accumulator_init == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI SME bias substitute "
          "buffer",
          bias_bytes);
      assert(false);
      return;
    }
    free_accumulator_init = true;
  }
  const struct xnn_qs8_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_packing_params*>(params);
  struct kai_rhs_pack_qsi8cx_params kai_params;
  kai_params.lhs_zero_point = xnn_params->input_zero_point;
  kai_params.scale_multiplier = 1.f;
  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    kai_run_rhs_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme(
        groups, output_channels, input_channels, nr, kr, sr, rhs_stride,
        /*rhs=*/weights,
        /*bias=*/accumulator_init,
        /*scale=*/extra_data0,
        /*rhs_packed=*/packed_weights_ptr,
        /*extra_bytes=*/0, &kai_params);
  } else {
    // Transpose the weights until the transpose packing function is ready.
    size_t tmp_elements = 0;
    size_t tmp_bytes = 0;
    if (!xnn_safe_mul(input_channels, output_channels, &tmp_elements) ||
        !xnn_safe_mul(tmp_elements, sizeof(int8_t), &tmp_bytes)) {
      xnn_log_error(
          "failed to allocate weight transpose buffer for KleidiAI SME: "
          "integer overflow");
      if (free_accumulator_init) {
        xnn_release_memory((void*)accumulator_init);
      }
      return;
    }
    int8_t* tmp_data = (int8_t*)xnn_allocate_memory(tmp_bytes);
    if (tmp_data == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI SME weight transpose "
          "buffer",
          tmp_bytes);
      if (free_accumulator_init) {
        xnn_release_memory((void*)accumulator_init);
      }
      assert(false);
      return;
    }
    transpose_weights_x8((const int8_t*)weights, tmp_data, output_channels,
                         input_channels);
    kai_run_rhs_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme(
        groups, output_channels, input_channels, nr, kr, sr, rhs_stride,
        /*rhs=*/tmp_data,
        /*bias=*/accumulator_init,
        /*scale=*/extra_data0,
        /*rhs_packed=*/packed_weights_ptr,
        /*extra_bytes=*/0, &kai_params);
    xnn_release_memory(tmp_data);
  }
  if (free_accumulator_init) {
    xnn_release_memory((void*)accumulator_init);
  }
}

size_t xnn_packed_stride_kai_qs8_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  return kai_get_rhs_packed_stride_rhs_pack_kxn_qsi8cxp_qsi8cx_neon(k, /*nr=*/1,
                                                                    kr, sr);
}

void xnn_pack_kai_qs8_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t unused_k_stride,
    const void* accumulator_init, const void* weights,
    xnn_init_scale_params_fn init_extra_data0_fn, const void* extra_data0,
    size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const struct xnn_qs8_qc8w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc8w_packing_params*>(params);

  // Repack the packing params.
  struct kai_rhs_pack_qsi8cx_params kai_params;
  kai_params.lhs_zero_point = xnn_params->input_zero_point;
  kai_params.scale_multiplier = xnn_params->scale_multiplier;

  size_t weights_channels = 0;
  size_t weights_group_stride = 0;
  if (!xnn_safe_mul(input_channels, output_channels, &weights_channels) ||
      !xnn_safe_mul(weights_channels, sizeof(int8_t), &weights_group_stride)) {
    xnn_log_error("failed to calculate weights_group_stride: integer overflow");
    return;
  }
  const size_t n_stride = round_up(output_channels, nr);
  const size_t packed_stride = xnn_packed_stride_kai_qs8_weights_and_biases(
      gemm_config, input_channels, unused_block_size,
      /*unused_k_stride=*/0,
      extra_data0_element_size + extra_data1_element_size);
  size_t packed_weights_group_stride = 0;
  if (!xnn_safe_mul(n_stride, packed_stride, &packed_weights_group_stride)) {
    xnn_log_error(
        "failed to calculate packed_weights_group_stride: integer overflow");
    return;
  }

  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    for (size_t group = 0; group < groups; group++) {
      kai_run_rhs_pack_kxn_qsi8cxp_qsi8cx_neon(
          /*groups=*/1, output_channels, input_channels, nr, kr, sr,
          /*rhs=*/
          reinterpret_cast<const int8_t*>((uintptr_t)weights +
                                          group * weights_group_stride),
          /*bias=*/
          extra_data0 ? reinterpret_cast<const float*>(extra_data0) +
                            group * output_channels
                      : NULL,
          /*scale=*/
          extra_data1 ? reinterpret_cast<const float*>(extra_data1) +
                            group * output_channels
                      : NULL,
          /*rhs_packed=*/
          (void*)((uintptr_t)packed_weights_ptr +
                  group * packed_weights_group_stride),
          /*extra_bytes=*/0, &kai_params);
    }
  } else {
#if XNN_ARCH_ARM64
    const bool can_use_neon =
        sr == 1 && nr != 0 && (nr % 4) == 0 && (kr == 4 || kr == 8) &&
        kai_params.scale_multiplier == 1.0f &&
        (output_channels == 0 ||
         ((input_channels == 0 || weights != nullptr) &&
          extra_data1 != nullptr && packed_weights_ptr != nullptr));
    if (can_use_neon) {
      if (output_channels == 0) {
        return;
      }
      for (size_t group = 0; group < groups; group++) {
        const int8_t* group_rhs = reinterpret_cast<const int8_t*>(
            (uintptr_t)weights + group * weights_group_stride);
        const float* group_bias =
            extra_data0 ? reinterpret_cast<const float*>(extra_data0) +
                              group * output_channels
                        : nullptr;
        const float* group_scale = reinterpret_cast<const float*>(extra_data1) +
                                   group * output_channels;
        void* group_packed = (void*)((uintptr_t)packed_weights_ptr +
                                     group * packed_weights_group_stride);
        pack_kai_qs8_nxk_qp8_neon(output_channels, input_channels, nr, kr,
                                  /*rhs_row_stride=*/input_channels, group_rhs,
                                  group_bias, group_scale, group_packed,
                                  kai_params.lhs_zero_point,
                                  /*scale_multiplier=*/1.0f);
      }
      return;
    }
#endif  // XNN_ARCH_ARM64
    for (size_t group = 0; group < groups; group++) {
      kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon(
          /*groups=*/1, output_channels, input_channels, nr, kr, sr,
          /*rhs=*/
          reinterpret_cast<const int8_t*>((uintptr_t)weights +
                                          group * weights_group_stride),
          /*bias=*/
          extra_data0 ? reinterpret_cast<const float*>(extra_data0) +
                            group * output_channels
                      : NULL,
          /*scale=*/
          extra_data1 ? reinterpret_cast<const float*>(extra_data1) +
                            group * output_channels
                      : NULL,
          /*rhs_packed=*/
          (void*)((uintptr_t)packed_weights_ptr +
                  group * packed_weights_group_stride),
          /*extra_bytes=*/0, &kai_params);
    }
  }
}

size_t xnn_packed_stride_kai_f16_weights_and_biases(
    const struct xnn_gemm_config* unused_gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride,
    size_t unused_extra_bytes) {
  size_t ret_val =
      kai_get_rhs_packed_stride_rhs_pack_kxn_x16p2vlx2b_x16_x16_sme(k) /
      kai_get_n_step_rhs_pack_kxn_x16p2vlx2b_x16_x16_sme();
  return ret_val;
}

void xnn_pack_kai_f16_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  assert(extra_data0 == nullptr);
  assert(extra_data1 == nullptr);
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;

  size_t bias_bytes = 0;
  if (!xnn_safe_mul(output_channels, sizeof(xnn_float16), &bias_bytes)) {
    xnn_log_error(
        "failed to allocate bias substitute buffer for KleidiAI SME: "
        "integer overflow in output_channels");
    return;
  }

  // Some packing kernels assume that the bias is non-null. Allocate a zero
  // initialized array as a workaround if bias is null.
  bool free_accumulator_init = false;
  if (accumulator_init == NULL) {
    accumulator_init = xnn_allocate_zero_memory(bias_bytes);
    if (accumulator_init == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI SME bias substitute "
          "buffer",
          bias_bytes);
      assert(false);
      return;
    }
    free_accumulator_init = true;
  }

  size_t rhs_stride = 0;
  if (!xnn_safe_mul(k_stride, sizeof(xnn_float16), &rhs_stride)) {
    xnn_log_error("failed to calculate rhs_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }
  size_t weights_channels = 0;
  size_t weights_group_stride = 0;
  if (!xnn_safe_mul(input_channels, output_channels, &weights_channels) ||
      !xnn_safe_mul(weights_channels, sizeof(xnn_float16),
                    &weights_group_stride)) {
    xnn_log_error("failed to calculate weights_group_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }
  const size_t n_stride = round_up(output_channels, nr);
  const size_t packed_stride = xnn_packed_stride_kai_f16_weights_and_biases(
      gemm_config, input_channels, unused_block_size,
      /*unused_k_stride=*/0, /*unused_extra_bytes=*/0);
  size_t packed_weights_group_stride = 0;
  if (!xnn_safe_mul(n_stride, packed_stride, &packed_weights_group_stride)) {
    xnn_log_error(
        "failed to calculate packed_weights_group_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }

  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    for (size_t group = 0; group < groups; group++) {
      kai_run_rhs_pack_kxn_x16p2vlx2b_x16_x16_sme(
          /*groups=*/1, output_channels, input_channels, nr, kr, sr, rhs_stride,
          /*rhs=*/
          (const void*)((uintptr_t)weights + group * weights_group_stride),
          /*bias=*/
          free_accumulator_init
              ? accumulator_init
              : (const xnn_float16*)(accumulator_init) +
                    group * output_channels,
          /*scale=*/NULL,
          /*rhs_packed=*/
          (void*)((uintptr_t)packed_weights_ptr +
                  group * packed_weights_group_stride),
          /*extra_bytes=*/0, /*params=*/NULL);
    }
  } else {
    for (size_t group = 0; group < groups; group++) {
      kai_run_rhs_pack_nxk_x16p2vlx2b_x16_x16_sme(
          /*groups=*/1, output_channels, input_channels, nr, kr, sr, rhs_stride,
          /*rhs=*/
          (const void*)((uintptr_t)weights + group * weights_group_stride),
          /*bias=*/
          free_accumulator_init
              ? accumulator_init
              : (const xnn_float16*)(accumulator_init) +
                    group * output_channels,
          /*scale=*/NULL,
          /*rhs_packed=*/
          (void*)((uintptr_t)packed_weights_ptr +
                  group * packed_weights_group_stride),
          /*extra_bytes=*/0, /*params=*/NULL);
    }
  }
  if (free_accumulator_init) {
    xnn_release_memory((void*)accumulator_init);
  }
}

static struct kai_matmul_pack_rhs_uker_api xnn_kleidiai_pf32_rhs_pack_api(
    uint32_t flags) {
  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    return kai_matmul_pack_rhs_kxn_x32p4vsx1bx32_x32_x32_sme();
  }
  return kai_matmul_pack_rhs_nxk_x32p4vsx1bx32_x32_x32_sme();
}

static size_t xnn_kleidiai_pf32_rhs_packed_stride(size_t k) {
  const struct kai_matmul_pack_rhs_uker_config config = {};
  const struct kai_matmul_pack_rhs_uker_api api =
      kai_matmul_pack_rhs_nxk_x32p4vsx1bx32_x32_x32_sme();
  struct kai_matmul_pack_rhs_uker_rhs_packed_dim_args shape = {};
  shape.n = api.get_step(&config).n;
  shape.k = k;
  const struct kai_matmul_pack_rhs_uker_rhs_packed_stride_args stride =
      api.get_rhs_packed_stride(&config, &shape);
  return stride.n / shape.n;
}

size_t xnn_packed_stride_kai_f32_weights_and_biases_sme(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  (void)gemm_config;
  (void)unused_block_size;
  (void)unused_k_stride;
  (void)extra_bytes;
  return kai_get_rhs_packed_stride_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme(
             k) /
         kai_get_n_step_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme();
}

void xnn_pack_kai_f32_weights_and_biases_sme(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  assert(extra_data0 == nullptr);
  assert(extra_data1 == nullptr);
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;

  size_t bias_bytes = 0;
  if (!xnn_safe_mul(output_channels, sizeof(float), &bias_bytes)) {
    xnn_log_error(
        "failed to allocate bias substitute buffer for KleidiAI SME: "
        "integer overflow in output_channels");
    return;
  }

  // Some packing kernels assume that the bias is non-null. Allocate a zero
  // initialized array as a workaround if bias is null.
  bool free_accumulator_init = false;
  if (accumulator_init == NULL) {
    accumulator_init = xnn_allocate_zero_memory(bias_bytes);
    if (accumulator_init == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI SME bias substitute "
          "buffer",
          bias_bytes);
      assert(false);
      return;
    }
    free_accumulator_init = true;
  }

  size_t rhs_stride = 0;
  if (!xnn_safe_mul(k_stride, sizeof(float), &rhs_stride)) {
    xnn_log_error("failed to calculate rhs_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }
  size_t weights_channels = 0;
  size_t weights_group_stride = 0;
  if (!xnn_safe_mul(input_channels, output_channels, &weights_channels) ||
      !xnn_safe_mul(weights_channels, sizeof(float), &weights_group_stride)) {
    xnn_log_error("failed to calculate weights_group_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }
  const size_t n_stride = round_up(output_channels, nr);
  const size_t packed_stride =
      xnn_packed_stride_kai_f32_weights_and_biases_sme(
          gemm_config, input_channels, unused_block_size,
          /*unused_k_stride=*/0, /*unused_extra_bytes=*/0);
  size_t packed_weights_group_stride = 0;
  if (!xnn_safe_mul(n_stride, packed_stride, &packed_weights_group_stride)) {
    xnn_log_error(
        "failed to calculate packed_weights_group_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }

  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    for (size_t group = 0; group < groups; group++) {
      kai_run_rhs_pack_kxn_f32p2vlx1biasf32_f32_f32_sme(
          /*groups=*/1, output_channels, input_channels, nr, kr, sr, rhs_stride,
          /*rhs=*/
          (const void*)((uintptr_t)weights + group * weights_group_stride),
          /*bias=*/
          free_accumulator_init
              ? accumulator_init
              : (const float*)(accumulator_init) + group * output_channels,
          /*scale=*/NULL,
          /*rhs_packed=*/
          (void*)((uintptr_t)packed_weights_ptr +
                  group * packed_weights_group_stride),
          /*extra_bytes=*/0, /*params=*/NULL);
    }
  } else {
    for (size_t group = 0; group < groups; group++) {
      kai_run_rhs_pack_nxk_f32p2vlx1biasf32_f32_f32_sme(
          /*groups=*/1, output_channels, input_channels, nr, kr, sr, rhs_stride,
          /*rhs=*/
          (const void*)((uintptr_t)weights + group * weights_group_stride),
          /*bias=*/
          free_accumulator_init
              ? accumulator_init
              : (const float*)(accumulator_init) + group * output_channels,
          /*scale=*/NULL,
          /*rhs_packed=*/
          (void*)((uintptr_t)packed_weights_ptr +
                  group * packed_weights_group_stride),
          /*extra_bytes=*/0, /*params=*/NULL);
    }
  }
  if (free_accumulator_init) {
    xnn_release_memory((void*)accumulator_init);
  }
}

size_t xnn_packed_stride_kai_f32_weights_and_biases_sme2(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  (void)gemm_config;
  (void)unused_block_size;
  (void)unused_k_stride;
  (void)extra_bytes;
  return xnn_kleidiai_pf32_rhs_packed_stride(k);
}

void xnn_pack_kai_f32_weights_and_biases_sme2(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  assert(extra_data0 == nullptr);
  assert(extra_data1 == nullptr);
  const uint32_t nr = gemm_config->nr;

  size_t bias_bytes = 0;
  if (!xnn_safe_mul(output_channels, sizeof(float), &bias_bytes)) {
    xnn_log_error(
        "failed to allocate bias substitute buffer for KleidiAI SME2: "
        "integer overflow in output_channels");
    return;
  }

  // Some packing kernels assume that the bias is non-null. Allocate a zero
  // initialized array as a workaround if bias is null.
  bool free_accumulator_init = false;
  if (accumulator_init == NULL) {
    accumulator_init = xnn_allocate_zero_memory(bias_bytes);
    if (accumulator_init == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI SME2 bias substitute "
          "buffer",
          bias_bytes);
      return;
    }
    free_accumulator_init = true;
  }

  size_t rhs_stride = 0;
  if (!xnn_safe_mul(k_stride, sizeof(float), &rhs_stride)) {
    xnn_log_error("failed to calculate rhs_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }
  size_t weights_channels = 0;
  size_t weights_group_stride = 0;
  if (!xnn_safe_mul(input_channels, output_channels, &weights_channels) ||
      !xnn_safe_mul(weights_channels, sizeof(float), &weights_group_stride)) {
    xnn_log_error("failed to calculate weights_group_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }
  const size_t n_stride = round_up(output_channels, nr);
  const size_t packed_stride_size =
      xnn_packed_stride_kai_f32_weights_and_biases_sme2(
          gemm_config, input_channels, unused_block_size,
          /*unused_k_stride=*/0,
          /*unused_extra_bytes=*/0);
  size_t packed_weights_group_stride = 0;
  if (!xnn_safe_mul(n_stride, packed_stride_size,
                    &packed_weights_group_stride)) {
    xnn_log_error(
        "failed to calculate packed_weights_group_stride: integer overflow");
    if (free_accumulator_init) {
      xnn_release_memory((void*)accumulator_init);
    }
    return;
  }

  const struct kai_matmul_pack_rhs_uker_config config = {};
  const struct kai_matmul_pack_rhs_uker_api api =
      xnn_kleidiai_pf32_rhs_pack_api(flags);
  struct kai_matmul_pack_rhs_uker_rhs_packed_dim_args packed_shape = {};
  packed_shape.n = output_channels;
  packed_shape.k = input_channels;
  const struct kai_matmul_pack_rhs_uker_rhs_packed_stride_args packed_stride =
      api.get_rhs_packed_stride(&config, &packed_shape);

  for (size_t group = 0; group < groups; ++group) {
    struct kai_matmul_pack_rhs_uker_args args = {};
    args.shape.n = output_channels;
    args.shape.k = input_channels;
    args.operand.rhs.ptr =
        (const void*)((uintptr_t)weights + group * weights_group_stride);
    args.operand.rhs_packed.ptr = (void*)((uintptr_t)packed_weights_ptr +
                                          group * packed_weights_group_stride);
    args.operand.rhs_packed.stride = packed_stride;
    args.operand.bias_n.ptr =
        free_accumulator_init
            ? accumulator_init
            : (const float*)(accumulator_init) + group * output_channels;
    if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
      args.operand.rhs.stride.n = sizeof(float);
      args.operand.rhs.stride.k = rhs_stride;
    } else {
      args.operand.rhs.stride.n = rhs_stride;
      args.operand.rhs.stride.k = sizeof(float);
    }
    api.run(&config, &args);
  }
  if (free_accumulator_init) {
    xnn_release_memory((void*)accumulator_init);
  }
}

size_t xnn_packed_stride_kai_qb4_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t k, size_t block_size,
    size_t unused_k_stride, size_t extra_bytes) {
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const uint32_t nr = gemm_config->nr;

  // We want the weight stride with nr = 1, but kleidi enforces a constraint
  // where nr % 4 == 0. So instead we give nr to get the nr-scaled stride, and
  // divide by nr to scaled down the stride.
  const size_t nr_scaled_packed_stride =
      kai_get_rhs_packed_stride_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
          k, nr, kr, sr, block_size, kai_datatype::kai_dt_bf16);

  return nr_scaled_packed_stride / nr;
}

#if XNN_ARCH_ARM64
extern "C++" {
// Packs NxK blockwise 4-bit weights, BF16 scales, reduction sums, and optional
// FP32 biases into the KleidiAI qsi4c32p_qsu4c32s1s0 layout (nrx8 for
// block_depth == 8, nrx4 for block_depth == 4). Supports both signed
// (kernel_zero_point == 0) and unsigned (kernel_zero_point == 8) int4 weights
// natively in a single NEON pass without a scratch conversion buffer.
template <bool kSigned, uint32_t kBlockDepth>
static void pack_kai_qb4_nxk_neon(size_t output_channels, size_t input_channels,
                                  uint32_t nr, size_t block_size,
                                  const uint8_t* rhs, size_t rhs_stride,
                                  const float* bias, const uint16_t* scales,
                                  void* rhs_packed) {
  static_assert(kBlockDepth == 4 || kBlockDepth == 8,
                "kBlockDepth must be 4 or 8");
  if (output_channels == 0 || input_channels == 0) {
    return;
  }
  const size_t num_blocks = input_channels / block_size;
  const size_t block_k_bytes = block_size / 2;
  const size_t num_panels = divide_round_up(output_channels, nr);

  size_t block_weight_bytes = 0;
  size_t block_scale_bytes = 0;
  size_t packed_block_stride = 0;
  size_t packed_blocks_bytes = 0;
  size_t trailer_bytes = 0;
  size_t packed_panel_stride = 0;
  size_t total_packed_bytes = 0;
  size_t total_rhs_bytes = 0;
  size_t total_scales = 0;
  size_t total_scales_bytes = 0;
  size_t total_bias_bytes = 0;
  size_t strip_stride = 0;
  size_t chunk_stride = 0;
  if (!xnn_safe_mul(nr, block_k_bytes, &block_weight_bytes) ||
      !xnn_safe_mul(nr, sizeof(uint16_t), &block_scale_bytes) ||
      !xnn_safe_add(block_weight_bytes, block_scale_bytes,
                    &packed_block_stride) ||
      !xnn_safe_mul(num_blocks, packed_block_stride, &packed_blocks_bytes) ||
      !xnn_safe_mul(nr, 2 * sizeof(float), &trailer_bytes) ||
      !xnn_safe_add(packed_blocks_bytes, trailer_bytes, &packed_panel_stride) ||
      !xnn_safe_mul(num_panels, packed_panel_stride, &total_packed_bytes) ||
      !xnn_safe_mul(output_channels, rhs_stride, &total_rhs_bytes) ||
      !xnn_safe_mul(output_channels, num_blocks, &total_scales) ||
      !xnn_safe_mul(total_scales, sizeof(uint16_t), &total_scales_bytes) ||
      (bias != nullptr &&
       !xnn_safe_mul(output_channels, sizeof(float), &total_bias_bytes)) ||
      !xnn_safe_mul(nr, kBlockDepth, &strip_stride) ||
      !xnn_safe_mul(nr, 16, &chunk_stride)) {
    assert(false);
    xnn_log_error("KleidiAI QB4W NEON RHS packing buffer size overflow");
    return;
  }

  const uint8x16_t vlow_mask = vdupq_n_u8(0x0F);
  const uint8x16_t vsign_nibble = vdupq_n_u8(0x08);
  const uint8x16_t vsign_byte = vdupq_n_u8(0x88);

  uint8_t* out_panel = reinterpret_cast<uint8_t*>(rhs_packed);
  for (size_t panel = 0; panel < num_panels; ++panel) {
    const size_t n_base = panel * nr;
    uint8_t* row_sums_out = out_panel + packed_blocks_bytes;
    uint8_t* bias_out = row_sums_out + nr * sizeof(float);

    for (size_t nr_idx = 0; nr_idx < nr; nr_idx += 4) {
      const size_t n0 = min(n_base + nr_idx + 0, output_channels - 1);
      const size_t n1 = min(n_base + nr_idx + 1, output_channels - 1);
      const size_t n2 = min(n_base + nr_idx + 2, output_channels - 1);
      const size_t n3 = min(n_base + nr_idx + 3, output_channels - 1);

      const uint8_t* src0 = rhs + n0 * rhs_stride;
      const uint8_t* src1 = rhs + n1 * rhs_stride;
      const uint8_t* src2 = rhs + n2 * rhs_stride;
      const uint8_t* src3 = rhs + n3 * rhs_stride;

      const size_t scale_base0 = n0 * num_blocks;
      const size_t scale_base1 = n1 * num_blocks;
      const size_t scale_base2 = n2 * num_blocks;
      const size_t scale_base3 = n3 * num_blocks;

      float sum0 = 0.0f;
      float sum1 = 0.0f;
      float sum2 = 0.0f;
      float sum3 = 0.0f;

      uint8_t* out_block = out_panel;
      for (size_t b = 0; b < num_blocks; ++b) {
        int64_t ksum0 = 0;
        int64_t ksum1 = 0;
        int64_t ksum2 = 0;
        int64_t ksum3 = 0;

        uint8_t* dst_chunk = out_block + nr_idx * kBlockDepth;
        for (size_t k_byte = 0; k_byte < block_k_bytes; k_byte += 16) {
          const uint8x16_t raw0 = vld1q_u8(src0 + k_byte);
          const uint8x16_t raw1 = vld1q_u8(src1 + k_byte);
          const uint8x16_t raw2 = vld1q_u8(src2 + k_byte);
          const uint8x16_t raw3 = vld1q_u8(src3 + k_byte);

          auto pack_row = [&](uint8x16_t raw, int64_t& ksum) -> uint8x16_t {
            const uint8x16_t lo = vandq_u8(raw, vlow_mask);
            const uint8x16_t hi = vshrq_n_u8(raw, 4);
            const uint8x16_t z0 = vzip1q_u8(lo, hi);
            const uint8x16_t z1 = vzip2q_u8(lo, hi);
            uint8x16_t packed = vsliq_n_u8(z0, z1, 4);
            if (kSigned) {
              const uint8x16_t u_sum = vaddq_u8(veorq_u8(lo, vsign_nibble),
                                                veorq_u8(hi, vsign_nibble));
              ksum += static_cast<int32_t>(vaddlvq_u8(u_sum)) - 32 * 8;
            } else {
              const uint8x16_t u_sum = vaddq_u8(lo, hi);
              ksum += static_cast<int32_t>(vaddlvq_u8(u_sum)) - 32 * 8;
              packed = veorq_u8(packed, vsign_byte);
            }
            return packed;
          };

          const uint8x16_t p0 = pack_row(raw0, ksum0);
          const uint8x16_t p1 = pack_row(raw1, ksum1);
          const uint8x16_t p2 = pack_row(raw2, ksum2);
          const uint8x16_t p3 = pack_row(raw3, ksum3);

          if (kBlockDepth == 8) {
            vst1q_u8(dst_chunk + 0,
                     vcombine_u8(vget_low_u8(p0), vget_low_u8(p1)));
            vst1q_u8(dst_chunk + 16,
                     vcombine_u8(vget_low_u8(p2), vget_low_u8(p3)));
            vst1q_u8(dst_chunk + strip_stride + 0,
                     vcombine_u8(vget_high_u8(p0), vget_high_u8(p1)));
            vst1q_u8(dst_chunk + strip_stride + 16,
                     vcombine_u8(vget_high_u8(p2), vget_high_u8(p3)));
          } else {
            const uint32x4_t u0 = vreinterpretq_u32_u8(p0);
            const uint32x4_t u1 = vreinterpretq_u32_u8(p1);
            const uint32x4_t u2 = vreinterpretq_u32_u8(p2);
            const uint32x4_t u3 = vreinterpretq_u32_u8(p3);
            const uint32x4_t t01_lo = vzip1q_u32(u0, u1);
            const uint32x4_t t23_lo = vzip1q_u32(u2, u3);
            const uint32x4_t t01_hi = vzip2q_u32(u0, u1);
            const uint32x4_t t23_hi = vzip2q_u32(u2, u3);
            vst1q_u8(dst_chunk + 0 * strip_stride,
                     vreinterpretq_u8_u32(vcombine_u32(vget_low_u32(t01_lo),
                                                       vget_low_u32(t23_lo))));
            vst1q_u8(dst_chunk + 1 * strip_stride,
                     vreinterpretq_u8_u32(vcombine_u32(vget_high_u32(t01_lo),
                                                       vget_high_u32(t23_lo))));
            vst1q_u8(dst_chunk + 2 * strip_stride,
                     vreinterpretq_u8_u32(vcombine_u32(vget_low_u32(t01_hi),
                                                       vget_low_u32(t23_hi))));
            vst1q_u8(dst_chunk + 3 * strip_stride,
                     vreinterpretq_u8_u32(vcombine_u32(vget_high_u32(t01_hi),
                                                       vget_high_u32(t23_hi))));
          }
          dst_chunk += chunk_stride;
        }

        uint8_t* scale_out = out_block + block_weight_bytes;
        const uint16_t s0 = unaligned_indexed_load_u16(scales, scale_base0 + b);
        const uint16_t s1 = unaligned_indexed_load_u16(scales, scale_base1 + b);
        const uint16_t s2 = unaligned_indexed_load_u16(scales, scale_base2 + b);
        const uint16_t s3 = unaligned_indexed_load_u16(scales, scale_base3 + b);
        unaligned_indexed_store_u16(scale_out, nr_idx + 0, s0);
        unaligned_indexed_store_u16(scale_out, nr_idx + 1, s1);
        unaligned_indexed_store_u16(scale_out, nr_idx + 2, s2);
        unaligned_indexed_store_u16(scale_out, nr_idx + 3, s3);

        sum0 += static_cast<float>(ksum0) * math_cvt_fp32_bf16(s0);
        sum1 += static_cast<float>(ksum1) * math_cvt_fp32_bf16(s1);
        sum2 += static_cast<float>(ksum2) * math_cvt_fp32_bf16(s2);
        sum3 += static_cast<float>(ksum3) * math_cvt_fp32_bf16(s3);

        src0 += block_k_bytes;
        src1 += block_k_bytes;
        src2 += block_k_bytes;
        src3 += block_k_bytes;
        out_block += packed_block_stride;
      }

      unaligned_indexed_store_f32(row_sums_out, nr_idx + 0, sum0);
      unaligned_indexed_store_f32(row_sums_out, nr_idx + 1, sum1);
      unaligned_indexed_store_f32(row_sums_out, nr_idx + 2, sum2);
      unaligned_indexed_store_f32(row_sums_out, nr_idx + 3, sum3);

      if (bias == nullptr) {
        unaligned_indexed_store_f32(bias_out, nr_idx + 0, 0.0f);
        unaligned_indexed_store_f32(bias_out, nr_idx + 1, 0.0f);
        unaligned_indexed_store_f32(bias_out, nr_idx + 2, 0.0f);
        unaligned_indexed_store_f32(bias_out, nr_idx + 3, 0.0f);
      } else {
        unaligned_indexed_store_f32(bias_out, nr_idx + 0,
                                    unaligned_indexed_load_f32(bias, n0));
        unaligned_indexed_store_f32(bias_out, nr_idx + 1,
                                    unaligned_indexed_load_f32(bias, n1));
        unaligned_indexed_store_f32(bias_out, nr_idx + 2,
                                    unaligned_indexed_load_f32(bias, n2));
        unaligned_indexed_store_f32(bias_out, nr_idx + 3,
                                    unaligned_indexed_load_f32(bias, n3));
      }
    }
    out_panel += packed_panel_stride;
  }
}
}  // extern "C++"
#endif  // XNN_ARCH_ARM64

void xnn_pack_kai_qb4_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const uint32_t planes = gemm_config->planes;
  const struct xnn_qs8_qc4w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc4w_packing_params*>(params);

  if (block_size == 0) {
    xnn_log_error("KleidiAI QB4 RHS packing requires non-zero block_size");
    return;
  }

  size_t rhs_stride = divide_round_up(k_stride, 2);
  size_t blocks_per_row = divide_round_up(input_channels, block_size);
  const float* kai_bias = reinterpret_cast<const float*>(
      extra_data0 != nullptr ? extra_data0 : accumulator_init);
  size_t scale_stride = 0;
  if (!xnn_safe_mul(blocks_per_row, sizeof(uint16_t), &scale_stride)) {
    xnn_log_error("failed to calculate scale_stride: integer overflow");
    return;
  }

  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    struct kai_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0_params kai_params;
    kai_params.lhs_zero_point = xnn_params->input_zero_point;
    kai_params.rhs_zero_point = xnn_params->kernel_zero_point;
    kai_params.scale_dt = kai_datatype::kai_dt_bf16;
    kai_run_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0(
        groups, output_channels, input_channels, nr, kr, sr,
        /*bl=*/block_size,
        /*rhs=*/reinterpret_cast<const uint8_t*>(weights), rhs_stride,
        /*bias=*/kai_bias,
        /*scale=*/reinterpret_cast<const uint16_t*>(extra_data1),
        /*scale_stride=*/scale_stride,
        /*rhs_packed=*/packed_weights_ptr,
        /*extra_bytes=*/0, &kai_params);
  } else {
    const uint8_t* rhs_u8 = reinterpret_cast<const uint8_t*>(weights);
    const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(extra_data1);
    bool packed_with_neon = false;
#if XNN_ARCH_ARM64
    const uint32_t block_depth = kr / sr;
    const bool signed_weights = xnn_params->kernel_zero_point == 0;
    const bool can_use_neon =
        groups == 1 && nr != 0 && (nr % 4) == 0 && block_size != 0 &&
        (block_size % 32) == 0 && (input_channels % block_size) == 0 &&
        k_stride >= input_channels && (block_size % kr) == 0 &&
        (kr % sr) == 0 &&
        (signed_weights || xnn_params->kernel_zero_point == 8) &&
        xnn_params->input_zero_point == 1 &&
        (output_channels == 0 || input_channels == 0 ||
         (rhs_u8 != nullptr && scales_u16 != nullptr &&
          packed_weights_ptr != nullptr));
    if (can_use_neon && block_depth == 8) {
      if (signed_weights) {
        pack_kai_qb4_nxk_neon</*kSigned=*/true, /*kBlockDepth=*/8>(
            output_channels, input_channels, nr, block_size, rhs_u8, rhs_stride,
            kai_bias, scales_u16, packed_weights_ptr);
      } else {
        pack_kai_qb4_nxk_neon</*kSigned=*/false, /*kBlockDepth=*/8>(
            output_channels, input_channels, nr, block_size, rhs_u8, rhs_stride,
            kai_bias, scales_u16, packed_weights_ptr);
      }
      packed_with_neon = true;
    } else if (can_use_neon && block_depth == 4) {
      if (signed_weights) {
        pack_kai_qb4_nxk_neon</*kSigned=*/true, /*kBlockDepth=*/4>(
            output_channels, input_channels, nr, block_size, rhs_u8, rhs_stride,
            kai_bias, scales_u16, packed_weights_ptr);
      } else {
        pack_kai_qb4_nxk_neon</*kSigned=*/false, /*kBlockDepth=*/4>(
            output_channels, input_channels, nr, block_size, rhs_u8, rhs_stride,
            kai_bias, scales_u16, packed_weights_ptr);
      }
      packed_with_neon = true;
    }
#endif  // XNN_ARCH_ARM64
    if (!packed_with_neon) {
      // Repack the packing params.
      struct kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params kai_params;
      kai_params.lhs_zero_point = xnn_params->input_zero_point;
      kai_params.rhs_zero_point = xnn_params->kernel_zero_point;
      kai_params.scale_dt = kai_datatype::kai_dt_bf16;
      kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(
          groups, output_channels, input_channels, nr, kr, sr,
          /*bl=*/block_size,
          /*rhs=*/rhs_u8, rhs_stride,
          /*bias=*/kai_bias,
          /*scale=*/scales_u16,
          /*scale_stride=*/scale_stride,
          /*rhs_packed=*/packed_weights_ptr,
          /*extra_bytes=*/0, &kai_params);
    }
  }

  if (extra_data0 != nullptr && accumulator_init != nullptr) {
    size_t packed_k_stride = round_up_po2(input_channels, kr * sr);
    if (1 < planes) {
      input_channels = round_up_po2(input_channels, planes);
      packed_k_stride = round_up_po2(input_channels, kr * sr * planes);
      packed_k_stride = round_up_po2(packed_k_stride, 2) >> 1;
    }
    const size_t weights_stride = xnn_packed_stride_kai_qb4_weights_and_biases(
        gemm_config, input_channels, block_size, packed_k_stride, 0);
    void* weights_start = (void*)((uintptr_t)packed_weights_ptr +
                                  nr * (weights_stride - sizeof(float)));
    xnn_init_qs8_qc8w_scale_fp32_params(
        output_channels, nr, nr * weights_stride,
        (const float*)accumulator_init, weights_start);
  }
}

#if XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI
size_t xnn_packed_stride_kai_qb4_weights_and_biases_sme2(
    const struct xnn_gemm_config* gemm_config, size_t k, size_t block_size,
    size_t unused_k_stride, size_t extra_bytes) {
  (void)unused_k_stride;
  (void)extra_bytes;
  if (gemm_config == nullptr || gemm_config->log2_kr >= 32 ||
      gemm_config->log2_sr >= 32) {
    return SIZE_MAX;
  }
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const uint32_t nr = gemm_config->nr;
  // TODO: Remove this pre-check once upstream KleidiAI guards
  // kai_get_rhs_packed_stride_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon
  // against size_t overflow when scaling by nr.
  if (nr == 0 || (nr % 4) != 0 || block_size == 0 || (block_size % 32) != 0 ||
      (block_size % kr) != 0 || (k % block_size) != 0) {
    return SIZE_MAX;
  }
  const size_t num_blocks_per_row = k / block_size;
  size_t bytes_per_block = 0;
  size_t blocks_bytes = 0;
  size_t per_row_bytes = 0;
  size_t nr_scaled_bytes = 0;
  if (!xnn_safe_add(block_size / 2, sizeof(uint16_t), &bytes_per_block) ||
      !xnn_safe_mul(bytes_per_block, num_blocks_per_row, &blocks_bytes) ||
      !xnn_safe_add(blocks_bytes, 2 * sizeof(float), &per_row_bytes) ||
      !xnn_safe_mul(per_row_bytes, nr, &nr_scaled_bytes)) {
    return SIZE_MAX;
  }
  return kai_get_rhs_packed_stride_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
             k, nr, kr, sr, block_size, kai_datatype::kai_dt_bf16) /
         nr;
}

void xnn_pack_kai_qb4_weights_and_biases_sme2(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  (void)init_extra_data0_fn;
  (void)extra_data0;
  (void)extra_data0_element_size;
  (void)init_extra_data1_fn;
  (void)extra_data1_element_size;
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const struct xnn_qs8_qc4w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc4w_packing_params*>(params);
  if (groups != 1) {
    assert(groups == 1);
    xnn_log_error(
        "KleidiAI QP8/F32/QB4W SME2 packing requires groups == 1, got %zu",
        groups);
    return;
  }
  // TODO: Support signed int4 (kernel_zero_point == 0) directly once upstream
  // KleidiAI provides native qsi4c32 s1s0 blockwise packers.
  if (xnn_params == nullptr || xnn_params->kernel_zero_point != 8) {
    assert(xnn_params != nullptr && xnn_params->kernel_zero_point == 8);
    xnn_log_error(
        "KleidiAI QP8/F32/QB4W SME2 packing requires unsigned weights "
        "(kernel_zero_point == 8)");
    return;
  }
  if (extra_data1 == nullptr || block_size == 0) {
    assert(extra_data1 != nullptr && block_size != 0);
    xnn_log_error(
        "KleidiAI QP8/F32/QB4W SME2 packing requires scales and non-zero "
        "block_size");
    return;
  }

  const size_t rhs_stride = divide_round_up(k_stride, 2);
  const size_t blocks_per_row = divide_round_up(input_channels, block_size);
  const size_t scale_stride = blocks_per_row * sizeof(uint16_t);
  const uint8_t* weights_u8 = reinterpret_cast<const uint8_t*>(weights);
  const uint16_t* scales_u16 = reinterpret_cast<const uint16_t*>(extra_data1);
  const float* bias = reinterpret_cast<const float*>(accumulator_init);

  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    if (nr == 0 || (nr % 16) != 0) {
      assert(nr != 0 && (nr % 16) == 0);
      xnn_log_error(
          "KleidiAI QP8/F32/QB4W SME2 KxN packing requires nr to be a "
          "non-zero multiple of 16, got %zu",
          static_cast<size_t>(nr));
      return;
    }
    // TODO: Allow unpadded transposed n_stride (k_stride = output_channels)
    // once upstream KleidiAI fixes
    // kai_run_rhs_pack_kxn_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon to guard partial
    // 16-column tail iterations instead of issuing unconditional 8-byte
    // vld1_u8 loads at clamped n - 1 (which over-reads by up to 7 bytes when
    // output_channels % nr != 0).
    size_t min_rhs_stride = 0;
    if (!xnn_safe_mul(divide_round_up(output_channels, nr), nr / 2,
                      &min_rhs_stride) ||
        rhs_stride < min_rhs_stride) {
      assert(false && "KleidiAI QB4 SME2 KxN packing requires padded k_stride");
      xnn_log_error(
          "KleidiAI QP8/F32/QB4W SME2 KxN packing requires k_stride >= "
          "round_up(output_channels=%zu, nr=%zu), got rhs_stride=%zu",
          output_channels, static_cast<size_t>(nr), rhs_stride);
      return;
    }
    struct kai_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0_params kai_params;
    kai_params.lhs_zero_point = xnn_params->input_zero_point;
    kai_params.rhs_zero_point = xnn_params->kernel_zero_point;
    kai_params.scale_dt = kai_datatype::kai_dt_bf16;
    kai_run_rhs_pack_kxn_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
        groups, output_channels, input_channels, nr, kr, sr,
        /*bl=*/block_size,
        /*rhs=*/weights_u8, rhs_stride,
        /*bias=*/bias,
        /*scale=*/scales_u16,
        /*scale_stride=*/scale_stride,
        /*rhs_packed=*/packed_weights_ptr,
        /*extra_bytes=*/0, &kai_params);
  } else {
    struct kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params kai_params;
    kai_params.lhs_zero_point = xnn_params->input_zero_point;
    kai_params.rhs_zero_point = xnn_params->kernel_zero_point;
    kai_params.scale_dt = kai_datatype::kai_dt_bf16;
    kai_run_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon(
        groups, output_channels, input_channels, nr, kr, sr,
        /*bl=*/block_size,
        /*rhs=*/weights_u8, rhs_stride,
        /*bias=*/bias,
        /*scale=*/scales_u16,
        /*scale_stride=*/scale_stride,
        /*rhs_packed=*/packed_weights_ptr,
        /*extra_bytes=*/0, &kai_params);
  }
}
#endif  // XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI

void xnn_pack_kai_f16_conv_goki_w_sme(size_t g, size_t nc, size_t ks, size_t kc,
                                      size_t nr, size_t kr, size_t sr,
                                      const void* k_ptr, const void* b_ptr,
                                      const void* scale, void* packed_weights,
                                      size_t extra_bytes, const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  size_t rhs_row_stride = 0;
  if (!xnn_safe_mul(nc, sizeof(uint16_t), &rhs_row_stride)) {
    xnn_log_error("failed to calculate rhs_row_stride: integer overflow");
    return;
  }

  uint16_t* tmp_bias = NULL;
  if (b == NULL) {
    size_t bias_elements = 0;
    size_t bias_bytes = 0;
    if (!xnn_safe_mul(g, nc, &bias_elements) ||
        !xnn_safe_mul(bias_elements, sizeof(uint16_t), &bias_bytes)) {
      xnn_log_error(
          "failed to allocate bias substitute buffer for KleidiAI SME: "
          "integer overflow");
      return;
    }
    tmp_bias = (uint16_t*)xnn_allocate_zero_memory(bias_bytes);
    if (tmp_bias == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI SME bias substitute "
          "buffer",
          bias_bytes);
      return;
    }
    b = tmp_bias;
  }

  size_t kernel_spatial_channels = 0;
  size_t kernel_elements = 0;
  size_t kernel_bytes = 0;
  if (!xnn_safe_mul(ks, kc, &kernel_spatial_channels) ||
      !xnn_safe_mul(nc, kernel_spatial_channels, &kernel_elements) ||
      !xnn_safe_mul(kernel_elements, sizeof(uint16_t), &kernel_bytes)) {
    xnn_log_error(
        "failed to allocate weight transpose buffer for KleidiAI SME: "
        "integer overflow");
    if (tmp_bias != NULL) {
      xnn_release_memory(tmp_bias);
    }
    return;
  }

  uint16_t* tmp_data = (uint16_t*)xnn_allocate_memory(kernel_bytes);
  if (tmp_data == NULL) {
    xnn_log_error(
        "failed to allocate %zu bytes for KleidiAI SME weight transpose buffer",
        kernel_bytes);
    if (tmp_bias != NULL) {
      xnn_release_memory(tmp_bias);
    }
    assert(false);
    return;
  }
  const size_t packed_rhs_size =
      kai_get_rhs_packed_size_rhs_imatmul_pack_kxn_x16p2vlx2b_x16_x16_sme(
          nc, ks, kc);

  for (size_t g_idx = 0; g_idx < g; ++g_idx) {
    // TODO: Remove transpose_weights_x16 if KleidiAI release imatmul_pack_nxk
    // packing variant
    transpose_weights_x16(k, tmp_data, nc, ks * kc);
    // Pass FP16 bias directly to the rhs_imatmul packer which expects FP16 bias
    // for this kernel.
    kai_run_rhs_imatmul_pack_kxn_x16p2vlx2b_x16_x16_sme(
        nc, ks, kc, rhs_row_stride, tmp_data, b, packed_weights);

    k += nc * ks * kc;
    b += nc;

    packed_weights = (void*)((uintptr_t)packed_weights + packed_rhs_size);
  }

  xnn_release_memory(tmp_data);

  if (tmp_bias != NULL) {
    xnn_release_memory(tmp_bias);
  }
}

size_t xnn_packed_size_kai_f16_conv_goki_w(size_t nc, size_t ks, size_t kc) {
  return kai_get_rhs_packed_size_rhs_imatmul_pack_kxn_x16p2vlx2b_x16_x16_sme(
      nc, ks, kc);
}

void xnn_pack_kai_qs8_conv_goki_w_sme(size_t g, size_t nc, size_t ks, size_t kc,
                                      size_t nr, size_t kr, size_t sr,
                                      const void* k_ptr, const void* b_ptr,
                                      const void* scale_ptr,
                                      void* packed_weights, size_t extra_bytes,
                                      const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  kai_rhs_pack_qsi8cx_params kai_params{};
  kai_params.lhs_zero_point = params->input_zero_point;
  kai_params.scale_multiplier = 1.0F;

  size_t rhs_row_stride = 0;
  if (!xnn_safe_mul(nc, sizeof(int8_t), &rhs_row_stride)) {
    xnn_log_error("failed to calculate rhs_row_stride: integer overflow");
    return;
  }

  int32_t* tmp_bias = NULL;
  if (b == NULL) {
    size_t bias_elements = 0;
    size_t bias_bytes = 0;
    if (!xnn_safe_mul(g, nc, &bias_elements) ||
        !xnn_safe_mul(bias_elements, sizeof(int32_t), &bias_bytes)) {
      xnn_log_error(
          "failed to allocate bias substitute buffer for KleidiAI SME: "
          "integer overflow");
      return;
    }
    tmp_bias = (int32_t*)xnn_allocate_zero_memory(bias_bytes);
    if (tmp_bias == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI SME bias substitute "
          "buffer",
          bias_bytes);
      return;
    }
    b = tmp_bias;
  }

  size_t kernel_spatial_channels = 0;
  size_t kernel_elements = 0;
  size_t kernel_bytes = 0;
  if (!xnn_safe_mul(ks, kc, &kernel_spatial_channels) ||
      !xnn_safe_mul(nc, kernel_spatial_channels, &kernel_elements) ||
      !xnn_safe_mul(kernel_elements, sizeof(int8_t), &kernel_bytes)) {
    xnn_log_error(
        "failed to allocate weight transpose buffer for KleidiAI SME: "
        "integer overflow");
    if (tmp_bias != NULL) {
      xnn_release_memory(tmp_bias);
    }
    return;
  }

  int8_t* tmp_data = (int8_t*)xnn_allocate_memory(kernel_bytes);
  if (tmp_data == NULL) {
    xnn_log_error(
        "failed to allocate %zu bytes for KleidiAI SME weight transpose buffer",
        kernel_bytes);
    if (tmp_bias != NULL) {
      xnn_release_memory(tmp_bias);
    }
    assert(false);
    return;
  }
  const size_t packed_rhs_size =
      kai_get_rhs_packed_size_rhs_imatmul_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme(
          nc, ks, kc);

  for (size_t g_idx = 0; g_idx < g; ++g_idx) {
    transpose_weights_x8(k, tmp_data, nc, ks * kc);
    kai_run_rhs_imatmul_pack_kxn_qsi8cxp2vlx4sb_qs8cx_f32_i32_sme(
        nc, ks, kc, rhs_row_stride, tmp_data, b, scale, packed_weights,
        &kai_params);

    k += nc * ks * kc;
    b += nc;

    if (scale != NULL) {
      scale += nc;
    }

    packed_weights = (uint8_t*)packed_weights + packed_rhs_size;
  }

  xnn_release_memory(tmp_data);

  if (tmp_bias != NULL) {
    xnn_release_memory(tmp_bias);
  }
}

void transpose_weights(const float* in, float* out, size_t height,
                       size_t width) {
  for (size_t i = 0; i < height; ++i) {
    for (size_t j = 0; j < width; ++j) {
      out[j * height + i] = in[i * width + j];
    }
  }
}

void xnn_pack_kai_pf32_conv_goki_w_sme(size_t g, size_t nc, size_t ks,
                                       size_t kc, size_t nr, size_t kr,
                                       size_t sr, const void* k_ptr,
                                       const void* b_ptr, const void* scale,
                                       void* packed_weights_ptr,
                                       size_t extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  size_t rhs_row_stride = 0;
  if (!xnn_safe_mul(nc, sizeof(float), &rhs_row_stride)) {
    xnn_log_error("failed to calculate rhs_row_stride: integer overflow");
    return;
  }

  float* tmp_bias = NULL;
  if (b == NULL) {
    size_t bias_elements = 0;
    size_t bias_bytes = 0;
    if (!xnn_safe_mul(g, nc, &bias_elements) ||
        !xnn_safe_mul(bias_elements, sizeof(float), &bias_bytes)) {
      xnn_log_error(
          "failed to allocate bias substitute buffer for KleidiAI SME: "
          "integer overflow");
      return;
    }
    tmp_bias = (float*)xnn_allocate_zero_memory(bias_bytes);
    if (tmp_bias == NULL) {
      xnn_log_error(
          "failed to allocate %zu bytes for KleidiAI SME bias substitute "
          "buffer",
          bias_bytes);
      return;
    }
    b = tmp_bias;
  }

  size_t kernel_spatial_channels = 0;
  size_t kernel_elements = 0;
  size_t kernel_bytes = 0;
  if (!xnn_safe_mul(ks, kc, &kernel_spatial_channels) ||
      !xnn_safe_mul(nc, kernel_spatial_channels, &kernel_elements) ||
      !xnn_safe_mul(kernel_elements, sizeof(float), &kernel_bytes)) {
    xnn_log_error(
        "failed to allocate weight transpose buffer for KleidiAI SME: "
        "integer overflow");
    if (tmp_bias != NULL) {
      xnn_release_memory(tmp_bias);
    }
    return;
  }

  float* tmp_data = (float*)xnn_allocate_memory(kernel_bytes);
  if (tmp_data == NULL) {
    xnn_log_error(
        "failed to allocate %zu bytes for KleidiAI SME weight transpose buffer",
        kernel_bytes);
    if (tmp_bias != NULL) {
      xnn_release_memory(tmp_bias);
    }
    assert(false);
    return;
  }
  const size_t packed_rhs_size =
      kai_get_rhs_packed_size_rhs_imatmul_pack_kxn_x32p2vlx1b_x32_x32_sme(
          nc, ks, kc);

  for (size_t g_idx = 0; g_idx < g; ++g_idx) {
    transpose_weights(k, tmp_data, nc, ks * kc);
    kai_run_rhs_imatmul_pack_kxn_x32p2vlx1b_x32_x32_sme(
        nc, ks, kc, rhs_row_stride, tmp_data, b, packed_weights);

    k += nc * ks * kc;
    b += nc;
    packed_weights = (float*)((uintptr_t)packed_weights + packed_rhs_size);
  }

  xnn_release_memory(tmp_data);

  if (tmp_bias != NULL) {
    xnn_release_memory(tmp_bias);
  }
}
#endif  // XNN_ENABLE_KLEIDIAI

size_t xnn_packed_stride_qc2w_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride,
    size_t unused_extra_bytes) {
  // Extract some useful constants.
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const uint32_t planes = gemm_config->planes;

  k = round_up_po2(k, 4);
  const size_t packed_k4 =
      round_up_po2(k, kr * sr * planes);  // 4 blocks for crumbs
  const size_t packed_k_bytes = (packed_k4 + 3) / 4;

  return packed_k_bytes + (sizeof(int32_t) + sizeof(float) * 3);
}

void xnn_pack_qs8_qc2w_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  // Extract some useful constants.
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;

  const size_t packed_stride = xnn_packed_stride_qc2w_weights_and_biases(
      gemm_config, input_channels, unused_block_size, k_stride,
      /*unused_extra_bytes=*/0);

  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    xnn_pack_qs8_qc2w_gemm_gio_w(
        /*g=*/1, output_channels, input_channels, nr, kr, sr, output_channels,
        static_cast<const uint8_t*>(weights), /*b=*/nullptr,
        /*scale=*/nullptr, packed_weights_ptr, 2 * sizeof(float) * nr,
        static_cast<const struct xnn_qs8_qc2w_packing_params*>(params));
  } else {
    xnn_pack_qs8_qc2w_gemm_goi_w(
        /*g=*/1, output_channels, input_channels, nr, kr, sr,
        /*n_stride=*/round_up_po2(input_channels, 4),
        static_cast<const uint8_t*>(weights), /*b=*/nullptr,
        /*scale=*/nullptr, packed_weights_ptr, 2 * sizeof(float) * nr,
        static_cast<const struct xnn_qs8_qc2w_packing_params*>(params));
  }

  // Pack the kernel_scale.
  if (extra_data1 != nullptr) {
    xnn_init_qs8_qc8w_scale_fp32_params(
        output_channels, nr, nr * packed_stride,
        reinterpret_cast<const float*>(extra_data1),
        reinterpret_cast<void*>(
            reinterpret_cast<uintptr_t>(packed_weights_ptr) +
            nr * (packed_stride - 2 * sizeof(float))));
  }

  // Pack the bias.
  if (extra_data0 != nullptr) {
    xnn_init_qs8_qc8w_scale_fp32_params(
        output_channels, nr, nr * packed_stride,
        reinterpret_cast<const float*>(extra_data0),
        reinterpret_cast<void*>(
            reinterpret_cast<uintptr_t>(packed_weights_ptr) +
            nr * (packed_stride - sizeof(float))));
  }
}

void xnn_pack_qd8_qc2w_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  // Extract some useful constants.
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;

  const size_t packed_stride = xnn_packed_stride_qc2w_weights_and_biases(
      gemm_config, input_channels, unused_block_size, k_stride,
      /*unused_extra_bytes=*/0);

  if (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) {
    xnn_pack_qd8_qc2w_gemm_gio_w(
        /*g=*/1, output_channels, input_channels, nr, kr, sr, output_channels,
        static_cast<const uint8_t*>(weights), /*b=*/nullptr,
        /*scale=*/nullptr, packed_weights_ptr, 2 * sizeof(float) * nr,
        static_cast<const struct xnn_qd8_qc2w_packing_params*>(params));
  } else {
    // Use the packw micro-kernel from the gemm config if there is one.
    const xnn_packw_gemm_goi_ukernel_fn pack_gemm_goi_w =
        gemm_config->pack_gemm_goi != nullptr ? gemm_config->pack_gemm_goi
                                              : xnn_pack_qd8_qc2w_gemm_goi_w;
    pack_gemm_goi_w(
        /*g=*/1, output_channels, input_channels, nr, kr, sr,
        /*n_stride=*/round_up_po2(input_channels, 4),
        static_cast<const uint8_t*>(weights), /*b=*/nullptr,
        /*scale=*/nullptr, packed_weights_ptr, 2 * sizeof(float) * nr,
        static_cast<const struct xnn_qd8_qc2w_packing_params*>(params));
  }

  // Pack the kernel_scale.
  if (extra_data1 != nullptr) {
    xnn_init_qs8_qc8w_scale_fp32_params(
        output_channels, nr, nr * packed_stride,
        reinterpret_cast<const float*>(extra_data1),
        reinterpret_cast<void*>(
            reinterpret_cast<uintptr_t>(packed_weights_ptr) +
            nr * (packed_stride - 2 * sizeof(float))));
  }

  // Pack the bias.
  if (extra_data0 != nullptr) {
    xnn_init_qs8_qc8w_scale_fp32_params(
        output_channels, nr, nr * packed_stride,
        reinterpret_cast<const float*>(extra_data0),
        reinterpret_cast<void*>(
            reinterpret_cast<uintptr_t>(packed_weights_ptr) +
            nr * (packed_stride - sizeof(float))));
  }
}

void xnn_pack_f32_qs8w_gemm_gio_w(size_t g, size_t nc, size_t kc, size_t nr,
                                  size_t kr, size_t sr, size_t k_stride,
                                  const void* k_ptr, const void* bias_ptr,
                                  const void* scale, void* packed_weights,
                                  size_t extra_bytes, const void* params) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const float* bias = static_cast<const float*>(bias_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const int32_t* b = (const int32_t*)bias;
  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights = (int32_t*)packed_weights + nr;

      for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
           kr_block_start += kr) {
        for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
             nr_block_offset++) {
          const size_t kc_begin =
              round_down_po2(kr_block_start, skr) +
              ((kr_block_start + nr_block_offset * kr) & (skr - 1));
          for (size_t kr_block_offset = 0; kr_block_offset < kr;
               kr_block_offset++) {
            const size_t kc_idx = kc_begin + kr_block_offset;
            const int8_t kv =
                kc_idx < kc
                    ? k[kc_idx * k_stride + (nr_block_start + nr_block_offset)]
                    : INT8_C(0);
            ((int8_t*)packed_weights)[kr_block_offset] = kv;
          }
          packed_weights = (int8_t*)packed_weights + kr;
        }
        packed_weights = (int8_t*)packed_weights + (nr - nr_block_size) * kr;
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc * kc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f32_conv_goki_w(size_t g, size_t nc, size_t ks, size_t kc,
                              size_t nr, size_t kr, size_t sr,
                              const void* k_ptr, const void* b_ptr,
                              const void* scale, void* packed_weights_ptr,
                              size_t extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            const size_t kc_end = std::min(kc, kc_begin + kr);
            float* end = packed_weights + kr;
            if (kc_begin < kc_end) {
              std::copy_n(
                  &k[((nr_block_start + nr_block_offset) * ks + ki) * kc +
                     kc_begin],
                  kc_end - kc_begin, packed_weights);
              packed_weights += kc_end - kc_begin;
            }
            std::fill(packed_weights, end, 0.0f);
            packed_weights = end;
          }
          packed_weights += (nr - nr_block_size) * kr;
        }
      }
      packed_weights = (float*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += ks * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f16_conv_goki_w(size_t g, size_t nc, size_t ks, size_t kc,
                              size_t nr, size_t kr, size_t sr,
                              const void* k_ptr, const void* b_ptr,
                              const void* scale, void* packed_weights_ptr,
                              size_t extra_bytes, const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            const size_t kc_end = std::min(kc, kc_begin + kr);
            uint16_t* end = packed_weights + kr;
            if (kc_begin < kc_end) {
              std::copy_n(
                  &k[((nr_block_start + nr_block_offset) * ks + ki) * kc +
                     kc_begin],
                  kc_end - kc_begin, packed_weights);
              packed_weights += kc_end - kc_begin;
            }
            std::fill(packed_weights, end, UINT16_C(0));
            packed_weights = end;
          }
          packed_weights += (nr - nr_block_size) * kr;
        }
      }
      packed_weights = (uint16_t*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += ks * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_bf16_f32_conv_goki_w(size_t g, size_t nc, size_t ks, size_t kc,
                                   size_t nr, size_t kr, size_t sr,
                                   const void* k_ptr, const void* b_ptr,
                                   const void* scale, void* packed_weights,
                                   size_t extra_bytes, const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, (float*)packed_weights);
      uint16_t* packed_k =
          (uint16_t*)((uintptr_t)packed_weights + nr * sizeof(float));

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            const size_t kc_end = std::min(kc, kc_begin + kr);
            uint16_t* end = packed_k + kr;
            if (kc_begin < kc_end) {
              std::copy_n(
                  &k[((nr_block_start + nr_block_offset) * ks + ki) * kc +
                     kc_begin],
                  kc_end - kc_begin, packed_k);
              packed_k += kc_end - kc_begin;
            }
            std::fill(packed_k, end, UINT16_C(0));
            packed_k = end;
          }
          packed_k += (nr - nr_block_size) * kr;
        }
      }
      packed_weights = (void*)((uintptr_t)packed_k + extra_bytes);
    }
    k += ks * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f32_to_f16_conv_goki_w(size_t g, size_t nc, size_t ks, size_t kc,
                                     size_t nr, size_t kr, size_t sr,
                                     const void* k_ptr, const void* b_ptr,
                                     const void* scale,
                                     void* packed_weights_ptr,
                                     size_t extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            const size_t kc_end = std::min(kc, kc_begin + kr);
            xnn_float16* end = packed_weights + kr;
            if (kc_begin < kc_end) {
              std::copy_n(
                  &k[((nr_block_start + nr_block_offset) * ks + ki) * kc +
                     kc_begin],
                  kc_end - kc_begin, packed_weights);
              packed_weights += kc_end - kc_begin;
            }
            std::fill(packed_weights, end, 0.0f);
            packed_weights = end;
          }
          packed_weights += (nr - nr_block_size) * kr;
        }
      }
      packed_weights = (xnn_float16*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += ks * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qu8_conv_goki_w(size_t g, size_t nc, size_t ks, size_t kc,
                              size_t nr, size_t kr, size_t sr,
                              const void* k_ptr, const void* b_ptr,
                              const void* scale, void* packed_weights,
                              size_t extra_bytes, const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qu8_packing_params* params =
      static_cast<const struct xnn_qu8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const int32_t izp = (int32_t)params->input_zero_point;
  const int32_t bzp =
      (int32_t)ks * (int32_t)kc * izp * (int32_t)params->kernel_zero_point;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b, bzp);
      packed_weights =
          (void*)((uintptr_t)packed_weights + nr * sizeof(int32_t));

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            const size_t kc_end = std::min(kc, kc_begin + kr);
            uint8_t* end = (uint8_t*)packed_weights + kr;
            if (kc_begin < kc_end) {
              int32_t ksum = copy_n_and_sum(
                  &k[((nr_block_start + nr_block_offset) * ks + ki) * kc +
                     kc_begin],
                  kc_end - kc_begin, (uint8_t*)packed_weights);
              packed_weights = (uint8_t*)packed_weights + kc_end - kc_begin;
              packed_b[nr_block_offset] =
                  packed_b[nr_block_offset] - ksum * izp;
            }
            std::fill((uint8_t*)packed_weights, end, params->kernel_zero_point);
            packed_weights = end;
          }
          packed_weights = (uint8_t*)packed_weights + (nr - nr_block_size) * kr;
        }
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += ks * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qs8_to_qu8_conv_goki_w(size_t g, size_t nc, size_t ks, size_t kc,
                                     size_t nr, size_t kr, size_t sr,
                                     const void* k_ptr, const void* b_ptr,
                                     const void* scale, void* packed_weights,
                                     size_t extra_bytes,
                                     const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const uint32_t izp = (int32_t)params->input_zero_point + 128;
  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights =
          (void*)((uintptr_t)packed_weights + nr * sizeof(int32_t));

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            const size_t kc_end = std::min(kc, kc_begin + kr);
            int8_t* end = (int8_t*)packed_weights + kr;
            if (kc_begin < kc_end) {
              uint32_t ksum = copy_n_and_sum(
                  &k[((nr_block_start + nr_block_offset) * ks + ki) * kc +
                     kc_begin],
                  kc_end - kc_begin, (int8_t*)packed_weights);
              packed_weights = (int8_t*)packed_weights + kc_end - kc_begin;
              packed_b[nr_block_offset] =
                  packed_b[nr_block_offset] - ksum * izp;
            }
            std::fill((int8_t*)packed_weights, end, INT8_C(0));
            packed_weights = end;
          }
          packed_weights = (int8_t*)packed_weights + (nr - nr_block_size) * kr;
        }
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += ks * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_qs8_conv_goki_w(size_t g, size_t nc, size_t ks, size_t kc,
                              size_t nr, size_t kr, size_t sr,
                              const void* k_ptr, const void* b_ptr,
                              const void* scale, void* packed_weights,
                              size_t extra_bytes, const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const uint32_t izp = (int32_t)params->input_zero_point;
#if XNN_ARCH_ARM64
  if (kr == 4 && sr == 1) {
    const size_t kc_blocks = round_up_po2(kc, 4) >> 2;
    const size_t dst_stride = nr * 4;
    do {
      for (size_t nr_block_start = 0; nr_block_start < nc;
           nr_block_start += nr) {
        const size_t nr_block_size = min(nc - nr_block_start, nr);
        unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
        copy_bias(b, nr_block_start, nr_block_size, packed_b);
        std::fill_n(packed_b + nr_block_size, nr - nr_block_size, 0);
        int8_t* w_panel = reinterpret_cast<int8_t*>(
            (uintptr_t)packed_weights + nr * sizeof(int32_t));
        if (nr_block_size < nr) {
          std::memset(w_panel, 0, ks * kc_blocks * dst_stride);
        }

        size_t no = 0;
        for (; no + 4 <= nr_block_size; no += 4) {
          int32x4_t vksum0 = vdupq_n_s32(0);
          int32x4_t vksum1 = vdupq_n_s32(0);
          int32x4_t vksum2 = vdupq_n_s32(0);
          int32x4_t vksum3 = vdupq_n_s32(0);
          int32_t s0 = 0;
          int32_t s1 = 0;
          int32_t s2 = 0;
          int32_t s3 = 0;

          for (size_t ki = 0; ki < ks; ki++) {
            const int8_t* k0 = &k[((nr_block_start + no) * ks + ki) * kc];
            const int8_t* k1 = k0 + ks * kc;
            const int8_t* k2 = k1 + ks * kc;
            const int8_t* k3 = k2 + ks * kc;
            int8_t* dst = w_panel + (ki * kc_blocks * nr + no) * 4;

            size_t c = 0;
            for (; c + 16 <= kc; c += 16) {
              const int8x16_t r0 = vld1q_s8(k0 + c);
              const int8x16_t r1 = vld1q_s8(k1 + c);
              const int8x16_t r2 = vld1q_s8(k2 + c);
              const int8x16_t r3 = vld1q_s8(k3 + c);
              vksum0 = vpadalq_s16(vksum0, vpaddlq_s8(r0));
              vksum1 = vpadalq_s16(vksum1, vpaddlq_s8(r1));
              vksum2 = vpadalq_s16(vksum2, vpaddlq_s8(r2));
              vksum3 = vpadalq_s16(vksum3, vpaddlq_s8(r3));

              const int32x4_t w0 = vreinterpretq_s32_s8(r0);
              const int32x4_t w1 = vreinterpretq_s32_s8(r1);
              const int32x4_t w2 = vreinterpretq_s32_s8(r2);
              const int32x4_t w3 = vreinterpretq_s32_s8(r3);
              const int64x2_t t0 = vreinterpretq_s64_s32(vtrn1q_s32(w0, w1));
              const int64x2_t t1 = vreinterpretq_s64_s32(vtrn2q_s32(w0, w1));
              const int64x2_t t2 = vreinterpretq_s64_s32(vtrn1q_s32(w2, w3));
              const int64x2_t t3 = vreinterpretq_s64_s32(vtrn2q_s32(w2, w3));
              vst1q_s8(dst + 0 * dst_stride,
                       vreinterpretq_s8_s64(vtrn1q_s64(t0, t2)));
              vst1q_s8(dst + 1 * dst_stride,
                       vreinterpretq_s8_s64(vtrn1q_s64(t1, t3)));
              vst1q_s8(dst + 2 * dst_stride,
                       vreinterpretq_s8_s64(vtrn2q_s64(t0, t2)));
              vst1q_s8(dst + 3 * dst_stride,
                       vreinterpretq_s8_s64(vtrn2q_s64(t1, t3)));
              dst += 4 * dst_stride;
            }
            for (; c < kc; c += 4) {
              const size_t rem_c = std::min<size_t>(4, kc - c);
              std::memset(dst, 0, 16);
              for (size_t i = 0; i < rem_c; ++i) {
                const int8_t v0 = k0[c + i];
                const int8_t v1 = k1[c + i];
                const int8_t v2 = k2[c + i];
                const int8_t v3 = k3[c + i];
                dst[0 + i] = v0;
                dst[4 + i] = v1;
                dst[8 + i] = v2;
                dst[12 + i] = v3;
                s0 += (int32_t)v0;
                s1 += (int32_t)v1;
                s2 += (int32_t)v2;
                s3 += (int32_t)v3;
              }
              dst += dst_stride;
            }
          }
          s0 += vaddvq_s32(vksum0);
          s1 += vaddvq_s32(vksum1);
          s2 += vaddvq_s32(vksum2);
          s3 += vaddvq_s32(vksum3);
          packed_b[no + 0] = packed_b[no + 0] - (uint32_t)s0 * izp;
          packed_b[no + 1] = packed_b[no + 1] - (uint32_t)s1 * izp;
          packed_b[no + 2] = packed_b[no + 2] - (uint32_t)s2 * izp;
          packed_b[no + 3] = packed_b[no + 3] - (uint32_t)s3 * izp;
        }
        for (; no < nr_block_size; ++no) {
          int32_t s = 0;
          for (size_t ki = 0; ki < ks; ki++) {
            const int8_t* k0 = &k[((nr_block_start + no) * ks + ki) * kc];
            int8_t* dst = w_panel + (ki * kc_blocks * nr + no) * 4;
            for (size_t c = 0; c < kc; c += 4) {
              const size_t rem_c = std::min<size_t>(4, kc - c);
              int8_t buf[4] = {0, 0, 0, 0};
              for (size_t i = 0; i < rem_c; ++i) {
                const int8_t v = k0[c + i];
                buf[i] = v;
                s += (int32_t)v;
              }
              std::memcpy(dst, buf, 4);
              dst += dst_stride;
            }
          }
          packed_b[no] = packed_b[no] - (uint32_t)s * izp;
        }

        packed_weights = reinterpret_cast<void*>(
            (uintptr_t)w_panel + ks * kc_blocks * dst_stride + extra_bytes);
      }
      k += ks * kc * nc;
      if XNN_UNPREDICTABLE (b != nullptr) {
        b += nc;
      }
    } while (--g != 0);
    return;
  }
#endif  // XNN_ARCH_ARM64

  do {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      std::fill_n(packed_b + nr_block_size, nr - nr_block_size, 0);
      packed_weights =
          (void*)((uintptr_t)packed_weights + nr * sizeof(int32_t));

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t kr_block_start = 0; kr_block_start < round_up_po2(kc, skr);
             kr_block_start += kr) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr_block_size;
               nr_block_offset++) {
            const size_t kc_begin =
                round_down_po2(kr_block_start, skr) +
                ((kr_block_start + nr_block_offset * kr) & (skr - 1));
            const size_t kc_end = std::min(kc, kc_begin + kr);
            int8_t* end = (int8_t*)packed_weights + kr;
            if (kc_begin < kc_end) {
              uint32_t ksum = copy_n_and_sum(
                  &k[((nr_block_start + nr_block_offset) * ks + ki) * kc +
                     kc_begin],
                  kc_end - kc_begin, (int8_t*)packed_weights);
              packed_weights = (int8_t*)packed_weights + kc_end - kc_begin;
              packed_b[nr_block_offset] =
                  packed_b[nr_block_offset] - ksum * izp;
            }
            std::fill((int8_t*)packed_weights, end, INT8_C(0));
            packed_weights = end;
          }
          std::fill_n((int8_t*)packed_weights, (nr - nr_block_size) * kr,
                      INT8_C(0));
          packed_weights = (int8_t*)packed_weights + (nr - nr_block_size) * kr;
        }
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += ks * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  } while (--g != 0);
}

void xnn_pack_f32_conv_kgo_w(size_t g, size_t nc, size_t ks, size_t nr,
                             size_t kr, size_t sr, const void* k_ptr,
                             const void* b_ptr, const void* scale,
                             void* packed_weights_ptr, size_t extra_bytes,
                             const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t i = 0; i < g; i++) {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t sr_block_offset = 0; sr_block_offset < sr;
             sr_block_offset++) {
          // TODO(unassigned): Is there a more precise zeroing we could do here?
          std::fill_n(packed_weights, nr * kr, 0.0f);
          for (size_t nr_block_offset = (-sr_block_offset) & (sr - 1);
               nr_block_offset < nr_block_size; nr_block_offset += sr) {
            unaligned_indexed_store_f32(
                packed_weights, nr_block_offset * kr,
                unaligned_indexed_load_f32(
                    k, ki * g * nc + (nr_block_start + nr_block_offset)));
          }
          packed_weights += nr * kr;
        }
      }
      packed_weights = (float*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void xnn_pack_f16_conv_kgo_w(size_t g, size_t nc, size_t ks, size_t nr,
                             size_t kr, size_t sr, const void* k_ptr,
                             const void* b_ptr, const void* scale,
                             void* packed_weights_ptr, size_t extra_bytes,
                             const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t i = 0; i < g; i++) {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t sr_block_offset = 0; sr_block_offset < sr;
             sr_block_offset++) {
          // TODO(unassigned): Is there a more precise zeroing we could do here?
          std::fill_n(packed_weights, nr * kr, UINT16_C(0));
          for (size_t nr_block_offset = (-sr_block_offset) & (sr - 1);
               nr_block_offset < nr_block_size; nr_block_offset += sr) {
            unaligned_indexed_store_u16(
                packed_weights, nr_block_offset * kr,
                unaligned_indexed_load_u16(
                    k, ki * g * nc + (nr_block_start + nr_block_offset)));
          }
          packed_weights += nr * kr;
        }
      }
      packed_weights = (uint16_t*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void xnn_pack_bf16_f32_conv_kgo_w(size_t g, size_t nc, size_t ks, size_t nr,
                                  size_t kr, size_t sr, const void* k_ptr,
                                  const void* b_ptr, const void* scale,
                                  void* packed_weights, size_t extra_bytes,
                                  const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t i = 0; i < g; i++) {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, (float*)packed_weights);
      uint16_t* packed_k =
          (uint16_t*)((uintptr_t)packed_weights + nr * sizeof(float));

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t sr_block_offset = 0; sr_block_offset < sr;
             sr_block_offset++) {
          std::fill_n(packed_k, nr * kr, UINT16_C(0));
          for (size_t nr_block_offset = (-sr_block_offset) & (sr - 1);
               nr_block_offset < nr_block_size; nr_block_offset += sr) {
            packed_k[nr_block_offset * kr] =
                k[ki * g * nc + (nr_block_start + nr_block_offset)];
          }
          packed_k += nr * kr;
        }
      }
      packed_weights = (void*)((uintptr_t)packed_k + extra_bytes);
    }
    k += nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void xnn_pack_f32_to_f16_conv_kgo_w(size_t g, size_t nc, size_t ks, size_t nr,
                                    size_t kr, size_t sr, const void* k_ptr,
                                    const void* b_ptr, const void* scale,
                                    void* packed_weights_ptr,
                                    size_t extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t i = 0; i < g; i++) {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      copy_bias(b, nr_block_start, nr_block_size, packed_weights);
      packed_weights += nr;

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t sr_block_offset = 0; sr_block_offset < sr;
             sr_block_offset++) {
          // TODO(unassigned): Is there a more precise zeroing we could do here?
          std::fill_n(packed_weights, nr * kr, static_cast<xnn_float16>(0.0f));
          for (size_t nr_block_offset = (-sr_block_offset) & (sr - 1);
               nr_block_offset < nr_block_size; nr_block_offset += sr) {
            packed_weights[nr_block_offset * kr] = xnn_float16_from_float(
                k[ki * g * nc + (nr_block_start + nr_block_offset)]);
          }
          packed_weights += nr * kr;
        }
      }
      packed_weights = (xnn_float16*)((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void xnn_pack_qu8_conv_kgo_w(size_t g, size_t nc, size_t ks, size_t nr,
                             size_t kr, size_t sr, const void* k_ptr,
                             const void* b_ptr, const void* scale,
                             void* packed_weights, size_t extra_bytes,
                             const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qu8_packing_params* params =
      static_cast<const struct xnn_qu8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const int32_t izp = (int32_t)params->input_zero_point;
  const int32_t bzp = (int32_t)ks * izp * (int32_t)params->kernel_zero_point;
  for (size_t i = 0; i < g; i++) {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b, bzp);
      packed_weights =
          (void*)((uintptr_t)packed_weights + nr * sizeof(int32_t));

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t sr_block_offset = 0; sr_block_offset < sr;
             sr_block_offset++) {
          // TODO(unassigned): Is there a more precise zeroing we could do here?
          std::fill_n((uint8_t*)packed_weights, nr * kr,
                      params->kernel_zero_point);
          for (size_t nr_block_offset = (-sr_block_offset) & (sr - 1);
               nr_block_offset < nr_block_size; nr_block_offset += sr) {
            const uint8_t kv =
                k[ki * g * nc + (nr_block_start + nr_block_offset)];
            ((uint8_t*)packed_weights)[nr_block_offset * kr] = kv;
            packed_b[nr_block_offset] =
                packed_b[nr_block_offset] - (int32_t)kv * izp;
          }
          packed_weights = (uint8_t*)packed_weights + nr * kr;
        }
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void pack_qs8_conv_kgo_w(size_t g, size_t nc, size_t ks, size_t nr, size_t kr,
                         size_t sr, const int8_t* k, const int32_t* b,
                         const float* scale, void* packed_weights,
                         size_t extra_bytes, int32_t zero_point_offset,
                         const struct xnn_qs8_packing_params* params) {
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const uint32_t izp = (uint32_t)params->input_zero_point + zero_point_offset;
  for (size_t i = 0; i < g; i++) {
    for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
      const size_t nr_block_size = min(nc - nr_block_start, nr);
      unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
      copy_bias(b, nr_block_start, nr_block_size, packed_b);
      packed_weights =
          (void*)((uintptr_t)packed_weights + nr * sizeof(int32_t));

      for (size_t ki = 0; ki < ks; ki++) {
        for (size_t sr_block_offset = 0; sr_block_offset < sr;
             sr_block_offset++) {
          // TODO(unassigned): Is there a more precise zeroing we could do here?
          std::fill_n((int8_t*)packed_weights, nr * kr, INT8_C(0));
          for (size_t nr_block_offset = (-sr_block_offset) & (sr - 1);
               nr_block_offset < nr_block_size; nr_block_offset += sr) {
            const int8_t kv =
                k[ki * g * nc + (nr_block_start + nr_block_offset)];
            ((int8_t*)packed_weights)[nr_block_offset * kr] = kv;
            packed_b[nr_block_offset] =
                packed_b[nr_block_offset] - (uint32_t)kv * izp;
          }
          packed_weights = (int8_t*)packed_weights + nr * kr;
        }
      }
      packed_weights =
          reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
    }
    k += nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void xnn_pack_qs8_conv_kgo_w(size_t g, size_t nc, size_t ks, size_t nr,
                             size_t kr, size_t sr, const void* k_ptr,
                             const void* b_ptr, const void* scale_ptr,
                             void* packed_weights, size_t extra_bytes,
                             const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  pack_qs8_conv_kgo_w(g, nc, ks, nr, kr, sr, k, b, scale, packed_weights,
                      extra_bytes, /*zero_point_offset=*/0, params);
}

void xnn_pack_qs8_to_qu8_conv_kgo_w(size_t g, size_t nc, size_t ks, size_t nr,
                                    size_t kr, size_t sr, const void* k_ptr,
                                    const void* b_ptr, const void* scale_ptr,
                                    void* packed_weights, size_t extra_bytes,
                                    const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  pack_qs8_conv_kgo_w(g, nc, ks, nr, kr, sr, k, b, scale, packed_weights,
                      extra_bytes, /*zero_point_offset=*/128, params);
}

void xnn_pack_f32_deconv_goki_w(size_t g, size_t nc, size_t kh, size_t kw,
                                size_t kc, size_t sh, size_t sw, size_t nr,
                                size_t kr, size_t sr, const void* k_ptr,
                                const void* b_ptr, const void* scale,
                                void* packed_weights_ptr, size_t extra_bytes,
                                void* subconv_params_ptr, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  struct subconvolution_params* subconv_params =
      static_cast<struct subconvolution_params*>(subconv_params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  for (size_t i = 0; i < g; i++) {
    for (size_t oy = 0; oy < sh; oy++) {
      for (size_t ox = 0; ox < sw; ox++) {
        if (i == 0) {
          (*subconv_params++).weights = packed_weights;
        }
        for (size_t nr_block_start = 0; nr_block_start < nc;
             nr_block_start += nr) {
          const size_t nr_block_size = min(nc - nr_block_start, nr);
          copy_bias(b, nr_block_start, nr_block_size, packed_weights);
          packed_weights += nr;
          for (size_t ky = oy; ky < kh; ky += sh) {
            for (size_t kx = ox; kx < kw; kx += sw) {
              for (size_t kr_block_start = 0;
                   kr_block_start < round_up_po2(kc, skr);
                   kr_block_start += kr) {
                for (size_t nr_block_offset = 0;
                     nr_block_offset < nr_block_size; nr_block_offset++) {
                  const size_t kc_begin =
                      round_down_po2(kr_block_start, skr) +
                      ((kr_block_start + nr_block_offset * kr) & (skr - 1));
                  const size_t kc_end = std::min(kc, kc_begin + kr);
                  float* end = packed_weights + kr;
                  if (kc_begin < kc_end) {
                    std::copy_n(
                        &k[(((nr_block_start + nr_block_offset) * kh + ky) *
                                kw +
                            kx) *
                               kc +
                           kc_begin],
                        kc_end - kc_begin, packed_weights);
                    packed_weights += kc_end - kc_begin;
                  }
                  std::fill(packed_weights, end, 0.0f);
                  packed_weights = end;
                }
                packed_weights += (nr - nr_block_size) * kr;
              }
            }
          }
          packed_weights =
              reinterpret_cast<float*>((uintptr_t)packed_weights + extra_bytes);
        }
      }
    }
    k += kh * kw * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void xnn_pack_f16_deconv_goki_w(size_t g, size_t nc, size_t kh, size_t kw,
                                size_t kc, size_t sh, size_t sw, size_t nr,
                                size_t kr, size_t sr, const void* k_ptr,
                                const void* b_ptr, const void* scale,
                                void* packed_weights_ptr, size_t extra_bytes,
                                void* subconv_params_ptr, const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  struct subconvolution_params* subconv_params =
      static_cast<struct subconvolution_params*>(subconv_params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  for (size_t i = 0; i < g; i++) {
    for (size_t oy = 0; oy < sh; oy++) {
      for (size_t ox = 0; ox < sw; ox++) {
        if (i == 0) {
          (*subconv_params++).weights = packed_weights;
        }
        for (size_t nr_block_start = 0; nr_block_start < nc;
             nr_block_start += nr) {
          const size_t nr_block_size = min(nc - nr_block_start, nr);
          copy_bias(b, nr_block_start, nr_block_size, packed_weights);
          packed_weights += nr;
          for (size_t ky = oy; ky < kh; ky += sh) {
            for (size_t kx = ox; kx < kw; kx += sw) {
              for (size_t kr_block_start = 0;
                   kr_block_start < round_up_po2(kc, skr);
                   kr_block_start += kr) {
                for (size_t nr_block_offset = 0;
                     nr_block_offset < nr_block_size; nr_block_offset++) {
                  const size_t kc_begin =
                      round_down_po2(kr_block_start, skr) +
                      ((kr_block_start + nr_block_offset * kr) & (skr - 1));
                  const size_t kc_end = std::min(kc, kc_begin + kr);
                  uint16_t* end = packed_weights + kr;
                  if (kc_begin < kc_end) {
                    std::copy_n(
                        &k[(((nr_block_start + nr_block_offset) * kh + ky) *
                                kw +
                            kx) *
                               kc +
                           kc_begin],
                        kc_end - kc_begin, packed_weights);
                    packed_weights += kc_end - kc_begin;
                  }
                  std::fill(packed_weights, end, UINT16_C(0));
                  packed_weights = end;
                }
                packed_weights += (nr - nr_block_size) * kr;
              }
            }
          }
          packed_weights = reinterpret_cast<uint16_t*>(
              (uintptr_t)packed_weights + extra_bytes);
        }
      }
    }
    k += kh * kw * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void xnn_pack_f32_to_f16_deconv_goki_w(
    size_t g, size_t nc, size_t kh, size_t kw, size_t kc, size_t sh, size_t sw,
    size_t nr, size_t kr, size_t sr, const void* k_ptr, const void* b_ptr,
    const void* scale, void* packed_weights_ptr, size_t extra_bytes,
    void* subconv_params_ptr, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  struct subconvolution_params* subconv_params =
      static_cast<struct subconvolution_params*>(subconv_params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  for (size_t i = 0; i < g; i++) {
    for (size_t oy = 0; oy < sh; oy++) {
      for (size_t ox = 0; ox < sw; ox++) {
        if (i == 0) {
          (*subconv_params++).weights = packed_weights;
        }
        for (size_t nr_block_start = 0; nr_block_start < nc;
             nr_block_start += nr) {
          const size_t nr_block_size = min(nc - nr_block_start, nr);
          copy_bias(b, nr_block_start, nr_block_size, packed_weights);
          packed_weights += nr;
          for (size_t ky = oy; ky < kh; ky += sh) {
            for (size_t kx = ox; kx < kw; kx += sw) {
              for (size_t kr_block_start = 0;
                   kr_block_start < round_up_po2(kc, skr);
                   kr_block_start += kr) {
                for (size_t nr_block_offset = 0;
                     nr_block_offset < nr_block_size; nr_block_offset++) {
                  const size_t kc_begin =
                      round_down_po2(kr_block_start, skr) +
                      ((kr_block_start + nr_block_offset * kr) & (skr - 1));
                  const size_t kc_end = std::min(kc, kc_begin + kr);
                  xnn_float16* end = packed_weights + kr;
                  if (kc_begin < kc_end) {
                    std::copy_n(
                        &k[(((nr_block_start + nr_block_offset) * kh + ky) *
                                kw +
                            kx) *
                               kc +
                           kc_begin],
                        kc_end - kc_begin, packed_weights);
                    packed_weights += kc_end - kc_begin;
                  }
                  std::fill(packed_weights, end,
                            static_cast<xnn_float16>(0.0f));
                  packed_weights = end;
                }
                packed_weights += (nr - nr_block_size) * kr;
              }
            }
          }
          packed_weights = reinterpret_cast<xnn_float16*>(
              (uintptr_t)packed_weights + extra_bytes);
        }
      }
    }
    k += kh * kw * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void pack_qs8_deconv_goki_w(size_t groups, size_t nc, size_t kh, size_t kw,
                            size_t kc, size_t sh, size_t sw, size_t nr,
                            size_t kr, size_t sr, const int8_t* k,
                            const int32_t* b, const float* scale,
                            void* packed_weights, size_t extra_bytes,
                            int32_t zero_point_offset,
                            struct subconvolution_params* subconv_params,
                            const struct xnn_qs8_packing_params* params) {
  assert(groups != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const uint32_t izp = (uint32_t)params->input_zero_point + zero_point_offset;
  for (size_t i = 0; i < groups; i++) {
    for (size_t oy = 0; oy < sh; oy++) {
      for (size_t ox = 0; ox < sw; ox++) {
        if (i == 0) {
          (*subconv_params++).weights = packed_weights;
        }
        for (size_t nr_block_start = 0; nr_block_start < nc;
             nr_block_start += nr) {
          const size_t nr_block_size = min(nc - nr_block_start, nr);
          unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
          copy_bias(b, nr_block_start, nr_block_size, packed_b);
          packed_weights =
              (void*)((uintptr_t)packed_weights + nr * sizeof(int32_t));
          for (size_t ky = oy; ky < kh; ky += sh) {
            for (size_t kx = ox; kx < kw; kx += sw) {
              for (size_t kr_block_start = 0;
                   kr_block_start < round_up_po2(kc, skr);
                   kr_block_start += kr) {
                for (size_t nr_block_offset = 0;
                     nr_block_offset < nr_block_size; nr_block_offset++) {
                  const size_t kc_begin =
                      round_down_po2(kr_block_start, skr) +
                      ((kr_block_start + nr_block_offset * kr) & (skr - 1));
                  const size_t kc_end = std::min(kc, kc_begin + kr);
                  int8_t* end = (int8_t*)packed_weights + kr;
                  if (kc_begin < kc_end) {
                    uint32_t ksum = copy_n_and_sum(
                        &k[(((nr_block_start + nr_block_offset) * kh + ky) *
                                kw +
                            kx) *
                               kc +
                           kc_begin],
                        kc_end - kc_begin, (int8_t*)packed_weights);
                    packed_b[nr_block_offset] =
                        packed_b[nr_block_offset] - ksum * izp;
                    packed_weights =
                        (int8_t*)packed_weights + kc_end - kc_begin;
                  }
                  std::fill((int8_t*)packed_weights, end, INT8_C(0));
                  packed_weights = end;
                }
                packed_weights =
                    (int8_t*)packed_weights + (nr - nr_block_size) * kr;
              }
            }
          }
          packed_weights =
              reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
        }
      }
    }
    k += kh * kw * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

void xnn_pack_qs8_deconv_goki_w(size_t g, size_t nc, size_t kh, size_t kw,
                                size_t kc, size_t sh, size_t sw, size_t nr,
                                size_t kr, size_t sr, const void* k_ptr,
                                const void* b_ptr, const void* scale_ptr,
                                void* packed_weights, size_t extra_bytes,
                                void* subconv_params_ptr,
                                const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  struct subconvolution_params* subconv_params =
      static_cast<struct subconvolution_params*>(subconv_params_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  pack_qs8_deconv_goki_w(g, nc, kh, kw, kc, sh, sw, nr, kr, sr, k, b, scale,
                         packed_weights, extra_bytes, /*zero_point_offset=*/0,
                         subconv_params, params);
}

void xnn_pack_qs8_to_qu8_deconv_goki_w(
    size_t g, size_t nc, size_t kh, size_t kw, size_t kc, size_t sh, size_t sw,
    size_t nr, size_t kr, size_t sr, const void* k_ptr, const void* b_ptr,
    const void* scale_ptr, void* packed_weights, size_t extra_bytes,
    void* subconv_params_ptr, const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const float* scale = static_cast<const float*>(scale_ptr);
  struct subconvolution_params* subconv_params =
      static_cast<struct subconvolution_params*>(subconv_params_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  pack_qs8_deconv_goki_w(g, nc, kh, kw, kc, sh, sw, nr, kr, sr, k, b, scale,
                         packed_weights, extra_bytes, /*zero_point_offset=*/128,
                         subconv_params, params);
}

void xnn_pack_qu8_deconv_goki_w(size_t g, size_t nc, size_t kh, size_t kw,
                                size_t kc, size_t sh, size_t sw, size_t nr,
                                size_t kr, size_t sr, const void* k_ptr,
                                const void* b_ptr, const void* scale,
                                void* packed_weights, size_t extra_bytes,
                                void* subconv_params_ptr,
                                const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  struct subconvolution_params* subconv_params =
      static_cast<struct subconvolution_params*>(subconv_params_ptr);
  const struct xnn_qu8_packing_params* params =
      static_cast<const struct xnn_qu8_packing_params*>(params_ptr);
  assert(g != 0);
  assert(nr >= sr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  const size_t skr = sr * kr;
  const int32_t izp = (int32_t)params->input_zero_point;
  const int32_t kzp = (int32_t)params->kernel_zero_point;
  for (size_t i = 0; i < g; i++) {
    for (size_t oy = 0; oy < sh; oy++) {
      for (size_t ox = 0; ox < sw; ox++) {
        if (i == 0) {
          (*subconv_params++).weights = packed_weights;
        }
        const int32_t bzp = (int32_t)divide_round_up(kh - oy, sh) *
                            (int32_t)divide_round_up(kw - ox, sw) *
                            (int32_t)kc * izp * kzp;
        for (size_t nr_block_start = 0; nr_block_start < nc;
             nr_block_start += nr) {
          const size_t nr_block_size = min(nc - nr_block_start, nr);
          unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
          copy_bias(b, nr_block_start, nr_block_size, packed_b, bzp);
          packed_weights =
              (void*)((uintptr_t)packed_weights + nr * sizeof(int32_t));
          for (size_t ky = oy; ky < kh; ky += sh) {
            for (size_t kx = ox; kx < kw; kx += sw) {
              for (size_t kr_block_start = 0;
                   kr_block_start < round_up_po2(kc, skr);
                   kr_block_start += kr) {
                for (size_t nr_block_offset = 0;
                     nr_block_offset < nr_block_size; nr_block_offset++) {
                  const size_t kc_begin =
                      round_down_po2(kr_block_start, skr) +
                      ((kr_block_start + nr_block_offset * kr) & (skr - 1));
                  const size_t kc_end = std::min(kc, kc_begin + kr);
                  uint8_t* end = (uint8_t*)packed_weights + kr;
                  if (kc_begin < kc_end) {
                    int32_t ksum = copy_n_and_sum(
                        &k[(((nr_block_start + nr_block_offset) * kh + ky) *
                                kw +
                            kx) *
                               kc +
                           kc_begin],
                        kc_end - kc_begin, (uint8_t*)packed_weights);
                    packed_b[nr_block_offset] =
                        packed_b[nr_block_offset] - ksum * izp;
                    packed_weights =
                        (uint8_t*)packed_weights + kc_end - kc_begin;
                  }
                  std::fill((uint8_t*)packed_weights, end,
                            params->kernel_zero_point);
                  packed_weights = end;
                }
                packed_weights =
                    (uint8_t*)packed_weights + (nr - nr_block_size) * kr;
              }
            }
          }
          packed_weights =
              reinterpret_cast<void*>((uintptr_t)packed_weights + extra_bytes);
        }
      }
    }
    k += kh * kw * kc * nc;
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nc;
    }
  }
}

// Helper function to advance x and y indices.
inline static void advance_x_y(size_t h, size_t* x, size_t* y) {
  if (++*y == h) {
    *y = 0;
    ++*x;
  }
}

void xnn_pack_f32_dwconv_ghw_w(size_t primary_tile, size_t h, size_t w,
                               size_t c, size_t channel_tile, const void* k_ptr,
                               const void* b_ptr, const void* scale,
                               void* packed_weights_ptr,
                               size_t per_tile_extra_bytes,
                               const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;
  assert(kernel_size <= primary_tile);

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_weights);
    packed_weights += channel_tile;

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const float kv =
            k[((cr_block_start + cr_block_offset) * h + y) * w + x];
        *packed_weights++ = kv;
      }
      packed_weights += channel_tile - cr_block_size;
      advance_x_y(h, &x, &y);
    }
    std::fill_n(packed_weights, (primary_tile - kernel_size) * channel_tile,
                0.0f);
    packed_weights += (primary_tile - kernel_size) * cr_block_size;
  }
}

// KAI consumes filter points in row-major order, unlike XNNPACK's indirect
// DWConv microkernels, whose packed filter-point order is column-major.
void xnn_pack_kai_f32_dwconv_ghw_w(size_t primary_tile, size_t h, size_t w,
                                   size_t c, size_t channel_tile,
                                   const void* k_ptr, const void* b_ptr,
                                   const void* scale, void* packed_weights_ptr,
                                   size_t per_tile_extra_bytes,
                                   const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(primary_tile == 9);
  assert(h == 3);
  assert(w == 3);
  assert(per_tile_extra_bytes == 0);
  const size_t kernel_size = h * w;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    for (size_t cr_block_offset = 0; cr_block_offset < channel_tile;
         cr_block_offset++) {
      packed_weights[cr_block_offset] =
          cr_block_offset < cr_block_size && b != nullptr
              ? b[cr_block_start + cr_block_offset]
              : 0.0f;
    }
    packed_weights += channel_tile;

    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < channel_tile;
           cr_block_offset++) {
        packed_weights[cr_block_offset] =
            cr_block_offset < cr_block_size
                ? k[(cr_block_start + cr_block_offset) * kernel_size + i]
                : 0.0f;
      }
      packed_weights += channel_tile;
    }
  }
}

void xnn_pack_f16_dwconv_ghw_w(size_t primary_tile, size_t h, size_t w,
                               size_t c, size_t channel_tile, const void* k_ptr,
                               const void* b_ptr, const void* scale,
                               void* packed_weights_ptr,
                               size_t per_tile_extra_bytes,
                               const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_weights);
    packed_weights += channel_tile;

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const uint16_t kv =
            k[((cr_block_start + cr_block_offset) * h + y) * w + x];
        *packed_weights++ = kv;
      }
      packed_weights += channel_tile - cr_block_size;
      advance_x_y(h, &x, &y);
    }
    std::fill_n(packed_weights, (primary_tile - kernel_size) * channel_tile,
                UINT16_C(0));
    packed_weights += (primary_tile - kernel_size) * cr_block_size;
  }
}

void xnn_pack_bf16_f32_dwconv_ghw_w(size_t primary_tile, size_t h, size_t w,
                                    size_t c, size_t channel_tile,
                                    const void* k_ptr, const void* b_ptr,
                                    const void* scale, void* packed_weights,
                                    size_t per_tile_extra_bytes,
                                    const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  const size_t kernel_size = h * w;
  assert(kernel_size <= primary_tile);

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    float* packed_b = (float*)packed_weights;
    copy_bias(b, cr_block_start, cr_block_size, packed_b);
    uint16_t* packed_k = (uint16_t*)(packed_b + channel_tile);

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        packed_k[cr_block_offset] =
            k[((cr_block_start + cr_block_offset) * h + y) * w + x];
      }
      packed_k += channel_tile;
      advance_x_y(h, &x, &y);
    }
    std::fill_n(packed_k, (primary_tile - kernel_size) * channel_tile,
                UINT16_C(0));
    packed_k += (primary_tile - kernel_size) * channel_tile;
    packed_weights = (void*)((uintptr_t)packed_k + per_tile_extra_bytes);
  }
}

void xnn_pack_f32_to_f16_dwconv_ghw_w(
    size_t primary_tile, size_t h, size_t w, size_t c, size_t channel_tile,
    const void* k_ptr, const void* b_ptr, const void* scale,
    void* packed_weights_ptr, size_t per_tile_extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_weights);
    packed_weights += channel_tile;

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const xnn_float16 kv = xnn_float16_from_float(
            k[((cr_block_start + cr_block_offset) * h + y) * w + x]);
        *packed_weights++ = kv;
      }
      packed_weights += channel_tile - cr_block_size;
      advance_x_y(h, &x, &y);
    }
    std::fill_n(packed_weights, (primary_tile - kernel_size) * channel_tile,
                static_cast<xnn_float16>(0.0f));
    packed_weights += (primary_tile - kernel_size) * cr_block_size;
  }
}

void xnn_pack_qu8_dwconv_ghw_w(size_t primary_tile, size_t h, size_t w,
                               size_t c, size_t channel_tile, const void* k_ptr,
                               const void* b_ptr, const void* scale,
                               void* packed_weights,
                               size_t per_tile_extra_bytes,
                               const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qu8_packing_params* params =
      static_cast<const struct xnn_qu8_packing_params*>(params_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;

  const int32_t izp = (int32_t)params->input_zero_point;
  const int32_t boff =
      (int32_t)h * (int32_t)w * izp * (int32_t)params->kernel_zero_point;
  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_b, boff);
    packed_weights =
        (void*)((uintptr_t)packed_weights + channel_tile * sizeof(int32_t));

    // Biases need to be offset by all kernel values.
    for (size_t x = 0; x < w; x++) {
      for (size_t y = 0; y < h; y++) {
        for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
             cr_block_offset++) {
          const uint8_t kv =
              k[((cr_block_start + cr_block_offset) * h + y) * w + x];
          unaligned_indexed_store_s32(
              packed_b, cr_block_offset,
              unaligned_indexed_load_s32(packed_b, cr_block_offset) -
                  (int32_t)kv * izp);
        }
      }
    }

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const uint8_t kv =
            k[((cr_block_start + cr_block_offset) * h + y) * w + x];
        *((uint8_t*)packed_weights) = kv;
        packed_weights = (void*)((uintptr_t)packed_weights + sizeof(uint8_t));
      }
      packed_weights =
          (void*)((uintptr_t)packed_weights +
                  (channel_tile - cr_block_size) * sizeof(uint8_t));
      advance_x_y(h, &x, &y);
    }
    std::fill_n((uint8_t*)packed_weights,
                (primary_tile - kernel_size) * channel_tile,
                params->kernel_zero_point);
    packed_weights = (void*)((uintptr_t)packed_weights +
                             (primary_tile - kernel_size) * cr_block_size);
  }
}

void xnn_pack_qs8_dwconv_ghw_w(size_t primary_tile, size_t h, size_t w,
                               size_t c, size_t channel_tile, const void* k_ptr,
                               const void* b_ptr, const void* scale,
                               void* packed_weights,
                               size_t per_tile_extra_bytes,
                               const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;
  const uint32_t izp = (uint32_t)params->input_zero_point;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_b);
    packed_weights =
        (void*)((uintptr_t)packed_weights + channel_tile * sizeof(int32_t));

    // Biases need to be offset by all kernel values.
    for (size_t x = 0; x < w; x++) {
      for (size_t y = 0; y < h; y++) {
        for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
             cr_block_offset++) {
          const int8_t kv =
              k[((cr_block_start + cr_block_offset) * h + y) * w + x];
          packed_b[cr_block_offset] =
              packed_b[cr_block_offset] - (uint32_t)kv * izp;
        }
      }
    }

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const int8_t kv =
            k[((cr_block_start + cr_block_offset) * h + y) * w + x];
        *((int8_t*)packed_weights) = kv;
        packed_weights = (void*)((uintptr_t)packed_weights + sizeof(int8_t));
      }
      std::fill_n((int8_t*)packed_weights, channel_tile - cr_block_size,
                  INT8_C(0));
      packed_weights = (void*)((uintptr_t)packed_weights +
                               (channel_tile - cr_block_size) * sizeof(int8_t));
      advance_x_y(h, &x, &y);
    }
    std::fill_n((int8_t*)packed_weights,
                (primary_tile - kernel_size) * channel_tile, INT8_C(0));
    packed_weights = (void*)((uintptr_t)packed_weights +
                             (primary_tile - kernel_size) * cr_block_size);
    // We need to pack extra bytes for scale values here.
    packed_weights = (void*)((uintptr_t)packed_weights + per_tile_extra_bytes);
  }
}

void xnn_pack_f32_dwconv_hwg_w(size_t primary_tile, size_t h, size_t w,
                               size_t c, size_t channel_tile, const void* k_ptr,
                               const void* b_ptr, const void* scale,
                               void* packed_weights_ptr,
                               size_t per_tile_extra_bytes,
                               const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_weights);
    packed_weights += channel_tile;

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const float kv =
            k[(y * w + x) * c + (cr_block_start + cr_block_offset)];
        *packed_weights++ = kv;
      }
      packed_weights += channel_tile - cr_block_size;
      advance_x_y(h, &x, &y);
    }
    std::fill_n(packed_weights, (primary_tile - kernel_size) * channel_tile,
                0.0f);
    packed_weights += (primary_tile - kernel_size) * cr_block_size;
  }
}

void xnn_pack_kai_f32_dwconv_hwg_w(size_t primary_tile, size_t h, size_t w,
                                   size_t c, size_t channel_tile,
                                   const void* k_ptr, const void* b_ptr,
                                   const void* scale, void* packed_weights_ptr,
                                   size_t per_tile_extra_bytes,
                                   const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  assert(primary_tile == 9);
  assert(h == 3);
  assert(w == 3);
  assert(per_tile_extra_bytes == 0);
  const size_t kernel_size = h * w;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    for (size_t cr_block_offset = 0; cr_block_offset < channel_tile;
         cr_block_offset++) {
      packed_weights[cr_block_offset] =
          cr_block_offset < cr_block_size && b != nullptr
              ? b[cr_block_start + cr_block_offset]
              : 0.0f;
    }
    packed_weights += channel_tile;

    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < channel_tile;
           cr_block_offset++) {
        packed_weights[cr_block_offset] =
            cr_block_offset < cr_block_size
                ? k[i * c + cr_block_start + cr_block_offset]
                : 0.0f;
      }
      packed_weights += channel_tile;
    }
  }
}

void xnn_pack_f16_dwconv_hwg_w(size_t primary_tile, size_t h, size_t w,
                               size_t c, size_t channel_tile, const void* k_ptr,
                               const void* b_ptr, const void* scale,
                               void* packed_weights_ptr,
                               size_t per_tile_extra_bytes,
                               const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_weights);
    packed_weights += channel_tile;

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const uint16_t kv =
            k[(y * w + x) * c + (cr_block_start + cr_block_offset)];
        *packed_weights++ = kv;
      }
      packed_weights += channel_tile - cr_block_size;
      advance_x_y(h, &x, &y);
    }
    std::fill_n(packed_weights, (primary_tile - kernel_size) * channel_tile,
                UINT16_C(0));
    packed_weights += (primary_tile - kernel_size) * cr_block_size;
  }
}

void xnn_pack_bf16_f32_dwconv_hwg_w(size_t primary_tile, size_t h, size_t w,
                                    size_t c, size_t channel_tile,
                                    const void* k_ptr, const void* b_ptr,
                                    const void* scale, void* packed_weights,
                                    size_t per_tile_extra_bytes,
                                    const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  const size_t kernel_size = h * w;
  assert(kernel_size <= primary_tile);

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    float* packed_b = (float*)packed_weights;
    copy_bias(b, cr_block_start, cr_block_size, packed_b);
    uint16_t* packed_k = (uint16_t*)(packed_b + channel_tile);

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        packed_k[cr_block_offset] =
            k[(y * w + x) * c + (cr_block_start + cr_block_offset)];
      }
      packed_k += channel_tile;
      advance_x_y(h, &x, &y);
    }
    std::fill_n(packed_k, (primary_tile - kernel_size) * channel_tile,
                UINT16_C(0));
    packed_k += (primary_tile - kernel_size) * channel_tile;
    packed_weights = (void*)((uintptr_t)packed_k + per_tile_extra_bytes);
  }
}

void xnn_pack_f32_to_f16_dwconv_hwg_w(
    size_t primary_tile, size_t h, size_t w, size_t c, size_t channel_tile,
    const void* k_ptr, const void* b_ptr, const void* scale,
    void* packed_weights_ptr, size_t per_tile_extra_bytes, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_weights);
    packed_weights += channel_tile;

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const xnn_float16 kv = xnn_float16_from_float(
            k[(y * w + x) * c + (cr_block_start + cr_block_offset)]);
        *packed_weights++ = kv;
      }
      packed_weights += channel_tile - cr_block_size;
      advance_x_y(h, &x, &y);
    }
    std::fill_n(packed_weights, (primary_tile - kernel_size) * channel_tile,
                xnn_float16_zero());
    packed_weights += (primary_tile - kernel_size) * cr_block_size;
  }
}

void xnn_pack_qu8_dwconv_hwg_w(size_t primary_tile, size_t h, size_t w,
                               size_t c, size_t channel_tile, const void* k_ptr,
                               const void* b_ptr, const void* scale,
                               void* packed_weights,
                               size_t per_tile_extra_bytes,
                               const void* params_ptr) {
  const uint8_t* k = static_cast<const uint8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qu8_packing_params* params =
      static_cast<const struct xnn_qu8_packing_params*>(params_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;

  const int32_t izp = (int32_t)params->input_zero_point;
  const int32_t boff =
      (int32_t)h * (int32_t)w * izp * (int32_t)params->kernel_zero_point;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_b, boff);
    packed_weights =
        (void*)((uintptr_t)packed_weights + channel_tile * sizeof(int32_t));

    // Biases need to be offset by all kernel values.
    for (size_t x = 0; x < w; x++) {
      for (size_t y = 0; y < h; y++) {
        for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
             cr_block_offset++) {
          const uint8_t kv =
              k[(y * w + x) * c + (cr_block_start + cr_block_offset)];
          unaligned_indexed_store_s32(
              packed_b, cr_block_offset,
              unaligned_indexed_load_s32(packed_b, cr_block_offset) -
                  (int32_t)kv * izp);
        }
      }
    }

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const uint8_t kv =
            k[(y * w + x) * c + (cr_block_start + cr_block_offset)];
        *((uint8_t*)packed_weights) = kv;
        packed_weights = (void*)((uintptr_t)packed_weights + sizeof(uint8_t));
      }
      packed_weights =
          (void*)((uintptr_t)packed_weights +
                  (channel_tile - cr_block_size) * sizeof(uint8_t));
      advance_x_y(h, &x, &y);
    }
    std::fill_n((uint8_t*)packed_weights,
                (primary_tile - kernel_size) * channel_tile,
                params->kernel_zero_point);
    packed_weights = (void*)((uintptr_t)packed_weights +
                             (primary_tile - kernel_size) * cr_block_size);
  }
}

void xnn_pack_qs8_dwconv_hwg_w(size_t primary_tile, size_t h, size_t w,
                               size_t c, size_t channel_tile, const void* k_ptr,
                               const void* b_ptr, const void* scale,
                               void* packed_weights,
                               size_t per_tile_extra_bytes,
                               const void* params_ptr) {
  const int8_t* k = static_cast<const int8_t*>(k_ptr);
  const int32_t* b = static_cast<const int32_t*>(b_ptr);
  const struct xnn_qs8_packing_params* params =
      static_cast<const struct xnn_qs8_packing_params*>(params_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);
  size_t kernel_size = h * w;

  const uint32_t izp = (uint32_t)params->input_zero_point;

  for (size_t cr_block_start = 0; cr_block_start < c;
       cr_block_start += channel_tile) {
    unaligned_int32_t* packed_b = (unaligned_int32_t*)packed_weights;
    const size_t cr_block_size = min(c - cr_block_start, channel_tile);
    copy_bias(b, cr_block_start, cr_block_size, packed_b);
    packed_weights =
        (void*)((uintptr_t)packed_weights + channel_tile * sizeof(int32_t));

    // Biases need to be offset by all kernel values.
    for (size_t x = 0; x < w; x++) {
      for (size_t y = 0; y < h; y++) {
        for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
             cr_block_offset++) {
          const int8_t kv =
              k[(y * w + x) * c + (cr_block_start + cr_block_offset)];
          packed_b[cr_block_offset] =
              packed_b[cr_block_offset] - (uint32_t)kv * izp;
        }
      }
    }

    // Stores the x and y index that should be processed next.
    size_t x = 0;
    size_t y = 0;
    for (size_t i = 0; i < kernel_size; i++) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        const int8_t kv =
            k[(y * w + x) * c + (cr_block_start + cr_block_offset)];
        *((int8_t*)packed_weights) = kv;
        packed_weights = (void*)((uintptr_t)packed_weights + sizeof(int8_t));
      }
      packed_weights = (void*)((uintptr_t)packed_weights +
                               (channel_tile - cr_block_size) * sizeof(int8_t));
      advance_x_y(h, &x, &y);
    }
    std::fill_n((int8_t*)packed_weights,
                (primary_tile - kernel_size) * channel_tile, INT8_C(0));
    packed_weights = (void*)((uintptr_t)packed_weights +
                             (primary_tile - kernel_size) * cr_block_size);
    // We need to pack extra bytes for scale values here.
    packed_weights = (void*)((uintptr_t)packed_weights + per_tile_extra_bytes);
  }
}

void xnn_pack_f32_dconv_oki_w(size_t nc, size_t kc, size_t nr, size_t kh,
                              size_t kw, const void* k_ptr, const void* b_ptr,
                              void* packed_weights_ptr, const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
    const size_t nr_block_size = min(nc - nr_block_start, nr);
    if XNN_LIKELY (b != nullptr) {
      for (size_t nr_block_offset = 0; nr_block_offset < nr;
           nr_block_offset++) {
        *packed_weights++ = b[min(nr_block_offset, nr_block_size - 1)];
      }
    } else {
      size_t n = nr;
      do {
        *packed_weights++ = 0.0f;
      } while (--n != 0);
    }

    for (size_t kx = 0; kx < kw; kx++) {
      for (size_t c = 0; c < kc; c++) {
        for (size_t ky = 0; ky < kh; ky++) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr;
               nr_block_offset++) {
            *packed_weights++ =
                k[(((nr_block_start + min(nr_block_offset, nr_block_size - 1)) *
                        kh +
                    ky) *
                       kw +
                   kx) *
                      kc +
                  c];
          }
        }
      }
    }
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nr;
    }
  }
}

void xnn_pack_f32_to_f16_dconv_oki_w(size_t nc, size_t kc, size_t nr, size_t kh,
                                     size_t kw, const void* k_ptr,
                                     const void* b_ptr,
                                     void* packed_weights_ptr,
                                     const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
    const size_t nr_block_size = min(nc - nr_block_start, nr);
    if XNN_LIKELY (b != nullptr) {
      for (size_t nr_block_offset = 0; nr_block_offset < nr;
           nr_block_offset++) {
        *packed_weights++ =
            xnn_float16_from_float(b[min(nr_block_offset, nr_block_size - 1)]);
      }
    } else {
      size_t n = nr;
      do {
        *packed_weights++ = xnn_float16_zero();
      } while (--n != 0);
    }

    for (size_t kx = 0; kx < kw; kx++) {
      for (size_t c = 0; c < kc; c++) {
        for (size_t ky = 0; ky < kh; ky++) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr;
               nr_block_offset++) {
            *packed_weights++ = xnn_float16_from_float(
                k[(((nr_block_start + min(nr_block_offset, nr_block_size - 1)) *
                        kh +
                    ky) *
                       kw +
                   kx) *
                      kc +
                  c]);
          }
        }
      }
    }
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nr;
    }
  }
}

void xnn_pack_f16_dconv_oki_w(size_t nc, size_t kc, size_t nr, size_t kh,
                              size_t kw, const void* k_ptr, const void* b_ptr,
                              void* packed_weights_ptr, const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t nr_block_start = 0; nr_block_start < nc; nr_block_start += nr) {
    const size_t nr_block_size = min(nc - nr_block_start, nr);
    if XNN_LIKELY (b != nullptr) {
      for (size_t nr_block_offset = 0; nr_block_offset < nr;
           nr_block_offset++) {
        *packed_weights++ = b[min(nr_block_offset, nr_block_size - 1)];
      }
    } else {
      size_t n = nr;
      do {
        *packed_weights++ = 0;
      } while (--n != 0);
    }

    for (size_t kx = 0; kx < kw; kx++) {
      for (size_t c = 0; c < kc; c++) {
        for (size_t ky = 0; ky < kh; ky++) {
          for (size_t nr_block_offset = 0; nr_block_offset < nr;
               nr_block_offset++) {
            *packed_weights++ =
                k[(((nr_block_start + min(nr_block_offset, nr_block_size - 1)) *
                        kh +
                    ky) *
                       kw +
                   kx) *
                      kc +
                  c];
          }
        }
      }
    }
    if XNN_UNPREDICTABLE (b != nullptr) {
      b += nr;
    }
  }
}

void xnn_pack_f32_chw_dwconv_ghw_w(size_t kernel_size, size_t groups,
                                   const void* k_ptr, const void* b_ptr,
                                   void* packed_weights_ptr,
                                   const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t g = 0; g < groups; g++) {
    if XNN_LIKELY (b != nullptr) {
      *packed_weights = *b++;
    } else {
      *packed_weights = 0.0f;
    }
    packed_weights += 1;
    for (size_t i = 0; i < kernel_size; i++) {
      *packed_weights++ = k[g * kernel_size + i];
    }
  }
}

void xnn_pack_f32_to_f16_chw_dwconv_ghw_w(size_t kernel_size, size_t groups,
                                          const void* k_ptr, const void* b_ptr,
                                          void* packed_weights_ptr,
                                          const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t g = 0; g < groups; g++) {
    if XNN_LIKELY (b != nullptr) {
      *packed_weights = xnn_float16_from_float(*b++);
    } else {
      *packed_weights = xnn_float16_zero();
    }
    packed_weights += 1;
    for (size_t i = 0; i < kernel_size; i++) {
      *packed_weights++ = xnn_float16_from_float(k[g * kernel_size + i]);
    }
  }
}

void xnn_pack_f16_chw_dwconv_ghw_w(size_t kernel_size, size_t groups,
                                   const void* k_ptr, const void* b_ptr,
                                   void* packed_weights_ptr,
                                   const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t g = 0; g < groups; g++) {
    if XNN_LIKELY (b != nullptr) {
      *packed_weights = *b++;
    } else {
      *packed_weights = 0;
    }
    packed_weights += 1;
    for (size_t i = 0; i < kernel_size; i++) {
      *packed_weights++ = k[g * kernel_size + i];
    }
  }
}

void xnn_pack_f32_chw_dwconv_hwg_w(size_t kernel_size, size_t groups,
                                   const void* k_ptr, const void* b_ptr,
                                   void* packed_weights_ptr,
                                   const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t g = 0; g < groups; g++) {
    if XNN_LIKELY (b != nullptr) {
      *packed_weights = *b++;
    } else {
      *packed_weights = 0.0f;
    }
    packed_weights += 1;
    for (size_t i = 0; i < kernel_size; i++) {
      *packed_weights++ = k[i * groups + g];
    }
  }
}

void xnn_pack_f16_chw_dwconv_hwg_w(size_t kernel_size, size_t groups,
                                   const void* k_ptr, const void* b_ptr,
                                   void* packed_weights_ptr,
                                   const void* params) {
  const uint16_t* k = static_cast<const uint16_t*>(k_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t g = 0; g < groups; g++) {
    if XNN_LIKELY (b != nullptr) {
      *packed_weights = *b++;
    } else {
      *packed_weights = 0;
    }
    packed_weights += 1;
    for (size_t i = 0; i < kernel_size; i++) {
      *packed_weights++ = k[i * groups + g];
    }
  }
}

void xnn_pack_f32_to_f16_chw_dwconv_hwg_w(size_t kernel_size, size_t groups,
                                          const void* k_ptr, const void* b_ptr,
                                          void* packed_weights_ptr,
                                          const void* params) {
  const float* k = static_cast<const float*>(k_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(k != nullptr);
  assert(packed_weights != nullptr);

  for (size_t g = 0; g < groups; g++) {
    if XNN_LIKELY (b != nullptr) {
      *packed_weights = xnn_float16_from_float(*b++);
    } else {
      *packed_weights = xnn_float16_zero();
    }
    packed_weights += 1;
    for (size_t i = 0; i < kernel_size; i++) {
      *packed_weights++ = xnn_float16_from_float(k[i * groups + g]);
    }
  }
}

void xnn_pack_f32_vmulcaddc_w(size_t c, size_t cr, const void* s_ptr,
                              const void* b_ptr, void* packed_weights_ptr,
                              const void* params) {
  const float* s = static_cast<const float*>(s_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  float* packed_weights = static_cast<float*>(packed_weights_ptr);
  assert(s != nullptr);
  assert(packed_weights != nullptr);

  for (size_t cr_block_start = 0; cr_block_start < c; cr_block_start += cr) {
    const size_t cr_block_size = min(c - cr_block_start, cr);
    for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
         cr_block_offset++) {
      *packed_weights++ = s[cr_block_start + cr_block_offset];
    }
    packed_weights += cr - cr_block_size;
    if XNN_LIKELY (b != nullptr) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        *packed_weights++ = b[cr_block_start + cr_block_offset];
      }
    } else {
      size_t n = cr_block_size;
      do {
        *packed_weights++ = 0.0f;
      } while (--n != 0);
    }
    packed_weights += cr - cr_block_size;
  }
}

void xnn_pack_f16_vmulcaddc_w(size_t c, size_t cr, const void* s_ptr,
                              const void* b_ptr, void* packed_weights_ptr,
                              const void* params) {
  const uint16_t* s = static_cast<const uint16_t*>(s_ptr);
  const uint16_t* b = static_cast<const uint16_t*>(b_ptr);
  uint16_t* packed_weights = static_cast<uint16_t*>(packed_weights_ptr);
  assert(s != nullptr);
  assert(packed_weights != nullptr);

  for (size_t cr_block_start = 0; cr_block_start < c; cr_block_start += cr) {
    const size_t cr_block_size = min(c - cr_block_start, cr);
    for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
         cr_block_offset++) {
      *packed_weights++ = s[cr_block_start + cr_block_offset];
    }
    packed_weights += cr - cr_block_size;
    if XNN_LIKELY (b != nullptr) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        *packed_weights++ = b[cr_block_start + cr_block_offset];
      }
    } else {
      size_t n = cr_block_size;
      do {
        *packed_weights++ = 0;
      } while (--n != 0);
    }
    packed_weights += cr - cr_block_size;
  }
}

void xnn_pack_f32_to_f16_vmulcaddc_w(size_t c, size_t cr, const void* s_ptr,
                                     const void* b_ptr,
                                     void* packed_weights_ptr,
                                     const void* params) {
  const float* s = static_cast<const float*>(s_ptr);
  const float* b = static_cast<const float*>(b_ptr);
  xnn_float16* packed_weights = static_cast<xnn_float16*>(packed_weights_ptr);
  assert(s != nullptr);
  assert(packed_weights != nullptr);

  for (size_t cr_block_start = 0; cr_block_start < c; cr_block_start += cr) {
    const size_t cr_block_size = min(c - cr_block_start, cr);
    for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
         cr_block_offset++) {
      *packed_weights++ =
          xnn_float16_from_float(s[cr_block_start + cr_block_offset]);
    }
    packed_weights += cr - cr_block_size;
    if XNN_LIKELY (b != nullptr) {
      for (size_t cr_block_offset = 0; cr_block_offset < cr_block_size;
           cr_block_offset++) {
        *packed_weights++ =
            xnn_float16_from_float(b[cr_block_start + cr_block_offset]);
      }
    } else {
      size_t n = cr_block_size;
      do {
        *packed_weights++ = xnn_float16_zero();
      } while (--n != 0);
    }
    packed_weights += cr - cr_block_size;
  }
}

void xnn_analyze_f32_spmm_w(size_t group_output_channels,
                            size_t group_input_channels, const void* kernel_ptr,
                            struct xnn_spmm_packing_params* params) {
  const float* kernel = static_cast<const float*>(kernel_ptr);
  assert(kernel != nullptr);
  assert(params != nullptr);

  // Count number of non-zero values.
  size_t num_nonzeroes = 0;
  size_t num_nonzero_blocks2 = 0;
  size_t num_nonzero_blocks4 = 0;
  for (size_t oc = 0; oc < round_down_po2(group_output_channels, 4); oc += 4) {
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      const size_t row0_nonzero =
          (size_t)(kernel[oc * group_input_channels + ic] != 0.0f);
      const size_t row1_nonzero =
          (size_t)(kernel[(oc + 1) * group_input_channels + ic] != 0.0f);
      const size_t row2_nonzero =
          (size_t)(kernel[(oc + 2) * group_input_channels + ic] != 0.0f);
      const size_t row3_nonzero =
          (size_t)(kernel[(oc + 3) * group_input_channels + ic] != 0.0f);
      num_nonzeroes +=
          row0_nonzero + row1_nonzero + row2_nonzero + row3_nonzero;
      num_nonzero_blocks2 +=
          (row0_nonzero | row1_nonzero) + (row2_nonzero | row3_nonzero);
      num_nonzero_blocks4 +=
          (row0_nonzero | row1_nonzero | row2_nonzero | row3_nonzero);
    }
  }
  const size_t num_block4_nonzeroes = num_nonzeroes;
  for (size_t oc = round_down_po2(group_output_channels, 4);
       oc < round_down_po2(group_output_channels, 2); oc += 2) {
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      const size_t row0_nonzero =
          (size_t)(kernel[oc * group_input_channels + ic] != 0.0f);
      const size_t row1_nonzero =
          (size_t)(kernel[(oc + 1) * group_input_channels + ic] != 0.0f);
      num_nonzeroes += row0_nonzero + row1_nonzero;
      num_nonzero_blocks2 += (row0_nonzero | row1_nonzero);
    }
  }
  const size_t num_block2_nonzeroes = num_nonzeroes;
  for (size_t oc = round_down_po2(group_output_channels, 2);
       oc < group_output_channels; oc++) {
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      num_nonzeroes += (size_t)(kernel[oc * group_input_channels + ic] != 0.0f);
    }
  }
  params->num_nonzeroes = num_nonzeroes;
  params->num_nonzero_blocks2 = num_nonzero_blocks2;
  params->num_nonzero_blocks4 = num_nonzero_blocks4;
  params->num_block2_nonzeroes = num_block2_nonzeroes;
  params->num_block4_nonzeroes = num_block4_nonzeroes;
}

void xnn_analyze_f16_spmm_w(size_t group_output_channels,
                            size_t group_input_channels, const void* kernel_ptr,
                            struct xnn_spmm_packing_params* params) {
  const xnn_float16* kernel = static_cast<const xnn_float16*>(kernel_ptr);
  assert(kernel != nullptr);
  assert(params != nullptr);

  // Count number of non-zero values.
  size_t num_nonzeroes = 0;
  size_t num_nonzero_blocks2 = 0;
  size_t num_nonzero_blocks4 = 0;
  for (size_t oc = 0; oc < round_down_po2(group_output_channels, 4); oc += 4) {
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      const size_t row0_nonzero =
          (size_t)!xnn_float16_is_zero(kernel[oc * group_input_channels + ic]);
      const size_t row1_nonzero = (size_t)!xnn_float16_is_zero(
          kernel[(oc + 1) * group_input_channels + ic]);
      const size_t row2_nonzero = (size_t)!xnn_float16_is_zero(
          kernel[(oc + 2) * group_input_channels + ic]);
      const size_t row3_nonzero = (size_t)!xnn_float16_is_zero(
          kernel[(oc + 3) * group_input_channels + ic]);
      num_nonzeroes +=
          row0_nonzero + row1_nonzero + row2_nonzero + row3_nonzero;
      num_nonzero_blocks2 +=
          (row0_nonzero | row1_nonzero) + (row2_nonzero | row3_nonzero);
      num_nonzero_blocks4 +=
          (row0_nonzero | row1_nonzero | row2_nonzero | row3_nonzero);
    }
  }
  const size_t num_block4_nonzeroes = num_nonzeroes;
  for (size_t oc = round_down_po2(group_output_channels, 4);
       oc < round_down_po2(group_output_channels, 2); oc += 2) {
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      const size_t row0_nonzero =
          (size_t)!xnn_float16_is_zero(kernel[oc * group_input_channels + ic]);
      const size_t row1_nonzero = (size_t)!xnn_float16_is_zero(
          kernel[(oc + 1) * group_input_channels + ic]);
      num_nonzeroes += row0_nonzero + row1_nonzero;
      num_nonzero_blocks2 += (row0_nonzero | row1_nonzero);
    }
  }
  const size_t num_block2_nonzeroes = num_nonzeroes;
  for (size_t oc = round_down_po2(group_output_channels, 2);
       oc < group_output_channels; oc++) {
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      num_nonzeroes +=
          (size_t)!xnn_float16_is_zero(kernel[oc * group_input_channels + ic]);
    }
  }
  params->num_nonzeroes = num_nonzeroes;
  params->num_nonzero_blocks2 = num_nonzero_blocks2;
  params->num_nonzero_blocks4 = num_nonzero_blocks4;
  params->num_block2_nonzeroes = num_block2_nonzeroes;
  params->num_block4_nonzeroes = num_block4_nonzeroes;
}

enum xnn_status xnn_pack_f32_spmm_w(
    size_t group_output_channels, size_t output_channels_block_size,
    size_t group_input_channels, const void* kernel_ptr, const void* bias_ptr,
    int32_t* input_channel_diffs, uint32_t* output_channel_nonzeros,
    void* nonzero_values_ptr, size_t* first_input_channel) {
  const float* kernel = static_cast<const float*>(kernel_ptr);
  const float* bias = static_cast<const float*>(bias_ptr);
  float* nonzero_values = static_cast<float*>(nonzero_values_ptr);
  size_t first_ic = 0, last_ic = 0;
  bool first_nonzero = true;
  for (size_t ocb = 0;
       ocb < round_down_po2(group_output_channels, output_channels_block_size);
       ocb += output_channels_block_size) {
    if XNN_LIKELY (bias != nullptr) {
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        *nonzero_values++ = bias[ocb + oco];
      }
    } else {
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        *nonzero_values++ = 0.0f;
      }
    }
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      bool is_nonzero_block = false;
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        is_nonzero_block |=
            (kernel[(ocb + oco) * group_input_channels + ic] != 0.0f);
      }
      if (is_nonzero_block) {
        for (size_t oco = 0; oco < output_channels_block_size; oco++) {
          *nonzero_values++ = kernel[(ocb + oco) * group_input_channels + ic];
        }
        if (first_nonzero) {
          first_ic = ic;
        } else {
          const int64_t diff = (int64_t)((uint64_t)ic - (uint64_t)last_ic) *
                               (int64_t)sizeof(float);
          if (diff != (int64_t)(int32_t)diff) {
            xnn_log_error(
                "failed to convert kernel to sparse representation: scaled "
                "difference in input channels exceeds int32_t range");
            return xnn_status_unsupported_parameter;
          }
          *input_channel_diffs++ = (int32_t)diff;
        }
        first_nonzero = false;
        last_ic = ic;
        *output_channel_nonzeros += 1;
      }
    }
    output_channel_nonzeros += 1;
  }
  for (size_t oc =
           round_down_po2(group_output_channels, output_channels_block_size);
       oc < group_output_channels; oc++) {
    if XNN_LIKELY (bias != nullptr) {
      *nonzero_values++ = bias[oc];
    } else {
      *nonzero_values++ = 0.0f;
    }
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      const float weight = kernel[oc * group_input_channels + ic];
      if (weight != 0.0f) {
        *nonzero_values++ = weight;
        if (first_nonzero) {
          first_ic = ic;
        } else {
          const int64_t diff = (int64_t)((uint64_t)ic - (uint64_t)last_ic) *
                               (int64_t)sizeof(float);
          if (diff != (int64_t)(int32_t)diff) {
            xnn_log_error(
                "failed to convert kernel to sparse representation: scaled "
                "difference in input channels exceeds int32_t range");
            return xnn_status_unsupported_parameter;
          }
          *input_channel_diffs++ = (int32_t)diff;
        }
        first_nonzero = false;
        last_ic = ic;
        *output_channel_nonzeros += 1;
      }
    }
    output_channel_nonzeros += 1;
  }
  // If there are any non-zero elements, we have to return to the initial input
  // channel.
  if (!first_nonzero) {
    const int64_t diff = (int64_t)((uint64_t)first_ic - (uint64_t)last_ic) *
                         (int64_t)sizeof(float);
    if (diff != (int64_t)(int32_t)diff) {
      xnn_log_error(
          "failed to convert kernel to sparse representation: scaled "
          "difference in input channels exceeds int32_t range");
      return xnn_status_unsupported_parameter;
    }
    *input_channel_diffs++ = (int32_t)diff;
  }
  *first_input_channel = first_ic;
  return xnn_status_success;
}

enum xnn_status xnn_pack_f32_to_f16_spmm_w(
    size_t group_output_channels, size_t output_channels_block_size,
    size_t group_input_channels, const void* kernel_ptr, const void* bias_ptr,
    int32_t* input_channel_diffs, uint32_t* output_channel_nonzeros,
    void* nonzero_values_ptr,  // fp16 values
    size_t* first_input_channel) {
  const float* kernel = static_cast<const float*>(kernel_ptr);
  const float* bias = static_cast<const float*>(bias_ptr);
  xnn_float16* nonzero_values = static_cast<xnn_float16*>(nonzero_values_ptr);
  size_t first_ic = 0, last_ic = 0;
  bool first_nonzero = true;
  for (size_t ocb = 0;
       ocb < round_down_po2(group_output_channels, output_channels_block_size);
       ocb += output_channels_block_size) {
    if XNN_LIKELY (bias != nullptr) {
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        *nonzero_values++ = xnn_float16_from_float(bias[ocb + oco]);
      }
    } else {
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        *nonzero_values++ = xnn_float16_zero();
      }
    }
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      bool is_nonzero_block = false;
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        is_nonzero_block |=
            (kernel[(ocb + oco) * group_input_channels + ic] != 0.0f);
      }
      if (is_nonzero_block) {
        for (size_t oco = 0; oco < output_channels_block_size; oco++) {
          *nonzero_values++ = xnn_float16_from_float(
              kernel[(ocb + oco) * group_input_channels + ic]);
        }
        if (first_nonzero) {
          first_ic = ic;
        } else {
          const int64_t diff = (int64_t)((uint64_t)ic - (uint64_t)last_ic) *
                               (int64_t)sizeof(uint16_t);
          if (diff != (int64_t)(int32_t)diff) {
            xnn_log_error(
                "failed to convert kernel to sparse representation: scaled "
                "difference in input channels exceeds int32_t range");
            return xnn_status_unsupported_parameter;
          }
          *input_channel_diffs++ = (int32_t)diff;
        }
        first_nonzero = false;
        last_ic = ic;
        *output_channel_nonzeros += 1;
      }
    }
    output_channel_nonzeros += 1;
  }
  for (size_t oc =
           round_down_po2(group_output_channels, output_channels_block_size);
       oc < group_output_channels; oc++) {
    if XNN_LIKELY (bias != nullptr) {
      *nonzero_values++ = xnn_float16_from_float(bias[oc]);
    } else {
      *nonzero_values++ = xnn_float16_zero();
    }
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      const float weight = kernel[oc * group_input_channels + ic];
      if (weight != 0.0f) {
        *nonzero_values++ = xnn_float16_from_float(weight);
        if (first_nonzero) {
          first_ic = ic;
        } else {
          const int64_t diff = (int64_t)((uint64_t)ic - (uint64_t)last_ic) *
                               (int64_t)sizeof(uint16_t);
          if (diff != (int64_t)(int32_t)diff) {
            xnn_log_error(
                "failed to convert kernel to sparse representation: scaled "
                "difference in input channels exceeds int32_t range");
            return xnn_status_unsupported_parameter;
          }
          *input_channel_diffs++ = (int32_t)diff;
        }
        first_nonzero = false;
        last_ic = ic;
        *output_channel_nonzeros += 1;
      }
    }
    output_channel_nonzeros += 1;
  }
  // If there are any non-zero elements, we have to return to the initial input
  // channel.
  if (!first_nonzero) {
    const int64_t diff = (int64_t)((uint64_t)first_ic - (uint64_t)last_ic) *
                         (int64_t)sizeof(uint16_t);
    if (diff != (int64_t)(int32_t)diff) {
      xnn_log_error(
          "failed to convert kernel to sparse representation: scaled "
          "difference in input channels exceeds int32_t range");
      return xnn_status_unsupported_parameter;
    }
    *input_channel_diffs++ = (int32_t)diff;
  }
  *first_input_channel = first_ic;
  return xnn_status_success;
}

enum xnn_status xnn_pack_f16_spmm_w(size_t group_output_channels,
                                    size_t output_channels_block_size,
                                    size_t group_input_channels,
                                    const void* kernel_ptr,  // fp16 values
                                    const void* bias_ptr,    // fp16 values
                                    int32_t* input_channel_diffs,
                                    uint32_t* output_channel_nonzeros,
                                    void* nonzero_values_ptr,  // fp16 values
                                    size_t* first_input_channel) {
  const xnn_float16* kernel = static_cast<const xnn_float16*>(kernel_ptr);
  const xnn_float16* bias = static_cast<const xnn_float16*>(bias_ptr);
  xnn_float16* nonzero_values = static_cast<xnn_float16*>(nonzero_values_ptr);
  size_t first_ic = 0, last_ic = 0;
  bool first_nonzero = true;
  for (size_t ocb = 0;
       ocb < round_down_po2(group_output_channels, output_channels_block_size);
       ocb += output_channels_block_size) {
    if XNN_LIKELY (bias != nullptr) {
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        *nonzero_values++ = bias[ocb + oco];
      }
    } else {
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        *nonzero_values++ = xnn_float16_zero();
      }
    }
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      bool is_nonzero_block = false;
      for (size_t oco = 0; oco < output_channels_block_size; oco++) {
        is_nonzero_block |= !xnn_float16_is_zero(
            kernel[(ocb + oco) * group_input_channels + ic]);
      }
      if (is_nonzero_block) {
        for (size_t oco = 0; oco < output_channels_block_size; oco++) {
          *nonzero_values++ = kernel[(ocb + oco) * group_input_channels + ic];
        }
        if (first_nonzero) {
          first_ic = ic;
        } else {
          const int64_t diff = (int64_t)((uint64_t)ic - (uint64_t)last_ic) *
                               (int64_t)sizeof(uint16_t);
          if (diff != (int64_t)(int32_t)diff) {
            xnn_log_error(
                "failed to convert kernel to sparse representation: scaled "
                "difference in input channels exceeds int32_t range");
            return xnn_status_unsupported_parameter;
          }
          *input_channel_diffs++ = (int32_t)diff;
        }
        first_nonzero = false;
        last_ic = ic;
        *output_channel_nonzeros += 1;
      }
    }
    output_channel_nonzeros += 1;
  }
  for (size_t oc =
           round_down_po2(group_output_channels, output_channels_block_size);
       oc < group_output_channels; oc++) {
    if XNN_LIKELY (bias != nullptr) {
      *nonzero_values++ = bias[oc];
    } else {
      *nonzero_values++ = xnn_float16_zero();
    }
    for (size_t ic = 0; ic < group_input_channels; ic++) {
      const xnn_float16 weight = kernel[oc * group_input_channels + ic];
      if (!xnn_float16_is_zero(weight)) {
        *nonzero_values++ = weight;
        if (first_nonzero) {
          first_ic = ic;
        } else {
          const int64_t diff = (int64_t)((uint64_t)ic - (uint64_t)last_ic) *
                               (int64_t)sizeof(uint16_t);
          if (diff != (int64_t)(int32_t)diff) {
            xnn_log_error(
                "failed to convert kernel to sparse representation: scaled "
                "difference in input channels exceeds int32_t range");
            return xnn_status_unsupported_parameter;
          }
          *input_channel_diffs++ = (int32_t)diff;
        }
        first_nonzero = false;
        last_ic = ic;
        *output_channel_nonzeros += 1;
      }
    }
    output_channel_nonzeros += 1;
  }
  // If there are any non-zero elements, we have to return to the initial input
  // channel.
  if (!first_nonzero) {
    const int64_t diff = (int64_t)((uint64_t)first_ic - (uint64_t)last_ic) *
                         (int64_t)sizeof(uint16_t);
    if (diff != (int64_t)(int32_t)diff) {
      xnn_log_error(
          "failed to convert kernel to sparse representation: scaled "
          "difference in input channels exceeds int32_t range");
      return xnn_status_unsupported_parameter;
    }
    *input_channel_diffs++ = (int32_t)diff;
  }
  *first_input_channel = first_ic;
  return xnn_status_success;
}

#if (XNN_ENABLE_ACE || (XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE)) && \
    !XNN_ENABLE_KLEIDIAI
// Implementation of the KleidiAI `qsi8cxp` RHS packing layout: for each block
// of `nr` columns, K (rounded up to 32) is stored in `kr`-byte steps of `nr`
// columns each, followed by `nr` int32 column sums, `nr` float scales and `nr`
// float biases.
size_t xnn_packed_stride_kai_qs8_weights_and_biases(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  (void)gemm_config;
  (void)unused_block_size;
  (void)unused_k_stride;
  (void)extra_bytes;
  const size_t k_internal = round_up_po2(k, 32);
  size_t stride = 0;
  if (k_internal < k ||
      !xnn_safe_add(k_internal, sizeof(int32_t) + 2 * sizeof(float), &stride)) {
    return SIZE_MAX;
  }
  return stride;
}

void xnn_pack_kai_qs8_weights_and_biases(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  (void)unused_block_size;
  (void)accumulator_init;
  (void)init_extra_data0_fn;
  (void)extra_data0_element_size;
  (void)init_extra_data1_fn;
  (void)extra_data1_element_size;
  if (output_channels == 0 || groups == 0) {
    return;
  }
  const uint32_t nr = gemm_config->nr;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  const struct xnn_qs8_qc8w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc8w_packing_params*>(params);
  const int32_t lhs_zero_point = xnn_params->input_zero_point;
  const float scale_multiplier = xnn_params->scale_multiplier;

  const size_t n = output_channels;
  const size_t k = input_channels;
  const size_t k_internal = round_up_po2(k, 32);
  const size_t block_stride =
      nr * xnn_packed_stride_kai_qs8_weights_and_biases(
               gemm_config, k, /*unused_block_size=*/0,
               /*unused_k_stride=*/0, /*extra_bytes=*/0);
  const size_t num_blocks = divide_round_up(n, nr);
  const bool is_kxn = (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0;
  const size_t rhs_row_stride =
      (k > 0 && k_stride != 0) ? k_stride : (is_kxn ? n : k);
  const size_t weights_group_stride = (is_kxn ? k : n) * rhs_row_stride;

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE
  if (!is_kxn && sr == 1 && nr != 0 && (nr % 4) == 0 && (kr == 4 || kr == 8)) {
    for (size_t group = 0; group < groups; ++group) {
      const int8_t* rhs = weights != nullptr
                              ? reinterpret_cast<const int8_t*>(weights) +
                                    group * weights_group_stride
                              : nullptr;
      const float* bias =
          extra_data0 ? reinterpret_cast<const float*>(extra_data0) + group * n
                      : nullptr;
      const float* scale =
          extra_data1 ? reinterpret_cast<const float*>(extra_data1) + group * n
                      : nullptr;
      uint8_t* packed = reinterpret_cast<uint8_t*>(packed_weights_ptr) +
                        group * num_blocks * block_stride;
      pack_kai_qs8_nxk_qp8_neon(n, k, nr, kr, rhs_row_stride, rhs, bias, scale,
                                packed, lhs_zero_point, scale_multiplier);
    }
    return;
  }
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE

  (void)sr;
  for (size_t group = 0; group < groups; ++group) {
    const int8_t* rhs = weights != nullptr
                            ? reinterpret_cast<const int8_t*>(weights) +
                                  group * weights_group_stride
                            : nullptr;
    const float* bias =
        extra_data0 ? reinterpret_cast<const float*>(extra_data0) + group * n
                    : nullptr;
    const float* scale =
        extra_data1 ? reinterpret_cast<const float*>(extra_data1) + group * n
                    : nullptr;
    uint8_t* packed = reinterpret_cast<uint8_t*>(packed_weights_ptr) +
                      group * num_blocks * block_stride;

    for (size_t block = 0; block < num_blocks; ++block) {
      int8_t* dst_weights = reinterpret_cast<int8_t*>(packed);
      unaligned_int32_t* dst_sums =
          reinterpret_cast<unaligned_int32_t*>(packed + nr * k_internal);
      uint8_t* dst_scales = packed + nr * k_internal + nr * sizeof(int32_t);
      uint8_t* dst_biases = dst_scales + nr * sizeof(float);

      for (size_t nr_idx = 0; nr_idx < nr; ++nr_idx) {
        // Padding columns replicate the last valid column.
        const size_t n_idx = std::min(block * nr + nr_idx, n - 1);
        int32_t sum = 0;
        for (size_t k_idx = 0; k_idx < k_internal; ++k_idx) {
          int8_t v = 0;
          if (k_idx < k) {
            v = is_kxn ? rhs[k_idx * rhs_row_stride + n_idx]
                       : rhs[n_idx * rhs_row_stride + k_idx];
          }
          dst_weights[((k_idx / kr) * nr + nr_idx) * kr + k_idx % kr] = v;
          sum += v;
        }
        dst_sums[nr_idx] = static_cast<int32_t>(
            static_cast<uint32_t>(sum) * static_cast<uint32_t>(lhs_zero_point));
        unaligned_store_f32(
            dst_scales + nr_idx * sizeof(float),
            (scale != nullptr ? unaligned_indexed_load_f32(scale, n_idx)
                              : 1.0f) *
                scale_multiplier);
        unaligned_store_f32(
            dst_biases + nr_idx * sizeof(float),
            bias != nullptr ? unaligned_indexed_load_f32(bias, n_idx) : 0.0f);
      }
      packed += block_stride;
    }
  }
}
#endif  // (XNN_ENABLE_ACE || (XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE)) &&
        // !XNN_ENABLE_KLEIDIAI

#if XNN_ARCH_ARM64 && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2) && \
    XNN_ENABLE_ARM_SME_ACLE && !XNN_ENABLE_KLEIDIAI
size_t xnn_packed_stride_kai_qs8_qc4w_weights_and_biases_sme2(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  (void)gemm_config;
  (void)unused_block_size;
  (void)unused_k_stride;
  (void)extra_bytes;
  return sizeof(int32_t) + round_up_po2(k, 32) / 2 + sizeof(float);
}

void xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  (void)unused_block_size;
  (void)init_extra_data0_fn;
  (void)init_extra_data1_fn;
  (void)extra_data1;
  (void)extra_data1_element_size;
  const struct xnn_qs8_qc4w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc4w_packing_params*>(params);

  if (xnn_params->kernel_zero_point != 0 &&
      xnn_params->kernel_zero_point != 8) {
    xnn_log_error(
        "QS8 QC4W SME2 RHS packing requires a kernel zero point of "
        "0 (signed weights) or 8 (unsigned weights)");
    return;
  }
  if (extra_data0 == nullptr) {
    xnn_log_error("QS8 QC4W SME2 RHS packing requires scale data");
    return;
  }
  if ((flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0) {
    assert((flags & XNN_FLAG_TRANSPOSE_WEIGHTS) == 0);
    xnn_log_error("QS8 QC4W SME2 RHS packing requires NxK weights");
    return;
  }
  if (accumulator_init == nullptr) {
    xnn_log_error("QS8 QC4W SME2 RHS packing requires bias data");
    return;
  }

  const size_t nr = gemm_config->nr != 0 ? gemm_config->nr : 8;
  const size_t packed_stride =
      nr * xnn_packed_stride_kai_qs8_qc4w_weights_and_biases_sme2(
               gemm_config, input_channels, /*unused_block_size=*/0,
               /*unused_k_stride=*/0, /*extra_bytes=*/0);
  const size_t packed_group_size =
      divide_round_up(output_channels, nr) * packed_stride;
  const size_t rhs_stride_row = (k_stride + 1) / 2;
  const size_t rhs_group_stride = output_channels * rhs_stride_row;
  const int32_t k_sum_scale =
      -static_cast<int32_t>(xnn_params->input_zero_point);
  const float scale_multiplier = 1.0f;
  const uint8_t* rhs = static_cast<const uint8_t*>(weights);

  for (size_t group = 0; group < groups; ++group) {
    const uint8_t* group_rhs = rhs + group * rhs_group_stride;
    const int32_t* group_bias =
        reinterpret_cast<const int32_t*>(
            static_cast<const uint8_t*>(accumulator_init) +
            group * output_channels * sizeof(int32_t));
    const float* group_scale =
        reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(extra_data0) +
            group * output_channels * extra_data0_element_size);
    uint8_t* group_packed =
        static_cast<uint8_t*>(packed_weights_ptr) + group * packed_group_size;

    xnn_pack_rhs_nxk_qsi4cxp8vsx4sf32bi32_qsx4cx_f32_i32(
        output_channels, input_channels, nr, rhs_stride_row, packed_stride,
        group_rhs, group_bias, group_scale, group_packed, k_sum_scale,
        scale_multiplier, xnn_params->kernel_zero_point);
  }
}

size_t xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
    const struct xnn_gemm_config* gemm_config, size_t k,
    size_t unused_block_size, size_t unused_k_stride, size_t extra_bytes) {
  (void)gemm_config;
  (void)unused_block_size;
  (void)unused_k_stride;
  (void)extra_bytes;
  const size_t k_rounded = round_up_po2(k, 4);
  size_t stride = 0;
  if (k_rounded < k ||
      !xnn_safe_add(k_rounded, sizeof(int32_t) + sizeof(float), &stride)) {
    return SIZE_MAX;
  }
  return stride;
}

void xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  (void)unused_block_size;
  (void)init_extra_data0_fn;
  (void)init_extra_data1_fn;
  (void)extra_data1;
  (void)extra_data1_element_size;
  if (output_channels == 0 || input_channels == 0 || groups == 0) {
    return;
  }

  const uint32_t nr = gemm_config->nr != 0 ? gemm_config->nr : 8;
  const uint32_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const uint32_t sr = UINT32_C(1) << gemm_config->log2_sr;
  assert(kr == 4);
  const struct xnn_qs8_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_packing_params*>(params);
  const int32_t lhs_zero_point = xnn_params->input_zero_point;

  const size_t n = output_channels;
  const size_t k = input_channels;
  const size_t k_rounded = round_up_po2(k, 4);
  const size_t block_stride =
      nr * xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
               gemm_config, k, /*unused_block_size=*/0,
               /*unused_k_stride=*/0, /*extra_bytes=*/0);
  const size_t num_blocks = divide_round_up(n, nr);
  const bool is_kxn = (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0;
  if (!is_kxn && sr == 1 && kr == 4 && (nr % 4) == 0) {
    pack_kai_qs8_qc8w_nxk_sme_neon(
        n, k, groups, nr, k_stride, accumulator_init, weights, extra_data0,
        extra_data0_element_size, packed_weights_ptr, lhs_zero_point);
    return;
  }

  const size_t rhs_row_stride = k_stride != 0 ? k_stride : (is_kxn ? n : k);
  const size_t weights_group_stride = (is_kxn ? k : n) * rhs_row_stride;

  for (size_t group = 0; group < groups; ++group) {
    const int8_t* rhs =
        reinterpret_cast<const int8_t*>(weights) + group * weights_group_stride;
    const int32_t* bias =
        accumulator_init != nullptr
            ? reinterpret_cast<const int32_t*>(accumulator_init) + group * n
            : nullptr;
    const float* scale =
        extra_data0 != nullptr
            ? reinterpret_cast<const float*>(
                  static_cast<const uint8_t*>(extra_data0) +
                  group * n * extra_data0_element_size)
            : nullptr;
    uint8_t* packed = static_cast<uint8_t*>(packed_weights_ptr) +
                      group * num_blocks * block_stride;

    for (size_t block = 0; block < num_blocks; ++block) {
      unaligned_int32_t* dst_biases =
          reinterpret_cast<unaligned_int32_t*>(packed);
      int8_t* dst_weights =
          reinterpret_cast<int8_t*>(packed + nr * sizeof(int32_t));
      uint8_t* dst_scales =
          packed + nr * sizeof(int32_t) + nr * k_rounded * sizeof(int8_t);

      for (size_t nr_idx = 0; nr_idx < nr; ++nr_idx) {
        const size_t n_idx = block * nr + nr_idx;
        if (n_idx < n) {
          int32_t sum = 0;
          for (size_t k_idx = 0; k_idx < k_rounded; ++k_idx) {
            int8_t v = 0;
            if (k_idx < k) {
              v = is_kxn ? rhs[k_idx * rhs_row_stride + n_idx]
                         : rhs[n_idx * rhs_row_stride + k_idx];
            }
            dst_weights[(k_idx / kr) * (nr * kr) + nr_idx * kr + (k_idx % kr)] =
                v;
            sum += static_cast<int32_t>(v);
          }
          const int32_t b_val = bias != nullptr ? bias[n_idx] : 0;
          dst_biases[nr_idx] =
              static_cast<int32_t>(static_cast<uint32_t>(b_val) -
                                   static_cast<uint32_t>(lhs_zero_point) *
                                       static_cast<uint32_t>(sum));
          unaligned_store_f32(dst_scales + nr_idx * sizeof(float),
                              scale != nullptr ? scale[n_idx] : 1.0f);
        } else {
          for (size_t k_idx = 0; k_idx < k_rounded; ++k_idx) {
            dst_weights[(k_idx / kr) * (nr * kr) + nr_idx * kr + (k_idx % kr)] =
                0;
          }
          dst_biases[nr_idx] = 0;
          unaligned_store_f32(dst_scales + nr_idx * sizeof(float), 0.0f);
        }
      }
      packed += block_stride;
    }
  }
}

static inline void xnn_neon_transpose_4x8_u16(uint8x16_t s0, uint8x16_t s1,
                                              uint8x16_t s2, uint8x16_t s3,
                                              uint8_t* dst,
                                              size_t slice_stride) {
  const uint16x8_t u0 = vreinterpretq_u16_u8(s0);
  const uint16x8_t u1 = vreinterpretq_u16_u8(s1);
  const uint16x8_t u2 = vreinterpretq_u16_u8(s2);
  const uint16x8_t u3 = vreinterpretq_u16_u8(s3);
  const uint32x4_t s01_lo = vreinterpretq_u32_u16(vzip1q_u16(u0, u1));
  const uint32x4_t s23_lo = vreinterpretq_u32_u16(vzip1q_u16(u2, u3));
  const uint32x4_t s01_hi = vreinterpretq_u32_u16(vzip2q_u16(u0, u1));
  const uint32x4_t s23_hi = vreinterpretq_u32_u16(vzip2q_u16(u2, u3));
  const uint8x16_t str01 = vreinterpretq_u8_u32(vzip1q_u32(s01_lo, s23_lo));
  const uint8x16_t str23 = vreinterpretq_u8_u32(vzip2q_u32(s01_lo, s23_lo));
  const uint8x16_t str45 = vreinterpretq_u8_u32(vzip1q_u32(s01_hi, s23_hi));
  const uint8x16_t str67 = vreinterpretq_u8_u32(vzip2q_u32(s01_hi, s23_hi));
  vst1_u8(dst, vget_low_u8(str01));
  vst1_u8(dst + slice_stride, vget_high_u8(str01));
  vst1_u8(dst + slice_stride * 2, vget_low_u8(str23));
  vst1_u8(dst + slice_stride * 3, vget_high_u8(str23));
  vst1_u8(dst + slice_stride * 4, vget_low_u8(str45));
  vst1_u8(dst + slice_stride * 5, vget_high_u8(str45));
  vst1_u8(dst + slice_stride * 6, vget_low_u8(str67));
  vst1_u8(dst + slice_stride * 7, vget_high_u8(str67));
}

static inline int8_t xnn_ext_sign_i8_i4(int8_t val) {
  return static_cast<int8_t>((val ^ 0x8) - 8);
}

size_t xnn_packed_stride_kai_qs4_weights_and_biases_sme(
    const struct xnn_gemm_config* gemm_config, size_t k, size_t unused_k_stride,
    size_t unused_block_size, size_t extra_bytes) {
  (void)gemm_config;
  (void)unused_k_stride;
  (void)unused_block_size;
  (void)extra_bytes;
  const size_t k_internal = round_up_po2(k, 32);
  size_t stride = 0;
  if (k_internal < k ||
      !xnn_safe_add(k_internal / 2, sizeof(int32_t) + 2 * sizeof(float),
                    &stride)) {
    return SIZE_MAX;
  }
  return stride;
}

void xnn_pack_kai_qs4_weights_and_biases_sme(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t unused_block_size, size_t unused_k_stride,
    const void* accumulator_init, const void* weights,
    xnn_init_scale_params_fn init_extra_data0_fn, const void* extra_data0,
    size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  (void)unused_block_size;
  (void)unused_k_stride;
  (void)accumulator_init;
  (void)init_extra_data0_fn;
  (void)extra_data0_element_size;
  (void)init_extra_data1_fn;
  (void)extra_data1_element_size;
  if (gemm_config == nullptr || params == nullptr) {
    xnn_log_error("QS4 SME RHS packing received null config or params");
    return;
  }
  const size_t nr = gemm_config->nr;
  const size_t kr = UINT32_C(1) << gemm_config->log2_kr;
  const size_t block_length_in_bytes = kr / 2;
  const size_t n = output_channels;
  const size_t k = input_channels;
  if (n == 0 || k == 0 || groups == 0 || nr == 0 ||
      block_length_in_bytes == 0) {
    return;
  }
  const struct xnn_qs8_qc4w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc4w_packing_params*>(params);
  const int32_t lhs_zero_point = xnn_params->input_zero_point;
  const uint8_t rhs_zero_point = xnn_params->kernel_zero_point;
  if (rhs_zero_point != 0 && rhs_zero_point != 8) {
    xnn_log_error(
        "QS4 SME RHS packing requires a kernel zero point of "
        "0 (signed weights) or 8 (unsigned weights)");
    return;
  }

  const bool is_kxn = (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0;
  const size_t k_internal = round_up_po2(k, 32);
  size_t stride_per_channel = 0;
  size_t rhs_packed_stride = 0;
  size_t dst_num_bytes_per_row = 0;
  if (k_internal < k ||
      !xnn_safe_add(k_internal / 2, sizeof(int32_t) + 2 * sizeof(float),
                    &stride_per_channel) ||
      !xnn_safe_mul(nr, stride_per_channel, &rhs_packed_stride) ||
      !xnn_safe_mul(nr, k_internal / 2, &dst_num_bytes_per_row)) {
    xnn_log_error("QS4 SME RHS packing stride overflow");
    return;
  }
  const size_t dst_num_rows = divide_round_up(n, nr);
  const size_t rhs_stride =
      is_kxn ? divide_round_up(n, 2) : divide_round_up(k, 2);
  const size_t rhs_group_stride = is_kxn ? (k * rhs_stride) : (n * rhs_stride);

  const uint8_t* rhs_group = reinterpret_cast<const uint8_t*>(weights);
  const float* bias_group = reinterpret_cast<const float*>(extra_data0);
  const float* scale_group = reinterpret_cast<const float*>(extra_data1);
  uint8_t* packed_group = reinterpret_cast<uint8_t*>(packed_weights_ptr);

  for (size_t group = 0; group < groups; ++group) {
    for (size_t dst_row_idx = 0; dst_row_idx < dst_num_rows; ++dst_row_idx) {
      const size_t n_base = dst_row_idx * nr;
      uint8_t* dst_row = packed_group + dst_row_idx * rhs_packed_stride;
      unaligned_int32_t* sums =
          reinterpret_cast<unaligned_int32_t*>(dst_row + nr * (k_internal / 2));
      memset(sums, 0, nr * sizeof(int32_t));

      if (!is_kxn && block_length_in_bytes == 2) {
        const size_t block_width = std::min(n - n_base, nr);
        const size_t slice_stride = nr * 2;
        const size_t k_simd = k & ~size_t(31);
        const uint8x16_t v_sign = vdupq_n_u8(0x88);
        const uint8x16_t v_mask = vdupq_n_u8(0x0F);

        for (size_t k_base = 0; k_base < k_simd; k_base += 32) {
          uint8_t* group_out = dst_row + (k_base / 2) * nr;
          size_t col = 0;
          for (; col + 4 <= block_width; col += 4) {
            uint8x16_t src[4];
            for (size_t r = 0; r < 4; ++r) {
              const uint8x16_t input =
                  vld1q_u8(rhs_group + (n_base + col + r) * rhs_stride +
                           k_base / 2);
              const uint8x16_t signed_u =
                  rhs_zero_point == 0 ? veorq_u8(input, v_sign) : input;
              const int32_t ksum =
                  static_cast<int32_t>(vaddlvq_u8(vaddq_u8(
                      vandq_u8(signed_u, v_mask), vshrq_n_u8(signed_u, 4)))) -
                  32 * 8;
              sums[col + r] =
                  static_cast<int32_t>(sums[col + r]) + ksum * lhs_zero_point;
              src[r] = rhs_zero_point == 0 ? input : veorq_u8(input, v_sign);
            }
            xnn_neon_transpose_4x8_u16(src[0], src[1], src[2], src[3],
                                       group_out + col * 2, slice_stride);
          }
          for (; col < block_width; ++col) {
            const uint8x16_t input = vld1q_u8(
                rhs_group + (n_base + col) * rhs_stride + k_base / 2);
            const uint8x16_t signed_u =
                rhs_zero_point == 0 ? veorq_u8(input, v_sign) : input;
            const int32_t ksum =
                static_cast<int32_t>(vaddlvq_u8(vaddq_u8(
                    vandq_u8(signed_u, v_mask), vshrq_n_u8(signed_u, 4)))) -
                32 * 8;
            sums[col] = static_cast<int32_t>(sums[col]) + ksum * lhs_zero_point;
            const uint8x16_t out_v =
                rhs_zero_point == 0 ? input : veorq_u8(input, v_sign);
            uint16_t tmp[8];
            vst1q_u16(tmp, vreinterpretq_u16_u8(out_v));
            uint8_t* dst = group_out + col * 2;
            for (size_t s = 0; s < 8; ++s) {
              memcpy(dst + s * slice_stride, &tmp[s], sizeof(uint16_t));
            }
          }
          for (; col < nr; ++col) {
            uint8_t* dst = group_out + col * 2;
            for (size_t s = 0; s < 8; ++s) {
              dst[s * slice_stride] = 0;
              dst[s * slice_stride + 1] = 0;
            }
          }
        }
        if (k_simd < k_internal) {
          uint8_t* group_out = dst_row + (k_simd / 2) * nr;
          for (size_t col = 0; col < nr; ++col) {
            const size_t n0_idx = n_base + col;
            uint8_t* dst = group_out + col * 2;
            if (n0_idx >= n) {
              for (size_t s = 0; s < 8; ++s) {
                dst[s * slice_stride] = 0;
                dst[s * slice_stride + 1] = 0;
              }
              continue;
            }
            int32_t psum = 0;
            for (size_t s = 0; s < 8; ++s) {
              for (size_t p = 0; p < 2; ++p) {
                const size_t k0_idx = k_simd + s * 4 + p * 2;
                uint8_t byte0 =
                    rhs_zero_point | static_cast<uint8_t>(rhs_zero_point << 4);
                if (k0_idx < k) {
                  byte0 = rhs_group[n0_idx * rhs_stride + k0_idx / 2];
                  if (k0_idx + 1 >= k) {
                    byte0 = (byte0 & 0x0F) |
                            static_cast<uint8_t>(rhs_zero_point << 4);
                  }
                }
                const uint8_t lo = byte0 & 0x0F;
                const uint8_t hi = (byte0 >> 4) & 0x0F;
                if (rhs_zero_point == 8) {
                  dst[s * slice_stride + p] = byte0 ^ 0x88;
                  psum += static_cast<int32_t>(lo) + static_cast<int32_t>(hi) -
                          16;
                } else {
                  dst[s * slice_stride + p] = byte0;
                  psum += static_cast<int32_t>(
                              xnn_ext_sign_i8_i4(static_cast<int8_t>(lo))) +
                          static_cast<int32_t>(
                              xnn_ext_sign_i8_i4(static_cast<int8_t>(hi)));
                }
              }
            }
            sums[col] = static_cast<int32_t>(sums[col]) + psum * lhs_zero_point;
          }
        }
        dst_row += dst_num_bytes_per_row;
      } else {
        for (size_t dst_byte_idx = 0; dst_byte_idx < dst_num_bytes_per_row;
             dst_byte_idx += block_length_in_bytes) {
          const size_t block_idx = dst_byte_idx / block_length_in_bytes;
          const size_t nr_idx = block_idx % nr;
          const size_t super_block_idx = block_idx / nr;
          const size_t n0_idx = n_base + nr_idx;
          if (n0_idx >= n) {
            memset(dst_row, 0, block_length_in_bytes);
            dst_row += block_length_in_bytes;
            continue;
          }
          size_t k0_idx = super_block_idx * kr;
          int32_t partial_sum = 0;
          for (size_t i = 0; i < block_length_in_bytes; ++i) {
            uint8_t src_x0_lo = rhs_zero_point;
            uint8_t src_x0_hi = rhs_zero_point;
            if (k0_idx < k) {
              if (is_kxn) {
                src_x0_lo = (rhs_group[k0_idx * rhs_stride + n0_idx / 2] >>
                             ((n0_idx & 1) * 4)) &
                            0x0F;
              } else {
                src_x0_lo =
                    rhs_group[n0_idx * rhs_stride + k0_idx / 2] & 0x0F;
              }
            }
            if (k0_idx + 1 < k) {
              if (is_kxn) {
                src_x0_hi =
                    (rhs_group[(k0_idx + 1) * rhs_stride + n0_idx / 2] >>
                     ((n0_idx & 1) * 4)) &
                    0x0F;
              } else {
                src_x0_hi =
                    (rhs_group[n0_idx * rhs_stride + k0_idx / 2] >> 4) & 0x0F;
              }
            }
            k0_idx += 2;
            const uint8_t dst_qs0 =
                src_x0_lo | static_cast<uint8_t>(src_x0_hi << 4);
            if (rhs_zero_point == 8) {
              dst_row[i] = dst_qs0 ^ 0x88;
              partial_sum += static_cast<int32_t>(src_x0_lo) +
                             static_cast<int32_t>(src_x0_hi) - 16;
            } else {
              dst_row[i] = dst_qs0;
              partial_sum +=
                  static_cast<int32_t>(
                      xnn_ext_sign_i8_i4(static_cast<int8_t>(src_x0_lo))) +
                  static_cast<int32_t>(
                      xnn_ext_sign_i8_i4(static_cast<int8_t>(src_x0_hi)));
            }
          }
          sums[nr_idx] =
              static_cast<int32_t>(sums[nr_idx]) + partial_sum * lhs_zero_point;
          dst_row += block_length_in_bytes;
        }
      }

      dst_row += nr * sizeof(int32_t);
      for (size_t i = 0; i < nr; ++i) {
        const size_t src_row_idx = n_base + i;
        unaligned_store_f32(dst_row + i * sizeof(float),
                            (src_row_idx < n)
                                ? (scale_group ? scale_group[src_row_idx] : 1.0f)
                                : 0.0f);
      }
      dst_row += nr * sizeof(float);

      if (bias_group == nullptr) {
        memset(dst_row, 0, nr * sizeof(float));
      } else {
        for (size_t i = 0; i < nr; ++i) {
          const size_t src_row_idx = n_base + i;
          unaligned_store_f32(dst_row + i * sizeof(float),
                              (src_row_idx < n) ? bias_group[src_row_idx]
                                                : 0.0f);
        }
      }
    }
    rhs_group += rhs_group_stride;
    if (bias_group != nullptr) {
      bias_group += n;
    }
    if (scale_group != nullptr) {
      scale_group += n;
    }
    packed_group += dst_num_rows * rhs_packed_stride;
  }
}
#endif  // XNN_ARCH_ARM64 && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2) &&
        // XNN_ENABLE_ARM_SME_ACLE && !XNN_ENABLE_KLEIDIAI

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE && \
    (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2)
size_t xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
    const struct xnn_gemm_config* gemm_config, size_t k, size_t block_size,
    size_t unused_k_stride, size_t extra_bytes) {
  (void)unused_k_stride;
  (void)extra_bytes;
  if (gemm_config == nullptr || gemm_config->log2_kr != 3 ||
      gemm_config->log2_sr != 1) {
    return SIZE_MAX;
  }
  const size_t nr = gemm_config->nr;
  if (nr == 0 || (nr % 4) != 0 || block_size == 0 || (block_size % 32) != 0 ||
      (k % block_size) != 0) {
    return SIZE_MAX;
  }
  const size_t num_blocks = k / block_size;
  size_t block_bytes = 0;
  size_t all_blocks_bytes = 0;
  size_t stride_per_channel = 0;
  size_t panel_bytes = 0;
  if (!xnn_safe_add(block_size / 2, sizeof(uint16_t), &block_bytes) ||
      !xnn_safe_mul(block_bytes, num_blocks, &all_blocks_bytes) ||
      !xnn_safe_add(all_blocks_bytes, 2 * sizeof(float), &stride_per_channel) ||
      !xnn_safe_mul(stride_per_channel, nr, &panel_bytes)) {
    return SIZE_MAX;
  }
  return stride_per_channel;
}

void xnn_pack_qs8_qb4w_weights_and_biases_sme(
    uint32_t flags, const struct xnn_gemm_config* gemm_config,
    size_t input_channels, size_t output_channels, size_t groups,
    size_t block_size, size_t k_stride, const void* accumulator_init,
    const void* weights, xnn_init_scale_params_fn init_extra_data0_fn,
    const void* extra_data0, size_t extra_data0_element_size,
    xnn_init_scale_params_fn init_extra_data1_fn, const void* extra_data1,
    size_t extra_data1_element_size, void* packed_weights_ptr,
    const void* params) {
  (void)init_extra_data0_fn;
  (void)extra_data0;
  (void)extra_data0_element_size;
  (void)init_extra_data1_fn;
  (void)extra_data1_element_size;

  const struct xnn_qs8_qc4w_packing_params* xnn_params =
      reinterpret_cast<const struct xnn_qs8_qc4w_packing_params*>(params);
  if (gemm_config == nullptr || xnn_params == nullptr ||
      gemm_config->log2_kr != 3 || gemm_config->log2_sr != 1 ||
      (xnn_params->kernel_zero_point != 0 &&
       xnn_params->kernel_zero_point != 8) ||
      block_size == 0 || (block_size % 32) != 0 ||
      (input_channels % block_size) != 0 || gemm_config->nr == 0 ||
      (gemm_config->nr % 4) != 0) {
    assert(false);
    xnn_log_error("QS8 QB4W SME RHS packing received invalid parameters");
    return;
  }
  if (output_channels == 0 || input_channels == 0 || groups == 0) {
    return;
  }
  const bool transposed = (flags & XNN_FLAG_TRANSPOSE_WEIGHTS) != 0;
  if (weights == nullptr || extra_data1 == nullptr ||
      packed_weights_ptr == nullptr ||
      k_stride < (transposed ? output_channels : input_channels)) {
    assert(false);
    xnn_log_error("QS8 QB4W SME RHS packing received invalid buffer or stride");
    return;
  }

  const size_t nr = gemm_config->nr;
  const uint8_t kernel_zp = xnn_params->kernel_zero_point;
  const float input_zp = static_cast<float>(xnn_params->input_zero_point);
  const size_t num_blocks = input_channels / block_size;
  const size_t rhs_stride_row = divide_round_up(k_stride, 2);
  const size_t num_panels = divide_round_up(output_channels, nr);
  size_t block_weight_bytes = 0;
  size_t block_scale_bytes = 0;
  size_t packed_block_stride = 0;
  size_t packed_blocks_bytes = 0;
  size_t trailer_bytes = 0;
  size_t packed_panel_stride = 0;
  size_t padded_output_channels = 0;
  size_t packed_group_stride = 0;
  size_t total_packed_bytes = 0;
  size_t rhs_group_stride = 0;
  size_t total_rhs_bytes = 0;
  size_t scales_per_group = 0;
  size_t scales_group_bytes = 0;
  size_t total_scales_bytes = 0;
  size_t bias_group_bytes = 0;
  size_t total_bias_bytes = 0;
  size_t packet_row_stride = 0;
  if (!xnn_safe_mul(nr, block_size / 2, &block_weight_bytes) ||
      !xnn_safe_mul(nr, sizeof(uint16_t), &block_scale_bytes) ||
      !xnn_safe_add(block_weight_bytes, block_scale_bytes,
                    &packed_block_stride) ||
      !xnn_safe_mul(num_blocks, packed_block_stride, &packed_blocks_bytes) ||
      !xnn_safe_mul(nr, 2 * sizeof(float), &trailer_bytes) ||
      !xnn_safe_add(packed_blocks_bytes, trailer_bytes, &packed_panel_stride) ||
      !xnn_safe_mul(num_panels, nr, &padded_output_channels) ||
      !xnn_safe_mul(num_panels, packed_panel_stride, &packed_group_stride) ||
      !xnn_safe_mul(groups, packed_group_stride, &total_packed_bytes) ||
      !xnn_safe_mul(transposed ? input_channels : output_channels,
                    rhs_stride_row, &rhs_group_stride) ||
      !xnn_safe_mul(groups, rhs_group_stride, &total_rhs_bytes) ||
      !xnn_safe_mul(output_channels, num_blocks, &scales_per_group) ||
      !xnn_safe_mul(scales_per_group, sizeof(uint16_t), &scales_group_bytes) ||
      !xnn_safe_mul(groups, scales_group_bytes, &total_scales_bytes) ||
      (accumulator_init != nullptr &&
       (!xnn_safe_mul(output_channels, sizeof(float), &bias_group_bytes) ||
        !xnn_safe_mul(groups, bias_group_bytes, &total_bias_bytes))) ||
      !xnn_safe_mul(nr, 4, &packet_row_stride)) {
    assert(false);
    xnn_log_error("QS8 QB4W SME RHS packing buffer size overflow");
    return;
  }

  const uint8x16_t vsign_flip = vdupq_n_u8(0x88);
  const uint8x16_t vlow_mask = vdupq_n_u8(0x0F);

  for (size_t group = 0; group < groups; ++group) {
    const uint8_t* group_weights =
        reinterpret_cast<const uint8_t*>(weights) + group * rhs_group_stride;
    const uint8_t* group_scales =
        reinterpret_cast<const uint8_t*>(extra_data1) +
        group * scales_group_bytes;
    const uint8_t* group_bias =
        (accumulator_init != nullptr)
            ? reinterpret_cast<const uint8_t*>(accumulator_init) +
                  group * bias_group_bytes
            : nullptr;
    uint8_t* group_packed = reinterpret_cast<uint8_t*>(packed_weights_ptr) +
                            group * packed_group_stride;

    for (size_t panel = 0; panel < num_panels; ++panel) {
      const size_t n_base = panel * nr;
      const size_t block_width = min(output_channels - n_base, nr);
      uint8_t* out_panel = group_packed + panel * packed_panel_stride;
      uint8_t* row_sums_out = out_panel + packed_blocks_bytes;
      uint8_t* bias_out = row_sums_out + nr * sizeof(float);
      memset(row_sums_out, 0, nr * sizeof(float));

      uint8_t* out_block = out_panel;
      for (size_t b = 0; b < num_blocks; ++b) {
        const size_t k_block_base = b * block_size;
        uint8_t* scale_out = out_block + block_weight_bytes;

        if (!transposed) {
          size_t col = 0;
          for (; col + 4 <= block_width; col += 4) {
            int64_t ksums[4] = {0, 0, 0, 0};
            for (size_t k_in = 0; k_in < block_size; k_in += 32) {
              uint8_t* packet_dst = out_block + (k_in / 2) * nr + col * 4;
              uint32x4_t col_packets[4];
              for (size_t c = 0; c < 4; ++c) {
                const uint8x16_t raw = vld1q_u8(
                    group_weights + (n_base + col + c) * rhs_stride_row +
                    (k_block_base + k_in) / 2);
                const uint8x16_t u4 =
                    (kernel_zp == 0) ? veorq_u8(raw, vsign_flip) : raw;
                ksums[c] += static_cast<int32_t>(vaddlvq_u8(vaddq_u8(
                                vandq_u8(u4, vlow_mask), vshrq_n_u8(u4, 4)))) -
                            32 * 8;
                const uint8x16_t s4 =
                    (kernel_zp == 0) ? raw : veorq_u8(raw, vsign_flip);
                const uint16x8_t w16 = vreinterpretq_u16_u8(s4);
                const uint8x8_t lo_half =
                    vget_low_u8(vreinterpretq_u8_u16(vuzp1q_u16(w16, w16)));
                const uint8x8_t hi_half =
                    vget_low_u8(vreinterpretq_u8_u16(vuzp2q_u16(w16, w16)));
                const uint8x8_t even_k = vorr_u8(
                    vand_u8(lo_half, vdup_n_u8(0x0F)), vshl_n_u8(hi_half, 4));
                const uint8x8_t odd_k = vorr_u8(
                    vshr_n_u8(lo_half, 4), vand_u8(hi_half, vdup_n_u8(0xF0)));
                col_packets[c] = vreinterpretq_u32_u8(vcombine_u8(
                    vzip1_u8(even_k, odd_k), vzip2_u8(even_k, odd_k)));
              }
              const uint32x4_t z01_lo =
                  vzip1q_u32(col_packets[0], col_packets[1]);
              const uint32x4_t z23_lo =
                  vzip1q_u32(col_packets[2], col_packets[3]);
              const uint32x4_t z01_hi =
                  vzip2q_u32(col_packets[0], col_packets[1]);
              const uint32x4_t z23_hi =
                  vzip2q_u32(col_packets[2], col_packets[3]);
              vst1q_u8(packet_dst + 0 * packet_row_stride,
                       vreinterpretq_u8_u32(vcombine_u32(
                           vget_low_u32(z01_lo), vget_low_u32(z23_lo))));
              vst1q_u8(packet_dst + 1 * packet_row_stride,
                       vreinterpretq_u8_u32(vcombine_u32(
                           vget_high_u32(z01_lo), vget_high_u32(z23_lo))));
              vst1q_u8(packet_dst + 2 * packet_row_stride,
                       vreinterpretq_u8_u32(vcombine_u32(
                           vget_low_u32(z01_hi), vget_low_u32(z23_hi))));
              vst1q_u8(packet_dst + 3 * packet_row_stride,
                       vreinterpretq_u8_u32(vcombine_u32(
                           vget_high_u32(z01_hi), vget_high_u32(z23_hi))));
            }
            for (size_t c = 0; c < 4; ++c) {
              const uint16_t scale_bf16 = unaligned_indexed_load_u16(
                  group_scales, (n_base + col + c) * num_blocks + b);
              unaligned_indexed_store_u16(scale_out, col + c, scale_bf16);
              const float prev_sum =
                  unaligned_indexed_load_f32(row_sums_out, col + c);
              unaligned_indexed_store_f32(
                  row_sums_out, col + c,
                  prev_sum + math_cvt_fp32_bf16(scale_bf16) *
                                 static_cast<float>(ksums[c]));
            }
          }
          for (; col < block_width; ++col) {
            int64_t ksum = 0;
            for (size_t k_in = 0; k_in < block_size; k_in += 32) {
              const uint8x16_t raw =
                  vld1q_u8(group_weights + (n_base + col) * rhs_stride_row +
                           (k_block_base + k_in) / 2);
              const uint8x16_t u4 =
                  (kernel_zp == 0) ? veorq_u8(raw, vsign_flip) : raw;
              ksum += static_cast<int32_t>(vaddlvq_u8(vaddq_u8(
                          vandq_u8(u4, vlow_mask), vshrq_n_u8(u4, 4)))) -
                      32 * 8;
              const uint8x16_t s4 =
                  (kernel_zp == 0) ? raw : veorq_u8(raw, vsign_flip);
              const uint16x8_t w16 = vreinterpretq_u16_u8(s4);
              const uint8x8_t lo_half =
                  vget_low_u8(vreinterpretq_u8_u16(vuzp1q_u16(w16, w16)));
              const uint8x8_t hi_half =
                  vget_low_u8(vreinterpretq_u8_u16(vuzp2q_u16(w16, w16)));
              const uint8x8_t even_k = vorr_u8(
                  vand_u8(lo_half, vdup_n_u8(0x0F)), vshl_n_u8(hi_half, 4));
              const uint8x8_t odd_k = vorr_u8(
                  vshr_n_u8(lo_half, 4), vand_u8(hi_half, vdup_n_u8(0xF0)));
              const uint32x4_t packets = vreinterpretq_u32_u8(vcombine_u8(
                  vzip1_u8(even_k, odd_k), vzip2_u8(even_k, odd_k)));
              uint32_t words[4];
              vst1q_u32(words, packets);
              uint8_t* packet_dst = out_block + (k_in / 2) * nr + col * 4;
              for (size_t p = 0; p < 4; ++p) {
                memcpy(packet_dst + p * packet_row_stride, &words[p],
                       sizeof(uint32_t));
              }
            }
            const uint16_t scale_bf16 = unaligned_indexed_load_u16(
                group_scales, (n_base + col) * num_blocks + b);
            unaligned_indexed_store_u16(scale_out, col, scale_bf16);
            const float prev_sum =
                unaligned_indexed_load_f32(row_sums_out, col);
            unaligned_indexed_store_f32(
                row_sums_out, col,
                prev_sum +
                    math_cvt_fp32_bf16(scale_bf16) * static_cast<float>(ksum));
          }
          for (; col < nr; ++col) {
            for (size_t k_in = 0; k_in < block_size; k_in += 8) {
              memset(out_block + (k_in / 2) * nr + col * 4, 0, 4);
            }
            unaligned_indexed_store_u16(scale_out, col, 0);
          }
        } else {
          for (size_t col = 0; col < block_width; ++col) {
            const size_t n_idx = n_base + col;
            const size_t col_byte = n_idx >> 1;
            const uint32_t col_shift = static_cast<uint32_t>((n_idx & 1) * 4);
            int64_t ksum = 0;
            for (size_t k_in = 0; k_in < block_size; k_in += 8) {
              uint8_t vals[8];
              for (size_t j = 0; j < 8; ++j) {
                uint8_t q =
                    (group_weights[(k_block_base + k_in + j) * rhs_stride_row +
                                   col_byte] >>
                     col_shift) &
                    0x0F;
                if (kernel_zp == 8) {
                  ksum += static_cast<int32_t>(q) - 8;
                  q ^= 0x08;
                } else {
                  ksum += static_cast<int32_t>(
                      sign_extend_int4(static_cast<int8_t>(q)));
                }
                vals[j] = q;
              }
              uint8_t* packet_dst = out_block + (k_in / 2) * nr + col * 4;
              for (size_t s = 0; s < 4; ++s) {
                packet_dst[s] =
                    vals[s] | static_cast<uint8_t>(vals[s + 4] << 4);
              }
            }
            const uint16_t scale_bf16 = unaligned_indexed_load_u16(
                group_scales, n_idx * num_blocks + b);
            unaligned_indexed_store_u16(scale_out, col, scale_bf16);
            const float prev_sum =
                unaligned_indexed_load_f32(row_sums_out, col);
            unaligned_indexed_store_f32(
                row_sums_out, col,
                prev_sum +
                    math_cvt_fp32_bf16(scale_bf16) * static_cast<float>(ksum));
          }
          for (size_t col = block_width; col < nr; ++col) {
            for (size_t k_in = 0; k_in < block_size; k_in += 8) {
              memset(out_block + (k_in / 2) * nr + col * 4, 0, 4);
            }
            unaligned_indexed_store_u16(scale_out, col, 0);
          }
        }
        out_block += packed_block_stride;
      }

      for (size_t col = 0; col < block_width; ++col) {
        const float sum_val = unaligned_indexed_load_f32(row_sums_out, col);
        unaligned_indexed_store_f32(row_sums_out, col, sum_val * input_zp);
        const float b_val =
            (group_bias != nullptr)
                ? unaligned_indexed_load_f32(group_bias, n_base + col)
                : 0.0f;
        unaligned_indexed_store_f32(bias_out, col, b_val);
      }
      for (size_t col = block_width; col < nr; ++col) {
        unaligned_indexed_store_f32(row_sums_out, col, 0.0f);
        unaligned_indexed_store_f32(bias_out, col, 0.0f);
      }
    }
  }
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE &&
        // (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2)

}  // extern "C"
