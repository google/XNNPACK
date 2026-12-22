// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-igemm/c2-hmx.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <assert.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <pthread.h>
#include <qurt.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/igemm.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/unaligned.h"

#if __HEXAGON_ARCH__ >= 73

// HMX activation/weight operand sizes are limited to 64 KB (16-bit byte count),
// i.e. 32 rows x 1024 FP16 elements per issue on Hexagon V81+; earlier
// generations (V73-V79) use 512. Larger flattened K is split into chunks.
#define XNN_F16_HMX_MAX_K_CHUNK 1024
#define XNN_F16_HMX_AUTONOMOUS_PREEMPT_MASK (2U | 4U | 8U)

static const uint8_t k_vrdelta_controls_out[128] XNN_ALIGN(128) = {
    0x00, 0x00, 0x40, 0x40, 0x42, 0x42, 0x02, 0x02, 0x44, 0x44, 0x04, 0x04,
    0x06, 0x06, 0x46, 0x46, 0x48, 0x48, 0x08, 0x08, 0x0a, 0x0a, 0x4a, 0x4a,
    0x0c, 0x0c, 0x4c, 0x4c, 0x4e, 0x4e, 0x0e, 0x0e, 0x50, 0x50, 0x10, 0x10,
    0x12, 0x12, 0x52, 0x52, 0x14, 0x14, 0x54, 0x54, 0x56, 0x56, 0x16, 0x16,
    0x18, 0x18, 0x58, 0x58, 0x5a, 0x5a, 0x1a, 0x1a, 0x5c, 0x5c, 0x1c, 0x1c,
    0x1e, 0x1e, 0x5e, 0x5e, 0x20, 0x20, 0x60, 0x60, 0x62, 0x62, 0x22, 0x22,
    0x64, 0x64, 0x24, 0x24, 0x26, 0x26, 0x66, 0x66, 0x68, 0x68, 0x28, 0x28,
    0x2a, 0x2a, 0x6a, 0x6a, 0x2c, 0x2c, 0x6c, 0x6c, 0x6e, 0x6e, 0x2e, 0x2e,
    0x70, 0x70, 0x30, 0x30, 0x32, 0x32, 0x72, 0x72, 0x34, 0x34, 0x74, 0x74,
    0x76, 0x76, 0x36, 0x36, 0x38, 0x38, 0x78, 0x78, 0x7a, 0x7a, 0x3a, 0x3a,
    0x7c, 0x7c, 0x3c, 0x3c, 0x3e, 0x3e, 0x7e, 0x7e,
};

static const uint8_t k_vdelta_controls_out[128] XNN_ALIGN(128) = {
    0x00, 0x00, 0x3c, 0x3c, 0x38, 0x38, 0x04, 0x04, 0x30, 0x30, 0x0c, 0x0c,
    0x08, 0x08, 0x34, 0x34, 0x20, 0x20, 0x1c, 0x1c, 0x18, 0x18, 0x24, 0x24,
    0x10, 0x10, 0x2c, 0x2c, 0x28, 0x28, 0x14, 0x14, 0x00, 0x00, 0x3c, 0x3c,
    0x38, 0x38, 0x04, 0x04, 0x30, 0x30, 0x0c, 0x0c, 0x08, 0x08, 0x34, 0x34,
    0x20, 0x20, 0x1c, 0x1c, 0x18, 0x18, 0x24, 0x24, 0x10, 0x10, 0x2c, 0x2c,
    0x28, 0x28, 0x14, 0x14, 0x3e, 0x3e, 0x02, 0x02, 0x06, 0x06, 0x3a, 0x3a,
    0x0e, 0x0e, 0x32, 0x32, 0x36, 0x36, 0x0a, 0x0a, 0x1e, 0x1e, 0x22, 0x22,
    0x26, 0x26, 0x1a, 0x1a, 0x2e, 0x2e, 0x12, 0x12, 0x16, 0x16, 0x2a, 0x2a,
    0x3e, 0x3e, 0x02, 0x02, 0x06, 0x06, 0x3a, 0x3a, 0x0e, 0x0e, 0x32, 0x32,
    0x36, 0x36, 0x0a, 0x0a, 0x1e, 0x1e, 0x22, 0x22, 0x26, 0x26, 0x1a, 0x1a,
    0x2e, 0x2e, 0x12, 0x12, 0x16, 0x16, 0x2a, 0x2a,
};

#ifdef HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION
typedef compute_res_hmx_mutex_t xnn_f16_hmx_crm_mutex_t;
#else
typedef enum {
  HAP_COMPUTE_RES_PREEMPTION_CAPABILITY = 1,
} xnn_f16_compute_res_capability_id_t;
typedef struct {
  void* mutex;
  void (*lock)(void* mutex);
  void (*unlock)(void* mutex);
} xnn_f16_hmx_crm_mutex_t;
int __attribute__((weak)) crm_query_capability(
    xnn_f16_compute_res_capability_id_t capability_id, unsigned int* data);
int __attribute__((weak)) crm_hmx_lock3(unsigned int context_id,
                                        compute_res_hmx_type_t type,
                                        xnn_f16_hmx_crm_mutex_t* mutex,
                                        unsigned int timeout_us);
int __attribute__((weak)) crm_hmx_unlock3(unsigned int context_id,
                                          compute_res_hmx_type_t type,
                                          xnn_f16_hmx_crm_mutex_t* mutex);
#endif

enum xnn_f16_hmx_lock_mode {
  XNN_F16_HMX_LOCK_NONE = 0,
  XNN_F16_HMX_LOCK_SHARED_V3 = 1,
  XNN_F16_HMX_LOCK_SHARED_V2 = 2,
  XNN_F16_HMX_LOCK_SINGLE_THREAD = 3,
};

// Shared between f16-gemm and f16-igemm via a distinct weak symbol so its
// layout does not collide with qs8/qd8's `xnn_hmx_ctx`. Keep identical to
// `src/f16-gemm/c2-hmx.c.in`.
struct xnn_f16_hmx_vtcm_context {
  pthread_mutex_t mutex;
  bool initialized;
  bool init_failed;
  enum xnn_f16_hmx_lock_mode lock_mode;
  uint32_t context_id;
  int power_ctx;
  uint8_t* vtcm_base;
  uint8_t* vtcm_bias_shift_scale;
  uint8_t* vtcm_out;
  uint8_t* vtcm_act;
  uint8_t* vtcm_wgt;
  uint8_t* vtcm_wgt_pong;
  size_t max_k_chunk;
  qurt_thread_t locked_tids[64];
  xnn_f16_hmx_crm_mutex_t locked_crm_mutex[64];
  size_t num_locked_tids;
};

__attribute__((weak)) struct xnn_f16_hmx_vtcm_context xnn_f16_hmx_ctx = {
    .mutex = PTHREAD_MUTEX_INITIALIZER,
};

// Must be called with `xnn_f16_hmx_ctx.mutex` held.
static bool xnn_f16_hmx_lock_thread(xnn_f16_hmx_crm_mutex_t* out_crm_mutex) {
  const qurt_thread_t tid = qurt_thread_get_id();
  for (size_t i = 0; i < xnn_f16_hmx_ctx.num_locked_tids; ++i) {
    if (xnn_f16_hmx_ctx.locked_tids[i] == tid) {
      *out_crm_mutex = xnn_f16_hmx_ctx.locked_crm_mutex[i];
      return true;
    }
  }
  xnn_f16_hmx_crm_mutex_t crm_mutex = {0};
  switch (xnn_f16_hmx_ctx.lock_mode) {
    case XNN_F16_HMX_LOCK_SHARED_V3:
      if (crm_hmx_lock3 == NULL ||
          crm_hmx_lock3(xnn_f16_hmx_ctx.context_id, HAP_COMPUTE_RES_HMX_SHARED,
                        &crm_mutex, 100000) != 0) {
        return false;
      }
      break;
    case XNN_F16_HMX_LOCK_SHARED_V2:
      if (HAP_compute_res_hmx_lock2(xnn_f16_hmx_ctx.context_id,
                                    HAP_COMPUTE_RES_HMX_SHARED) != 0) {
        return false;
      }
      break;
    default:
      return false;
  }
  if (xnn_f16_hmx_ctx.num_locked_tids < 64) {
    const size_t idx = xnn_f16_hmx_ctx.num_locked_tids++;
    xnn_f16_hmx_ctx.locked_tids[idx] = tid;
    xnn_f16_hmx_ctx.locked_crm_mutex[idx] = crm_mutex;
  }
  *out_crm_mutex = crm_mutex;
  return true;
}

static XNN_INLINE void l2fetch_2d(
    const void* p,
    uint32_t stride,
    uint32_t width,
    uint32_t height) {
  const uint64_t control = ((uint64_t) stride << 32) |
                           ((uint64_t) width << 16) |
                           (uint64_t) height;
  __asm__ __volatile__("l2fetch(%0,%1)" : : "r"(p), "r"(control));
}

static XNN_INLINE void hmx_issue_mpy_hf_32x32(
    const void* vtcm_act,
    uint32_t act_ctrl,
    const void* vtcm_wgt,
    uint32_t wgt_ctrl,
    const void* vtcm_bias_shift_scale) {
  register const void* r0 __asm__("r0") = vtcm_act;
  register uint32_t r1 __asm__("r1") = act_ctrl;
  register const void* r2 __asm__("r2") = vtcm_wgt;
  register uint32_t r3 __asm__("r3") = wgt_ctrl;
  register const void* r7 __asm__("r7") = vtcm_bias_shift_scale;
  __asm__ volatile(
      "{\n\t"
      "  activation.hf = mxmem(%0, %1):deep\n\t"
      "  weight.hf = mxmem(%2, %3)\n\t"
      "}\n\t"
      "bias = mxmem2(%4)\n\t"
      :
      : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r7)
      : "memory");
}

static XNN_INLINE void hmx_store_cvt_hf_32x32(
    void* vtcm_out,
    uint32_t out_ctrl) {
  register void* r4 __asm__("r4") = vtcm_out;
  register uint32_t r5 __asm__("r5") = out_ctrl;
  register uint32_t r6 __asm__("r6") = 2;
  __asm__ volatile(
      "cvt.hf = acc(%2)\n\t"
      "mxmem(%0, %1) = cvt\n\t"
      :
      : "r"(r4), "r"(r5), "r"(r6)
      : "memory");
}

// Gather `[k_offset .. k_offset + chunk_k)` from the flattened
// `num_taps * tap_k_aligned` K stream (`tap_k_aligned = round_up_po2(kc_elems, 2)`)
// into VTCM FP16 interleaved row-pair layout matching `xnn_pack_f16_conv_goki_w`.
static XNN_INLINE void transfer_lhs_igemm_to_vtcm(
    size_t mr,
    size_t num_taps,
    size_t kc_elems,
    size_t tap_k_aligned,
    size_t k_offset,
    size_t chunk_k,
    size_t chunk_padded,
    const xnn_float16** a,
    size_t a_offset,
    const xnn_float16* zero,
    uint8_t* vtcm_act) XNN_OOB_READS {
  HVX_Vector* vtcm_act_vec = (HVX_Vector*) vtcm_act;
  const size_t num_k32 = chunk_padded >> 5;
  const HVX_Vector vzero = Q6_V_vzero();

  if (num_taps == 1) {
    const size_t valid_k = min(chunk_k, kc_elems - k_offset);
    const size_t tail_rem = valid_k & 63;
    const HVX_VectorPred q_rem = Q6_Q_vsetq_R(tail_rem * sizeof(xnn_float16));
    for (size_t i = 0; i < 16; ++i) {
      const size_t r0 = 2 * i;
      if (r0 >= mr) {
        for (size_t c32 = 0; c32 < num_k32; ++c32) {
          vtcm_act_vec[c32 * 16 + i] = vzero;
        }
        continue;
      }
      const xnn_float16* a_even = a[r0];
      if XNN_UNPREDICTABLE(a_even != zero) {
        a_even = (const xnn_float16*) ((uintptr_t) a_even + a_offset);
      }
      a_even += k_offset;
      const xnn_float16* a_odd = NULL;
      if (r0 + 1 < mr) {
        a_odd = a[r0 + 1];
        if XNN_UNPREDICTABLE(a_odd != zero) {
          a_odd = (const xnn_float16*) ((uintptr_t) a_odd + a_offset);
        }
        a_odd += k_offset;
      }
      size_t c = 0;
      size_t k = 0;
      for (; k + 64 <= valid_k; k += 64, ++c) {
        const HVX_Vector v_even = *((const HVX_UVector*) (a_even + k));
        const HVX_Vector v_odd =
            a_odd ? *((const HVX_UVector*) (a_odd + k)) : vzero;
        const HVX_VectorPair pair = Q6_W_vshuff_VVR(v_odd, v_even, -2);
        vtcm_act_vec[(2 * c) * 16 + i] = Q6_V_lo_W(pair);
        vtcm_act_vec[(2 * c + 1) * 16 + i] = Q6_V_hi_W(pair);
      }
      if (tail_rem != 0) {
        const HVX_Vector v_even =
            Q6_V_vand_QV(q_rem, *((const HVX_UVector*) (a_even + k)));
        const HVX_Vector v_odd =
            a_odd ? Q6_V_vand_QV(q_rem, *((const HVX_UVector*) (a_odd + k)))
                  : vzero;
        const HVX_VectorPair pair = Q6_W_vshuff_VVR(v_odd, v_even, -2);
        vtcm_act_vec[(2 * c) * 16 + i] = Q6_V_lo_W(pair);
        if (2 * c + 1 < num_k32) {
          vtcm_act_vec[(2 * c + 1) * 16 + i] = Q6_V_hi_W(pair);
        }
      }
    }
    return;
  }

  if ((kc_elems & 63) == 0) {
    for (size_t i = 0; i < 16; ++i) {
      const size_t r0 = 2 * i;
      if (r0 >= mr) {
        for (size_t c32 = 0; c32 < num_k32; ++c32) {
          vtcm_act_vec[c32 * 16 + i] = vzero;
        }
        continue;
      }
      const bool has_r1 = (r0 + 1 < mr);
      size_t dst_c = 0;
      size_t cur_p = k_offset / kc_elems;
      size_t cur_k = k_offset % kc_elems;
      size_t rem_chunk = chunk_k;
      while (rem_chunk != 0) {
        const size_t span = min(rem_chunk, kc_elems - cur_k);
        const xnn_float16* a_even = a[cur_p * 32 + r0];
        if XNN_UNPREDICTABLE(a_even != zero) {
          a_even = (const xnn_float16*) ((uintptr_t) a_even + a_offset);
        }
        a_even += cur_k;
        const xnn_float16* a_odd = NULL;
        if (has_r1) {
          a_odd = a[cur_p * 32 + r0 + 1];
          if XNN_UNPREDICTABLE(a_odd != zero) {
            a_odd = (const xnn_float16*) ((uintptr_t) a_odd + a_offset);
          }
          a_odd += cur_k;
        }
        for (size_t k = 0; k < span; k += 64, ++dst_c) {
          const HVX_Vector v_even = *((const HVX_UVector*) (a_even + k));
          const HVX_Vector v_odd =
              a_odd ? *((const HVX_UVector*) (a_odd + k)) : vzero;
          const HVX_VectorPair pair = Q6_W_vshuff_VVR(v_odd, v_even, -2);
          vtcm_act_vec[(2 * dst_c) * 16 + i] = Q6_V_lo_W(pair);
          vtcm_act_vec[(2 * dst_c + 1) * 16 + i] = Q6_V_hi_W(pair);
        }
        rem_chunk -= span;
        ++cur_p;
        cur_k = 0;
      }
    }
    return;
  }

  XNN_ALIGN(128) uint16_t row0[XNN_F16_HMX_MAX_K_CHUNK];
  XNN_ALIGN(128) uint16_t row1[XNN_F16_HMX_MAX_K_CHUNK];
  const size_t start_p = k_offset / tap_k_aligned;
  const size_t start_k = k_offset % tap_k_aligned;

  for (size_t i = 0; i < 16; ++i) {
    const size_t r0 = 2 * i;
    if (r0 >= mr) {
      for (size_t c32 = 0; c32 < num_k32; ++c32) {
        vtcm_act_vec[c32 * 16 + i] = vzero;
      }
      continue;
    }
    const bool has_r1 = (r0 + 1 < mr);

    size_t dst_pos = 0;
    size_t cur_p = start_p;
    size_t cur_k = start_k;
    while (dst_pos < chunk_k) {
      const size_t span = min(chunk_k - dst_pos, tap_k_aligned - cur_k);
      const size_t valid_len =
          (cur_k < kc_elems) ? min(span, kc_elems - cur_k) : 0;
      const size_t pad_len = span - valid_len;

      const xnn_float16* a0 = a[cur_p * 32 + r0];
      if XNN_UNPREDICTABLE(a0 != zero) {
        a0 = (const xnn_float16*) ((uintptr_t) a0 + a_offset);
      }
      const uint8_t* s0 = (const uint8_t*) (a0 + cur_k);
      uint8_t* d0 = (uint8_t*) (row0 + dst_pos);
      size_t rem_bytes = valid_len * sizeof(uint16_t);
      for (; rem_bytes >= 128; rem_bytes -= 128) {
        *((HVX_UVector*) d0) = *((const HVX_UVector*) s0);
        s0 += 128;
        d0 += 128;
      }
      if (rem_bytes != 0) {
        Q6_V_vstu_variable(d0, rem_bytes, *((const HVX_UVector*) s0));
      }
      if (pad_len != 0) {
        row0[dst_pos + valid_len] = 0;
      }

      if (has_r1) {
        const xnn_float16* a1 = a[cur_p * 32 + r0 + 1];
        if XNN_UNPREDICTABLE(a1 != zero) {
          a1 = (const xnn_float16*) ((uintptr_t) a1 + a_offset);
        }
        const uint8_t* s1 = (const uint8_t*) (a1 + cur_k);
        uint8_t* d1 = (uint8_t*) (row1 + dst_pos);
        size_t rem1_bytes = valid_len * sizeof(uint16_t);
        for (; rem1_bytes >= 128; rem1_bytes -= 128) {
          *((HVX_UVector*) d1) = *((const HVX_UVector*) s1);
          s1 += 128;
          d1 += 128;
        }
        if (rem1_bytes != 0) {
          Q6_V_vstu_variable(d1, rem1_bytes, *((const HVX_UVector*) s1));
        }
        if (pad_len != 0) {
          row1[dst_pos + valid_len] = 0;
        }
      }

      dst_pos += span;
      ++cur_p;
      cur_k = 0;
    }

    if (chunk_k < chunk_padded) {
      const size_t pad_bytes = (chunk_padded - chunk_k) * sizeof(uint16_t);
      memset(row0 + chunk_k, 0, pad_bytes);
      if (has_r1) {
        memset(row1 + chunk_k, 0, pad_bytes);
      }
    }

    const HVX_Vector* vrow0 = (const HVX_Vector*) row0;
    const HVX_Vector* vrow1 = (const HVX_Vector*) row1;
    for (size_t c32 = 0, c = 0; c32 < num_k32; c32 += 2, ++c) {
      const HVX_Vector v_even = vrow0[c];
      const HVX_Vector v_odd = has_r1 ? vrow1[c] : vzero;
      const HVX_VectorPair pair = Q6_W_vshuff_VVR(v_odd, v_even, -2);
      vtcm_act_vec[c32 * 16 + i] = Q6_V_lo_W(pair);
      if (c32 + 1 < num_k32) {
        vtcm_act_vec[(c32 + 1) * 16 + i] = Q6_V_hi_W(pair);
      }
    }
  }
}

static XNN_INLINE void transfer_rhs_to_vtcm_range(
    size_t kp_start,
    size_t kp_end,
    size_t k_pairs,
    size_t k_padded,
    const xnn_float16* restrict w_ptr,
    uint8_t* restrict vtcm_wgt) {
  const size_t k_pairs_padded = k_padded >> 1;
  const size_t copy_end = min(kp_end, k_pairs);
  if (kp_start < copy_end) {
    const HVX_UVector* restrict w_vec =
        ((const HVX_UVector*) w_ptr) + 2 * kp_start;
    HVX_Vector* restrict vtcm_wgt0 = ((HVX_Vector*) vtcm_wgt) + kp_start;
    HVX_Vector* restrict vtcm_wgt1 =
        ((HVX_Vector*) (vtcm_wgt + k_padded * 64)) + kp_start;
    const size_t count = copy_end - kp_start;
    for (size_t i = 0; i < count; ++i) {
      vtcm_wgt0[i] = *w_vec++;
      vtcm_wgt1[i] = *w_vec++;
    }
  }
  if (kp_end >= k_pairs && k_pairs < k_pairs_padded) {
    HVX_Vector* restrict vtcm_wgt0 = (HVX_Vector*) vtcm_wgt;
    HVX_Vector* restrict vtcm_wgt1 =
        (HVX_Vector*) (vtcm_wgt + k_padded * 64);
    const size_t zero_start = max(kp_start, k_pairs);
    for (size_t kp = zero_start; kp < k_pairs_padded; ++kp) {
      vtcm_wgt0[kp] = Q6_V_vzero();
      vtcm_wgt1[kp] = Q6_V_vzero();
    }
  }
}

static XNN_INLINE HVX_VectorPair deinterleave_out_pair(
    size_t i,
    size_t step_nc,
    const HVX_Vector* vtcm_out0,
    const HVX_Vector* vtcm_out1,
    HVX_Vector v_vrdelta_out,
    HVX_Vector v_vdelta_out) {
  const HVX_Vector v8 = Q6_V_vdelta_VV(
      Q6_V_vrdelta_VV(vtcm_out0[i], v_vrdelta_out), v_vdelta_out);
  const HVX_Vector v9 =
      (step_nc > 32)
          ? Q6_V_vdelta_VV(
                Q6_V_vrdelta_VV(vtcm_out1[i], v_vrdelta_out), v_vdelta_out)
          : Q6_V_vzero();
  return Q6_W_vshuff_VVR(v9, v8, -64);
}

// Hexagon Tools v8.8 lowers `Q6_Vhf_vadd_VhfVhf` to `V6_vadd_hf_hf`, which
// returns wrong results on V81+ hardware; go through `qf16` like v19.0.
static XNN_INLINE HVX_Vector hvx_add_hf(HVX_Vector a, HVX_Vector b) {
  return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, b));
}

static XNN_INLINE void store_out_pair(
    size_t i,
    size_t mr,
    size_t step_nc,
    xnn_float16* c,
    size_t cm_stride,
    HVX_Vector v_even,
    HVX_Vector v_odd,
    HVX_Vector v_bias,
    HVX_Vector v_min,
    HVX_Vector v_max) {
  v_even = hvx_add_hf(v_even, v_bias);
  v_even = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(v_even, v_min), v_max);
  xnn_float16* c_even = (xnn_float16*) ((uintptr_t) c + (2 * i) * cm_stride);
  if (step_nc >= 64) {
    *((HVX_UVector*) c_even) = v_even;
  } else {
    Q6_V_vstu_variable(c_even, step_nc * sizeof(xnn_float16), v_even);
  }
  if (2 * i + 1 < mr) {
    v_odd = hvx_add_hf(v_odd, v_bias);
    v_odd = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(v_odd, v_min), v_max);
    xnn_float16* c_odd =
        (xnn_float16*) ((uintptr_t) c + (2 * i + 1) * cm_stride);
    if (step_nc >= 64) {
      *((HVX_UVector*) c_odd) = v_odd;
    } else {
      Q6_V_vstu_variable(c_odd, step_nc * sizeof(xnn_float16), v_odd);
    }
  }
}

// Must be called with `xnn_f16_hmx_ctx.mutex` held.
static bool xnn_init_f16_hmx_vtcm(void) {
  HAP_power_request_t request = {
      .type = HAP_power_set_apptype,
      .apptype = HAP_POWER_COMPUTE_CLIENT_CLASS,
  };
  HAP_power_set(&xnn_f16_hmx_ctx.power_ctx, &request);

  request = (HAP_power_request_t) {
      .type = HAP_power_set_DCVS_v3,
      .dcvs_v3 = {
          .set_dcvs_enable = 1,
          .dcvs_enable = 1,
          .dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE,
          .set_latency = 1,
          .latency = 100,
          .set_core_params = 1,
          .core_params = {
              .min_corner = HAP_DCVS_VCORNER_MAX,
              .max_corner = HAP_DCVS_VCORNER_MAX,
              .target_corner = HAP_DCVS_VCORNER_MAX,
          },
          .set_bus_params = 1,
          .bus_params = {
              .min_corner = HAP_DCVS_VCORNER_MAX,
              .max_corner = HAP_DCVS_VCORNER_MAX,
              .target_corner = HAP_DCVS_VCORNER_MAX,
          },
          .set_sleep_disable = 1,
          .sleep_disable = HAP_DCVS_LPM_LEVEL1,
      },
  };
  if (HAP_power_set(&xnn_f16_hmx_ctx.power_ctx, &request) != 0) {
    request = (HAP_power_request_t) {
        .type = HAP_power_set_DCVS_v2,
        .dcvs_v2 = {
            .dcvs_enable = 1,
            .dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE,
            .set_latency = 1,
            .latency = 100,
            .set_dcvs_params = 1,
            .dcvs_params = {
                .min_corner = HAP_DCVS_VCORNER_MAX,
                .max_corner = HAP_DCVS_VCORNER_MAX,
                .target_corner = HAP_DCVS_VCORNER_MAX,
            },
        },
    };
    HAP_power_set(&xnn_f16_hmx_ctx.power_ctx, &request);
  }

  request = (HAP_power_request_t) {
      .type = HAP_power_set_HVX,
      .hvx.power_up = 1,
  };
  HAP_power_set(&xnn_f16_hmx_ctx.power_ctx, &request);

  request = (HAP_power_request_t) {
      .type = HAP_power_set_HMX,
      .hmx.power_up = 1,
  };
  if (HAP_power_set(&xnn_f16_hmx_ctx.power_ctx, &request) != 0) {
    HAP_power_destroy(&xnn_f16_hmx_ctx.power_ctx);
    return false;
  }

  // Pad `compute_res_attr_t` (64B in SDK v5, 160B in SDK v6) so binaries built
  // against older headers do not overflow stack on newer DSP firmware.
  const unsigned int required_vtcm_bytes = 384 * 1024;
  union {
    compute_res_attr_t attr;
    unsigned long long pad[24];
  } compute_res;

  unsigned int preempt_caps = 0;
  const bool has_auto_preempt =
      (crm_query_capability != NULL && crm_hmx_lock3 != NULL &&
       crm_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY,
                            &preempt_caps) == 0 &&
       (preempt_caps & XNN_F16_HMX_AUTONOMOUS_PREEMPT_MASK) != 0);

  if (has_auto_preempt) {
    memset(&compute_res, 0, sizeof(compute_res));
    HAP_compute_res_attr_init(&compute_res.attr);
    HAP_compute_res_attr_set_vtcm_param(&compute_res.attr, required_vtcm_bytes,
                                        1);
    xnn_f16_hmx_ctx.context_id =
        HAP_compute_res_acquire(&compute_res.attr, 100000);
    if (xnn_f16_hmx_ctx.context_id != 0) {
      uint8_t* vtcm =
          (uint8_t*) HAP_compute_res_attr_get_vtcm_ptr(&compute_res.attr);
      xnn_f16_hmx_crm_mutex_t crm_mutex = {0};
      if (vtcm != NULL &&
          crm_hmx_lock3(xnn_f16_hmx_ctx.context_id, HAP_COMPUTE_RES_HMX_SHARED,
                        &crm_mutex, 100000) == 0) {
        xnn_f16_hmx_ctx.vtcm_base = vtcm;
        xnn_f16_hmx_ctx.lock_mode = XNN_F16_HMX_LOCK_SHARED_V3;
        xnn_f16_hmx_ctx.locked_crm_mutex[0] = crm_mutex;
      } else {
        HAP_compute_res_release(xnn_f16_hmx_ctx.context_id);
        xnn_f16_hmx_ctx.context_id = 0;
      }
    }
  }

  if (xnn_f16_hmx_ctx.context_id == 0) {
    memset(&compute_res, 0, sizeof(compute_res));
    HAP_compute_res_attr_init(&compute_res.attr);
    HAP_compute_res_attr_set_vtcm_param(&compute_res.attr, required_vtcm_bytes,
                                        1);
    HAP_compute_res_attr_set_hmx_param(&compute_res.attr, 1);
    xnn_f16_hmx_ctx.context_id =
        HAP_compute_res_acquire(&compute_res.attr, 100000);
    if (xnn_f16_hmx_ctx.context_id == 0) {
      HAP_power_destroy(&xnn_f16_hmx_ctx.power_ctx);
      return false;
    }
    xnn_f16_hmx_ctx.vtcm_base =
        (uint8_t*) HAP_compute_res_attr_get_vtcm_ptr(&compute_res.attr);
    if (xnn_f16_hmx_ctx.vtcm_base == NULL) {
      HAP_compute_res_release(xnn_f16_hmx_ctx.context_id);
      xnn_f16_hmx_ctx.context_id = 0;
      HAP_power_destroy(&xnn_f16_hmx_ctx.power_ctx);
      return false;
    }
    if (HAP_compute_res_hmx_lock2(xnn_f16_hmx_ctx.context_id,
                                  HAP_COMPUTE_RES_HMX_SHARED) == 0) {
      xnn_f16_hmx_ctx.lock_mode = XNN_F16_HMX_LOCK_SHARED_V2;
    } else if (HAP_compute_res_hmx_lock(xnn_f16_hmx_ctx.context_id) == 0) {
      xnn_f16_hmx_ctx.lock_mode = XNN_F16_HMX_LOCK_SINGLE_THREAD;
    } else {
      HAP_compute_res_release(xnn_f16_hmx_ctx.context_id);
      xnn_f16_hmx_ctx.context_id = 0;
      xnn_f16_hmx_ctx.vtcm_base = NULL;
      HAP_power_destroy(&xnn_f16_hmx_ctx.power_ctx);
      return false;
    }
  }

  xnn_f16_hmx_ctx.locked_tids[0] = qurt_thread_get_id();
  xnn_f16_hmx_ctx.num_locked_tids = 1;
  memset(xnn_f16_hmx_ctx.vtcm_base, 0, required_vtcm_bytes);

  qurt_arch_version_t arch = {0};
  const unsigned int arch_version =
      (qurt_sysenv_get_arch_version(&arch) == QURT_EOK)
          ? (arch.arch_version & 0xFF)
          : 0;
  xnn_f16_hmx_ctx.max_k_chunk = arch_version >= 0x81
                                    ? XNN_F16_HMX_MAX_K_CHUNK
                                    : XNN_F16_HMX_MAX_K_CHUNK / 2;

  // VTCM layout (2048B-aligned, 326 KB used of 384 KB):
  //   [0 .. 2KB):       bias/shift/scale table (2 KB)
  //   [2KB .. 6KB):     2 x 32x32 FP16 output tiles (4 KB)
  //   [6KB .. 70KB):    32 x 1024 FP16 activation buffer (64 KB)
  //   [70KB .. 198KB):  1024 x 64 FP16 weight buffer 0 (128 KB)
  //   [198KB .. 326KB): 1024 x 64 FP16 weight buffer 1 (128 KB, ping-pong)
  uint8_t* const vtcm_aligned =
      (uint8_t*) (((uintptr_t) xnn_f16_hmx_ctx.vtcm_base + 2047) &
                  ~(uintptr_t) 2047);
  xnn_f16_hmx_ctx.vtcm_bias_shift_scale = vtcm_aligned;
  xnn_f16_hmx_ctx.vtcm_out = vtcm_aligned + 2048;
  xnn_f16_hmx_ctx.vtcm_act = vtcm_aligned + 6144;
  xnn_f16_hmx_ctx.vtcm_wgt =
      xnn_f16_hmx_ctx.vtcm_act +
      32 * XNN_F16_HMX_MAX_K_CHUNK * sizeof(xnn_float16);
  xnn_f16_hmx_ctx.vtcm_wgt_pong =
      xnn_f16_hmx_ctx.vtcm_wgt +
      64 * XNN_F16_HMX_MAX_K_CHUNK * sizeof(xnn_float16);

  HVX_Vector* dst_vec = (HVX_Vector*) xnn_f16_hmx_ctx.vtcm_bias_shift_scale;
  dst_vec[0] = Q6_V_vsplat_R(0x00003c00);  // 1.0 in IEEE FP16 (0x3c00)
  dst_vec[1] = Q6_V_vzero();

  xnn_f16_hmx_ctx.initialized = true;
  return true;
}

__attribute__((destructor)) static void xnn_deinit_f16_hmx_vtcm(void) {
  if (!xnn_f16_hmx_ctx.initialized && !xnn_f16_hmx_ctx.init_failed) {
    return;
  }
  const bool was_initialized = xnn_f16_hmx_ctx.initialized;
  xnn_f16_hmx_ctx.initialized = false;
  xnn_f16_hmx_ctx.init_failed = false;
  if (was_initialized) {
    if (xnn_f16_hmx_ctx.num_locked_tids > 0 &&
        xnn_f16_hmx_ctx.locked_tids[0] == qurt_thread_get_id()) {
      switch (xnn_f16_hmx_ctx.lock_mode) {
        case XNN_F16_HMX_LOCK_SHARED_V3:
          if (crm_hmx_unlock3 != NULL) {
            crm_hmx_unlock3(xnn_f16_hmx_ctx.context_id,
                            HAP_COMPUTE_RES_HMX_SHARED,
                            &xnn_f16_hmx_ctx.locked_crm_mutex[0]);
          }
          break;
        case XNN_F16_HMX_LOCK_SHARED_V2:
          HAP_compute_res_hmx_unlock2(xnn_f16_hmx_ctx.context_id,
                                      HAP_COMPUTE_RES_HMX_SHARED);
          break;
        case XNN_F16_HMX_LOCK_SINGLE_THREAD:
          HAP_compute_res_hmx_unlock(xnn_f16_hmx_ctx.context_id);
          break;
        default:
          break;
      }
    }
    if (xnn_f16_hmx_ctx.context_id != 0) {
      HAP_compute_res_release(xnn_f16_hmx_ctx.context_id);
      xnn_f16_hmx_ctx.context_id = 0;
    }
    HAP_power_destroy(&xnn_f16_hmx_ctx.power_ctx);
    xnn_f16_hmx_ctx.vtcm_base = NULL;
    xnn_f16_hmx_ctx.lock_mode = XNN_F16_HMX_LOCK_NONE;
    xnn_f16_hmx_ctx.num_locked_tids = 0;
  }
}

// Must be called with `xnn_f16_hmx_ctx.mutex` (and any CRM mutex) held.
static void xnn_f16_igemm_minmax_32x64c2__hmx_locked(
    size_t mr,
    size_t nc,
    size_t kc,
    size_t ks,
    const xnn_float16** restrict a,
    const xnn_float16* restrict w,
    xnn_float16* restrict c,
    size_t cm_stride,
    size_t cn_stride,
    size_t a_offset,
    const xnn_float16* zero,
    const struct xnn_f16_minmax_params* restrict params) {
  const size_t kc_elems = kc >> 1;
  const size_t tap_k_pairs = (kc_elems + 1) >> 1;
  const size_t tap_k_aligned = tap_k_pairs << 1;
  const size_t num_taps = ks / (32 * sizeof(void*));
  const size_t total_k_pairs = num_taps * tap_k_pairs;
  const size_t total_k_elems = total_k_pairs << 1;
  const size_t panel_w_stride = 64 * (total_k_elems + 1);

  const HVX_Vector v_vrdelta_out =
      *((const HVX_Vector*) k_vrdelta_controls_out);
  const HVX_Vector v_vdelta_out = *((const HVX_Vector*) k_vdelta_controls_out);
  const HVX_Vector* vtcm_out0 = (const HVX_Vector*) xnn_f16_hmx_ctx.vtcm_out;
  const HVX_Vector* vtcm_out1 =
      (const HVX_Vector*) (xnn_f16_hmx_ctx.vtcm_out + 2048);

  const uint16_t min_bits = *((const uint16_t*) &params->scalar.min);
  const uint16_t max_bits = *((const uint16_t*) &params->scalar.max);
  const HVX_Vector v_min = Q6_Vh_vsplat_R(min_bits);
  const HVX_Vector v_max = Q6_Vh_vsplat_R(max_bits);

  const size_t max_k_chunk = xnn_f16_hmx_ctx.max_k_chunk;
  if XNN_UNLIKELY(total_k_elems > max_k_chunk) {
    do {
      const size_t step_nc = min(nc, 64);
      const HVX_Vector v_bias = *((const HVX_UVector*) w);
      const xnn_float16* w_ptr = w + 64;
      HVX_Vector acc_even[16];
      HVX_Vector acc_odd[16];

      for (size_t k_base = 0; k_base < total_k_elems; k_base += max_k_chunk) {
        const size_t chunk_k = min(total_k_elems - k_base, max_k_chunk);
        const size_t chunk_padded = (chunk_k + 31) & ~(size_t) 31;
        const uint32_t wgt_size = (uint32_t) (chunk_padded * 64);
        const uint32_t act_ctrl = wgt_size | 0x7c;
        const uint32_t wgt_ctrl = wgt_size - 1;

        transfer_lhs_igemm_to_vtcm(mr, num_taps, kc_elems, tap_k_aligned,
                                   k_base, chunk_k, chunk_padded, a, a_offset,
                                   zero, xnn_f16_hmx_ctx.vtcm_act);
        transfer_rhs_to_vtcm_range(0, chunk_padded >> 1, chunk_k >> 1,
                                   chunk_padded, w_ptr + 64 * k_base,
                                   xnn_f16_hmx_ctx.vtcm_wgt);
        hmx_issue_mpy_hf_32x32(xnn_f16_hmx_ctx.vtcm_act, act_ctrl,
                               xnn_f16_hmx_ctx.vtcm_wgt, wgt_ctrl,
                               xnn_f16_hmx_ctx.vtcm_bias_shift_scale);
        hmx_store_cvt_hf_32x32(xnn_f16_hmx_ctx.vtcm_out, 0);
        if (step_nc > 32) {
          hmx_issue_mpy_hf_32x32(xnn_f16_hmx_ctx.vtcm_act, act_ctrl,
                                 xnn_f16_hmx_ctx.vtcm_wgt + wgt_size, wgt_ctrl,
                                 xnn_f16_hmx_ctx.vtcm_bias_shift_scale);
          hmx_store_cvt_hf_32x32(xnn_f16_hmx_ctx.vtcm_out + 2048, 0);
        }

        for (size_t i = 0; i < 16 && 2 * i < mr; ++i) {
          const HVX_VectorPair v_rows = deinterleave_out_pair(
              i, step_nc, vtcm_out0, vtcm_out1, v_vrdelta_out, v_vdelta_out);
          acc_even[i] =
              (k_base == 0) ? Q6_V_lo_W(v_rows)
                            : hvx_add_hf(acc_even[i], Q6_V_lo_W(v_rows));
          if (2 * i + 1 < mr) {
            acc_odd[i] =
                (k_base == 0)
                    ? Q6_V_hi_W(v_rows)
                    : hvx_add_hf(acc_odd[i], Q6_V_hi_W(v_rows));
          }
        }
      }

      for (size_t i = 0; i < 16 && 2 * i < mr; ++i) {
        store_out_pair(i, mr, step_nc, c, cm_stride, acc_even[i], acc_odd[i],
                       v_bias, v_min, v_max);
      }

      w += panel_w_stride;
      c = (xnn_float16*) ((uintptr_t) c + cn_stride);
      nc = nc > 64 ? nc - 64 : 0;
    } while (nc != 0);
    return;
  }

  const size_t k_padded = (total_k_elems + 31) & ~(size_t) 31;
  const uint32_t wgt_size = (uint32_t) (k_padded * 64);
  const uint32_t act_ctrl = wgt_size | 0x7c;
  const uint32_t wgt_ctrl = wgt_size - 1;

  const size_t k_pairs_padded = k_padded >> 1;
  const size_t half_pairs = total_k_pairs >> 1;
  uint8_t* const vtcm_bufs[2] = {
      xnn_f16_hmx_ctx.vtcm_wgt,
      xnn_f16_hmx_ctx.vtcm_wgt_pong,
  };

  l2fetch_2d(w, 256, 256, (uint32_t) (total_k_pairs + 1));
  transfer_lhs_igemm_to_vtcm(mr, num_taps, kc_elems, tap_k_aligned,
                             /*k_offset=*/0, total_k_elems, k_padded, a,
                             a_offset, zero, xnn_f16_hmx_ctx.vtcm_act);
  if (nc > 64) {
    l2fetch_2d(w + panel_w_stride, 256, 256, (uint32_t) (total_k_pairs + 1));
  }
  transfer_rhs_to_vtcm_range(0, k_pairs_padded, total_k_pairs, k_padded, w + 64,
                             vtcm_bufs[0]);

  size_t panel_idx = 0;
  do {
    const size_t step_nc = min(nc, 64);
    uint8_t* const cur_vtcm_wgt = vtcm_bufs[panel_idx & 1];
    uint8_t* const next_vtcm_wgt = vtcm_bufs[(panel_idx + 1) & 1];
    const bool has_next_panel = (nc > 64);
    const bool has_next2_panel = (nc > 128);

    if (has_next2_panel) {
      l2fetch_2d(w + 2 * panel_w_stride, 256, 256,
                 (uint32_t) (total_k_pairs + 1));
    }

    const HVX_Vector v_bias = *((const HVX_UVector*) w);

    hmx_issue_mpy_hf_32x32(xnn_f16_hmx_ctx.vtcm_act, act_ctrl, cur_vtcm_wgt,
                           wgt_ctrl, xnn_f16_hmx_ctx.vtcm_bias_shift_scale);
    if (has_next_panel) {
      transfer_rhs_to_vtcm_range(0, half_pairs, total_k_pairs, k_padded,
                                 w + panel_w_stride + 64, next_vtcm_wgt);
    }
    hmx_store_cvt_hf_32x32(xnn_f16_hmx_ctx.vtcm_out, 0);

    if (step_nc > 32) {
      hmx_issue_mpy_hf_32x32(xnn_f16_hmx_ctx.vtcm_act, act_ctrl,
                             cur_vtcm_wgt + wgt_size, wgt_ctrl,
                             xnn_f16_hmx_ctx.vtcm_bias_shift_scale);
    }
    if (has_next_panel) {
      transfer_rhs_to_vtcm_range(half_pairs, k_pairs_padded, total_k_pairs,
                                 k_padded, w + panel_w_stride + 64,
                                 next_vtcm_wgt);
    }
    if (step_nc > 32) {
      hmx_store_cvt_hf_32x32(xnn_f16_hmx_ctx.vtcm_out + 2048, 0);
    }

    for (size_t i = 0; i < 16 && 2 * i < mr; ++i) {
      const HVX_VectorPair v_rows = deinterleave_out_pair(
          i, step_nc, vtcm_out0, vtcm_out1, v_vrdelta_out, v_vdelta_out);
      store_out_pair(i, mr, step_nc, c, cm_stride, Q6_V_lo_W(v_rows),
                     Q6_V_hi_W(v_rows), v_bias, v_min, v_max);
    }

    ++panel_idx;
    w += panel_w_stride;
    c = (xnn_float16*) ((uintptr_t) c + cn_stride);
    nc = nc > 64 ? nc - 64 : 0;
  } while (nc != 0);
}

#endif  // __HEXAGON_ARCH__ >= 73

static void xnn_f16_igemm_minmax_hvx_fallback(
    size_t mr,
    size_t nc,
    size_t kc,
    size_t ks,
    const xnn_float16** restrict a,
    const xnn_float16* restrict w,
    xnn_float16* restrict c,
    size_t cm_stride,
    size_t cn_stride,
    size_t a_offset,
    const xnn_float16* zero,
    const struct xnn_f16_minmax_params* restrict params) {
  const size_t num_taps = ks / (32 * sizeof(void*));
  const uint16_t min_bits = *((const uint16_t*) &params->scalar.min);
  const uint16_t max_bits = *((const uint16_t*) &params->scalar.max);
  const HVX_Vector v_min = Q6_Vh_vsplat_R(min_bits);
  const HVX_Vector v_max = Q6_Vh_vsplat_R(max_bits);
  const HVX_Vector v_one = Q6_Vh_vsplat_R(0x3c00);

  for (size_t m = 0; m < mr; ++m) {
    xnn_float16* c0 = (xnn_float16*) ((uintptr_t) c + m * cm_stride);
    const HVX_UVector* restrict w_vec = (const HVX_UVector*) w;
    size_t rem_nc = nc;
    do {
      const HVX_Vector v_bias_raw = *w_vec++;
      HVX_Vector vacc0_0 = Q6_V_vzero();
      HVX_Vector vacc0_1 = Q6_V_vzero();

      for (size_t tap = 0; tap < num_taps; ++tap) {
        const xnn_float16* a_row = a[tap * 32 + m];
        if XNN_UNPREDICTABLE(a_row != zero) {
          a_row = (const xnn_float16*) ((uintptr_t) a_row + a_offset);
        }
        const uint8_t* a_ptr = (const uint8_t*) a_row;
        size_t k = kc;
        while (k != 0) {
          const uint32_t a_pair = XNN_LIKELY(k >= 2 * sizeof(xnn_float16))
                                      ? unaligned_load_u32(a_ptr)
                                      : (uint32_t) *((const uint16_t*) a_ptr);
          a_ptr += sizeof(uint32_t);
          k = k >= 2 * sizeof(xnn_float16) ? k - 2 * sizeof(xnn_float16) : 0;
          const HVX_Vector va0 = Q6_V_vsplat_R(a_pair);
          const HVX_Vector vb0 = *w_vec++;
          const HVX_Vector vb1 = *w_vec++;
          const HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(va0, vb0);
          const HVX_VectorPair p01 = Q6_Wqf32_vmpy_VhfVhf(va0, vb1);
          vacc0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(
              vacc0_0,
              Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p00), Q6_V_hi_W(p00)));
          vacc0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(
              vacc0_1,
              Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p01), Q6_V_hi_W(p01)));
        }
      }

      const HVX_Vector v_bias_shuff = Q6_Vh_vshuff_Vh(v_bias_raw);
      const HVX_VectorPair b_pair = Q6_Wqf32_vmpy_VhfVhf(v_bias_shuff, v_one);
      vacc0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0_0, Q6_V_lo_W(b_pair));
      vacc0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0_1, Q6_V_hi_W(b_pair));
      HVX_Vector vout0 = Q6_Vh_vdeal_Vh(
          Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vacc0_1, vacc0_0)));
      vout0 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(vout0, v_min), v_max);

      if XNN_LIKELY(rem_nc >= 64) {
        *((HVX_UVector*) c0) = vout0;
        c0 = (xnn_float16*) ((uintptr_t) c0 + cn_stride);
        rem_nc -= 64;
      } else {
        Q6_V_vstu_variable(c0, rem_nc * sizeof(xnn_float16), vout0);
        rem_nc = 0;
      }
    } while (rem_nc != 0);
  }
}

void xnn_f16_igemm_minmax_ukernel_32x64c2__hmx(
    size_t mr,
    size_t nc,
    size_t kc,
    size_t ks,
    const void** restrict a_ptr,
    const void* restrict w_ptr,
    void* restrict c_ptr,
    size_t cm_stride,
    size_t cn_stride,
    size_t a_offset,
    const void* zero_ptr,
    const void* restrict params_ptr) XNN_OOB_READS {
  const xnn_float16** a = (const xnn_float16**) a_ptr;
  const xnn_float16* w = (const xnn_float16*) w_ptr;
  xnn_float16* c = (xnn_float16*) c_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  const struct xnn_f16_minmax_params* params = (const struct xnn_f16_minmax_params*) params_ptr;
  assert(mr != 0);
  assert(mr <= 32);
  assert(nc != 0);
  assert(kc != 0);
  assert(kc % sizeof(xnn_float16) == 0);
  assert(ks != 0);
  assert(ks % (32 * sizeof(void*)) == 0);
  assert(a != NULL);
  assert(w != NULL);
  assert(c != NULL);

#if __HEXAGON_ARCH__ >= 73
  xnn_f16_hmx_crm_mutex_t crm_mutex = {0};
  pthread_mutex_lock(&xnn_f16_hmx_ctx.mutex);
  if XNN_UNLIKELY(!xnn_f16_hmx_ctx.initialized &&
                  !xnn_f16_hmx_ctx.init_failed) {
    xnn_f16_hmx_ctx.init_failed = !xnn_init_f16_hmx_vtcm();
  }
  const bool hmx_ready =
      xnn_f16_hmx_ctx.initialized && xnn_f16_hmx_lock_thread(&crm_mutex);
  if XNN_LIKELY(hmx_ready) {
    if (crm_mutex.lock != NULL) {
      crm_mutex.lock(crm_mutex.mutex);
    }
    xnn_f16_igemm_minmax_32x64c2__hmx_locked(
        mr, nc, kc, ks, a, w, c, cm_stride, cn_stride, a_offset, zero, params);
    if (crm_mutex.unlock != NULL) {
      crm_mutex.unlock(crm_mutex.mutex);
    }
  }
  pthread_mutex_unlock(&xnn_f16_hmx_ctx.mutex);

  if XNN_LIKELY(hmx_ready) {
    return;
  }
#endif  // __HEXAGON_ARCH__ >= 73

  xnn_f16_igemm_minmax_hvx_fallback(
      mr, nc, kc, ks, a, w, c, cm_stride, cn_stride, a_offset, zero, params);
}
