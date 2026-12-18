// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-spmm/rvv.c.in
//   Generator: tools/xngen
//
// Copyright 2024 Imagination Technologies inc.
// Copyright 2025 Andes Technology
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>

#include <riscv_vector.h>

#include "src/xnnpack/prefetch.h"
#include "src/xnnpack/spmm.h"


void xnn_f16_spmm_minmax_ukernel_2vx1__rvvfp16arith(
    size_t mc,
    size_t nc,
    const void* input_ptr,
    const void* weights_ptr,
    const int32_t* widx_dmap,
    const uint32_t* nidx_nnzmap,
    void* output_ptr,
    size_t output_stride,
    const void* restrict params_ptr)
{
  const xnn_float16* input = (const xnn_float16*) input_ptr;
  const xnn_float16* weights = (const xnn_float16*) weights_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;
  const struct xnn_f16_minmax_params* params = (const struct xnn_f16_minmax_params*) params_ptr;
  assert(mc != 0);
  assert(mc % sizeof(xnn_float16) == 0);
  assert(nc != 0);

  mc >>= XNN_LOG2_SIZEOF_FLOAT16;
  const xnn_float16 min = params->scalar.min;
  const xnn_float16 max = params->scalar.max;
  const size_t output_decrement = output_stride * nc;
  while (mc > 0) {
    size_t vl = __riscv_vsetvl_e16m2(mc);
    const xnn_float16* w = weights;
    const int32_t* dmap = widx_dmap;
    const uint32_t* nnzmap = nidx_nnzmap;
    size_t n = nc;
    do {
      vfloat16m2_t acc_f16v = __riscv_vfmv_v_f_f16m2(0.0f, vl);
      acc_f16v = __riscv_vfadd_vf_f16m2(acc_f16v, *w++, vl);
      uint32_t nnz = *nnzmap++;

      if XNN_LIKELY(nnz != 0) {
        do {
          const intptr_t diff = *dmap++;
          vfloat16m2_t input_f16v = __riscv_vle16_v_f16m2(input, vl);
          acc_f16v = __riscv_vfmacc_vf_f16m2(acc_f16v, *w++, input_f16v, vl);
          input = (const xnn_float16*) ((uintptr_t) input + (uintptr_t) diff);
        } while (--nnz != 0);
      }

      acc_f16v = __riscv_vfmin_vf_f16m2(acc_f16v, max, vl);
      acc_f16v = __riscv_vfmax_vf_f16m2(acc_f16v, min, vl);
      __riscv_vse16_v_f16m2(output, acc_f16v, vl);
      output = (xnn_float16*) ((uintptr_t) output + output_stride);
    } while(--n != 0);
    output = (xnn_float16*) ((uintptr_t) output - output_decrement) + vl;
    input += vl;
    mc -= vl;
  }
}
