// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-rsum2/hvx.c.in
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
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"
#include "src/xnnpack/simd/f32-hvx.h"

// Uses Q6_Wqf32_vmpy_VhfVhf + qf32 accumulation instead of
// Q6_Vsf_vdmpyacc_VsfVhfVhf: hexagon-tools v88 emits raw vdmpy.sf.hf which
// writes zero on physical DSP hardware, while v19.0 expands it to
// Q6_Wqf32_vmpy_VhfVhf with an extra qf32->sf conversion per vector.
// Accumulators are initialized from the first qf32 product (not Q6_V_vzero)
// to avoid a hexagon-clang 19.0 sf/qf32 PHI miscompilation.
static XNN_INLINE HVX_Vector square_pair_qf32(HVX_Vector vh) {
  const HVX_VectorPair vp = Q6_Wqf32_vmpy_VhfVhf(vh, vh);
  return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(vp), Q6_V_hi_W(vp));
}


void xnn_f16_f32acc_rsum2_ukernel__hvx_u64(
    size_t batch,
    const xnn_float16* input,
    float* output,
    const struct xnn_f16_f32acc_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  double total = 0.0;
  const size_t alignment_size = -(size_t) input & 127;
  if XNN_UNLIKELY(alignment_size != 0) {
    const size_t head_size = alignment_size > batch ? batch : alignment_size;
    const HVX_Vector vh =
        xnn_load_tail_f16(input, head_size >> XNN_LOG2_SIZEOF_FLOAT16);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_pair_qf32(vh)));
    batch -= head_size;
    input = (const xnn_float16*) ((uintptr_t) input + head_size);
  }

  const size_t chunk_bytes = 32768;
  while (batch >= 64 * sizeof(xnn_float16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (64 * sizeof(xnn_float16));
    batch -= chunk;

    const HVX_Vector vh_init0 = *(const HVX_Vector*) (input + 0);
    input += 64;
    chunk -= 64 * sizeof(xnn_float16);
    HVX_Vector vacc0 = square_pair_qf32(vh_init0);

    for (; chunk != 0; chunk -= 64 * sizeof(xnn_float16)) {
      const HVX_Vector vh0 = *(const HVX_Vector*) (input + 0);
      input += 64;

      vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, square_pair_qf32(vh0));
    }
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc0));
  }

  if (batch >= 64 * sizeof(xnn_float16)) {
    const HVX_Vector vh0 = *(const HVX_Vector*) input;
    input += 64;
    batch -= 64 * sizeof(xnn_float16);
    HVX_Vector vacc = square_pair_qf32(vh0);
    for (; batch >= 64 * sizeof(xnn_float16); batch -= 64 * sizeof(xnn_float16)) {
      const HVX_Vector vh = *(const HVX_Vector*) input;
      input += 64;
      vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, square_pair_qf32(vh));
    }
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc));
  }

  if XNN_UNLIKELY(batch != 0) {
    const HVX_Vector vh =
        xnn_load_tail_f16(input, batch >> XNN_LOG2_SIZEOF_FLOAT16);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_pair_qf32(vh)));
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_f16_f32acc_rsum2_ukernel__hvx_u128_acc2(
    size_t batch,
    const xnn_float16* input,
    float* output,
    const struct xnn_f16_f32acc_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  double total = 0.0;
  const size_t alignment_size = -(size_t) input & 127;
  if XNN_UNLIKELY(alignment_size != 0) {
    const size_t head_size = alignment_size > batch ? batch : alignment_size;
    const HVX_Vector vh =
        xnn_load_tail_f16(input, head_size >> XNN_LOG2_SIZEOF_FLOAT16);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_pair_qf32(vh)));
    batch -= head_size;
    input = (const xnn_float16*) ((uintptr_t) input + head_size);
  }

  const size_t chunk_bytes = 65536;
  while (batch >= 128 * sizeof(xnn_float16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (128 * sizeof(xnn_float16));
    batch -= chunk;

    const HVX_Vector vh_init0 = *(const HVX_Vector*) (input + 0);
    const HVX_Vector vh_init1 = *(const HVX_Vector*) (input + 64);
    input += 128;
    chunk -= 128 * sizeof(xnn_float16);
    HVX_Vector vacc0 = square_pair_qf32(vh_init0);
    HVX_Vector vacc1 = square_pair_qf32(vh_init1);

    for (; chunk != 0; chunk -= 128 * sizeof(xnn_float16)) {
      const HVX_Vector vh0 = *(const HVX_Vector*) (input + 0);
      const HVX_Vector vh1 = *(const HVX_Vector*) (input + 64);
      input += 128;

      vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, square_pair_qf32(vh0));
      vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, square_pair_qf32(vh1));
    }
    vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, vacc1);
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc0));
  }

  if (batch >= 64 * sizeof(xnn_float16)) {
    const HVX_Vector vh0 = *(const HVX_Vector*) input;
    input += 64;
    batch -= 64 * sizeof(xnn_float16);
    HVX_Vector vacc = square_pair_qf32(vh0);
    for (; batch >= 64 * sizeof(xnn_float16); batch -= 64 * sizeof(xnn_float16)) {
      const HVX_Vector vh = *(const HVX_Vector*) input;
      input += 64;
      vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, square_pair_qf32(vh));
    }
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc));
  }

  if XNN_UNLIKELY(batch != 0) {
    const HVX_Vector vh =
        xnn_load_tail_f16(input, batch >> XNN_LOG2_SIZEOF_FLOAT16);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_pair_qf32(vh)));
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_f16_f32acc_rsum2_ukernel__hvx_u256_acc4(
    size_t batch,
    const xnn_float16* input,
    float* output,
    const struct xnn_f16_f32acc_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  double total = 0.0;
  const size_t alignment_size = -(size_t) input & 127;
  if XNN_UNLIKELY(alignment_size != 0) {
    const size_t head_size = alignment_size > batch ? batch : alignment_size;
    const HVX_Vector vh =
        xnn_load_tail_f16(input, head_size >> XNN_LOG2_SIZEOF_FLOAT16);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_pair_qf32(vh)));
    batch -= head_size;
    input = (const xnn_float16*) ((uintptr_t) input + head_size);
  }

  const size_t chunk_bytes = 131072;
  while (batch >= 256 * sizeof(xnn_float16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (256 * sizeof(xnn_float16));
    batch -= chunk;

    const HVX_Vector vh_init0 = *(const HVX_Vector*) (input + 0);
    const HVX_Vector vh_init1 = *(const HVX_Vector*) (input + 64);
    const HVX_Vector vh_init2 = *(const HVX_Vector*) (input + 128);
    const HVX_Vector vh_init3 = *(const HVX_Vector*) (input + 192);
    input += 256;
    chunk -= 256 * sizeof(xnn_float16);
    HVX_Vector vacc0 = square_pair_qf32(vh_init0);
    HVX_Vector vacc1 = square_pair_qf32(vh_init1);
    HVX_Vector vacc2 = square_pair_qf32(vh_init2);
    HVX_Vector vacc3 = square_pair_qf32(vh_init3);

    for (; chunk != 0; chunk -= 256 * sizeof(xnn_float16)) {
      const HVX_Vector vh0 = *(const HVX_Vector*) (input + 0);
      const HVX_Vector vh1 = *(const HVX_Vector*) (input + 64);
      const HVX_Vector vh2 = *(const HVX_Vector*) (input + 128);
      const HVX_Vector vh3 = *(const HVX_Vector*) (input + 192);
      input += 256;

      vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, square_pair_qf32(vh0));
      vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, square_pair_qf32(vh1));
      vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, square_pair_qf32(vh2));
      vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, square_pair_qf32(vh3));
    }
    vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, vacc2);
    vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, vacc3);
    vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, vacc1);
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc0));
  }

  if (batch >= 64 * sizeof(xnn_float16)) {
    const HVX_Vector vh0 = *(const HVX_Vector*) input;
    input += 64;
    batch -= 64 * sizeof(xnn_float16);
    HVX_Vector vacc = square_pair_qf32(vh0);
    for (; batch >= 64 * sizeof(xnn_float16); batch -= 64 * sizeof(xnn_float16)) {
      const HVX_Vector vh = *(const HVX_Vector*) input;
      input += 64;
      vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, square_pair_qf32(vh));
    }
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc));
  }

  if XNN_UNLIKELY(batch != 0) {
    const HVX_Vector vh =
        xnn_load_tail_f16(input, batch >> XNN_LOG2_SIZEOF_FLOAT16);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_pair_qf32(vh)));
  }

  *output += (float) (total * (double) params->scalar.scale);
}
