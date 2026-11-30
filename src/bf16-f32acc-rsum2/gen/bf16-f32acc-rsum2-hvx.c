// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/bf16-f32acc-rsum2/hvx.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"
#include "src/xnnpack/simd/f32-hvx.h"

static XNN_INLINE HVX_Vector load_tail_bf16(const xnn_bfloat16* input,
                                            size_t num_bytes) {
  XNN_ALIGN(128) uint8_t padded[128] = {0};
  memcpy(padded, input, num_bytes);
  return *(const HVX_Vector*) padded;
}

static XNN_INLINE HVX_Vector square_bf16_pair_qf32(HVX_VectorPair vzero,
                                                   HVX_Vector vb) {
  const HVX_VectorPair vw = Q6_Ww_vunpackoor_WwVh(vzero, vb);
  const HVX_Vector vlo = Q6_V_lo_W(vw);
  const HVX_Vector vhi = Q6_V_hi_W(vw);
  return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vlo, vlo),
                                  Q6_Vqf32_vmpy_VsfVsf(vhi, vhi));
}


void xnn_bf16_f32acc_rsum2_ukernel__hvx_u64(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const HVX_VectorPair vzero = Q6_W_vzero();
  double total = 0.0;
  const size_t alignment_size = -(size_t) input & 127;
  if XNN_UNLIKELY(alignment_size != 0) {
    const size_t head_size = alignment_size > batch ? batch : alignment_size;
    const HVX_Vector vb = load_tail_bf16(input, head_size);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_bf16_pair_qf32(vzero, vb)));
    batch -= head_size;
    input = (const xnn_bfloat16*) ((uintptr_t) input + head_size);
  }

  const size_t chunk_bytes = 32768;
  while (batch >= 64 * sizeof(xnn_bfloat16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (64 * sizeof(xnn_bfloat16));
    batch -= chunk;

    // Initialize from the first qf32 product (not Q6_V_vzero) to avoid a
    // hexagon-clang 19.0 sf/qf32 PHI miscompilation.
    const HVX_Vector vb_init0 = *(const HVX_Vector*) (input + 0);
    input += 64;
    chunk -= 64 * sizeof(xnn_bfloat16);
    HVX_Vector vacc0 = square_bf16_pair_qf32(vzero, vb_init0);

    for (; chunk != 0; chunk -= 64 * sizeof(xnn_bfloat16)) {
      const HVX_Vector vb0 = *(const HVX_Vector*) (input + 0);
      input += 64;

      vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
          vacc0, square_bf16_pair_qf32(vzero, vb0));
    }
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc0));
  }

  if (batch >= 64 * sizeof(xnn_bfloat16)) {
    const HVX_Vector vb0 = *(const HVX_Vector*) input;
    input += 64;
    batch -= 64 * sizeof(xnn_bfloat16);
    HVX_Vector vacc = square_bf16_pair_qf32(vzero, vb0);
    for (; batch >= 64 * sizeof(xnn_bfloat16); batch -= 64 * sizeof(xnn_bfloat16)) {
      const HVX_Vector vb = *(const HVX_Vector*) input;
      input += 64;
      vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, square_bf16_pair_qf32(vzero, vb));
    }
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc));
  }

  if XNN_UNLIKELY(batch != 0) {
    const HVX_Vector vb = load_tail_bf16(input, batch);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_bf16_pair_qf32(vzero, vb)));
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__hvx_u128_acc2(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const HVX_VectorPair vzero = Q6_W_vzero();
  double total = 0.0;
  const size_t alignment_size = -(size_t) input & 127;
  if XNN_UNLIKELY(alignment_size != 0) {
    const size_t head_size = alignment_size > batch ? batch : alignment_size;
    const HVX_Vector vb = load_tail_bf16(input, head_size);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_bf16_pair_qf32(vzero, vb)));
    batch -= head_size;
    input = (const xnn_bfloat16*) ((uintptr_t) input + head_size);
  }

  const size_t chunk_bytes = 65536;
  while (batch >= 128 * sizeof(xnn_bfloat16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (128 * sizeof(xnn_bfloat16));
    batch -= chunk;

    // Initialize from the first qf32 product (not Q6_V_vzero) to avoid a
    // hexagon-clang 19.0 sf/qf32 PHI miscompilation.
    const HVX_Vector vb_init0 = *(const HVX_Vector*) (input + 0);
    const HVX_Vector vb_init1 = *(const HVX_Vector*) (input + 64);
    input += 128;
    chunk -= 128 * sizeof(xnn_bfloat16);
    HVX_Vector vacc0 = square_bf16_pair_qf32(vzero, vb_init0);
    HVX_Vector vacc1 = square_bf16_pair_qf32(vzero, vb_init1);

    for (; chunk != 0; chunk -= 128 * sizeof(xnn_bfloat16)) {
      const HVX_Vector vb0 = *(const HVX_Vector*) (input + 0);
      const HVX_Vector vb1 = *(const HVX_Vector*) (input + 64);
      input += 128;

      vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
          vacc0, square_bf16_pair_qf32(vzero, vb0));
      vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(
          vacc1, square_bf16_pair_qf32(vzero, vb1));
    }
    vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, vacc1);
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc0));
  }

  if (batch >= 64 * sizeof(xnn_bfloat16)) {
    const HVX_Vector vb0 = *(const HVX_Vector*) input;
    input += 64;
    batch -= 64 * sizeof(xnn_bfloat16);
    HVX_Vector vacc = square_bf16_pair_qf32(vzero, vb0);
    for (; batch >= 64 * sizeof(xnn_bfloat16); batch -= 64 * sizeof(xnn_bfloat16)) {
      const HVX_Vector vb = *(const HVX_Vector*) input;
      input += 64;
      vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, square_bf16_pair_qf32(vzero, vb));
    }
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc));
  }

  if XNN_UNLIKELY(batch != 0) {
    const HVX_Vector vb = load_tail_bf16(input, batch);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_bf16_pair_qf32(vzero, vb)));
  }

  *output += (float) (total * (double) params->scalar.scale);
}

void xnn_bf16_f32acc_rsum2_ukernel__hvx_u256_acc4(
    size_t batch,
    const xnn_bfloat16* input,
    float* output,
    const struct xnn_f32_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_bfloat16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const HVX_VectorPair vzero = Q6_W_vzero();
  double total = 0.0;
  const size_t alignment_size = -(size_t) input & 127;
  if XNN_UNLIKELY(alignment_size != 0) {
    const size_t head_size = alignment_size > batch ? batch : alignment_size;
    const HVX_Vector vb = load_tail_bf16(input, head_size);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_bf16_pair_qf32(vzero, vb)));
    batch -= head_size;
    input = (const xnn_bfloat16*) ((uintptr_t) input + head_size);
  }

  const size_t chunk_bytes = 131072;
  while (batch >= 256 * sizeof(xnn_bfloat16)) {
    size_t chunk = batch < chunk_bytes ? batch : chunk_bytes;
    chunk -= chunk % (256 * sizeof(xnn_bfloat16));
    batch -= chunk;

    // Initialize from the first qf32 product (not Q6_V_vzero) to avoid a
    // hexagon-clang 19.0 sf/qf32 PHI miscompilation.
    const HVX_Vector vb_init0 = *(const HVX_Vector*) (input + 0);
    const HVX_Vector vb_init1 = *(const HVX_Vector*) (input + 64);
    const HVX_Vector vb_init2 = *(const HVX_Vector*) (input + 128);
    const HVX_Vector vb_init3 = *(const HVX_Vector*) (input + 192);
    input += 256;
    chunk -= 256 * sizeof(xnn_bfloat16);
    HVX_Vector vacc0 = square_bf16_pair_qf32(vzero, vb_init0);
    HVX_Vector vacc1 = square_bf16_pair_qf32(vzero, vb_init1);
    HVX_Vector vacc2 = square_bf16_pair_qf32(vzero, vb_init2);
    HVX_Vector vacc3 = square_bf16_pair_qf32(vzero, vb_init3);

    for (; chunk != 0; chunk -= 256 * sizeof(xnn_bfloat16)) {
      const HVX_Vector vb0 = *(const HVX_Vector*) (input + 0);
      const HVX_Vector vb1 = *(const HVX_Vector*) (input + 64);
      const HVX_Vector vb2 = *(const HVX_Vector*) (input + 128);
      const HVX_Vector vb3 = *(const HVX_Vector*) (input + 192);
      input += 256;

      vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(
          vacc0, square_bf16_pair_qf32(vzero, vb0));
      vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(
          vacc1, square_bf16_pair_qf32(vzero, vb1));
      vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(
          vacc2, square_bf16_pair_qf32(vzero, vb2));
      vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(
          vacc3, square_bf16_pair_qf32(vzero, vb3));
    }
    vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, vacc2);
    vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, vacc3);
    vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, vacc1);
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc0));
  }

  if (batch >= 64 * sizeof(xnn_bfloat16)) {
    const HVX_Vector vb0 = *(const HVX_Vector*) input;
    input += 64;
    batch -= 64 * sizeof(xnn_bfloat16);
    HVX_Vector vacc = square_bf16_pair_qf32(vzero, vb0);
    for (; batch >= 64 * sizeof(xnn_bfloat16); batch -= 64 * sizeof(xnn_bfloat16)) {
      const HVX_Vector vb = *(const HVX_Vector*) input;
      input += 64;
      vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, square_bf16_pair_qf32(vzero, vb));
    }
    total += (double) xnn_reduce_add_f32(Q6_Vsf_equals_Vqf32(vacc));
  }

  if XNN_UNLIKELY(batch != 0) {
    const HVX_Vector vb = load_tail_bf16(input, batch);
    total += (double) xnn_reduce_add_f32(
        Q6_Vsf_equals_Vqf32(square_bf16_pair_qf32(vzero, vb)));
  }

  *output += (float) (total * (double) params->scalar.scale);
}
