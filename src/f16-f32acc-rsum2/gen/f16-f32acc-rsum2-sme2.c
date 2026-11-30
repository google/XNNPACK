// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-f32acc-rsum2/sme2.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "src/xnnpack/common.h"

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
#include <arm_sme.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"

__arm_locally_streaming
static double f16_f32acc_rsum2_sme2_u1v_impl(
    size_t n, const float16_t* i) {
  const size_t vl = svcnth();
  const size_t step = 1 * vl;
  const size_t chunk_elems = 256 * step;
  const svbool_t ptrue16 = svptrue_b16();
  const svbool_t ptrue32 = svptrue_b32();
  double total = 0.0;

  while (n >= step) {
    size_t chunk = n < chunk_elems ? n : chunk_elems;
    chunk -= chunk % step;
    n -= chunk;

    svfloat32_t vacc0 = svdup_n_f32(0.0f);
    for (; chunk != 0; chunk -= step) {
      const svfloat16_t vh0 = svld1_f16(ptrue16, i + 0 * vl);
      i += step;
      vacc0 = svdot_f32_f16(vacc0, vh0, vh0);
    }
    total += (double) svaddv_f32(ptrue32, vacc0);
  }

  if (n != 0) {
    svfloat32_t vacc = svdup_n_f32(0.0f);
    if XNN_UNLIKELY(n != 0) {
      const svbool_t pg = svwhilelt_b16_u64(0, n);
      const svfloat16_t vh = svld1_f16(pg, i);
      vacc = svdot_f32_f16(vacc, vh, vh);
    }
    total += (double) svaddv_f32(ptrue32, vacc);
  }

  return total;
}

void xnn_f16_f32acc_rsum2_ukernel__sme2_u1v(
    size_t batch,
    const xnn_float16* input,
    float* output,
    const struct xnn_f16_f32acc_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const double total = f16_f32acc_rsum2_sme2_u1v_impl(
      batch >> XNN_LOG2_SIZEOF_FLOAT16, (const float16_t*) input);
  *output += (float) (total * (double) params->scalar.scale);
}
__arm_locally_streaming
static double f16_f32acc_rsum2_sme2_u2v_impl(
    size_t n, const float16_t* i) {
  const size_t vl = svcnth();
  const size_t step = 2 * vl;
  const size_t chunk_elems = 256 * step;
  const svbool_t ptrue16 = svptrue_b16();
  const svbool_t ptrue32 = svptrue_b32();
  double total = 0.0;

  while (n >= step) {
    size_t chunk = n < chunk_elems ? n : chunk_elems;
    chunk -= chunk % step;
    n -= chunk;

    svfloat32_t vacc0 = svdup_n_f32(0.0f);
    svfloat32_t vacc1 = svdup_n_f32(0.0f);
    for (; chunk != 0; chunk -= step) {
      const svfloat16_t vh0 = svld1_f16(ptrue16, i + 0 * vl);
      const svfloat16_t vh1 = svld1_f16(ptrue16, i + 1 * vl);
      i += step;
      vacc0 = svdot_f32_f16(vacc0, vh0, vh0);
      vacc1 = svdot_f32_f16(vacc1, vh1, vh1);
    }
    vacc0 = svadd_f32_x(ptrue32, vacc0, vacc1);
    total += (double) svaddv_f32(ptrue32, vacc0);
  }

  if (n != 0) {
    svfloat32_t vacc = svdup_n_f32(0.0f);
    for (; n >= vl; n -= vl) {
      const svfloat16_t vh = svld1_f16(ptrue16, i);
      i += vl;
      vacc = svdot_f32_f16(vacc, vh, vh);
    }
    if XNN_UNLIKELY(n != 0) {
      const svbool_t pg = svwhilelt_b16_u64(0, n);
      const svfloat16_t vh = svld1_f16(pg, i);
      vacc = svdot_f32_f16(vacc, vh, vh);
    }
    total += (double) svaddv_f32(ptrue32, vacc);
  }

  return total;
}

void xnn_f16_f32acc_rsum2_ukernel__sme2_u2v(
    size_t batch,
    const xnn_float16* input,
    float* output,
    const struct xnn_f16_f32acc_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const double total = f16_f32acc_rsum2_sme2_u2v_impl(
      batch >> XNN_LOG2_SIZEOF_FLOAT16, (const float16_t*) input);
  *output += (float) (total * (double) params->scalar.scale);
}
__arm_locally_streaming
static double f16_f32acc_rsum2_sme2_u4v_impl(
    size_t n, const float16_t* i) {
  const size_t vl = svcnth();
  const size_t step = 4 * vl;
  const size_t chunk_elems = 256 * step;
  const svbool_t ptrue16 = svptrue_b16();
  const svbool_t ptrue32 = svptrue_b32();
  double total = 0.0;

  while (n >= step) {
    size_t chunk = n < chunk_elems ? n : chunk_elems;
    chunk -= chunk % step;
    n -= chunk;

    svfloat32_t vacc0 = svdup_n_f32(0.0f);
    svfloat32_t vacc1 = svdup_n_f32(0.0f);
    svfloat32_t vacc2 = svdup_n_f32(0.0f);
    svfloat32_t vacc3 = svdup_n_f32(0.0f);
    for (; chunk != 0; chunk -= step) {
      const svfloat16_t vh0 = svld1_f16(ptrue16, i + 0 * vl);
      const svfloat16_t vh1 = svld1_f16(ptrue16, i + 1 * vl);
      const svfloat16_t vh2 = svld1_f16(ptrue16, i + 2 * vl);
      const svfloat16_t vh3 = svld1_f16(ptrue16, i + 3 * vl);
      i += step;
      vacc0 = svdot_f32_f16(vacc0, vh0, vh0);
      vacc1 = svdot_f32_f16(vacc1, vh1, vh1);
      vacc2 = svdot_f32_f16(vacc2, vh2, vh2);
      vacc3 = svdot_f32_f16(vacc3, vh3, vh3);
    }
    vacc0 = svadd_f32_x(ptrue32, vacc0, vacc2);
    vacc1 = svadd_f32_x(ptrue32, vacc1, vacc3);
    vacc0 = svadd_f32_x(ptrue32, vacc0, vacc1);
    total += (double) svaddv_f32(ptrue32, vacc0);
  }

  if (n != 0) {
    svfloat32_t vacc = svdup_n_f32(0.0f);
    for (; n >= vl; n -= vl) {
      const svfloat16_t vh = svld1_f16(ptrue16, i);
      i += vl;
      vacc = svdot_f32_f16(vacc, vh, vh);
    }
    if XNN_UNLIKELY(n != 0) {
      const svbool_t pg = svwhilelt_b16_u64(0, n);
      const svfloat16_t vh = svld1_f16(pg, i);
      vacc = svdot_f32_f16(vacc, vh, vh);
    }
    total += (double) svaddv_f32(ptrue32, vacc);
  }

  return total;
}

void xnn_f16_f32acc_rsum2_ukernel__sme2_u4v(
    size_t batch,
    const xnn_float16* input,
    float* output,
    const struct xnn_f16_f32acc_scale_params* restrict params) {
  assert(batch != 0);
  assert(batch % sizeof(xnn_float16) == 0);
  assert(input != NULL);
  assert(output != NULL);

  const double total = f16_f32acc_rsum2_sme2_u4v_impl(
      batch >> XNN_LOG2_SIZEOF_FLOAT16, (const float16_t*) input);
  *output += (float) (total * (double) params->scalar.scale);
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2 && XNN_ENABLE_ARM_SME_ACLE
