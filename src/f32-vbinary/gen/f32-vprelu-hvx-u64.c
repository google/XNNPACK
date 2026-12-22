// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f32-vbinary/vop-hvx.c.in
//   Generator: tools/xngen
//

#include <assert.h>

#include "src/xnnpack/math.h"
#include "src/xnnpack/simd/f32-hvx.h"
#include "src/xnnpack/vbinary.h"

void xnn_f32_vprelu_ukernel__hvx_u64(
    size_t batch,
    const void* input_a_ptr,
    const void* input_b_ptr,
    void* output_ptr,
    const void* restrict params)
{
  const float* input_a = (const float*) input_a_ptr;
  const float* input_b = (const float*) input_b_ptr;
  float* output = (float*) output_ptr;
  assert(batch != 0);
  assert(batch % sizeof(float) == 0);
  assert(input_a != NULL);
  assert(input_b != NULL);
  assert(output != NULL);

  const HVX_Vector vzero = xnn_zero_f32();
  for (; batch >= 64 * sizeof(float); batch -= 64 * sizeof(float)) {
    HVX_Vector va0 = xnn_loadu_f32(input_a + 0);
    HVX_Vector va1 = xnn_loadu_f32(input_a + 32);
    HVX_Vector vb0 = xnn_loadu_f32(input_b + 0);
    HVX_Vector vb1 = xnn_loadu_f32(input_b + 32);
    input_a += 64;
    input_b += 64;

    HVX_Vector vacc0 = xnn_mul_f32(va0, vb0);
    HVX_Vector vacc1 = xnn_mul_f32(va1, vb1);

    const HVX_VectorPred vm0 = Q6_Q_vcmp_gt_VsfVsf(va0, vzero);
    const HVX_VectorPred vm1 = Q6_Q_vcmp_gt_VsfVsf(va1, vzero);

    vacc0 = Q6_V_vmux_QVV(vm0, va0, vacc0);
    vacc1 = Q6_V_vmux_QVV(vm1, va1, vacc1);

    xnn_storeu_f32(output + 0, vacc0);
    xnn_storeu_f32(output + 32, vacc1);
    output += 64;
  }
  for (; batch >= 32 * sizeof(float); batch -= 32 * sizeof(float)) {
    HVX_Vector va = xnn_loadu_f32(input_a);
    HVX_Vector vb = xnn_loadu_f32(input_b);
    input_a += 32;
    input_b += 32;

    HVX_Vector vacc = xnn_mul_f32(va, vb);
    const HVX_VectorPred vm = Q6_Q_vcmp_gt_VsfVsf(va, vzero);
    vacc = Q6_V_vmux_QVV(vm, va, vacc);

    xnn_storeu_f32(output, vacc);
    output += 32;
  }
  if XNN_UNLIKELY(batch != 0) {
    HVX_Vector va = xnn_load_tail_f32(input_a, batch >> XNN_LOG2_SIZEOF_FLOAT);
    HVX_Vector vb = xnn_load_tail_f32(input_b, batch >> XNN_LOG2_SIZEOF_FLOAT);

    HVX_Vector vacc = xnn_mul_f32(va, vb);
    const HVX_VectorPred vm = Q6_Q_vcmp_gt_VsfVsf(va, vzero);
    vacc = Q6_V_vmux_QVV(vm, va, vacc);

    Q6_V_vstu_variable(output, batch, vacc);
  }
}
