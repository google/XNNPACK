// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/qu8-rsum/scalar.c.in
//   Generator: tools/xngen
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include "src/xnnpack/microparams.h"
#include "src/xnnpack/reduce.h"


void xnn_qu8_rsum_ukernel__scalar_u1(
    size_t batch,
    const void* restrict input_ptr,
    void* restrict output_ptr,
    const void* restrict params)
{
  const uint8_t* input = (const uint8_t*) input_ptr;
  uint32_t* output = (uint32_t*) output_ptr;
  assert(batch != 0);
  assert(input != NULL);
  assert(output != NULL);
  assert(params != NULL);

  uint32_t vacc0 = 0;
  do {
    const uint32_t vt = (uint32_t) *input++;
    vacc0 += vt;
    batch -= sizeof(uint8_t);
  } while (batch != 0);

  *output += vacc0;
}
