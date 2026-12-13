// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/f16-dwconv/unipass-f16-f32acc-hvx.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/dwconv.h"
#include "src/xnnpack/intrinsics-polyfill.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"


void xnn_f16_f32acc_dwconv_minmax_ukernel_25p128c__hvx(
    size_t channels,
    size_t output_width,
    const void** input_ptr,
    const void* weights_ptr,
    void* output_ptr,
    intptr_t input_stride,
    size_t output_increment,
    size_t input_offset,
    size_t input_pixel_stride,
    const void* zero_ptr,
    const void* restrict params_ptr) XNN_OOB_READS
{
  const xnn_float16** input = (const xnn_float16**) input_ptr;
  const xnn_float16* weights = (const xnn_float16*) weights_ptr;
  xnn_float16* output = (xnn_float16*) output_ptr;
  const xnn_float16* zero = (const xnn_float16*) zero_ptr;
  const struct xnn_f16_minmax_params* params = (const struct xnn_f16_minmax_params*) params_ptr;
  assert(channels != 0);
  assert(output_width != 0);

  const HVX_Vector vone = Q6_V_vsplat_R(0x3C003C00);
  const HVX_Vector vmin = Q6_Vh_vsplat_R(xnn_float16_to_bits(params->scalar.min));
  const HVX_Vector vmax = Q6_Vh_vsplat_R(xnn_float16_to_bits(params->scalar.max));
  #if __HVX_ARCH__ < 81
    const HVX_Vector vexp_mask = Q6_V_vsplat_R(0x7C007C00);
    const HVX_Vector vsign_exp_mask = Q6_V_vsplat_R(0xFC00FC00);
  #endif
  do {
    const xnn_float16* i0 = input[0];
    assert(i0 != NULL);
    if XNN_UNPREDICTABLE(i0 != zero) {
      i0 = (const xnn_float16*) ((uintptr_t) i0 + input_offset);
    }
    const xnn_float16* i1 = input[1];
    assert(i1 != NULL);
    if XNN_UNPREDICTABLE(i1 != zero) {
      i1 = (const xnn_float16*) ((uintptr_t) i1 + input_offset);
    }
    const xnn_float16* i2 = input[2];
    assert(i2 != NULL);
    if XNN_UNPREDICTABLE(i2 != zero) {
      i2 = (const xnn_float16*) ((uintptr_t) i2 + input_offset);
    }
    const xnn_float16* i3 = input[3];
    assert(i3 != NULL);
    if XNN_UNPREDICTABLE(i3 != zero) {
      i3 = (const xnn_float16*) ((uintptr_t) i3 + input_offset);
    }
    const xnn_float16* i4 = input[4];
    assert(i4 != NULL);
    if XNN_UNPREDICTABLE(i4 != zero) {
      i4 = (const xnn_float16*) ((uintptr_t) i4 + input_offset);
    }
    const xnn_float16* i5 = input[5];
    assert(i5 != NULL);
    if XNN_UNPREDICTABLE(i5 != zero) {
      i5 = (const xnn_float16*) ((uintptr_t) i5 + input_offset);
    }
    const xnn_float16* i6 = input[6];
    assert(i6 != NULL);
    if XNN_UNPREDICTABLE(i6 != zero) {
      i6 = (const xnn_float16*) ((uintptr_t) i6 + input_offset);
    }
    const xnn_float16* i7 = input[7];
    assert(i7 != NULL);
    if XNN_UNPREDICTABLE(i7 != zero) {
      i7 = (const xnn_float16*) ((uintptr_t) i7 + input_offset);
    }
    const xnn_float16* i8 = input[8];
    assert(i8 != NULL);
    if XNN_UNPREDICTABLE(i8 != zero) {
      i8 = (const xnn_float16*) ((uintptr_t) i8 + input_offset);
    }
    const xnn_float16* i9 = input[9];
    assert(i9 != NULL);
    if XNN_UNPREDICTABLE(i9 != zero) {
      i9 = (const xnn_float16*) ((uintptr_t) i9 + input_offset);
    }
    const xnn_float16* i10 = input[10];
    assert(i10 != NULL);
    if XNN_UNPREDICTABLE(i10 != zero) {
      i10 = (const xnn_float16*) ((uintptr_t) i10 + input_offset);
    }
    const xnn_float16* i11 = input[11];
    assert(i11 != NULL);
    if XNN_UNPREDICTABLE(i11 != zero) {
      i11 = (const xnn_float16*) ((uintptr_t) i11 + input_offset);
    }
    const xnn_float16* i12 = input[12];
    assert(i12 != NULL);
    if XNN_UNPREDICTABLE(i12 != zero) {
      i12 = (const xnn_float16*) ((uintptr_t) i12 + input_offset);
    }
    const xnn_float16* i13 = input[13];
    assert(i13 != NULL);
    if XNN_UNPREDICTABLE(i13 != zero) {
      i13 = (const xnn_float16*) ((uintptr_t) i13 + input_offset);
    }
    const xnn_float16* i14 = input[14];
    assert(i14 != NULL);
    if XNN_UNPREDICTABLE(i14 != zero) {
      i14 = (const xnn_float16*) ((uintptr_t) i14 + input_offset);
    }
    const xnn_float16* i15 = input[15];
    assert(i15 != NULL);
    if XNN_UNPREDICTABLE(i15 != zero) {
      i15 = (const xnn_float16*) ((uintptr_t) i15 + input_offset);
    }
    const xnn_float16* i16 = input[16];
    assert(i16 != NULL);
    if XNN_UNPREDICTABLE(i16 != zero) {
      i16 = (const xnn_float16*) ((uintptr_t) i16 + input_offset);
    }
    const xnn_float16* i17 = input[17];
    assert(i17 != NULL);
    if XNN_UNPREDICTABLE(i17 != zero) {
      i17 = (const xnn_float16*) ((uintptr_t) i17 + input_offset);
    }
    const xnn_float16* i18 = input[18];
    assert(i18 != NULL);
    if XNN_UNPREDICTABLE(i18 != zero) {
      i18 = (const xnn_float16*) ((uintptr_t) i18 + input_offset);
    }
    const xnn_float16* i19 = input[19];
    assert(i19 != NULL);
    if XNN_UNPREDICTABLE(i19 != zero) {
      i19 = (const xnn_float16*) ((uintptr_t) i19 + input_offset);
    }
    const xnn_float16* i20 = input[20];
    assert(i20 != NULL);
    if XNN_UNPREDICTABLE(i20 != zero) {
      i20 = (const xnn_float16*) ((uintptr_t) i20 + input_offset);
    }
    const xnn_float16* i21 = input[21];
    assert(i21 != NULL);
    if XNN_UNPREDICTABLE(i21 != zero) {
      i21 = (const xnn_float16*) ((uintptr_t) i21 + input_offset);
    }
    const xnn_float16* i22 = input[22];
    assert(i22 != NULL);
    if XNN_UNPREDICTABLE(i22 != zero) {
      i22 = (const xnn_float16*) ((uintptr_t) i22 + input_offset);
    }
    const xnn_float16* i23 = input[23];
    assert(i23 != NULL);
    if XNN_UNPREDICTABLE(i23 != zero) {
      i23 = (const xnn_float16*) ((uintptr_t) i23 + input_offset);
    }
    const xnn_float16* i24 = input[24];
    assert(i24 != NULL);
    if XNN_UNPREDICTABLE(i24 != zero) {
      i24 = (const xnn_float16*) ((uintptr_t) i24 + input_offset);
    }
    input = (const xnn_float16**) ((uintptr_t) input + input_stride);

    size_t c = channels;
    const xnn_float16* w = weights;
    for (; c >= 128; c -= 128) {
      const HVX_VectorPair vbias0 = Q6_Wqf32_vmpy_VhfVhf(*((const HVX_Vector*) (w + 0)), vone);
      HVX_Vector vacc0p0_lo = Q6_V_lo_W(vbias0);
      HVX_Vector vacc0p0_hi = Q6_V_hi_W(vbias0);
      const HVX_VectorPair vbias64 = Q6_Wqf32_vmpy_VhfVhf(*((const HVX_Vector*) (w + 64)), vone);
      HVX_Vector vacc64p0_lo = Q6_V_lo_W(vbias64);
      HVX_Vector vacc64p0_hi = Q6_V_hi_W(vbias64);

      const HVX_Vector vi0x0 = *((const HVX_UVector*) (i0 + 0));
      const HVX_Vector vi0x64 = *((const HVX_UVector*) (i0 + 64));
      i0 += 128;

      const HVX_Vector vk0x0 = *((const HVX_Vector*) (w + 128));
      const HVX_Vector vk0x64 = *((const HVX_Vector*) (w + 192));
      const HVX_VectorPair vp0x0 = Q6_Wqf32_vmpy_VhfVhf(vi0x0, vk0x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp0x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp0x0));
      const HVX_VectorPair vp0x64 = Q6_Wqf32_vmpy_VhfVhf(vi0x64, vk0x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp0x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp0x64));
      const HVX_Vector vi1x0 = *((const HVX_UVector*) (i1 + 0));
      const HVX_Vector vi1x64 = *((const HVX_UVector*) (i1 + 64));
      i1 += 128;

      const HVX_Vector vk1x0 = *((const HVX_Vector*) (w + 256));
      const HVX_Vector vk1x64 = *((const HVX_Vector*) (w + 320));
      const HVX_VectorPair vp1x0 = Q6_Wqf32_vmpy_VhfVhf(vi1x0, vk1x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp1x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp1x0));
      const HVX_VectorPair vp1x64 = Q6_Wqf32_vmpy_VhfVhf(vi1x64, vk1x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp1x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp1x64));
      const HVX_Vector vi2x0 = *((const HVX_UVector*) (i2 + 0));
      const HVX_Vector vi2x64 = *((const HVX_UVector*) (i2 + 64));
      i2 += 128;

      const HVX_Vector vk2x0 = *((const HVX_Vector*) (w + 384));
      const HVX_Vector vk2x64 = *((const HVX_Vector*) (w + 448));
      const HVX_VectorPair vp2x0 = Q6_Wqf32_vmpy_VhfVhf(vi2x0, vk2x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp2x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp2x0));
      const HVX_VectorPair vp2x64 = Q6_Wqf32_vmpy_VhfVhf(vi2x64, vk2x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp2x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp2x64));
      const HVX_Vector vi3x0 = *((const HVX_UVector*) (i3 + 0));
      const HVX_Vector vi3x64 = *((const HVX_UVector*) (i3 + 64));
      i3 += 128;

      const HVX_Vector vk3x0 = *((const HVX_Vector*) (w + 512));
      const HVX_Vector vk3x64 = *((const HVX_Vector*) (w + 576));
      const HVX_VectorPair vp3x0 = Q6_Wqf32_vmpy_VhfVhf(vi3x0, vk3x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp3x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp3x0));
      const HVX_VectorPair vp3x64 = Q6_Wqf32_vmpy_VhfVhf(vi3x64, vk3x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp3x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp3x64));
      const HVX_Vector vi4x0 = *((const HVX_UVector*) (i4 + 0));
      const HVX_Vector vi4x64 = *((const HVX_UVector*) (i4 + 64));
      i4 += 128;

      const HVX_Vector vk4x0 = *((const HVX_Vector*) (w + 640));
      const HVX_Vector vk4x64 = *((const HVX_Vector*) (w + 704));
      const HVX_VectorPair vp4x0 = Q6_Wqf32_vmpy_VhfVhf(vi4x0, vk4x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp4x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp4x0));
      const HVX_VectorPair vp4x64 = Q6_Wqf32_vmpy_VhfVhf(vi4x64, vk4x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp4x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp4x64));
      const HVX_Vector vi5x0 = *((const HVX_UVector*) (i5 + 0));
      const HVX_Vector vi5x64 = *((const HVX_UVector*) (i5 + 64));
      i5 += 128;

      const HVX_Vector vk5x0 = *((const HVX_Vector*) (w + 768));
      const HVX_Vector vk5x64 = *((const HVX_Vector*) (w + 832));
      const HVX_VectorPair vp5x0 = Q6_Wqf32_vmpy_VhfVhf(vi5x0, vk5x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp5x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp5x0));
      const HVX_VectorPair vp5x64 = Q6_Wqf32_vmpy_VhfVhf(vi5x64, vk5x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp5x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp5x64));
      const HVX_Vector vi6x0 = *((const HVX_UVector*) (i6 + 0));
      const HVX_Vector vi6x64 = *((const HVX_UVector*) (i6 + 64));
      i6 += 128;

      const HVX_Vector vk6x0 = *((const HVX_Vector*) (w + 896));
      const HVX_Vector vk6x64 = *((const HVX_Vector*) (w + 960));
      const HVX_VectorPair vp6x0 = Q6_Wqf32_vmpy_VhfVhf(vi6x0, vk6x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp6x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp6x0));
      const HVX_VectorPair vp6x64 = Q6_Wqf32_vmpy_VhfVhf(vi6x64, vk6x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp6x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp6x64));
      const HVX_Vector vi7x0 = *((const HVX_UVector*) (i7 + 0));
      const HVX_Vector vi7x64 = *((const HVX_UVector*) (i7 + 64));
      i7 += 128;

      const HVX_Vector vk7x0 = *((const HVX_Vector*) (w + 1024));
      const HVX_Vector vk7x64 = *((const HVX_Vector*) (w + 1088));
      const HVX_VectorPair vp7x0 = Q6_Wqf32_vmpy_VhfVhf(vi7x0, vk7x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp7x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp7x0));
      const HVX_VectorPair vp7x64 = Q6_Wqf32_vmpy_VhfVhf(vi7x64, vk7x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp7x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp7x64));
      const HVX_Vector vi8x0 = *((const HVX_UVector*) (i8 + 0));
      const HVX_Vector vi8x64 = *((const HVX_UVector*) (i8 + 64));
      i8 += 128;

      const HVX_Vector vk8x0 = *((const HVX_Vector*) (w + 1152));
      const HVX_Vector vk8x64 = *((const HVX_Vector*) (w + 1216));
      const HVX_VectorPair vp8x0 = Q6_Wqf32_vmpy_VhfVhf(vi8x0, vk8x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp8x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp8x0));
      const HVX_VectorPair vp8x64 = Q6_Wqf32_vmpy_VhfVhf(vi8x64, vk8x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp8x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp8x64));
      const HVX_Vector vi9x0 = *((const HVX_UVector*) (i9 + 0));
      const HVX_Vector vi9x64 = *((const HVX_UVector*) (i9 + 64));
      i9 += 128;

      const HVX_Vector vk9x0 = *((const HVX_Vector*) (w + 1280));
      const HVX_Vector vk9x64 = *((const HVX_Vector*) (w + 1344));
      const HVX_VectorPair vp9x0 = Q6_Wqf32_vmpy_VhfVhf(vi9x0, vk9x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp9x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp9x0));
      const HVX_VectorPair vp9x64 = Q6_Wqf32_vmpy_VhfVhf(vi9x64, vk9x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp9x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp9x64));
      const HVX_Vector vi10x0 = *((const HVX_UVector*) (i10 + 0));
      const HVX_Vector vi10x64 = *((const HVX_UVector*) (i10 + 64));
      i10 += 128;

      const HVX_Vector vk10x0 = *((const HVX_Vector*) (w + 1408));
      const HVX_Vector vk10x64 = *((const HVX_Vector*) (w + 1472));
      const HVX_VectorPair vp10x0 = Q6_Wqf32_vmpy_VhfVhf(vi10x0, vk10x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp10x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp10x0));
      const HVX_VectorPair vp10x64 = Q6_Wqf32_vmpy_VhfVhf(vi10x64, vk10x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp10x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp10x64));
      const HVX_Vector vi11x0 = *((const HVX_UVector*) (i11 + 0));
      const HVX_Vector vi11x64 = *((const HVX_UVector*) (i11 + 64));
      i11 += 128;

      const HVX_Vector vk11x0 = *((const HVX_Vector*) (w + 1536));
      const HVX_Vector vk11x64 = *((const HVX_Vector*) (w + 1600));
      const HVX_VectorPair vp11x0 = Q6_Wqf32_vmpy_VhfVhf(vi11x0, vk11x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp11x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp11x0));
      const HVX_VectorPair vp11x64 = Q6_Wqf32_vmpy_VhfVhf(vi11x64, vk11x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp11x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp11x64));
      const HVX_Vector vi12x0 = *((const HVX_UVector*) (i12 + 0));
      const HVX_Vector vi12x64 = *((const HVX_UVector*) (i12 + 64));
      i12 += 128;

      const HVX_Vector vk12x0 = *((const HVX_Vector*) (w + 1664));
      const HVX_Vector vk12x64 = *((const HVX_Vector*) (w + 1728));
      const HVX_VectorPair vp12x0 = Q6_Wqf32_vmpy_VhfVhf(vi12x0, vk12x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp12x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp12x0));
      const HVX_VectorPair vp12x64 = Q6_Wqf32_vmpy_VhfVhf(vi12x64, vk12x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp12x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp12x64));
      const HVX_Vector vi13x0 = *((const HVX_UVector*) (i13 + 0));
      const HVX_Vector vi13x64 = *((const HVX_UVector*) (i13 + 64));
      i13 += 128;

      const HVX_Vector vk13x0 = *((const HVX_Vector*) (w + 1792));
      const HVX_Vector vk13x64 = *((const HVX_Vector*) (w + 1856));
      const HVX_VectorPair vp13x0 = Q6_Wqf32_vmpy_VhfVhf(vi13x0, vk13x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp13x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp13x0));
      const HVX_VectorPair vp13x64 = Q6_Wqf32_vmpy_VhfVhf(vi13x64, vk13x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp13x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp13x64));
      const HVX_Vector vi14x0 = *((const HVX_UVector*) (i14 + 0));
      const HVX_Vector vi14x64 = *((const HVX_UVector*) (i14 + 64));
      i14 += 128;

      const HVX_Vector vk14x0 = *((const HVX_Vector*) (w + 1920));
      const HVX_Vector vk14x64 = *((const HVX_Vector*) (w + 1984));
      const HVX_VectorPair vp14x0 = Q6_Wqf32_vmpy_VhfVhf(vi14x0, vk14x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp14x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp14x0));
      const HVX_VectorPair vp14x64 = Q6_Wqf32_vmpy_VhfVhf(vi14x64, vk14x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp14x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp14x64));
      const HVX_Vector vi15x0 = *((const HVX_UVector*) (i15 + 0));
      const HVX_Vector vi15x64 = *((const HVX_UVector*) (i15 + 64));
      i15 += 128;

      const HVX_Vector vk15x0 = *((const HVX_Vector*) (w + 2048));
      const HVX_Vector vk15x64 = *((const HVX_Vector*) (w + 2112));
      const HVX_VectorPair vp15x0 = Q6_Wqf32_vmpy_VhfVhf(vi15x0, vk15x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp15x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp15x0));
      const HVX_VectorPair vp15x64 = Q6_Wqf32_vmpy_VhfVhf(vi15x64, vk15x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp15x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp15x64));
      const HVX_Vector vi16x0 = *((const HVX_UVector*) (i16 + 0));
      const HVX_Vector vi16x64 = *((const HVX_UVector*) (i16 + 64));
      i16 += 128;

      const HVX_Vector vk16x0 = *((const HVX_Vector*) (w + 2176));
      const HVX_Vector vk16x64 = *((const HVX_Vector*) (w + 2240));
      const HVX_VectorPair vp16x0 = Q6_Wqf32_vmpy_VhfVhf(vi16x0, vk16x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp16x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp16x0));
      const HVX_VectorPair vp16x64 = Q6_Wqf32_vmpy_VhfVhf(vi16x64, vk16x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp16x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp16x64));
      const HVX_Vector vi17x0 = *((const HVX_UVector*) (i17 + 0));
      const HVX_Vector vi17x64 = *((const HVX_UVector*) (i17 + 64));
      i17 += 128;

      const HVX_Vector vk17x0 = *((const HVX_Vector*) (w + 2304));
      const HVX_Vector vk17x64 = *((const HVX_Vector*) (w + 2368));
      const HVX_VectorPair vp17x0 = Q6_Wqf32_vmpy_VhfVhf(vi17x0, vk17x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp17x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp17x0));
      const HVX_VectorPair vp17x64 = Q6_Wqf32_vmpy_VhfVhf(vi17x64, vk17x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp17x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp17x64));
      const HVX_Vector vi18x0 = *((const HVX_UVector*) (i18 + 0));
      const HVX_Vector vi18x64 = *((const HVX_UVector*) (i18 + 64));
      i18 += 128;

      const HVX_Vector vk18x0 = *((const HVX_Vector*) (w + 2432));
      const HVX_Vector vk18x64 = *((const HVX_Vector*) (w + 2496));
      const HVX_VectorPair vp18x0 = Q6_Wqf32_vmpy_VhfVhf(vi18x0, vk18x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp18x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp18x0));
      const HVX_VectorPair vp18x64 = Q6_Wqf32_vmpy_VhfVhf(vi18x64, vk18x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp18x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp18x64));
      const HVX_Vector vi19x0 = *((const HVX_UVector*) (i19 + 0));
      const HVX_Vector vi19x64 = *((const HVX_UVector*) (i19 + 64));
      i19 += 128;

      const HVX_Vector vk19x0 = *((const HVX_Vector*) (w + 2560));
      const HVX_Vector vk19x64 = *((const HVX_Vector*) (w + 2624));
      const HVX_VectorPair vp19x0 = Q6_Wqf32_vmpy_VhfVhf(vi19x0, vk19x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp19x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp19x0));
      const HVX_VectorPair vp19x64 = Q6_Wqf32_vmpy_VhfVhf(vi19x64, vk19x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp19x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp19x64));
      const HVX_Vector vi20x0 = *((const HVX_UVector*) (i20 + 0));
      const HVX_Vector vi20x64 = *((const HVX_UVector*) (i20 + 64));
      i20 += 128;

      const HVX_Vector vk20x0 = *((const HVX_Vector*) (w + 2688));
      const HVX_Vector vk20x64 = *((const HVX_Vector*) (w + 2752));
      const HVX_VectorPair vp20x0 = Q6_Wqf32_vmpy_VhfVhf(vi20x0, vk20x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp20x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp20x0));
      const HVX_VectorPair vp20x64 = Q6_Wqf32_vmpy_VhfVhf(vi20x64, vk20x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp20x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp20x64));
      const HVX_Vector vi21x0 = *((const HVX_UVector*) (i21 + 0));
      const HVX_Vector vi21x64 = *((const HVX_UVector*) (i21 + 64));
      i21 += 128;

      const HVX_Vector vk21x0 = *((const HVX_Vector*) (w + 2816));
      const HVX_Vector vk21x64 = *((const HVX_Vector*) (w + 2880));
      const HVX_VectorPair vp21x0 = Q6_Wqf32_vmpy_VhfVhf(vi21x0, vk21x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp21x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp21x0));
      const HVX_VectorPair vp21x64 = Q6_Wqf32_vmpy_VhfVhf(vi21x64, vk21x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp21x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp21x64));
      const HVX_Vector vi22x0 = *((const HVX_UVector*) (i22 + 0));
      const HVX_Vector vi22x64 = *((const HVX_UVector*) (i22 + 64));
      i22 += 128;

      const HVX_Vector vk22x0 = *((const HVX_Vector*) (w + 2944));
      const HVX_Vector vk22x64 = *((const HVX_Vector*) (w + 3008));
      const HVX_VectorPair vp22x0 = Q6_Wqf32_vmpy_VhfVhf(vi22x0, vk22x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp22x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp22x0));
      const HVX_VectorPair vp22x64 = Q6_Wqf32_vmpy_VhfVhf(vi22x64, vk22x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp22x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp22x64));
      const HVX_Vector vi23x0 = *((const HVX_UVector*) (i23 + 0));
      const HVX_Vector vi23x64 = *((const HVX_UVector*) (i23 + 64));
      i23 += 128;

      const HVX_Vector vk23x0 = *((const HVX_Vector*) (w + 3072));
      const HVX_Vector vk23x64 = *((const HVX_Vector*) (w + 3136));
      const HVX_VectorPair vp23x0 = Q6_Wqf32_vmpy_VhfVhf(vi23x0, vk23x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp23x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp23x0));
      const HVX_VectorPair vp23x64 = Q6_Wqf32_vmpy_VhfVhf(vi23x64, vk23x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp23x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp23x64));
      const HVX_Vector vi24x0 = *((const HVX_UVector*) (i24 + 0));
      const HVX_Vector vi24x64 = *((const HVX_UVector*) (i24 + 64));
      i24 += 128;

      const HVX_Vector vk24x0 = *((const HVX_Vector*) (w + 3200));
      const HVX_Vector vk24x64 = *((const HVX_Vector*) (w + 3264));
      const HVX_VectorPair vp24x0 = Q6_Wqf32_vmpy_VhfVhf(vi24x0, vk24x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp24x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp24x0));
      const HVX_VectorPair vp24x64 = Q6_Wqf32_vmpy_VhfVhf(vi24x64, vk24x64);
      vacc64p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_lo, Q6_V_lo_W(vp24x64));
      vacc64p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc64p0_hi, Q6_V_hi_W(vp24x64));

      w += 3328;


      HVX_Vector vout0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vacc0p0_hi, vacc0p0_lo));
      #if __HVX_ARCH__ < 81
        const HVX_VectorPred q_inf0 = Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(vout0, vexp_mask), vexp_mask);
        vout0 = Q6_V_vmux_QVV(q_inf0, Q6_V_vand_VV(vout0, vsign_exp_mask), vout0);
      #endif
      vout0 = Q6_Vhf_vmax_VhfVhf(vout0, vmin);
      vout0 = Q6_Vhf_vmin_VhfVhf(vout0, vmax);
      *((HVX_UVector*) (output + 0)) = vout0;
      HVX_Vector vout64 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vacc64p0_hi, vacc64p0_lo));
      #if __HVX_ARCH__ < 81
        const HVX_VectorPred q_inf64 = Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(vout64, vexp_mask), vexp_mask);
        vout64 = Q6_V_vmux_QVV(q_inf64, Q6_V_vand_VV(vout64, vsign_exp_mask), vout64);
      #endif
      vout64 = Q6_Vhf_vmax_VhfVhf(vout64, vmin);
      vout64 = Q6_Vhf_vmin_VhfVhf(vout64, vmax);
      *((HVX_UVector*) (output + 64)) = vout64;
      output += 128;
    }
    for (; c >= 64; c -= 64) {
      const HVX_VectorPair vbias0 = Q6_Wqf32_vmpy_VhfVhf(*((const HVX_Vector*) w), vone);
      HVX_Vector vacc0p0_lo = Q6_V_lo_W(vbias0);
      HVX_Vector vacc0p0_hi = Q6_V_hi_W(vbias0);

      const HVX_Vector vi0x0 = *((const HVX_UVector*) i0);
      i0 += 64;
      const HVX_Vector vk0x0 = *((const HVX_Vector*) (w + 128));
      const HVX_VectorPair vp0x0 = Q6_Wqf32_vmpy_VhfVhf(vi0x0, vk0x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp0x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp0x0));
      const HVX_Vector vi1x0 = *((const HVX_UVector*) i1);
      i1 += 64;
      const HVX_Vector vk1x0 = *((const HVX_Vector*) (w + 256));
      const HVX_VectorPair vp1x0 = Q6_Wqf32_vmpy_VhfVhf(vi1x0, vk1x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp1x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp1x0));
      const HVX_Vector vi2x0 = *((const HVX_UVector*) i2);
      i2 += 64;
      const HVX_Vector vk2x0 = *((const HVX_Vector*) (w + 384));
      const HVX_VectorPair vp2x0 = Q6_Wqf32_vmpy_VhfVhf(vi2x0, vk2x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp2x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp2x0));
      const HVX_Vector vi3x0 = *((const HVX_UVector*) i3);
      i3 += 64;
      const HVX_Vector vk3x0 = *((const HVX_Vector*) (w + 512));
      const HVX_VectorPair vp3x0 = Q6_Wqf32_vmpy_VhfVhf(vi3x0, vk3x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp3x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp3x0));
      const HVX_Vector vi4x0 = *((const HVX_UVector*) i4);
      i4 += 64;
      const HVX_Vector vk4x0 = *((const HVX_Vector*) (w + 640));
      const HVX_VectorPair vp4x0 = Q6_Wqf32_vmpy_VhfVhf(vi4x0, vk4x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp4x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp4x0));
      const HVX_Vector vi5x0 = *((const HVX_UVector*) i5);
      i5 += 64;
      const HVX_Vector vk5x0 = *((const HVX_Vector*) (w + 768));
      const HVX_VectorPair vp5x0 = Q6_Wqf32_vmpy_VhfVhf(vi5x0, vk5x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp5x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp5x0));
      const HVX_Vector vi6x0 = *((const HVX_UVector*) i6);
      i6 += 64;
      const HVX_Vector vk6x0 = *((const HVX_Vector*) (w + 896));
      const HVX_VectorPair vp6x0 = Q6_Wqf32_vmpy_VhfVhf(vi6x0, vk6x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp6x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp6x0));
      const HVX_Vector vi7x0 = *((const HVX_UVector*) i7);
      i7 += 64;
      const HVX_Vector vk7x0 = *((const HVX_Vector*) (w + 1024));
      const HVX_VectorPair vp7x0 = Q6_Wqf32_vmpy_VhfVhf(vi7x0, vk7x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp7x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp7x0));
      const HVX_Vector vi8x0 = *((const HVX_UVector*) i8);
      i8 += 64;
      const HVX_Vector vk8x0 = *((const HVX_Vector*) (w + 1152));
      const HVX_VectorPair vp8x0 = Q6_Wqf32_vmpy_VhfVhf(vi8x0, vk8x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp8x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp8x0));
      const HVX_Vector vi9x0 = *((const HVX_UVector*) i9);
      i9 += 64;
      const HVX_Vector vk9x0 = *((const HVX_Vector*) (w + 1280));
      const HVX_VectorPair vp9x0 = Q6_Wqf32_vmpy_VhfVhf(vi9x0, vk9x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp9x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp9x0));
      const HVX_Vector vi10x0 = *((const HVX_UVector*) i10);
      i10 += 64;
      const HVX_Vector vk10x0 = *((const HVX_Vector*) (w + 1408));
      const HVX_VectorPair vp10x0 = Q6_Wqf32_vmpy_VhfVhf(vi10x0, vk10x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp10x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp10x0));
      const HVX_Vector vi11x0 = *((const HVX_UVector*) i11);
      i11 += 64;
      const HVX_Vector vk11x0 = *((const HVX_Vector*) (w + 1536));
      const HVX_VectorPair vp11x0 = Q6_Wqf32_vmpy_VhfVhf(vi11x0, vk11x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp11x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp11x0));
      const HVX_Vector vi12x0 = *((const HVX_UVector*) i12);
      i12 += 64;
      const HVX_Vector vk12x0 = *((const HVX_Vector*) (w + 1664));
      const HVX_VectorPair vp12x0 = Q6_Wqf32_vmpy_VhfVhf(vi12x0, vk12x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp12x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp12x0));
      const HVX_Vector vi13x0 = *((const HVX_UVector*) i13);
      i13 += 64;
      const HVX_Vector vk13x0 = *((const HVX_Vector*) (w + 1792));
      const HVX_VectorPair vp13x0 = Q6_Wqf32_vmpy_VhfVhf(vi13x0, vk13x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp13x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp13x0));
      const HVX_Vector vi14x0 = *((const HVX_UVector*) i14);
      i14 += 64;
      const HVX_Vector vk14x0 = *((const HVX_Vector*) (w + 1920));
      const HVX_VectorPair vp14x0 = Q6_Wqf32_vmpy_VhfVhf(vi14x0, vk14x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp14x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp14x0));
      const HVX_Vector vi15x0 = *((const HVX_UVector*) i15);
      i15 += 64;
      const HVX_Vector vk15x0 = *((const HVX_Vector*) (w + 2048));
      const HVX_VectorPair vp15x0 = Q6_Wqf32_vmpy_VhfVhf(vi15x0, vk15x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp15x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp15x0));
      const HVX_Vector vi16x0 = *((const HVX_UVector*) i16);
      i16 += 64;
      const HVX_Vector vk16x0 = *((const HVX_Vector*) (w + 2176));
      const HVX_VectorPair vp16x0 = Q6_Wqf32_vmpy_VhfVhf(vi16x0, vk16x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp16x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp16x0));
      const HVX_Vector vi17x0 = *((const HVX_UVector*) i17);
      i17 += 64;
      const HVX_Vector vk17x0 = *((const HVX_Vector*) (w + 2304));
      const HVX_VectorPair vp17x0 = Q6_Wqf32_vmpy_VhfVhf(vi17x0, vk17x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp17x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp17x0));
      const HVX_Vector vi18x0 = *((const HVX_UVector*) i18);
      i18 += 64;
      const HVX_Vector vk18x0 = *((const HVX_Vector*) (w + 2432));
      const HVX_VectorPair vp18x0 = Q6_Wqf32_vmpy_VhfVhf(vi18x0, vk18x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp18x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp18x0));
      const HVX_Vector vi19x0 = *((const HVX_UVector*) i19);
      i19 += 64;
      const HVX_Vector vk19x0 = *((const HVX_Vector*) (w + 2560));
      const HVX_VectorPair vp19x0 = Q6_Wqf32_vmpy_VhfVhf(vi19x0, vk19x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp19x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp19x0));
      const HVX_Vector vi20x0 = *((const HVX_UVector*) i20);
      i20 += 64;
      const HVX_Vector vk20x0 = *((const HVX_Vector*) (w + 2688));
      const HVX_VectorPair vp20x0 = Q6_Wqf32_vmpy_VhfVhf(vi20x0, vk20x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp20x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp20x0));
      const HVX_Vector vi21x0 = *((const HVX_UVector*) i21);
      i21 += 64;
      const HVX_Vector vk21x0 = *((const HVX_Vector*) (w + 2816));
      const HVX_VectorPair vp21x0 = Q6_Wqf32_vmpy_VhfVhf(vi21x0, vk21x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp21x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp21x0));
      const HVX_Vector vi22x0 = *((const HVX_UVector*) i22);
      i22 += 64;
      const HVX_Vector vk22x0 = *((const HVX_Vector*) (w + 2944));
      const HVX_VectorPair vp22x0 = Q6_Wqf32_vmpy_VhfVhf(vi22x0, vk22x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp22x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp22x0));
      const HVX_Vector vi23x0 = *((const HVX_UVector*) i23);
      i23 += 64;
      const HVX_Vector vk23x0 = *((const HVX_Vector*) (w + 3072));
      const HVX_VectorPair vp23x0 = Q6_Wqf32_vmpy_VhfVhf(vi23x0, vk23x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp23x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp23x0));
      const HVX_Vector vi24x0 = *((const HVX_UVector*) i24);
      i24 += 64;
      const HVX_Vector vk24x0 = *((const HVX_Vector*) (w + 3200));
      const HVX_VectorPair vp24x0 = Q6_Wqf32_vmpy_VhfVhf(vi24x0, vk24x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp24x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp24x0));

      w += 64;


      HVX_Vector vout0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vacc0p0_hi, vacc0p0_lo));
      #if __HVX_ARCH__ < 81
        const HVX_VectorPred q_inf0 = Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(vout0, vexp_mask), vexp_mask);
        vout0 = Q6_V_vmux_QVV(q_inf0, Q6_V_vand_VV(vout0, vsign_exp_mask), vout0);
      #endif
      vout0 = Q6_Vhf_vmax_VhfVhf(vout0, vmin);
      vout0 = Q6_Vhf_vmin_VhfVhf(vout0, vmax);
      *((HVX_UVector*) output) = vout0;
      output += 64;
    }
    if XNN_UNLIKELY(c != 0) {
      const HVX_VectorPair vbias0 = Q6_Wqf32_vmpy_VhfVhf(*((const HVX_Vector*) w), vone);
      HVX_Vector vacc0p0_lo = Q6_V_lo_W(vbias0);
      HVX_Vector vacc0p0_hi = Q6_V_hi_W(vbias0);

      const HVX_Vector vi0x0 = *((const HVX_UVector*) i0);
      const HVX_Vector vk0x0 = *((const HVX_Vector*) (w + 128));
      const HVX_VectorPair vp0x0 = Q6_Wqf32_vmpy_VhfVhf(vi0x0, vk0x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp0x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp0x0));
      const HVX_Vector vi1x0 = *((const HVX_UVector*) i1);
      const HVX_Vector vk1x0 = *((const HVX_Vector*) (w + 256));
      const HVX_VectorPair vp1x0 = Q6_Wqf32_vmpy_VhfVhf(vi1x0, vk1x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp1x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp1x0));
      const HVX_Vector vi2x0 = *((const HVX_UVector*) i2);
      const HVX_Vector vk2x0 = *((const HVX_Vector*) (w + 384));
      const HVX_VectorPair vp2x0 = Q6_Wqf32_vmpy_VhfVhf(vi2x0, vk2x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp2x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp2x0));
      const HVX_Vector vi3x0 = *((const HVX_UVector*) i3);
      const HVX_Vector vk3x0 = *((const HVX_Vector*) (w + 512));
      const HVX_VectorPair vp3x0 = Q6_Wqf32_vmpy_VhfVhf(vi3x0, vk3x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp3x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp3x0));
      const HVX_Vector vi4x0 = *((const HVX_UVector*) i4);
      const HVX_Vector vk4x0 = *((const HVX_Vector*) (w + 640));
      const HVX_VectorPair vp4x0 = Q6_Wqf32_vmpy_VhfVhf(vi4x0, vk4x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp4x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp4x0));
      const HVX_Vector vi5x0 = *((const HVX_UVector*) i5);
      const HVX_Vector vk5x0 = *((const HVX_Vector*) (w + 768));
      const HVX_VectorPair vp5x0 = Q6_Wqf32_vmpy_VhfVhf(vi5x0, vk5x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp5x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp5x0));
      const HVX_Vector vi6x0 = *((const HVX_UVector*) i6);
      const HVX_Vector vk6x0 = *((const HVX_Vector*) (w + 896));
      const HVX_VectorPair vp6x0 = Q6_Wqf32_vmpy_VhfVhf(vi6x0, vk6x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp6x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp6x0));
      const HVX_Vector vi7x0 = *((const HVX_UVector*) i7);
      const HVX_Vector vk7x0 = *((const HVX_Vector*) (w + 1024));
      const HVX_VectorPair vp7x0 = Q6_Wqf32_vmpy_VhfVhf(vi7x0, vk7x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp7x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp7x0));
      const HVX_Vector vi8x0 = *((const HVX_UVector*) i8);
      const HVX_Vector vk8x0 = *((const HVX_Vector*) (w + 1152));
      const HVX_VectorPair vp8x0 = Q6_Wqf32_vmpy_VhfVhf(vi8x0, vk8x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp8x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp8x0));
      const HVX_Vector vi9x0 = *((const HVX_UVector*) i9);
      const HVX_Vector vk9x0 = *((const HVX_Vector*) (w + 1280));
      const HVX_VectorPair vp9x0 = Q6_Wqf32_vmpy_VhfVhf(vi9x0, vk9x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp9x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp9x0));
      const HVX_Vector vi10x0 = *((const HVX_UVector*) i10);
      const HVX_Vector vk10x0 = *((const HVX_Vector*) (w + 1408));
      const HVX_VectorPair vp10x0 = Q6_Wqf32_vmpy_VhfVhf(vi10x0, vk10x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp10x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp10x0));
      const HVX_Vector vi11x0 = *((const HVX_UVector*) i11);
      const HVX_Vector vk11x0 = *((const HVX_Vector*) (w + 1536));
      const HVX_VectorPair vp11x0 = Q6_Wqf32_vmpy_VhfVhf(vi11x0, vk11x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp11x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp11x0));
      const HVX_Vector vi12x0 = *((const HVX_UVector*) i12);
      const HVX_Vector vk12x0 = *((const HVX_Vector*) (w + 1664));
      const HVX_VectorPair vp12x0 = Q6_Wqf32_vmpy_VhfVhf(vi12x0, vk12x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp12x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp12x0));
      const HVX_Vector vi13x0 = *((const HVX_UVector*) i13);
      const HVX_Vector vk13x0 = *((const HVX_Vector*) (w + 1792));
      const HVX_VectorPair vp13x0 = Q6_Wqf32_vmpy_VhfVhf(vi13x0, vk13x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp13x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp13x0));
      const HVX_Vector vi14x0 = *((const HVX_UVector*) i14);
      const HVX_Vector vk14x0 = *((const HVX_Vector*) (w + 1920));
      const HVX_VectorPair vp14x0 = Q6_Wqf32_vmpy_VhfVhf(vi14x0, vk14x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp14x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp14x0));
      const HVX_Vector vi15x0 = *((const HVX_UVector*) i15);
      const HVX_Vector vk15x0 = *((const HVX_Vector*) (w + 2048));
      const HVX_VectorPair vp15x0 = Q6_Wqf32_vmpy_VhfVhf(vi15x0, vk15x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp15x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp15x0));
      const HVX_Vector vi16x0 = *((const HVX_UVector*) i16);
      const HVX_Vector vk16x0 = *((const HVX_Vector*) (w + 2176));
      const HVX_VectorPair vp16x0 = Q6_Wqf32_vmpy_VhfVhf(vi16x0, vk16x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp16x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp16x0));
      const HVX_Vector vi17x0 = *((const HVX_UVector*) i17);
      const HVX_Vector vk17x0 = *((const HVX_Vector*) (w + 2304));
      const HVX_VectorPair vp17x0 = Q6_Wqf32_vmpy_VhfVhf(vi17x0, vk17x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp17x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp17x0));
      const HVX_Vector vi18x0 = *((const HVX_UVector*) i18);
      const HVX_Vector vk18x0 = *((const HVX_Vector*) (w + 2432));
      const HVX_VectorPair vp18x0 = Q6_Wqf32_vmpy_VhfVhf(vi18x0, vk18x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp18x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp18x0));
      const HVX_Vector vi19x0 = *((const HVX_UVector*) i19);
      const HVX_Vector vk19x0 = *((const HVX_Vector*) (w + 2560));
      const HVX_VectorPair vp19x0 = Q6_Wqf32_vmpy_VhfVhf(vi19x0, vk19x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp19x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp19x0));
      const HVX_Vector vi20x0 = *((const HVX_UVector*) i20);
      const HVX_Vector vk20x0 = *((const HVX_Vector*) (w + 2688));
      const HVX_VectorPair vp20x0 = Q6_Wqf32_vmpy_VhfVhf(vi20x0, vk20x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp20x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp20x0));
      const HVX_Vector vi21x0 = *((const HVX_UVector*) i21);
      const HVX_Vector vk21x0 = *((const HVX_Vector*) (w + 2816));
      const HVX_VectorPair vp21x0 = Q6_Wqf32_vmpy_VhfVhf(vi21x0, vk21x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp21x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp21x0));
      const HVX_Vector vi22x0 = *((const HVX_UVector*) i22);
      const HVX_Vector vk22x0 = *((const HVX_Vector*) (w + 2944));
      const HVX_VectorPair vp22x0 = Q6_Wqf32_vmpy_VhfVhf(vi22x0, vk22x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp22x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp22x0));
      const HVX_Vector vi23x0 = *((const HVX_UVector*) i23);
      const HVX_Vector vk23x0 = *((const HVX_Vector*) (w + 3072));
      const HVX_VectorPair vp23x0 = Q6_Wqf32_vmpy_VhfVhf(vi23x0, vk23x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp23x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp23x0));
      const HVX_Vector vi24x0 = *((const HVX_UVector*) i24);
      const HVX_Vector vk24x0 = *((const HVX_Vector*) (w + 3200));
      const HVX_VectorPair vp24x0 = Q6_Wqf32_vmpy_VhfVhf(vi24x0, vk24x0);
      vacc0p0_lo = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_lo, Q6_V_lo_W(vp24x0));
      vacc0p0_hi = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0p0_hi, Q6_V_hi_W(vp24x0));


      HVX_Vector vout0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vacc0p0_hi, vacc0p0_lo));
      #if __HVX_ARCH__ < 81
        const HVX_VectorPred q_inf0 = Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(vout0, vexp_mask), vexp_mask);
        vout0 = Q6_V_vmux_QVV(q_inf0, Q6_V_vand_VV(vout0, vsign_exp_mask), vout0);
      #endif
      vout0 = Q6_Vhf_vmax_VhfVhf(vout0, vmin);
      vout0 = Q6_Vhf_vmin_VhfVhf(vout0, vmax);
      Q6_V_vstu_variable(output, c * sizeof(xnn_float16), vout0);
      output += c;
    }

    input_offset += input_pixel_stride;
    output = (xnn_float16*) ((uintptr_t) output + output_increment);
  } while (--output_width != 0);
}
