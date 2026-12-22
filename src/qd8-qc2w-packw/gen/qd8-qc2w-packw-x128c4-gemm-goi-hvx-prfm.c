// clang-format off
// Auto-generated file. Do not edit!
//   Template: src/x8-packw/c4-hvx-qc2w.c.in
//   Generator: tools/xngen
//
// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// 2 bit (qc2w) weight packing for Hexagon HVX (KR=4, NR=64 or 128).
// Each 4 byte KR block of 16 crumbs per row is transposed into 4 planes where
// byte j holds crumbs j, j+4, j+8, j+12:
//   out[j] = s[j] | s[j+4] << 2 | s[j+8] << 4 | s[j+12] << 6

#include <assert.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "src/xnnpack/common.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/packw.h"
#include "src/xnnpack/prefetch.h"
#include "src/xnnpack/simd/s32-hvx.h"
#include "src/xnnpack/unaligned.h"

XNN_INLINE static uint32_t safe_load_u32(
    const void* address, size_t n, size_t rem, uint8_t pad_value) {
  uint32_t value = (uint32_t) pad_value * 0x01010101U;
  assert(n + (rem != 0) <= sizeof(uint32_t));
  const uint8_t* bytes = (const uint8_t*) address;
  for (size_t i = 0; i < n; ++i) {
    ((uint8_t*) &value)[i] = bytes[i];
  }
  if (rem != 0) {
    ((uint8_t*) &value)[n] = (uint8_t) (bytes[n] & ((1u << (rem * 2)) - 1));
  }
  return value;
}

// Transpose 4x4 2-bit crumbs within each 32-bit lane using two delta swaps.
// vmpyi(vt, 0x41) computes vt ^ (vt << 6) since vt bits (0x00CC) are disjoint
// from vt << 6 (0x3300); likewise vmpyi(vt, 0x1001) computes vt ^ (vt << 12).
XNN_INLINE static HVX_Vector xnn_packed2planar_u32_hvx(
    HVX_Vector vx, HVX_Vector vmask6, HVX_Vector vmask12) {
  HVX_Vector vt = Q6_V_vand_VV(Q6_V_vxor_VV(vx, Q6_Vuw_vlsr_VuwR(vx, 6)), vmask6);
  vx = Q6_V_vxor_VV(vx, Q6_Vh_vmpyi_VhRb(vt, 0x41414141));
  vt = Q6_V_vand_VV(Q6_V_vxor_VV(vx, Q6_Vuw_vlsr_VuwR(vx, 12)), vmask12);
  vx = Q6_V_vxor_VV(vx, Q6_Vw_vmpyi_VwRh(vt, 0x10011001));
  return vx;
}


// Pack one 32-row x 128-byte (32 KR blocks) tile and accumulate crumb sums.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static HVX_Vector pack_block_32x128(
    const uint8_t* restrict wr,
    size_t row_stride,
    uint8_t* restrict out_t,
    HVX_Vector vacc) {
  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector v0xAA = Q6_Vb_vsplat_R((int8_t) 0xAA);
  const HVX_Vector vmask6 = Q6_V_vsplat_R(0x00CC00CC);
  const HVX_Vector vmask12 = Q6_V_vsplat_R(0x0000F0F0);

  XNN_ALIGN(128) HVX_Vector top[16];
  {
    const HVX_Vector r_0 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_0 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_0, v0xAA), vmask6, vmask12);
    const HVX_Vector r_1 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_1 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_1, v0xAA), vmask6, vmask12);
    const HVX_Vector r_2 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_2 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_2, v0xAA), vmask6, vmask12);
    const HVX_Vector r_3 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_3 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_3, v0xAA), vmask6, vmask12);
    const HVX_Vector r_4 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_4 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_4, v0xAA), vmask6, vmask12);
    const HVX_Vector r_5 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_5 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_5, v0xAA), vmask6, vmask12);
    const HVX_Vector r_6 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_6 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_6, v0xAA), vmask6, vmask12);
    const HVX_Vector r_7 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_7 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_7, v0xAA), vmask6, vmask12);
    const HVX_Vector r_8 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_8 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_8, v0xAA), vmask6, vmask12);
    const HVX_Vector r_9 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_9 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_9, v0xAA), vmask6, vmask12);
    const HVX_Vector r_10 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_10 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_10, v0xAA), vmask6, vmask12);
    const HVX_Vector r_11 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_11 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_11, v0xAA), vmask6, vmask12);
    const HVX_Vector r_12 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_12 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_12, v0xAA), vmask6, vmask12);
    const HVX_Vector r_13 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_13 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_13, v0xAA), vmask6, vmask12);
    const HVX_Vector r_14 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_14 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_14, v0xAA), vmask6, vmask12);
    const HVX_Vector r_15 = *((const HVX_UVector*) wr);
    wr += row_stride;
    const HVX_Vector v5_15 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_15, v0xAA), vmask6, vmask12);

    const HVX_VectorPair v4_0 =
        Q6_W_vshuff_VVR(v5_1, v5_0, -4);
    const HVX_VectorPair v4_1 =
        Q6_W_vshuff_VVR(v5_3, v5_2, -4);
    const HVX_VectorPair v4_2 =
        Q6_W_vshuff_VVR(v5_5, v5_4, -4);
    const HVX_VectorPair v4_3 =
        Q6_W_vshuff_VVR(v5_7, v5_6, -4);
    const HVX_VectorPair v4_4 =
        Q6_W_vshuff_VVR(v5_9, v5_8, -4);
    const HVX_VectorPair v4_5 =
        Q6_W_vshuff_VVR(v5_11, v5_10, -4);
    const HVX_VectorPair v4_6 =
        Q6_W_vshuff_VVR(v5_13, v5_12, -4);
    const HVX_VectorPair v4_7 =
        Q6_W_vshuff_VVR(v5_15, v5_14, -4);

    const HVX_VectorPair v3_0 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v4_1), Q6_V_lo_W(v4_0), -8);
    const HVX_VectorPair v3_1 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v4_1), Q6_V_hi_W(v4_0), -8);
    const HVX_VectorPair v3_2 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v4_3), Q6_V_lo_W(v4_2), -8);
    const HVX_VectorPair v3_3 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v4_3), Q6_V_hi_W(v4_2), -8);
    const HVX_VectorPair v3_4 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v4_5), Q6_V_lo_W(v4_4), -8);
    const HVX_VectorPair v3_5 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v4_5), Q6_V_hi_W(v4_4), -8);
    const HVX_VectorPair v3_6 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v4_7), Q6_V_lo_W(v4_6), -8);
    const HVX_VectorPair v3_7 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v4_7), Q6_V_hi_W(v4_6), -8);

    const HVX_VectorPair v2_0 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v3_2), Q6_V_lo_W(v3_0), -16);
    const HVX_VectorPair v2_1 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v3_2), Q6_V_hi_W(v3_0), -16);
    const HVX_VectorPair v2_2 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v3_3), Q6_V_lo_W(v3_1), -16);
    const HVX_VectorPair v2_3 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v3_3), Q6_V_hi_W(v3_1), -16);
    const HVX_VectorPair v2_4 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v3_6), Q6_V_lo_W(v3_4), -16);
    const HVX_VectorPair v2_5 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v3_6), Q6_V_hi_W(v3_4), -16);
    const HVX_VectorPair v2_6 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v3_7), Q6_V_lo_W(v3_5), -16);
    const HVX_VectorPair v2_7 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v3_7), Q6_V_hi_W(v3_5), -16);

    const HVX_VectorPair v1_0 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v2_4), Q6_V_lo_W(v2_0), -32);
    const HVX_VectorPair v1_1 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v2_4), Q6_V_hi_W(v2_0), -32);
    const HVX_VectorPair v1_2 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v2_5), Q6_V_lo_W(v2_1), -32);
    const HVX_VectorPair v1_3 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v2_5), Q6_V_hi_W(v2_1), -32);
    const HVX_VectorPair v1_4 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v2_6), Q6_V_lo_W(v2_2), -32);
    const HVX_VectorPair v1_5 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v2_6), Q6_V_hi_W(v2_2), -32);
    const HVX_VectorPair v1_6 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v2_7), Q6_V_lo_W(v2_3), -32);
    const HVX_VectorPair v1_7 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v2_7), Q6_V_hi_W(v2_3), -32);

    top[0] = Q6_V_lo_W(v1_0);
    top[1] = Q6_V_hi_W(v1_0);
    top[2] = Q6_V_lo_W(v1_1);
    top[3] = Q6_V_hi_W(v1_1);
    top[4] = Q6_V_lo_W(v1_2);
    top[5] = Q6_V_hi_W(v1_2);
    top[6] = Q6_V_lo_W(v1_3);
    top[7] = Q6_V_hi_W(v1_3);
    top[8] = Q6_V_lo_W(v1_4);
    top[9] = Q6_V_hi_W(v1_4);
    top[10] = Q6_V_lo_W(v1_5);
    top[11] = Q6_V_hi_W(v1_5);
    top[12] = Q6_V_lo_W(v1_6);
    top[13] = Q6_V_hi_W(v1_6);
    top[14] = Q6_V_lo_W(v1_7);
    top[15] = Q6_V_hi_W(v1_7);
  }

  const HVX_Vector rb_0 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_0 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_0, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_1 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_1 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_1, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_2 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_2 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_2, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_3 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_3 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_3, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_4 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_4 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_4, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_5 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_5 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_5, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_6 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_6 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_6, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_7 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_7 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_7, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_8 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_8 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_8, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_9 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_9 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_9, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_10 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_10 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_10, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_11 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_11 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_11, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_12 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_12 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_12, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_13 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_13 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_13, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_14 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_14 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_14, v0xAA), vmask6, vmask12);
  const HVX_Vector rb_15 = *((const HVX_UVector*) wr);
  wr += row_stride;
  const HVX_Vector vb5_15 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_15, v0xAA), vmask6, vmask12);

  const HVX_VectorPair vb4_0 =
      Q6_W_vshuff_VVR(vb5_1, vb5_0, -4);
  const HVX_VectorPair vb4_1 =
      Q6_W_vshuff_VVR(vb5_3, vb5_2, -4);
  const HVX_VectorPair vb4_2 =
      Q6_W_vshuff_VVR(vb5_5, vb5_4, -4);
  const HVX_VectorPair vb4_3 =
      Q6_W_vshuff_VVR(vb5_7, vb5_6, -4);
  const HVX_VectorPair vb4_4 =
      Q6_W_vshuff_VVR(vb5_9, vb5_8, -4);
  const HVX_VectorPair vb4_5 =
      Q6_W_vshuff_VVR(vb5_11, vb5_10, -4);
  const HVX_VectorPair vb4_6 =
      Q6_W_vshuff_VVR(vb5_13, vb5_12, -4);
  const HVX_VectorPair vb4_7 =
      Q6_W_vshuff_VVR(vb5_15, vb5_14, -4);

  const HVX_VectorPair vb3_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb4_1), Q6_V_lo_W(vb4_0), -8);
  const HVX_VectorPair vb3_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb4_1), Q6_V_hi_W(vb4_0), -8);
  const HVX_VectorPair vb3_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb4_3), Q6_V_lo_W(vb4_2), -8);
  const HVX_VectorPair vb3_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb4_3), Q6_V_hi_W(vb4_2), -8);
  const HVX_VectorPair vb3_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb4_5), Q6_V_lo_W(vb4_4), -8);
  const HVX_VectorPair vb3_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb4_5), Q6_V_hi_W(vb4_4), -8);
  const HVX_VectorPair vb3_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb4_7), Q6_V_lo_W(vb4_6), -8);
  const HVX_VectorPair vb3_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb4_7), Q6_V_hi_W(vb4_6), -8);

  const HVX_VectorPair vb2_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb3_2), Q6_V_lo_W(vb3_0), -16);
  const HVX_VectorPair vb2_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb3_2), Q6_V_hi_W(vb3_0), -16);
  const HVX_VectorPair vb2_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb3_3), Q6_V_lo_W(vb3_1), -16);
  const HVX_VectorPair vb2_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb3_3), Q6_V_hi_W(vb3_1), -16);
  const HVX_VectorPair vb2_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb3_6), Q6_V_lo_W(vb3_4), -16);
  const HVX_VectorPair vb2_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb3_6), Q6_V_hi_W(vb3_4), -16);
  const HVX_VectorPair vb2_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb3_7), Q6_V_lo_W(vb3_5), -16);
  const HVX_VectorPair vb2_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb3_7), Q6_V_hi_W(vb3_5), -16);

  const HVX_VectorPair vb1_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb2_4), Q6_V_lo_W(vb2_0), -32);
  const HVX_VectorPair vb1_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb2_4), Q6_V_hi_W(vb2_0), -32);
  const HVX_VectorPair vb1_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb2_5), Q6_V_lo_W(vb2_1), -32);
  const HVX_VectorPair vb1_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb2_5), Q6_V_hi_W(vb2_1), -32);
  const HVX_VectorPair vb1_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb2_6), Q6_V_lo_W(vb2_2), -32);
  const HVX_VectorPair vb1_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb2_6), Q6_V_hi_W(vb2_2), -32);
  const HVX_VectorPair vb1_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb2_7), Q6_V_lo_W(vb2_3), -32);
  const HVX_VectorPair vb1_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb2_7), Q6_V_hi_W(vb2_3), -32);

  HVX_Vector vh_all = vzero;
  HVX_Vector vh_hi = vzero;
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_0),
        top[0], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 0)) = vt_lo;
    *((HVX_UVector*) (out_t + 512)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_0),
        top[1], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 1024)) = vt_lo;
    *((HVX_UVector*) (out_t + 1536)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_1),
        top[2], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 2048)) = vt_lo;
    *((HVX_UVector*) (out_t + 2560)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_1),
        top[3], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 3072)) = vt_lo;
    *((HVX_UVector*) (out_t + 3584)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_2),
        top[4], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 4096)) = vt_lo;
    *((HVX_UVector*) (out_t + 4608)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_2),
        top[5], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 5120)) = vt_lo;
    *((HVX_UVector*) (out_t + 5632)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_3),
        top[6], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 6144)) = vt_lo;
    *((HVX_UVector*) (out_t + 6656)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_3),
        top[7], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 7168)) = vt_lo;
    *((HVX_UVector*) (out_t + 7680)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_4),
        top[8], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 8192)) = vt_lo;
    *((HVX_UVector*) (out_t + 8704)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_4),
        top[9], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 9216)) = vt_lo;
    *((HVX_UVector*) (out_t + 9728)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_5),
        top[10], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 10240)) = vt_lo;
    *((HVX_UVector*) (out_t + 10752)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_5),
        top[11], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 11264)) = vt_lo;
    *((HVX_UVector*) (out_t + 11776)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_6),
        top[12], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 12288)) = vt_lo;
    *((HVX_UVector*) (out_t + 12800)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_6),
        top[13], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 13312)) = vt_lo;
    *((HVX_UVector*) (out_t + 13824)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_7),
        top[14], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 14336)) = vt_lo;
    *((HVX_UVector*) (out_t + 14848)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_7),
        top[15], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 15360)) = vt_lo;
    *((HVX_UVector*) (out_t + 15872)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  return Q6_Vw_vdmpyacc_VwVhRb(vacc, Q6_Vh_vadd_VhVh(vh_all, vh_hi), 0x01010101);
}

// Pack one partial (1..31 rows) x 128-byte tile and accumulate crumb sums.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static HVX_Vector pack_block_partial_k128(
    const uint8_t* restrict wr,
    size_t row_stride,
    size_t tile_n,
    uint8_t* restrict out_t,
    HVX_Vector vacc) {
  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector v0xAA = Q6_Vb_vsplat_R((int8_t) 0xAA);
  const HVX_Vector vmask6 = Q6_V_vsplat_R(0x00CC00CC);
  const HVX_Vector vmask12 = Q6_V_vsplat_R(0x0000F0F0);

  XNN_ALIGN(128) HVX_Vector top[16];
  {
    HVX_Vector r_0 = vzero;
    if (0 < tile_n) {
      r_0 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_0 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_0, v0xAA), vmask6, vmask12);
    HVX_Vector r_1 = vzero;
    if (1 < tile_n) {
      r_1 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_1 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_1, v0xAA), vmask6, vmask12);
    HVX_Vector r_2 = vzero;
    if (2 < tile_n) {
      r_2 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_2 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_2, v0xAA), vmask6, vmask12);
    HVX_Vector r_3 = vzero;
    if (3 < tile_n) {
      r_3 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_3 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_3, v0xAA), vmask6, vmask12);
    HVX_Vector r_4 = vzero;
    if (4 < tile_n) {
      r_4 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_4 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_4, v0xAA), vmask6, vmask12);
    HVX_Vector r_5 = vzero;
    if (5 < tile_n) {
      r_5 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_5 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_5, v0xAA), vmask6, vmask12);
    HVX_Vector r_6 = vzero;
    if (6 < tile_n) {
      r_6 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_6 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_6, v0xAA), vmask6, vmask12);
    HVX_Vector r_7 = vzero;
    if (7 < tile_n) {
      r_7 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_7 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_7, v0xAA), vmask6, vmask12);
    HVX_Vector r_8 = vzero;
    if (8 < tile_n) {
      r_8 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_8 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_8, v0xAA), vmask6, vmask12);
    HVX_Vector r_9 = vzero;
    if (9 < tile_n) {
      r_9 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_9 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_9, v0xAA), vmask6, vmask12);
    HVX_Vector r_10 = vzero;
    if (10 < tile_n) {
      r_10 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_10 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_10, v0xAA), vmask6, vmask12);
    HVX_Vector r_11 = vzero;
    if (11 < tile_n) {
      r_11 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_11 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_11, v0xAA), vmask6, vmask12);
    HVX_Vector r_12 = vzero;
    if (12 < tile_n) {
      r_12 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_12 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_12, v0xAA), vmask6, vmask12);
    HVX_Vector r_13 = vzero;
    if (13 < tile_n) {
      r_13 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_13 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_13, v0xAA), vmask6, vmask12);
    HVX_Vector r_14 = vzero;
    if (14 < tile_n) {
      r_14 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_14 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_14, v0xAA), vmask6, vmask12);
    HVX_Vector r_15 = vzero;
    if (15 < tile_n) {
      r_15 = *((const HVX_UVector*) wr);
      wr += row_stride;
    }
    const HVX_Vector v5_15 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(r_15, v0xAA), vmask6, vmask12);

    const HVX_VectorPair v4_0 =
        Q6_W_vshuff_VVR(v5_1, v5_0, -4);
    const HVX_VectorPair v4_1 =
        Q6_W_vshuff_VVR(v5_3, v5_2, -4);
    const HVX_VectorPair v4_2 =
        Q6_W_vshuff_VVR(v5_5, v5_4, -4);
    const HVX_VectorPair v4_3 =
        Q6_W_vshuff_VVR(v5_7, v5_6, -4);
    const HVX_VectorPair v4_4 =
        Q6_W_vshuff_VVR(v5_9, v5_8, -4);
    const HVX_VectorPair v4_5 =
        Q6_W_vshuff_VVR(v5_11, v5_10, -4);
    const HVX_VectorPair v4_6 =
        Q6_W_vshuff_VVR(v5_13, v5_12, -4);
    const HVX_VectorPair v4_7 =
        Q6_W_vshuff_VVR(v5_15, v5_14, -4);

    const HVX_VectorPair v3_0 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v4_1), Q6_V_lo_W(v4_0), -8);
    const HVX_VectorPair v3_1 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v4_1), Q6_V_hi_W(v4_0), -8);
    const HVX_VectorPair v3_2 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v4_3), Q6_V_lo_W(v4_2), -8);
    const HVX_VectorPair v3_3 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v4_3), Q6_V_hi_W(v4_2), -8);
    const HVX_VectorPair v3_4 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v4_5), Q6_V_lo_W(v4_4), -8);
    const HVX_VectorPair v3_5 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v4_5), Q6_V_hi_W(v4_4), -8);
    const HVX_VectorPair v3_6 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v4_7), Q6_V_lo_W(v4_6), -8);
    const HVX_VectorPair v3_7 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v4_7), Q6_V_hi_W(v4_6), -8);

    const HVX_VectorPair v2_0 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v3_2), Q6_V_lo_W(v3_0), -16);
    const HVX_VectorPair v2_1 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v3_2), Q6_V_hi_W(v3_0), -16);
    const HVX_VectorPair v2_2 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v3_3), Q6_V_lo_W(v3_1), -16);
    const HVX_VectorPair v2_3 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v3_3), Q6_V_hi_W(v3_1), -16);
    const HVX_VectorPair v2_4 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v3_6), Q6_V_lo_W(v3_4), -16);
    const HVX_VectorPair v2_5 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v3_6), Q6_V_hi_W(v3_4), -16);
    const HVX_VectorPair v2_6 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v3_7), Q6_V_lo_W(v3_5), -16);
    const HVX_VectorPair v2_7 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v3_7), Q6_V_hi_W(v3_5), -16);

    const HVX_VectorPair v1_0 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v2_4), Q6_V_lo_W(v2_0), -32);
    const HVX_VectorPair v1_1 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v2_4), Q6_V_hi_W(v2_0), -32);
    const HVX_VectorPair v1_2 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v2_5), Q6_V_lo_W(v2_1), -32);
    const HVX_VectorPair v1_3 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v2_5), Q6_V_hi_W(v2_1), -32);
    const HVX_VectorPair v1_4 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v2_6), Q6_V_lo_W(v2_2), -32);
    const HVX_VectorPair v1_5 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v2_6), Q6_V_hi_W(v2_2), -32);
    const HVX_VectorPair v1_6 = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v2_7), Q6_V_lo_W(v2_3), -32);
    const HVX_VectorPair v1_7 = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v2_7), Q6_V_hi_W(v2_3), -32);

    top[0] = Q6_V_lo_W(v1_0);
    top[1] = Q6_V_hi_W(v1_0);
    top[2] = Q6_V_lo_W(v1_1);
    top[3] = Q6_V_hi_W(v1_1);
    top[4] = Q6_V_lo_W(v1_2);
    top[5] = Q6_V_hi_W(v1_2);
    top[6] = Q6_V_lo_W(v1_3);
    top[7] = Q6_V_hi_W(v1_3);
    top[8] = Q6_V_lo_W(v1_4);
    top[9] = Q6_V_hi_W(v1_4);
    top[10] = Q6_V_lo_W(v1_5);
    top[11] = Q6_V_hi_W(v1_5);
    top[12] = Q6_V_lo_W(v1_6);
    top[13] = Q6_V_hi_W(v1_6);
    top[14] = Q6_V_lo_W(v1_7);
    top[15] = Q6_V_hi_W(v1_7);
  }

  HVX_Vector rb_0 = vzero;
  if (16 < tile_n) {
    rb_0 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_0 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_0, v0xAA), vmask6, vmask12);
  HVX_Vector rb_1 = vzero;
  if (17 < tile_n) {
    rb_1 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_1 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_1, v0xAA), vmask6, vmask12);
  HVX_Vector rb_2 = vzero;
  if (18 < tile_n) {
    rb_2 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_2 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_2, v0xAA), vmask6, vmask12);
  HVX_Vector rb_3 = vzero;
  if (19 < tile_n) {
    rb_3 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_3 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_3, v0xAA), vmask6, vmask12);
  HVX_Vector rb_4 = vzero;
  if (20 < tile_n) {
    rb_4 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_4 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_4, v0xAA), vmask6, vmask12);
  HVX_Vector rb_5 = vzero;
  if (21 < tile_n) {
    rb_5 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_5 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_5, v0xAA), vmask6, vmask12);
  HVX_Vector rb_6 = vzero;
  if (22 < tile_n) {
    rb_6 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_6 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_6, v0xAA), vmask6, vmask12);
  HVX_Vector rb_7 = vzero;
  if (23 < tile_n) {
    rb_7 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_7 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_7, v0xAA), vmask6, vmask12);
  HVX_Vector rb_8 = vzero;
  if (24 < tile_n) {
    rb_8 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_8 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_8, v0xAA), vmask6, vmask12);
  HVX_Vector rb_9 = vzero;
  if (25 < tile_n) {
    rb_9 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_9 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_9, v0xAA), vmask6, vmask12);
  HVX_Vector rb_10 = vzero;
  if (26 < tile_n) {
    rb_10 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_10 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_10, v0xAA), vmask6, vmask12);
  HVX_Vector rb_11 = vzero;
  if (27 < tile_n) {
    rb_11 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_11 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_11, v0xAA), vmask6, vmask12);
  HVX_Vector rb_12 = vzero;
  if (28 < tile_n) {
    rb_12 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_12 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_12, v0xAA), vmask6, vmask12);
  HVX_Vector rb_13 = vzero;
  if (29 < tile_n) {
    rb_13 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_13 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_13, v0xAA), vmask6, vmask12);
  HVX_Vector rb_14 = vzero;
  if (30 < tile_n) {
    rb_14 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_14 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_14, v0xAA), vmask6, vmask12);
  HVX_Vector rb_15 = vzero;
  if (31 < tile_n) {
    rb_15 = *((const HVX_UVector*) wr);
    wr += row_stride;
  }
  const HVX_Vector vb5_15 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(rb_15, v0xAA), vmask6, vmask12);

  const HVX_VectorPair vb4_0 =
      Q6_W_vshuff_VVR(vb5_1, vb5_0, -4);
  const HVX_VectorPair vb4_1 =
      Q6_W_vshuff_VVR(vb5_3, vb5_2, -4);
  const HVX_VectorPair vb4_2 =
      Q6_W_vshuff_VVR(vb5_5, vb5_4, -4);
  const HVX_VectorPair vb4_3 =
      Q6_W_vshuff_VVR(vb5_7, vb5_6, -4);
  const HVX_VectorPair vb4_4 =
      Q6_W_vshuff_VVR(vb5_9, vb5_8, -4);
  const HVX_VectorPair vb4_5 =
      Q6_W_vshuff_VVR(vb5_11, vb5_10, -4);
  const HVX_VectorPair vb4_6 =
      Q6_W_vshuff_VVR(vb5_13, vb5_12, -4);
  const HVX_VectorPair vb4_7 =
      Q6_W_vshuff_VVR(vb5_15, vb5_14, -4);

  const HVX_VectorPair vb3_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb4_1), Q6_V_lo_W(vb4_0), -8);
  const HVX_VectorPair vb3_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb4_1), Q6_V_hi_W(vb4_0), -8);
  const HVX_VectorPair vb3_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb4_3), Q6_V_lo_W(vb4_2), -8);
  const HVX_VectorPair vb3_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb4_3), Q6_V_hi_W(vb4_2), -8);
  const HVX_VectorPair vb3_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb4_5), Q6_V_lo_W(vb4_4), -8);
  const HVX_VectorPair vb3_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb4_5), Q6_V_hi_W(vb4_4), -8);
  const HVX_VectorPair vb3_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb4_7), Q6_V_lo_W(vb4_6), -8);
  const HVX_VectorPair vb3_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb4_7), Q6_V_hi_W(vb4_6), -8);

  const HVX_VectorPair vb2_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb3_2), Q6_V_lo_W(vb3_0), -16);
  const HVX_VectorPair vb2_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb3_2), Q6_V_hi_W(vb3_0), -16);
  const HVX_VectorPair vb2_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb3_3), Q6_V_lo_W(vb3_1), -16);
  const HVX_VectorPair vb2_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb3_3), Q6_V_hi_W(vb3_1), -16);
  const HVX_VectorPair vb2_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb3_6), Q6_V_lo_W(vb3_4), -16);
  const HVX_VectorPair vb2_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb3_6), Q6_V_hi_W(vb3_4), -16);
  const HVX_VectorPair vb2_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb3_7), Q6_V_lo_W(vb3_5), -16);
  const HVX_VectorPair vb2_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb3_7), Q6_V_hi_W(vb3_5), -16);

  const HVX_VectorPair vb1_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb2_4), Q6_V_lo_W(vb2_0), -32);
  const HVX_VectorPair vb1_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb2_4), Q6_V_hi_W(vb2_0), -32);
  const HVX_VectorPair vb1_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb2_5), Q6_V_lo_W(vb2_1), -32);
  const HVX_VectorPair vb1_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb2_5), Q6_V_hi_W(vb2_1), -32);
  const HVX_VectorPair vb1_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb2_6), Q6_V_lo_W(vb2_2), -32);
  const HVX_VectorPair vb1_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb2_6), Q6_V_hi_W(vb2_2), -32);
  const HVX_VectorPair vb1_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(vb2_7), Q6_V_lo_W(vb2_3), -32);
  const HVX_VectorPair vb1_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(vb2_7), Q6_V_hi_W(vb2_3), -32);

  HVX_Vector vh_all = vzero;
  HVX_Vector vh_hi = vzero;
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_0),
        top[0], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 0)) = vt_lo;
    *((HVX_UVector*) (out_t + 512)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_0),
        top[1], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 1024)) = vt_lo;
    *((HVX_UVector*) (out_t + 1536)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_1),
        top[2], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 2048)) = vt_lo;
    *((HVX_UVector*) (out_t + 2560)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_1),
        top[3], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 3072)) = vt_lo;
    *((HVX_UVector*) (out_t + 3584)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_2),
        top[4], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 4096)) = vt_lo;
    *((HVX_UVector*) (out_t + 4608)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_2),
        top[5], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 5120)) = vt_lo;
    *((HVX_UVector*) (out_t + 5632)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_3),
        top[6], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 6144)) = vt_lo;
    *((HVX_UVector*) (out_t + 6656)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_3),
        top[7], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 7168)) = vt_lo;
    *((HVX_UVector*) (out_t + 7680)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_4),
        top[8], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 8192)) = vt_lo;
    *((HVX_UVector*) (out_t + 8704)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_4),
        top[9], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 9216)) = vt_lo;
    *((HVX_UVector*) (out_t + 9728)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_5),
        top[10], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 10240)) = vt_lo;
    *((HVX_UVector*) (out_t + 10752)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_5),
        top[11], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 11264)) = vt_lo;
    *((HVX_UVector*) (out_t + 11776)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_6),
        top[12], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 12288)) = vt_lo;
    *((HVX_UVector*) (out_t + 12800)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_6),
        top[13], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 13312)) = vt_lo;
    *((HVX_UVector*) (out_t + 13824)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(vb1_7),
        top[14], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 14336)) = vt_lo;
    *((HVX_UVector*) (out_t + 14848)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(vb1_7),
        top[15], -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 15360)) = vt_lo;
    *((HVX_UVector*) (out_t + 15872)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  return Q6_Vw_vdmpyacc_VwVhRb(vacc, Q6_Vh_vadd_VhVh(vh_all, vh_hi), 0x01010101);
}

// Pack one 32-row x 64-byte (16 KR blocks) tile; caller guarantees 128 readable
// bytes from every row pointer.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static HVX_Vector pack_block_32x64(
    const uint8_t* restrict wr,
    size_t row_stride,
    uint8_t* restrict out_t,
    HVX_Vector vacc) {
  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector v0xAA = Q6_Vb_vsplat_R((int8_t) 0xAA);
  const HVX_Vector vmask6 = Q6_V_vsplat_R(0x00CC00CC);
  const HVX_Vector vmask12 = Q6_V_vsplat_R(0x0000F0F0);

  const uint8_t* restrict wr_hi = wr + 16 * row_stride;
  const HVX_Vector r_lo_0 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_0 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_0 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_0, r_lo_0, -64));
  const HVX_Vector v5_0 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_0, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_1 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_1 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_1 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_1, r_lo_1, -64));
  const HVX_Vector v5_1 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_1, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_2 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_2 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_2 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_2, r_lo_2, -64));
  const HVX_Vector v5_2 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_2, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_3 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_3 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_3 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_3, r_lo_3, -64));
  const HVX_Vector v5_3 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_3, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_4 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_4 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_4 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_4, r_lo_4, -64));
  const HVX_Vector v5_4 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_4, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_5 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_5 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_5 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_5, r_lo_5, -64));
  const HVX_Vector v5_5 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_5, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_6 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_6 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_6 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_6, r_lo_6, -64));
  const HVX_Vector v5_6 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_6, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_7 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_7 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_7 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_7, r_lo_7, -64));
  const HVX_Vector v5_7 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_7, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_8 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_8 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_8 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_8, r_lo_8, -64));
  const HVX_Vector v5_8 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_8, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_9 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_9 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_9 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_9, r_lo_9, -64));
  const HVX_Vector v5_9 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_9, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_10 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_10 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_10 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_10, r_lo_10, -64));
  const HVX_Vector v5_10 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_10, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_11 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_11 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_11 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_11, r_lo_11, -64));
  const HVX_Vector v5_11 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_11, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_12 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_12 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_12 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_12, r_lo_12, -64));
  const HVX_Vector v5_12 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_12, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_13 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_13 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_13 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_13, r_lo_13, -64));
  const HVX_Vector v5_13 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_13, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_14 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_14 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_14 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_14, r_lo_14, -64));
  const HVX_Vector v5_14 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_14, v0xAA), vmask6, vmask12);
  const HVX_Vector r_lo_15 = *((const HVX_UVector*) wr);
  const HVX_Vector r_hi_15 = *((const HVX_UVector*) wr_hi);
  wr += row_stride;
  wr_hi += row_stride;
  const HVX_Vector p_15 =
      Q6_V_lo_W(Q6_W_vshuff_VVR(r_hi_15, r_lo_15, -64));
  const HVX_Vector v5_15 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_15, v0xAA), vmask6, vmask12);

  const HVX_VectorPair v4_0 =
      Q6_W_vshuff_VVR(v5_1, v5_0, -4);
  const HVX_VectorPair v4_1 =
      Q6_W_vshuff_VVR(v5_3, v5_2, -4);
  const HVX_VectorPair v4_2 =
      Q6_W_vshuff_VVR(v5_5, v5_4, -4);
  const HVX_VectorPair v4_3 =
      Q6_W_vshuff_VVR(v5_7, v5_6, -4);
  const HVX_VectorPair v4_4 =
      Q6_W_vshuff_VVR(v5_9, v5_8, -4);
  const HVX_VectorPair v4_5 =
      Q6_W_vshuff_VVR(v5_11, v5_10, -4);
  const HVX_VectorPair v4_6 =
      Q6_W_vshuff_VVR(v5_13, v5_12, -4);
  const HVX_VectorPair v4_7 =
      Q6_W_vshuff_VVR(v5_15, v5_14, -4);

  const HVX_VectorPair v3_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v4_1), Q6_V_lo_W(v4_0), -8);
  const HVX_VectorPair v3_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v4_1), Q6_V_hi_W(v4_0), -8);
  const HVX_VectorPair v3_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v4_3), Q6_V_lo_W(v4_2), -8);
  const HVX_VectorPair v3_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v4_3), Q6_V_hi_W(v4_2), -8);
  const HVX_VectorPair v3_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v4_5), Q6_V_lo_W(v4_4), -8);
  const HVX_VectorPair v3_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v4_5), Q6_V_hi_W(v4_4), -8);
  const HVX_VectorPair v3_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v4_7), Q6_V_lo_W(v4_6), -8);
  const HVX_VectorPair v3_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v4_7), Q6_V_hi_W(v4_6), -8);

  const HVX_VectorPair v2_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v3_2), Q6_V_lo_W(v3_0), -16);
  const HVX_VectorPair v2_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v3_2), Q6_V_hi_W(v3_0), -16);
  const HVX_VectorPair v2_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v3_3), Q6_V_lo_W(v3_1), -16);
  const HVX_VectorPair v2_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v3_3), Q6_V_hi_W(v3_1), -16);
  const HVX_VectorPair v2_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v3_6), Q6_V_lo_W(v3_4), -16);
  const HVX_VectorPair v2_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v3_6), Q6_V_hi_W(v3_4), -16);
  const HVX_VectorPair v2_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v3_7), Q6_V_lo_W(v3_5), -16);
  const HVX_VectorPair v2_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v3_7), Q6_V_hi_W(v3_5), -16);

  const HVX_VectorPair v1_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v2_4), Q6_V_lo_W(v2_0), -32);
  const HVX_VectorPair v1_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v2_4), Q6_V_hi_W(v2_0), -32);
  const HVX_VectorPair v1_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v2_5), Q6_V_lo_W(v2_1), -32);
  const HVX_VectorPair v1_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v2_5), Q6_V_hi_W(v2_1), -32);
  const HVX_VectorPair v1_4 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v2_6), Q6_V_lo_W(v2_2), -32);
  const HVX_VectorPair v1_5 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v2_6), Q6_V_hi_W(v2_2), -32);
  const HVX_VectorPair v1_6 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(v2_7), Q6_V_lo_W(v2_3), -32);
  const HVX_VectorPair v1_7 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(v2_7), Q6_V_hi_W(v2_3), -32);

  HVX_Vector vh_all = vzero;
  HVX_Vector vh_hi = vzero;
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v1_4),
        Q6_V_lo_W(v1_0), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 0)) = vt_lo;
    *((HVX_UVector*) (out_t + 512)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v1_4),
        Q6_V_hi_W(v1_0), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 1024)) = vt_lo;
    *((HVX_UVector*) (out_t + 1536)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v1_5),
        Q6_V_lo_W(v1_1), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 2048)) = vt_lo;
    *((HVX_UVector*) (out_t + 2560)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v1_5),
        Q6_V_hi_W(v1_1), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 3072)) = vt_lo;
    *((HVX_UVector*) (out_t + 3584)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v1_6),
        Q6_V_lo_W(v1_2), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 4096)) = vt_lo;
    *((HVX_UVector*) (out_t + 4608)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v1_6),
        Q6_V_hi_W(v1_2), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 5120)) = vt_lo;
    *((HVX_UVector*) (out_t + 5632)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(v1_7),
        Q6_V_lo_W(v1_3), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 6144)) = vt_lo;
    *((HVX_UVector*) (out_t + 6656)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(v1_7),
        Q6_V_hi_W(v1_3), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 7168)) = vt_lo;
    *((HVX_UVector*) (out_t + 7680)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  return Q6_Vw_vdmpyacc_VwVhRb(vacc, Q6_Vh_vadd_VhVh(vh_all, vh_hi), 0x01010101);
}

// Pack one 32-row x 32-byte (8 KR blocks) tile; caller guarantees 128 readable
// bytes from every row pointer.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static HVX_Vector pack_block_32x32(
    const uint8_t* restrict wr,
    size_t row_stride,
    uint8_t* restrict out_t,
    HVX_Vector vacc) {
  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector v0xAA = Q6_Vb_vsplat_R((int8_t) 0xAA);
  const HVX_Vector vmask6 = Q6_V_vsplat_R(0x00CC00CC);
  const HVX_Vector vmask12 = Q6_V_vsplat_R(0x0000F0F0);

  const uint8_t* restrict wr0 = wr;
  const uint8_t* restrict wr1 = wr + 8 * row_stride;
  const uint8_t* restrict wr2 = wr + 16 * row_stride;
  const uint8_t* restrict wr3 = wr + 24 * row_stride;
  const HVX_Vector a0_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr1), *((const HVX_UVector*) wr0), -32));
  const HVX_Vector a1_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr3), *((const HVX_UVector*) wr2), -32));
  wr0 += row_stride;
  wr1 += row_stride;
  wr2 += row_stride;
  wr3 += row_stride;
  const HVX_Vector p_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1_0, a0_0, -64));
  const HVX_Vector w5_0 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_0, v0xAA), vmask6, vmask12);
  const HVX_Vector a0_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr1), *((const HVX_UVector*) wr0), -32));
  const HVX_Vector a1_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr3), *((const HVX_UVector*) wr2), -32));
  wr0 += row_stride;
  wr1 += row_stride;
  wr2 += row_stride;
  wr3 += row_stride;
  const HVX_Vector p_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1_1, a0_1, -64));
  const HVX_Vector w5_1 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_1, v0xAA), vmask6, vmask12);
  const HVX_Vector a0_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr1), *((const HVX_UVector*) wr0), -32));
  const HVX_Vector a1_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr3), *((const HVX_UVector*) wr2), -32));
  wr0 += row_stride;
  wr1 += row_stride;
  wr2 += row_stride;
  wr3 += row_stride;
  const HVX_Vector p_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1_2, a0_2, -64));
  const HVX_Vector w5_2 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_2, v0xAA), vmask6, vmask12);
  const HVX_Vector a0_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr1), *((const HVX_UVector*) wr0), -32));
  const HVX_Vector a1_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr3), *((const HVX_UVector*) wr2), -32));
  wr0 += row_stride;
  wr1 += row_stride;
  wr2 += row_stride;
  wr3 += row_stride;
  const HVX_Vector p_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1_3, a0_3, -64));
  const HVX_Vector w5_3 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_3, v0xAA), vmask6, vmask12);
  const HVX_Vector a0_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr1), *((const HVX_UVector*) wr0), -32));
  const HVX_Vector a1_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr3), *((const HVX_UVector*) wr2), -32));
  wr0 += row_stride;
  wr1 += row_stride;
  wr2 += row_stride;
  wr3 += row_stride;
  const HVX_Vector p_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1_4, a0_4, -64));
  const HVX_Vector w5_4 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_4, v0xAA), vmask6, vmask12);
  const HVX_Vector a0_5 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr1), *((const HVX_UVector*) wr0), -32));
  const HVX_Vector a1_5 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr3), *((const HVX_UVector*) wr2), -32));
  wr0 += row_stride;
  wr1 += row_stride;
  wr2 += row_stride;
  wr3 += row_stride;
  const HVX_Vector p_5 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1_5, a0_5, -64));
  const HVX_Vector w5_5 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_5, v0xAA), vmask6, vmask12);
  const HVX_Vector a0_6 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr1), *((const HVX_UVector*) wr0), -32));
  const HVX_Vector a1_6 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr3), *((const HVX_UVector*) wr2), -32));
  wr0 += row_stride;
  wr1 += row_stride;
  wr2 += row_stride;
  wr3 += row_stride;
  const HVX_Vector p_6 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1_6, a0_6, -64));
  const HVX_Vector w5_6 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_6, v0xAA), vmask6, vmask12);
  const HVX_Vector a0_7 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr1), *((const HVX_UVector*) wr0), -32));
  const HVX_Vector a1_7 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) wr3), *((const HVX_UVector*) wr2), -32));
  wr0 += row_stride;
  wr1 += row_stride;
  wr2 += row_stride;
  wr3 += row_stride;
  const HVX_Vector p_7 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1_7, a0_7, -64));
  const HVX_Vector w5_7 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_7, v0xAA), vmask6, vmask12);

  const HVX_VectorPair w4_0 =
      Q6_W_vshuff_VVR(w5_1, w5_0, -4);
  const HVX_VectorPair w4_1 =
      Q6_W_vshuff_VVR(w5_3, w5_2, -4);
  const HVX_VectorPair w4_2 =
      Q6_W_vshuff_VVR(w5_5, w5_4, -4);
  const HVX_VectorPair w4_3 =
      Q6_W_vshuff_VVR(w5_7, w5_6, -4);

  const HVX_VectorPair w3_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(w4_1), Q6_V_lo_W(w4_0), -8);
  const HVX_VectorPair w3_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(w4_1), Q6_V_hi_W(w4_0), -8);
  const HVX_VectorPair w3_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(w4_3), Q6_V_lo_W(w4_2), -8);
  const HVX_VectorPair w3_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(w4_3), Q6_V_hi_W(w4_2), -8);

  const HVX_VectorPair w2_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(w3_2), Q6_V_lo_W(w3_0), -16);
  const HVX_VectorPair w2_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(w3_2), Q6_V_hi_W(w3_0), -16);
  const HVX_VectorPair w2_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(w3_3), Q6_V_lo_W(w3_1), -16);
  const HVX_VectorPair w2_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(w3_3), Q6_V_hi_W(w3_1), -16);

  const HVX_VectorPair w1_0 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(w2_1), Q6_V_lo_W(w2_0), -32);
  const HVX_VectorPair w1_1 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(w2_1), Q6_V_hi_W(w2_0), -32);
  const HVX_VectorPair w1_2 = Q6_W_vshuff_VVR(
      Q6_V_lo_W(w2_3), Q6_V_lo_W(w2_2), -32);
  const HVX_VectorPair w1_3 = Q6_W_vshuff_VVR(
      Q6_V_hi_W(w2_3), Q6_V_hi_W(w2_2), -32);

  HVX_Vector vh_all = vzero;
  HVX_Vector vh_hi = vzero;
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(w1_2),
        Q6_V_lo_W(w1_0), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 0)) = vt_lo;
    *((HVX_UVector*) (out_t + 512)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(w1_2),
        Q6_V_hi_W(w1_0), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 1024)) = vt_lo;
    *((HVX_UVector*) (out_t + 1536)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_lo_W(w1_3),
        Q6_V_lo_W(w1_1), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 2048)) = vt_lo;
    *((HVX_UVector*) (out_t + 2560)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  {
    const HVX_VectorPair vo = Q6_W_vshuff_VVR(
        Q6_V_hi_W(w1_3),
        Q6_V_hi_W(w1_1), -64);
    const HVX_Vector vt_lo = Q6_V_lo_W(vo);
    const HVX_Vector vt_hi = Q6_V_hi_W(vo);
    *((HVX_UVector*) (out_t + 3072)) = vt_lo;
    *((HVX_UVector*) (out_t + 3584)) = vt_hi;
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_lo));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_lo, v0xAA)));
    vh_all = Q6_Vh_vadd_VhVh(vh_all, Q6_Vh_vpopcount_Vh(vt_hi));
    vh_hi = Q6_Vh_vadd_VhVh(vh_hi, Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(vt_hi, v0xAA)));
  }
  return Q6_Vw_vdmpyacc_VwVhRb(vacc, Q6_Vh_vadd_VhVh(vh_all, vh_hi), 0x01010101);
}

// Pack one 32-row x 16-byte (4 KR blocks) tile; caller guarantees 128 readable
// bytes from every row pointer.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static HVX_Vector pack_block_32x16(
    const uint8_t* restrict wr,
    size_t row_stride,
    uint8_t* restrict out_t,
    HVX_Vector vacc) {
  const HVX_Vector v0xAA = Q6_Vb_vsplat_R((int8_t) 0xAA);
  const HVX_Vector vmask6 = Q6_V_vsplat_R(0x00CC00CC);
  const HVX_Vector vmask12 = Q6_V_vsplat_R(0x0000F0F0);

  const uint8_t* w_0 = wr + 0 * row_stride;
  const HVX_Vector s0_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_0 + 16 * row_stride)),
      *((const HVX_UVector*) w_0), -16));
  const HVX_Vector s1_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_0 + 24 * row_stride)),
      *((const HVX_UVector*) (w_0 + 8 * row_stride)), -16));
  const HVX_Vector s2_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_0 + 20 * row_stride)),
      *((const HVX_UVector*) (w_0 + 4 * row_stride)), -16));
  const HVX_Vector s3_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_0 + 28 * row_stride)),
      *((const HVX_UVector*) (w_0 + 12 * row_stride)), -16));
  const HVX_Vector t0_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(s1_0, s0_0, -32));
  const HVX_Vector t1_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(s3_0, s2_0, -32));
  const HVX_Vector p_0 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1_0, t0_0, -64));
  const HVX_Vector u5_0 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_0, v0xAA), vmask6, vmask12);
  const uint8_t* w_1 = wr + 1 * row_stride;
  const HVX_Vector s0_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_1 + 16 * row_stride)),
      *((const HVX_UVector*) w_1), -16));
  const HVX_Vector s1_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_1 + 24 * row_stride)),
      *((const HVX_UVector*) (w_1 + 8 * row_stride)), -16));
  const HVX_Vector s2_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_1 + 20 * row_stride)),
      *((const HVX_UVector*) (w_1 + 4 * row_stride)), -16));
  const HVX_Vector s3_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_1 + 28 * row_stride)),
      *((const HVX_UVector*) (w_1 + 12 * row_stride)), -16));
  const HVX_Vector t0_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(s1_1, s0_1, -32));
  const HVX_Vector t1_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(s3_1, s2_1, -32));
  const HVX_Vector p_1 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1_1, t0_1, -64));
  const HVX_Vector u5_1 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_1, v0xAA), vmask6, vmask12);
  const uint8_t* w_2 = wr + 2 * row_stride;
  const HVX_Vector s0_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_2 + 16 * row_stride)),
      *((const HVX_UVector*) w_2), -16));
  const HVX_Vector s1_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_2 + 24 * row_stride)),
      *((const HVX_UVector*) (w_2 + 8 * row_stride)), -16));
  const HVX_Vector s2_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_2 + 20 * row_stride)),
      *((const HVX_UVector*) (w_2 + 4 * row_stride)), -16));
  const HVX_Vector s3_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_2 + 28 * row_stride)),
      *((const HVX_UVector*) (w_2 + 12 * row_stride)), -16));
  const HVX_Vector t0_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(s1_2, s0_2, -32));
  const HVX_Vector t1_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(s3_2, s2_2, -32));
  const HVX_Vector p_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1_2, t0_2, -64));
  const HVX_Vector u5_2 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_2, v0xAA), vmask6, vmask12);
  const uint8_t* w_3 = wr + 3 * row_stride;
  const HVX_Vector s0_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_3 + 16 * row_stride)),
      *((const HVX_UVector*) w_3), -16));
  const HVX_Vector s1_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_3 + 24 * row_stride)),
      *((const HVX_UVector*) (w_3 + 8 * row_stride)), -16));
  const HVX_Vector s2_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_3 + 20 * row_stride)),
      *((const HVX_UVector*) (w_3 + 4 * row_stride)), -16));
  const HVX_Vector s3_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(
      *((const HVX_UVector*) (w_3 + 28 * row_stride)),
      *((const HVX_UVector*) (w_3 + 12 * row_stride)), -16));
  const HVX_Vector t0_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(s1_3, s0_3, -32));
  const HVX_Vector t1_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(s3_3, s2_3, -32));
  const HVX_Vector p_3 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1_3, t0_3, -64));
  const HVX_Vector u5_3 = xnn_packed2planar_u32_hvx(Q6_V_vxor_VV(p_3, v0xAA), vmask6, vmask12);

  const HVX_VectorPair a4_0 = Q6_W_vshuff_VVR(u5_1, u5_0, -4);
  const HVX_VectorPair a4_1 = Q6_W_vshuff_VVR(u5_3, u5_2, -4);
  const HVX_VectorPair a3_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a4_1), Q6_V_lo_W(a4_0), -8);
  const HVX_VectorPair a3_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(a4_1), Q6_V_hi_W(a4_0), -8);
  const HVX_VectorPair a2_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a3_1), Q6_V_lo_W(a3_0), -16);
  const HVX_VectorPair a2_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(a3_1), Q6_V_hi_W(a3_0), -16);
  const HVX_VectorPair a1_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a2_1), Q6_V_lo_W(a2_0), -32);
  const HVX_VectorPair a1_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(a2_1), Q6_V_hi_W(a2_0), -32);
  const HVX_VectorPair a0_0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a1_1), Q6_V_lo_W(a1_0), -64);
  const HVX_VectorPair a0_1 = Q6_W_vshuff_VVR(Q6_V_hi_W(a1_1), Q6_V_hi_W(a1_0), -64);

  const HVX_Vector o0 = Q6_V_lo_W(a0_0);
  const HVX_Vector o1 = Q6_V_hi_W(a0_0);
  const HVX_Vector o2 = Q6_V_lo_W(a0_1);
  const HVX_Vector o3 = Q6_V_hi_W(a0_1);
  *((HVX_UVector*) (out_t + 0)) = o0;
  *((HVX_UVector*) (out_t + 512)) = o1;
  *((HVX_UVector*) (out_t + 1024)) = o2;
  *((HVX_UVector*) (out_t + 1536)) = o3;

  const HVX_Vector vh_all = Q6_Vh_vadd_VhVh(
      Q6_Vh_vadd_VhVh(Q6_Vh_vpopcount_Vh(o0), Q6_Vh_vpopcount_Vh(o1)),
      Q6_Vh_vadd_VhVh(Q6_Vh_vpopcount_Vh(o2), Q6_Vh_vpopcount_Vh(o3)));
  const HVX_Vector vh_hi = Q6_Vh_vadd_VhVh(
      Q6_Vh_vadd_VhVh(Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(o0, v0xAA)),
                      Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(o1, v0xAA))),
      Q6_Vh_vadd_VhVh(Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(o2, v0xAA)),
                      Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(o3, v0xAA))));
  return Q6_Vw_vdmpyacc_VwVhRb(vacc, Q6_Vh_vadd_VhVh(vh_all, vh_hi), 0x01010101);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static HVX_Vector pack_tile32_tail_k(
    const uint8_t* restrict w_k,
    size_t row_stride,
    size_t tile_n,
    size_t k,
    size_t kc_rem,
    uint8_t* restrict out_t,
    HVX_Vector vacc) {
  const HVX_Vector v0xAA = Q6_Vb_vsplat_R((int8_t) 0xAA);
  const HVX_Vector vmask6 = Q6_V_vsplat_R(0x00CC00CC);
  const HVX_Vector vmask12 = Q6_V_vsplat_R(0x0000F0F0);
  const bool aligned4 = ((((uintptr_t) w_k | row_stride) & 3) == 0);

  for (; k >= 4; k -= 4) {
    const uint8_t* wr = w_k;
    XNN_ALIGN(128) uint32_t tmp[32];
    size_t i = 0;
    if XNN_LIKELY(aligned4) {
      for (; i < tile_n; ++i) {
        tmp[i] = *((const uint32_t*) wr);
        wr += row_stride;
      }
    } else {
      for (; i < tile_n; ++i) {
        tmp[i] = unaligned_load_u32(wr);
        wr += row_stride;
      }
    }
    for (; i < 32; ++i) {
      tmp[i] = 0;
    }
    HVX_Vector v = *((const HVX_Vector*) tmp);
    v = Q6_V_vxor_VV(v, v0xAA);
    const HVX_Vector vh = Q6_Vh_vadd_VhVh(
        Q6_Vh_vpopcount_Vh(v), Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(v, v0xAA)));
    vacc = Q6_Vw_vdmpyacc_VwVhRb(vacc, vh, 0x01010101);
    *((HVX_UVector*) out_t) = xnn_packed2planar_u32_hvx(v, vmask6, vmask12);
    w_k += 4;
    out_t += 512;
  }

  if (k != 0 || kc_rem != 0) {
    assert(k + (kc_rem != 0) >= 1 && k + (kc_rem != 0) <= 4);
    const uint8_t* wr = w_k;
    XNN_ALIGN(128) uint32_t tmp[32];
    size_t i = 0;
    for (; i < tile_n; ++i) {
      tmp[i] = safe_load_u32(wr, k, kc_rem, 0xAA);
      wr += row_stride;
    }
    for (; i < 32; ++i) {
      tmp[i] = 0;
    }
    HVX_Vector v = *((const HVX_Vector*) tmp);
    v = Q6_V_vxor_VV(v, v0xAA);
    const HVX_Vector vh = Q6_Vh_vadd_VhVh(
        Q6_Vh_vpopcount_Vh(v), Q6_Vh_vpopcount_Vh(Q6_V_vand_VV(v, v0xAA)));
    vacc = Q6_Vw_vdmpyacc_VwVhRb(vacc, vh, 0x01010101);
    *((HVX_UVector*) out_t) = xnn_packed2planar_u32_hvx(v, vmask6, vmask12);
  }

  return vacc;
}

void xnn_qd8_qc2w_packw_gemm_goi_ukernel_x128c4__hvx_prfm(
    size_t g,
    size_t nc,
    size_t kc,
    size_t nr,
    size_t kr,
    size_t sr,
    size_t n_stride,
    const void* weights_ptr,
    const void* bias_ptr,
    const void* scale,
    void* packed_weights,
    size_t extra_bytes,
    const void* params_ptr) {
  const uint8_t* weights = (const uint8_t*) weights_ptr;
  const int32_t* bias = (const int32_t*) bias_ptr;
  const struct xnn_qd8_qc2w_packing_params* params = (const struct xnn_qd8_qc2w_packing_params*) params_ptr;
  assert(g != 0);
  assert(nc != 0);
  assert(kc != 0);
  assert(nr == 128);
  assert(kr == 4);
  assert(sr == 1);
  assert(weights != NULL);
  assert(packed_weights != NULL);
  assert(params != NULL);
  assert((n_stride & 3) == 0);

  const size_t k4 = (kc + 3) & ~(size_t) 3;
  const HVX_Vector vksum_bias = Q6_V_vsplat_R((int32_t) (2 * k4));
  const size_t kc_rem = kc & 3;
  const size_t row_stride = n_stride >> 2;
  const size_t kc_bytes = kc >> 2;
  const size_t num_kr_blocks = (kc + 15) >> 4;

  const HVX_Vector vzero = Q6_V_vzero();
  const HVX_Vector vizp = Q6_V_vsplat_R((int32_t) params->input_zero_point);

  uint8_t* out = (uint8_t*) packed_weights;
  const int32_t* b = bias;

  do {
    const float* kzp = params->kernel_zero_point;
    const uint8_t* wb = weights;
    size_t n = nc;

    if (kc_bytes >= 16 && row_stride <= 0xFFFF) {
      const size_t pw = kc_bytes >= 128 ? 128 : kc_bytes;
      const size_t ph = nc < 32 ? nc : 32;
      xnn_prefetch_to_l2_box((void*) wb, row_stride, pw, ph, 0);
    }

    while (n != 0) {
      const size_t nb = n < 128 ? n : 128;
      int32_t* packed_b = (int32_t*) out;
      if XNN_LIKELY(nb == 128) {
        if XNN_LIKELY(b != NULL) {
          *((HVX_UVector*) (packed_b + 0)) =
              *((const HVX_UVector*) (b + 0));
          *((HVX_UVector*) (packed_b + 32)) =
              *((const HVX_UVector*) (b + 32));
          *((HVX_UVector*) (packed_b + 64)) =
              *((const HVX_UVector*) (b + 64));
          *((HVX_UVector*) (packed_b + 96)) =
              *((const HVX_UVector*) (b + 96));
          b += 128;
        } else {
          *((HVX_UVector*) (packed_b + 0)) = vzero;
          *((HVX_UVector*) (packed_b + 32)) = vzero;
          *((HVX_UVector*) (packed_b + 64)) = vzero;
          *((HVX_UVector*) (packed_b + 96)) = vzero;
        }
        float* packed_kzp = (float*) (out + 128 * sizeof(int32_t));
        if XNN_LIKELY(kzp != NULL) {
          *((HVX_UVector*) (packed_kzp + 0)) =
              *((const HVX_UVector*) (kzp + 0));
          *((HVX_UVector*) (packed_kzp + 32)) =
              *((const HVX_UVector*) (kzp + 32));
          *((HVX_UVector*) (packed_kzp + 64)) =
              *((const HVX_UVector*) (kzp + 64));
          *((HVX_UVector*) (packed_kzp + 96)) =
              *((const HVX_UVector*) (kzp + 96));
          kzp += 128;
        } else {
          *((HVX_UVector*) (packed_kzp + 0)) = vzero;
          *((HVX_UVector*) (packed_kzp + 32)) = vzero;
          *((HVX_UVector*) (packed_kzp + 64)) = vzero;
          *((HVX_UVector*) (packed_kzp + 96)) = vzero;
        }
      } else {
        *((HVX_UVector*) (packed_b + 0)) = vzero;
        *((HVX_UVector*) (packed_b + 32)) = vzero;
        *((HVX_UVector*) (packed_b + 64)) = vzero;
        *((HVX_UVector*) (packed_b + 96)) = vzero;
        if XNN_LIKELY(b != NULL) {
          memcpy(packed_b, b, nb * sizeof(int32_t));
          b += nb;
        }
        float* packed_kzp = (float*) (out + 128 * sizeof(int32_t));
        *((HVX_UVector*) (packed_kzp + 0)) = vzero;
        *((HVX_UVector*) (packed_kzp + 32)) = vzero;
        *((HVX_UVector*) (packed_kzp + 64)) = vzero;
        *((HVX_UVector*) (packed_kzp + 96)) = vzero;
        if XNN_LIKELY(kzp != NULL) {
          memcpy(packed_kzp, kzp, nb * sizeof(float));
          kzp += nb;
        }
      }
      out += 128 * (sizeof(int32_t) + sizeof(float));

      HVX_Vector vacc[4];
      vacc[0] = vzero;
      vacc[1] = vzero;
      vacc[2] = vzero;
      vacc[3] = vzero;
      const uint8_t* w_k = wb;
      uint8_t* out_k = out;
      size_t k = kc_bytes;

      for (; k >= 128; k -= 128) {
        #if defined(__clang__)
        #pragma clang loop unroll(disable)
        #endif
        for (size_t t = 0; t < 4; ++t) {
          const size_t n_off = t * 32;
          uint8_t* out_t = out_k + n_off * 4;
          if (row_stride <= 0xFFFF) {
            if (n_off + 32 < nb) {
              const size_t ph = nb - (n_off + 32) < 32 ? nb - (n_off + 32) : 32;
              xnn_prefetch_to_l2_box((void*) (w_k + (n_off + 32) * row_stride), row_stride, 128, ph, 0);
            } else if (k >= 256) {
              const size_t ph = nb < 32 ? nb : 32;
              xnn_prefetch_to_l2_box((void*) (w_k + 128), row_stride, 128, ph, 0);
            } else if (k >= 128 + 16) {
              const size_t ph = nb < 32 ? nb : 32;
              xnn_prefetch_to_l2_box((void*) (w_k + 128), row_stride, k - 128, ph, 0);
            } else if (n > 128) {
              const size_t rem_n = n - 128;
              const size_t ph = rem_n < 32 ? rem_n : 32;
              xnn_prefetch_to_l2_box((void*) (wb + 128 * row_stride), row_stride, 128, ph, 0);
            }
          }
          if XNN_LIKELY(n_off + 32 <= nb) {
            vacc[t] = pack_block_32x128(w_k + n_off * row_stride, row_stride, out_t, vacc[t]);
          } else if (n_off < nb) {
            vacc[t] = pack_block_partial_k128(w_k + n_off * row_stride, row_stride, nb - n_off, out_t, vacc[t]);
          } else {
            for (size_t kk = 0; kk < 32; ++kk) {
              *((HVX_UVector*) (out_t + kk * 512)) = vzero;
            }
          }
        }
        w_k += 128;
        out_k += 16384;
      }

      if XNN_UNLIKELY(k != 0 || kc_rem != 0) {
        if (k >= 64) {
          #if defined(__clang__)
          #pragma clang loop unroll(disable)
          #endif
          for (size_t t = 0; t < 4; ++t) {
            const size_t n_off = t * 32;
            uint8_t* out_t = out_k + n_off * 4;
            if (row_stride <= 0xFFFF) {
              if (n_off + 32 < nb) {
                const size_t ph = nb - (n_off + 32) < 32 ? nb - (n_off + 32) : 32;
                xnn_prefetch_to_l2_box((void*) (w_k + (n_off + 32) * row_stride), row_stride, 64, ph, 0);
              } else if (k >= 80) {
                const size_t ph = nb < 32 ? nb : 32;
                xnn_prefetch_to_l2_box((void*) (w_k + 64), row_stride, k - 64, ph, 0);
              } else if (n > 128) {
                const size_t rem_n = n - 128;
                const size_t ph = rem_n < 32 ? rem_n : 32;
                const size_t pw = kc_bytes >= 128 ? 128 : kc_bytes;
                xnn_prefetch_to_l2_box((void*) (wb + 128 * row_stride), row_stride, pw, ph, 0);
              }
            }
            if XNN_LIKELY(n_off + 32 <= nb && (n - n_off - 32) * row_stride + k >= 128) {
              vacc[t] = pack_block_32x64(w_k + n_off * row_stride, row_stride, out_t, vacc[t]);
            } else if (n_off < nb) {
              const size_t tile_n = nb - n_off < 32 ? nb - n_off : 32;
              vacc[t] = pack_tile32_tail_k(w_k + n_off * row_stride, row_stride, tile_n, 64, 0, out_t, vacc[t]);
            } else {
              for (size_t kk = 0; kk < 16; ++kk) {
                *((HVX_UVector*) (out_t + kk * 512)) = vzero;
              }
            }
          }
          w_k += 64;
          out_k += 8192;
          k -= 64;
        }
        if (k >= 32) {
          #if defined(__clang__)
          #pragma clang loop unroll(disable)
          #endif
          for (size_t t = 0; t < 4; ++t) {
            const size_t n_off = t * 32;
            uint8_t* out_t = out_k + n_off * 4;
            if (row_stride <= 0xFFFF) {
              if (n_off + 32 < nb) {
                const size_t ph = nb - (n_off + 32) < 32 ? nb - (n_off + 32) : 32;
                xnn_prefetch_to_l2_box((void*) (w_k + (n_off + 32) * row_stride), row_stride, 32, ph, 0);
              } else if (k >= 48) {
                const size_t ph = nb < 32 ? nb : 32;
                xnn_prefetch_to_l2_box((void*) (w_k + 32), row_stride, k - 32, ph, 0);
              } else if (n > 128) {
                const size_t rem_n = n - 128;
                const size_t ph = rem_n < 32 ? rem_n : 32;
                const size_t pw = kc_bytes >= 128 ? 128 : kc_bytes;
                xnn_prefetch_to_l2_box((void*) (wb + 128 * row_stride), row_stride, pw, ph, 0);
              }
            }
            if XNN_LIKELY(n_off + 32 <= nb && (n - n_off - 32) * row_stride + k >= 128) {
              vacc[t] = pack_block_32x32(w_k + n_off * row_stride, row_stride, out_t, vacc[t]);
            } else if (n_off < nb) {
              const size_t tile_n = nb - n_off < 32 ? nb - n_off : 32;
              vacc[t] = pack_tile32_tail_k(w_k + n_off * row_stride, row_stride, tile_n, 32, 0, out_t, vacc[t]);
            } else {
              for (size_t kk = 0; kk < 8; ++kk) {
                *((HVX_UVector*) (out_t + kk * 512)) = vzero;
              }
            }
          }
          w_k += 32;
          out_k += 4096;
          k -= 32;
        }
        if (k >= 16) {
          #if defined(__clang__)
          #pragma clang loop unroll(disable)
          #endif
          for (size_t t = 0; t < 4; ++t) {
            const size_t n_off = t * 32;
            uint8_t* out_t = out_k + n_off * 4;
            if (row_stride <= 0xFFFF) {
              if (n_off + 32 < nb) {
                const size_t ph = nb - (n_off + 32) < 32 ? nb - (n_off + 32) : 32;
                xnn_prefetch_to_l2_box((void*) (w_k + (n_off + 32) * row_stride), row_stride, 16, ph, 0);
              } else if (k >= 32) {
                const size_t ph = nb < 32 ? nb : 32;
                xnn_prefetch_to_l2_box((void*) (w_k + 16), row_stride, k - 16, ph, 0);
              } else if (n > 128) {
                const size_t rem_n = n - 128;
                const size_t ph = rem_n < 32 ? rem_n : 32;
                const size_t pw = kc_bytes >= 128 ? 128 : kc_bytes;
                xnn_prefetch_to_l2_box((void*) (wb + 128 * row_stride), row_stride, pw, ph, 0);
              }
            }
            if XNN_LIKELY(n_off + 32 <= nb && (n - n_off - 32) * row_stride + k >= 128) {
              vacc[t] = pack_block_32x16(w_k + n_off * row_stride, row_stride, out_t, vacc[t]);
            } else if (n_off < nb) {
              const size_t tile_n = nb - n_off < 32 ? nb - n_off : 32;
              vacc[t] = pack_tile32_tail_k(w_k + n_off * row_stride, row_stride, tile_n, 16, 0, out_t, vacc[t]);
            } else {
              for (size_t kk = 0; kk < 4; ++kk) {
                *((HVX_UVector*) (out_t + kk * 512)) = vzero;
              }
            }
          }
          w_k += 16;
          out_k += 2048;
          k -= 16;
        }

        if (k != 0 || kc_rem != 0) {
          const size_t tail_kr = ((k << 2) + kc_rem + 15) >> 4;
          for (size_t t = 0; t < 4; ++t) {
            const size_t n_off = t * 32;
            uint8_t* out_t = out_k + n_off * 4;
            if (n_off < nb) {
              const size_t tile_n = nb - n_off < 32 ? nb - n_off : 32;
              vacc[t] = pack_tile32_tail_k(w_k + n_off * row_stride, row_stride, tile_n, k, kc_rem, out_t, vacc[t]);
            } else {
              for (size_t kb = 0; kb < tail_kr; ++kb) {
                *((HVX_UVector*) (out_t + kb * 512)) = vzero;
              }
            }
          }
        }
      }

      for (size_t t = 0; t < 4; ++t) {
        const size_t n_off = t * 32;
        if (n_off >= nb) {
          break;
        }
        const HVX_Vector vksum = Q6_Vw_vsub_VwVw(vacc[t], vksum_bias);
        const HVX_Vector vpb = *((const HVX_UVector*) (packed_b + n_off));
        *((HVX_UVector*) (packed_b + n_off)) =
            Q6_Vw_vsub_VwVw(vpb, xnn_mul_s32(vksum, vizp));
      }

      out = (uint8_t*) ((uintptr_t) out + num_kr_blocks * 512 + extra_bytes);
      wb += 128 * row_stride;
      n -= nb;
    }

    weights += nc * row_stride;
  } while (--g != 0);
}
