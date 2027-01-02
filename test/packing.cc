// Copyright 2022 Google LLC
//
// Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// clang-format off

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "src/xnnpack/allocator.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/gemm.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/pack.h"
#include "src/xnnpack/params.h"

namespace {

using testing::ElementsAreArray;
using testing::Matcher;
using testing::_;

// QS8-QC2W GEMM packing tests.

TEST(PACK_QS8_F32_QC2W_GEMM_GOI_W, kr_eq_4) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  float kernel_zero_point = 0;
  std::vector<uint8_t> k(g * nc * kc / 4);
  k[0] = 0x00;
  k[1] = 0x55;
  k[2] = 0xAA;
  k[3] = 0xFF;
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) + round_up_po2(kc, kr * sr) / 4));
  auto a = xnn_qs8_qc2w_packing_params{ 1, kernel_zero_point };
  xnn_pack_qs8_qc2w_gemm_goi_w(/*groups=*/g, /*output_channels=*/nc,
    /*input_channels=*/kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
    /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<uint8_t> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    // weights
    0xE4, 0xE4, 0xE4, 0xE4,
  };
  int* i2_ptr = (int*)expected.data();
  i2_ptr[0] = 8;
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_F32_QC2W_GEMM_GIO_W, kr_eq_4) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  float kernel_zero_point = 0;
  std::vector<uint8_t> k(g * nc * kc / 4);
  k[0] = 0x00;
  k[1] = 0x55;
  k[2] = 0xAA;
  k[3] = 0xFF;
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) + round_up_po2(kc, kr * sr) / 4));
  auto a = xnn_qs8_qc2w_packing_params{ 1, kernel_zero_point };
  xnn_pack_qs8_qc2w_gemm_gio_w(/*groups=*/g, /*output_channels=*/nc,
    /*input_channels=*/kc, nr, kr, sr, nc, k.data(), b.data(),
    /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<uint8_t> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    // weights
    0xE4, 0xE4, 0xE4, 0xE4,
  };
  int* i2_ptr = (int*)expected.data();
  i2_ptr[0] = 8;
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

// QD8-F32-QC2W GEMM packing tests.

TEST(PACK_QD8_F32_QC2W_GEMM_GOI_W, kr_eq_4) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<float> kernel_zero_point(g * nc);
  std::iota(kernel_zero_point.begin(), kernel_zero_point.end(), 16.0f);
  std::vector<uint8_t> k(g * nc * kc / 4);
  k[0] = 0x00;
  k[1] = 0x55;
  k[2] = 0xAA;
  k[3] = 0xFF;
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) * 2 + round_up_po2(kc, kr * sr) / 4));
  auto a = xnn_qd8_qc2w_packing_params{ 1, kernel_zero_point.data() };
  xnn_pack_qd8_qc2w_gemm_goi_w(/*groups=*/g, /*output_channels=*/nc,
    /*input_channels=*/kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
    /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<uint8_t> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    // 1 kernel zero point
    0x00, 0x00, 0x00, 0x00,
    // weights
    0x4E, 0x4E, 0x4E, 0x4E,
  };
  int* i2_ptr = (int*)expected.data();
  float* f2_ptr = (float*)expected.data();
  f2_ptr[1] = kernel_zero_point[0];
  i2_ptr[0] = 8;
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QC2W_GEMM_GOI_W, kernel_zero_point_zero) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<uint8_t> k(g * nc * kc / 4);
  k[0] = 0x00;
  k[1] = 0x55;
  k[2] = 0xAA;
  k[3] = 0xFF;
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) * 2 + round_up_po2(kc, kr * sr) / 4));
  auto a = xnn_qd8_qc2w_packing_params{ 1, nullptr };
  xnn_pack_qd8_qc2w_gemm_goi_w(/*groups=*/g, /*output_channels=*/nc,
    /*input_channels=*/kc, nr, kr, sr, /*n_stride=*/kc, k.data(), b.data(),
    /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<uint8_t> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    // 1 kernel zero point
    0x00, 0x00, 0x00, 0x00,
    // weights
    0x4E, 0x4E, 0x4E, 0x4E,
  };
  int* i2_ptr = (int*)expected.data();
  float* f2_ptr = (float*)expected.data();
  f2_ptr[1] = 0.0f;
  i2_ptr[0] = 8;
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QC2W_GEMM_GIO_W, kernel_zero_point_zero) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<uint8_t> k(g * nc * kc / 4);
  k[0] = 0x00;
  k[1] = 0x55;
  k[2] = 0xAA;
  k[3] = 0xFF;
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) * 2 + round_up_po2(kc, kr * sr) / 4));
  auto a = xnn_qd8_qc2w_packing_params{ 1, nullptr };
  xnn_pack_qd8_qc2w_gemm_gio_w(/*groups=*/g, /*output_channels=*/nc,
    /*input_channels=*/kc, nr, kr, sr, nc, k.data(), b.data(),
    /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<uint8_t> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    // 1 kernel zero point
    0x00, 0x00, 0x00, 0x00,
    // weights
    0x4E, 0x4E, 0x4E, 0x4E,
  };
  int* i2_ptr = (int*)expected.data();
  float* f2_ptr = (float*)expected.data();
  f2_ptr[1] = 0.0f;
  i2_ptr[0] = 8;
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QC2W_GEMM_GIO_W, kr_eq_4) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<float> kernel_zero_point(g * nc);
  std::iota(kernel_zero_point.begin(), kernel_zero_point.end(), 16.0f);
  std::vector<uint8_t> k(g * nc * kc / 4);
  k[0] = 0x00;
  k[1] = 0x55;
  k[2] = 0xAA;
  k[3] = 0xFF;
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) * 2 + round_up_po2(kc, kr * sr) / 4));
  auto a = xnn_qd8_qc2w_packing_params{ 1, kernel_zero_point.data() };
  xnn_pack_qd8_qc2w_gemm_gio_w(/*groups=*/g, /*output_channels=*/nc,
    /*input_channels=*/kc, nr, kr, sr, nc, k.data(), b.data(),
    /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<uint8_t> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    // 1 kernel zero point
    0x00, 0x00, 0x00, 0x00,
    // weights
    0x4E, 0x4E, 0x4E, 0x4E,
  };
  int* i2_ptr = (int*)expected.data();
  float* f2_ptr = (float*)expected.data();
  f2_ptr[1] = kernel_zero_point[0];
  i2_ptr[0] = 8;
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QC2W_GEMM_GOI_W, kr_eq_8_padded) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 4;
  size_t nr = 1;
  size_t kr = 8;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc, 0);
  std::vector<float> kernel_zero_point(g * nc, 16.0f);
  // Crumbs 0..3: raw 0, 1, 2, 3 -> signed 0, +1, -2, -1 (ksum = -2),
  // unsigned 2, 3, 0, 1. Crumbs 4..7 (>= k4) and upper planes must be 0.
  std::vector<uint8_t> k = {0xE4};
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) * 2 + round_up_po2(kc, kr * sr * 4) / 4));
  auto a = xnn_qd8_qc2w_packing_params{1, kernel_zero_point.data()};
  xnn_pack_qd8_qc2w_gemm_goi_w(/*groups=*/g, /*output_channels=*/nc,
                               /*input_channels=*/kc, nr, kr, sr,
                               /*n_stride=*/kc, k.data(), b.data(),
                               /*scale=*/nullptr, packed_weights.data(),
                               /*extra_bytes=*/0, /*params=*/&a);

  std::vector<uint8_t> expected = {
      // 1 bias.
      0x00, 0x00, 0x00, 0x00,
      // 1 kernel zero point.
      0x00, 0x00, 0x00, 0x00,
      // 8 bytes of weights (plane 0 crumbs 0..3 = 2,3,0,1; crumbs 4..7 = 0).
      0x02, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
  };
  reinterpret_cast<int32_t*>(expected.data())[0] = 2;
  reinterpret_cast<float*>(expected.data())[1] = kernel_zero_point[0];
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));

  // Unaligned kc = 2 (k4 = 4): crumbs 0..1 are raw^2 (2, 3), crumbs 2..3
  // (< k4) are zero-weight 2, and crumbs 4..7 (>= k4) are 0.
  kc = 2;
  xnn_pack_qd8_qc2w_gemm_goi_w(/*groups=*/g, /*output_channels=*/nc,
                               /*input_channels=*/kc, nr, kr, sr,
                               /*n_stride=*/4, k.data(), b.data(),
                               /*scale=*/nullptr, packed_weights.data(),
                               /*extra_bytes=*/0, /*params=*/&a);
  expected = {
      0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00,
      0x02, 0x03, 0x02, 0x02, 0x00, 0x00, 0x00, 0x00,
  };
  reinterpret_cast<int32_t*>(expected.data())[0] = -1;
  reinterpret_cast<float*>(expected.data())[1] = kernel_zero_point[0];
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QC2W_GEMM_GIO_W, kr_eq_8_padded) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 4;
  size_t nr = 1;
  size_t kr = 8;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc, 0);
  std::vector<float> kernel_zero_point(g * nc, 16.0f);
  std::vector<uint8_t> k = {0xE4};
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) * 2 + round_up_po2(kc, kr * sr * 4) / 4));
  auto a = xnn_qd8_qc2w_packing_params{1, kernel_zero_point.data()};
  xnn_pack_qd8_qc2w_gemm_gio_w(/*groups=*/g, /*output_channels=*/nc,
                               /*input_channels=*/kc, nr, kr, sr, nc, k.data(),
                               b.data(), /*scale=*/nullptr,
                               packed_weights.data(), /*extra_bytes=*/0,
                               /*params=*/&a);

  std::vector<uint8_t> expected = {
      // 1 bias.
      0x00, 0x00, 0x00, 0x00,
      // 1 kernel zero point.
      0x00, 0x00, 0x00, 0x00,
      // 8 bytes of weights (plane 0 crumbs 0..3 = 2,3,0,1; crumbs 4..7 = 0).
      0x02, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
  };
  reinterpret_cast<int32_t*>(expected.data())[0] = 2;
  reinterpret_cast<float*>(expected.data())[1] = kernel_zero_point[0];
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));

  // Unaligned kc = 2 (k4 = 4): crumbs 0..1 are raw^2 (2, 3), crumbs 2..3
  // (< k4) are zero-weight 2, and crumbs 4..7 (>= k4) are 0.
  kc = 2;
  xnn_pack_qd8_qc2w_gemm_gio_w(/*groups=*/g, /*output_channels=*/nc,
                               /*input_channels=*/kc, nr, kr, sr, nc, k.data(),
                               b.data(), /*scale=*/nullptr,
                               packed_weights.data(), /*extra_bytes=*/0,
                               /*params=*/&a);
  expected = {
      0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00,
      0x02, 0x03, 0x02, 0x02, 0x00, 0x00, 0x00, 0x00,
  };
  reinterpret_cast<int32_t*>(expected.data())[0] = -1;
  reinterpret_cast<float*>(expected.data())[1] = kernel_zero_point[0];
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

// QD8-F32-QC4W GEMM packing tests.

TEST(PACK_QD8_F32_QC4W_GEMM_GOI_W, kr_eq_4) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<uint8_t> k(g * nc * kc / 2);
  k[0] = 0x98; k[1] = 0xBA; k[2] = 0xDC; k[3] = 0xFE; k[4] = 0x10; k[5] = 0x32; k[6] = 0x54; k[7] = 0x76;
  xnnpack::Buffer<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2));
  auto a = xnn_qs8_qc4w_packing_params{ 0, 0x8 };
  xnn_pack_qs8_qc4w_gemm_goi_w(g, nc, kc, nr, kr, sr, /*n_stride=*/kc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<Matcher<uint8_t>> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    0x40, 0x51, 0x62, 0x73, 0xC8, 0xD9, 0xEA, 0xFB,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QC4W_GEMM_GIO_W, kr_eq_4) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<uint8_t> k(g * nc * kc);  // round up rows of nc to bytes

  k[0] = 0x88;
  k[1] = 0x89;
  k[2] = 0x8A;
  k[3] = 0x8B;
  k[4] = 0x8C;
  k[5] = 0x8D;
  k[6] = 0x8E;
  k[7] = 0x8F;
  k[8] = 0x80;
  k[9] = 0x81;
  k[10] = 0x82;
  k[11] = 0x83;
  k[12] = 0x84;
  k[13] = 0x85;
  k[14] = 0x86;
  k[15] = 0x87;
  xnnpack::Buffer<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2));
  auto a = xnn_qs8_qc4w_packing_params{ 0, 0x8 };
  xnn_pack_qs8_qc4w_gemm_gio_w(g, nc, kc, nr, kr, sr,/*k_stride=*/round_up_po2(nc, 2),
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<Matcher<uint8_t>> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    0x40, 0x51, 0x62, 0x73, 0xC8, 0xD9, 0xEA, 0xFB,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

#if XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI
static void set_packed_i2(std::vector<uint8_t>& data, size_t byte_offset,
                          size_t index, uint8_t value) {
  const size_t shift = (index & 3) * 2;
  uint8_t& byte = data[byte_offset + (index >> 2)];
  byte = static_cast<uint8_t>((byte & ~(UINT8_C(0x3) << shift)) |
                              ((value & UINT8_C(0x3)) << shift));
}

TEST(PACK_KAI_QS2_WEIGHTS_AND_BIASES_SME2, groups_and_optional_bias) {
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);

  constexpr size_t groups = 2;
  constexpr size_t output_channels = 3;
  constexpr size_t input_channels = 64;
  constexpr size_t weights_row_stride = input_channels / 4;
  constexpr size_t weights_group_stride =
      output_channels * weights_row_stride;

  std::vector<uint8_t> weights(groups * weights_group_stride);
  for (size_t group = 0; group < groups; group++) {
    for (size_t output_channel = 0; output_channel < output_channels;
         output_channel++) {
      for (size_t input_channel = 0; input_channel < input_channels;
           input_channel++) {
        const size_t byte_offset =
            group * weights_group_stride +
            output_channel * weights_row_stride;
        // Exercise every signed two-bit code. The QP8 path interprets these
        // bit patterns as {0, 1, -2, -1}.
        set_packed_i2(weights, byte_offset, input_channel,
                      static_cast<uint8_t>(group + output_channel +
                                           input_channel));
      }
    }
  }

  std::vector<float> bias(groups * output_channels);
  std::iota(bias.begin(), bias.end(), -3.0f);
  std::vector<float> scale(groups * output_channels);
  std::iota(scale.begin(), scale.end(), 0.5f);

  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr =
      xnn_qp8_f32_qc2w_gemm_minmax_ukernel_16x64c4__neonsme2_get_nr();
  gemm_config.log2_kr = 2;
  gemm_config.log2_sr = 0;

  const size_t packed_stride =
      xnn_packed_stride_kai_qs2_weights_and_biases_sme2(
          &gemm_config, input_channels, /*unused_block_size=*/0,
          /*unused_k_stride=*/input_channels, /*extra_bytes=*/0);
  const size_t packed_group_size =
      round_up(output_channels, gemm_config.nr) * packed_stride;
  std::vector<uint8_t> grouped_packed_weights(
      groups * packed_group_size, UINT8_C(0xA5));
  std::vector<uint8_t> expected_packed_weights(
      groups * packed_group_size, UINT8_C(0xA5));

  xnn_pack_kai_qs2_weights_and_biases_sme2(
      /*flags=*/0, &gemm_config, input_channels, output_channels, groups,
      /*unused_block_size=*/0, /*k_stride=*/input_channels,
      /*accumulator_init=*/bias.data(), weights.data(),
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0,
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/scale.data(),
      /*extra_data1_element_size=*/sizeof(float),
      grouped_packed_weights.data(), /*params=*/nullptr);

  for (size_t group = 0; group < groups; group++) {
    xnn_pack_kai_qs2_weights_and_biases_sme2(
        /*flags=*/0, &gemm_config, input_channels, output_channels,
        /*groups=*/1, /*unused_block_size=*/0,
        /*k_stride=*/input_channels,
        /*accumulator_init=*/bias.data() + group * output_channels,
        weights.data() + group * weights_group_stride,
        /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
        /*extra_data0_element_size=*/0,
        /*init_extra_data1_fn=*/nullptr,
        /*extra_data1=*/scale.data() + group * output_channels,
        /*extra_data1_element_size=*/sizeof(float),
        expected_packed_weights.data() + group * packed_group_size,
        /*params=*/nullptr);
  }
  EXPECT_THAT(grouped_packed_weights,
              ElementsAreArray(expected_packed_weights));

  constexpr int32_t signed_i2_lut[4] = {0, 1, -2, -1};
  const size_t packed_weights_bytes =
      gemm_config.nr * (input_channels / 4);
  for (size_t group = 0; group < groups; group++) {
    const uint8_t* packed_group =
        grouped_packed_weights.data() + group * packed_group_size;
    const int32_t* packed_sums = reinterpret_cast<const int32_t*>(
        packed_group + packed_weights_bytes);
    const float* packed_scales = reinterpret_cast<const float*>(
        packed_sums + gemm_config.nr);
    const float* packed_biases = packed_scales + gemm_config.nr;
    for (size_t output_channel = 0; output_channel < output_channels;
         output_channel++) {
      int32_t expected_sum = 0;
      for (size_t input_channel = 0; input_channel < input_channels;
           input_channel++) {
        const size_t code =
            (group + output_channel + input_channel) & 3;
        expected_sum += signed_i2_lut[code];
      }
      EXPECT_EQ(packed_sums[output_channel], expected_sum);
      EXPECT_FLOAT_EQ(packed_scales[output_channel],
                      scale[group * output_channels + output_channel]);
      EXPECT_FLOAT_EQ(packed_biases[output_channel],
                      bias[group * output_channels + output_channel]);
    }
  }

  // A missing fully-connected bias is represented as a null pointer. KleidiAI
  // must pack it identically to an explicit all-zero bias.
  std::vector<float> zero_bias(groups * output_channels, 0.0f);
  std::fill(grouped_packed_weights.begin(), grouped_packed_weights.end(),
            UINT8_C(0xA5));
  std::fill(expected_packed_weights.begin(), expected_packed_weights.end(),
            UINT8_C(0xA5));
  xnn_pack_kai_qs2_weights_and_biases_sme2(
      /*flags=*/0, &gemm_config, input_channels, output_channels, groups,
      /*unused_block_size=*/0, /*k_stride=*/input_channels,
      /*accumulator_init=*/nullptr, weights.data(),
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0,
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/scale.data(),
      /*extra_data1_element_size=*/sizeof(float),
      grouped_packed_weights.data(), /*params=*/nullptr);
  xnn_pack_kai_qs2_weights_and_biases_sme2(
      /*flags=*/0, &gemm_config, input_channels, output_channels, groups,
      /*unused_block_size=*/0, /*k_stride=*/input_channels,
      /*accumulator_init=*/zero_bias.data(), weights.data(),
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0,
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/scale.data(),
      /*extra_data1_element_size=*/sizeof(float),
      expected_packed_weights.data(), /*params=*/nullptr);
  EXPECT_THAT(grouped_packed_weights,
              ElementsAreArray(expected_packed_weights));
}
#endif  // XNN_ENABLE_ARM_SME2 && XNN_ENABLE_KLEIDIAI

#if XNN_ARCH_ARM64 && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2) && \
    (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE)
static void set_packed_i4(std::vector<uint8_t>& data, size_t byte_offset,
                          size_t index, uint8_t value) {
  uint8_t& byte = data[byte_offset + (index >> 1)];
  if ((index & 1) == 0) {
    byte = (byte & 0xF0) | (value & 0x0F);
  } else {
    byte = (byte & 0x0F) | ((value & 0x0F) << 4);
  }
}

TEST(PACK_KAI_QS8_QC4W_WEIGHTS_AND_BIASES_SME2, groups_gt_1_goi_w) {
#if XNN_ENABLE_KLEIDIAI
#if XNN_ENABLE_ARM_SME2
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const size_t nr =
      xnn_pqs8_qc4w_gemm_minmax_fp32_ukernel_32x32c4__neonsme2_get_nr();
#else
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t nr =
      xnn_pqs8_qc8w_gemm_minmax_ukernel_32x32c4__neonsme_get_nr();
#endif
#else
  const size_t nr = 8;
#endif
  const size_t groups = 2;
  const size_t output_channels = 3;
  const size_t input_channels = 5;
  const size_t input_channel_stride = input_channels;
  const size_t weights_row_stride = (input_channel_stride + 1) / 2;
  const size_t weights_group_stride = output_channels * weights_row_stride;

  std::vector<uint8_t> weights(groups * weights_group_stride, 0x88);
  for (size_t group = 0; group < groups; group++) {
    for (size_t output_channel = 0; output_channel < output_channels;
         output_channel++) {
      for (size_t input_channel = 0; input_channel < input_channels;
           input_channel++) {
        const size_t byte_offset =
            group * weights_group_stride + output_channel * weights_row_stride;
        const uint8_t value =
            static_cast<uint8_t>(group * 7 + output_channel * 3 +
                                 input_channel);
        set_packed_i4(weights, byte_offset, input_channel, value);
      }
    }
  }

  std::vector<int32_t> bias(groups * output_channels);
  std::iota(bias.begin(), bias.end(), 10);
  std::vector<int32_t> zero_bias(groups * output_channels);
  std::vector<float> scale(groups * output_channels);
  std::iota(scale.begin(), scale.end(), 1.0f);

  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 2;
  gemm_config.log2_sr = 0;

  const size_t packed_stride =
      xnn_packed_stride_kai_qs8_qc4w_weights_and_biases_sme2(
          &gemm_config, input_channels, /*unused_block_size=*/0,
          input_channel_stride, /*extra_bytes=*/0);
  const size_t packed_group_size =
      round_up(output_channels, gemm_config.nr) * packed_stride;
  const size_t packed_size = groups * packed_group_size;
  std::vector<uint8_t> grouped_packed_weights(packed_size, 0xA5);
  std::vector<uint8_t> expected_packed_weights(packed_size, 0xA5);
  auto params = xnn_qs8_qc4w_packing_params{1, 0x8};

  xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
      /*flags=*/0, &gemm_config, input_channels, output_channels, groups,
      /*unused_block_size=*/0, input_channel_stride, bias.data(),
      weights.data(), /*init_extra_data0_fn=*/nullptr, scale.data(),
      sizeof(float), /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
      /*extra_data1_element_size=*/0, grouped_packed_weights.data(), &params);

  for (size_t group = 0; group < groups; group++) {
    xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
        /*flags=*/0, &gemm_config, input_channels, output_channels,
        /*groups=*/1, /*unused_block_size=*/0, input_channel_stride,
        bias.data() + group * output_channels,
        weights.data() + group * weights_group_stride,
        /*init_extra_data0_fn=*/nullptr,
        scale.data() + group * output_channels, sizeof(float),
        /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
        /*extra_data1_element_size=*/0,
        expected_packed_weights.data() + group * packed_group_size, &params);
  }
  EXPECT_THAT(grouped_packed_weights,
              ElementsAreArray(expected_packed_weights));

  std::fill(grouped_packed_weights.begin(), grouped_packed_weights.end(), 0xA5);
  std::fill(expected_packed_weights.begin(), expected_packed_weights.end(),
            0xA5);
  xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
      /*flags=*/0, &gemm_config, input_channels, output_channels, groups,
      /*unused_block_size=*/0, input_channel_stride,
      /*accumulator_init=*/zero_bias.data(), weights.data(),
      /*init_extra_data0_fn=*/nullptr, scale.data(), sizeof(float),
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
      /*extra_data1_element_size=*/0, grouped_packed_weights.data(), &params);

  for (size_t group = 0; group < groups; group++) {
    xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
        /*flags=*/0, &gemm_config, input_channels, output_channels,
        /*groups=*/1, /*unused_block_size=*/0, input_channel_stride,
        /*accumulator_init=*/zero_bias.data() + group * output_channels,
        weights.data() + group * weights_group_stride,
        /*init_extra_data0_fn=*/nullptr,
        scale.data() + group * output_channels, sizeof(float),
        /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
        /*extra_data1_element_size=*/0,
        expected_packed_weights.data() + group * packed_group_size, &params);
  }
  EXPECT_THAT(grouped_packed_weights,
              ElementsAreArray(expected_packed_weights));

  params.kernel_zero_point = 0;
  std::fill(grouped_packed_weights.begin(), grouped_packed_weights.end(), 0xA5);
  std::fill(expected_packed_weights.begin(), expected_packed_weights.end(),
            0xA5);
  xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
      /*flags=*/0, &gemm_config, input_channels, output_channels, groups,
      /*unused_block_size=*/0, input_channel_stride, bias.data(),
      weights.data(), /*init_extra_data0_fn=*/nullptr, scale.data(),
      sizeof(float), /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
      /*extra_data1_element_size=*/0, grouped_packed_weights.data(), &params);

  for (size_t group = 0; group < groups; group++) {
    xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
        /*flags=*/0, &gemm_config, input_channels, output_channels,
        /*groups=*/1, /*unused_block_size=*/0, input_channel_stride,
        bias.data() + group * output_channels,
        weights.data() + group * weights_group_stride,
        /*init_extra_data0_fn=*/nullptr,
        scale.data() + group * output_channels, sizeof(float),
        /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
        /*extra_data1_element_size=*/0,
        expected_packed_weights.data() + group * packed_group_size, &params);
  }
  EXPECT_THAT(grouped_packed_weights,
              ElementsAreArray(expected_packed_weights));
}

TEST(PACK_KAI_QS8_QC4W_WEIGHTS_AND_BIASES_SME2, unaligned_packed_weights) {
#if XNN_ENABLE_KLEIDIAI
#if XNN_ENABLE_ARM_SME2
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme2);
  const size_t nr =
      xnn_pqs8_qc4w_gemm_minmax_fp32_ukernel_32x32c4__neonsme2_get_nr();
#else
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t nr =
      xnn_pqs8_qc8w_gemm_minmax_ukernel_32x32c4__neonsme_get_nr();
#endif
#else
  const size_t nr = 8;
#endif
  const size_t kc = 35;
  const size_t nc = 6;
  const size_t weights_row_stride = (kc + 1) / 2;
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 2;
  gemm_config.log2_sr = 0;

  const size_t stride = xnn_packed_stride_kai_qs8_qc4w_weights_and_biases_sme2(
      &gemm_config, kc, /*unused_block_size=*/0, kc, /*extra_bytes=*/0);
  const size_t packed_size = round_up(nc, nr) * stride;

  std::vector<uint8_t> weights(nc * weights_row_stride, 0x88);
  for (size_t n = 0; n < nc; n++) {
    for (size_t k = 0; k < kc; k++) {
      set_packed_i4(weights, n * weights_row_stride, k,
                    static_cast<uint8_t>((n * 5 + k * 3 + 1) & 0xF));
    }
  }
  std::vector<int32_t> bias = {100, -200, 300, -400, 500, -600};
  std::vector<float> scale = {0.25f, 0.5f, 1.25f, 2.5f, 0.125f, 3.0f};

  for (uint8_t kernel_zero_point : {UINT8_C(8), UINT8_C(0)}) {
    const xnn_qs8_qc4w_packing_params params = {
        /*input_zero_point=*/3, kernel_zero_point};
    std::vector<uint8_t> aligned_buf(packed_size, 0xAA);
    std::vector<uint8_t> unaligned_buf(packed_size + 4, 0x55);

    xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
        /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
        /*unused_block_size=*/0, kc, bias.data(), weights.data(),
        /*init_extra_data0_fn=*/nullptr, scale.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
        aligned_buf.data(), &params);
    xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
        /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
        /*unused_block_size=*/0, kc, bias.data(), weights.data(),
        /*init_extra_data0_fn=*/nullptr, scale.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
        unaligned_buf.data() + 1, &params);

    EXPECT_EQ(unaligned_buf[0], 0x55);
    EXPECT_EQ(unaligned_buf[1 + packed_size], 0x55);
    EXPECT_TRUE(std::equal(aligned_buf.begin(), aligned_buf.end(),
                           unaligned_buf.begin() + 1));
  }
}

TEST(PACK_KAI_QS8_QC4W_WEIGHTS_AND_BIASES_SME2,
     rejects_invalid_kernel_zero_point) {
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 1;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;

  const int32_t bias = 0;
  const uint8_t weights = 0;
  const float scale = 1.0f;
  std::vector<uint8_t> packed_weights(64, 0xA5);
  const auto params = xnn_qs8_qc4w_packing_params{
      /*input_zero_point=*/0, /*kernel_zero_point=*/7};

  xnn_pack_kai_qs8_qc4w_weights_and_biases_sme2(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/1, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, &bias, &weights, /*init_extra_data0_fn=*/nullptr, &scale,
      sizeof(float), /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
      /*extra_data1_element_size=*/0, packed_weights.data(), &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}
#endif  // XNN_ARCH_ARM64 && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2) &&
        // (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE)

#if XNN_ENABLE_KLEIDIAI
class FailingAllocatorGuard {
 public:
  explicit FailingAllocatorGuard(size_t fail_threshold_bytes)
      : saved_allocator_(xnn_params.allocator),
        fail_threshold_bytes_(fail_threshold_bytes) {
    xnn_params.allocator = xnn_default_allocator;
    xnn_params.allocator.context = this;
    xnn_params.allocator.allocate = Allocate;
    xnn_params.allocator.deallocate = Deallocate;
  }
  ~FailingAllocatorGuard() { xnn_params.allocator = saved_allocator_; }

  FailingAllocatorGuard(const FailingAllocatorGuard&) = delete;
  FailingAllocatorGuard& operator=(const FailingAllocatorGuard&) = delete;

 private:
  static void* Allocate(void* context, size_t size) {
    auto* self = static_cast<FailingAllocatorGuard*>(context);
    if (size >= self->fail_threshold_bytes_) {
      return nullptr;
    }
    return xnn_default_allocator.allocate(xnn_default_allocator.context, size);
  }
  static void Deallocate(void* context, void* pointer) {
    xnn_default_allocator.deallocate(xnn_default_allocator.context, pointer);
  }

  const struct xnn_allocator saved_allocator_;
  const size_t fail_threshold_bytes_;
};

TEST(PACK_KAI_F16_CONV_GOKI_W_SME, null_bias_oom) {
  FailingAllocatorGuard allocator_guard(/*fail_threshold_bytes=*/1u << 20);
  constexpr size_t g = 1u << 20;
  constexpr size_t nc = 1;
  constexpr size_t ks = 1;
  constexpr size_t kc = 1;
  const uint16_t kernel[1] = {0x3800};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f16_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, /*b=*/nullptr,
      /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0,
      /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QS8_CONV_GOKI_W_SME, null_bias_oom) {
  FailingAllocatorGuard allocator_guard(/*fail_threshold_bytes=*/1u << 20);
  constexpr size_t g = 1u << 20;
  constexpr size_t nc = 1;
  constexpr size_t ks = 1;
  constexpr size_t kc = 1;
  const int8_t kernel[1] = {1};
  const float scale[1] = {1.0f};
  const xnn_qs8_packing_params params = {/*input_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qs8_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, /*b=*/nullptr,
      scale, packed_weights.data(), /*extra_bytes=*/0, &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_PF32_CONV_GOKI_W_SME, null_bias_oom) {
  FailingAllocatorGuard allocator_guard(/*fail_threshold_bytes=*/1u << 20);
  constexpr size_t g = 1u << 20;
  constexpr size_t nc = 1;
  constexpr size_t ks = 1;
  constexpr size_t kc = 1;
  const float kernel[1] = {0.5f};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_pf32_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, /*b=*/nullptr,
      /*scale=*/nullptr, reinterpret_cast<float*>(packed_weights.data()),
      /*extra_bytes=*/0, /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F32_WEIGHTS_AND_BIASES_SME2, null_bias_oom) {
  FailingAllocatorGuard allocator_guard(/*fail_threshold_bytes=*/1u << 20);
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const float weights[1] = {0.5f};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f32_weights_and_biases_sme2(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/1u << 18, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F16_CONV_GOKI_W_SME, integer_overflow) {
  constexpr size_t g = 1;
  constexpr size_t nc = 2;
  constexpr size_t ks = SIZE_MAX;
  constexpr size_t kc = 2;
  const uint16_t kernel[1] = {0x3800};
  const uint16_t bias[2] = {0x3800, 0x3800};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f16_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, bias,
      /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0,
      /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F16_CONV_GOKI_W_SME, bias_overflow) {
  constexpr size_t g = SIZE_MAX;
  constexpr size_t nc = 2;
  constexpr size_t ks = 1;
  constexpr size_t kc = 1;
  const uint16_t kernel[1] = {0x3800};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f16_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, /*b=*/nullptr,
      /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0,
      /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QS8_CONV_GOKI_W_SME, integer_overflow) {
  constexpr size_t g = 1;
  constexpr size_t nc = 2;
  constexpr size_t ks = SIZE_MAX;
  constexpr size_t kc = 2;
  const int8_t kernel[1] = {1};
  const int32_t bias[2] = {0, 0};
  const float scale[2] = {1.0f, 1.0f};
  const xnn_qs8_packing_params params = {/*input_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qs8_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, bias,
      scale, packed_weights.data(), /*extra_bytes=*/0, &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QS8_CONV_GOKI_W_SME, bias_overflow) {
  constexpr size_t g = SIZE_MAX;
  constexpr size_t nc = 2;
  constexpr size_t ks = 1;
  constexpr size_t kc = 1;
  const int8_t kernel[1] = {1};
  const float scale[1] = {1.0f};
  const xnn_qs8_packing_params params = {/*input_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qs8_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, /*b=*/nullptr,
      scale, packed_weights.data(), /*extra_bytes=*/0, &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_PF32_CONV_GOKI_W_SME, integer_overflow) {
  constexpr size_t g = 1;
  constexpr size_t nc = 2;
  constexpr size_t ks = SIZE_MAX;
  constexpr size_t kc = 2;
  const float kernel[1] = {0.5f};
  const float bias[2] = {0.0f, 0.0f};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_pf32_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, bias,
      /*scale=*/nullptr, reinterpret_cast<float*>(packed_weights.data()),
      /*extra_bytes=*/0, /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_PF32_CONV_GOKI_W_SME, bias_overflow) {
  constexpr size_t g = SIZE_MAX;
  constexpr size_t nc = 2;
  constexpr size_t ks = 1;
  constexpr size_t kc = 1;
  const float kernel[1] = {0.5f};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_pf32_conv_goki_w_sme(
      g, nc, ks, kc, /*nr=*/16, /*kr=*/1, /*sr=*/1, kernel, /*b=*/nullptr,
      /*scale=*/nullptr, reinterpret_cast<float*>(packed_weights.data()),
      /*extra_bytes=*/0, /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F16_WEIGHTS_AND_BIASES, null_bias_oom) {
  FailingAllocatorGuard allocator_guard(/*fail_threshold_bytes=*/1u << 20);
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const uint16_t weights[1] = {0x3800};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f16_weights_and_biases(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/1u << 20, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F16_WEIGHTS_AND_BIASES, bias_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const uint16_t weights[1] = {0x3800};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f16_weights_and_biases(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/SIZE_MAX, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F16_WEIGHTS_AND_BIASES, weights_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const uint16_t weights[1] = {0x3800};
  const uint16_t bias[2] = {0x3800, 0x3800};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f16_weights_and_biases(
      /*flags=*/0, &gemm_config, /*input_channels=*/SIZE_MAX,
      /*output_channels=*/2, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/bias, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME, null_bias_oom) {
  FailingAllocatorGuard allocator_guard(/*fail_threshold_bytes=*/1u << 20);
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const int8_t weights[1] = {1};
  const xnn_qs8_packing_params params = {/*input_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/1u << 19, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME, bias_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const int8_t weights[1] = {1};
  const xnn_qs8_packing_params params = {/*input_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/SIZE_MAX, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME, weights_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const int8_t weights[1] = {1};
  const int32_t bias[2] = {0, 0};
  const xnn_qs8_packing_params params = {/*input_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, /*input_channels=*/SIZE_MAX,
      /*output_channels=*/2, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/bias, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F32_WEIGHTS_AND_BIASES_SME, null_bias_oom) {
  FailingAllocatorGuard allocator_guard(/*fail_threshold_bytes=*/1u << 20);
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const float weights[1] = {0.5f};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f32_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/1u << 19, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F32_WEIGHTS_AND_BIASES_SME, bias_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const float weights[1] = {0.5f};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f32_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/SIZE_MAX, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_F32_WEIGHTS_AND_BIASES_SME, weights_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const float weights[1] = {0.5f};
  const float bias[2] = {0.0f, 0.0f};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_f32_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, /*input_channels=*/SIZE_MAX,
      /*output_channels=*/2, /*groups=*/1, /*unused_block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/bias, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), /*params=*/nullptr);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QS4_WEIGHTS_AND_BIASES_SME, null_bias_oom) {
  FailingAllocatorGuard allocator_guard(/*fail_threshold_bytes=*/1u << 20);
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const uint8_t weights[1] = {1};
  const xnn_qs8_qc4w_packing_params params = {/*input_zero_point=*/1,
                                              /*kernel_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qs4_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/1u << 19, /*groups=*/1, /*unused_block_size=*/0,
      /*unused_k_stride=*/0, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QS4_WEIGHTS_AND_BIASES_SME, bias_overflow) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const uint8_t weights[1] = {1};
  const xnn_qs8_qc4w_packing_params params = {/*input_zero_point=*/1,
                                              /*kernel_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qs4_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/SIZE_MAX, /*groups=*/1, /*unused_block_size=*/0,
      /*unused_k_stride=*/0, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}

TEST(PACK_KAI_QB4_WEIGHTS_AND_BIASES, zero_block_size) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 0;
  gemm_config.log2_sr = 0;
  const uint8_t weights[1] = {1};
  const xnn_qs8_qc4w_packing_params params = {/*input_zero_point=*/1,
                                              /*kernel_zero_point=*/0};
  std::vector<uint8_t> packed_weights(64, 0xA5);

  xnn_pack_kai_qb4_weights_and_biases(
      /*flags=*/0, &gemm_config, /*input_channels=*/1,
      /*output_channels=*/1, /*groups=*/1, /*block_size=*/0,
      /*k_stride=*/1, /*accumulator_init=*/nullptr, weights,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
      packed_weights.data(), &params);

  EXPECT_TRUE(std::all_of(packed_weights.cbegin(), packed_weights.cend(),
                          [](uint8_t value) { return value == 0xA5; }));
}
#endif  // XNN_ENABLE_KLEIDIAI

#if XNN_ARCH_ARM64 && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2) && \
    (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE)
TEST(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME, unaligned_packed_weights) {
#if XNN_ENABLE_KLEIDIAI
#if XNN_ENABLE_ARM_SME
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t nr =
      xnn_pqs8_qc8w_gemm_minmax_ukernel_32x32c4__neonsme_get_nr();
#else
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme | xnn_arch_arm_sme2);
  const size_t nr =
      xnn_pqs8_qc8w_gemm_minmax_ukernel_32x32c4__neonsme2_get_nr();
#endif
#else
  const size_t nr = 8;
#endif
  const size_t kc = 5;
  const size_t nc = 6;
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 2;
  gemm_config.log2_sr = 0;

  const size_t stride = xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
      &gemm_config, kc, /*unused_block_size=*/0, /*unused_k_stride=*/0,
      /*extra_bytes=*/0);
  const size_t packed_size = round_up(nc, nr) * stride;

  std::vector<int8_t> weights(nc * kc);
  std::iota(weights.begin(), weights.end(), -10);
  std::vector<int32_t> bias = {100, -200, 300, -400, 500, -600};
  std::vector<float> scale = {0.25f, 0.5f, 1.25f, 2.5f, 0.125f, 3.0f};
  const xnn_qs8_packing_params params = {/*input_zero_point=*/3};

  std::vector<uint8_t> aligned_buf(packed_size, 0xAA);
  std::vector<uint8_t> unaligned_buf(packed_size + 4, 0x55);

  xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
      /*unused_block_size=*/0, /*k_stride=*/kc, bias.data(), weights.data(),
      /*init_extra_data0_fn=*/nullptr, scale.data(), sizeof(float),
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
      aligned_buf.data(), &params);
  xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
      /*unused_block_size=*/0, /*k_stride=*/kc, bias.data(), weights.data(),
      /*init_extra_data0_fn=*/nullptr, scale.data(), sizeof(float),
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
      unaligned_buf.data() + 1, &params);

  EXPECT_EQ(unaligned_buf[0], 0x55);
  EXPECT_EQ(unaligned_buf[1 + packed_size], 0x55);
  EXPECT_TRUE(std::equal(aligned_buf.begin(), aligned_buf.end(),
                         unaligned_buf.begin() + 1));
}

#if XNN_ENABLE_KLEIDIAI
TEST(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME, nxk_matches_reference) {
  auto pack_ref = [](size_t groups, size_t nc, size_t kc, size_t nr,
                     size_t k_stride, const int8_t* weights,
                     const int32_t* bias, const float* scale,
                     int8_t input_zero_point, uint8_t* out) {
    const size_t k_rounded = round_up_po2(kc, 4);
    const size_t block_stride =
        nr * (sizeof(int32_t) + k_rounded + sizeof(float));
    const size_t num_blocks = divide_round_up(nc, nr);
    const size_t rhs_row_stride = k_stride != 0 ? k_stride : kc;
    for (size_t g = 0; g < groups; ++g) {
      const int8_t* rhs = weights + g * nc * rhs_row_stride;
      const int32_t* g_bias = bias != nullptr ? bias + g * nc : nullptr;
      const float* g_scale = scale != nullptr ? scale + g * nc : nullptr;
      uint8_t* packed = out + g * num_blocks * block_stride;
      for (size_t block = 0; block < num_blocks; ++block) {
        int8_t* dst_weights =
            reinterpret_cast<int8_t*>(packed + nr * sizeof(int32_t));
        uint8_t* dst_scales = packed + nr * sizeof(int32_t) + nr * k_rounded;
        for (size_t nr_idx = 0; nr_idx < nr; ++nr_idx) {
          const size_t n_idx = block * nr + nr_idx;
          if (n_idx < nc) {
            int32_t sum = 0;
            for (size_t k_idx = 0; k_idx < k_rounded; ++k_idx) {
              const int8_t v =
                  k_idx < kc ? rhs[n_idx * rhs_row_stride + k_idx] : 0;
              dst_weights[(k_idx / 4) * (nr * 4) + nr_idx * 4 + (k_idx % 4)] =
                  v;
              sum += static_cast<int32_t>(v);
            }
            const int32_t b_val = g_bias != nullptr ? g_bias[n_idx] : 0;
            const int32_t packed_bias = static_cast<int32_t>(
                static_cast<uint32_t>(b_val) -
                static_cast<uint32_t>(static_cast<int32_t>(input_zero_point)) *
                    static_cast<uint32_t>(sum));
            std::memcpy(packed + nr_idx * sizeof(int32_t), &packed_bias,
                        sizeof(int32_t));
            const float s_val = g_scale != nullptr ? g_scale[n_idx] : 1.0f;
            std::memcpy(dst_scales + nr_idx * sizeof(float), &s_val,
                        sizeof(float));
          } else {
            for (size_t k_idx = 0; k_idx < k_rounded; ++k_idx) {
              dst_weights[(k_idx / 4) * (nr * 4) + nr_idx * 4 + (k_idx % 4)] =
                  0;
            }
            const int32_t zero_i32 = 0;
            const float zero_f32 = 0.0f;
            std::memcpy(packed + nr_idx * sizeof(int32_t), &zero_i32,
                        sizeof(int32_t));
            std::memcpy(dst_scales + nr_idx * sizeof(float), &zero_f32,
                        sizeof(float));
          }
        }
        packed += block_stride;
      }
    }
  };

  for (const uint32_t nr : {uint32_t{8}, uint32_t{16}, uint32_t{32},
                            uint32_t{64}}) {
    struct xnn_gemm_config gemm_config = {};
    gemm_config.nr = nr;
    gemm_config.log2_kr = 2;
    gemm_config.log2_sr = 0;
    for (const size_t kc : {size_t{1}, size_t{3}, size_t{4}, size_t{5},
                            size_t{15}, size_t{16}, size_t{17}, size_t{31},
                            size_t{32}, size_t{33}, size_t{63}, size_t{64},
                            size_t{65}, size_t{101}}) {
      const size_t stride = sizeof(int32_t) + round_up_po2(kc, 4) +
                            sizeof(float);
      for (const size_t nc : {size_t{1}, size_t{3}, size_t{7}, size_t{17},
                              size_t{33}}) {
        for (const size_t k_pad : {size_t{0}, size_t{11}}) {
          const size_t groups = k_pad == 0 ? 1 : 2;
          const size_t k_stride = kc + k_pad;
          const size_t packed_size = groups * round_up(nc, nr) * stride;
          xnnpack::Buffer<int8_t> weights(groups * nc * k_stride, int8_t{127});
          xnnpack::Buffer<int32_t> biases(groups * nc);
          xnnpack::Buffer<float> scales(groups * nc);
          for (size_t g = 0; g < groups; ++g) {
            for (size_t n = 0; n < nc; ++n) {
              biases[g * nc + n] = -1000 + static_cast<int32_t>(g * nc + n) * 37;
              scales[g * nc + n] =
                  0.125f * static_cast<float>(((g * nc + n) % 17) + 1);
              for (size_t k = 0; k < kc; ++k) {
                weights[(g * nc + n) * k_stride + k] = static_cast<int8_t>(
                    ((g * 41 + n * 29 + k * 19 + 3) & 0xFF) - 128);
              }
            }
          }
          for (const bool with_bias : {true, false}) {
            const xnn_qs8_packing_params params = {/*input_zero_point=*/-17};
            xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> expected(
                packed_size, uint8_t{0xCC});
            xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> actual(
                packed_size + 4, uint8_t{0x55});
            const int32_t* bias_ptr = with_bias ? biases.data() : nullptr;
            pack_ref(groups, nc, kc, nr, k_stride, weights.data(), bias_ptr,
                     scales.data(), params.input_zero_point, expected.data());
            xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
                /*flags=*/0, &gemm_config, kc, nc, groups,
                /*unused_block_size=*/0, k_stride, bias_ptr, weights.data(),
                /*init_extra_data0_fn=*/nullptr, scales.data(), sizeof(float),
                /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
                actual.data() + 1, &params);
            EXPECT_EQ(actual[0], 0x55);
            EXPECT_EQ(actual[1 + packed_size], 0x55);
            ASSERT_TRUE(std::equal(expected.begin(), expected.end(),
                                   actual.begin() + 1))
                << "Mismatch for nr=" << nr << " nc=" << nc << " kc=" << kc
                << " k_stride=" << k_stride << " with_bias=" << with_bias;
          }
        }
      }
    }
  }
}

TEST(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME, nxk_matches_kxn) {
#if XNN_ENABLE_ARM_SME
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme);
  const size_t nr =
      xnn_pqs8_qc8w_gemm_minmax_ukernel_32x32c4__neonsme_get_nr();
#else
  TEST_REQUIRES_ARCH_FLAGS(xnn_arch_arm_sme | xnn_arch_arm_sme2);
  const size_t nr =
      xnn_pqs8_qc8w_gemm_minmax_ukernel_32x32c4__neonsme2_get_nr();
#endif
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 2;
  gemm_config.log2_sr = 0;

  for (const size_t kc : {size_t{1}, size_t{3}, size_t{4}, size_t{5},
                          size_t{15}, size_t{16}, size_t{17}, size_t{31},
                          size_t{32}, size_t{33}, size_t{63}, size_t{64},
                          size_t{65}, size_t{101}}) {
    const size_t stride = xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
        &gemm_config, kc, /*unused_block_size=*/0, /*unused_k_stride=*/0,
        /*extra_bytes=*/0);
    for (const size_t nc : {size_t{1}, size_t{3}, size_t{7}, size_t{17},
                            size_t{33}, size_t{65}}) {
      const size_t packed_size = round_up(nc, nr) * stride;
      xnnpack::Buffer<int8_t> weights_nxk(nc * kc);
      xnnpack::Buffer<int8_t> weights_kxn(kc * nc);
      xnnpack::Buffer<int32_t> biases(nc);
      xnnpack::Buffer<float> scales(nc);
      for (size_t n = 0; n < nc; ++n) {
        biases[n] = -1000 + static_cast<int32_t>(n) * 37;
        scales[n] = 0.125f * static_cast<float>((n % 17) + 1);
        for (size_t k = 0; k < kc; ++k) {
          const int8_t v =
              static_cast<int8_t>(((n * 29 + k * 19 + 3) & 0xFF) - 128);
          weights_nxk[n * kc + k] = v;
          weights_kxn[k * nc + n] = v;
        }
      }
      for (const int8_t izp :
           {int8_t{1}, int8_t{0}, int8_t{-128}, int8_t{127}}) {
        const xnn_qs8_packing_params params = {izp};
        for (const bool with_bias : {true, false}) {
          const int32_t* bias_ptr = with_bias ? biases.data() : nullptr;
          xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
              packed_size, uint8_t{0xCC});
          xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(
              packed_size, uint8_t{0xAA});
          xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
              XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, /*groups=*/1,
              /*unused_block_size=*/0, /*k_stride=*/nc, bias_ptr,
              weights_kxn.data(), /*init_extra_data0_fn=*/nullptr,
              scales.data(), sizeof(float), /*init_extra_data1_fn=*/nullptr,
              /*extra_data1=*/nullptr, 0, packed_kxn.data(), &params);
          xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
              /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
              /*unused_block_size=*/0, /*k_stride=*/kc, bias_ptr,
              weights_nxk.data(), /*init_extra_data0_fn=*/nullptr,
              scales.data(), sizeof(float), /*init_extra_data1_fn=*/nullptr,
              /*extra_data1=*/nullptr, 0, packed_nxk.data(), &params);
          ASSERT_TRUE(std::equal(packed_nxk.begin(), packed_nxk.end(),
                                 packed_kxn.begin()))
              << "Mismatch for nr=" << nr << " nc=" << nc << " kc=" << kc
              << " izp=" << static_cast<int>(izp) << " with_bias=" << with_bias;
        }
      }
    }
  }
}
#endif  // XNN_ENABLE_KLEIDIAI

#if !XNN_ENABLE_KLEIDIAI
TEST(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME, null_scale) {
  const size_t nr = 8;
  const size_t kc = 5;
  const size_t nc = 6;
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 2;
  gemm_config.log2_sr = 0;

  const size_t stride = xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
      &gemm_config, kc, /*unused_block_size=*/0, /*unused_k_stride=*/0,
      /*extra_bytes=*/0);
  const size_t packed_size = round_up(nc, nr) * stride;

  std::vector<int8_t> weights(nc * kc);
  std::iota(weights.begin(), weights.end(), -10);
  std::vector<int32_t> bias = {100, -200, 300, -400, 500, -600};
  std::vector<float> unit_scale(nc, 1.0f);
  const xnn_qs8_packing_params params = {/*input_zero_point=*/3};

  std::vector<uint8_t> null_scale_buf(packed_size, 0xAA);
  std::vector<uint8_t> unit_scale_buf(packed_size, 0x55);

  xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
      /*unused_block_size=*/0, /*k_stride=*/kc, bias.data(), weights.data(),
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr, sizeof(float),
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
      null_scale_buf.data(), &params);
  xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
      /*unused_block_size=*/0, /*k_stride=*/kc, bias.data(), weights.data(),
      /*init_extra_data0_fn=*/nullptr, unit_scale.data(), sizeof(float),
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
      unit_scale_buf.data(), &params);

  EXPECT_THAT(null_scale_buf, ElementsAreArray(unit_scale_buf));

  const size_t k_rounded = round_up_po2(kc, 4);
  const size_t scales_offset = nr * sizeof(int32_t) + nr * k_rounded;
  for (size_t i = 0; i < nr; i++) {
    float packed_scale = -1.0f;
    std::memcpy(&packed_scale,
                null_scale_buf.data() + scales_offset + i * sizeof(float),
                sizeof(float));
    EXPECT_FLOAT_EQ(packed_scale, i < nc ? 1.0f : 0.0f);
  }
}

class PackKaiQs8Qc8wSmeAcleTest : public testing::TestWithParam<uint32_t> {
 protected:
  xnn_gemm_config GemmConfig() const {
    struct xnn_gemm_config gemm_config = {};
    gemm_config.nr = GetParam();
    gemm_config.log2_kr = 2;
    gemm_config.log2_sr = 0;
    return gemm_config;
  }
};

std::string PackKaiQs8Qc8wSmeAcleTestName(
    const testing::TestParamInfo<uint32_t>& info) {
  return "nr" + std::to_string(info.param);
}

constexpr uint32_t kPackKaiQs8Qc8wSmeAcleNrs[] = {4,  8,  12, 16, 20,
                                                   24, 28, 32, 36, 64};

TEST_P(PackKaiQs8Qc8wSmeAcleTest, nxk_matches_kxn) {
  const xnn_gemm_config gemm_config = GemmConfig();

  for (const size_t kc : {size_t{1}, size_t{2}, size_t{3}, size_t{4},
                          size_t{5}, size_t{7}, size_t{8}, size_t{15},
                          size_t{16}, size_t{17}, size_t{31}, size_t{32},
                          size_t{33}, size_t{35}, size_t{48}, size_t{63},
                          size_t{64}, size_t{65}, size_t{101}}) {
    const size_t stride = xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
        &gemm_config, kc, /*unused_block_size=*/0, /*unused_k_stride=*/0,
        /*extra_bytes=*/0);
    ASSERT_GT(stride, 0u);

    for (const size_t nc : {size_t{1}, size_t{3}, size_t{4}, size_t{5},
                            size_t{7}, size_t{8}, size_t{17}, size_t{33},
                            size_t{65}}) {
      const size_t packed_size = round_up(nc, gemm_config.nr) * stride;
      xnnpack::Buffer<int8_t> weights_nxk(nc * kc);
      xnnpack::Buffer<int8_t> weights_kxn(kc * nc);
      xnnpack::Buffer<int32_t> biases(nc);
      xnnpack::Buffer<float> scales(nc);

      for (size_t n = 0; n < nc; ++n) {
        biases[n] = -1000 + static_cast<int32_t>(n) * 37;
        scales[n] = 0.125f * static_cast<float>((n % 17) + 1);
        for (size_t k = 0; k < kc; ++k) {
          const int8_t v =
              static_cast<int8_t>(((n * 29 + k * 19 + 3) & 0xFF) - 128);
          weights_nxk[n * kc + k] = v;
          weights_kxn[k * nc + n] = v;
        }
      }

      for (const int8_t izp :
           {int8_t{1}, int8_t{0}, int8_t{-128}, int8_t{127}}) {
        const xnn_qs8_packing_params params = {izp};
        for (const bool with_bias : {true, false}) {
          for (const bool with_scale : {true, false}) {
            const int32_t* bias_ptr = with_bias ? biases.data() : nullptr;
            const float* scale_ptr = with_scale ? scales.data() : nullptr;

            xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
                packed_size, uint8_t{0xCC});
            xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(
                packed_size, uint8_t{0xAA});

            xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
                XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, /*groups=*/1,
                /*unused_block_size=*/0, /*k_stride=*/nc, bias_ptr,
                weights_kxn.data(), /*init_extra_data0_fn=*/nullptr, scale_ptr,
                sizeof(float), /*init_extra_data1_fn=*/nullptr,
                /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
                packed_kxn.data(), &params);
            xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
                /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
                /*unused_block_size=*/0, /*k_stride=*/kc, bias_ptr,
                weights_nxk.data(), /*init_extra_data0_fn=*/nullptr, scale_ptr,
                sizeof(float), /*init_extra_data1_fn=*/nullptr,
                /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
                packed_nxk.data(), &params);

            ASSERT_TRUE(std::equal(packed_nxk.begin(), packed_nxk.end(),
                                   packed_kxn.begin()))
                << "Mismatch for nr=" << gemm_config.nr << " nc=" << nc
                << " kc=" << kc << " izp=" << static_cast<int>(izp)
                << " with_bias=" << with_bias << " with_scale=" << with_scale;
          }
        }
      }
    }
  }
}

TEST_P(PackKaiQs8Qc8wSmeAcleTest, large_k_and_unaligned_groups) {
  const xnn_gemm_config gemm_config = GemmConfig();
  constexpr size_t nc = 7;
  constexpr size_t groups = 3;

  for (const size_t kc : {size_t{45}, size_t{1024}, size_t{2063}}) {
    const size_t stride = xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
        &gemm_config, kc, /*unused_block_size=*/0, /*unused_k_stride=*/0,
        /*extra_bytes=*/0);
    const size_t packed_size = groups * round_up(nc, gemm_config.nr) * stride;

    xnnpack::Buffer<int8_t> weights_nxk(groups * nc * kc);
    xnnpack::Buffer<int8_t> weights_kxn(groups * kc * nc);
    xnnpack::Buffer<int32_t> biases(groups * nc);
    xnnpack::Buffer<float> scales(groups * nc);
    for (size_t g = 0; g < groups; ++g) {
      for (size_t n = 0; n < nc; ++n) {
        biases[g * nc + n] =
            (n % 2 == 0) ? INT32_MIN + static_cast<int32_t>(g * 17)
                         : INT32_MAX - static_cast<int32_t>(g * 17);
        scales[g * nc + n] = 0.25f * static_cast<float>(g * nc + n + 1);
        const int8_t val = (n % 2 == 0) ? int8_t{-128} : int8_t{127};
        for (size_t k = 0; k < kc; ++k) {
          weights_nxk[(g * nc + n) * kc + k] = val;
          weights_kxn[(g * kc + k) * nc + n] = val;
        }
      }
    }

    const xnn_qs8_packing_params params = {/*input_zero_point=*/-128};
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> unaligned_kxn(
        packed_size + 4, uint8_t{0xCC});
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> unaligned_nxk(
        packed_size + 4, uint8_t{0x55});

    xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
        XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, groups,
        /*unused_block_size=*/0, /*k_stride=*/nc, biases.data(),
        weights_kxn.data(), /*init_extra_data0_fn=*/nullptr, scales.data(),
        sizeof(float), /*init_extra_data1_fn=*/nullptr,
        /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0,
        unaligned_kxn.data() + 1, &params);
    xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
        /*flags=*/0, &gemm_config, kc, nc, groups, /*unused_block_size=*/0,
        /*k_stride=*/kc, biases.data(), weights_nxk.data(),
        /*init_extra_data0_fn=*/nullptr, scales.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
        /*extra_data1_element_size=*/0, unaligned_nxk.data() + 1, &params);

    EXPECT_EQ(unaligned_nxk[0], 0x55);
    EXPECT_EQ(unaligned_nxk[1 + packed_size], 0x55);
    EXPECT_TRUE(std::equal(unaligned_kxn.begin() + 1,
                           unaligned_kxn.begin() + 1 + packed_size,
                           unaligned_nxk.begin() + 1))
        << "Mismatch for nr=" << gemm_config.nr << " kc=" << kc;
  }
}

TEST_P(PackKaiQs8Qc8wSmeAcleTest, strided_k) {
  const xnn_gemm_config gemm_config = GemmConfig();
  constexpr size_t nc = 7;
  constexpr size_t groups = 2;
  const xnn_qs8_packing_params params = {/*input_zero_point=*/-13};

  for (const size_t kc : {size_t{1}, size_t{5}, size_t{17}, size_t{45},
                          size_t{65}}) {
    const size_t nxk_stride = kc + 13;
    const size_t kxn_stride = nc + 11;
    const size_t stride = xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
        &gemm_config, kc, /*unused_block_size=*/0, /*unused_k_stride=*/0,
        /*extra_bytes=*/0);
    const size_t packed_size = groups * round_up(nc, gemm_config.nr) * stride;

    xnnpack::Buffer<int8_t> weights_nxk_strided(groups * nc * nxk_stride,
                                                int8_t{127});
    xnnpack::Buffer<int8_t> weights_kxn_strided(groups * kc * kxn_stride,
                                                int8_t{-127});
    xnnpack::Buffer<int8_t> weights_nxk_tight(groups * nc * kc);
    xnnpack::Buffer<int32_t> biases(groups * nc);
    xnnpack::Buffer<float> scales(groups * nc);
    for (size_t g = 0; g < groups; ++g) {
      for (size_t n = 0; n < nc; ++n) {
        biases[g * nc + n] = -500 + static_cast<int32_t>(g * nc + n) * 29;
        scales[g * nc + n] = 0.25f * static_cast<float>(g * nc + n + 1);
        for (size_t k = 0; k < kc; ++k) {
          const int8_t v =
              static_cast<int8_t>(((g * 43 + n * 19 + k * 7) & 0xFF) - 128);
          weights_nxk_tight[(g * nc + n) * kc + k] = v;
          weights_nxk_strided[(g * nc + n) * nxk_stride + k] = v;
          weights_kxn_strided[(g * kc + k) * kxn_stride + n] = v;
        }
      }
    }

    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_tight(
        packed_size, uint8_t{0xCC});
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(
        packed_size, uint8_t{0xAA});
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
        packed_size, uint8_t{0xBB});

    xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
        /*flags=*/0, &gemm_config, kc, nc, groups, /*unused_block_size=*/0,
        /*k_stride=*/kc, biases.data(), weights_nxk_tight.data(),
        /*init_extra_data0_fn=*/nullptr, scales.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
        packed_tight.data(), &params);
    xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
        /*flags=*/0, &gemm_config, kc, nc, groups, /*unused_block_size=*/0,
        /*k_stride=*/nxk_stride, biases.data(), weights_nxk_strided.data(),
        /*init_extra_data0_fn=*/nullptr, scales.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr, 0,
        packed_nxk.data(), &params);
    xnn_pack_kai_qs8_qc8w_weights_and_biases_sme(
        XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, groups,
        /*unused_block_size=*/0, /*k_stride=*/kxn_stride, biases.data(),
        weights_kxn_strided.data(), /*init_extra_data0_fn=*/nullptr,
        scales.data(), sizeof(float), /*init_extra_data1_fn=*/nullptr,
        /*extra_data1=*/nullptr, 0, packed_kxn.data(), &params);

    EXPECT_TRUE(std::equal(packed_tight.begin(), packed_tight.end(),
                           packed_nxk.begin()))
        << "Strided NxK mismatch for nr=" << gemm_config.nr << " kc=" << kc;
    EXPECT_TRUE(std::equal(packed_tight.begin(), packed_tight.end(),
                           packed_kxn.begin()))
        << "Strided KxN mismatch for nr=" << gemm_config.nr << " kc=" << kc;
  }
}

INSTANTIATE_TEST_SUITE_P(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME_ACLE,
                         PackKaiQs8Qc8wSmeAcleTest,
                         testing::ValuesIn(kPackKaiQs8Qc8wSmeAcleNrs),
                         PackKaiQs8Qc8wSmeAcleTestName);

TEST(PACK_KAI_QS8_QC8W_WEIGHTS_AND_BIASES_SME_ACLE, stride_overflow) {
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 2;
  gemm_config.log2_sr = 0;

  EXPECT_EQ(xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
                &gemm_config, /*k=*/SIZE_MAX - 11, /*unused_block_size=*/0,
                /*unused_k_stride=*/0, /*extra_bytes=*/0),
            (SIZE_MAX - 11) + sizeof(int32_t) + sizeof(float));
  EXPECT_EQ(xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
                &gemm_config, /*k=*/SIZE_MAX - 7, /*unused_block_size=*/0,
                /*unused_k_stride=*/0, /*extra_bytes=*/0),
            SIZE_MAX);
  EXPECT_EQ(xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
                &gemm_config, /*k=*/SIZE_MAX - 2, /*unused_block_size=*/0,
                /*unused_k_stride=*/0, /*extra_bytes=*/0),
            SIZE_MAX);
  EXPECT_EQ(xnn_packed_stride_kai_qs8_qc8w_weights_and_biases_sme(
                &gemm_config, /*k=*/SIZE_MAX, /*unused_block_size=*/0,
                /*unused_k_stride=*/0, /*extra_bytes=*/0),
            SIZE_MAX);
}
#endif  // !XNN_ENABLE_KLEIDIAI
#endif  // XNN_ARCH_ARM64 && (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2) &&
        // (XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE)

#if (XNN_ENABLE_ACE || (XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE)) && \
    !XNN_ENABLE_KLEIDIAI
struct PackKaiQs8AcleConfig {
  uint32_t nr;
  uint32_t log2_kr;
};

class PackKaiQs8AcleTest
    : public testing::TestWithParam<PackKaiQs8AcleConfig> {
 protected:
  xnn_gemm_config GemmConfig() const {
    struct xnn_gemm_config gemm_config = {};
    gemm_config.nr = GetParam().nr;
    gemm_config.log2_kr = GetParam().log2_kr;
    gemm_config.log2_sr = 0;
    return gemm_config;
  }
};

std::string PackKaiQs8AcleTestName(
    const testing::TestParamInfo<PackKaiQs8AcleConfig>& info) {
  return "nr" + std::to_string(info.param.nr) + "_kr" +
         std::to_string(1u << info.param.log2_kr);
}

constexpr PackKaiQs8AcleConfig kPackKaiQs8AcleConfigs[] = {
    {/*nr=*/4, /*log2_kr=*/3},
    {/*nr=*/8, /*log2_kr=*/3},
    {/*nr=*/12, /*log2_kr=*/3},
    {/*nr=*/16, /*log2_kr=*/3},
    {/*nr=*/32, /*log2_kr=*/3},
    {/*nr=*/4, /*log2_kr=*/2},
    {/*nr=*/8, /*log2_kr=*/2},
    {/*nr=*/12, /*log2_kr=*/2},
    {/*nr=*/16, /*log2_kr=*/2},
    {/*nr=*/20, /*log2_kr=*/2},
    {/*nr=*/24, /*log2_kr=*/2},
    {/*nr=*/28, /*log2_kr=*/2},
    {/*nr=*/32, /*log2_kr=*/2},
    {/*nr=*/36, /*log2_kr=*/2},
    {/*nr=*/64, /*log2_kr=*/2},
};

TEST_P(PackKaiQs8AcleTest, nxk_matches_kxn) {
  const xnn_gemm_config gemm_config = GemmConfig();

  for (const size_t kc : {size_t{0}, size_t{1}, size_t{3}, size_t{4},
                          size_t{7}, size_t{8}, size_t{15}, size_t{16},
                          size_t{17}, size_t{31}, size_t{32}, size_t{33},
                          size_t{48}, size_t{63}, size_t{64}, size_t{65},
                          size_t{101}}) {
    const size_t stride = xnn_packed_stride_kai_qs8_weights_and_biases(
        &gemm_config, kc, /*block_size=*/0, /*k_stride=*/kc,
        /*extra_bytes=*/0);
    ASSERT_GT(stride, 0u);

    for (const size_t nc : {size_t{1}, size_t{3}, size_t{4}, size_t{5},
                            size_t{7}, size_t{8}, size_t{17}, size_t{33},
                            size_t{65}}) {
      const size_t packed_size = round_up(nc, gemm_config.nr) * stride;
      xnnpack::Buffer<int8_t> weights_nxk(nc * kc);
      xnnpack::Buffer<int8_t> weights_kxn(kc * nc);
      xnnpack::Buffer<float> scales(nc);
      xnnpack::Buffer<float> biases(nc);

      for (size_t n = 0; n < nc; ++n) {
        scales[n] = 0.125f * static_cast<float>((n % 17) + 1);
        biases[n] = -2.5f + 0.375f * static_cast<float>(n);
        for (size_t k = 0; k < kc; ++k) {
          const int8_t v =
              static_cast<int8_t>(((n * 31 + k * 17 + 5) & 0xFF) - 128);
          weights_nxk[n * kc + k] = v;
          weights_kxn[k * nc + n] = v;
        }
      }

      for (const int8_t izp :
           {int8_t{1}, int8_t{0}, int8_t{-128}, int8_t{127}}) {
        for (const float scale_mult : {1.0f, 0.25f}) {
          const xnn_qs8_qc8w_packing_params params = {izp, scale_mult};
          for (const bool with_bias : {true, false}) {
            for (const bool with_scale : {true, false}) {
              const float* bias_ptr = with_bias ? biases.data() : nullptr;
              const float* scale_ptr = with_scale ? scales.data() : nullptr;

              xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
                  packed_size, uint8_t{0xCC});
              xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(
                  packed_size, uint8_t{0xAA});

              xnn_pack_kai_qs8_weights_and_biases(
                  XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc,
                  /*groups=*/1, /*block_size=*/0, /*k_stride=*/nc,
                  /*accumulator_init=*/nullptr, weights_kxn.data(),
                  /*init_extra_data0_fn=*/nullptr, bias_ptr, sizeof(float),
                  /*init_extra_data1_fn=*/nullptr, scale_ptr, sizeof(float),
                  packed_kxn.data(), &params);
              xnn_pack_kai_qs8_weights_and_biases(
                  /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
                  /*block_size=*/0, /*k_stride=*/kc,
                  /*accumulator_init=*/nullptr, weights_nxk.data(),
                  /*init_extra_data0_fn=*/nullptr, bias_ptr, sizeof(float),
                  /*init_extra_data1_fn=*/nullptr, scale_ptr, sizeof(float),
                  packed_nxk.data(), &params);

              ASSERT_TRUE(std::equal(packed_nxk.begin(), packed_nxk.end(),
                                     packed_kxn.begin()))
                  << "Mismatch for nr=" << gemm_config.nr
                  << " kr=" << (1u << gemm_config.log2_kr) << " nc=" << nc
                  << " kc=" << kc << " izp=" << static_cast<int>(izp)
                  << " scale_mult=" << scale_mult << " with_bias=" << with_bias
                  << " with_scale=" << with_scale;
            }
          }
        }
      }
    }
  }
}

TEST_P(PackKaiQs8AcleTest, large_k_no_int16_overflow) {
  const xnn_gemm_config gemm_config = GemmConfig();
  constexpr size_t nc = 5;

  for (const size_t kc : {size_t{1024}, size_t{1056}, size_t{2048},
                          size_t{2063}, size_t{4096}}) {
    const size_t stride = xnn_packed_stride_kai_qs8_weights_and_biases(
        &gemm_config, kc, /*block_size=*/0, /*k_stride=*/kc,
        /*extra_bytes=*/0);
    const size_t packed_size = round_up(nc, gemm_config.nr) * stride;

    xnnpack::Buffer<int8_t> weights_nxk(nc * kc);
    xnnpack::Buffer<int8_t> weights_kxn(kc * nc);
    xnnpack::Buffer<float> scales(nc, 1.0f);
    xnnpack::Buffer<float> biases(nc, 0.5f);

    for (size_t n = 0; n < nc; ++n) {
      const int8_t val = (n % 2 == 0) ? int8_t{-128} : int8_t{127};
      for (size_t k = 0; k < kc; ++k) {
        weights_nxk[n * kc + k] = val;
        weights_kxn[k * nc + n] = val;
      }
    }

    const xnn_qs8_qc8w_packing_params params = {/*input_zero_point=*/1, 1.0f};
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
        packed_size, uint8_t{0xCC});
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(
        packed_size, uint8_t{0xAA});

    xnn_pack_kai_qs8_weights_and_biases(
        XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, /*groups=*/1,
        /*block_size=*/0, /*k_stride=*/nc, /*accumulator_init=*/nullptr,
        weights_kxn.data(), /*init_extra_data0_fn=*/nullptr, biases.data(),
        sizeof(float), /*init_extra_data1_fn=*/nullptr, scales.data(),
        sizeof(float), packed_kxn.data(), &params);
    xnn_pack_kai_qs8_weights_and_biases(
        /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, /*block_size=*/0,
        /*k_stride=*/kc, /*accumulator_init=*/nullptr, weights_nxk.data(),
        /*init_extra_data0_fn=*/nullptr, biases.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, scales.data(), sizeof(float),
        packed_nxk.data(), &params);

    EXPECT_TRUE(std::equal(packed_nxk.begin(), packed_nxk.end(),
                           packed_kxn.begin()))
        << "Overflow mismatch for nr=" << gemm_config.nr
        << " kr=" << (1u << gemm_config.log2_kr) << " kc=" << kc;
  }
}

TEST_P(PackKaiQs8AcleTest, unaligned_and_groups) {
  const xnn_gemm_config gemm_config = GemmConfig();
  constexpr size_t nc = 7;
  constexpr size_t kc = 45;
  constexpr size_t groups = 3;

  const size_t stride = xnn_packed_stride_kai_qs8_weights_and_biases(
      &gemm_config, kc, /*block_size=*/0, /*k_stride=*/kc, /*extra_bytes=*/0);
  const size_t packed_size = groups * round_up(nc, gemm_config.nr) * stride;

  xnnpack::Buffer<int8_t> weights_nxk(groups * nc * kc);
  xnnpack::Buffer<int8_t> weights_kxn(groups * kc * nc);
  xnnpack::Buffer<float> scales(groups * nc);
  xnnpack::Buffer<float> biases(groups * nc);
  for (size_t g = 0; g < groups; ++g) {
    for (size_t n = 0; n < nc; ++n) {
      scales[g * nc + n] = 0.25f * static_cast<float>(g * nc + n + 1);
      biases[g * nc + n] = -1.0f + 0.5f * static_cast<float>(g * nc + n);
      for (size_t k = 0; k < kc; ++k) {
        const int8_t v =
            static_cast<int8_t>(((g * 53 + n * 13 + k * 7) & 0xFF) - 128);
        weights_nxk[(g * nc + n) * kc + k] = v;
        weights_kxn[(g * kc + k) * nc + n] = v;
      }
    }
  }

  const xnn_qs8_qc8w_packing_params params = {/*input_zero_point=*/-17, 0.5f};
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
      packed_size, uint8_t{0xCC});
  xnn_pack_kai_qs8_weights_and_biases(
      XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, groups,
      /*block_size=*/0, /*k_stride=*/nc, /*accumulator_init=*/nullptr,
      weights_kxn.data(), /*init_extra_data0_fn=*/nullptr, biases.data(),
      sizeof(float), /*init_extra_data1_fn=*/nullptr, scales.data(),
      sizeof(float), packed_kxn.data(), &params);

  for (const size_t offset : {size_t{1}, size_t{4}}) {
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> unaligned_nxk(
        packed_size + offset + 4, uint8_t{0x55});
    xnn_pack_kai_qs8_weights_and_biases(
        /*flags=*/0, &gemm_config, kc, nc, groups, /*block_size=*/0,
        /*k_stride=*/kc, /*accumulator_init=*/nullptr, weights_nxk.data(),
        /*init_extra_data0_fn=*/nullptr, biases.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, scales.data(), sizeof(float),
        unaligned_nxk.data() + offset, &params);

    EXPECT_EQ(unaligned_nxk[offset - 1], 0x55);
    EXPECT_EQ(unaligned_nxk[offset + packed_size], 0x55);
    EXPECT_TRUE(std::equal(packed_kxn.begin(), packed_kxn.end(),
                           unaligned_nxk.begin() + offset))
        << "Unaligned mismatch for nr=" << gemm_config.nr
        << " kr=" << (1u << gemm_config.log2_kr) << " offset=" << offset;
  }
}

TEST_P(PackKaiQs8AcleTest, strided_k) {
  const xnn_gemm_config gemm_config = GemmConfig();
  constexpr size_t nc = 7;
  constexpr size_t groups = 2;
  const xnn_qs8_qc8w_packing_params params = {/*input_zero_point=*/-13, 0.5f};

  for (const size_t kc : {size_t{1}, size_t{5}, size_t{17}, size_t{45},
                          size_t{65}}) {
    const size_t nxk_stride = kc + 13;
    const size_t kxn_stride = nc + 11;
    const size_t stride = xnn_packed_stride_kai_qs8_weights_and_biases(
        &gemm_config, kc, /*block_size=*/0, /*k_stride=*/nxk_stride,
        /*extra_bytes=*/0);
    const size_t packed_size = groups * round_up(nc, gemm_config.nr) * stride;

    xnnpack::Buffer<int8_t> weights_nxk_strided(groups * nc * nxk_stride,
                                                int8_t{127});
    xnnpack::Buffer<int8_t> weights_kxn_strided(groups * kc * kxn_stride,
                                                int8_t{-127});
    xnnpack::Buffer<int8_t> weights_nxk_tight(groups * nc * kc);
    xnnpack::Buffer<float> scales(groups * nc);
    xnnpack::Buffer<float> biases(groups * nc);
    for (size_t g = 0; g < groups; ++g) {
      for (size_t n = 0; n < nc; ++n) {
        scales[g * nc + n] = 0.25f * static_cast<float>(g * nc + n + 1);
        biases[g * nc + n] = -1.0f + 0.5f * static_cast<float>(g * nc + n);
        for (size_t k = 0; k < kc; ++k) {
          const int8_t v =
              static_cast<int8_t>(((g * 43 + n * 19 + k * 7) & 0xFF) - 128);
          weights_nxk_tight[(g * nc + n) * kc + k] = v;
          weights_nxk_strided[(g * nc + n) * nxk_stride + k] = v;
          weights_kxn_strided[(g * kc + k) * kxn_stride + n] = v;
        }
      }
    }

    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_tight(
        packed_size, uint8_t{0xCC});
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(
        packed_size, uint8_t{0xAA});
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
        packed_size, uint8_t{0xBB});

    xnn_pack_kai_qs8_weights_and_biases(
        /*flags=*/0, &gemm_config, kc, nc, groups, /*block_size=*/0,
        /*k_stride=*/kc, /*accumulator_init=*/nullptr,
        weights_nxk_tight.data(), /*init_extra_data0_fn=*/nullptr,
        biases.data(), sizeof(float), /*init_extra_data1_fn=*/nullptr,
        scales.data(), sizeof(float), packed_tight.data(), &params);
    xnn_pack_kai_qs8_weights_and_biases(
        /*flags=*/0, &gemm_config, kc, nc, groups, /*block_size=*/0,
        /*k_stride=*/nxk_stride, /*accumulator_init=*/nullptr,
        weights_nxk_strided.data(), /*init_extra_data0_fn=*/nullptr,
        biases.data(), sizeof(float), /*init_extra_data1_fn=*/nullptr,
        scales.data(), sizeof(float), packed_nxk.data(), &params);
    xnn_pack_kai_qs8_weights_and_biases(
        XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, groups,
        /*block_size=*/0, /*k_stride=*/kxn_stride, /*accumulator_init=*/nullptr,
        weights_kxn_strided.data(), /*init_extra_data0_fn=*/nullptr,
        biases.data(), sizeof(float), /*init_extra_data1_fn=*/nullptr,
        scales.data(), sizeof(float), packed_kxn.data(), &params);

    EXPECT_TRUE(std::equal(packed_tight.begin(), packed_tight.end(),
                           packed_nxk.begin()))
        << "Strided NxK mismatch for nr=" << gemm_config.nr
        << " kr=" << (1u << gemm_config.log2_kr) << " kc=" << kc;
    EXPECT_TRUE(std::equal(packed_tight.begin(), packed_tight.end(),
                           packed_kxn.begin()))
        << "Strided KxN mismatch for nr=" << gemm_config.nr
        << " kr=" << (1u << gemm_config.log2_kr) << " kc=" << kc;
  }
}

TEST_P(PackKaiQs8AcleTest, zero_output_channels) {
  const xnn_gemm_config gemm_config = GemmConfig();
  const xnn_qs8_qc8w_packing_params params = {/*input_zero_point=*/-17, 1.0f};
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> sentinel(64,
                                                              uint8_t{0xA5});
  xnn_pack_kai_qs8_weights_and_biases(
      /*flags=*/0, &gemm_config, /*input_channels=*/45, /*output_channels=*/0,
      /*groups=*/3, /*block_size=*/0, /*k_stride=*/45,
      /*accumulator_init=*/nullptr, /*weights=*/nullptr,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0, sentinel.data(),
      &params);
  xnn_pack_kai_qs8_weights_and_biases(
      /*flags=*/0, &gemm_config, /*input_channels=*/45, /*output_channels=*/7,
      /*groups=*/0, /*block_size=*/0, /*k_stride=*/45,
      /*accumulator_init=*/nullptr, /*weights=*/nullptr,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0, sentinel.data(),
      &params);
  EXPECT_TRUE(std::all_of(sentinel.begin(), sentinel.end(),
                          [](uint8_t v) { return v == 0xA5; }));
}

INSTANTIATE_TEST_SUITE_P(PACK_KAI_QS8_WEIGHTS_AND_BIASES_ACLE,
                         PackKaiQs8AcleTest,
                         testing::ValuesIn(kPackKaiQs8AcleConfigs),
                         PackKaiQs8AcleTestName);

TEST(PACK_KAI_QS8_WEIGHTS_AND_BIASES_ACLE, stride_overflow) {
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 2;
  gemm_config.log2_sr = 0;

  EXPECT_EQ(xnn_packed_stride_kai_qs8_weights_and_biases(
                &gemm_config, /*k=*/SIZE_MAX - 31, /*block_size=*/0,
                /*k_stride=*/0, /*extra_bytes=*/0),
            (SIZE_MAX - 31) + sizeof(int32_t) + 2 * sizeof(float));
  EXPECT_EQ(xnn_packed_stride_kai_qs8_weights_and_biases(
                &gemm_config, /*k=*/SIZE_MAX - 15, /*block_size=*/0,
                /*k_stride=*/0, /*extra_bytes=*/0),
            SIZE_MAX);
  EXPECT_EQ(xnn_packed_stride_kai_qs8_weights_and_biases(
                &gemm_config, /*k=*/SIZE_MAX, /*block_size=*/0,
                /*k_stride=*/0, /*extra_bytes=*/0),
            SIZE_MAX);
}
#endif  // (XNN_ENABLE_ACE || (XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE)) &&
        // !XNN_ENABLE_KLEIDIAI

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE && \
    (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2)
TEST(PACK_QS8_QB4W_WEIGHTS_AND_BIASES_SME, stride_invalid_and_overflow) {
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = 16;
  gemm_config.log2_kr = 3;
  gemm_config.log2_sr = 1;

  EXPECT_EQ(xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
                nullptr, /*k=*/64, /*block_size=*/32, /*k_stride=*/64,
                /*extra_bytes=*/0),
            SIZE_MAX);
  EXPECT_EQ(xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
                &gemm_config, /*k=*/64, /*block_size=*/32, /*k_stride=*/64,
                /*extra_bytes=*/0),
            2 * (16 + sizeof(uint16_t)) + 2 * sizeof(float));
  EXPECT_EQ(xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
                &gemm_config, /*k=*/48, /*block_size=*/32, /*k_stride=*/48,
                /*extra_bytes=*/0),
            SIZE_MAX);
  EXPECT_EQ(xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
                &gemm_config, /*k=*/64, /*block_size=*/16, /*k_stride=*/64,
                /*extra_bytes=*/0),
            SIZE_MAX);
  EXPECT_EQ(xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
                &gemm_config, /*k=*/SIZE_MAX & ~size_t{31}, /*block_size=*/32,
                /*k_stride=*/0, /*extra_bytes=*/0),
            SIZE_MAX);

  struct xnn_gemm_config bad_nr = gemm_config;
  bad_nr.nr = 6;
  EXPECT_EQ(xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
                &bad_nr, /*k=*/64, /*block_size=*/32, /*k_stride=*/64,
                /*extra_bytes=*/0),
            SIZE_MAX);

  struct xnn_gemm_config bad_kr = gemm_config;
  bad_kr.log2_kr = 2;
  EXPECT_EQ(xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
                &bad_kr, /*k=*/64, /*block_size=*/32, /*k_stride=*/64,
                /*extra_bytes=*/0),
            SIZE_MAX);

  struct xnn_gemm_config bad_sr = gemm_config;
  bad_sr.log2_sr = 0;
  EXPECT_EQ(xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
                &bad_sr, /*k=*/64, /*block_size=*/32, /*k_stride=*/64,
                /*extra_bytes=*/0),
            SIZE_MAX);
}

TEST(PACK_QS8_QB4W_WEIGHTS_AND_BIASES_SME,
     nxk_matches_kxn_unsigned_and_signed) {
  constexpr size_t nr = 16;
  constexpr size_t groups = 2;
  constexpr size_t nc = 21;
  constexpr size_t kc = 96;
  constexpr size_t bl = 32;
  constexpr size_t num_blocks = kc / bl;
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 3;
  gemm_config.log2_sr = 1;

  const size_t stride = xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
      &gemm_config, kc, bl, /*k_stride=*/kc, /*extra_bytes=*/0);
  ASSERT_NE(stride, SIZE_MAX);
  const size_t panel_stride = nr * stride;
  const size_t num_panels = divide_round_up(nc, nr);
  const size_t packed_size = groups * num_panels * panel_stride;

  xnnpack::Buffer<uint8_t> weights_nxk(groups * nc * (kc / 2));
  const size_t kxn_row_bytes = divide_round_up(nc, 2);
  xnnpack::Buffer<uint8_t> weights_kxn(groups * kc * kxn_row_bytes, 0);
  xnnpack::Buffer<uint16_t> scales(groups * nc * num_blocks);
  xnnpack::Buffer<float> biases(groups * nc);

  for (size_t g = 0; g < groups; ++g) {
    for (size_t n = 0; n < nc; ++n) {
      biases[g * nc + n] = static_cast<float>((g + 1) * 0.5f - n * 0.25f);
      for (size_t b = 0; b < num_blocks; ++b) {
        const float s = 0.25f + 0.125f * static_cast<float>((g + n + b) % 7);
        scales[(g * nc + n) * num_blocks + b] = math_cvt_bf16_fp32(s);
      }
      for (size_t k = 0; k < kc; k += 2) {
        const uint8_t q0 = static_cast<uint8_t>((g * 5 + n * 3 + k) & 0x0F);
        const uint8_t q1 =
            static_cast<uint8_t>((g * 5 + n * 3 + k + 1) & 0x0F);
        weights_nxk[(g * nc + n) * (kc / 2) + k / 2] =
            static_cast<uint8_t>(q0 | (q1 << 4));
        const size_t col_byte = n >> 1;
        const uint32_t col_shift = static_cast<uint32_t>((n & 1) * 4);
        weights_kxn[(g * kc + k) * kxn_row_bytes + col_byte] |=
            static_cast<uint8_t>(q0 << col_shift);
        weights_kxn[(g * kc + k + 1) * kxn_row_bytes + col_byte] |=
            static_cast<uint8_t>(q1 << col_shift);
      }
    }
  }

  for (uint8_t kernel_zp : {uint8_t{8}, uint8_t{0}}) {
    const xnn_qs8_qc4w_packing_params params = {
        /*input_zero_point=*/-1, /*kernel_zero_point=*/kernel_zp};
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(packed_size);
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(packed_size);

    xnn_pack_qs8_qb4w_weights_and_biases_sme(
        /*flags=*/0, &gemm_config, kc, nc, groups, bl, /*k_stride=*/kc,
        biases.data(), weights_nxk.data(), /*init_extra_data0_fn=*/nullptr,
        /*extra_data0=*/nullptr, /*extra_data0_element_size=*/0,
        /*init_extra_data1_fn=*/nullptr, scales.data(), sizeof(uint16_t),
        packed_nxk.data(), &params);
    xnn_pack_qs8_qb4w_weights_and_biases_sme(
        XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, groups, bl,
        /*k_stride=*/nc, biases.data(), weights_kxn.data(),
        /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
        /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
        scales.data(), sizeof(uint16_t), packed_kxn.data(), &params);

    EXPECT_TRUE(std::equal(packed_nxk.begin(), packed_nxk.end(),
                           packed_kxn.begin()))
        << "NxK vs KxN mismatch for kernel_zp=" << static_cast<int>(kernel_zp);

    // Verify packed trailer (row_sums, biases) and zero-padded tail columns.
    const size_t block_stride = nr * (bl / 2) + nr * sizeof(uint16_t);
    for (size_t g = 0; g < groups; ++g) {
      for (size_t p = 0; p < num_panels; ++p) {
        const uint8_t* panel =
            packed_nxk.data() + (g * num_panels + p) * panel_stride;
        const uint8_t* row_sums_ptr = panel + num_blocks * block_stride;
        const uint8_t* bias_ptr = row_sums_ptr + nr * sizeof(float);
        for (size_t col = 0; col < nr; ++col) {
          const size_t n = p * nr + col;
          float got_rsum = 0.0f;
          float got_bias = 0.0f;
          std::memcpy(&got_rsum, row_sums_ptr + col * sizeof(float),
                      sizeof(float));
          std::memcpy(&got_bias, bias_ptr + col * sizeof(float), sizeof(float));
          if (n < nc) {
            float expected_rsum = 0.0f;
            for (size_t b = 0; b < num_blocks; ++b) {
              int32_t ksum = 0;
              for (size_t k_in = 0; k_in < bl; ++k_in) {
                const size_t k = b * bl + k_in;
                const uint8_t packed_byte =
                    weights_nxk[(g * nc + n) * (kc / 2) + k / 2];
                const uint8_t q =
                    (k & 1) ? (packed_byte >> 4) : (packed_byte & 0x0F);
                const int32_t s =
                    (kernel_zp == 8)
                        ? static_cast<int32_t>(q) - 8
                        : static_cast<int32_t>((q ^ 0x08) - 8);
                ksum += s;
              }
              const uint16_t bf16 = scales[(g * nc + n) * num_blocks + b];
              expected_rsum +=
                  math_cvt_fp32_bf16(bf16) * static_cast<float>(ksum);
            }
            expected_rsum *= static_cast<float>(params.input_zero_point);
            EXPECT_FLOAT_EQ(got_rsum, expected_rsum);
            EXPECT_FLOAT_EQ(got_bias, biases[g * nc + n]);
          } else {
            EXPECT_FLOAT_EQ(got_rsum, 0.0f);
            EXPECT_FLOAT_EQ(got_bias, 0.0f);
            for (size_t b = 0; b < num_blocks; ++b) {
              const uint8_t* block = panel + b * block_stride;
              uint16_t got_scale = 0xFFFF;
              std::memcpy(&got_scale,
                          block + nr * (bl / 2) + col * sizeof(uint16_t),
                          sizeof(uint16_t));
              EXPECT_EQ(got_scale, 0u);
              for (size_t k_in = 0; k_in < bl; k_in += 8) {
                for (size_t s = 0; s < 4; ++s) {
                  EXPECT_EQ(block[(k_in / 2) * nr + col * 4 + s], 0u);
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST(PACK_QS8_QB4W_WEIGHTS_AND_BIASES_SME, unaligned_packed_weights) {
  constexpr size_t nr = 16;
  constexpr size_t nc = 19;
  constexpr size_t kc = 64;
  constexpr size_t bl = 32;
  constexpr size_t num_blocks = kc / bl;
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 3;
  gemm_config.log2_sr = 1;

  const size_t stride = xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
      &gemm_config, kc, bl, /*k_stride=*/kc, /*extra_bytes=*/0);
  const size_t packed_size = round_up(nc, nr) * stride;

  xnnpack::Buffer<uint8_t> weights(nc * (kc / 2));
  std::iota(weights.begin(), weights.end(), uint8_t{1});
  xnnpack::Buffer<uint16_t> scales(nc * num_blocks, math_cvt_bf16_fp32(1.5f));
  xnnpack::Buffer<float> biases(nc);
  std::iota(biases.begin(), biases.end(), -5.0f);
  const xnn_qs8_qc4w_packing_params params = {
      /*input_zero_point=*/1, /*kernel_zero_point=*/8};

  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> aligned_buf(packed_size);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> unaligned_buf(
      packed_size + 4);
  std::fill(unaligned_buf.begin(), unaligned_buf.end(), uint8_t{0x55});

  xnn_pack_qs8_qb4w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, bl, /*k_stride=*/kc,
      biases.data(), weights.data(), /*init_extra_data0_fn=*/nullptr,
      /*extra_data0=*/nullptr, /*extra_data0_element_size=*/0,
      /*init_extra_data1_fn=*/nullptr, scales.data(), sizeof(uint16_t),
      aligned_buf.data(), &params);
  xnn_pack_qs8_qb4w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, bl, /*k_stride=*/kc,
      biases.data(), weights.data(), /*init_extra_data0_fn=*/nullptr,
      /*extra_data0=*/nullptr, /*extra_data0_element_size=*/0,
      /*init_extra_data1_fn=*/nullptr, scales.data(), sizeof(uint16_t),
      unaligned_buf.data() + 1, &params);

  EXPECT_EQ(unaligned_buf[0], 0x55);
  EXPECT_EQ(unaligned_buf[1 + packed_size], 0x55);
  EXPECT_TRUE(std::equal(aligned_buf.begin(), aligned_buf.end(),
                         unaligned_buf.begin() + 1));
}

TEST(PACK_QS8_QB4W_WEIGHTS_AND_BIASES_SME, null_bias_and_zero_dims) {
  constexpr size_t nr = 16;
  constexpr size_t nc = 5;
  constexpr size_t kc = 32;
  constexpr size_t bl = 32;
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 3;
  gemm_config.log2_sr = 1;

  const size_t stride = xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
      &gemm_config, kc, bl, /*k_stride=*/kc, /*extra_bytes=*/0);
  const size_t packed_size = round_up(nc, nr) * stride;

  xnnpack::Buffer<uint8_t> weights(nc * (kc / 2), uint8_t{0x88});
  xnnpack::Buffer<uint16_t> scales(nc, math_cvt_bf16_fp32(1.0f));
  const xnn_qs8_qc4w_packing_params params = {
      /*input_zero_point=*/1, /*kernel_zero_point=*/8};

  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed(packed_size);
  xnn_pack_qs8_qb4w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, bl, /*k_stride=*/kc,
      /*accumulator_init=*/nullptr, weights.data(),
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      scales.data(), sizeof(uint16_t), packed.data(), &params);

  const uint8_t* bias_ptr =
      packed.data() + nr * (bl / 2 + sizeof(uint16_t) + sizeof(float));
  for (size_t col = 0; col < nr; ++col) {
    float got_bias = -1.0f;
    std::memcpy(&got_bias, bias_ptr + col * sizeof(float), sizeof(float));
    EXPECT_FLOAT_EQ(got_bias, 0.0f);
  }

  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> sentinel(64);
  std::fill(sentinel.begin(), sentinel.end(), uint8_t{0xA5});
  xnn_pack_qs8_qb4w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, /*output_channels=*/0, /*groups=*/1, bl,
      /*k_stride=*/kc, /*accumulator_init=*/nullptr, /*weights=*/nullptr,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0, sentinel.data(),
      &params);
  EXPECT_TRUE(std::all_of(sentinel.begin(), sentinel.end(),
                          [](uint8_t v) { return v == 0xA5; }));
}

TEST(PACK_QS8_QB4W_WEIGHTS_AND_BIASES_SME, strided_k_and_bl64_nr8) {
  constexpr size_t nr = 8;
  constexpr size_t nc = 11;
  constexpr size_t kc = 128;
  constexpr size_t bl = 64;
  constexpr size_t num_blocks = kc / bl;
  constexpr size_t nxk_k_stride = kc + 16;
  constexpr size_t kxn_k_stride = nc + 5;
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 3;
  gemm_config.log2_sr = 1;

  const size_t stride = xnn_packed_stride_qs8_qb4w_weights_and_biases_sme(
      &gemm_config, kc, bl, /*k_stride=*/nxk_k_stride, /*extra_bytes=*/0);
  ASSERT_NE(stride, SIZE_MAX);
  const size_t packed_size = round_up(nc, nr) * stride;

  const size_t nxk_row_bytes = divide_round_up(nxk_k_stride, 2);
  const size_t kxn_row_bytes = divide_round_up(kxn_k_stride, 2);
  xnnpack::Buffer<uint8_t> weights_nxk(nc * nxk_row_bytes, uint8_t{0xA5});
  xnnpack::Buffer<uint8_t> weights_kxn(kc * kxn_row_bytes, uint8_t{0x00});
  xnnpack::Buffer<uint16_t> scales(nc * num_blocks);
  xnnpack::Buffer<float> biases(nc);

  for (size_t n = 0; n < nc; ++n) {
    biases[n] = -1.25f + 0.5f * static_cast<float>(n);
    for (size_t b = 0; b < num_blocks; ++b) {
      scales[n * num_blocks + b] =
          math_cvt_bf16_fp32(0.5f + 0.25f * static_cast<float>((n + b) % 5));
    }
    for (size_t k = 0; k < kc; k += 2) {
      const uint8_t q0 = static_cast<uint8_t>((n * 7 + k) & 0x0F);
      const uint8_t q1 = static_cast<uint8_t>((n * 7 + k + 1) & 0x0F);
      weights_nxk[n * nxk_row_bytes + k / 2] =
          static_cast<uint8_t>(q0 | (q1 << 4));
      const size_t col_byte = n >> 1;
      const uint32_t col_shift = static_cast<uint32_t>((n & 1) * 4);
      weights_kxn[k * kxn_row_bytes + col_byte] |=
          static_cast<uint8_t>(q0 << col_shift);
      weights_kxn[(k + 1) * kxn_row_bytes + col_byte] |=
          static_cast<uint8_t>(q1 << col_shift);
    }
  }

  const xnn_qs8_qc4w_packing_params params = {
      /*input_zero_point=*/2, /*kernel_zero_point=*/0};
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(packed_size);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(packed_size);

  xnn_pack_qs8_qb4w_weights_and_biases_sme(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, bl,
      /*k_stride=*/nxk_k_stride, biases.data(), weights_nxk.data(),
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      scales.data(), sizeof(uint16_t), packed_nxk.data(), &params);
  xnn_pack_qs8_qb4w_weights_and_biases_sme(
      XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, /*groups=*/1, bl,
      /*k_stride=*/kxn_k_stride, biases.data(), weights_kxn.data(),
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      scales.data(), sizeof(uint16_t), packed_kxn.data(), &params);

  EXPECT_TRUE(
      std::equal(packed_nxk.begin(), packed_nxk.end(), packed_kxn.begin()));
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME_ACLE &&
        // (XNN_ENABLE_ARM_SME || XNN_ENABLE_ARM_SME2)

#if XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI
TEST(PACK_KAI_QB4_WEIGHTS_AND_BIASES, nxk_matches_kxn_nrx8_and_nrx4) {
  struct Config {
    uint32_t nr;
    uint32_t log2_kr;
    uint32_t log2_sr;
    size_t bl;
    size_t kc;
  };
  const std::array<Config, 4> configs = {{
      {/*nr=*/4, /*log2_kr=*/4, /*log2_sr=*/1, /*bl=*/32, /*kc=*/96},
      {/*nr=*/8, /*log2_kr=*/4, /*log2_sr=*/1, /*bl=*/64, /*kc=*/128},
      {/*nr=*/4, /*log2_kr=*/3, /*log2_sr=*/1, /*bl=*/32, /*kc=*/96},
      {/*nr=*/8, /*log2_kr=*/3, /*log2_sr=*/1, /*bl=*/64, /*kc=*/128},
  }};

  for (const Config& cfg : configs) {
    struct xnn_gemm_config gemm_config = {};
    gemm_config.nr = cfg.nr;
    gemm_config.log2_kr = cfg.log2_kr;
    gemm_config.log2_sr = cfg.log2_sr;
    gemm_config.planes = 2;

    const size_t num_blocks = cfg.kc / cfg.bl;
    const size_t stride = xnn_packed_stride_kai_qb4_weights_and_biases(
        &gemm_config, cfg.kc, cfg.bl, /*k_stride=*/cfg.kc, /*extra_bytes=*/0);
    ASSERT_GT(stride, 0u);

    for (const size_t nc : {size_t{1}, size_t{3}, size_t{5}, size_t{8},
                            size_t{19}}) {
      const size_t packed_size = round_up(nc, cfg.nr) * stride;
      const size_t nxk_row_bytes = cfg.kc / 2;
      const size_t kxn_row_bytes = divide_round_up(nc, 2);

      xnnpack::Buffer<uint8_t> weights_nxk_unsigned(nc * nxk_row_bytes);
      xnnpack::Buffer<uint8_t> weights_nxk_signed(nc * nxk_row_bytes);
      xnnpack::Buffer<uint8_t> weights_kxn_unsigned(cfg.kc * kxn_row_bytes, 0);
      xnnpack::Buffer<uint16_t> scales(nc * num_blocks);
      xnnpack::Buffer<float> biases(nc);

      // Use power-of-two BF16 scales so floating-point row-sum accumulation
      // matches KleidiAI's KxN scalar reference bit-for-bit across all
      // accumulation orders.
      const std::array<float, 4> scale_vals = {{0.25f, 0.5f, 1.0f, 2.0f}};
      for (size_t n = 0; n < nc; ++n) {
        biases[n] = -1.5f + 0.25f * static_cast<float>(n);
        for (size_t b = 0; b < num_blocks; ++b) {
          scales[n * num_blocks + b] =
              math_cvt_bf16_fp32(scale_vals[(n + b) % scale_vals.size()]);
        }
        for (size_t k = 0; k < cfg.kc; k += 2) {
          const uint8_t q0 = static_cast<uint8_t>((n * 5 + k * 3 + 1) & 0x0F);
          const uint8_t q1 = static_cast<uint8_t>((n * 5 + k * 3 + 4) & 0x0F);
          const uint8_t byte_u = static_cast<uint8_t>(q0 | (q1 << 4));
          weights_nxk_unsigned[n * nxk_row_bytes + k / 2] = byte_u;
          weights_nxk_signed[n * nxk_row_bytes + k / 2] =
              static_cast<uint8_t>(byte_u ^ 0x88);
          const size_t col_byte = n >> 1;
          const uint32_t col_shift = static_cast<uint32_t>((n & 1) * 4);
          weights_kxn_unsigned[k * kxn_row_bytes + col_byte] |=
              static_cast<uint8_t>(q0 << col_shift);
          weights_kxn_unsigned[(k + 1) * kxn_row_bytes + col_byte] |=
              static_cast<uint8_t>(q1 << col_shift);
          // KleidiAI's KxN scalar packer selects low/high nibble using unclamped
          // (n0_idx % 2) even after clamping n0_valid_idx = min(n0_idx, nc - 1).
          // Replicate the last column into its padding high nibble when nc is
          // odd so KxN's clamped tail matches NxK bit-for-bit.
          if ((nc & 1) != 0 && n == nc - 1) {
            weights_kxn_unsigned[k * kxn_row_bytes + col_byte] |=
                static_cast<uint8_t>(q0 << 4);
            weights_kxn_unsigned[(k + 1) * kxn_row_bytes + col_byte] |=
                static_cast<uint8_t>(q1 << 4);
          }
        }
      }

      for (const bool with_bias : {true, false}) {
        const float* bias_ptr = with_bias ? biases.data() : nullptr;
        const xnn_qs8_qc4w_packing_params unsigned_params = {
            /*input_zero_point=*/1, /*kernel_zero_point=*/8};
        const xnn_qs8_qc4w_packing_params signed_params = {
            /*input_zero_point=*/1, /*kernel_zero_point=*/0};

        xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
            packed_size, uint8_t{0xCC});
        xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk_u(
            packed_size, uint8_t{0xAA});
        xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk_s(
            packed_size, uint8_t{0x55});

        xnn_pack_kai_qb4_weights_and_biases(
            XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, cfg.kc, nc, /*groups=*/1,
            cfg.bl, /*k_stride=*/nc, bias_ptr, weights_kxn_unsigned.data(),
            /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
            /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
            scales.data(), sizeof(uint16_t), packed_kxn.data(),
            &unsigned_params);
        xnn_pack_kai_qb4_weights_and_biases(
            /*flags=*/0, &gemm_config, cfg.kc, nc, /*groups=*/1, cfg.bl,
            /*k_stride=*/cfg.kc, bias_ptr, weights_nxk_unsigned.data(),
            /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
            /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
            scales.data(), sizeof(uint16_t), packed_nxk_u.data(),
            &unsigned_params);
        xnn_pack_kai_qb4_weights_and_biases(
            /*flags=*/0, &gemm_config, cfg.kc, nc, /*groups=*/1, cfg.bl,
            /*k_stride=*/cfg.kc, bias_ptr, weights_nxk_signed.data(),
            /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
            /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
            scales.data(), sizeof(uint16_t), packed_nxk_s.data(),
            &signed_params);

        EXPECT_TRUE(std::equal(packed_nxk_u.begin(), packed_nxk_u.end(),
                               packed_kxn.begin()))
            << "Unsigned NxK mismatch for nr=" << cfg.nr
            << " log2_kr=" << cfg.log2_kr << " bl=" << cfg.bl << " nc=" << nc
            << " with_bias=" << with_bias;
        EXPECT_TRUE(std::equal(packed_nxk_s.begin(), packed_nxk_s.end(),
                               packed_kxn.begin()))
            << "Signed NxK mismatch for nr=" << cfg.nr
            << " log2_kr=" << cfg.log2_kr << " bl=" << cfg.bl << " nc=" << nc
            << " with_bias=" << with_bias;
      }
    }
  }
}

TEST(PACK_KAI_QB4_WEIGHTS_AND_BIASES,
     unaligned_strided_k_zero_dims_and_extra_data0) {
  constexpr uint32_t nr = 4;
  constexpr size_t nc = 7;
  constexpr size_t kc = 64;
  constexpr size_t bl = 32;
  constexpr size_t k_stride = kc + 16;
  constexpr size_t num_blocks = kc / bl;
  struct xnn_gemm_config gemm_config = {};
  gemm_config.nr = nr;
  gemm_config.log2_kr = 4;
  gemm_config.log2_sr = 1;
  gemm_config.planes = 2;

  const size_t stride = xnn_packed_stride_kai_qb4_weights_and_biases(
      &gemm_config, kc, bl, /*k_stride=*/kc, /*extra_bytes=*/0);
  const size_t packed_size = round_up(nc, nr) * stride;
  const size_t strided_row_bytes = k_stride / 2;

  xnnpack::Buffer<uint8_t> weights_tight(nc * (kc / 2));
  xnnpack::Buffer<uint8_t> weights_strided(nc * strided_row_bytes,
                                           uint8_t{0xA5});
  xnnpack::Buffer<uint16_t> scales(nc * num_blocks);
  xnnpack::Buffer<float> biases(nc);
  xnnpack::Buffer<float> extra_data0(nc, -99.0f);
  for (size_t n = 0; n < nc; ++n) {
    biases[n] = 0.5f * static_cast<float>(n) - 1.0f;
    for (size_t b = 0; b < num_blocks; ++b) {
      scales[n * num_blocks + b] =
          math_cvt_bf16_fp32(0.375f + 0.125f * static_cast<float>((n + b) % 5));
    }
    for (size_t k = 0; k < kc / 2; ++k) {
      const uint8_t v = static_cast<uint8_t>((n * 13 + k * 7) & 0xFF);
      weights_tight[n * (kc / 2) + k] = v;
      weights_strided[n * strided_row_bytes + k] = v;
    }
  }

  const xnn_qs8_qc4w_packing_params params = {/*input_zero_point=*/1,
                                              /*kernel_zero_point=*/0};
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> aligned_buf(packed_size);
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> unaligned_buf(
      packed_size + 4, uint8_t{0x55});

  xnn_pack_kai_qb4_weights_and_biases(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, bl, /*k_stride=*/kc,
      biases.data(), weights_tight.data(), /*init_extra_data0_fn=*/nullptr,
      /*extra_data0=*/nullptr, /*extra_data0_element_size=*/0,
      /*init_extra_data1_fn=*/nullptr, scales.data(), sizeof(uint16_t),
      aligned_buf.data(), &params);
  xnn_pack_kai_qb4_weights_and_biases(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, bl,
      /*k_stride=*/k_stride, biases.data(), weights_strided.data(),
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      scales.data(), sizeof(uint16_t), unaligned_buf.data() + 1, &params);

  EXPECT_EQ(unaligned_buf[0], 0x55);
  EXPECT_EQ(unaligned_buf[1 + packed_size], 0x55);
  EXPECT_TRUE(std::equal(aligned_buf.begin(), aligned_buf.end(),
                         unaligned_buf.begin() + 1));

  // Verify accumulator_init overrides extra_data0 when both are non-null.
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> both_buf(packed_size);
  xnn_pack_kai_qb4_weights_and_biases(
      /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, bl, /*k_stride=*/kc,
      biases.data(), weights_tight.data(), /*init_extra_data0_fn=*/nullptr,
      extra_data0.data(), sizeof(float), /*init_extra_data1_fn=*/nullptr,
      scales.data(), sizeof(uint16_t), both_buf.data(), &params);
  const size_t panel_stride = nr * stride;
  for (size_t n = 0; n < nc; ++n) {
    const size_t panel = n / nr;
    const size_t col = n % nr;
    float got_bias = 0.0f;
    std::memcpy(&got_bias,
                both_buf.data() + panel * panel_stride +
                    nr * (stride - sizeof(float)) + col * sizeof(float),
                sizeof(float));
    EXPECT_FLOAT_EQ(got_bias, biases[n]);
  }

  // Zero output_channels should be a no-op.
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> sentinel(64,
                                                              uint8_t{0xA5});
  xnn_pack_kai_qb4_weights_and_biases(
      /*flags=*/0, &gemm_config, kc, /*output_channels=*/0, /*groups=*/1, bl,
      /*k_stride=*/kc, /*accumulator_init=*/nullptr, /*weights=*/nullptr,
      /*init_extra_data0_fn=*/nullptr, /*extra_data0=*/nullptr,
      /*extra_data0_element_size=*/0, /*init_extra_data1_fn=*/nullptr,
      /*extra_data1=*/nullptr, /*extra_data1_element_size=*/0, sentinel.data(),
      &params);
  EXPECT_TRUE(std::all_of(sentinel.begin(), sentinel.end(),
                          [](uint8_t v) { return v == 0xA5; }));
}

struct PackKaiQs8Config {
  uint32_t nr;
  uint32_t log2_kr;
};

class PackKaiQs8Test : public testing::TestWithParam<PackKaiQs8Config> {
 protected:
  xnn_gemm_config GemmConfig() const {
    struct xnn_gemm_config gemm_config = {};
    gemm_config.nr = GetParam().nr;
    gemm_config.log2_kr = GetParam().log2_kr;
    gemm_config.log2_sr = 0;
    return gemm_config;
  }
};

std::string PackKaiQs8TestName(
    const testing::TestParamInfo<PackKaiQs8Config>& info) {
  return "nr" + std::to_string(info.param.nr) + "_kr" +
         std::to_string(1u << info.param.log2_kr);
}

constexpr PackKaiQs8Config kPackKaiQs8Configs[] = {
    {/*nr=*/4, /*log2_kr=*/3},
    {/*nr=*/8, /*log2_kr=*/3},
    {/*nr=*/12, /*log2_kr=*/3},
    {/*nr=*/16, /*log2_kr=*/3},
    {/*nr=*/32, /*log2_kr=*/3},
    {/*nr=*/4, /*log2_kr=*/2},
    {/*nr=*/8, /*log2_kr=*/2},
    {/*nr=*/12, /*log2_kr=*/2},
    {/*nr=*/16, /*log2_kr=*/2},
    {/*nr=*/20, /*log2_kr=*/2},
    {/*nr=*/24, /*log2_kr=*/2},
    {/*nr=*/28, /*log2_kr=*/2},
    {/*nr=*/32, /*log2_kr=*/2},
    {/*nr=*/36, /*log2_kr=*/2},
    {/*nr=*/64, /*log2_kr=*/2},
};

TEST_P(PackKaiQs8Test, nxk_matches_kxn) {
  const xnn_gemm_config gemm_config = GemmConfig();

  for (const size_t kc : {size_t{0}, size_t{1}, size_t{3}, size_t{4},
                          size_t{7}, size_t{8}, size_t{15}, size_t{16},
                          size_t{17}, size_t{31}, size_t{32}, size_t{33},
                          size_t{48}, size_t{63}, size_t{64}, size_t{65},
                          size_t{101}}) {
    const size_t stride = xnn_packed_stride_kai_qs8_weights_and_biases(
        &gemm_config, kc, /*block_size=*/0, /*k_stride=*/kc,
        /*extra_bytes=*/0);
    ASSERT_GT(stride, 0u);

    for (const size_t nc : {size_t{1}, size_t{3}, size_t{4}, size_t{5},
                            size_t{7}, size_t{8}, size_t{17}, size_t{33},
                            size_t{65}}) {
      const size_t packed_size = round_up(nc, gemm_config.nr) * stride;
      xnnpack::Buffer<int8_t> weights_nxk(nc * kc);
      xnnpack::Buffer<int8_t> weights_kxn(kc * nc);
      xnnpack::Buffer<float> scales(nc);
      xnnpack::Buffer<float> biases(nc);

      for (size_t n = 0; n < nc; ++n) {
        scales[n] = 0.125f * static_cast<float>((n % 17) + 1);
        biases[n] = -2.5f + 0.375f * static_cast<float>(n);
        for (size_t k = 0; k < kc; ++k) {
          const int8_t v =
              static_cast<int8_t>(((n * 31 + k * 17 + 5) & 0xFF) - 128);
          weights_nxk[n * kc + k] = v;
          weights_kxn[k * nc + n] = v;
        }
      }

      for (const int8_t izp :
           {int8_t{1}, int8_t{0}, int8_t{-128}, int8_t{127}}) {
        const xnn_qs8_qc8w_packing_params params = {izp, 1.0f};
        for (const bool with_bias : {true, false}) {
          const float* bias_ptr = with_bias ? biases.data() : nullptr;

          xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
              packed_size, uint8_t{0xCC});
          xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(
              packed_size, uint8_t{0xAA});

          xnn_pack_kai_qs8_weights_and_biases(
              XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, /*groups=*/1,
              /*block_size=*/0, /*k_stride=*/nc, /*accumulator_init=*/nullptr,
              weights_kxn.data(), /*init_extra_data0_fn=*/nullptr, bias_ptr,
              sizeof(float), /*init_extra_data1_fn=*/nullptr, scales.data(),
              sizeof(float), packed_kxn.data(), &params);
          xnn_pack_kai_qs8_weights_and_biases(
              /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1,
              /*block_size=*/0, /*k_stride=*/kc, /*accumulator_init=*/nullptr,
              weights_nxk.data(), /*init_extra_data0_fn=*/nullptr, bias_ptr,
              sizeof(float), /*init_extra_data1_fn=*/nullptr, scales.data(),
              sizeof(float), packed_nxk.data(), &params);

          ASSERT_TRUE(std::equal(packed_nxk.begin(), packed_nxk.end(),
                                 packed_kxn.begin()))
              << "Mismatch for nr=" << gemm_config.nr
              << " kr=" << (1u << gemm_config.log2_kr) << " nc=" << nc
              << " kc=" << kc << " izp=" << static_cast<int>(izp)
              << " with_bias=" << with_bias;
        }
      }
    }
  }
}

TEST_P(PackKaiQs8Test, large_k_no_int16_overflow) {
  const xnn_gemm_config gemm_config = GemmConfig();
  constexpr size_t nc = 5;

  for (const size_t kc : {size_t{1024}, size_t{1056}, size_t{2048},
                          size_t{2063}, size_t{4096}}) {
    const size_t stride = xnn_packed_stride_kai_qs8_weights_and_biases(
        &gemm_config, kc, /*block_size=*/0, /*k_stride=*/kc,
        /*extra_bytes=*/0);
    const size_t packed_size = round_up(nc, gemm_config.nr) * stride;

    xnnpack::Buffer<int8_t> weights_nxk(nc * kc);
    xnnpack::Buffer<int8_t> weights_kxn(kc * nc);
    xnnpack::Buffer<float> scales(nc, 1.0f);
    xnnpack::Buffer<float> biases(nc, 0.5f);

    for (size_t n = 0; n < nc; ++n) {
      const int8_t val = (n % 2 == 0) ? int8_t{-128} : int8_t{127};
      for (size_t k = 0; k < kc; ++k) {
        weights_nxk[n * kc + k] = val;
        weights_kxn[k * nc + n] = val;
      }
    }

    const xnn_qs8_qc8w_packing_params params = {/*input_zero_point=*/1, 1.0f};
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
        packed_size, uint8_t{0xCC});
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_nxk(
        packed_size, uint8_t{0xAA});

    xnn_pack_kai_qs8_weights_and_biases(
        XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, /*groups=*/1,
        /*block_size=*/0, /*k_stride=*/nc, /*accumulator_init=*/nullptr,
        weights_kxn.data(), /*init_extra_data0_fn=*/nullptr, biases.data(),
        sizeof(float), /*init_extra_data1_fn=*/nullptr, scales.data(),
        sizeof(float), packed_kxn.data(), &params);
    xnn_pack_kai_qs8_weights_and_biases(
        /*flags=*/0, &gemm_config, kc, nc, /*groups=*/1, /*block_size=*/0,
        /*k_stride=*/kc, /*accumulator_init=*/nullptr, weights_nxk.data(),
        /*init_extra_data0_fn=*/nullptr, biases.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, scales.data(), sizeof(float),
        packed_nxk.data(), &params);

    EXPECT_TRUE(std::equal(packed_nxk.begin(), packed_nxk.end(),
                           packed_kxn.begin()))
        << "Overflow mismatch for nr=" << gemm_config.nr
        << " kr=" << (1u << gemm_config.log2_kr) << " kc=" << kc;
  }
}

TEST_P(PackKaiQs8Test, unaligned_and_groups) {
  const xnn_gemm_config gemm_config = GemmConfig();
  constexpr size_t nc = 7;
  constexpr size_t kc = 45;
  constexpr size_t groups = 3;

  const size_t stride = xnn_packed_stride_kai_qs8_weights_and_biases(
      &gemm_config, kc, /*block_size=*/0, /*k_stride=*/kc, /*extra_bytes=*/0);
  const size_t packed_size = groups * round_up(nc, gemm_config.nr) * stride;

  xnnpack::Buffer<int8_t> weights_nxk(groups * nc * kc);
  xnnpack::Buffer<int8_t> weights_kxn(groups * kc * nc);
  xnnpack::Buffer<float> scales(groups * nc);
  xnnpack::Buffer<float> biases(groups * nc);
  for (size_t g = 0; g < groups; ++g) {
    for (size_t n = 0; n < nc; ++n) {
      scales[g * nc + n] = 0.25f * static_cast<float>(g * nc + n + 1);
      biases[g * nc + n] = -1.0f + 0.5f * static_cast<float>(g * nc + n);
      for (size_t k = 0; k < kc; ++k) {
        const int8_t v =
            static_cast<int8_t>(((g * 53 + n * 13 + k * 7) & 0xFF) - 128);
        weights_nxk[(g * nc + n) * kc + k] = v;
        weights_kxn[(g * kc + k) * nc + n] = v;
      }
    }
  }

  const xnn_qs8_qc8w_packing_params params = {/*input_zero_point=*/-17, 1.0f};
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_kxn(
      packed_size, uint8_t{0xCC});
  xnn_pack_kai_qs8_weights_and_biases(
      XNN_FLAG_TRANSPOSE_WEIGHTS, &gemm_config, kc, nc, groups,
      /*block_size=*/0, /*k_stride=*/nc, /*accumulator_init=*/nullptr,
      weights_kxn.data(), /*init_extra_data0_fn=*/nullptr, biases.data(),
      sizeof(float), /*init_extra_data1_fn=*/nullptr, scales.data(),
      sizeof(float), packed_kxn.data(), &params);

  for (const size_t offset : {size_t{1}, size_t{4}}) {
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> unaligned_nxk(
        packed_size + offset + 4, uint8_t{0x55});
    xnn_pack_kai_qs8_weights_and_biases(
        /*flags=*/0, &gemm_config, kc, nc, groups, /*block_size=*/0,
        /*k_stride=*/kc, /*accumulator_init=*/nullptr, weights_nxk.data(),
        /*init_extra_data0_fn=*/nullptr, biases.data(), sizeof(float),
        /*init_extra_data1_fn=*/nullptr, scales.data(), sizeof(float),
        unaligned_nxk.data() + offset, &params);

    EXPECT_EQ(unaligned_nxk[offset - 1], 0x55);
    EXPECT_EQ(unaligned_nxk[offset + packed_size], 0x55);
    EXPECT_TRUE(std::equal(packed_kxn.begin(), packed_kxn.end(),
                           unaligned_nxk.begin() + offset))
        << "Unaligned mismatch for nr=" << gemm_config.nr
        << " kr=" << (1u << gemm_config.log2_kr) << " offset=" << offset;
  }
}

TEST_P(PackKaiQs8Test, zero_output_channels) {
  const xnn_gemm_config gemm_config = GemmConfig();
  constexpr size_t kc = 45;
  constexpr size_t groups = 3;
  const xnn_qs8_qc8w_packing_params params = {/*input_zero_point=*/-17, 1.0f};
  xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> sentinel(64,
                                                              uint8_t{0xA5});
  xnn_pack_kai_qs8_weights_and_biases(
      /*flags=*/0, &gemm_config, kc, /*output_channels=*/0, groups,
      /*block_size=*/0, /*k_stride=*/kc, /*accumulator_init=*/nullptr,
      /*weights=*/nullptr, /*init_extra_data0_fn=*/nullptr,
      /*extra_data0=*/nullptr, /*extra_data0_element_size=*/0,
      /*init_extra_data1_fn=*/nullptr, /*extra_data1=*/nullptr,
      /*extra_data1_element_size=*/0, sentinel.data(), &params);
  EXPECT_TRUE(std::all_of(sentinel.begin(), sentinel.end(),
                          [](uint8_t v) { return v == 0xA5; }));
}

INSTANTIATE_TEST_SUITE_P(PACK_KAI_QS8_WEIGHTS_AND_BIASES, PackKaiQs8Test,
                         testing::ValuesIn(kPackKaiQs8Configs),
                         PackKaiQs8TestName);
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_KLEIDIAI

TEST(PACK_QD8_F32_QC4W_GEMM_GOI_W, kr_eq_4_nr_eq_2) {
  size_t g = 1;
  size_t nc = 2;
  size_t kc = 8;
  size_t nr = 2;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<uint8_t> k(g * nc * kc / 2);
  k[0] = 0x98; k[1] = 0xBA; k[2] = 0xDC; k[3] = 0xFE;
  k[4] = 0x10; k[5] = 0x32; k[6] = 0x54; k[7] = 0x76;
  xnnpack::Buffer<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2));
  auto a = xnn_qs8_qc4w_packing_params{ 0, 0x8 };
  xnn_pack_qs8_qc4w_gemm_goi_w(g, nc, kc, nr, kr, sr, /*n_stride=*/kc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<Matcher<uint8_t>> expected = {
    // 2 bias.
    0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00,
    0x40, 0x51, 0x62, 0x73,
    0xC8, 0xD9, 0xEA, 0xFB,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QC4UW_GEMM_GOI_W, kr_eq_4_nr_eq_2) {
  size_t g = 1;
  size_t nc = 2;
  size_t kc = 8;
  size_t nr = 2;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<uint8_t> k(g * nc * kc / 2);
  k[0] = 0x98; k[1] = 0xBA; k[2] = 0xDC; k[3] = 0xFE;
  k[4] = 0x10; k[5] = 0x32; k[6] = 0x54; k[7] = 0x76;
  xnnpack::Buffer<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2));
  auto a = xnn_qs8_qc4w_packing_params{ 0, 0x8 };
  xnn_pack_qs8_qc4uw_gemm_goi_w(g, nc, kc, nr, kr, sr, /*n_stride=*/kc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<Matcher<uint8_t>> expected = {
    // 2 bias.
    0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00,
    0xC8, 0xD9, 0xEA, 0xFB,
    0x40, 0x51, 0x62, 0x73,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QC4W_GEMM_GIO_W, kr_eq_4_nr_eq_2) {
  size_t g = 1;
  size_t nc = 2;
  size_t kc = 8;
  size_t nr = 2;
  size_t kr = 4;
  size_t sr = 1;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<uint8_t> k(g * nc * kc / 2);
  k[0] = 0x08;
  k[1] = 0x19;
  k[2] = 0x2A;
  k[3] = 0x3B;
  k[4] = 0x4C;
  k[5] = 0x5D;
  k[6] = 0x6E;
  k[7] = 0x7F;
  xnnpack::Buffer<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2));
  auto a = xnn_qs8_qc4w_packing_params{ 0, 0x8 };
  xnn_pack_qs8_qc4w_gemm_gio_w(g, nc, kc, nr, kr, sr, /*k_stride=*/nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<Matcher<uint8_t>> expected = {
    // 2 bias.
    0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00,
    0x40, 0x51, 0x62, 0x73,
    0xC8, 0xD9, 0xEA, 0xFB,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QB4W_GEMM_GOI_W, bl_eq_kc) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;
  size_t bl = kc;
  size_t k_num_blocks = round_up_po2(kc, kr) / bl;

  std::vector<uint8_t> k(g * nc * kc / 2);
  k[0] = 0x98; k[1] = 0xBA; k[2] = 0xDC; k[3] = 0xFE; k[4] = 0x10; k[5] = 0x32; k[6] = 0x54; k[7] = 0x76;
  size_t extra_bytes_bl = sizeof(uint16_t);
  size_t extra_bytes_n = sizeof(float);
  std::vector<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2)
    + k_num_blocks * round_up(nc, nr) * extra_bytes_bl + round_up(nc, nr) * extra_bytes_n);
  std::vector<xnn_bfloat16> scale(nc * k_num_blocks, 853.6010);
  auto a = xnn_qs8_qc4w_packing_params{ -1, 0x8 };

  xnn_pack_qs8_qb4w_gemm_goi_w(g, nc, kc, nr, kr, sr, bl, /*n_stride=*/kc,
    k.data(), /*bias=*/nullptr, /*scale=*/scale.data(), packed_weights.data(), extra_bytes_bl, extra_bytes_n, /*params=*/&a);

  size_t k_stride = round_up_po2(kc, kr * sr * 2 /* planes */);

  // If filter is 4-bit, half k_stride (since we will scale k_stride by log2_filter_element_size, and we pass 0 for qc4).
  k_stride = round_up_po2(k_stride, 2) >> 1;

  size_t k_bytes = sizeof(int8_t) * k_stride * nr;
  size_t bias_bytes = sizeof(float) * nr;
  size_t ksum_bytes = sizeof(float) * nr;
  size_t block_bytes = sizeof(uint16_t) * k_num_blocks * nr;

  size_t start_offset = ksum_bytes + k_bytes / k_num_blocks;
  size_t stride = ksum_bytes + k_bytes + block_bytes + bias_bytes;
  size_t block_stride = (bl * nr) / 2 + (sizeof(uint16_t) * nr);

  // Fill in scales.
  xnn_init_blockwise_scale_bf16_params(
    /*channels=*/ nc,
    /*channels_tile=*/ nr,
    /*stride=*/ stride,
    /*num_blocks=*/k_num_blocks,
    /*block_stride=*/block_stride,
    /*scale=*/ scale.data(),
    /*packed_weight=*/ packed_weights.data() + start_offset);

  const std::vector<Matcher<uint8_t>> expected = {
    // kscaledsum
    // scaled row sum converted to bf16.
    0x00, 0x00, 0xd5, 0xc5, // -1 * 853.6010 (bf16) * sum(-8..+7) = 0xc5d50000

    // weights.
    0x40, 0x51, 0x62, 0x73, // kr0 | kr1
    0xC8, 0xD9, 0xEA, 0xFB, // kr2 | kr3
    // extra bytes bl
    0x55, 0x42,

    // extra bytes n - no bias for this test
    0, 0, 0, 0
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QB4W_GEMM_GOI_W, nc_gt_1) {
  size_t g = 1;
  size_t nc = 2;
  size_t kc = 8;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;
  size_t bl = 8;
  size_t k_num_blocks = kc / bl;

  std::vector<uint8_t> k(g * nc * kc / 2);
  k[0] = 0xA8; k[1] = 0xEC; k[2] = 0x20; k[3] = 0x64; k[4] = 0xB9; k[5] = 0xFD; k[6] = 0x31; k[7] = 0x75;

  // Example:
  // ------------------
  // 8 A C E | 0 2 4 6 |
  // ------------------
  // 9 B D F | 1 3 5 7 |
  // ------------------

  size_t extra_bytes_n = sizeof(float);
  size_t extra_bytes_bl = sizeof(uint16_t);
  std::vector<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2)
    + k_num_blocks * round_up(nc, nr) * extra_bytes_bl + round_up(nc, nr) * extra_bytes_n);
  std::vector<xnn_bfloat16> scale(nc * k_num_blocks, 853.6010);

  auto a = xnn_qs8_qc4w_packing_params{ -1, 0x8 };
  xnn_pack_qs8_qb4w_gemm_goi_w(g, nc, kc, nr, kr, sr, bl, /*n_stride=*/kc,
    k.data(), nullptr, /*scale=*/scale.data(), packed_weights.data(), extra_bytes_bl, extra_bytes_n, /*params=*/&a);

    size_t k_stride = round_up_po2(kc, kr * sr * 2 /* planes */);

  k_stride = round_up_po2(k_stride, 2) >> 1;

  size_t k_bytes = sizeof(int8_t) * k_stride * nr;
  size_t bias_bytes = sizeof(float) * nr;
  size_t ksum_bytes = sizeof(float) * nr;
  size_t block_bytes = sizeof(uint16_t) * k_num_blocks * nr;

  size_t start_offset = ksum_bytes + k_bytes / k_num_blocks;
  size_t stride = ksum_bytes + k_bytes + block_bytes + bias_bytes;
  size_t block_stride = (bl * nr) / 2 + (sizeof(uint16_t) * nr);

  xnn_init_blockwise_scale_bf16_params(
    /*channels=*/nc,
    /*channels_tile=*/nr,
    /*stride=*/stride,
    /*num_blocks=*/k_num_blocks,
    /*block_stride=*/block_stride,
    /*scale=*/scale.data(),
    /*packed_w=*/packed_weights.data() + start_offset);

  const std::vector<Matcher<uint8_t>> expected = {
    // kscaledsum
    // scaled row sum converted to bf16.
    0x00, 0x00, 0xd5, 0xc5, // -1 * 853.6010 (bf16) * (sum(-8..+7) = 0xc5d50000

    // weights
    0x80, 0xA2, 0xC4, 0xE6, // kr0 | kr1
    // extra bytes bl
    0x55, 0x42,

    // extra bytes n
    0, 0, 0, 0,

    // kscaledsum
    0x00, 0x00, 0x00, 0x00, // -1 * 853.6010 * (sum(-7, -5, -3, ..., 7)) = 0

    // weights
    0x91, 0xB3, 0xD5, 0xF7, // kr2 | kr3
    // extra bytes bl
    0x55, 0x42,

    // extra bytes n
    0, 0, 0, 0
  };

  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QB4W_GEMM_GOI_W, bl_lt_kc) {
  size_t g = 1;
  size_t nc = 1;
  size_t kc = 16;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;
  size_t bl = 8;
  size_t k_num_blocks = kc / bl;

  std::vector<uint8_t> k(g * nc * kc / 2);
  k[0] = 0x98; k[1] = 0xBA; k[2] = 0xDC; k[3] = 0xFE; k[4] = 0x10; k[5] = 0x32; k[6] = 0x54; k[7] = 0x76;
  size_t extra_bytes_n = sizeof(float);
  size_t extra_bytes_bl = sizeof(uint16_t);
  std::vector<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2)
    + k_num_blocks * round_up(nc, nr) * extra_bytes_bl + round_up(nc, nr) * extra_bytes_n);
  std::vector<xnn_bfloat16> scale(nc * k_num_blocks, 853.6010);


  auto a = xnn_qs8_qc4w_packing_params{ -1, 0x8 };
  xnn_pack_qs8_qb4w_gemm_goi_w(g, nc, kc, nr, kr, sr, bl, /*n_stride=*/kc,
    k.data(), /*bias=*/nullptr, /*scale=*/scale.data(), packed_weights.data(), extra_bytes_bl, extra_bytes_n, /*params=*/&a);

    size_t k_stride = round_up_po2(kc, kr * sr * 2 /* planes */);

  k_stride = round_up_po2(k_stride, 2) >> 1;

  size_t k_bytes = sizeof(int8_t) * k_stride * nr;
  size_t bias_bytes = sizeof(float) * nr;
  size_t ksum_bytes = sizeof(float) * nr;
  size_t block_bytes = sizeof(uint16_t) * k_num_blocks * nr;

  size_t start_offset = ksum_bytes + k_bytes / k_num_blocks;
  size_t stride = ksum_bytes + k_bytes + block_bytes + bias_bytes;
  size_t block_stride = (bl * nr) / 2 + (sizeof(uint16_t) * nr);

  // Fill in scales.
  xnn_init_blockwise_scale_bf16_params(
    /*channels=*/ nc,
    /*channels_tile=*/ nr,
    /*stride=*/ stride,
    /*num_blocks=*/k_num_blocks,
    /*block_stride=*/block_stride,
    /*scale=*/ scale.data(),
    /*packed_weight=*/ packed_weights.data() + start_offset);


  const std::vector<Matcher<uint8_t>> expected = {
    // kscaledsum
    // scaled row sum converted to bf16.
    0x00, 0x00, 0xd5, 0xc5, // -1 * 853.6010 (bf16) * (sum(-8..+7) = 0xc5d50000

    // weights
    0x40, 0x51, 0x62, 0x73, // kr0 | kr1
    // extra bytes bl
    0x55, 0x42,

    // weights
    0xC8, 0xD9, 0xEA, 0xFB, // kr2 | kr3
    // extra bytes bl
    0x55, 0x42,

    // extra bytes n - no bias for this test
    0, 0, 0, 0
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QD8_F32_QB4W_GEMM_GIO_W, bl_eq_kc) {
  size_t g = 1;
  size_t nc = 2;
  size_t kc = 8;
  size_t nr = 1;
  size_t kr = 4;
  size_t sr = 1;
  size_t bl = 8;
  size_t k_num_blocks = kc / bl;

  std::vector<int32_t> b(g * nc);
  std::iota(b.begin(), b.end(), 0);
  std::vector<uint8_t> k(g * nc * kc / 2);
  k[0] = 0x98; k[1] = 0xBA; k[2] = 0xDC; k[3] = 0xFE; k[4] = 0x10; k[5] = 0x32; k[6] = 0x54; k[7] = 0x76;
  // Example:
  // |-----------|
  // |  8  |  9  |
  // |  A  |  B  |
  // |  C  |  D  |
  // |  E  |  F  |
  // |-----------|
  // |  0  |  1  |
  // |  2  |  3  |
  // |  4  |  5  |
  // |  6  |  7  |
  // |-----------|

  size_t extra_bytes_n = sizeof(float);
  size_t extra_bytes_bl = sizeof(uint16_t);
  std::vector<uint8_t> packed_weights(g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2)
    + k_num_blocks * round_up(nc, nr) * extra_bytes_bl + round_up(nc, nr) * extra_bytes_n);
  std::vector<xnn_bfloat16> scale(nc * k_num_blocks, 853.6010);


  auto a = xnn_qs8_qc4w_packing_params{ -1, 0x8 };

  size_t k_stride = round_up_po2(kc, kr * sr * 2 /* planes */);

  k_stride = round_up_po2(k_stride, 2) >> 1;

  xnn_pack_qs8_qb4w_gemm_gio_w(g, nc, kc, nr, kr, sr, /*k_stride =*/nc, bl,
    k.data(), nullptr, /*scale=*/scale.data(), packed_weights.data(), extra_bytes_bl, extra_bytes_n, /*params=*/&a);

  size_t k_bytes = sizeof(int8_t) * k_stride * nr;
  size_t bias_bytes = sizeof(float) * nr;
  size_t ksum_bytes = sizeof(float) * nr;
  size_t block_bytes = sizeof(uint16_t) * k_num_blocks * nr;

  size_t start_offset = ksum_bytes + k_bytes / k_num_blocks;
  size_t stride = ksum_bytes + k_bytes + block_bytes + bias_bytes;
  size_t block_stride = (bl * nr) / 2 + (sizeof(uint16_t) * nr);

  xnn_init_blockwise_scale_bf16_params(
    /*channels=*/nc,
    /*channels_tile=*/nr,
    /*stride=*/stride,
    /*num_blocks=*/k_num_blocks,
    /*block_stride=*/block_stride,
    /*scale=*/scale.data(),
    /*packed_w=*/packed_weights.data() + start_offset);

  const std::vector<Matcher<uint8_t>> expected = {
    // kscaledsum
    0x00, 0x00, 0xd5, 0xc5, // -1 * 853.6010 (bf16) * (sum(-8..+7) = 0xc5d50000

    // weights
    0x80, 0xA2, 0xC4, 0xE6, // kr0 | kr1
    // extra bytes bl
    0x55, 0x42,

    // extra bytes n
    0, 0, 0, 0,

    // kscaledsum
    // scaled row sum converted to bf16.
    0x00, 0x00, 0x00, 0x00, // -1 * 853.6010 * (sum(-7, -5, -3, ..., 7)) = 0

    // weights
    0x91, 0xB3, 0xD5, 0xF7, // kr2 | kr3
    // extra bytes bl
    0x55, 0x42,

    // extra bytes n
    0, 0, 0, 0
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_GEMM_GIO_W, g_eq_1) {
  size_t g = 1;
  size_t nc = 2;
  size_t kc = 2;
  size_t nr = 1;
  size_t kr = 1;
  size_t sr = 1;

  std::vector<float> b(g * nc);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(g * nc * kc);
  std::iota(k.begin(), k.end(), static_cast<float>(b.size())); // k = [2, 3, 4, 5]
  xnnpack::Buffer<float> packed_weights(g * round_up(nc, nr) * (1 + round_up_po2(kc, kr * sr)));
  xnn_pack_f32_gemm_gio_w(g, nc, kc, nr, kr, sr, nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<Matcher<float>> expected = {
    0.0f,
    2.0f, 4.f,
    1.0f,
    3.0f, 5.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_GEMM_GIO_W, g_eq_1_nr_gt_1_kr_gt_1) {
  size_t g = 1;
  size_t nc = 3;
  size_t kc = 3;
  size_t nr = 2;
  size_t kr = 2;
  size_t sr = 1;

  std::vector<float> b(g * nc);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2]
  std::vector<float> k(g * nc * kc);
  std::iota(k.begin(), k.end(), static_cast<float>(b.size())); // k = [3, 4, 5, 6, 7, 8, 9, 10, 11]
  xnnpack::Buffer<float> packed_weights(g * round_up(nc, nr) * (1 + round_up_po2(kc, kr * sr)));
  xnn_pack_f32_gemm_gio_w(g, nc, kc, nr, kr, sr, nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<Matcher<float>> expected = {
    0.0f, 1.0f,
    3.0f, 6.0f, 4.0f, 7.0f,
    9.0f, 0.0f, 10.0f, 0.0f,

    2.0f, _,
    5.0f, 8.0f, _, _,
    11.0f, 0.0f, _, _,
  };
  EXPECT_THAT(packed_weights, testing::ElementsAreArray(expected));
}

TEST(PACK_F32_GEMM_GIO_W, g_gt_1) {
  size_t g = 3;
  size_t nc = 2;
  size_t kc = 2;
  size_t nr = 1;
  size_t kr = 1;
  size_t sr = 1;

  std::vector<float> b(g * nc);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4, 5]
  std::vector<float> k(g * nc * kc);
  std::iota(k.begin(), k.end(), static_cast<float>(b.size())); // k = [6,7,8,9,10,11,12,13,14,15,16,17]
  xnnpack::Buffer<float> packed_weights(g * round_up(nc, nr) * (1 + round_up_po2(kc, kr * sr)));
  xnn_pack_f32_gemm_gio_w(g, nc, kc, nr, kr, sr, nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<Matcher<float>> expected = {
    0.0f,
    6.0f, 8.f,
    1.0f,
    7.0f, 9.0f,
    2.0f,
    10.0f, 12.0f,
    3.0f,
    11.0f, 13.0f,
    4.0f,
    14.0f, 16.0f,
    5.0f,
    15.0f, 17.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_GEMM_GIO_W, g_gt_1_nr_gt_1_kr_gt_1) {
  size_t g = 3;
  size_t nc = 3;
  size_t kc = 3;
  size_t nr = 2;
  size_t kr = 2;
  size_t sr = 1;

  std::vector<float> b(g * nc);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4, 5, 6, 7, 8]
  std::vector<float> k(g * nc * kc);
  std::iota(k.begin(), k.end(), static_cast<float>(b.size())); // k = [
                                                               //   9,10,11,12,13,14,15,16,17,
                                                               //   18,19,20,21,22,23,24,25,26,
                                                               //   27,28,29,30,31,32,33,34,35
                                                               // ]
  xnnpack::Buffer<float> packed_weights(g * round_up(nc, nr) * (1 + round_up_po2(kc, kr * sr)));
  xnn_pack_f32_gemm_gio_w(g, nc, kc, nr, kr, sr, nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<Matcher<float>> expected = {
    // Group 1.
    0.0f, 1.0f,
    9.0f, 12.0f, 10.0f, 13.0f,
    15.0f, 0.0f, 16.0f, 0.0f,
    2.0f, _,
    11.0f, 14.0f, _, _,
    17.0f, 0.0f, _, _,
    // Group 2.
    3.0f, 4.0f,
    18.0f, 21.0f, 19.0f, 22.0f,
    24.0f, 0.0f, 25.0f, 0.0f,
    5.0f, _,
    20.0f, 23.0f, _, _,
    26.0f, 0.0f, _, _,
    // Group 3.
    6.0f, 7.0f,
    27.0f, 30.0f, 28.0f, 31.0f,
    33.0f, 0.0f, 34.0f, 0.0f,
    8.0f, _,
    29.0f, 32.0f, _, _,
    35.0f, 0.0f, _, _,
  };
  EXPECT_THAT(packed_weights, testing::ElementsAreArray(expected));
}

float packed_bf16(xnn_bfloat16 a, xnn_bfloat16 b) {
  union {
    float f;
    xnn_bfloat16 bf[2];
  } result;
  result.bf[0] = a;
  result.bf[1] = b;
  return result.f;
}

TEST(PACK_BF16_F32_GEMM_GIO_W, g_eq_1) {
  size_t g = 1;
  size_t nc = 2;
  size_t kc = 2;
  size_t nr = 1;
  size_t kr = 1;
  size_t sr = 1;

  std::vector<float> b(g * nc);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<xnn_bfloat16> k(g * nc * kc);
  std::iota(k.begin(), k.end(), static_cast<float>(b.size())); // k = [2, 3, 4, 5]
  xnnpack::Buffer<float> packed_weights(g * round_up(nc, nr) + g * round_up(nc, nr) * round_up_po2(kc, kr * sr) / 2);
  xnn_pack_bf16_f32_gemm_gio_w(g, nc, kc, nr, kr, sr, nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<Matcher<float>> expected = {
    0.0f,
    packed_bf16(2.0f, 4.f),
    1.0f,
    packed_bf16(3.0f, 5.0f),
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_BF16_F32_GEMM_GIO_W, g_eq_1_nr_gt_1_kr_gt_1) {
  size_t g = 1;
  size_t nc = 3;
  size_t kc = 3;
  size_t nr = 2;
  size_t kr = 2;
  size_t sr = 1;

  std::vector<float> b(g * nc);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2]
  std::vector<xnn_bfloat16> k(g * nc * kc);
  std::iota(k.begin(), k.end(), static_cast<float>(b.size())); // k = [3, 4, 5, 6, 7, 8, 9, 10, 11]
  xnnpack::Buffer<float> packed_weights(g * round_up(nc, nr) + g * round_up(nc, nr) * round_up_po2(kc, kr * sr) / 2);
  xnn_pack_bf16_f32_gemm_gio_w(g, nc, kc, nr, kr, sr, nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<Matcher<float>> expected = {
    0.0f, 1.0f,
    packed_bf16(3.0f, 6.0f), packed_bf16(4.0f, 7.0f),
    packed_bf16(9.0f, 0.0f), packed_bf16(10.0f, 0.0f),
    2.0f, _,
    packed_bf16(5.0f, 8.0f), _,
    packed_bf16(11.0f, 0.0f), _,
  };
  EXPECT_THAT(packed_weights, testing::ElementsAreArray(expected));
}

TEST(PACK_BF16_F32_GEMM_GIO_W, g_gt_1) {
  size_t g = 3;
  size_t nc = 2;
  size_t kc = 2;
  size_t nr = 1;
  size_t kr = 1;
  size_t sr = 1;

  std::vector<float> b(g * nc);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4, 5]
  std::vector<xnn_bfloat16> k(g * nc * kc);
  std::iota(k.begin(), k.end(), static_cast<float>(b.size())); // k = [6,7,8,9,10,11,12,13,14,15,16,17]
  xnnpack::Buffer<float> packed_weights(g * round_up(nc, nr) + g * round_up(nc, nr) * round_up_po2(kc, kr * sr) / 2);
  xnn_pack_bf16_f32_gemm_gio_w(g, nc, kc, nr, kr, sr, nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<Matcher<float>> expected = {
    0.0f,
    packed_bf16(6.0f, 8.f),
    1.0f,
    packed_bf16(7.0f, 9.0f),
    2.0f,
    packed_bf16(10.0f, 12.0f),
    3.0f,
    packed_bf16(11.0f, 13.0f),
    4.0f,
    packed_bf16(14.0f, 16.0f),
    5.0f,
    packed_bf16(15.0f, 17.0f),
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_BF16_F32_GEMM_GIO_W, g_gt_1_nr_gt_1_kr_gt_1) {
  size_t g = 3;
  size_t nc = 3;
  size_t kc = 3;
  size_t nr = 2;
  size_t kr = 2;
  size_t sr = 1;

  std::vector<float> b(g * nc);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4, 5, 6, 7, 8]
  std::vector<xnn_bfloat16> k(g * nc * kc);
  std::iota(k.begin(), k.end(), static_cast<float>(b.size())); // k = [
                                                               //   9,10,11,12,13,14,15,16,17,
                                                               //   18,19,20,21,22,23,24,25,26,
                                                               //   27,28,29,30,31,32,33,34,35
                                                               // ]
  xnnpack::Buffer<float> packed_weights(g * round_up(nc, nr) + g * round_up(nc, nr) * round_up_po2(kc, kr * sr) / 2);
  xnn_pack_bf16_f32_gemm_gio_w(g, nc, kc, nr, kr, sr, nc,
    k.data(), b.data(), /*scale=*/nullptr, packed_weights.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<Matcher<float>> expected = {
    // Group 1.
    0.0f, 1.0f,
    packed_bf16(9.0f, 12.0f), packed_bf16(10.0f, 13.0f),
    packed_bf16(15.0f, 0.0f), packed_bf16(16.0f, 0.0f),
    2.0f, _,
    packed_bf16(11.0f, 14.0f), _,
    packed_bf16(17.0f, 0.0f), _,
    // Group 2.
    3.0f, 4.0f,
    packed_bf16(18.0f, 21.0f), packed_bf16(19.0f, 22.0f),
    packed_bf16(24.0f, 0.0f), packed_bf16(25.0f, 0.0f),
    5.0f, _,
    packed_bf16(20.0f, 23.0f), _,
    packed_bf16(26.0f, 0.0f), _,
    // Group 3.
    6.0f, 7.0f,
    packed_bf16(27.0f, 30.0f), packed_bf16(28.0f, 31.0f),
    packed_bf16(33.0f, 0.0f), packed_bf16(34.0f, 0.0f),
    8.0f, _,
    packed_bf16(29.0f, 32.0f), _,
    packed_bf16(35.0f, 0.0f), _,
  };
  EXPECT_THAT(packed_weights, testing::ElementsAreArray(expected));
}

// DWCONV packing tests.

TEST(PACK_QU8_DWCONV_GHW_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<uint8_t> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<uint8_t>(b.size()));

  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qu8_packing_params params = {};
  params.input_zero_point = 127;
  params.kernel_zero_point = 127;
  xnn_pack_qu8_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const int32_t bias_offset = h * w * params.input_zero_point * params.kernel_zero_point;
  ASSERT_EQ(bias_offset, 48387);
  const std::vector<Matcher<uint8_t>> expected = {
    // bias first
    // 48387 + 0 - (2 + 3 + 4) * 127 = 47,244 = 0xB88C
    0x8C, 0xB8, 0, 0,
    // 48387 + 1 - (5 + 6 + 7) * 127 = 46,102 = 0xB416
    0x16, 0xB4, 0, 0,
    // then weights, channels first
    2, 5,
    3, 6,
    4, 7,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QU8_DWCONV_GHW_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<uint8_t> k(c * h * w);  // k = [
                                      //   5, 6, 7,
                                      //   8, 9, 10,
                                      //   11, 12, 13,
                                      //   14, 15, 16,
                                      //   17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<uint8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qu8_packing_params params = {};
  params.input_zero_point = 127;
  params.kernel_zero_point = 127;
  xnn_pack_qu8_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const int32_t bias_offset = h * w * params.input_zero_point * params.kernel_zero_point;
  ASSERT_EQ(bias_offset, 48387);
  const std::vector<Matcher<uint8_t>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    // 48387 + 0 - (5 + 6 + 7) * 127 = 46,101 = 0xB415
    0x15, 0xB4, 0, 0,
    // 48387 + 1 - (8 + 9 + 10) * 127 = 44,959 = 0xAF9F
    0x9F, 0xAF, 0, 0,
    // then weights, channels first
    5, 8, 6, 9, 7, 10,
    // bias again
    // 48387 + 2 - (11 + 12 + 13) * 127 = 43,817 = 0xAB29
    0x29, 0xAB, 0, 0,
    // 48387 + 3 - (14 + 15 + 16) * 127 = 42,675 = 0xA6B3
    0xB3, 0xA6, 0, 0,
    // then weights, channels first
    11, 14, 12, 15, 13, 16,
    // bias again
    // 48387 + 4 - (17 + 18 + 19) * 127 = 41,533 = 0xA23D
    0x3D, 0xA2, 0, 0,
    _, _, _, _,
    // then weights, channels first
    17, _, 18, _, 19, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QU8_DWCONV_GHW_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<uint8_t> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<uint8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qu8_packing_params params = {};
  params.input_zero_point = 127;
  params.kernel_zero_point = 127;
  xnn_pack_qu8_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const int32_t bias_offset = h * w * params.input_zero_point * params.kernel_zero_point;
  ASSERT_EQ(bias_offset, 64516);
  const std::vector<Matcher<uint8_t>> expected = {
    // bias first (cr == 2 of them)
    // 64516 + 0 - (2 + 3 + 4 + 5) * 127 = 62,738 = 0xF512
    0x12, 0xF5, 0, 0,
    // 64516 + 1 - (6 + 7 + 8 + 9) * 127 = 60,707 = 0xED23
    0x23, 0xED, 0, 0,
    // then weights, channels first
    2, 6,
    // go down the columns first
    4, 8, 3, 7, 5, 9,
    // followed by 10 kernel zero values to make up the difference with
    // primary_tile
    127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QU8_DWCONV_GHW_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<uint8_t> k(c * h * w);  // k = [
                                      //   5, 6,
                                      //   7, 8,
                                      //   9, 10,
                                      //   11, 12,
                                      //   13, 14,
                                      //   15, 16,
                                      //   17, 18,
                                      //   19, 20,
                                      //   21, 22,
                                      //   23, 24]
  std::iota(k.begin(), k.end(), static_cast<uint8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qu8_packing_params params = {};
  params.input_zero_point = 127;
  params.kernel_zero_point = 127;
  xnn_pack_qu8_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const int32_t bias_offset = h * w * params.input_zero_point * params.kernel_zero_point;
  ASSERT_EQ(bias_offset, 64516);
  const std::vector<Matcher<uint8_t>> expected = {
    // bias first (cr == 2 of them)
    // 64516 + 0 - (5 + 6 + 7 + 8) * 127 = 61,214 = 0xEF1E
    0x1E, 0xEF, 0, 0,
    // 64516 + 1 - (9 + 10 + 11 + 12) * 127 = 59,183 = 0xE72F
    0x2F, 0xE7, 0, 0,
    // then weights, channels first
    5, 9,
    // go down the columns first
    7, 11,
    6, 10,
    8, 12,
    // followed by 10 kernel zero values to make up the difference with
    // primary_tile
    127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
    // bias first (cr == 2 of them)
    // 64516 + 2 - (13 + 14 + 15 + 16) * 127 = 57,152 = 0xDF40
    0x40, 0xDF, 0, 0,
    // 64516 + 3 - (17 + 18 + 19 + 20) * 127 = 55,121 = 0xD751
    0x51, 0xD7, 0, 0,
    // then weights, channels first
    13, 17, 15, 19, 14, 18, 16, 20,
    127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
    // bias
    // 64516 + 4 - (21 + 22 + 23 + 24) * 127 = 53,090 = 0xCF62
    0x62, 0xCF, 0, 0,
    _, _, _, _,
    // weights
    21, _, 23, _, 22, _, 24, _,
    127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QU8_DWCONV_HWG_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<uint8_t> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<uint8_t>(b.size()));

  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qu8_packing_params params = {};
  params.input_zero_point = 127;
  params.kernel_zero_point = 127;
  xnn_pack_qu8_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const int32_t bias_offset = h * w * params.input_zero_point * params.kernel_zero_point;
  ASSERT_EQ(bias_offset, 48387);
  const std::vector<Matcher<uint8_t>> expected = {
    // bias first
    // 48387 + 0 - (2 + 4 + 6) * 127 = 46,863 = 0xB70F
    0x0F, 0xB7, 0, 0,
    // 48387 + 1 - (3 + 5 + 7) * 127 = 46,483 = 0xB593
    0x93, 0xB5, 0, 0,
    // then weights, channels first
    2, 3,
    4, 5,
    6, 7,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QU8_DWCONV_HWG_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<uint8_t> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<uint8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qu8_packing_params params = {};
  params.input_zero_point = 127;
  params.kernel_zero_point = 127;
  xnn_pack_qu8_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const int32_t bias_offset = h * w * params.input_zero_point * params.kernel_zero_point;
  ASSERT_EQ(bias_offset, 48387);
  const std::vector<Matcher<uint8_t>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    // 48387 + 0 - (5 + 10 + 15) * 127 = 44577 = 0xAE21
    0x21, 0xAE, 0, 0,
    // 48387 + 1 - (6 + 11 + 16) * 127 = 44197 = 0xACA5
    0xA5, 0xAC, 0, 0,
    // then weights, channels first
    5, 6, 10, 11, 15, 16,
    // bias again
    // 48387 + 2 - (7, 12, 17) * 127 = 43817 = 0xAB29
    0x29, 0xAB, 0, 0,
    // 48387 + 3 - (8, 13, 18) * 127 = 43434 = 0xA9AD
    0xAD, 0xA9, 0, 0,
    // then weights, channels first
    7, 8, 12, 13, 17, 18,
    // bias again
    // 48387 + 4 - (9, 14, 19) * 127 = 43053 = 0xA831
    0x31, 0xA8, 0, 0,
    _, _, _, _,
    // then weights, channels first
    9, _, 14, _, 19, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QU8_DWCONV_HWG_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<uint8_t> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<uint8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qu8_packing_params params = {};
  params.input_zero_point = 127;
  params.kernel_zero_point = 127;
  xnn_pack_qu8_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const int32_t bias_offset = h * w * params.input_zero_point * params.kernel_zero_point;
  ASSERT_EQ(bias_offset, 64516);
  const std::vector<Matcher<uint8_t>> expected = {
    // bias first (cr == 2 of them)
    // 64516 + 0 - (2 + 4 + 6 + 8) * 127 = 61976 = 0xF218
    0x18, 0xF2, 0, 0,
    // 64516 + 1 - (3 + 5 + 7 + 9) * 127 = 61469 = 0xF01D
    0x1D, 0xF0, 0, 0,
    // then weights, channels first
    2, 3,
    // go down the columns first
    6, 7, 4, 5, 8, 9,
    // followed by 10 kernel zero values to make up the difference with
    // primary_tile
    127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QU8_DWCONV_HWG_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<uint8_t> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19,
                                      //   20, 21, 22, 23, 24]
  std::iota(k.begin(), k.end(), static_cast<uint8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qu8_packing_params params = {};
  params.input_zero_point = 127;
  params.kernel_zero_point = 127;
  xnn_pack_qu8_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const int32_t bias_offset = h * w * params.input_zero_point * params.kernel_zero_point;
  ASSERT_EQ(bias_offset, 64516);
  const std::vector<Matcher<uint8_t>> expected = {
    // bias first (cr == 2 of them)
    // 64516 + 0 - (5 + 10 + 15 + 20) * 127 = 58166 = 0xE336
    0x36, 0xE3, 0, 0,
    // 64516 + 1 - (6 + 11 + 16 + 21) * 127 = 57659 = 0xE13B
    0x3B, 0xE1, 0, 0,
    // then weights, channels first
    5, 6,
    // go down the columns first
    15, 16,
    10, 11,
    20, 21,
    // followed by 10 kernel zero values to make up the difference with
    // primary_tile
    127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
    // bias first (cr == 2 of them)
    // 64516 + 2 - (7 + 12 + 17 + 22) * 127 = 57152 = 0xDF40
    0x40, 0xDF, 0, 0,
    // 64516 + 3 - (8 + 13 + 18 + 23) * 127 = 56645 = 0xDD45
    0x45, 0xDD, 0, 0,
    // then weights, channels first
    7, 8, 17, 18, 12, 13, 22, 23,
    127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
    // bias
    // 64516 + 4 - (9 + 14 + 19 + 24) * 127 = 56138 = 0xDB4A
    0x4A, 0xDB, 0, 0,
    _, _, _, _,
    // weights
    9, _, 19, _, 14, _, 24, _,
    127, 127, 127, 127, 127, 127, 127, 127, 127, 127,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_DWCONV_GHW_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<int8_t> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<int8_t>(b.size()));

  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qs8_packing_params params = {};
  params.input_zero_point = 127;
  xnn_pack_qs8_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const std::vector<Matcher<uint8_t>> expected = {
    // bias first
    // (2 + 3 + 4) * 127 = -1143 = 0xFFFFFB89
    0x89, 0xFB, 0xFF, 0xFF,
    // (5 + 6 + 7) * 127 = -2285 = 0xFFFFF713
    0x13, 0xF7, 0xFF, 0xFF,
    // then weights, channels first
    2, 5,
    3, 6,
    4, 7,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_DWCONV_GHW_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<int8_t> k(c * h * w);  // k = [
                                      //   5, 6, 7,
                                      //   8, 9, 10,
                                      //   11, 12, 13,
                                      //   14, 15, 16,
                                      //   17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<int8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qs8_packing_params params = {};
  params.input_zero_point = 127;
  xnn_pack_qs8_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const std::vector<Matcher<uint8_t>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    // 0 - (5 + 6 + 7) * 127 = -2286 = 0xFFFFF712
    0x12, 0xF7, 0xFF, 0xFF,
    // 1 - (8 + 9 + 10) * 127 = -3428 = 0xFFFFF29C
    0x9C, 0xF2, 0xFF, 0xFF,
    // then weights, channels first
    5, 8, 6, 9, 7, 10,
    // bias again
    // 2 - (11 + 12 + 13) * 127 = -4570 = 0xFFFFEE26
    0x26, 0xEE, 0xFF, 0xFF,
    // 3 - (14 + 15 + 16) * 127 = -5712 = 0xFFFFE9B0
    0xB0, 0xE9, 0xFF, 0xFF,
    // then weights, channels first
    11, 14, 12, 15, 13, 16,
    // bias again
    // 4 - (17 + 18 + 19) * 127 = -6854 = 0xFFFFE53A
    0x3A, 0xE5, 0xFF, 0xFF,
    _, _, _, _,
    // then weights, channels first
    17, _, 18, _, 19, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_DWCONV_GHW_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<int8_t> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<int8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qs8_packing_params params = {};
  params.input_zero_point = 127;
  xnn_pack_qs8_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const std::vector<Matcher<uint8_t>> expected = {
    // bias first (cr == 2 of them)
    // 0 - (2 + 3 + 4 + 5) * 127 = -1778 = 0xFFFFF90E
    0x0E, 0xF9, 0xFF, 0xFF,
    // 1 - (6 + 7 + 8 + 9) * 127 = -3809 = 0xFFFFF11F
    0x1F, 0xF1, 0xFF, 0xFF,
    // then weights, channels first
    2, 6,
    // go down the columns first
    4, 8, 3, 7, 5, 9,
    // followed by 10 zero values to make up the difference with primary_tile
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_DWCONV_GHW_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<int8_t> k(c * h * w);  // k = [
                                      //   5, 6,
                                      //   7, 8,
                                      //   9, 10,
                                      //   11, 12,
                                      //   13, 14,
                                      //   15, 16,
                                      //   17, 18,
                                      //   19, 20,
                                      //   21, 22,
                                      //   23, 24]
  std::iota(k.begin(), k.end(), static_cast<int8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qs8_packing_params params = {};
  params.input_zero_point = 127;
  xnn_pack_qs8_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const std::vector<Matcher<uint8_t>> expected = {
    // bias first (cr == 2 of them)
    // 0 - (5 + 6 + 7 + 8) * 127 = -3302 = 0xFFFFF31A
    0x1A, 0xF3, 0xFF, 0xFF,
    // 1 - (9 + 10 + 11 + 12) * 127 = -5333 = 0xFFFFEB2B
    0x2B, 0xEB, 0xFF, 0xFF,
    // then weights, channels first
    5, 9,
    // go down the columns first
    7, 11,
    6, 10,
    8, 12,
    // followed by 10 zero values to make up the difference with primary_tile
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // bias first (cr == 2 of them)
    // 2 - (13 + 14 + 15 + 16) * 127 = -7364 = 0xFFFFE33C
    0x3C, 0xE3, 0xFF, 0xFF,
    // 3 - (17 + 18 + 19 + 20) * 127 = -9395 = 0xFFFFDB4D
    0x4D, 0xDB, 0xFF, 0xFF,
    // then weights, channels first
    13, 17, 15, 19, 14, 18, 16, 20,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // bias
    // 4 - (21 + 22 + 23 + 24) * 127 = -11426 = 0xFFFFD35E
    0x5E, 0xD3, 0xFF, 0xFF,
    _, _, _, _,
    // weights
    21, _, 23, _, 22, _, 24, _,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_DWCONV_HWG_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<int8_t> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<int8_t>(b.size()));

  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qs8_packing_params params = {};
  params.input_zero_point = 127;
  xnn_pack_qs8_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const std::vector<Matcher<uint8_t>> expected = {
    // bias first
    // 0 - (2 + 4 + 6) * 127 = -1524 = 0xFFFFFA0C
    0x0C, 0xFA, 0xFF, 0xFF,
    // 1 - (3 + 5 + 7) * 127 = -1904 = 0xFFFFF890
    0x90, 0xF8, 0xFF, 0xFF,
    // then weights, channels first
    2, 3,
    4, 5,
    6, 7,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_DWCONV_HWG_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<int8_t> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<int8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qs8_packing_params params = {};
  params.input_zero_point = 127;
  xnn_pack_qs8_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const std::vector<Matcher<uint8_t>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    // 0 - (5 + 10 + 15) * 127 = -3810 = 0xFFFFF11E
    0x1E, 0xF1, 0xFF, 0xFF,
    // 1 - (6 + 11 + 16) * 127 = -4190 = 0xFFFFEFA2
    0xA2, 0xEF, 0xFF, 0xFF,
    // then weights, channels first
    5, 6, 10, 11, 15, 16,
    // bias again
    // 2 - (7, 12, 17) * 127 = -45709 = 0xFFFFEE26
    0x26, 0xEE, 0xFF, 0xFF,
    // 3 - (8, 13, 18) * 127 = -4950 = 0xFFFFECAA
    0xAA, 0xEC, 0xFF, 0xFF,
    // then weights, channels first
    7, 8, 12, 13, 17, 18,
    // bias again
    // 4 - (9, 14, 19) * 127 = -5330 = 0xFFFFEB2E
    0x2E, 0xEB, 0xFF, 0xFF,
    _, _, _, _,
    // then weights, channels first
    9, _, 14, _, 19, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_DWCONV_HWG_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<int8_t> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<int8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qs8_packing_params params = {};
  params.input_zero_point = 127;
  xnn_pack_qs8_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const std::vector<Matcher<uint8_t>> expected = {
    // bias first (cr == 2 of them)
    // 0 - (2 + 4 + 6 + 8) * 127 = -2540 = 0xFFFFF614
    0x14, 0xF6, 0xFF, 0xFF,
    // 1 - (3 + 5 + 7 + 9) * 127 = -3047 = 0xFFFFF419
    0x19, 0xF4, 0xFF, 0xFF,
    // then weights, channels first
    2, 3,
    // go down the columns first
    6, 7, 4, 5, 8, 9,
    // followed by 10 zero values to make up the difference with primary_tile
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_DWCONV_HWG_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<int32_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<int8_t> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19,
                                      //   20, 21, 22, 23, 24]
  std::iota(k.begin(), k.end(), static_cast<int8_t>(b.size()));
  xnnpack::Buffer<uint8_t> packed_weights(((primary_tile + sizeof(int32_t)/sizeof(uint8_t)) * round_up_po2(c, cr)));

  xnn_qs8_packing_params params = {};
  params.input_zero_point = 127;
  xnn_pack_qs8_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      &params);

  const std::vector<Matcher<uint8_t>> expected = {
    // bias first (cr == 2 of them)
    // 0 - (5 + 10 + 15 + 20) * 127 = -6350 = 0xFFFFE732
    0x32, 0xE7, 0xFF, 0xFF,
    // 1 - (6 + 11 + 16 + 21) * 127 = -6857 = 0xFFFFE537
    0x37, 0xE5, 0xFF, 0xFF,
    // then weights, channels first
    5, 6,
    // go down the columns first
    15, 16,
    10, 11,
    20, 21,
    // followed by 10 zero values to make up the difference with primary_tile
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // bias first (cr == 2 of them)
    // 2 - (7 + 12 + 17 + 22) * 127 = -7364 = 0xFFFFE33C
    0x3C, 0xE3, 0xFF, 0xFF,
    // 3 - (8 + 13 + 18 + 23) * 127 = -7871 = 0xFFFFE141
    0x41, 0xE1, 0xFF, 0xFF,
    // then weights, channels first
    7, 8, 17, 18, 12, 13, 22, 23,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // bias
    // 4 - (9 + 14 + 19 + 24) * 127 = -8378 = 0xFFFFDF46
    0x46, 0xDF, 0xFF, 0xFF,
    _, _, _, _,
    // weights
    9, _, 19, _, 14, _, 24, _,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_GHW_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<uint16_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<uint16_t> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f16_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first
    0, 1,
    // then weights, channels first
    2, 5,
    3, 6,
    4, 7,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_GHW_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<uint16_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<uint16_t> k(c * h * w);  // k = [
                                      //   5, 6, 7,
                                      //   8, 9, 10,
                                      //   11, 12, 13,
                                      //   14, 15, 16,
                                      //   17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f16_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    0, 1,
    // then weights, channels first
    5, 8, 6, 9, 7, 10,
    // bias again
    2, 3,
    // then weights, channels first
    11, 14, 12, 15, 13, 16,
    // bias again
    4, _,
    // then weights, channels first
    17, _, 18, _, 19, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_GHW_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<uint16_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<uint16_t> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f16_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first (cr == 2 of them)
    0, 1,
    // then weights, channels first
    2, 6,
    // go down the columns first
    4, 8, 3, 7, 5, 9,
    // followed by 10 zero values to make up the difference with primary_tile
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_GHW_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<uint16_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<uint16_t> k(c * h * w);  // k = [
                                      //   5, 6,
                                      //   7, 8,
                                      //   9, 10,
                                      //   11, 12,
                                      //   13, 14,
                                      //   15, 16,
                                      //   17, 18,
                                      //   19, 20,
                                      //   21, 22,
                                      //   23, 24]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f16_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first (cr == 2 of them)
    0, 1,
    // then weights, channels first
    5, 9,
    // go down the columns first
    7, 11,
    6, 10,
    8, 12,
    // followed by 10 zero values to make up the difference with primary_tile
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // bias first (cr == 2 of them)
    2, 3,
    // then weights, channels first
    13, 17, 15, 19, 14, 18, 16, 20,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // bias
    4, _,
    // weights
    21, _, 23, _, 22, _, 24, _,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_HWG_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<uint16_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<uint16_t> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f16_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first
    0, 1,
    // then weights, channels first
    2, 3,
    4, 5,
    6, 7,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_HWG_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<uint16_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<uint16_t> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f16_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    0, 1,
    // then weights, channels first
    5, 6, 10, 11, 15, 16,
    // bias again
    2, 3,
    // then weights, channels first
    7, 8, 12, 13, 17, 18,
    // bias again
    4, _,
    // then weights, channels first
    9, _, 14, _, 19, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_HWG_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<uint16_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1]
  std::vector<uint16_t> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f16_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first (cr == 2 of them)
    0, 1,
    // then weights, channels first
    2, 3,
    // go down the columns first
    6, 7, 4, 5, 8, 9,
    // followed by 10 zero values to make up the difference with primary_tile
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_HWG_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<uint16_t> b(c);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2, 3, 4]
  std::vector<uint16_t> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19,
                                      //   20, 21, 22, 23, 24]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f16_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first (cr == 2 of them)
    0, 1,
    // then weights, channels first
    5, 6,
    // go down the columns first
    15, 16,
    10, 11,
    20, 21,
    // followed by 10 zero values to make up the difference with primary_tile
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // bias first (cr == 2 of them)
    2, 3,
    // then weights, channels first
    7, 8, 17, 18, 12, 13, 22, 23,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // bias
    4, _,
    // weights
    9, _, 19, _, 14, _, 24, _,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_DWCONV_GHW_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f, 1.0f,
    // then weights, channels first
    2.0f, 5.0f,
    3.0f, 6.0f,
    4.0f, 7.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_DWCONV_GHW_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4]
  std::vector<float> k(c * h * w);  // k = [
                                      //   5, 6, 7,
                                      //   8, 9, 10,
                                      //   11, 12, 13,
                                      //   14, 15, 16,
                                      //   17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    5.0f, 8.0f, 6.0f, 9.0f, 7.0f, 10.0f,
    // bias again
    2.0f, 3.0f,
    // then weights, channels first
    11.0f, 14.0f, 12.0f, 15.0f, 13.0f, 16.0f,
    // bias again
    4.0f, _,
    // then weights, channels first
    17.0f, _, 18.0f, _, 19.0f, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_DWCONV_GHW_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    2.0f, 6.0f,
    // go down the columns first
    4.0f, 8.0f, 3.0f, 7.0f, 5.0f, 9.0f,
    // followed by 10 zero values to make up the difference with primary_tile
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_DWCONV_GHW_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4]
  std::vector<float> k(c * h * w);  // k = [
                                      //   5, 6,
                                      //   7, 8,
                                      //   9, 10,
                                      //   11, 12,
                                      //   13, 14,
                                      //   15, 16,
                                      //   17, 18,
                                      //   19, 20,
                                      //   21, 22,
                                      //   23, 24]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    5.0f, 9.0f,
    // go down the columns first
    7.0f, 11.0f,
    6.0f, 10.0f,
    8.0f, 12.0f,
    // followed by 10 zero values to make up the difference with primary_tile
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    // bias first (cr == 2 of them)
    2.0f, 3.0f,
    // then weights, channels first
    13.0f, 17.0f, 15.0f, 19.0f, 14.0f, 18.0f, 16.0f, 20.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    // bias
    4.0f, _,
    // weights
    21.0f, _, 23.0f, _, 22.0f, _, 24.0f, _,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_KAI_F32_DWCONV_GHW_W, non_power_of_two_channel_tile) {
  constexpr size_t primary_tile = 9;
  constexpr size_t h = 3;
  constexpr size_t w = 3;
  constexpr size_t channel_tile = 12;
  constexpr size_t guard_elements = 16;
  constexpr float guard_value = -1.0f;

  for (const size_t channels : std::array<size_t, 6>{11, 12, 13, 23, 24, 25}) {
    std::vector<float> bias(channels);
    std::iota(bias.begin(), bias.end(), 0.0f);
    std::vector<float> kernel(channels * h * w);
    std::iota(kernel.begin(), kernel.end(), 100.0f);
    const size_t packed_elements =
        (primary_tile + 1) * round_up(channels, channel_tile);
    std::vector<float> packed_weights(
        packed_elements + guard_elements, guard_value);

    xnn_pack_kai_f32_dwconv_ghw_w(
        primary_tile, h, w, channels, channel_tile, kernel.data(), bias.data(),
        /*scale=*/nullptr, packed_weights.data(), /*per_tile_extra_bytes=*/0,
        /*params=*/nullptr);

    for (size_t channel_block = 0; channel_block < channels;
         channel_block += channel_tile) {
      const size_t block_offset =
          (primary_tile + 1) * channel_block;
      for (size_t channel_offset = 0; channel_offset < channel_tile;
           channel_offset++) {
        const size_t channel = channel_block + channel_offset;
        const bool valid_channel = channel < channels;
        EXPECT_EQ(packed_weights[block_offset + channel_offset],
                  valid_channel ? bias[channel] : 0.0f)
            << "channels = " << channels << ", channel = " << channel;
        for (size_t kernel_index = 0; kernel_index < h * w;
             kernel_index++) {
          EXPECT_EQ(
              packed_weights[block_offset + channel_tile * (kernel_index + 1) +
                             channel_offset],
              valid_channel ? kernel[channel * h * w + kernel_index] : 0.0f)
              << "channels = " << channels << ", channel = " << channel
              << ", kernel index = " << kernel_index;
        }
      }
    }
    for (size_t i = packed_elements; i < packed_weights.size(); i++) {
      EXPECT_EQ(packed_weights[i], guard_value)
          << "channels = " << channels << ", guard index = " << i;
    }
  }
}

TEST(PACK_F32_DWCONV_HWG_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f, 1.0f,
    // then weights, channels first
    2.0f, 3.0f,
    4.0f, 5.0f,
    6.0f, 7.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_DWCONV_HWG_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4]
  std::vector<float> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    5.0f, 6.0f, 10.0f, 11.0f, 15.0f, 16.0f,
    // bias again
    2.0f, 3.0f,
    // then weights, channels first
    7.0f, 8.0f, 12.0f, 13.0f, 17.0f, 18.0f,
    // bias again
    4.0f, _,
    // then weights, channels first
    9.0f, _, 14.0f, _, 19.0f, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_DWCONV_HWG_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    2.0f, 3.0f,
    // go down the columns first
    6.0f, 7.0f, 4.0f, 5.0f, 8.0f, 9.0f,
    // followed by 10 zero values to make up the difference with primary_tile
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_DWCONV_HWG_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4]
  std::vector<float> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19,
                                      //   20, 21, 22, 23, 24]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    5.0f, 6.0f,
    // go down the columns first
    15.0f, 16.0f,
    10.0f, 11.0f,
    20.0f, 21.0f,
    // followed by 10 zero values to make up the difference with primary_tile
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    // bias first (cr == 2 of them)
    2.0f, 3.0f,
    // then weights, channels first
    7.0f, 8.0f, 17.0f, 18.0f, 12.0f, 13.0f, 22.0f, 23.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    // bias
    4.0f, _,
    // weights
    9.0f, _, 19.0f, _, 14.0f, _, 24.0f, _,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_GHW_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_to_f16_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f, 1.0f,
    // then weights, channels first
    2.0f, 5.0f,
    3.0f, 6.0f,
    4.0f, 7.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_GHW_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4]
  std::vector<float> k(c * h * w);  // k = [
                                      //   5, 6, 7,
                                      //   8, 9, 10,
                                      //   11, 12, 13,
                                      //   14, 15, 16,
                                      //   17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_to_f16_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    5.0f, 8.0f, 6.0f, 9.0f, 7.0f, 10.0f,
    // bias again
    2.0f, 3.0f,
    // then weights, channels first
    11.0f, 14.0f, 12.0f, 15.0f, 13.0f, 16.0f,
    // bias again
    4.0f, _,
    // then weights, channels first
    17.0f, _, 18.0f, _, 19.0f, _,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_GHW_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_to_f16_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    2.0f, 6.0f,
    // go down the columns first
    4.0f, 8.0f, 3.0f, 7.0f, 5.0f, 9.0f,
    // followed by 10 zero values to make up the difference with primary_tile
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_GHW_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4]
  std::vector<float> k(c * h * w);  // k = [
                                      //   5, 6,
                                      //   7, 8,
                                      //   9, 10,
                                      //   11, 12,
                                      //   13, 14,
                                      //   15, 16,
                                      //   17, 18,
                                      //   19, 20,
                                      //   21, 22,
                                      //   23, 24]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_to_f16_dwconv_ghw_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    5.0f, 9.0f,
    // go down the columns first
    7.0f, 11.0f,
    6.0f, 10.0f,
    8.0f, 12.0f,
    // followed by 10 zero values to make up the difference with primary_tile
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    // bias first (cr == 2 of them)
    2.0f, 3.0f,
    // then weights, channels first
    13.0f, 17.0f, 15.0f, 19.0f, 14.0f, 18.0f, 16.0f, 20.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    // bias
    4.0f, _,
    // weights
    21.0f, _, 23.0f, _, 22.0f, _, 24.0f, _,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_HWG_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(c * h * w);  // k = [2, 3, 4, 5, 6, 7]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_to_f16_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f, 1.0f,
    // then weights, channels first
    2.0f, 3.0f,
    4.0f, 5.0f,
    6.0f, 7.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_HWG_W, primary_tile_eq_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4]
  std::vector<float> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_to_f16_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // cr blocks
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    5.0f, 6.0f, 10.0f, 11.0f, 15.0f, 16.0f,
    // bias again
    2.0f, 3.0f,
    // then weights, channels first
    7.0f, 8.0f, 12.0f, 13.0f, 17.0f, 18.0f,
    // bias again
    4.0f, _,
    // then weights, channels first
    9.0f, _, 14.0f, _, 19.0f, _,
  };
  EXPECT_THAT(packed_weights, testing::ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_HWG_W, primary_tile_gt_kernel_size) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 2;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1]
  std::vector<float> k(c * h * w);  // k = [
                                      //   2, 3,
                                      //   4, 5,
                                      //   6, 7,
                                      //   8, 9]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_to_f16_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    2.0f, 3.0f,
    // go down the columns first
    6.0f, 7.0f, 4.0f, 5.0f, 8.0f, 9.0f,
    // followed by 10 zero values to make up the difference with primary_tile
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  EXPECT_THAT(packed_weights, testing::ElementsAreArray(expected));

}

TEST(PACK_F32_TO_F16_DWCONV_HWG_W, primary_tile_gt_kernel_size_channels_gt_cr) {
  const size_t primary_tile = 9;
  const size_t h = 2;
  const size_t w = 2;
  const size_t c = 5;
  const size_t cr = 2;

  std::vector<float> b(c);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2, 3, 4]
  std::vector<float> k(c * h * w);  // k = [
                                      //   5, 6, 7, 8, 9,
                                      //   10, 11, 12, 13, 14,
                                      //   15, 16, 17, 18, 19,
                                      //   20, 21, 22, 23, 24]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(((primary_tile + 1) * round_up_po2(c, cr)));

  xnn_pack_f32_to_f16_dwconv_hwg_w(
      primary_tile,
      h,
      w,
      c,
      cr,
      k.data(),
      b.data(),
      /*scale=*/nullptr,
      packed_weights.data(),
      0,
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first (cr == 2 of them)
    0.0f, 1.0f,
    // then weights, channels first
    5.0f, 6.0f,
    // go down the columns first
    15.0f, 16.0f,
    10.0f, 11.0f,
    20.0f, 21.0f,
    // followed by 10 zero values to make up the difference with primary_tile
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    // bias first (cr == 2 of them)
    2.0f, 3.0f,
    // then weights, channels first
    7.0f, 8.0f, 17.0f, 18.0f, 12.0f, 13.0f, 22.0f, 23.0f,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
    // bias
    4.0f, _,
    // weights
    9.0f, _, 19.0f, _, 14.0f, _, 24.0f, _,
    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
  };
  EXPECT_THAT(packed_weights, testing::ElementsAreArray(expected));

}

TEST(PACK_F32_TO_F16_CHW_DWCONV_HWG_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<float> b(1);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0]
  std::vector<float> k(h * w);  // k = [1, 2, 3]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(primary_tile + 1);

  xnn_pack_f32_to_f16_chw_dwconv_hwg_w(
      primary_tile,  // kernel size
      1, // groups
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f,
    // then weights
    1.0f,
    2.0f,
    3.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));

}


TEST(PACK_F32_TO_F16_CHW_DWCONV_HWG_W, groups_gt_1) {
  const size_t primary_tile = 3;
  const size_t g = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<float> b(g);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0, 1, 2]
  std::vector<float> k(g * h * w);  // k = [3, 4, 5, 6, 7, 8, 9, 10, 11 ]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(g + g * h * w);

  xnn_pack_f32_to_f16_chw_dwconv_hwg_w(
      primary_tile,  // kernel size
      g, // groups
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f,
    // then weights
    3.0f,
    6.0f,
    9.0f,

    // 2nd group, bias first
    1.0f,
    // then weights
    4.0f,
    7.0f,
    10.0f,

    // 3rd group, bias first
    2.0f,
    // then weights
    5.0f,
    8.0f,
    11.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));

}

TEST(PACK_F16_CHW_DWCONV_HWG_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<uint16_t> b(1);
  std::iota(b.begin(), b.end(), 0);  // b = [0]
  std::vector<uint16_t> k(h * w);  // k = [1, 2, 3]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(primary_tile + 1);

  xnn_pack_f16_chw_dwconv_hwg_w(
      primary_tile,  // kernel size
      1, // groups
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first
    0,
    // then weights
    1,
    2,
    3,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_CHW_DWCONV_HWG_W, groups_gt_1) {
  const size_t primary_tile = 3;
  const size_t g = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<uint16_t> b(g);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2]
  std::vector<uint16_t> k(g * h * w);  // k = [3, 4, 5, 6, 7, 8, 9, 10, 11 ]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(g + g * h * w);

  xnn_pack_f16_chw_dwconv_hwg_w(
      primary_tile,  // kernel size
      g, // groups
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first
    0,
    // then weights
    3,
    6,
    9,

    // 2nd group, bias first
    1,
    // then weights
    4,
    7,
    10,

    // 3rd group, bias first
    2,
    // then weights
    5,
    8,
    11,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}


TEST(PACK_F16_CHW_DWCONV_GHW_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<uint16_t> b(1);
  std::iota(b.begin(), b.end(), 0);  // b = [0]
  std::vector<uint16_t> k(h * w);  // k = [1, 2, 3]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(primary_tile + 1);

  xnn_pack_f16_chw_dwconv_ghw_w(
      primary_tile,  // kernel size
      1, // groups
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first
    0,
    // then weights
    1,
    2,
    3,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_CHW_DWCONV_GHW_W, groups_gt_1) {
  const size_t primary_tile = 3;
  const size_t g = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<uint16_t> b(g);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2]
  std::vector<uint16_t> k(g * h * w);  // k = [3, 4, 5, 6, 7, 8, 9, 10, 11 ]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(g + g * h * w);

  xnn_pack_f16_chw_dwconv_ghw_w(
      primary_tile,  // kernel size
      g, // groups
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first
    0,
    // then weights
    3,
    4,
    5,

    // 2nd group, bias first
    1,
    // then weights
    6,
    7,
    8,

    // 3rd group, bias first
    2,
    // then weights
    9,
    10,
    11,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}


TEST(PACK_F32_DWCONV_OKI_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<float> b(3);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0]
  std::vector<float> k(h * w);  // k = [3, 4, 5]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<float> packed_weights(primary_tile * 2);

  xnn_pack_f32_dconv_oki_w(
      h, // nc
      1, // kc
      w, // nr
      1, // kh
      1, // kw
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f,
    // then weight
    3.0f,
    // bias first
    1.0f,
    // then weight
    4.0f,
    // bias first
    2.0f,
    // then weight
    5.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_OKI_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<float> b(3);
  std::iota(b.begin(), b.end(), 0.0f);  // b = [0]
  std::vector<float> k(h * w);  // k = [3, 4, 5]
  std::iota(k.begin(), k.end(), static_cast<float>(b.size()));
  xnnpack::Buffer<xnn_float16> packed_weights(primary_tile * 2);

  xnn_pack_f32_to_f16_dconv_oki_w(
      h, // nc
      1, // kc
      w, // nr
      1, // kh
      1, // kw
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f,
    // then weight
    3.0f,
    // bias first
    1.0f,
    // then weight
    4.0f,
    // bias first
    2.0f,
    // then weight
    5.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F32_TO_F16_DWCONV_OKI_W, null_bias) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<float> k(h * w);  // k = [3, 4, 5]
  std::iota(k.begin(), k.end(), 3.0f);
  xnnpack::Buffer<xnn_float16> packed_weights(primary_tile * 2);

  xnn_pack_f32_to_f16_dconv_oki_w(
      h, // nc
      1, // kc
      w, // nr
      1, // kh
      1, // kw
      k.data(),
      nullptr, // bias,
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<float>> expected = {
    // bias first
    0.0f,
    // then weight
    3.0f,
    // bias first
    0.0f,
    // then weight
    4.0f,
    // bias first
    0.0f,
    // then weight
    5.0f,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_F16_DWCONV_OKI_W, primary_tile_eq_kernel_size) {
  const size_t primary_tile = 3;
  const size_t h = 3;
  const size_t w = 1;

  std::vector<uint16_t> b(3);
  std::iota(b.begin(), b.end(), 0);  // b = [0, 1, 2]
  std::vector<uint16_t> k(h * w);  // k = [3, 4, 5]
  std::iota(k.begin(), k.end(), static_cast<uint16_t>(b.size()));
  xnnpack::Buffer<uint16_t> packed_weights(primary_tile * 2);

  xnn_pack_f16_dconv_oki_w(
      h, // nc
      1, // kc
      w, // nr
      1, // kh
      1, // kw
      k.data(),
      b.data(),
      packed_weights.data(),
      nullptr);

  const std::vector<Matcher<uint16_t>> expected = {
    // bias first
    0,
    // then weight
    3,
    // bias first
    1,
    // then weight
    4,
    // bias first
    2,
    // then weight
    5,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

// ----------------------------------------------------------------------------
// Strided (n_stride > kc) tests for GOI layout packing
// ----------------------------------------------------------------------------

TEST(PACK_F32_GEMM_GOI_W, n_stride) {
  const size_t g = 1;
  const size_t nc = 2;
  const size_t kc = 4;
  const size_t nr = 2;
  const size_t kr = 2;
  const size_t sr = 1;
  const size_t n_stride = 6;  // 4 elements + 2 padding elements per row

  std::vector<float> b = {10.0f, 20.0f};
  std::vector<float> k = {
    1.0f, 2.0f, 3.0f, 4.0f, -99.0f, -99.0f,  // Row 0 + padding
    5.0f, 6.0f, 7.0f, 8.0f, -99.0f, -99.0f,  // Row 1 + padding
  };
  xnnpack::Buffer<float> packed_w(nc + nc * kc);

  xnn_pack_f32_gemm_goi_w(g, nc, kc, nr, kr, sr, /*n_stride=*/n_stride,
                          k.data(), b.data(), /*scale=*/nullptr,
                          packed_w.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<float> expected = {
    // 2 biases
    10.0f, 20.0f,
    // Block 0 (k=0..1): w0[0..1], w1[0..1]
    1.0f, 2.0f, 5.0f, 6.0f,
    // Block 1 (k=2..3): w0[2..3], w1[2..3]
    3.0f, 4.0f, 7.0f, 8.0f,
  };
  EXPECT_THAT(packed_w, ElementsAreArray(expected));
}

TEST(PACK_F16_GEMM_GOI_W, n_stride) {
  const size_t g = 1;
  const size_t nc = 2;
  const size_t kc = 4;
  const size_t nr = 2;
  const size_t kr = 2;
  const size_t sr = 1;
  const size_t n_stride = 6;  // 4 elements + 2 padding elements per row

  std::vector<uint16_t> b = {10, 20};
  std::vector<uint16_t> k = {
    1, 2, 3, 4, 0xDEAD, 0xDEAD,  // Row 0 + padding
    5, 6, 7, 8, 0xDEAD, 0xDEAD,  // Row 1 + padding
  };
  xnnpack::Buffer<uint16_t> packed_w(nc + nc * kc);

  xnn_pack_f16_gemm_goi_w(g, nc, kc, nr, kr, sr, /*n_stride=*/n_stride,
                          k.data(), b.data(), /*scale=*/nullptr,
                          packed_w.data(), /*extra_bytes=*/0, /*params=*/nullptr);

  const std::vector<uint16_t> expected = {
    // 2 biases
    10, 20,
    // Block 0 (k=0..1)
    1, 2, 5, 6,
    // Block 1 (k=2..3)
    3, 4, 7, 8,
  };
  EXPECT_THAT(packed_w, ElementsAreArray(expected));
}

TEST(PACK_QS8_GEMM_GOI_W, n_stride) {
  const size_t g = 1;
  const size_t nc = 2;
  const size_t kc = 4;
  const size_t nr = 2;
  const size_t kr = 2;
  const size_t sr = 1;
  const size_t n_stride = 6;  // 4 elements + 2 padding elements per row

  std::vector<int32_t> b = {10, 20};
  std::vector<int8_t> k = {
    1, 2, 3, 4, 127, 127,  // Row 0 + padding
    5, 6, 7, 8, 127, 127,  // Row 1 + padding
  };
  xnnpack::Buffer<int8_t> packed_w(nc * sizeof(int32_t) + nc * kc);
  const struct xnn_qs8_packing_params params = {0};

  xnn_pack_qs8_gemm_goi_w(g, nc, kc, nr, kr, sr, /*n_stride=*/n_stride,
                          k.data(), b.data(), /*scale=*/nullptr,
                          packed_w.data(), /*extra_bytes=*/0, &params);

  int32_t* packed_b = (int32_t*)packed_w.data();
  EXPECT_EQ(packed_b[0], 10);
  EXPECT_EQ(packed_b[1], 20);

  const int8_t* packed_k = packed_w.data() + nc * sizeof(int32_t);
  const std::vector<int8_t> expected_weights = {
    1, 2, 5, 6,
    3, 4, 7, 8,
  };
  for (size_t i = 0; i < expected_weights.size(); i++) {
    EXPECT_EQ(packed_k[i], expected_weights[i]);
  }
}

TEST(PACK_QD8_F32_QC4W_GEMM_GOI_W, n_stride) {
  const size_t g = 1;
  const size_t nc = 2;
  const size_t kc = 8;
  const size_t nr = 2;
  const size_t kr = 4;
  const size_t sr = 1;
  const size_t n_stride = 12;  // 8 nibbles (4 bytes) + 4 padding nibbles (2 bytes) per row

  std::vector<int32_t> b = {0, 1};
  std::vector<uint8_t> k = {
    0x98, 0xBA, 0xDC, 0xFE, 0xFF, 0xFF,  // Row 0 + padding
    0x10, 0x32, 0x54, 0x76, 0xFF, 0xFF,  // Row 1 + padding
  };
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2));
  auto a = xnn_qs8_qc4w_packing_params{0, 0x8};

  xnn_pack_qs8_qc4w_gemm_goi_w(g, nc, kc, nr, kr, sr, /*n_stride=*/n_stride,
                               k.data(), b.data(), /*scale=*/nullptr,
                               packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<Matcher<uint8_t>> expected = {
    // 2 bias.
    0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00,
    0x40, 0x51, 0x62, 0x73,
    0xC8, 0xD9, 0xEA, 0xFB,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_F32_QC2W_GEMM_GOI_W, n_stride) {
  const size_t g = 1;
  const size_t nc = 1;
  const size_t kc = 16;
  const size_t nr = 1;
  const size_t kr = 4;
  const size_t sr = 1;
  const size_t n_stride = 32;  // 16 crumbs (4 bytes) + 16 padding crumbs (4 bytes)

  std::vector<int32_t> b = {0};
  float kernel_zero_point = 0;
  std::vector<uint8_t> k = {
    0x00, 0x55, 0xAA, 0xFF, 0xEE, 0xEE, 0xEE, 0xEE,  // Row 0 + padding
  };
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) *
      (sizeof(float) + round_up_po2(kc, kr * sr) / 4));
  auto a = xnn_qs8_qc2w_packing_params{1, kernel_zero_point};

  xnn_pack_qs8_qc2w_gemm_goi_w(/*groups=*/g, /*output_channels=*/nc,
                               /*input_channels=*/kc, nr, kr, sr, /*n_stride=*/n_stride,
                               k.data(), b.data(), /*scale=*/nullptr,
                               packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<uint8_t> expected = {
    // 1 bias.
    0x00, 0x00, 0x00, 0x00,
    // weights
    0xE4, 0xE4, 0xE4, 0xE4,
  };
  int* i2_ptr = (int*)expected.data();
  i2_ptr[0] = 8;
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

TEST(PACK_QS8_QC4W_GEMM_GOI_W_NON_PLANAR, n_stride) {
  const size_t g = 1;
  const size_t nc = 8;
  const size_t kc = 4;
  const size_t nr = 8;
  const size_t kr = 4;
  const size_t sr = 1;
  const size_t n_stride = 6;  // 4 nibbles (2 bytes) + 2 padding nibbles (1 byte) per row

  std::vector<int32_t> b = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<uint8_t> k = {
    0x10, 0x32, 0xFF,  // Row 0 + padding
    0x10, 0x32, 0xFF,  // Row 1 + padding
    0x10, 0x32, 0xFF,  // Row 2 + padding
    0x10, 0x32, 0xFF,  // Row 3 + padding
    0x54, 0x76, 0xFF,  // Row 4 + padding
    0x54, 0x76, 0xFF,  // Row 5 + padding
    0x54, 0x76, 0xFF,  // Row 6 + padding
    0x54, 0x76, 0xFF,  // Row 7 + padding
  };
  xnnpack::Buffer<uint8_t> packed_weights(
      g * round_up(nc, nr) * (sizeof(float) + round_up_po2(kc, kr * sr) / 2));
  auto a = xnn_qs8_qc4w_packing_params{0, 0x8};

  xnn_pack_qs8_qc4w_gemm_goi_w_non_planar_aarch64(
      g, nc, kc, nr, kr, sr, /*n_stride=*/n_stride,
      k.data(), b.data(), /*scale=*/nullptr,
      packed_weights.data(), /*extra_bytes=*/0, /*params=*/&a);

  const std::vector<Matcher<uint8_t>> expected = {
    // 8 bias (scaled by 16)
    0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00,
    0x20, 0x00, 0x00, 0x00,
    0x30, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00,
    0x50, 0x00, 0x00, 0x00,
    0x60, 0x00, 0x00, 0x00,
    0x70, 0x00, 0x00, 0x00,
    // Interleaved non-planar weights: low nibble from row 0-3, high nibble from row 4-7
    0xC8, 0xD9, 0xEA, 0xFB,
    0xC8, 0xD9, 0xEA, 0xFB,
    0xC8, 0xD9, 0xEA, 0xFB,
    0xC8, 0xD9, 0xEA, 0xFB,
  };
  EXPECT_THAT(packed_weights, ElementsAreArray(expected));
}

}  // namespace

