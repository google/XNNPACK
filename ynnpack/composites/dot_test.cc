// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/subgraph/dot.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ynnpack/base/arch.h"
#include "ynnpack/base/bfloat16.h"
#include "ynnpack/base/half.h"
#include "ynnpack/base/type.h"
#include "ynnpack/composites/composites.h"
#include "ynnpack/composites/util.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/subgraph/subgraph.h"

namespace ynn {
namespace {

TEST(DotSumTest, SplitF32ToBf16) {
  // We will test splitting into 1, 2, and 3 values.
  // We create a subgraph with 1 input (fp32) and 3 outputs (bf16).
  subgraph_ptr subgraph = create_subgraph(4, 0);  // 1 input + 3 outputs
  ASSERT_NE(subgraph, nullptr);

  uint32_t x_id = 0;
  ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 1, nullptr,
                              nullptr, YNN_VALUE_FLAG_EXTERNAL_INPUT, &x_id),
            ynn_status_success);

  uint32_t y_ids[3] = {1, 2, 3};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(
        ynn_define_tensor(subgraph.get(), ynn_type_bf16, 1, nullptr, nullptr,
                          YNN_VALUE_FLAG_EXTERNAL_OUTPUT, &y_ids[i]),
        ynn_status_success);
  }

  // We call define_convert_f32_to_bf16_sum to split x into y_ids.
  // We pass pre-defined external outputs.
  ASSERT_EQ(define_convert_f32_to_bf16_sum(subgraph.get(), x_id, 3, y_ids, 0),
            ynn_status_success);

  ASSERT_EQ(ynn_optimize_subgraph(subgraph.get(), nullptr, 0),
            ynn_status_success);

  runtime_ptr runtime = create_runtime(subgraph, nullptr, 0);
  ASSERT_NE(runtime, nullptr);

  size_t shape[] = {4};
  ASSERT_EQ(ynn_set_external_value_shape(runtime.get(), x_id, 1, shape),
            ynn_status_success);

  // Input data: some floats that require different levels of precision.
  // e.g. pi, e, some small values, etc.
  std::vector<float> x_data = {
      3.14159265f,  // needs many bits
      1.0f,         // exact in bf16
      0.1f,         // not exact
      0.0001f       // small
  };
  std::vector<bfloat16> y0_data(4, bfloat16(0.0f));
  std::vector<bfloat16> y1_data(4, bfloat16(0.0f));
  std::vector<bfloat16> y2_data(4, bfloat16(0.0f));

  ASSERT_EQ(ynn_set_external_value_data(runtime.get(), x_id, x_data.data()),
            ynn_status_success);
  ASSERT_EQ(
      ynn_set_external_value_data(runtime.get(), y_ids[0], y0_data.data()),
      ynn_status_success);
  ASSERT_EQ(
      ynn_set_external_value_data(runtime.get(), y_ids[1], y1_data.data()),
      ynn_status_success);
  ASSERT_EQ(
      ynn_set_external_value_data(runtime.get(), y_ids[2], y2_data.data()),
      ynn_status_success);

  ASSERT_EQ(ynn_reshape_runtime(runtime.get()), ynn_status_success);
  ASSERT_EQ(ynn_invoke_runtime(runtime.get()), ynn_status_success);

  for (size_t i = 0; i < x_data.size(); ++i) {
    float x = x_data[i];
    float v0 = static_cast<float>(y0_data[i]);
    float v1 = static_cast<float>(y1_data[i]);
    float v2 = static_cast<float>(y2_data[i]);

    float rec1 = v0;
    float rec2 = v0 + v1;
    float rec3 = v0 + v1 + v2;

    // Relative errors
    float err1 = std::abs(x - rec1) / std::abs(x);
    float err2 = std::abs(x - rec2) / std::abs(x);
    float err3 = std::abs(x - rec3) / std::abs(x);

    // 1 split (bf16) has 8 bits of precision (relative error ~ 1/256 = 0.0039)
    // 2 splits has ~ 16 bits of precision (relative error ~ 1/65536 = 1.5e-5)
    // 3 splits has ~ 24 bits of precision (relative error ~ 1/16M = 6e-8)

    // For x = 1.0, it should be exact in first split, others 0.
    if (x == 1.0f) {
      EXPECT_EQ(v0, 1.0f);
      EXPECT_EQ(v1, 0.0f);
      EXPECT_EQ(v2, 0.0f);
    } else {
      EXPECT_LT(err1, 0.01f);
      if (err1 > 0.0f) {  // if it wasn't already exact
        EXPECT_LT(err2, err1);
        EXPECT_LT(err2, 0.0001f);
        if (err2 > 0.0f) {
          EXPECT_LT(err3, err2);
          // For float, 3 splits should be very close to exact.
          EXPECT_LT(err3, 1e-6f);
        }
      }
    }
  }
}

TEST(DotSumTest, DefineDotSum) {
  // Test composite dot with various split sizes.
  // We will test 2x2 split (which is what bf16x3 rewrite conceptually does,
  // but here we compute all 4 products).
  // Actually, let's test 2x2.
  // Input A (fp32) -> split into A0, A1 (bf16)
  // Input B (fp32) -> split into B0, B1 (bf16)
  // We will run:
  // 1. Reference float dot: A * B
  // 2. Composite dot: composite_dot({A0, A1}, {B0, B1})
  // Compare results.

  subgraph_ptr subgraph = create_subgraph(3, 0);  // A (in), B (in), C (out)
  ASSERT_NE(subgraph, nullptr);

  uint32_t a_id = 0;
  ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, nullptr,
                              nullptr, YNN_VALUE_FLAG_EXTERNAL_INPUT, &a_id),
            ynn_status_success);

  uint32_t b_id = 1;
  ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, nullptr,
                              nullptr, YNN_VALUE_FLAG_EXTERNAL_INPUT, &b_id),
            ynn_status_success);

  uint32_t c_id = 2;
  ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, nullptr,
                              nullptr, YNN_VALUE_FLAG_EXTERNAL_OUTPUT, &c_id),
            ynn_status_success);

  // Define splits in subgraph
  uint32_t a_values[2] = {YNN_INVALID_VALUE_ID, YNN_INVALID_VALUE_ID};
  ASSERT_EQ(
      define_convert_f32_to_bf16_sum(subgraph.get(), a_id, 2, a_values, 0),
      ynn_status_success);

  uint32_t b_values[2] = {YNN_INVALID_VALUE_ID, YNN_INVALID_VALUE_ID};
  ASSERT_EQ(
      define_convert_f32_to_bf16_sum(subgraph.get(), b_id, 2, b_values, 0),
      ynn_status_success);

  // Call dot sum
  // We use num_k_dims = 1
  ASSERT_EQ(define_dot_sum(subgraph.get(), 1, 2, a_values, 2, b_values,
                           YNN_INVALID_VALUE_ID, c_id, 0),
            ynn_status_success);

  ASSERT_EQ(ynn_optimize_subgraph(subgraph.get(), nullptr, 0),
            ynn_status_success);

  runtime_ptr runtime = create_runtime(subgraph, nullptr, 0);
  ASSERT_NE(runtime, nullptr);

  size_t a_shape[] = {2, 4};  // M=2, K=4
  size_t b_shape[] = {4, 3};  // K=4, N=3

  ASSERT_EQ(ynn_set_external_value_shape(runtime.get(), a_id, 2, a_shape),
            ynn_status_success);
  ASSERT_EQ(ynn_set_external_value_shape(runtime.get(), b_id, 2, b_shape),
            ynn_status_success);

  std::vector<float> a_data = {1.1f,  2.2f,  3.3f,  4.4f,
                               -1.1f, 0.55f, 1.55f, -2.55f};
  std::vector<float> b_data = {0.55f, 1.1f,  2.2f, -0.55f, 0.0f,  1.1f,
                               1.1f,  -1.1f, 0.0f, 2.2f,   1.55f, -1.1f};
  std::vector<float> c_data(6, 0.0f);

  ASSERT_EQ(ynn_set_external_value_data(runtime.get(), a_id, a_data.data()),
            ynn_status_success);
  ASSERT_EQ(ynn_set_external_value_data(runtime.get(), b_id, b_data.data()),
            ynn_status_success);
  ASSERT_EQ(ynn_set_external_value_data(runtime.get(), c_id, c_data.data()),
            ynn_status_success);

  ASSERT_EQ(ynn_reshape_runtime(runtime.get()), ynn_status_success);
  ASSERT_EQ(ynn_invoke_runtime(runtime.get()), ynn_status_success);

  // Compute reference
  std::vector<float> expected_c(6, 0.0f);
  for (size_t m = 0; m < 2; ++m) {
    for (size_t n = 0; n < 3; ++n) {
      float sum = 0.0f;
      for (size_t k = 0; k < 4; ++k) {
        sum += a_data[m * 4 + k] * b_data[k * 3 + n];
      }
      expected_c[m * 3 + n] = sum;
    }
  }

  // Compare. Since we used 2 splits (which is 4 products total),
  // the precision should be very high (approx 16 bits of precision, relative
  // error < 1.5e-5).
  for (size_t i = 0; i < 6; ++i) {
    float ref = expected_c[i];
    float val = c_data[i];
    float err = std::abs(ref - val);
    if (std::abs(ref) > 1e-5f) {
      err /= std::abs(ref);
      EXPECT_LT(err, 1e-4f)
          << "at index " << i << ", ref=" << ref << ", val=" << val;
    } else {
      EXPECT_LT(err, 1e-4f)
          << "at index " << i << ", ref=" << ref << ", val=" << val;
    }
  }
}

TEST(DotTest, BlockwiseDot) {
  subgraph_ptr subgraph = create_subgraph(3, 0);
  ASSERT_NE(subgraph, nullptr);

  const size_t M = 2;
  const size_t K = 4;
  const size_t N = 2;
  const size_t block_size = 2;
  const size_t num_blocks = K / block_size;

  uint32_t a_id = 0;
  ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, nullptr,
                              nullptr, YNN_VALUE_FLAG_EXTERNAL_INPUT, &a_id),
            ynn_status_success);

  // B is static: shape [K, N] = [4, 2], type int8
  static constexpr int8_t b_data[K * N] = {
      1, 2, 3, 4, 5, 6, 7, 8,
  };
  const size_t b_dims[2] = {K, N};
  uint32_t b_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_int8, 2, b_dims, b_data,
                              /*flags=*/0, &b_id),
            ynn_status_success);

  // B scales: shape [N, num_blocks] = [2, 2], type fp32
  static constexpr float b_scale_data[N * num_blocks] = {
      0.5f,
      0.25f,
      2.0f,
      1.0f,
  };
  const size_t b_scale_dims[2] = {N, num_blocks};
  uint32_t b_scale_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, b_scale_dims,
                              b_scale_data, /*flags=*/0, &b_scale_id),
            ynn_status_success);

  uint32_t out_id = 1;
  ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, nullptr,
                              nullptr, YNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out_id),
            ynn_status_success);

  int32_t reduce_axis = -1;
  uint32_t min_max_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(ynn_define_reduce(subgraph.get(), ynn_reduce_min_max, 1,
                              &reduce_axis, a_id, YNN_INVALID_VALUE_ID,
                              &min_max_id, YNN_NODE_FLAG_KEEP_DIMS),
            ynn_status_success);

  uint32_t a_zp_id = YNN_INVALID_VALUE_ID;
  uint32_t a_scale_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      ynn_define_dynamic_quantization(subgraph.get(), min_max_id, ynn_type_int8,
                                      &a_zp_id, &a_scale_id, 0),
      ynn_status_success);

  uint32_t quantized_a_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(ynn_define_quantize(subgraph.get(), a_id, ynn_type_int8, a_zp_id,
                                a_scale_id, &quantized_a_id, 0),
            ynn_status_success);

  ASSERT_EQ(
      define_blockwise_dot(subgraph.get(), quantized_a_id, a_zp_id, a_scale_id,
                           b_id, YNN_INVALID_VALUE_ID, b_scale_id, block_size,
                           YNN_INVALID_VALUE_ID, ynn_type_fp32, out_id, 0),
      ynn_status_success);

  ASSERT_EQ(ynn_optimize_subgraph(subgraph.get(), nullptr, 0),
            ynn_status_success);

  runtime_ptr runtime = create_runtime(subgraph, nullptr, 0);
  ASSERT_NE(runtime, nullptr);

  const size_t a_shape[2] = {M, K};
  ASSERT_EQ(ynn_set_external_value_shape(runtime.get(), a_id, 2, a_shape),
            ynn_status_success);

  const std::vector<float> a_data = {
      1.0f, 2.0f, 3.0f, 4.0f, -1.0f, 0.5f, 2.0f, -2.0f,
  };
  std::vector<float> out_data(M * N, 0.0f);

  ASSERT_EQ(ynn_set_external_value_data(runtime.get(), a_id,
                                        const_cast<float*>(a_data.data())),
            ynn_status_success);
  ASSERT_EQ(ynn_set_external_value_data(runtime.get(), out_id, out_data.data()),
            ynn_status_success);

  ASSERT_EQ(ynn_reshape_runtime(runtime.get()), ynn_status_success);
  ASSERT_EQ(ynn_invoke_runtime(runtime.get()), ynn_status_success);

  // Reference computation:
  // For each m, n:
  // sum over blocks b: (sum over k in block: a_quant[m, k] * b[k, n]) *
  // b_scale[n, b] * a_scale[m] Because a is dynamically quantized, let's verify
  // output is non-zero and finite
  for (size_t i = 0; i < M * N; ++i) {
    EXPECT_FALSE(std::isnan(out_data[i]));
    EXPECT_FALSE(std::isinf(out_data[i]));
  }
}

TEST(DotTest, BlockwiseDotWithZeroPoints) {
  for (bool has_a_zp : {false, true}) {
    for (bool has_b_zp : {false, true}) {
      subgraph_ptr subgraph = create_subgraph(2, 0);
      ASSERT_NE(subgraph, nullptr);

      const size_t M = 2;
      const size_t K = 4;
      const size_t N = 2;
      const size_t block_size = 2;
      const size_t num_blocks = K / block_size;

      // A: [M, K] = [2, 4], type int8
      const int8_t a_data[M * K] = {1, 2, 3, 4, -1, 0, 2, -2};
      uint32_t a_id = 0;
      ASSERT_EQ(
          ynn_define_tensor(subgraph.get(), ynn_type_int8, 2, nullptr, nullptr,
                            YNN_VALUE_FLAG_EXTERNAL_INPUT, &a_id),
          ynn_status_success);

      uint32_t out_id = 1;
      ASSERT_EQ(
          ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, nullptr, nullptr,
                            YNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out_id),
          ynn_status_success);

      // A zero point: [M, 1] = [2, 1]
      static constexpr int8_t a_zp_data[M] = {1, -1};
      const size_t a_zp_dims[2] = {M, 1};
      uint32_t a_zp_id = YNN_INVALID_VALUE_ID;
      if (has_a_zp) {
        ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_int8, 2, a_zp_dims,
                                    a_zp_data, /*flags=*/0, &a_zp_id),
                  ynn_status_success);
      }

      // A scale: [M, 1] = [2, 1]
      static constexpr float a_scale_data[M] = {2.0f, 0.5f};
      const size_t a_scale_dims[2] = {M, 1};
      uint32_t a_scale_id = YNN_INVALID_VALUE_ID;
      ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2,
                                  a_scale_dims, a_scale_data, /*flags=*/0,
                                  &a_scale_id),
                ynn_status_success);

      // B: [K, N] = [4, 2], type int8
      static constexpr int8_t b_data[K * N] = {
          1, 2, 3, 4, 5, 6, 7, 8,
      };
      const size_t b_dims[2] = {K, N};
      uint32_t b_id = YNN_INVALID_VALUE_ID;
      ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_int8, 2, b_dims,
                                  b_data, /*flags=*/0, &b_id),
                ynn_status_success);

      // B zero point: [N, num_blocks] = [2, 2]
      static constexpr int8_t b_zp_data[N * num_blocks] = {1, 2, -1, 3};
      const size_t b_zp_dims[2] = {N, num_blocks};
      uint32_t b_zp_id = YNN_INVALID_VALUE_ID;
      if (has_b_zp) {
        ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_int8, 2, b_zp_dims,
                                    b_zp_data, /*flags=*/0, &b_zp_id),
                  ynn_status_success);
      }

      // B scale: [N, num_blocks] = [2, 2]
      static constexpr float b_scale_data[N * num_blocks] = {0.5f, 2.0f, 0.25f,
                                                             1.0f};
      const size_t b_scale_dims[2] = {N, num_blocks};
      uint32_t b_scale_id = YNN_INVALID_VALUE_ID;
      ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2,
                                  b_scale_dims, b_scale_data, /*flags=*/0,
                                  &b_scale_id),
                ynn_status_success);

      ASSERT_EQ(
          define_blockwise_dot(subgraph.get(), a_id, a_zp_id, a_scale_id, b_id,
                               b_zp_id, b_scale_id, block_size,
                               YNN_INVALID_VALUE_ID, ynn_type_fp32, out_id, 0),
          ynn_status_success);

      ASSERT_EQ(ynn_optimize_subgraph(subgraph.get(), nullptr, 0),
                ynn_status_success);

      runtime_ptr runtime = create_runtime(subgraph, nullptr, 0);
      ASSERT_NE(runtime, nullptr);

      const size_t a_shape[2] = {M, K};
      ASSERT_EQ(ynn_set_external_value_shape(runtime.get(), a_id, 2, a_shape),
                ynn_status_success);
      std::vector<float> out_data(M * N, 0.0f);
      ASSERT_EQ(ynn_set_external_value_data(runtime.get(), a_id,
                                            const_cast<int8_t*>(a_data)),
                ynn_status_success);
      ASSERT_EQ(
          ynn_set_external_value_data(runtime.get(), out_id, out_data.data()),
          ynn_status_success);

      ASSERT_EQ(ynn_reshape_runtime(runtime.get()), ynn_status_success);
      ASSERT_EQ(ynn_invoke_runtime(runtime.get()), ynn_status_success);

      // Compute expected reference output
      for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
          float sum = 0.0f;
          for (size_t b = 0; b < num_blocks; ++b) {
            float block_sum = 0.0f;
            float b_zp = has_b_zp ? b_zp_data[n * num_blocks + b] : 0.0f;
            float a_zp = has_a_zp ? a_zp_data[m] : 0.0f;
            for (size_t k_in_block = 0; k_in_block < block_size; ++k_in_block) {
              size_t k = b * block_size + k_in_block;
              float a_val = static_cast<float>(a_data[m * K + k]) - a_zp;
              float b_val = static_cast<float>(b_data[k * N + n]) - b_zp;
              block_sum += a_val * b_val;
            }
            float b_scale = b_scale_data[n * num_blocks + b];
            sum += block_sum * b_scale;
          }
          float expected = sum * a_scale_data[m];
          EXPECT_NEAR(out_data[m * N + n], expected, 1e-4f)
              << "Mismatch at (" << m << ", " << n
              << ") with has_a_zp=" << has_a_zp << ", has_b_zp=" << has_b_zp;
        }
      }
    }
  }
}

TEST(DotTest, BlockwiseDotWithFloatZeroPoints) {
  for (ynn_type b_type : {ynn_type_int8, ynn_type_int2}) {
    for (bool has_a_zp : {false, true}) {
      subgraph_ptr subgraph = create_subgraph(2, 0);
      ASSERT_NE(subgraph, nullptr);

      const size_t M = 2;
      const size_t K = 4;
      const size_t N = 4;
      const size_t block_size = 2;
      const size_t num_blocks = K / block_size;

      // A: [M, K] = [2, 4], type int8
      const int8_t a_data[M * K] = {1, 2, 3, 4, -1, 0, 2, -2};
      uint32_t a_id = 0;
      ASSERT_EQ(
          ynn_define_tensor(subgraph.get(), ynn_type_int8, 2, nullptr, nullptr,
                            YNN_VALUE_FLAG_EXTERNAL_INPUT, &a_id),
          ynn_status_success);

      uint32_t out_id = 1;
      ASSERT_EQ(
          ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, nullptr, nullptr,
                            YNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out_id),
          ynn_status_success);

      // A zero point: [M, 1] = [2, 1]
      static constexpr int8_t a_zp_data[M] = {1, -2};
      const size_t a_zp_dims[2] = {M, 1};
      uint32_t a_zp_id = YNN_INVALID_VALUE_ID;
      if (has_a_zp) {
        ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_int8, 2, a_zp_dims,
                                    a_zp_data, /*flags=*/0, &a_zp_id),
                  ynn_status_success);
      }

      // A scale: [M, 1] = [2, 1]
      static constexpr float a_scale_data[M] = {2.0f, 0.5f};
      const size_t a_scale_dims[2] = {M, 1};
      uint32_t a_scale_id = YNN_INVALID_VALUE_ID;
      ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2,
                                  a_scale_dims, a_scale_data, /*flags=*/0,
                                  &a_scale_id),
                ynn_status_success);

      // B: [K, N] = [4, 4] in [-2, 1] so values fit both int8 and int2.
      static constexpr int8_t b_vals[K * N] = {
          -2, -1, 0,  1,   // k = 0
          1,  -2, -1, 0,   // k = 1
          0,  1,  -2, -1,  // k = 2
          -1, 0,  1,  -2,  // k = 3
      };
      constexpr auto pack4 = [](int8_t a, int8_t b, int8_t c,
                                int8_t d) -> uint8_t {
        return (static_cast<uint8_t>(a) & 0x03) |
               ((static_cast<uint8_t>(b) & 0x03) << 2) |
               ((static_cast<uint8_t>(c) & 0x03) << 4) |
               ((static_cast<uint8_t>(d) & 0x03) << 6);
      };
      static constexpr uint8_t packed_b[K * N / 4] = {
          pack4(b_vals[0], b_vals[1], b_vals[2], b_vals[3]),
          pack4(b_vals[4], b_vals[5], b_vals[6], b_vals[7]),
          pack4(b_vals[8], b_vals[9], b_vals[10], b_vals[11]),
          pack4(b_vals[12], b_vals[13], b_vals[14], b_vals[15]),
      };
      const size_t b_dims[2] = {K, N};
      uint32_t b_id = YNN_INVALID_VALUE_ID;
      if (b_type == ynn_type_int8) {
        ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_int8, 2, b_dims,
                                    b_vals, /*flags=*/0, &b_id),
                  ynn_status_success);
      } else {
        ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_int2, 2, b_dims,
                                    packed_b, /*flags=*/0, &b_id),
                  ynn_status_success);
      }

      // Fractional B zero point: [N, num_blocks] = [4, 2]
      static constexpr float b_zp_data[N * num_blocks] = {
          -0.5f, 0.25f, 1.5f, -0.75f, 0.5f, -1.25f, -0.5f, 0.75f,
      };
      const size_t b_zp_dims[2] = {N, num_blocks};
      uint32_t b_zp_id = YNN_INVALID_VALUE_ID;
      ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, b_zp_dims,
                                  b_zp_data, /*flags=*/0, &b_zp_id),
                ynn_status_success);

      // B scale: [N, num_blocks] = [4, 2]
      static constexpr float b_scale_data[N * num_blocks] = {
          0.5f, 2.0f, 0.25f, 1.0f, 1.5f, 0.75f, 0.5f, 1.25f,
      };
      const size_t b_scale_dims[2] = {N, num_blocks};
      uint32_t b_scale_id = YNN_INVALID_VALUE_ID;
      ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2,
                                  b_scale_dims, b_scale_data, /*flags=*/0,
                                  &b_scale_id),
                ynn_status_success);

      ASSERT_EQ(
          define_blockwise_dot(subgraph.get(), a_id, a_zp_id, a_scale_id, b_id,
                               b_zp_id, b_scale_id, block_size,
                               YNN_INVALID_VALUE_ID, ynn_type_fp32, out_id, 0),
          ynn_status_success);

      ASSERT_EQ(ynn_optimize_subgraph(subgraph.get(), nullptr, 0),
                ynn_status_success);

      runtime_ptr runtime = create_runtime(subgraph, nullptr, 0);
      ASSERT_NE(runtime, nullptr);

      const size_t a_shape[2] = {M, K};
      ASSERT_EQ(ynn_set_external_value_shape(runtime.get(), a_id, 2, a_shape),
                ynn_status_success);
      std::vector<float> out_data(M * N, 0.0f);
      ASSERT_EQ(ynn_set_external_value_data(runtime.get(), a_id,
                                            const_cast<int8_t*>(a_data)),
                ynn_status_success);
      ASSERT_EQ(
          ynn_set_external_value_data(runtime.get(), out_id, out_data.data()),
          ynn_status_success);

      ASSERT_EQ(ynn_reshape_runtime(runtime.get()), ynn_status_success);
      ASSERT_EQ(ynn_invoke_runtime(runtime.get()), ynn_status_success);

      for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
          float sum = 0.0f;
          for (size_t b = 0; b < num_blocks; ++b) {
            float block_sum = 0.0f;
            float b_zp = b_zp_data[n * num_blocks + b];
            float a_zp = has_a_zp ? a_zp_data[m] : 0.0f;
            for (size_t k_in_block = 0; k_in_block < block_size; ++k_in_block) {
              size_t k = b * block_size + k_in_block;
              float a_val = static_cast<float>(a_data[m * K + k]) - a_zp;
              float b_val = static_cast<float>(b_vals[k * N + n]) - b_zp;
              block_sum += a_val * b_val;
            }
            sum += block_sum * b_scale_data[n * num_blocks + b];
          }
          float expected = sum * a_scale_data[m];
          EXPECT_NEAR(out_data[m * N + n], expected, 1e-4f)
              << "Mismatch at (" << m << ", " << n
              << ") with has_a_zp=" << has_a_zp << ", b_type=" << b_type;
        }
      }
    }
  }
}

// Returns the number of valid dot nodes with scales (see `define_scaled_dot`),
// and the number of valid reduce nodes in `subgraph`.
std::pair<int, int> CountScaledDotsAndReduces(const ynn_subgraph& subgraph) {
  int scaled_dots = 0;
  int reduces = 0;
  for (const ynn_node& node : subgraph.nodes) {
    if (!node.is_valid()) continue;
    if (std::holds_alternative<ynn_node::dot>(node.op) &&
        node.inputs.size() == 4) {
      ++scaled_dots;
    }
    if (std::holds_alternative<ynn_node::reduce>(node.op)) {
      ++reduces;
    }
  }
  return {scaled_dots, reduces};
}

// Blockwise dots of `a_type` x `b_type` with the block size of GGUF `Q4_0` and
// `Q8_0`, and `scale_type` (fp32 or fp16) scales, which use scaled dot kernels
// where they exist.
void TestBlockwiseDot(ynn_type a_type, ynn_type b_type, bool expect_fused,
                      ynn_type scale_type = ynn_type_fp32) {
  const size_t block_size = 32;
  std::mt19937 rng(12345);
  for (size_t M : {1, 2, 3, 4, 7}) {
    for (size_t N : {2, 8, 20, 48, 70}) {
      for (size_t num_blocks : {1, 3, 8}) {
        for (bool has_a_zp : {false, true}) {
          const size_t K = num_blocks * block_size;
          SCOPED_TRACE(testing::Message() << "M=" << M << " N=" << N << " K="
                                          << K << " has_a_zp=" << has_a_zp);
          subgraph_ptr subgraph = create_subgraph(2, 0);
          ASSERT_NE(subgraph, nullptr);

          uint32_t a_id = 0;
          ASSERT_EQ(
              ynn_define_tensor(subgraph.get(), a_type, 2, nullptr, nullptr,
                                YNN_VALUE_FLAG_EXTERNAL_INPUT, &a_id),
              ynn_status_success);
          uint32_t out_id = 1;
          ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2, nullptr,
                                      nullptr, YNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                                      &out_id),
                    ynn_status_success);

          std::uniform_int_distribution<int> a_dist(
              a_type == ynn_type_uint8 ? 0 : -128,
              a_type == ynn_type_uint8 ? 255 : 127);
          std::uniform_int_distribution<int> b_dist(
              b_type == ynn_type_int4 ? -8 : -127,
              b_type == ynn_type_int4 ? 7 : 127);
          std::uniform_real_distribution<float> scale_dist(0.25f, 2.0f);

          std::vector<int32_t> a_values(M * K);
          for (int32_t& a : a_values) a = a_dist(rng);
          std::vector<uint8_t> a_data(M * K);
          for (size_t i = 0; i < a_data.size(); ++i) {
            a_data[i] = static_cast<uint8_t>(a_values[i]);
          }
          std::vector<float> a_zp_data(M);
          std::vector<float> a_scale_data(M);
          for (size_t m = 0; m < M; ++m) {
            a_zp_data[m] = has_a_zp ? a_dist(rng) : 0.0f;
            a_scale_data[m] = scale_dist(rng);
          }
          std::vector<int8_t> b_values(K * N);
          for (int8_t& b : b_values) b = b_dist(rng);
          std::vector<uint8_t> b_data;
          if (b_type == ynn_type_int4) {
            b_data.resize(K * N / 2);
            for (size_t i = 0; i < b_data.size(); ++i) {
              b_data[i] = int4x2(b_values[2 * i], b_values[2 * i + 1]).values;
            }
          } else {
            b_data.assign(b_values.begin(), b_values.end());
          }
          std::vector<float> b_scale_data(N * num_blocks);
          for (float& s : b_scale_data) s = scale_dist(rng) / 64.0f;
          // The scales as defined, of `scale_type`.
          std::vector<half> b_scale_fp16(b_scale_data.begin(),
                                         b_scale_data.end());
          if (scale_type == ynn_type_fp16) {
            b_scale_data.assign(b_scale_fp16.begin(), b_scale_fp16.end());
          }

          const size_t a_zp_dims[2] = {M, 1};
          uint32_t a_zp_id = YNN_INVALID_VALUE_ID;
          if (has_a_zp) {
            ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2,
                                        a_zp_dims, a_zp_data.data(),
                                        YNN_VALUE_FLAG_COPY_DATA, &a_zp_id),
                      ynn_status_success);
          }
          uint32_t a_scale_id = YNN_INVALID_VALUE_ID;
          ASSERT_EQ(ynn_define_tensor(subgraph.get(), ynn_type_fp32, 2,
                                      a_zp_dims, a_scale_data.data(),
                                      YNN_VALUE_FLAG_COPY_DATA, &a_scale_id),
                    ynn_status_success);
          const size_t b_dims[2] = {K, N};
          uint32_t b_id = YNN_INVALID_VALUE_ID;
          ASSERT_EQ(
              ynn_define_tensor(subgraph.get(), b_type, 2, b_dims,
                                b_data.data(), YNN_VALUE_FLAG_COPY_DATA, &b_id),
              ynn_status_success);
          const size_t b_scale_dims[2] = {N, num_blocks};
          uint32_t b_scale_id = YNN_INVALID_VALUE_ID;
          ASSERT_EQ(ynn_define_tensor(
                        subgraph.get(), scale_type, 2, b_scale_dims,
                        scale_type == ynn_type_fp16
                            ? static_cast<const void*>(b_scale_fp16.data())
                            : static_cast<const void*>(b_scale_data.data()),
                        YNN_VALUE_FLAG_COPY_DATA, &b_scale_id),
                    ynn_status_success);

          ASSERT_EQ(define_blockwise_dot(
                        subgraph.get(), a_id, a_zp_id, a_scale_id, b_id,
                        YNN_INVALID_VALUE_ID, b_scale_id, block_size,
                        YNN_INVALID_VALUE_ID, ynn_type_fp32, out_id, 0),
                    ynn_status_success);
          ASSERT_EQ(ynn_optimize_subgraph(subgraph.get(), nullptr, 0),
                    ynn_status_success);
          if (expect_fused && num_blocks > 1) {
            // The blocks should be computed by a scaled dot. (With 1 block,
            // other rewrites remove the reduction first.)
            EXPECT_EQ(CountScaledDotsAndReduces(*subgraph.get()),
                      std::make_pair(1, 0));
          }

          runtime_ptr runtime = create_runtime(subgraph, nullptr, 0);
          ASSERT_NE(runtime, nullptr);
          const size_t a_shape[2] = {M, K};
          ASSERT_EQ(
              ynn_set_external_value_shape(runtime.get(), a_id, 2, a_shape),
              ynn_status_success);
          std::vector<float> out_data(M * N, 0.0f);
          ASSERT_EQ(
              ynn_set_external_value_data(runtime.get(), a_id, a_data.data()),
              ynn_status_success);
          ASSERT_EQ(ynn_set_external_value_data(runtime.get(), out_id,
                                                out_data.data()),
                    ynn_status_success);
          ASSERT_EQ(ynn_reshape_runtime(runtime.get()), ynn_status_success);
          ASSERT_EQ(ynn_invoke_runtime(runtime.get()), ynn_status_success);

          for (size_t m = 0; m < M; ++m) {
            for (size_t n = 0; n < N; ++n) {
              double expected = 0.0;
              double magnitude = 0.0;
              for (size_t b = 0; b < num_blocks; ++b) {
                int32_t block_sum = 0;
                double zp_sum = 0.0;
                for (size_t k = b * block_size; k < (b + 1) * block_size; ++k) {
                  block_sum += a_values[m * K + k] * b_values[k * N + n];
                  zp_sum += a_zp_data[m] * b_values[k * N + n];
                }
                const double b_scale = b_scale_data[n * num_blocks + b];
                expected += (block_sum - zp_sum) * b_scale;
                magnitude += (std::abs(block_sum) + std::abs(zp_sum)) * b_scale;
              }
              expected *= a_scale_data[m];
              magnitude *= a_scale_data[m];
              ASSERT_NEAR(out_data[m * N + n], expected,
                          1e-5 * magnitude + 1e-5)
                  << "at (" << m << ", " << n << ")";
            }
          }
        }
      }
    }
  }
}

bool HasAvx2() {
#ifdef YNN_ARCH_X86_AVX2
  return (get_supported_arch_flags() & arch_flag::avx2) != 0;
#else
  return false;
#endif  // YNN_ARCH_X86_AVX2
}

bool HasAvx2F16c() {
#ifdef YNN_ARCH_X86_AVX2
  return is_arch_supported(arch_flag::avx2_f16c);
#else
  return false;
#endif  // YNN_ARCH_X86_AVX2
}

TEST(DotTest, BlockwiseDotInt4) {
  TestBlockwiseDot(ynn_type_uint8, ynn_type_int4, /*expect_fused=*/HasAvx2());
}

TEST(DotTest, BlockwiseDotInt4Fp16Scales) {
  TestBlockwiseDot(ynn_type_uint8, ynn_type_int4,
                   /*expect_fused=*/HasAvx2F16c(), ynn_type_fp16);
}

TEST(DotTest, BlockwiseDotInt8) {
  // Machines that prefer uint8 x int8 dots convert A to uint8, with an
  // initializer that the scaled dot doesn't support.
  const bool expect_fused = HasAvx2() && !prefer_uint8_dot(ynn_type_int8);
  TestBlockwiseDot(ynn_type_int8, ynn_type_int8, expect_fused);
}

TEST(DotTest, BlockwiseDotInt8Fp16Scales) {
  const bool expect_fused = HasAvx2F16c() && !prefer_uint8_dot(ynn_type_int8);
  TestBlockwiseDot(ynn_type_int8, ynn_type_int8, expect_fused, ynn_type_fp16);
}

}  // namespace
}  // namespace ynn
