// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/compute.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/operator.h"
#include "test/operators/batch-matrix-multiply-operator-tester.h"
#include <pthreadpool.h>

struct BatchMatMulTesterParams {
  std::string name;
  std::vector<size_t> batch_dims_a;
  std::vector<size_t> batch_dims_b;
  size_t m = 17;
  size_t k = 23;
  size_t n = 19;
  bool transpose_b = false;
  enum xnn_status expected_status_reshape = xnn_status_success;
};

template <typename T>
std::ostream& PrintVector(std::ostream& os, const std::vector<T>& v,
                          const char* separator = ", ") {
  if (!v.empty()) {
    std::copy(v.begin(), v.end() - 1, std::ostream_iterator<T>(os, separator));
    os << v.back();
  }
  return os;
}

std::ostream& operator<<(std::ostream& os,
                         const BatchMatMulTesterParams& params) {
  os << "{batch_dims_a=[";
  PrintVector(os, params.batch_dims_a);
  os << "], batch_dims_b=[";
  PrintVector(os, params.batch_dims_b);
  os << "], m=" << params.m << ", k=" << params.k << ", n=" << params.n
     << ", transpose_b=" << params.transpose_b
     << ", expected_status_reshape=" << params.expected_status_reshape << "}";
  return os;
}

// Creates all possible combinations of masked/unmasked batch dimensions.
std::vector<BatchMatMulTesterParams> CreateBatchTestParams() {
  std::vector<BatchMatMulTesterParams> params;

  // Iterate over all combinations of batch dimensions.
  for (int num_batch_dims = 0; num_batch_dims < XNN_MAX_TENSOR_DIMS - 1;
       ++num_batch_dims) {
    // Loop over the bitwise masks for the dimensions of the input `A`.
    for (uint32_t mask_dims_a = 0; mask_dims_a < (1U << num_batch_dims);
         ++mask_dims_a) {
      // Loop over the bitwise masks for the dimensions of the input `B`.
      for (uint32_t mask_dims_b = 0; mask_dims_b < (1U << num_batch_dims);
           ++mask_dims_b) {
        // Skip parameterizations that would have overlapping broadcast masks.
        if (mask_dims_a & mask_dims_b) {
          continue;
        }

        // Switch transpose flag.
        for (int transpose_b = 0; transpose_b <= 1; ++transpose_b) {
          // Populate the batch dimensions.
          std::vector<size_t> batch_dims_a(num_batch_dims);
          std::vector<size_t> batch_dims_b(num_batch_dims);
          std::iota(batch_dims_a.begin(), batch_dims_a.end(), 3);
          std::iota(batch_dims_b.begin(), batch_dims_b.end(), 3);

          // Mask out the broadcast dimensions in both inputs.
          for (uint32_t i = 0; i < num_batch_dims; ++i) {
            if (mask_dims_a & (1U << i)) {
              batch_dims_a[i] = 1;
            }
            if (mask_dims_b & (1U << i)) {
              batch_dims_b[i] = 1;
            }
          }

          // Create the test name.
          std::ostringstream oss;
          oss << "batch_matmul_A_";
          PrintVector(oss, batch_dims_a, "_");
          oss << "_B_";
          PrintVector(oss, batch_dims_b, "_");
          if (transpose_b) {
            oss << "_transpose_b";
          }

          // Add the test parameters.
          BatchMatMulTesterParams p;
          p.name = oss.str();
          p.batch_dims_a = batch_dims_a;
          p.batch_dims_b = batch_dims_b;
          p.transpose_b = transpose_b > 0;
          params.push_back(std::move(p));
        }
      }
    }
  }

  return params;
}

// Creates combinations of different matrix sizes, with or without
// transposition.
std::vector<BatchMatMulTesterParams> CreateRegularTestParams() {
  std::vector<BatchMatMulTesterParams> params;

  // Batch size.
  for (const auto& batch : {std::make_pair(1UL, "unit_batch"),
                            std::make_pair(5UL, "small_batch")}) {
    // Switch transpose flag.
    for (int transpose_b = 0; transpose_b <= 1; ++transpose_b) {
      // Create the test name.
      std::ostringstream oss;
      oss << batch.second << "_batch";
      if (transpose_b) {
        oss << "_transpose_b";
      }

      // Add the test parameters.
      BatchMatMulTesterParams p1;
      p1.name = std::string(batch.second) + (transpose_b ? "_transpose_b" : "");
      p1.batch_dims_a = {batch.first};
      p1.batch_dims_b = {batch.first};
      p1.transpose_b = transpose_b > 0;
      params.push_back(std::move(p1));
      BatchMatMulTesterParams p2;
      p2.name = std::string(batch.second) + "_bigger_matrices" +
                (transpose_b ? "_transpose_b" : "");
      p2.batch_dims_a = {batch.first};
      p2.batch_dims_b = {batch.first};
      p2.m = 37;
      p2.k = 101;
      p2.n = 71;
      p2.transpose_b = transpose_b > 0;
      params.push_back(std::move(p2));
    }
  }

  return params;
}

using BatchMatMulTest = testing::TestWithParam<BatchMatMulTesterParams>;

TEST_P(BatchMatMulTest, TestF32) {
  const BatchMatMulTesterParams& params = GetParam();
  BatchMatMulOperatorTester()
      .batch_dims_a(params.batch_dims_a)
      .batch_dims_b(params.batch_dims_b)
      .m(params.m)
      .k(params.k)
      .n(params.n)
      .transpose_b(params.transpose_b)
      .expected_status_reshape(params.expected_status_reshape)
      .TestF32();
}

TEST_P(BatchMatMulTest, TestBF16F32) {
  const BatchMatMulTesterParams& params = GetParam();
  BatchMatMulOperatorTester()
      .batch_dims_a(params.batch_dims_a)
      .batch_dims_b(params.batch_dims_b)
      .m(params.m)
      .k(params.k)
      .n(params.n)
      .transpose_b(params.transpose_b)
      .expected_status_reshape(params.expected_status_reshape)
      .TestBF16F32();
}

TEST_P(BatchMatMulTest, TestF16) {
  const BatchMatMulTesterParams& params = GetParam();
  BatchMatMulOperatorTester()
      .batch_dims_a(params.batch_dims_a)
      .batch_dims_b(params.batch_dims_b)
      .m(params.m)
      .k(params.k)
      .n(params.n)
      .transpose_b(params.transpose_b)
      .expected_status_reshape(params.expected_status_reshape)
      .TestF16();
}

TEST_P(BatchMatMulTest, TestQS8) {
  const BatchMatMulTesterParams& params = GetParam();
  BatchMatMulOperatorTester()
      .batch_dims_a(params.batch_dims_a)
      .batch_dims_b(params.batch_dims_b)
      .m(params.m)
      .k(params.k)
      .n(params.n)
      .transpose_b(params.transpose_b)
      .expected_status_reshape(params.expected_status_reshape)
      .TestQS8();
}

TEST_P(BatchMatMulTest, TestQD8F32QC8W) {
  const BatchMatMulTesterParams& params = GetParam();
  BatchMatMulOperatorTester()
      .batch_dims_a(params.batch_dims_a)
      .batch_dims_b(params.batch_dims_b)
      .m(params.m)
      .k(params.k)
      .n(params.n)
      .transpose_b(params.transpose_b)
      .expected_status_reshape(params.expected_status_reshape)
      .TestQD8F32QC8W();
}

TEST_P(BatchMatMulTest, TestQP8F32QC8W) {
  const BatchMatMulTesterParams& params = GetParam();
  BatchMatMulOperatorTester()
      .batch_dims_a(params.batch_dims_a)
      .batch_dims_b(params.batch_dims_b)
      .m(params.m)
      .k(params.k)
      .n(params.n)
      .transpose_b(params.transpose_b)
      .expected_status_reshape(params.expected_status_reshape)
      .TestQP8F32QC8W();
}

TEST_P(BatchMatMulTest, TestF32QC8W) {
  const BatchMatMulTesterParams& params = GetParam();
  BatchMatMulOperatorTester()
      .batch_dims_a(params.batch_dims_a)
      .batch_dims_b(params.batch_dims_b)
      .m(params.m)
      .k(params.k)
      .n(params.n)
      .transpose_b(params.transpose_b)
      .expected_status_reshape(params.expected_status_reshape)
      .TestF32QC8W();
}

// Create tests for different batch sizes with different amounts of
// broadcasting, with and without transposition.
INSTANTIATE_TEST_SUITE_P(
    Batches, BatchMatMulTest, testing::ValuesIn(CreateBatchTestParams()),
    [](const testing::TestParamInfo<BatchMatMulTest::ParamType>& info) {
      return info.param.name;
    });

// Create tests for different matrix sizes with and without transposition.
INSTANTIATE_TEST_SUITE_P(
    Sizes, BatchMatMulTest, testing::ValuesIn(CreateRegularTestParams()),
    [](const testing::TestParamInfo<BatchMatMulTest::ParamType>& info) {
      return info.param.name;
    });

// Additional failure tests for incompatible batch dimensions.
TEST(BatchMatMulTest, bad_broadcast_a_4_b_6_fails) {
  BatchMatMulOperatorTester()
      .batch_dims_a({4})
      .batch_dims_b({6})
      .m(17)
      .k(23)
      .n(19)
      .expected_status_reshape(xnn_status_invalid_parameter)
      .TestF32();
}

TEST(BatchMatMulTest, bad_broadcast_a_1_6_3_b_6_1_5_fails) {
  BatchMatMulOperatorTester()
      .batch_dims_a({1, 6, 3})
      .batch_dims_b({6, 1, 5})
      .m(17)
      .k(23)
      .n(19)
      .expected_status_reshape(xnn_status_invalid_parameter)
      .TestF32();
}

TEST(BatchMatMulTest, batch_size_overflow_fails) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_batch_matrix_multiply_nc_f32(
                0, &batch_matrix_multiply_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      batch_matrix_multiply_op, xnn_delete_operator);

  const size_t batch_dims_a[2] = {SIZE_MAX / 2, 3};
  const size_t batch_dims_b[2] = {1, 1};
  size_t workspace_size = 0;
  EXPECT_EQ(
      xnn_status_out_of_memory,
      xnn_reshape_batch_matrix_multiply_nc_f32(
          batch_matrix_multiply_op, 2, batch_dims_a, batch_dims_b, 1, 1, 1,
          &workspace_size, nullptr));
}

TEST(BatchMatMulTest, ga_stride_overflow_fails) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_batch_matrix_multiply_nc_f32(
                0, &batch_matrix_multiply_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      batch_matrix_multiply_op, xnn_delete_operator);

  const size_t batch_dims[1] = {1};
  size_t workspace_size = 0;
  const size_t overflow_m = (SIZE_MAX / 4) + 1;
  EXPECT_EQ(
      xnn_status_out_of_memory,
      xnn_reshape_batch_matrix_multiply_nc_f32(
          batch_matrix_multiply_op, 1, batch_dims, batch_dims, overflow_m, 1,
          1, &workspace_size, nullptr));
}

TEST(BatchMatMulTest, gc_stride_overflow_fails) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_batch_matrix_multiply_nc_f32(
                0, &batch_matrix_multiply_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      batch_matrix_multiply_op, xnn_delete_operator);

  const size_t batch_dims[1] = {1};
  size_t workspace_size = 0;
  const size_t overflow_m = (SIZE_MAX / 4) + 1;
  EXPECT_EQ(
      xnn_status_out_of_memory,
      xnn_reshape_batch_matrix_multiply_nc_f32(
          batch_matrix_multiply_op, 1, batch_dims, batch_dims, overflow_m, 1,
          4, &workspace_size, nullptr));
}

TEST(BatchMatMulTest, invalid_output_range_is_reported) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_operator_t batch_matrix_multiply_op = nullptr;
  const xnn_status status = xnn_create_batch_matrix_multiply_nc_qs8(
      /*input_zero_point=*/0, /*output_zero_point=*/0, /*output_min=*/100,
      /*output_max=*/-100, /*scale_b=*/nullptr, /*flags=*/0,
      &batch_matrix_multiply_op);

  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "qs8/qc8w GEMM is unavailable on this target";
  }
  EXPECT_EQ(status, xnn_status_invalid_parameter);
  EXPECT_EQ(batch_matrix_multiply_op, nullptr);
}

TEST(BatchMatMulTest, invalid_output_range_clears_operator) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  xnn_operator_t batch_matrix_multiply_op =
      reinterpret_cast<xnn_operator_t>(uintptr_t{1});
  const xnn_status status = xnn_create_batch_matrix_multiply_nc_qs8(
      /*input_zero_point=*/0, /*output_zero_point=*/0, /*output_min=*/100,
      /*output_max=*/-100, /*scale_b=*/nullptr, /*flags=*/0,
      &batch_matrix_multiply_op);

  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "qs8/qc8w GEMM is unavailable on this target";
  }
  EXPECT_EQ(status, xnn_status_invalid_parameter);
  EXPECT_EQ(batch_matrix_multiply_op, nullptr);
}

TEST(BatchMatMulTest, const_weights_overflow_clears_operator) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  const float weights[] = {1.0f};
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  const xnn_status status = xnn_create_batch_matrix_multiply_nc_f32_const_weights(
      /*batch_size_b=*/SIZE_MAX, /*k=*/1, /*n=*/1, weights, /*flags=*/0,
      &batch_matrix_multiply_op);

  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "f32 GEMM is unavailable on this target";
  }
  EXPECT_EQ(status, xnn_status_out_of_memory);
  EXPECT_EQ(batch_matrix_multiply_op, nullptr);
  if (batch_matrix_multiply_op != nullptr) {
    xnn_delete_operator(batch_matrix_multiply_op);
  }
}

TEST(BatchMatMulTest, const_weights_aligned_size_overflow_fails) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  const int8_t dummy_b = 0;
  const float scale_b[32] = {1.0f};
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  xnn_status status =
      xnn_create_batch_matrix_multiply_nc_f32_qc8w_const_weights(
          /*batch_size_b=*/1, /*k=*/(SIZE_MAX / 32) - 8, /*n=*/32, &dummy_b,
          scale_b, /*flags=*/0, &batch_matrix_multiply_op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "f32_qc8w GEMM is unavailable on this target";
  }
  EXPECT_EQ(status, xnn_status_out_of_memory);
  EXPECT_EQ(batch_matrix_multiply_op, nullptr);

  status = xnn_create_batch_matrix_multiply_nc_f32_qc8w_const_weights(
      /*batch_size_b=*/1, /*k=*/(SIZE_MAX / 8) - 8, /*n=*/8, &dummy_b,
      scale_b, /*flags=*/0, &batch_matrix_multiply_op);
  EXPECT_EQ(status, xnn_status_out_of_memory);
  EXPECT_EQ(batch_matrix_multiply_op, nullptr);
}

TEST(BatchMatMulTest, const_weights_reshape_sets_workspace_size) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kK = 23;
  constexpr size_t kN = 19;
  const std::vector<float> input_b(kK * kN, 1.0f);
  xnn_operator_t op = nullptr;
  const xnn_status status =
      xnn_create_batch_matrix_multiply_nc_f32_const_weights(
          /*batch_size_b=*/1, kK, kN, input_b.data(), /*flags=*/0, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "F32 GEMM is unavailable on this target";
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  const size_t batch_dims[1] = {1};
  size_t workspace_size = 12345;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_batch_matrix_multiply_nc_f32(
                op, /*num_batch_dims=*/1, batch_dims, batch_dims, /*m=*/17, kK,
                kN, &workspace_size, /*threadpool=*/nullptr));
  EXPECT_EQ(workspace_size, 0u);
}

TEST(BatchMatMulTest, const_weights_reshape_workspace_size_is_stable) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kM = 67;
  constexpr size_t kK = 37;
  constexpr size_t kN = 19;
  const std::vector<float> input_b(kK * kN, 1.0f);
  xnn_operator_t op = nullptr;
  const xnn_status status =
      xnn_create_batch_matrix_multiply_nc_pf32_const_weights(
          /*batch_size_b=*/1, kK, kN, input_b.data(),
          XNN_FLAG_INLINE_LHS_PACKING, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "PF32 GEMM is unavailable on this target";
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  const size_t batch_dims[1] = {1};
  size_t workspace_size = 0;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_batch_matrix_multiply_nc_pf32(
                op, /*num_batch_dims=*/1, batch_dims, batch_dims, kM, kK, kN,
                &workspace_size, /*threadpool=*/nullptr));
  const size_t first_workspace_size = workspace_size;
  ASSERT_GT(first_workspace_size, 0u);
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_batch_matrix_multiply_nc_pf32(
                op, /*num_batch_dims=*/1, batch_dims, batch_dims, kM, kK, kN,
                &workspace_size, /*threadpool=*/nullptr));
  EXPECT_EQ(workspace_size, first_workspace_size);
}

TEST(BatchMatMulTest, const_weights_stride_overflow_fails) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));

  const float dummy_b = 0.0f;
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  xnn_status status = xnn_create_batch_matrix_multiply_nc_f32_const_weights(
      /*batch_size_b=*/1, /*k=*/(SIZE_MAX >> 2) + 1, /*n=*/1, &dummy_b,
      /*flags=*/0, &batch_matrix_multiply_op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  EXPECT_EQ(status, xnn_status_out_of_memory);
  EXPECT_EQ(batch_matrix_multiply_op, nullptr);

  status = xnn_create_batch_matrix_multiply_nc_f32_const_weights(
      /*batch_size_b=*/1, /*k=*/1, /*n=*/SIZE_MAX, &dummy_b,
      /*flags=*/0, &batch_matrix_multiply_op);
  EXPECT_EQ(status, xnn_status_out_of_memory);
  EXPECT_EQ(batch_matrix_multiply_op, nullptr);
}

TEST(BatchMatMulTest, reshape_weights_stride_overflow_fails) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_batch_matrix_multiply_nc_f32(
                0, &batch_matrix_multiply_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      batch_matrix_multiply_op, xnn_delete_operator);

  const size_t batch_dims[1] = {1};
  size_t workspace_size = 0;
  EXPECT_EQ(
      xnn_status_out_of_memory,
      xnn_reshape_batch_matrix_multiply_nc_f32(
          batch_matrix_multiply_op, 1, batch_dims, batch_dims, /*m=*/1,
          /*k=*/(SIZE_MAX >> 2) + 1, /*n=*/1, &workspace_size, nullptr));
}

TEST(BatchMatMulTest, gemv_noop_parallelizes_n) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kBatch = 2;
  constexpr size_t kK = 37;
  constexpr size_t kN = 257;
  std::vector<float> input_a(kBatch * kK);
  for (size_t b = 0; b < kBatch; ++b) {
    for (size_t k = 0; k < kK; ++k) {
      input_a[b * kK + k] = static_cast<float>((b + 1) * ((k % 5) + 1));
    }
  }
  std::vector<float> input_b(kBatch * kK * kN);
  for (size_t b = 0; b < kBatch; ++b) {
    for (size_t k = 0; k < kK; ++k) {
      for (size_t n = 0; n < kN; ++n) {
        input_b[(b * kK + k) * kN + n] = static_cast<float>((n % 7) + 1);
      }
    }
  }

  xnn_operator_t op = nullptr;
  const xnn_status status =
      xnn_create_batch_matrix_multiply_nc_pf32_const_weights(
          kBatch, kK, kN, input_b.data(), XNN_FLAG_INLINE_LHS_PACKING, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP() << "PF32 GEMM is unavailable on this target";
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)> threadpool(
      pthreadpool_create(4), pthreadpool_destroy);
  ASSERT_NE(threadpool, nullptr);

  const size_t batch_dims[1] = {kBatch};
  size_t workspace_size = 12345;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_batch_matrix_multiply_nc_pf32(
                op, /*num_batch_dims=*/1, batch_dims, batch_dims, /*m=*/1, kK,
                kN, &workspace_size, threadpool.get()));
  EXPECT_EQ(workspace_size, 0u);
  EXPECT_EQ(op->num_compute_invocations, 1u);
#if XNN_MAX_UARCH_TYPES > 1
  EXPECT_TRUE(
      op->compute[0].type == xnn_parallelization_type_3d_tile_2d_dynamic ||
      op->compute[0].type ==
          xnn_parallelization_type_3d_tile_2d_dynamic_with_uarch);
#else
  EXPECT_EQ(op->compute[0].type, xnn_parallelization_type_3d_tile_2d_dynamic);
#endif
  EXPECT_EQ(op->compute[0].range[0], kBatch);
  EXPECT_EQ(op->compute[0].range[1], kN);
  EXPECT_EQ(op->compute[0].range[2], 1u);

  std::vector<float> output(kBatch * kN, 0.0f);
  ASSERT_EQ(xnn_status_success,
            xnn_setup_batch_matrix_multiply_nc_pf32(
                op, /*workspace=*/nullptr, input_a.data(),
                /*input_b=*/nullptr, output.data()));
  ASSERT_EQ(xnn_status_success, xnn_run_operator(op, threadpool.get()));

  for (size_t b = 0; b < kBatch; ++b) {
    float a_sum = 0.0f;
    for (size_t k = 0; k < kK; ++k) {
      a_sum += input_a[b * kK + k];
    }
    for (size_t n = 0; n < kN; ++n) {
      const float expected = a_sum * static_cast<float>((n % 7) + 1);
      EXPECT_EQ(output[b * kN + n], expected) << "at b=" << b << ", n=" << n;
    }
  }
}

TEST(BatchMatMulTest, qd8_packed_lhs_size_overflow_fails) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  const xnn_status status = xnn_create_batch_matrix_multiply_nc_qd8_f32_qc8w(
      XNN_FLAG_INLINE_LHS_PACKING, &batch_matrix_multiply_op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      batch_matrix_multiply_op, xnn_delete_operator);

  const size_t batch_dims_a[1] = {1};
  const size_t batch_dims_b[1] = {2};
  const float scale_b[2] = {1.0f, 1.0f};
  size_t workspace_size = 0;
  EXPECT_EQ(
      xnn_status_out_of_memory,
      xnn_reshape_batch_matrix_multiply_nc_qd8_f32_qc8w(
          batch_matrix_multiply_op, 1, batch_dims_a, batch_dims_b,
          /*m=*/SIZE_MAX / 8, /*k=*/1, /*n=*/1, scale_b, &workspace_size,
          nullptr));
}

TEST(BatchMatMulTest, inline_lhs_packing_parallelization_check) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kK = 32;
  constexpr size_t kN = 16;

  xnn_operator_t op = nullptr;
  const xnn_status status = xnn_create_batch_matrix_multiply_nc_qd8_f32_qc8w(
      XNN_FLAG_INLINE_LHS_PACKING | XNN_FLAG_TRANSPOSE_B, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);

  const std::vector<float> single_scale(kN, 0.05f);
  const size_t single_batch[1] = {1};
  size_t probe_workspace = 0;
  ASSERT_EQ(xnn_status_success,
            xnn_reshape_batch_matrix_multiply_nc_qd8_f32_qc8w(
                op, /*num_batch_dims=*/1, single_batch, single_batch, /*m=*/128,
                kK, kN, single_scale.data(), &probe_workspace,
                /*threadpool=*/nullptr));
  if (op->num_compute_invocations != 2u) {
    GTEST_SKIP()
        << "Inline LHS packing disabled on this target (no L2 cache info)";
  }

  std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)> threadpool(
      pthreadpool_create(4), pthreadpool_destroy);
  ASSERT_NE(threadpool, nullptr);

  auto run_and_verify = [&](size_t batch_a, size_t batch_b, size_t m,
                            bool expect_inline) {
    const size_t batch_c = std::max(batch_a, batch_b);
    const size_t batch_dims_a[1] = {batch_a};
    const size_t batch_dims_b[1] = {batch_b};
    std::vector<float> scale_b(batch_b * kN, 0.05f);
    size_t workspace_size = 0;
    ASSERT_EQ(xnn_status_success,
              xnn_reshape_batch_matrix_multiply_nc_qd8_f32_qc8w(
                  op, /*num_batch_dims=*/1, batch_dims_a, batch_dims_b, m, kK,
                  kN, scale_b.data(), &workspace_size, threadpool.get()));

    if (expect_inline) {
      EXPECT_EQ(op->num_compute_invocations, 2u);
#if XNN_MAX_UARCH_TYPES > 1
      EXPECT_TRUE(
          op->compute[1].type ==
              xnn_parallelization_type_2d_tile_1d_dynamic_with_thread ||
          op->compute[1].type ==
              xnn_parallelization_type_2d_tile_1d_dynamic_with_uarch_with_thread);
#else
      EXPECT_EQ(op->compute[1].type,
                xnn_parallelization_type_2d_tile_1d_dynamic_with_thread);
#endif
    } else {
      EXPECT_EQ(op->num_compute_invocations, 3u);
#if XNN_MAX_UARCH_TYPES > 1
      EXPECT_TRUE(op->compute[2].type ==
                      xnn_parallelization_type_3d_tile_2d_dynamic ||
                  op->compute[2].type ==
                      xnn_parallelization_type_3d_tile_2d_dynamic_with_uarch);
#else
      EXPECT_EQ(op->compute[2].type,
                xnn_parallelization_type_3d_tile_2d_dynamic);
#endif
    }

    std::vector<float> input_a(batch_a * m * kK);
    for (size_t i = 0; i < input_a.size(); ++i) {
      input_a[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
    }
    std::vector<int8_t> input_b(batch_b * kN * kK);
    for (size_t i = 0; i < input_b.size(); ++i) {
      input_b[i] = static_cast<int8_t>(static_cast<int>((i * 7) % 81) - 40);
    }
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> workspace(
        workspace_size);
    std::vector<float> output(batch_c * m * kN, 0.0f);

    ASSERT_EQ(
        xnn_status_success,
        xnn_setup_batch_matrix_multiply_nc_qd8_f32_qc8w(
            op, workspace.data(),
            reinterpret_cast<const int8_t*>(input_a.data()), input_b.data(),
            /*quantization_params=*/nullptr, output.data()));
    ASSERT_EQ(xnn_status_success, xnn_run_operator(op, threadpool.get()));

    for (size_t b = 0; b < batch_c; ++b) {
      const size_t b_a = batch_a == 1 ? 0 : b;
      const size_t b_b = batch_b == 1 ? 0 : b;
      for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < kN; ++j) {
          float expected = 0.0f;
          for (size_t k = 0; k < kK; ++k) {
            expected += input_a[(b_a * m + i) * kK + k] *
                        static_cast<float>(input_b[(b_b * kN + j) * kK + k]) *
                        scale_b[b_b * kN + j];
          }
          EXPECT_NEAR(output[(b * m + i) * kN + j], expected,
                      0.05f * std::abs(expected) + 0.1f);
        }
      }
    }
  };

  run_and_verify(/*batch_a=*/1, /*batch_b=*/1, /*m=*/128,
                 /*expect_inline=*/true);
  run_and_verify(/*batch_a=*/4, /*batch_b=*/4, /*m=*/2, /*expect_inline=*/true);
  run_and_verify(/*batch_a=*/1, /*batch_b=*/1, /*m=*/1,
                 /*expect_inline=*/false);
  run_and_verify(/*batch_a=*/3, /*batch_b=*/3, /*m=*/1,
                 /*expect_inline=*/false);
  run_and_verify(/*batch_a=*/1, /*batch_b=*/4, /*m=*/128,
                 /*expect_inline=*/false);
}

#if XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2
TEST(BatchMatMulTest, sme2_qp8_skips_inline_lhs_packing) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(/*allocator=*/nullptr));
  constexpr size_t kBatch = 4;
  constexpr size_t kM = 64;
  constexpr size_t kK = 64;
  constexpr size_t kN = 64;

  xnn_operator_t op = nullptr;
  const xnn_status status = xnn_create_batch_matrix_multiply_nc_qp8_f32_qc8w(
      XNN_FLAG_INLINE_LHS_PACKING | XNN_FLAG_TRANSPOSE_B, &op);
  if (status == xnn_status_unsupported_hardware) {
    GTEST_SKIP();
  }
  ASSERT_EQ(xnn_status_success, status);
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      op, xnn_delete_operator);
  if (op->gemm_config->arch != xnn_arch_arm_sme2) {
    GTEST_SKIP() << "QP8 SME2 GEMM is unavailable on this target";
  }

  std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)> threadpool(
      pthreadpool_create(4), pthreadpool_destroy);
  ASSERT_NE(threadpool, nullptr);

  const size_t batch_dims[1] = {kBatch};
  const std::vector<float> scale_b(kBatch * kN, 0.05f);
  for (pthreadpool_t tp :
       {static_cast<pthreadpool_t>(nullptr), threadpool.get()}) {
    size_t workspace_size = 0;
    ASSERT_EQ(xnn_status_success,
              xnn_reshape_batch_matrix_multiply_nc_qp8_f32_qc8w(
                  op, /*num_batch_dims=*/1, batch_dims, batch_dims, kM, kK, kN,
                  scale_b.data(), &workspace_size, tp));
    EXPECT_EQ(op->num_compute_invocations, 3u);

    std::vector<float> input_a(kBatch * kM * kK);
    for (size_t i = 0; i < input_a.size(); ++i) {
      input_a[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
    }
    std::vector<int8_t> input_b(kBatch * kN * kK);
    for (size_t i = 0; i < input_b.size(); ++i) {
      input_b[i] = static_cast<int8_t>(static_cast<int>((i * 7) % 81) - 40);
    }
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> workspace(
        workspace_size);
    std::vector<float> output(kBatch * kM * kN, 0.0f);

    ASSERT_EQ(xnn_status_success,
              xnn_setup_batch_matrix_multiply_nc_qp8_f32_qc8w(
                  op, workspace.data(),
                  reinterpret_cast<const int8_t*>(input_a.data()),
                  input_b.data(), output.data()));
    ASSERT_EQ(xnn_status_success, xnn_run_operator(op, tp));

    for (size_t b = 0; b < kBatch; ++b) {
      for (size_t i = 0; i < kM; ++i) {
        for (size_t j = 0; j < kN; ++j) {
          float expected = 0.0f;
          for (size_t k = 0; k < kK; ++k) {
            expected += input_a[(b * kM + i) * kK + k] *
                        static_cast<float>(input_b[(b * kN + j) * kK + k]) *
                        scale_b[b * kN + j];
          }
          EXPECT_NEAR(output[(b * kM + i) * kN + j], expected,
                      0.05f * std::abs(expected) + 0.1f);
        }
      }
    }
  }
}
#endif  // XNN_ARCH_ARM64 && XNN_ENABLE_ARM_SME2

TEST(BatchMatMulTest, zero_workspace_initialization) {
  ASSERT_EQ(xnn_status_success, xnn_initialize(nullptr));
  xnn_operator_t batch_matrix_multiply_op = nullptr;
  ASSERT_EQ(xnn_status_success,
            xnn_create_batch_matrix_multiply_nc_f32(
                0, &batch_matrix_multiply_op));
  std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)> auto_op(
      batch_matrix_multiply_op, xnn_delete_operator);

  const size_t batch_dims[1] = {0};
  size_t workspace_size = SIZE_MAX;
  ASSERT_EQ(
      xnn_status_success,
      xnn_reshape_batch_matrix_multiply_nc_f32(
          batch_matrix_multiply_op, 1, batch_dims, batch_dims, 1, 1,
          1, &workspace_size, nullptr));
  EXPECT_EQ(workspace_size, 0);
}
