// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// Tests that the automatic scheduler successfully fuses loops between operators
// in small subgraphs. We verify this by using a custom allocator to track
// max_allocation_size during execution; when loops are fused, intermediate
// buffers (like packed weights or elementwise outputs) are processed and
// allocated per-block inside the loop nest rather than as full buffers up
// front.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "ynnpack/base/test/tensor.h"
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/subgraph/runtime.h"
#include "ynnpack/subgraph/test/scheduler.h"
#include "ynnpack/subgraph/test/subgraph_builder.h"
#include "slinky/base/function_ref.h"
#include "slinky/base/ref_count.h"
#include "slinky/base/thread_pool.h"

namespace ynn {
namespace {

// Forwards to another thread pool, recording the number of iterations of the
// largest parallel loop.
class LoopRecordingThreadPool : public slinky::thread_pool {
 public:
  explicit LoopRecordingThreadPool(slinky::thread_pool* impl) : impl_(impl) {}

  int thread_count() const override { return impl_->thread_count(); }
  slinky::ref_count<task> enqueue(std::size_t n, task_body t,
                                  int max_workers) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);  // NOLINT
      max_iterations_ = std::max(max_iterations_, n);
    }
    return impl_->enqueue(n, std::move(t), max_workers);
  }
  void wait_for(task* t) override { impl_->wait_for(t); }
  void wait_for(predicate_ref condition) override {
    impl_->wait_for(condition);
  }
  void atomic_call(slinky::function_ref<void()> t) override {
    impl_->atomic_call(t);
  }

  slinky::thread_pool* impl() const { return impl_; }

  std::size_t max_iterations() {
    std::lock_guard<std::mutex> lock(mutex_);  // NOLINT
    return max_iterations_;
  }

 private:
  slinky::thread_pool* impl_;
  std::mutex mutex_;  // NOLINT
  std::size_t max_iterations_ = 0;
};

class LoopFusionTest : public testing::Test {
 protected:
  void MakeRuntime(ynn_subgraph_t subgraph) {
    ynn_threadpool_t threadpool = nullptr;
    ASSERT_EQ(ynn_create_threadpool(TestScheduler::scheduler(), &scheduler_,
                                    /*flags=*/0, &threadpool),
              ynn_status_success);
    threadpool_.reset(threadpool);
    ASSERT_EQ(ynn_optimize_subgraph(subgraph, threadpool, /*flags=*/0),
              ynn_status_success);
    ynn_runtime_t runtime = nullptr;
    ASSERT_EQ(ynn_create_runtime(subgraph, threadpool, /*flags=*/0, &runtime),
              ynn_status_success);
    runtime_.reset(runtime);

    // Disable block reuse so every allocation reaches this hook.
    runtime_->eval_config.use_memory_pool = false;
    runtime_->eval_config.allocate = [this](std::size_t size,
                                            std::size_t alignment) {
      void* ptr = slinky::allocate_bytes(size, alignment);
      if (ptr) {
        max_allocation_size_ = std::max(max_allocation_size_, size);
      }
      return ptr;
    };
  }

  void ReshapeExternalTensor(uint32_t id, const std::vector<size_t>& shape,
                             void* data) {
    ASSERT_EQ(ynn_set_external_value_shape(runtime_.get(), id, shape.size(),
                                           shape.data()),
              ynn_status_success);
    ASSERT_EQ(ynn_set_external_value_data(runtime_.get(), id, data),
              ynn_status_success);
  }

  void SetupExternalTensor(uint32_t id, void* data) {
    ASSERT_EQ(ynn_set_external_value_data(runtime_.get(), id, data),
              ynn_status_success);
  }

  void RunPipeline() {
    max_allocation_size_ = 0;
    ASSERT_EQ(ynn_reshape_runtime(runtime_.get()), ynn_status_success);
    ASSERT_EQ(ynn_invoke_runtime(runtime_.get()), ynn_status_success);
  }

  TestScheduler scheduler_{3};
  std::unique_ptr<ynn_threadpool, decltype(&ynn_delete_threadpool)> threadpool_{
      nullptr, ynn_delete_threadpool};
  std::unique_ptr<ynn_runtime, decltype(&ynn_delete_runtime)> runtime_{
      nullptr, ynn_delete_runtime};
  std::size_t max_allocation_size_ = 0;
};

// pack_b should be computed inside the dot's loop nest, so packing happens
// per-block instead of materializing the whole packed buffer up front.
TEST_F(LoopFusionTest, PackFusesWithDot) {
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder subgraph(3);
  subgraph.AddInput(type_of<float>(), TensorShape(2), a_id)
      .AddInput(type_of<float>(), TensorShape(2), b_id)
      .AddOutput(type_of<float>(), TensorShape(2), out_id)
      .AddDot(1, a_id, b_id, YNN_INVALID_VALUE_ID, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  Tensor<float> a({16, 512});
  Tensor<float> b({512, 1024});
  Tensor<float> out({16, 1024});
  ReshapeExternalTensor(a_id, {16, 512}, a.data());
  ReshapeExternalTensor(b_id, {512, 1024}, b.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();
  EXPECT_LT(max_allocation_size_, b.size_bytes());
}

// The pipeline is dot(A, pack(exp(B))). exp's natural loop order does not
// match the dot's loop nest positionally (its n dimension is innermost, while
// the dot's nest iterates n outermost), so fusing it requires the scheduler
// to match loop splits by source region rather than by position.
TEST_F(LoopFusionTest, ProducerOfPackedInputFusesWithDot) {
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t out_id = 2;
  uint32_t exp_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder subgraph(3);
  subgraph.AddInput(type_of<float>(), TensorShape(2), a_id)
      .AddInput(type_of<float>(), TensorShape(2), b_id)
      .AddOutput(type_of<float>(), TensorShape(2), out_id)
      .AddTensor(type_of<float>(), TensorShape(2), exp_id)
      .AddUnary(ynn_unary_exp, b_id, exp_id)
      .AddDot(1, a_id, exp_id, YNN_INVALID_VALUE_ID, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  Tensor<float> a({16, 512});
  Tensor<float> b({512, 1024});
  Tensor<float> out({16, 1024});
  ReshapeExternalTensor(a_id, {16, 512}, a.data());
  ReshapeExternalTensor(b_id, {512, 1024}, b.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();
  EXPECT_LT(max_allocation_size_, b.size_bytes());
}

// The pipeline is dot(A, transpose(exp(Bt))). The transpose is folded into the
// packing (pack_b transpose flag), so the func chain is exp -> pack_b -> dot.
// In this layout exp's loop order matches the dot's loop nest positionally, so
// fusion of exp is blocked *only* by the source region inference breaking at
// pack's non-identity input bounds.
TEST_F(LoopFusionTest, ProducerOfTransposedPackedInputFusesWithDot) {
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t out_id = 2;
  uint32_t exp_id = YNN_INVALID_VALUE_ID;
  uint32_t transpose_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder subgraph(3);
  subgraph.AddInput(type_of<float>(), TensorShape(2), a_id)
      .AddInput(type_of<float>(), TensorShape(2), b_id)
      .AddOutput(type_of<float>(), TensorShape(2), out_id)
      .AddTensor(type_of<float>(), TensorShape(2), exp_id)
      .AddTensor(type_of<float>(), TensorShape(2), transpose_id)
      .AddUnary(ynn_unary_exp, b_id, exp_id)
      .AddTranspose({1, 0}, exp_id, transpose_id)
      .AddDot(1, a_id, transpose_id, YNN_INVALID_VALUE_ID, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  Tensor<float> a({16, 512});
  Tensor<float> b({1024, 512});
  Tensor<float> out({16, 1024});
  ReshapeExternalTensor(a_id, {16, 512}, a.data());
  ReshapeExternalTensor(b_id, {1024, 512}, b.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();
  EXPECT_LT(max_allocation_size_, b.size_bytes());
}

// Two dots accumulated into one output: dot(A, B1, c=dot(A, B0)), like the
// dots of the dot_sum composite. The second dot fuses into the loops of the
// first one; both require specific tile steps for the shared loops, and the
// scheduler reconciles them with a least common multiple (lcm_sat).
TEST_F(LoopFusionTest, TwoDotsShareLoops) {
  const uint32_t a_id = 0;
  const uint32_t b0_id = 1;
  const uint32_t b1_id = 2;
  const uint32_t out_id = 3;
  uint32_t dot0_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder subgraph(4);
  subgraph.AddInput(type_of<float>(), TensorShape(2), a_id)
      .AddInput(type_of<float>(), TensorShape(2), b0_id)
      .AddInput(type_of<float>(), TensorShape(2), b1_id)
      .AddOutput(type_of<float>(), TensorShape(2), out_id)
      .AddTensor(type_of<float>(), TensorShape(2), dot0_id)
      .AddDot(1, a_id, b0_id, YNN_INVALID_VALUE_ID, dot0_id)
      .AddDot(1, a_id, b1_id, dot0_id, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  const size_t M = 128, K = 256, N = 1024;
  Tensor<float> a({M, K});
  Tensor<float> b0({K, N});
  Tensor<float> b1({K, N});
  Tensor<float> out({M, N});
  a.fill(1.0f);
  b0.fill(1.0f);
  b1.fill(2.0f);
  ReshapeExternalTensor(a_id, {M, K}, a.data());
  ReshapeExternalTensor(b0_id, {K, N}, b0.data());
  ReshapeExternalTensor(b1_id, {K, N}, b1.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();
  // Both dot intermediates should be computed per-block inside the shared
  // loop nest rather than materialized in full.
  EXPECT_LT(max_allocation_size_, M * N * sizeof(float));
  // The reconciled loop steps must still produce correct results.
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      ASSERT_EQ(out({i, j}), 3.0f * K) << i << " " << j;
    }
  }
}

// When B is static, the packing is constant folded during
// ynn_optimize_subgraph: it has no dot loop nest to fuse into, so it runs
// with its own loops, which should still be parallelized.
TEST_F(LoopFusionTest, ConstantFoldedPackIsParallel) {
  const size_t K = 512, N = 4096;
  Tensor<float> b({K, N});
  b.fill(1.0f);

  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t out_id = 2;
  SubgraphBuilder subgraph(3);
  subgraph.AddInput(type_of<float>(), TensorShape(2), a_id)
      .AddTensor(b, b_id)
      .AddOutput(type_of<float>(), TensorShape(2), out_id)
      .AddDot(1, a_id, b_id, YNN_INVALID_VALUE_ID, out_id);

  // Constant folding runs the packing during MakeRuntime (in
  // ynn_optimize_subgraph); nothing else is invoked, so any tasks the
  // scheduler saw are the packing's parallel loops.
  MakeRuntime(subgraph.GetSubgraph());
// NOTE(vksnk): We skip WASM_SIMD128, because the default config doesn't enable
// threads so all of the loops become serial.
#if !defined(YNN_ARCH_WASM_SIMD128)
  EXPECT_GT(scheduler_.task_count(), 0);
#endif  // !YNN_ARCH_WASM_SIMD128
}

// The pipeline is transpose(dot(A, B)) with batch dimensions, like attention
// when decoding an LLM: the dot has a small output, but a large reduction. The
// transpose owns the batch loop, which it doesn't split, and the dot fuses into
// it. The dot's own m loop has a dynamic extent, so it can't be proven to
// provide parallelism, and the batch loop should take the dot's split to
// parallelize the batch. B is static so its packing is constant folded, and
// the dot is the only function proposing a split of the batch loop.
TEST_F(LoopFusionTest, DotFusedIntoTransposeIsParallel) {
  const size_t B = 8, M = 520, K = 256, N = 2;
  Tensor<float> b({B, K, N});
  b.fill(1.0f);

  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t out_id = 2;
  uint32_t dot_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder subgraph(3);
  subgraph.AddInput(type_of<float>(), TensorShape(3), a_id)
      .AddTensor(b, b_id)
      .AddOutput(type_of<float>(), TensorShape(3), out_id)
      .AddTensor(type_of<float>(), TensorShape(3), dot_id)
      .AddDot(1, a_id, b_id, YNN_INVALID_VALUE_ID, dot_id)
      .AddTranspose({0, 2, 1}, dot_id, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  Tensor<float> a({B, M, K});
  Tensor<float> out({B, N, M});
  a.fill(1.0f);
  ReshapeExternalTensor(a_id, {B, M, K}, a.data());
  SetupExternalTensor(out_id, out.data());
  LoopRecordingThreadPool thread_pool(runtime_->eval_config.thread_pool);
  runtime_->eval_config.thread_pool = &thread_pool;
  RunPipeline();
  runtime_->eval_config.thread_pool = thread_pool.impl();
  for (size_t i = 0; i < B; ++i) {
    for (size_t j = 0; j < N; ++j) {
      for (size_t k = 0; k < M; ++k) {
        ASSERT_EQ(out({i, j, k}), K) << i << " " << j << " " << k;
      }
    }
  }
#if !defined(YNN_ARCH_WASM_SIMD128)
  // The batch should be parallelized, not just the tiles of m.
  EXPECT_GE(thread_pool.max_iterations(), B);
#endif  // !YNN_ARCH_WASM_SIMD128
}

// The pipeline is split_dim(negate(x)), where the split_dim produces an output
// of the pipeline. The split_dim must be computed at the root, where it should
// be aliased with the output of the negate, so we don't need to allocate any
// intermediate buffers.
TEST_F(LoopFusionTest, SplitDimOutputIsAliased) {
  const size_t M = 256, N = 64, K = 64;
  const uint32_t in_id = 0;
  const uint32_t out_id = 1;
  uint32_t negate_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder subgraph(2);
  subgraph.AddInput(type_of<float>(), TensorShape(2), in_id)
      .AddOutput(type_of<float>(), TensorShape(3), out_id)
      .AddTensor(type_of<float>(), TensorShape(2), negate_id)
      .AddUnary(ynn_unary_negate, in_id, negate_id)
      .AddSplitDim(1, {N, K}, negate_id, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  Tensor<float> in({M, N * K});
  Tensor<float> out({M, N, K});
  for (size_t i = 0; i < in.size(); ++i) {
    in.data()[i] = static_cast<float>(i);
  }
  ReshapeExternalTensor(in_id, {M, N * K}, in.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();
  for (size_t i = 0; i < out.size(); ++i) {
    ASSERT_EQ(out.data()[i], -in.data()[i]) << i;
  }
  EXPECT_EQ(max_allocation_size_, 0);
}

TEST_F(LoopFusionTest, TransposedInputAFusesWithStaticBDot) {
  const size_t M = 1024, K = 64, N = 1024;
  Tensor<float> b({K, N});
  b.fill(1.0f);

  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t out_id = 2;
  uint32_t a_t_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder subgraph(3);
  subgraph.AddInput(type_of<float>(), TensorShape(2), a_id)
      .AddTensor(b, b_id)
      .AddOutput(type_of<float>(), TensorShape(2), out_id)
      .AddTensor(type_of<float>(), TensorShape(2), a_t_id)
      .AddTranspose({1, 0}, a_id, a_t_id)
      .AddDot(1, a_t_id, b_id, YNN_INVALID_VALUE_ID, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  Tensor<float> a({K, M});
  Tensor<float> out({M, N});
  a.fill(1.0f);
  ReshapeExternalTensor(a_id, {K, M}, a.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();
  EXPECT_LT(max_allocation_size_, a.size_bytes());
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      ASSERT_EQ(out({i, j}), K) << i << " " << j;
    }
  }
}

TEST_F(LoopFusionTest, TransposedInputANotRecomputedAcrossN) {
  const size_t M = 256, K = 64, N = 1024;
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t out_id = 2;
  uint32_t a_t_id = YNN_INVALID_VALUE_ID;
  SubgraphBuilder subgraph(3);
  subgraph.AddInput(type_of<float>(), TensorShape(2), a_id)
      .AddInput(type_of<float>(), TensorShape(2), b_id)
      .AddOutput(type_of<float>(), TensorShape(2), out_id)
      .AddTensor(type_of<float>(), TensorShape(2), a_t_id)
      .AddTranspose({1, 0}, a_id, a_t_id)
      .AddDot(1, a_t_id, b_id, YNN_INVALID_VALUE_ID, out_id);

  TestScheduler scheduler(3);
  Runtime runtime(subgraph.GetSubgraph(), &scheduler,
                  YNN_FLAG_ENABLE_SLINKY_TRACE);

  std::atomic<size_t> transpose_calls = 0;
  runtime.get()->eval_config.trace_begin =
      [&](const char* name) -> slinky::index_t {
    if (name != nullptr) {
      const std::string_view name_view = name;
      if (name_view == "transpose" || name_view == "transpose_a") {
        ++transpose_calls;
      }
    }
    return 0;
  };

  Tensor<float> a({K, M});
  Tensor<float> b({K, N});
  Tensor<float> out({M, N});
  a.fill(1.0f);
  b.fill(1.0f);
  runtime.ReshapeExternalTensor({K, M}, a.data(), a_id)
      .ReshapeExternalTensor({K, N}, b.data(), b_id)
      .ReshapeRuntime()
      .SetupExternalTensor(out.data(), out_id)
      .InvokeRuntime();
  ASSERT_EQ(runtime.Status(), ynn_status_success);
  EXPECT_GT(transpose_calls, 0);
  EXPECT_LE(transpose_calls, M / 16);
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      ASSERT_EQ(out({i, j}), K) << i << " " << j;
    }
  }
}

// `make_stack` erases the stacked dimension from `func::output::dims` while
// slicing it via `output_slice`. `infer_source_regions` must map the remaining
// output dims to their physical buffer dimensions so producers feeding `stack`
// still fuse into downstream consumer loops along the non-stacked dimensions.
TEST_F(LoopFusionTest, StackProducersFuseWithConsumer) {
  const size_t M = 1024, N = 256;
  const uint32_t in0_id = 0;
  const uint32_t in1_id = 1;
  const uint32_t out_id = 2;
  uint32_t neg0_id = YNN_INVALID_VALUE_ID;
  uint32_t neg1_id = YNN_INVALID_VALUE_ID;
  uint32_t stacked_id = YNN_INVALID_VALUE_ID;

  SubgraphBuilder subgraph(3);
  subgraph.AddInput(type_of<float>(), TensorShape(2), in0_id)
      .AddInput(type_of<float>(), TensorShape(2), in1_id)
      .AddOutput(type_of<float>(), TensorShape(3), out_id)
      .AddTensor(type_of<float>(), TensorShape(2), neg0_id)
      .AddTensor(type_of<float>(), TensorShape(2), neg1_id)
      .AddTensor(type_of<float>(), TensorShape(3), stacked_id)
      .AddUnary(ynn_unary_negate, in0_id, neg0_id)
      .AddUnary(ynn_unary_negate, in1_id, neg1_id)
      .AddStack(/*axis=*/2, {neg0_id, neg1_id}, stacked_id)
      .AddUnary(ynn_unary_abs, stacked_id, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  Tensor<float> in0({M, N});
  Tensor<float> in1({M, N});
  Tensor<float> out({M, N, 2});
  in0.fill(-2.0f);
  in1.fill(-3.0f);
  ReshapeExternalTensor(in0_id, {M, N}, in0.data());
  ReshapeExternalTensor(in1_id, {M, N}, in1.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();
  EXPECT_LT(max_allocation_size_, in0.size_bytes());
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      ASSERT_EQ(out({i, j, 0}), 2.0f);
      ASSERT_EQ(out({i, j, 1}), 3.0f);
    }
  }
}

// A dot producing an external output must run at the root rather than fusing
// into a downstream consumer's loop, and must not mark that consumer loop's
// step as required on the way there.
TEST_F(LoopFusionTest, ExternalOutputProducerDoesNotConstrainConsumerLoop) {
  const size_t M = 256, K = 64, N = 256;
  const uint32_t a_id = 0;
  const uint32_t b_id = 1;
  const uint32_t dot_out_id = 2;
  const uint32_t neg_out_id = 3;

  SubgraphBuilder subgraph(4);
  subgraph.AddInput(type_of<float>(), TensorShape(2), a_id)
      .AddInput(type_of<float>(), TensorShape(2), b_id)
      .AddOutput(type_of<float>(), TensorShape(2), dot_out_id)
      .AddOutput(type_of<float>(), TensorShape(2), neg_out_id)
      .AddDot(1, a_id, b_id, YNN_INVALID_VALUE_ID, dot_out_id)
      .AddUnary(ynn_unary_negate, dot_out_id, neg_out_id);

  Runtime runtime(subgraph.GetSubgraph(), /*scheduler=*/nullptr,
                  YNN_FLAG_ENABLE_SLINKY_TRACE);

  std::atomic<size_t> negate_calls = 0;
  runtime.get()->eval_config.trace_begin =
      [&](const char* name) -> slinky::index_t {
    if (name != nullptr && std::string_view(name) == "negate") {
      ++negate_calls;
    }
    return 0;
  };

  Tensor<float> a({M, K});
  Tensor<float> b({K, N});
  Tensor<float> dot_out({M, N});
  Tensor<float> neg_out({M, N});
  a.fill(1.0f);
  b.fill(1.0f);
  runtime.ReshapeExternalTensor({M, K}, a.data(), a_id)
      .ReshapeExternalTensor({K, N}, b.data(), b_id)
      .ReshapeRuntime()
      .SetupExternalTensor(dot_out.data(), dot_out_id)
      .SetupExternalTensor(neg_out.data(), neg_out_id)
      .InvokeRuntime();
  ASSERT_EQ(runtime.Status(), ynn_status_success);
  EXPECT_EQ(negate_calls, 1);
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      ASSERT_EQ(dot_out({i, j}), K) << i << " " << j;
      ASSERT_EQ(neg_out({i, j}), -static_cast<float>(K)) << i << " " << j;
    }
  }
}

// Chained dots with a large inner reduction (`Q @ K^T -> softmax -> P @ V`,
// head = 512): `Q @ K^T` puts `n` (required, packed) before `m` (preferred),
// while `P @ V` puts `m` outer. Using `step_priority::preferred` on `m` allows
// `Q @ K^T` and softmax to fuse into `P @ V`'s `m` tiles rather than
// materializing the full `[seq, seq]` scores/probs matrix.
TEST_F(LoopFusionTest, AttentionFusesWithStepPriority) {
  const size_t seq = 1024, head = 512;
  const uint32_t q_id = 0, k_id = 1, v_id = 2, out_id = 3;

  SubgraphBuilder subgraph(4);
  subgraph.AddInput(type_of<float>(), {1, 1, seq, head}, q_id)
      .AddInput(type_of<float>(), {1, 1, seq, head}, k_id)
      .AddInput(type_of<float>(), {1, 1, seq, head}, v_id)
      .AddOutput(type_of<float>(), {1, 1, seq, head}, out_id);

  ynn_subgraph_t g = subgraph.GetSubgraph();
  const int32_t kt_perm[] = {0, 1, 3, 2};
  uint32_t kt_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(ynn_define_static_transpose(g, 4, kt_perm, k_id, &kt_id, 0),
            ynn_status_success);
  uint32_t scores_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      ynn_define_dot(g, 1, q_id, kt_id, YNN_INVALID_VALUE_ID, &scores_id, 0),
      ynn_status_success);
  const int32_t last_axis[] = {-1};
  uint32_t max_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      ynn_define_reduce(g, ynn_reduce_max, 1, last_axis, scores_id,
                        YNN_INVALID_VALUE_ID, &max_id, YNN_NODE_FLAG_KEEP_DIMS),
      ynn_status_success);
  uint32_t sub_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      ynn_define_binary(g, ynn_binary_subtract, scores_id, max_id, &sub_id, 0),
      ynn_status_success);
  uint32_t exp_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(ynn_define_unary(g, ynn_unary_exp, sub_id, &exp_id, 0),
            ynn_status_success);
  uint32_t sum_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      ynn_define_reduce(g, ynn_reduce_sum, 1, last_axis, exp_id,
                        YNN_INVALID_VALUE_ID, &sum_id, YNN_NODE_FLAG_KEEP_DIMS),
      ynn_status_success);
  uint32_t probs_id = YNN_INVALID_VALUE_ID;
  ASSERT_EQ(
      ynn_define_binary(g, ynn_binary_divide, exp_id, sum_id, &probs_id, 0),
      ynn_status_success);
  uint32_t o_id = out_id;
  ASSERT_EQ(ynn_define_dot(g, 1, probs_id, v_id, YNN_INVALID_VALUE_ID, &o_id,
                           /*flags=*/0),
            ynn_status_success);

  MakeRuntime(g);

  Tensor<float> q({1, 1, seq, head});
  Tensor<float> k({1, 1, seq, head});
  Tensor<float> v({1, 1, seq, head});
  Tensor<float> out({1, 1, seq, head});
  q.fill(0.01f);
  k.fill(0.01f);
  for (size_t i = 0; i < seq; ++i) {
    for (size_t d = 0; d < head; ++d) {
      v({0, 0, i, d}) = static_cast<float>(i);
    }
  }
  SetupExternalTensor(q_id, q.data());
  SetupExternalTensor(k_id, k.data());
  SetupExternalTensor(v_id, v.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();

  EXPECT_LT(max_allocation_size_, seq * seq * sizeof(float));
  const float expected = 0.5f * static_cast<float>(seq - 1);
  for (size_t i : {size_t{0}, size_t{63}, size_t{512}, seq - 1}) {
    ASSERT_NEAR(out({0, 0, i, 0}), expected, 1e-2f) << i;
  }
}

// Chained FFN dots (`up` -> elementwise -> `down`) share `m` with
// `step_priority::preferred`. Reconciling `preferred + preferred` with `max`
// keeps `up`'s larger `m` tile instead of collapsing to `down`'s smaller
// L2-limited `m` tile and re-streaming `up`'s static weights.
TEST_F(LoopFusionTest, ChainedFfnDotsKeepLargerPreferredStep) {
  const size_t m = 128, d_in = 64, hidden = 6144, d_out = 256;
  const uint32_t x_id = 0, out_id = 1, w_up_id = 2, w_down_id = 3;
  uint32_t up_id = YNN_INVALID_VALUE_ID;
  uint32_t act_id = YNN_INVALID_VALUE_ID;

  Tensor<float> w_up({d_in, hidden});
  Tensor<float> w_down({hidden, d_out});
  w_up.fill(0.01f);
  w_down.fill(0.01f);

  SubgraphBuilder subgraph(4);
  subgraph.AddInput(type_of<float>(), {m, d_in}, x_id)
      .AddOutput(type_of<float>(), {m, d_out}, out_id)
      .AddTensor(w_up, w_up_id)
      .AddTensor(w_down, w_down_id)
      .AddTensor(type_of<float>(), {m, hidden}, up_id)
      .AddTensor(type_of<float>(), {m, hidden}, act_id);
  subgraph.AddDot(1, x_id, w_up_id, YNN_INVALID_VALUE_ID, up_id)
      .AddUnary(ynn_unary_negate, up_id, act_id)
      .AddDot(1, act_id, w_down_id, YNN_INVALID_VALUE_ID, out_id);

  MakeRuntime(subgraph.GetSubgraph());

  Tensor<float> x({m, d_in});
  Tensor<float> out({m, d_out});
  x.fill(1.0f);
  SetupExternalTensor(x_id, x.data());
  SetupExternalTensor(out_id, out.data());
  RunPipeline();

  // `down` wants a small L2-limited `m` tile (16) while `up` wants a larger
  // `m` tile (>= 64) to amortize its static weights; the reconciled loop must
  // keep the larger tile rather than collapsing to 16 rows.
  EXPECT_GE(max_allocation_size_, 64 * hidden * sizeof(float));
  const float expected = -static_cast<float>(d_in) * 0.01f * hidden * 0.01f;
  ASSERT_NEAR(out({0, 0}), expected, 1e-2f);
  ASSERT_NEAR(out({m - 1, d_out - 1}), expected, 1e-2f);
}

// When a downstream `down` dot splits its large reduction `k`, an upstream `up`
// dot with static weights (`m` preferred outer, `n` required inner, large `k`)
// must not reorder `n` ahead of `m` to fuse into `down`'s serial `k` loop and
// shrink `down`'s `k` step to `up`'s `block_n`.
TEST_F(LoopFusionTest, SplitKDownDotDoesNotFuseUpNIntoSerialK) {
  const size_t m = 128, d_in = 320, hidden = 8192, d_out = 64;
  const uint32_t x_id = 0, out_id = 1, w_up_id = 2, w_down_id = 3;
  uint32_t up_id = YNN_INVALID_VALUE_ID;
  uint32_t act_id = YNN_INVALID_VALUE_ID;

  Tensor<float> w_up({d_in, hidden});
  Tensor<float> w_down({hidden, d_out});
  w_up.fill(0.01f);
  w_down.fill(0.01f);

  SubgraphBuilder subgraph(4);
  subgraph.AddInput(type_of<float>(), {m, d_in}, x_id)
      .AddOutput(type_of<float>(), {m, d_out}, out_id)
      .AddTensor(w_up, w_up_id)
      .AddTensor(w_down, w_down_id)
      .AddTensor(type_of<float>(), {m, hidden}, up_id)
      .AddTensor(type_of<float>(), {m, hidden}, act_id);
  subgraph.AddDot(1, x_id, w_up_id, YNN_INVALID_VALUE_ID, up_id)
      .AddUnary(ynn_unary_negate, up_id, act_id)
      .AddDot(1, act_id, w_down_id, YNN_INVALID_VALUE_ID, out_id);

  TestScheduler scheduler(3);
  Runtime runtime(subgraph.GetSubgraph(), &scheduler,
                  YNN_FLAG_ENABLE_SLINKY_TRACE);

  std::atomic<size_t> k_iters = 0;
  runtime.get()->eval_config.trace_begin =
      [&](const char* name) -> slinky::index_t {
    if (name != nullptr) {
      const std::string_view sv(name);
      if (sv.find("loop k") != std::string_view::npos &&
          sv.find("iteration") != std::string_view::npos) {
        ++k_iters;
      }
    }
    return 0;
  };

  Tensor<float> x({m, d_in});
  Tensor<float> out({m, d_out});
  x.fill(1.0f);
  runtime.SetupExternalTensor(x.data(), x_id)
      .SetupExternalTensor(out.data(), out_id)
      .ReshapeRuntime()
      .InvokeRuntime();
  ASSERT_EQ(runtime.Status(), ynn_status_success);

  // `down`'s `k` loop runs ~2 iterations (`8192 / 4096`), not 128 (`8192 /
  // 64`).
  EXPECT_GT(k_iters.load(), 0u);
  EXPECT_LE(k_iters.load(), 16u);
  const float expected = -static_cast<float>(d_in) * 0.01f * hidden * 0.01f;
  ASSERT_NEAR(out({0, 0}), expected, 1e-1f);
  ASSERT_NEAR(out({m - 1, d_out - 1}), expected, 1e-1f);
}

// A blockwise-quantized dot in decode (m = 1) has a small per-block k (32) and
// reduces across num_blocks in a batch dimension. Its N split must account for
// the reduced batch work so N is still parallelized across threads, both when
// reduced via `reduce` and when fused into `multiply_reduce`.
TEST_F(LoopFusionTest, BlockwiseDotDecodeIsParallel) {
  const size_t num_blocks = 64, m = 1, block_size = 32, n = 1024;
  Tensor<int8_t> b({num_blocks, block_size, n});
  b.fill(1);
  Tensor<float> scale({num_blocks, 1, n});
  scale.fill(0.5f);

  for (uint32_t flags : {0u, static_cast<uint32_t>(YNN_FLAG_FAST_MATH)}) {
    SCOPED_TRACE(flags);
    const uint32_t a_id = 0, b_id = 1, scale_id = 2, out_id = 3;
    uint32_t dot_id = YNN_INVALID_VALUE_ID;
    uint32_t dot_f32_id = YNN_INVALID_VALUE_ID;
    uint32_t scaled_id = YNN_INVALID_VALUE_ID;
    SubgraphBuilder subgraph(4, flags);
    subgraph.AddInput(type_of<int8_t>(), {num_blocks, m, block_size}, a_id)
        .AddTensor(b, b_id)
        .AddTensor(scale, scale_id)
        .AddOutput(type_of<float>(), {m, n}, out_id)
        .AddTensor(type_of<int32_t>(), {num_blocks, m, n}, dot_id)
        .AddTensor(type_of<float>(), {num_blocks, m, n}, dot_f32_id)
        .AddTensor(type_of<float>(), {num_blocks, m, n}, scaled_id)
        .AddDot(1, a_id, b_id, YNN_INVALID_VALUE_ID, dot_id)
        .AddUnary(ynn_unary_convert, dot_id, dot_f32_id)
        .AddBinary(ynn_binary_multiply, dot_f32_id, scale_id, scaled_id)
        .AddReduce(ynn_reduce_sum, /*axes=*/{0}, scaled_id,
                   YNN_INVALID_VALUE_ID, out_id);

    MakeRuntime(subgraph.GetSubgraph());

    Tensor<int8_t> a({num_blocks, m, block_size});
    Tensor<float> out({m, n});
    a.fill(1);
    SetupExternalTensor(a_id, a.data());
    SetupExternalTensor(out_id, out.data());

    LoopRecordingThreadPool thread_pool(runtime_->eval_config.thread_pool);
    runtime_->eval_config.thread_pool = &thread_pool;
    RunPipeline();
    runtime_->eval_config.thread_pool = thread_pool.impl();

    const float expected = static_cast<float>(num_blocks * block_size) * 0.5f;
    ASSERT_EQ(out({0, 0}), expected);
    ASSERT_EQ(out({0, n - 1}), expected);
#if !defined(YNN_ARCH_WASM_SIMD128)
    EXPECT_GE(thread_pool.max_iterations(), 4u);
#endif  // !YNN_ARCH_WASM_SIMD128
  }
}

}  // namespace
}  // namespace ynn
