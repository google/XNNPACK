/* Copyright 2025 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef LITERT_TENSOR_RUNNERS_XNNPACK_RUNNER_H_
#define LITERT_TENSOR_RUNNERS_XNNPACK_RUNNER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "include/xnnpack.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/tensor/backends/common_nnpack/graph.h"
#include "litert/tensor/backends/xnnpack/conversion.h"
#include "litert/tensor/backends/xnnpack/graph.h"
#include "litert/tensor/runners/common_nnpack/runner.h"
#include "litert/tensor/tensor.h"
#include "litert/tensor/utils/macros.h"
#include <pthreadpool.h>

namespace litert::tensor {

namespace xnnpack_runner_internal {

// Inclusive, 1-based range of `Run()` invocations of a single runner whose
// per-operator XNNPACK timings are logged when `LRT_XNN_PROFILE=1`.
struct ProfileStepRange {
  size_t first = 1;
  size_t last = 1;
};

// Parses the `LRT_XNN_PROFILE_STEP` specification: `N` (invocation N only),
// `N-M` (N through M), `N-` (N onward), or `all`. Returns `std::nullopt` when
// `spec` is malformed (empty, non-numeric, zero, or `M < N`).
std::optional<ProfileStepRange> ParseProfileStepRange(absl::string_view spec);

}  // namespace xnnpack_runner_internal

// XnnpackRunner is a class that runs an XNNPACK graph.
//
// Profiling: set `LRT_XNN_PROFILE=1` to log a per-operator time summary of
// `Run()`. By default only each runner's first invocation (the cold run) is
// logged; set `LRT_XNN_PROFILE_STEP` to `N`, `N-M`, `N-`, or `all` to log warm
// invocations instead (for a decode pass, invocation N is decode step N). Both
// variables are read once per process.
class XnnpackRunner : public NnpackRunner {
 public:
  struct RuntimeDeleter {
    void operator()(::xnn_runtime* ptr) const {
      if (ptr) {
        xnn_delete_runtime(ptr);
      }
    }
  };
  using RuntimePtr = std::unique_ptr<::xnn_runtime, RuntimeDeleter>;

  // Builds the graph of `outputs`, deferring unmaterialized `LazyCpuBuffer`
  // packed weights (`XnnpackBuildOptions::defer_lazy_packed_weights`):
  // `CreateRuntime()` materializes them and rebuilds the graph if the weights
  // cache misses them.
  static absl::StatusOr<XnnpackRunner> Create(
      std::vector<TensorHandle> outputs, XnnpackBuildOptions options = {});

  explicit XnnpackRunner(std::unique_ptr<XnnpackGraph> graph);

  ~XnnpackRunner() override;

  XnnpackRunner(XnnpackRunner&& other) noexcept;

  XnnpackRunner& operator=(XnnpackRunner&& other) noexcept;

  absl::Status SetNumThreads(size_t num_threads) override {
    // Fails once the runtime exists, which keeps the pool below from being
    // destroyed while the runtime still uses it.
    LRT_TENSOR_RETURN_IF_ERROR(NnpackRunner::SetNumThreads(num_threads));
    if (owns_threadpool_ && threadpool_ != nullptr) {
      pthreadpool_destroy(threadpool_);
    }
    threadpool_ = nullptr;
    owns_threadpool_ = false;
    borrowed_active_threads_ = 0;
    if (num_threads > 1) {
      threadpool_ = pthreadpool_create(num_threads);
      owns_threadpool_ = threadpool_ != nullptr;
    }
    return absl::OkStatus();
  }

  // Attaches an externally owned `pthreadpool_t` (must outlive this runner) so
  // multiple compiled passes can share a single worker pool without thread
  // oversubscription.
  absl::Status SetThreadpool(pthreadpool_t threadpool) {
    const size_t num_threads =
        threadpool != nullptr ? pthreadpool_get_threads_count(threadpool) : 1;
    LRT_TENSOR_RETURN_IF_ERROR(NnpackRunner::SetNumThreads(num_threads));
    if (threadpool_ != nullptr && owns_threadpool_) {
      pthreadpool_destroy(threadpool_);
    }
    threadpool_ = threadpool;
    owns_threadpool_ = false;
    borrowed_active_threads_ = 0;
    return absl::OkStatus();
  }

  // Configures a caller-owned `pthreadpool_t` shared across runners. The caller
  // must keep `threadpool` alive until this runner is destroyed. When
  // `threadpool` is non-null, its active thread count is synchronized to
  // `active_threads` (or its current count when `active_threads == 0`),
  // clamped to the pool's size, before creating, reshaping and invoking the
  // runtime.
  // A null `threadpool` detaches any pool and runs single-threaded, ignoring
  // `active_threads`. Fails with `FailedPreconditionError` once the runtime is
  // prepared.
  //
  // Runners sharing a pool with different `active_threads` must not prepare,
  // reshape or run concurrently: each of them resizes the pool first.
  absl::Status SetBorrowedThreadpool(pthreadpool_t threadpool,
                                     size_t active_threads = 0) {
    const size_t effective_threads =
        threadpool == nullptr
            ? 1
            : (active_threads > 0 ? active_threads
                                  : pthreadpool_get_threads_count(threadpool));
    LRT_TENSOR_RETURN_IF_ERROR(NnpackRunner::SetNumThreads(effective_threads));
    if (owns_threadpool_ && threadpool_ != nullptr) {
      pthreadpool_destroy(threadpool_);
    }
    threadpool_ = threadpool;
    owns_threadpool_ = false;
    borrowed_active_threads_ = threadpool != nullptr ? effective_threads : 0;
    return absl::OkStatus();
  }

  // Configures the XNNPACK weight cache. When `expect_cache_hit` is true,
  // deferred `LazyCpuBuffer` packed weights are probed via their identity token
  // before materializing; pass false when building a fresh cache so deferred
  // weights are materialized in parallel immediately.
  void SetWeightsCache(xnn_weights_cache_t weights_cache,
                       bool expect_cache_hit = true) {
    weights_cache_ = weights_cache;
    expect_weight_cache_hit_ = expect_cache_hit;
  }

  void SetWorkspace(xnn_workspace_t workspace) { workspace_ = workspace; }

  xnn_weights_cache_t weights_cache() const { return weights_cache_; }
  xnn_workspace_t workspace() const { return workspace_; }
  pthreadpool_t threadpool() const { return threadpool_; }
  xnn_runtime_t runtime() const { return runtime_.get(); }
  // Number of `xnn_setup_runtime_v2` calls made by this runner (for testing).
  size_t setup_count() const { return setup_count_; }

 protected:
  uint32_t FlagExternalInput() const override {
    return XNN_VALUE_FLAG_EXTERNAL_INPUT;
  }
  uint32_t FlagExternalOutput() const override {
    return XNN_VALUE_FLAG_EXTERNAL_OUTPUT;
  }

  void OnShapesChanged() override { setup_dirty_ = true; }
  void OnExternalBuffersMutated() override { setup_dirty_ = true; }

  absl::Status CreateRuntime() override;
  absl::Status SetExternalValueShape(uint32_t id,
                                     absl::Span<const size_t> dims) override;
  absl::Status ReshapeRuntime() override;
  absl::Status GetExternalValueShape(uint32_t id,
                                     std::vector<size_t>& dims) override;
  absl::Status SetupExternalValues(
      absl::Span<NnpackValue> values,
      const absl::flat_hash_map<uint32_t, std::shared_ptr<Buffer>>&
          external_buffers,
      std::vector<LockedBufferSpan<const std::byte>>& locks) override;
  absl::Status InvokeRuntime() override;

 private:
  struct LazyWeightsCacheProxy;

  // Materializes the deferred lazy weights of `graph_` and rebuilds it without
  // deferral.
  absl::Status MaterializeDeferredWeightsAndRebuild();

  void SyncBorrowedThreadpoolCount();

  // Must outlive `runtime_` because operators retain a pointer to the
  // `xnn_weights_cache_provider` passed to `xnn_create_runtime_v4`.
  std::unique_ptr<LazyWeightsCacheProxy> weights_cache_proxy_;
  RuntimePtr runtime_ = nullptr;
  xnn_weights_cache_t weights_cache_ = nullptr;
  bool expect_weight_cache_hit_ = true;
  xnn_workspace_t workspace_ = nullptr;
  pthreadpool_t threadpool_ = nullptr;
  bool owns_threadpool_ = false;
  size_t borrowed_active_threads_ = 0;
  // Retained only while `graph_` holds deferred `LazyCpuBuffer` packed weights,
  // allowing `CreateRuntime()` to materialize and rebuild on a cache miss;
  // always cleared once the runtime is created.
  std::vector<TensorHandle> deferred_outputs_;
  // The `XnnpackBuildOptions::prepacked_weight_lookup` of the graph, shared
  // with the rebuild of `deferred_outputs_`.
  std::shared_ptr<XnnPrepackedWeightLookup> deferred_prepacked_weight_lookup_;
  bool setup_dirty_ = true;
  std::vector<xnn_external_value> last_externals_;
  std::vector<xnn_external_value> scratch_externals_;
  size_t setup_count_ = 0;
  // Number of completed `InvokeRuntime()` calls, used to select which
  // invocations `LRT_XNN_PROFILE_STEP` logs.
  size_t num_invocations_ = 0;
};

}  // namespace litert::tensor

#endif  // LITERT_TENSOR_RUNNERS_XNNPACK_RUNNER_H_
