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

#include "litert/tensor/runners/xnnpack/runner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "include/xnnpack.h"
#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/tensor/backends/common_nnpack/graph.h"
#include "litert/tensor/backends/xnnpack/conversion.h"
#include "litert/tensor/backends/xnnpack/graph.h"
#include "litert/tensor/backends/xnnpack/utils.h"
#include "litert/tensor/buffer.h"
#include "litert/tensor/runners/common_nnpack/runner.h"
#include "litert/tensor/tensor.h"
#include "litert/tensor/utils/macros.h"
#include <pthreadpool.h>

namespace litert::tensor {

namespace xnnpack_runner_internal {

std::optional<ProfileStepRange> ParseProfileStepRange(absl::string_view spec) {
  constexpr size_t kOpenEnded = std::numeric_limits<size_t>::max();
  spec = absl::StripAsciiWhitespace(spec);
  if (spec.empty()) return std::nullopt;
  if (absl::EqualsIgnoreCase(spec, "all")) {
    return ProfileStepRange{.first = 1, .last = kOpenEnded};
  }
  const size_t dash = spec.find('-');
  const absl::string_view first_str = spec.substr(0, dash);
  size_t first = 0;
  if (!absl::SimpleAtoi(first_str, &first) || first == 0) return std::nullopt;
  if (dash == absl::string_view::npos) {
    return ProfileStepRange{.first = first, .last = first};
  }
  const absl::string_view last_str = spec.substr(dash + 1);
  if (last_str.empty()) {
    return ProfileStepRange{.first = first, .last = kOpenEnded};
  }
  size_t last = 0;
  if (!absl::SimpleAtoi(last_str, &last) || last < first) return std::nullopt;
  return ProfileStepRange{.first = first, .last = last};
}

}  // namespace xnnpack_runner_internal

namespace {

using ::litert::tensor::xnnpack_runner_internal::ParseProfileStepRange;
using ::litert::tensor::xnnpack_runner_internal::ProfileStepRange;

// `LRT_XNN_PROFILE=1` logs a per-operator time summary of the runtime
// invocations selected by `LRT_XNN_PROFILE_STEP` (default: the first one only).
// Both variables are read once.
bool IsXnnProfilingEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("LRT_XNN_PROFILE");
    return env != nullptr && env[0] == '1';
  }();
  return enabled;
}

const ProfileStepRange& XnnProfileSteps() {
  static const ProfileStepRange steps = [] {
    const char* env = std::getenv("LRT_XNN_PROFILE_STEP");
    if (env == nullptr || env[0] == '\0') return ProfileStepRange{};
    const std::optional<ProfileStepRange> parsed = ParseProfileStepRange(env);
    if (!parsed.has_value()) {
      ABSL_LOG(WARNING) << "Ignoring malformed LRT_XNN_PROFILE_STEP='" << env
                        << "' (expected N, N-M, N-, or all); profiling "
                           "invocation 1 only.";
      return ProfileStepRange{};
    }
    return *parsed;
  }();
  return steps;
}

void PrintXnnProfileSummary(xnn_runtime_t rt, size_t invocation) {
  size_t num_ops = 0;
  size_t required = 0;
  if (xnn_get_runtime_profiling_info(rt, xnn_profile_info_num_operators,
                                     sizeof(num_ops), &num_ops,
                                     &required) != xnn_status_success ||
      num_ops == 0) {
    return;
  }
  std::vector<uint64_t> timings(num_ops, 0);
  if (xnn_get_runtime_profiling_info(rt, xnn_profile_info_operator_timing,
                                     timings.size() * sizeof(uint64_t),
                                     timings.data(),
                                     &required) != xnn_status_success) {
    return;
  }
  size_t names_size = 0;
  xnn_get_runtime_profiling_info(rt, xnn_profile_info_operator_name, 0, nullptr,
                                 &names_size);
  std::vector<char> names_buf(names_size, 0);
  if (xnn_get_runtime_profiling_info(rt, xnn_profile_info_operator_name,
                                     names_buf.size(), names_buf.data(),
                                     &required) != xnn_status_success) {
    return;
  }
  struct OperatorStats {
    size_t count = 0;
    uint64_t total_us = 0;
  };
  // The names point into `names_buf`, which outlives both containers.
  absl::flat_hash_map<absl::string_view, OperatorStats> by_name;
  uint64_t total_us = 0;
  const char* name_ptr = names_buf.data();
  for (size_t i = 0; i < num_ops; ++i) {
    const absl::string_view name(name_ptr);
    name_ptr += name.size() + 1;
    OperatorStats& stats = by_name[name];
    stats.count += 1;
    stats.total_us += timings[i];
    total_us += timings[i];
  }
  std::vector<std::pair<absl::string_view, OperatorStats>> sorted(
      by_name.begin(), by_name.end());
  absl::c_sort(sorted, [](const auto& a, const auto& b) {
    return a.second.total_us > b.second.total_us;
  });
  std::string summary = absl::StrFormat(
      "XNNPACK profile (invocation %zu, %zu ops, total %.3f ms):", invocation,
      num_ops, total_us / 1000.0);
  for (const auto& [name, stats] : sorted) {
    absl::StrAppendFormat(
        &summary,
        "\n  %-52s count=%4zu  total=%8.3f ms (%5.1f%%)  avg=%6.1f us", name,
        stats.count, stats.total_us / 1000.0,
        total_us > 0 ? (100.0 * stats.total_us / total_us) : 0.0,
        static_cast<double>(stats.total_us) / stats.count);
  }
  ABSL_LOG(INFO) << summary;
}

void MaterializeLazyBuffersInParallel(
    const std::vector<std::shared_ptr<LazyCpuBuffer>>& buffers,
    size_t num_threads) {
  if (buffers.empty()) {
    return;
  }
  if (buffers.size() == 1) {
    if (num_threads <= 1) {
      LazyCpuBuffer::ScopedSuppressInnerParallelism guard;
      (void)buffers[0]->Lock();
    } else {
      (void)buffers[0]->Lock();
    }
    return;
  }
  const size_t workers =
      std::min<size_t>(std::max<size_t>(num_threads, 1), buffers.size());
  if (workers <= 1) {
    LazyCpuBuffer::ScopedSuppressInnerParallelism guard;
    for (const std::shared_ptr<LazyCpuBuffer>& buf : buffers) {
      (void)buf->Lock();
    }
    return;
  }
  std::atomic<size_t> next_index{0};
  const auto worker_fn = [&]() {
    LazyCpuBuffer::ScopedSuppressInnerParallelism guard;
    while (true) {
      const size_t idx = next_index.fetch_add(1, std::memory_order_relaxed);
      if (idx >= buffers.size()) {
        break;
      }
      (void)buffers[idx]->Lock();
    }
  };
  std::vector<std::thread> threads;
  threads.reserve(workers - 1);
  for (size_t t = 1; t < workers; ++t) {
    threads.emplace_back(worker_fn);
  }
  worker_fn();
  for (std::thread& thread : threads) {
    thread.join();
  }
}

// Returns a lookup that forwards to `*lookup`, or a null one if `lookup` is
// null, so that a graph and its rebuild share one move-only lookup.
XnnPrepackedWeightLookup ForwardPrepackedWeightLookup(
    const std::shared_ptr<XnnPrepackedWeightLookup>& lookup) {
  if (lookup == nullptr) {
    return nullptr;
  }
  return [lookup](const XnnPrepackedWeightQuery& query) {
    return (*lookup)(query);
  };
}

}  // namespace

// Wraps an underlying `xnn_weights_cache_provider` during `CreateRuntime()` to
// detect cache misses on deferred `LazyCpuBuffer::IdentityToken()` pointers. On
// a miss, `reserve_space` returns `nullptr` so XNNPACK aborts operator creation
// cleanly before dereferencing the unmaterialized token, allowing
// `CreateRuntime()` to materialize the weights in parallel and rebuild once.
struct XnnpackRunner::LazyWeightsCacheProxy {
  LazyWeightsCacheProxy(xnn_weights_cache_t underlying_cache,
                        absl::flat_hash_set<const void*> tokens)
      : underlying(underlying_cache), deferred_tokens(std::move(tokens)) {
    provider.context = this;
    provider.look_up = &LookUp;
    provider.reserve_space = &ReserveSpace;
    provider.look_up_or_insert = &LookUpOrInsert;
    provider.is_finalized = &IsFinalized;
    provider.offset_to_addr = &OffsetToAddr;
    provider.delete_cache = &DeleteCache;
    provider.alias_data = &AliasData;
  }

  // Not copyable or movable: `provider.context` points to this object.
  LazyWeightsCacheProxy(const LazyWeightsCacheProxy&) = delete;
  LazyWeightsCacheProxy& operator=(const LazyWeightsCacheProxy&) = delete;

  static size_t LookUp(void* context,
                       const xnn_weights_cache_look_up_key* cache_key) {
    auto* self = static_cast<LazyWeightsCacheProxy*>(context);
    const size_t offset =
        self->underlying->look_up(self->underlying->context, cache_key);
    if (offset == SIZE_MAX && cache_key != nullptr) {
      if ((cache_key->kernel != nullptr &&
           self->deferred_tokens.contains(cache_key->kernel)) ||
          (cache_key->bias != nullptr &&
           self->deferred_tokens.contains(cache_key->bias))) {
        self->miss_on_deferred = true;
      }
    }
    return offset;
  }

  static void* ReserveSpace(void* context, size_t n) {
    auto* self = static_cast<LazyWeightsCacheProxy*>(context);
    if (self->miss_on_deferred) {
      return nullptr;
    }
    return self->underlying->reserve_space(self->underlying->context, n);
  }

  static size_t LookUpOrInsert(void* context,
                               const xnn_weights_cache_look_up_key* cache_key,
                               void* ptr, size_t size) {
    auto* self = static_cast<LazyWeightsCacheProxy*>(context);
    return self->underlying->look_up_or_insert(self->underlying->context,
                                               cache_key, ptr, size);
  }

  static bool IsFinalized(void* context) {
    auto* self = static_cast<LazyWeightsCacheProxy*>(context);
    return self->underlying->is_finalized(self->underlying->context);
  }

  static void* OffsetToAddr(void* context, size_t offset) {
    auto* self = static_cast<LazyWeightsCacheProxy*>(context);
    return self->underlying->offset_to_addr(self->underlying->context, offset);
  }

  static enum xnn_status DeleteCache(void* context) {
    auto* self = static_cast<LazyWeightsCacheProxy*>(context);
    return self->underlying->delete_cache(self->underlying->context);
  }

  static enum xnn_status AliasData(void* context, void* alias, void* original) {
    auto* self = static_cast<LazyWeightsCacheProxy*>(context);
    if (self->underlying->alias_data == nullptr) {
      return xnn_status_success;
    }
    return self->underlying->alias_data(self->underlying->context, alias,
                                        original);
  }

  xnn_weights_cache_t underlying = nullptr;
  absl::flat_hash_set<const void*> deferred_tokens;
  bool miss_on_deferred = false;
  xnn_weights_cache_provider provider{};
};

absl::StatusOr<XnnpackRunner> XnnpackRunner::Create(
    std::vector<TensorHandle> outputs, XnnpackBuildOptions options) {
  std::shared_ptr<XnnPrepackedWeightLookup> lookup;
  if (options.prepacked_weight_lookup != nullptr) {
    lookup = std::make_shared<XnnPrepackedWeightLookup>(
        std::move(options.prepacked_weight_lookup));
    options.prepacked_weight_lookup = ForwardPrepackedWeightLookup(lookup);
  }
  options.defer_lazy_packed_weights = true;
  LRT_TENSOR_ASSIGN_OR_RETURN(std::unique_ptr<XnnpackGraph> graph,
                              BuildXnnpackGraph(outputs, std::move(options)));
  const bool has_deferred_lazy_values = graph->HasDeferredLazyValues();
  XnnpackRunner runner(std::move(graph));
  if (has_deferred_lazy_values) {
    runner.deferred_outputs_ = std::move(outputs);
    runner.deferred_prepacked_weight_lookup_ = std::move(lookup);
  }
  return runner;
}

XnnpackRunner::XnnpackRunner(std::unique_ptr<XnnpackGraph> graph)
    : NnpackRunner(std::move(graph)) {}

XnnpackRunner::~XnnpackRunner() {
  // Destroy `runtime_` before `threadpool_` because XNNPACK retains a raw
  // pointer to `threadpool_` inside the runtime, and before
  // `weights_cache_proxy_`, which its operators may reference.
  runtime_.reset();
  weights_cache_proxy_.reset();
  if (owns_threadpool_ && threadpool_ != nullptr) {
    pthreadpool_destroy(threadpool_);
  }
}

XnnpackRunner::XnnpackRunner(XnnpackRunner&& other) noexcept
    : NnpackRunner(std::move(other)),
      weights_cache_proxy_(std::move(other.weights_cache_proxy_)),
      runtime_(std::move(other.runtime_)),
      weights_cache_(other.weights_cache_),
      expect_weight_cache_hit_(other.expect_weight_cache_hit_),
      workspace_(other.workspace_),
      threadpool_(std::exchange(other.threadpool_, nullptr)),
      owns_threadpool_(std::exchange(other.owns_threadpool_, false)),
      borrowed_active_threads_(
          std::exchange(other.borrowed_active_threads_, 0)),
      deferred_outputs_(std::move(other.deferred_outputs_)),
      deferred_prepacked_weight_lookup_(
          std::move(other.deferred_prepacked_weight_lookup_)),
      setup_dirty_(other.setup_dirty_),
      last_externals_(std::move(other.last_externals_)),
      scratch_externals_(std::move(other.scratch_externals_)),
      setup_count_(other.setup_count_),
      num_invocations_(other.num_invocations_) {}

XnnpackRunner& XnnpackRunner::operator=(XnnpackRunner&& other) noexcept {
  if (this != &other) {
    // Destroy the current runtime before destroying an owned threadpool.
    runtime_.reset();
    weights_cache_proxy_.reset();
    if (owns_threadpool_ && threadpool_ != nullptr) {
      pthreadpool_destroy(threadpool_);
    }
    NnpackRunner::operator=(std::move(other));
    weights_cache_proxy_ = std::move(other.weights_cache_proxy_);
    runtime_ = std::move(other.runtime_);
    weights_cache_ = other.weights_cache_;
    expect_weight_cache_hit_ = other.expect_weight_cache_hit_;
    workspace_ = other.workspace_;
    threadpool_ = std::exchange(other.threadpool_, nullptr);
    owns_threadpool_ = std::exchange(other.owns_threadpool_, false);
    borrowed_active_threads_ = std::exchange(other.borrowed_active_threads_, 0);
    deferred_outputs_ = std::move(other.deferred_outputs_);
    deferred_prepacked_weight_lookup_ =
        std::move(other.deferred_prepacked_weight_lookup_);
    setup_dirty_ = other.setup_dirty_;
    last_externals_ = std::move(other.last_externals_);
    scratch_externals_ = std::move(other.scratch_externals_);
    setup_count_ = other.setup_count_;
    num_invocations_ = other.num_invocations_;
  }
  return *this;
}

absl::Status XnnpackRunner::MaterializeDeferredWeightsAndRebuild() {
  if (deferred_outputs_.empty()) {
    return absl::FailedPreconditionError(
        "Cannot materialize deferred lazy weights without output handles.");
  }
  const auto& current_graph = static_cast<const XnnpackGraph&>(*graph_);
  absl::flat_hash_set<const LazyCpuBuffer*> seen;
  std::vector<std::shared_ptr<LazyCpuBuffer>> to_materialize;
  to_materialize.reserve(current_graph.deferred_lazy_values().size());
  for (const auto& [id, buf] : current_graph.deferred_lazy_values()) {
    if (buf != nullptr && !buf->IsMaterialized() &&
        seen.insert(buf.get()).second) {
      to_materialize.push_back(buf);
    }
  }
  MaterializeLazyBuffersInParallel(to_materialize, num_threads_);

  // Preserve any external input shapes mutated via `ReshapeInput` or
  // `SetInput(TensorHandle)` before `PrepareRuntime()`.
  absl::flat_hash_map<uint32_t, std::vector<int32_t>> saved_input_shapes;
  for (const NnpackValue& v : current_graph.values()) {
    if ((v.flags & FlagExternalInput()) != 0) {
      saved_input_shapes.emplace(v.id, v.info.shape);
    }
  }

  XnnpackBuildOptions options;
  options.prepacked_weight_lookup =
      ForwardPrepackedWeightLookup(deferred_prepacked_weight_lookup_);
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::unique_ptr<XnnpackGraph> rebuilt,
      BuildXnnpackGraph(deferred_outputs_, std::move(options)));
  for (NnpackValue& v : rebuilt->mutable_values()) {
    if ((v.flags & FlagExternalInput()) != 0) {
      if (auto it = saved_input_shapes.find(v.id);
          it != saved_input_shapes.end()) {
        v.info.shape = std::move(it->second);
      }
    }
  }
  graph_ = std::move(rebuilt);
  return absl::OkStatus();
}

void XnnpackRunner::SyncBorrowedThreadpoolCount() {
  if (!owns_threadpool_ && threadpool_ != nullptr &&
      borrowed_active_threads_ > 0 &&
      pthreadpool_get_threads_count(threadpool_) != borrowed_active_threads_) {
    // `pthreadpool_set_threads_count` clamps the count to the pool's size: keep
    // the clamped count so the pool is seen as in sync from now on and lazy
    // weight materialization doesn't use more threads than the pool has.
    borrowed_active_threads_ =
        pthreadpool_set_threads_count(threadpool_, borrowed_active_threads_);
    num_threads_ = std::min(num_threads_, borrowed_active_threads_);
  }
}

absl::Status XnnpackRunner::CreateRuntime() {
  SyncBorrowedThreadpoolCount();
  // Deferred lazy weights are only resolved by a weights cache that is
  // expected to hold them, and only if XNNPACK doesn't read them at runtime.
  bool probe_deferred_weights = false;
  if (static_cast<const XnnpackGraph&>(*graph_).HasDeferredLazyValues()) {
    const auto& deferring_graph = static_cast<const XnnpackGraph&>(*graph_);
    const bool any_deferred_runtime_read = absl::c_any_of(
        deferring_graph.deferred_lazy_values(), [&](const auto& entry) {
          return deferring_graph.IsRuntimeReadValue(entry.first);
        });
    if (weights_cache_ == nullptr || !expect_weight_cache_hit_ ||
        any_deferred_runtime_read) {
      LRT_TENSOR_RETURN_IF_ERROR(MaterializeDeferredWeightsAndRebuild());
    } else {
      probe_deferred_weights = true;
    }
  }

  std::vector<const void*> registered_aliases;
  struct AliasCleanup {
    xnn_weights_cache_t cache;
    std::vector<const void*>* aliases;
    void Release() {
      if (cache != nullptr && !aliases->empty()) {
        NotifyXnnWeightsCacheReleaseAliases(cache, *aliases);
        aliases->clear();
      }
    }
    ~AliasCleanup() { Release(); }
  } alias_cleanup{weights_cache_, &registered_aliases};
  const absl::Cleanup clear_pending_fingerprints = [this]() {
    if (weights_cache_ != nullptr) {
      ClearXnnWeightsCachePendingFingerprints(weights_cache_);
    }
  };
  // Registers the weight aliases and constant fingerprints of `graph` with the
  // weights cache. Runs again for the graph rebuilt after a deferred miss.
  const auto prepare_weights_cache =
      [&](const XnnpackGraph& graph) -> absl::Status {
    alias_cleanup.Release();
    if (weights_cache_ != nullptr) {
      registered_aliases.reserve(graph.weight_aliases().size());
      for (const auto& [alias, original] : graph.weight_aliases()) {
        LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(
            NotifyXnnWeightsCacheAcquireAlias(weights_cache_,
                                              const_cast<void*>(alias),
                                              const_cast<void*>(original)),
            "xnn_weights_cache_provider::alias_data"));
        registered_aliases.push_back(alias);
      }
    }
    if (weights_cache_ == nullptr &&
        absl::c_any_of(graph.constant_fingerprints(),
                       [](const XnnConstantFingerprint& fp) {
                         return fp.is_sentinel;
                       })) {
      return absl::FailedPreconditionError(
          "XnnpackRunner requires a weights cache when using prepacked "
          "sentinel weights.");
    }
    if (weights_cache_ != nullptr) {
      ClearXnnWeightsCachePendingFingerprints(weights_cache_);
      if (!graph.constant_fingerprints().empty()) {
        NotifyXnnWeightsCacheConstantFingerprints(
            weights_cache_, graph.constant_fingerprints());
      }
    }
    return absl::OkStatus();
  };

  const uint32_t flags = IsXnnProfilingEnabled() ? XNN_FLAG_BASIC_PROFILING : 0;
  xnn_runtime* raw_runtime = nullptr;
  std::unique_ptr<LazyWeightsCacheProxy> active_proxy;
  LRT_TENSOR_RETURN_IF_ERROR(
      prepare_weights_cache(static_cast<const XnnpackGraph&>(*graph_)));
  if (probe_deferred_weights) {
    const auto& deferring_graph = static_cast<XnnpackGraph&>(*graph_);
    absl::flat_hash_set<const void*> deferred_tokens;
    deferred_tokens.reserve(deferring_graph.deferred_lazy_values().size());
    for (const auto& [id, buf] : deferring_graph.deferred_lazy_values()) {
      if (buf != nullptr) {
        deferred_tokens.insert(buf->IdentityToken());
      }
    }
    auto proxy = std::make_unique<LazyWeightsCacheProxy>(
        weights_cache_, std::move(deferred_tokens));
    const xnn_status status = xnn_create_runtime_v4(
        deferring_graph.GetSubgraph(), &proxy->provider, workspace_,
        threadpool_, flags, &raw_runtime);
    if (status == xnn_status_success) {
      proxy->deferred_tokens.clear();
      active_proxy = std::move(proxy);
    } else if (proxy->miss_on_deferred) {
      // The cache misses a deferred weight: pack every weight from its data.
      proxy.reset();
      raw_runtime = nullptr;
      LRT_TENSOR_RETURN_IF_ERROR(MaterializeDeferredWeightsAndRebuild());
      LRT_TENSOR_RETURN_IF_ERROR(
          prepare_weights_cache(static_cast<const XnnpackGraph&>(*graph_)));
    } else {
      return XnnStatusToAbsl(status, "xnn_create_runtime_v4");
    }
  }
  auto& xnn_graph = static_cast<XnnpackGraph&>(*graph_);
  if (raw_runtime == nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(
        xnn_create_runtime_v4(xnn_graph.GetSubgraph(), weights_cache_,
                              workspace_, threadpool_, flags, &raw_runtime),
        "xnn_create_runtime_v4"));
  }
  runtime_.reset(raw_runtime);
  weights_cache_proxy_ = std::move(active_proxy);
  deferred_outputs_.clear();
  deferred_outputs_.shrink_to_fit();
  deferred_prepacked_weight_lookup_.reset();
  setup_dirty_ = true;
  last_externals_.clear();
  // Release derived-buffer aliases before freeing `biased_qb4w_buffers()` and
  // `cpu_fallback_refs()` below so a concurrently recycling allocator on
  // another prepack worker cannot reuse an address before its alias is erased.
  alias_cleanup.Release();
  // `xnn_create_runtime_v4` copies `subgraph->values` into `runtime->values`,
  // packs static `FullyConnected` weights into the runtime / weights cache, and
  // only consumes blockwise FP16/BF16 scale buffers while packing. Release the
  // subgraph, temporary scale copies, packed-only weight buffers, and internal
  // `tensor_index_` references so compiled passes do not pin multi-GB unpacked
  // host weights.
  xnn_graph.DeleteSubgraph();
  xnn_graph.constant_fingerprints().clear();
  xnn_graph.constant_fingerprints().shrink_to_fit();
  xnn_graph.fp16_buffers().clear();
  xnn_graph.fp16_buffers().shrink_to_fit();
  xnn_graph.bf16_scale_refs().clear();
  xnn_graph.bf16_scale_refs().shrink_to_fit();
  xnn_graph.cpu_fallback_refs().clear();
  xnn_graph.cpu_fallback_refs().shrink_to_fit();
  xnn_graph.weight_aliases().clear();
  xnn_graph.weight_aliases().shrink_to_fit();
  xnn_graph.ReleaseDequantizedBuffersNotReadAtRuntime();
  // Release the host data of the static values that XNNPACK doesn't read at
  // `xnn_setup_runtime_v2` / `xnn_invoke_runtime` (see
  // `XnnpackGraph::MarkRuntimeReadValue()`). Static constants read at runtime
  // (norm weights, scalars, prefill masks/RoPE, the weights of a fully
  // connected op with a dynamic bias) stay pinned even if `packed_only`.
  const uint32_t external_flags = FlagExternalInput() | FlagExternalOutput();
  absl::flat_hash_set<const Buffer*> retained_buffers;
  absl::flat_hash_set<uint32_t> packed_only_ids;
  for (NnpackValue& val : xnn_graph.mutable_values()) {
    const bool is_external = (val.flags & external_flags) != 0;
    if ((val.packed_only || !is_external) &&
        !xnn_graph.IsRuntimeReadValue(val.id)) {
      packed_only_ids.insert(val.id);
      val.data = LockedBufferSpan<const std::byte>::Empty();
      val.info.buffer.reset();
      val.info.quantization.reset();
    } else if (val.info.buffer != nullptr) {
      retained_buffers.insert(val.info.buffer.get());
    }
  }
  auto& biased_bufs = xnn_graph.biased_qb4w_buffers();
  biased_bufs.erase(
      std::remove_if(biased_bufs.begin(), biased_bufs.end(),
                     [&](const XnnpackGraph::BiasedQb4wBuffer& b) {
                       return packed_only_ids.contains(b.value_id);
                     }),
      biased_bufs.end());
  biased_bufs.shrink_to_fit();
  auto& keep_alive = xnn_graph.keep_alive_buffers();
  keep_alive.erase(
      std::remove_if(keep_alive.begin(), keep_alive.end(),
                     [&](const std::shared_ptr<Buffer>& buf) {
                       return buf == nullptr ||
                              !retained_buffers.contains(buf.get());
                     }),
      keep_alive.end());
  keep_alive.shrink_to_fit();
  const auto& values = xnn_graph.values();
  auto& tensor_index = xnn_graph.mutable_tensor_index();
  for (auto it = tensor_index.begin(); it != tensor_index.end();) {
    if (it->second >= values.size() || values[it->second].flags == 0) {
      tensor_index.erase(it++);
    } else {
      ++it;
    }
  }
  xnn_graph.mutable_external_outputs().clear();
  xnn_graph.ClearBuildMetadata();
  return absl::OkStatus();
}

absl::Status XnnpackRunner::SetExternalValueShape(
    uint32_t id, absl::Span<const size_t> dims) {
  return XnnStatusToAbsl(
      xnn_reshape_external_value(runtime_.get(), id, dims.size(),
                                 dims.empty() ? nullptr : dims.data()),
      "xnn_reshape_external_value");
}

absl::Status XnnpackRunner::ReshapeRuntime() {
  SyncBorrowedThreadpoolCount();
  setup_dirty_ = true;
  return XnnStatusToAbsl(xnn_reshape_runtime(runtime_.get()),
                         "xnn_reshape_runtime");
}

absl::Status XnnpackRunner::GetExternalValueShape(uint32_t id,
                                                  std::vector<size_t>& dims) {
  size_t num_dims = 0;
  std::array<size_t, XNN_MAX_TENSOR_DIMS> shape_arr{};
  LRT_TENSOR_RETURN_IF_ERROR(
      XnnStatusToAbsl(xnn_get_external_value_shape(runtime_.get(), id,
                                                   &num_dims, shape_arr.data()),
                      "xnn_get_external_value_shape"));
  dims.assign(shape_arr.begin(), shape_arr.begin() + num_dims);
  return absl::OkStatus();
}

absl::Status XnnpackRunner::SetupExternalValues(
    absl::Span<NnpackValue> values,
    const absl::flat_hash_map<uint32_t, std::shared_ptr<Buffer>>&
        external_buffers,
    std::vector<LockedBufferSpan<const std::byte>>& locks) {
  scratch_externals_.clear();
  scratch_externals_.reserve(values.size());
  locks.reserve(values.size());
  for (NnpackValue& value : values) {
    if (value.flags == 0) {
      continue;
    }
    auto it = external_buffers.find(value.id);
    if (it == external_buffers.end() || it->second == nullptr) {
      return absl::FailedPreconditionError(
          absl::StrFormat("External value %u missing host buffer", value.id));
    }
    LockedBufferSpan<const std::byte> lock = it->second->Lock();
    if (lock.data() == nullptr) {
      return absl::FailedPreconditionError(
          absl::StrFormat("External value %u could not be locked", value.id));
    }
    scratch_externals_.push_back(
        {.id = value.id, .data = const_cast<std::byte*>(lock.data())});
    locks.push_back(std::move(lock));
  }
  const bool same_externals =
      !setup_dirty_ && scratch_externals_.size() == last_externals_.size() &&
      std::equal(scratch_externals_.begin(), scratch_externals_.end(),
                 last_externals_.begin(),
                 [](const xnn_external_value& a, const xnn_external_value& b) {
                   return a.id == b.id && a.data == b.data;
                 });
  if (same_externals) {
    return absl::OkStatus();
  }
  // Mark dirty before setup: if `xnn_setup_runtime_v2` fails after partially
  // updating the runtime's external pointers, the next `Run()` must not skip
  // setup by matching the stale `last_externals_`.
  setup_dirty_ = true;
  LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(
      xnn_setup_runtime_v2(runtime_.get(), scratch_externals_.size(),
                           scratch_externals_.data()),
      "xnn_setup_runtime_v2"));
  last_externals_ = scratch_externals_;
  setup_dirty_ = false;
  ++setup_count_;
  return absl::OkStatus();
}

absl::Status XnnpackRunner::InvokeRuntime() {
  SyncBorrowedThreadpoolCount();
  LRT_TENSOR_RETURN_IF_ERROR(XnnStatusToAbsl(xnn_invoke_runtime(runtime_.get()),
                                             "xnn_invoke_runtime"));
  ++num_invocations_;
  if (IsXnnProfilingEnabled()) {
    const ProfileStepRange& steps = XnnProfileSteps();
    if (num_invocations_ >= steps.first && num_invocations_ <= steps.last) {
      PrintXnnProfileSummary(runtime_.get(), num_invocations_);
    }
  }
  return absl::OkStatus();
}

}  // namespace litert::tensor
