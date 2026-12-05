// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/kernels/dot/dot.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "ynnpack/base/arch.h"
#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/base.h"
#include "ynnpack/base/log.h"
#include "ynnpack/base/span.h"
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/kernels/dot/cost_model/cost_model.h"
#include "ynnpack/kernels/dot/pack.h"
#include "ynnpack/kernels/dot/schedule.h"
#include "ynnpack/kernels/ternary/ternary.h"
#include "ynnpack/kernels/unary/unary.h"
#include "ynnpack/subgraph/copy.h"
#include "ynnpack/subgraph/dot.h"
#include "ynnpack/subgraph/elementwise.h"
#include "ynnpack/subgraph/runtime.h"
#include "ynnpack/subgraph/slinky.h"
#include "ynnpack/subgraph/static_transpose.h"
#include "ynnpack/subgraph/subgraph.h"
#include "ynnpack/subgraph/utils.h"
#include "slinky/base/arithmetic.h"
#include "slinky/base/thread_pool.h"
#include "slinky/builder/pipeline.h"
#include "slinky/builder/simplify.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/stmt.h"

using slinky::index_t;

namespace ynn {

bool prefer_uint8_dot(ynn_type b_type) {
  if (!type_is_integral(b_type)) {
    return false;
  }

  const dot_cost_models& cost_models = get_dot_cost_models();

  // Get the kernels we would use for both int8 and uint8.
  dot_kernel int8 =
      get_dot_kernel({ynn_type_int8, b_type, ynn_type_int32}, cost_models);
  dot_kernel uint8 =
      get_dot_kernel({ynn_type_uint8, b_type, ynn_type_int32}, cost_models);
  if (!uint8.kernel || !uint8.cost_model) {
    return false;
  }
  if (!int8.kernel || !int8.cost_model) {
    return true;
  }

  // Find a size that is a common multiple of both kernels.
  const size_t m = int8.block_m * uint8.block_m;
  const size_t n = int8.block_n * uint8.block_n;
  const size_t k = int8.block_k * uint8.block_k;
  // Estimate the cost of both kernels.
  const float uint8_cost = uint8.estimate_cost(m, n, k);
  const float int8_cost = int8.estimate_cost(m, n, k);
  return uint8_cost < int8_cost;
}

namespace {

bool is_layout_transform(const ynn_node& node) {
  return std::holds_alternative<ynn_node::copy>(node.op) ||
         std::holds_alternative<ynn_node::reshape>(node.op) ||
         std::holds_alternative<ynn_node::static_broadcast>(node.op) ||
         std::holds_alternative<ynn_node::static_slice>(node.op) ||
         std::holds_alternative<ynn_node::static_transpose>(node.op);
}

bool try_dynamic_quantization_rewrite(ynn_subgraph& subgraph,
                                      uint32_t input_a_id) {
  std::vector<uint32_t> path = {input_a_id};
  // This rewrite assumes that there are no other users of these values. We
  // can't check for that here, because we are in the middle of constructing the
  // graph. Even if there are no other users now, there might be users later.
  // We should be doing this kind of rewrite as part of `ynn_optimize_subgraph`,
  // to fix this problem.
  ynn_node* producer_a = subgraph.get_producer(input_a_id);
  while (producer_a && is_layout_transform(*producer_a)) {
    input_a_id = producer_a->inputs[0];
    path.push_back(input_a_id);
    producer_a = subgraph.get_producer(input_a_id);
  }
  if (!producer_a) return false;

  const ynn_node::ternary_elementwise* ternary =
      std::get_if<ynn_node::ternary_elementwise>(&producer_a->op);
  if (!ternary || ternary->op != ternary_op::quantize_int8) return false;

  uint32_t zp_id = producer_a->inputs[2];
  ynn_node* producer_zp = subgraph.get_producer(zp_id);
  if (!producer_zp) return false;

  auto* dq_op = std::get_if<ynn_node::dynamic_quantization>(&producer_zp->op);
  if (!dq_op) return false;

  uint32_t input_id = producer_a->inputs[0];
  const ynn_value& input = subgraph.value(input_id);
  const uint32_t required_flags =
      (subgraph.flags & YNN_FLAG_CONSISTENT_ARITHMETIC)
          ? ynn::ternary_flag::consistent_arithmetic
          : 0;
  const ynn::ternary_kernel_fn kernel = ynn::get_ternary_kernel(
      ternary_op::quantize_uint8, input.type, ynn_type_fp32, ynn_type_int32,
      ynn_type_uint8, required_flags);
  if (!kernel) return false;

  // This is a dynamic quantization. We can change it to produce uint8
  // instead of int8.
  uint32_t scale_id = producer_a->inputs[1];
  dq_op->output_zero_point = 128;
  for (uint32_t id : path) {
    subgraph.value(id).type = ynn_type_uint8;
  }
  ynn::define_ternary(subgraph, *producer_a, input_id, scale_id, zp_id,
                      input_a_id, ternary_op::quantize_uint8, kernel);
  return true;
}

bool try_requantize_rewrite(ynn_subgraph& subgraph, uint32_t& input_a_id,
                            uint32_t input_b_id, uint32_t& input_c_id,
                            uint32_t row_group_id, size_t num_k_dims) {
  uint32_t uint8_a_id = YNN_INVALID_VALUE_ID;
  ynn_status status = ynn_define_unary(&subgraph, ynn_unary_requantize_to_uint8,
                                       input_a_id, &uint8_a_id, 0);
  if (status != ynn_status_success) {
    YNN_LOG_ERROR() << "Failed to define requantize_to_uint8 for input A";
    return false;
  }

  // Compute sum(b) as dot(1, b), which is much faster than a reduction over
  // the (non-innermost) k dimensions of b. The result has a broadcast m
  // dimension.
  uint32_t one_id = subgraph.get_scalar_value_id<uint8_t>(1);
  uint32_t sum_b_expanded_id = YNN_INVALID_VALUE_ID;
  status = ynn_define_dot(&subgraph, num_k_dims, one_id, input_b_id,
                          YNN_INVALID_VALUE_ID, &sum_b_expanded_id, 0);
  if (status != ynn_status_success) {
    YNN_LOG_ERROR() << "Failed to define sum of B in uint8 rewrite";
    return false;
  }

  // 4. Multiply sum_b by 128 (or -128) and adjust input_c_id.
  if (row_group_id != YNN_INVALID_VALUE_ID) {
    int32_t slice_axis = -2;
    int64_t slice_begin = 0;
    uint32_t sum_b_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_static_slice(&subgraph, 1, &slice_axis, &slice_begin,
                                     nullptr, nullptr, sum_b_expanded_id,
                                     &sum_b_id, YNN_NODE_FLAG_SLICE_DIMS);
    if (status != ynn_status_success) {
      YNN_LOG_ERROR() << "Failed to slice sum_b in uint8 rewrite";
      return false;
    }
    const int32_t scale = input_c_id == YNN_INVALID_VALUE_ID ? -128 : 128;
    uint32_t scale_id = subgraph.get_scalar_value_id<int32_t>(scale);
    uint32_t scaled_sum_b_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_binary(&subgraph, ynn_binary_multiply, sum_b_id,
                               scale_id, &scaled_sum_b_id, 0);
    if (status != ynn_status_success) {
      YNN_LOG_ERROR() << "Failed to multiply sum_b by " << scale;
      return false;
    }
    int32_t bcast_axis = -1;
    uint32_t rg_bcast_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_broadcast(&subgraph, 1, &bcast_axis, row_group_id,
                                  &rg_bcast_id, 0);
    if (status != ynn_status_success) {
      YNN_LOG_ERROR() << "Failed to broadcast row_group in uint8 rewrite";
      return false;
    }
    int32_t gather_axis = -2;
    uint32_t gathered_id = YNN_INVALID_VALUE_ID;
    status = ynn_define_gather(&subgraph, 1, &gather_axis, YNN_UNKNOWN_RANK,
                               scaled_sum_b_id, rg_bcast_id, &gathered_id, 0);
    if (status != ynn_status_success) {
      YNN_LOG_ERROR() << "Failed to gather sum_b in uint8 rewrite";
      return false;
    }
    if (input_c_id == YNN_INVALID_VALUE_ID) {
      input_c_id = gathered_id;
    } else {
      uint32_t new_c_id = YNN_INVALID_VALUE_ID;
      status = ynn_define_binary(&subgraph, ynn_binary_subtract, input_c_id,
                                 gathered_id, &new_c_id, 0);
      if (status != ynn_status_success) {
        YNN_LOG_ERROR() << "Failed to subtract gathered sum_b from input_c";
        return false;
      }
      input_c_id = new_c_id;
    }
  } else {
    if (input_c_id == YNN_INVALID_VALUE_ID) {
      uint32_t c_neg128_id = subgraph.get_scalar_value_id<int32_t>(-128);
      uint32_t new_c_id = YNN_INVALID_VALUE_ID;
      status = ynn_define_binary(&subgraph, ynn_binary_multiply,
                                 sum_b_expanded_id, c_neg128_id, &new_c_id, 0);
      if (status != ynn_status_success) {
        YNN_LOG_ERROR() << "Failed to multiply sum_b by -128";
        return false;
      }
      input_c_id = new_c_id;
    } else {
      uint32_t c128_id = subgraph.get_scalar_value_id<int32_t>(128);
      uint32_t sum_b_times_128_id = YNN_INVALID_VALUE_ID;
      status =
          ynn_define_binary(&subgraph, ynn_binary_multiply, sum_b_expanded_id,
                            c128_id, &sum_b_times_128_id, 0);
      if (status != ynn_status_success) {
        YNN_LOG_ERROR() << "Failed to multiply sum_b by 128";
        return false;
      }

      uint32_t new_c_id = YNN_INVALID_VALUE_ID;
      status = ynn_define_binary(&subgraph, ynn_binary_subtract, input_c_id,
                                 sum_b_times_128_id, &new_c_id, 0);
      if (status != ynn_status_success) {
        YNN_LOG_ERROR() << "Failed to subtract sum_b_times_128 from input_c";
        return false;
      }
      input_c_id = new_c_id;
    }
  }
  input_a_id = uint8_a_id;
  return true;
}

// Some hardware (mostly x86) prefer `a` of a dot to be uint8, while `b` is a
// signed type, because pmaddubsw and dpbusd instructions multiply a signed and
// an unsigned int8. This function checks if the current machine is such
// hardware, and if so, attempts to rewrite the input to be uint8 instead of
// int8.
bool maybe_rewrite_input_a_to_uint8(ynn_subgraph& subgraph,
                                    uint32_t& input_a_id, uint32_t input_b_id,
                                    uint32_t& input_c_id, uint32_t row_group_id,
                                    size_t num_k_dims) {
  const ynn_value& a = subgraph.value(input_a_id);
  if (a.type != ynn_type_int8) return false;

  ynn_type b_type = subgraph.value(input_b_id).type;
  if (!prefer_uint8_dot(b_type)) {
    // This hardware does not prefer uint8.
    return false;
  }

  YNN_LOG_DEBUG() << "Rewriting input A (" << input_a_id
                  << ") to uint8 for dot";

  if (try_dynamic_quantization_rewrite(subgraph, input_a_id)) {
    // `a` was produced by dynamic quantization, and we rewrote it to quantize
    // to uint8.
    return true;
  }

  return try_requantize_rewrite(subgraph, input_a_id, input_b_id, input_c_id,
                                row_group_id, num_k_dims);
}

const dot_cost_models& get_dot_cost_models(const slinky::eval_context& ctx) {
  assert(ctx.user_data);
  return *reinterpret_cast<const dot_cost_models*>(ctx.user_data);
}

// Per-core cache budgets {L1, L2, L3}, in bytes, that `schedule_dot` tiles the
// loops of each task to fit: 1/2 of L1 for the micro-kernel's reused panel,
// leaving room for the streamed operand and the accumulators, and 1/4 of L2 and
// L3, leaving room for the other operand, C, hardware prefetcher streams and
// set-associativity conflicts. A per-core L3 share that is no larger than L2
// (e.g. on many-core x86 and ARM servers) can't hold more reused data than L2,
// so it is not used.
const std::array<size_t, 3>& get_dot_cache_budgets() {
  static const std::array<size_t, 3> budgets = []() {
    const std::array<size_t, 3> sizes = get_cache_sizes();
    const size_t l3_size = sizes[2] > sizes[1] ? sizes[2] : 0;
    return std::array<size_t, 3>{sizes[0] / 2, sizes[1] / 4, l3_size / 4};
  }();
  return budgets;
}

enum class dot_mode { normal, ragged };

template <dot_mode Mode>
struct dot_mask {
  void init(const slinky::call_stmt*, const slinky::eval_context&, index_t,
            index_t, slinky::raw_buffer&) {}

  template <typename RunRows>
  bool for_each(const slinky::raw_buffer& c, const slinky::raw_buffer& a,
                const slinky::raw_buffer& b, const slinky::raw_buffer& init_c,
                index_t m, const RunRows& run_rows) const {
    slinky::for_each_element(
        [&](void* c, const void* a, const void* b, const void* init_c) {
          run_rows(0, m, c, a, b, init_c);
        },
        c, a, b, init_c);
    return true;
  }
};

template <>
struct dot_mask<dot_mode::ragged> {
  slinky::raw_buffer row_group;
  index_t rg_stride_m = 0;
  index_t num_groups = 0;
  index_t b_stride_g = 0;
  bool has_prev_row = false;

  void init_row_group(const slinky::call_stmt* call,
                      const slinky::eval_context& ctx, index_t min_m, index_t m,
                      index_t num_groups_val) {
    row_group = *ctx.lookup_buffer(call->inputs[3]);
    assert(row_group.elem_size == sizeof(int32_t));
    row_group.slice(0);
    const slinky::dim rg_m = row_group.dim(0);
    assert(rg_m.empty() || !rg_m.is_folded(min_m, min_m + m - 1));
    rg_stride_m = rg_m.extent() == 1 ? 0 : rg_m.stride();
    has_prev_row =
        row_group.base != nullptr && m > 0 && rg_stride_m != 0 && min_m > 0;
    assert(!has_prev_row || (rg_m.contains(min_m - 1, min_m + m - 1) &&
                             !rg_m.is_folded(min_m - 1, min_m + m - 1)));
    const index_t slice_m = rg_m.extent() == 1 ? rg_m.min() : min_m;
    row_group.slice(0, slice_m);
    num_groups = num_groups_val;
  }

  void init(const slinky::call_stmt* call, const slinky::eval_context& ctx,
            index_t min_m, index_t m, slinky::raw_buffer& b) {
    const slinky::dim b_g = b.dim(0);
    assert(!b_g.is_folded());
    b_stride_g = b_g.extent() == 1 ? 0 : b_g.stride();
    init_row_group(call, ctx, min_m, m, b_g.extent());
    b.slice(0, b_g.min());
  }

  template <typename RunGroup>
  bool validate_groups(index_t m, const void* rg_ptr,
                       const RunGroup& run_group) const {
    int32_t min_g = 0;
    if (has_prev_row && rg_ptr != nullptr) {
      min_g =
          *reinterpret_cast<const int32_t*>(offset_bytes(rg_ptr, -rg_stride_m));
      if (min_g < 0 || min_g >= num_groups) {
        return false;
      }
    }
    index_t begin = 0;
    while (begin < m) {
      const int32_t g = *reinterpret_cast<const int32_t*>(
          offset_bytes(rg_ptr, begin * rg_stride_m));
      if (g < min_g || g >= num_groups) {
        return false;
      }
      min_g = g;
      index_t end = begin + 1;
      while (end < m && *reinterpret_cast<const int32_t*>(
                            offset_bytes(rg_ptr, end * rg_stride_m)) == g) {
        ++end;
      }
      run_group(begin, end, g);
      begin = end;
    }
    return true;
  }

  template <typename RunRows>
  bool for_each_empty_k(const slinky::raw_buffer& c,
                        const slinky::raw_buffer& init_c, index_t m,
                        const RunRows& run_rows) const {
    bool error = false;
    slinky::for_each_element(
        [&](void* c_ptr, const void* init_c_ptr, const void* rg_ptr) {
          if (error) return;
          if (!validate_groups(m, rg_ptr,
                               [&](index_t begin, index_t end, int32_t) {
                                 run_rows(begin, end, c_ptr, init_c_ptr);
                               })) {
            error = true;
          }
        },
        c, init_c, row_group);
    return !error;
  }

  template <typename RunRows>
  bool for_each(const slinky::raw_buffer& c, const slinky::raw_buffer& a,
                const slinky::raw_buffer& b, const slinky::raw_buffer& init_c,
                index_t m, const RunRows& run_rows) const {
    bool error = false;
    slinky::for_each_element(
        [&](void* c_ptr, const void* a_ptr, const void* b_ptr,
            const void* init_c_ptr, const void* rg_ptr) {
          if (error) return;
          if (!validate_groups(
                  m, rg_ptr, [&](index_t begin, index_t end, int32_t g) {
                    run_rows(
                        begin, end, c_ptr, a_ptr,
                        b_ptr ? offset_bytes(b_ptr, g * b_stride_g) : nullptr,
                        init_c_ptr);
                  })) {
            error = true;
          }
        },
        c, a, b, init_c, row_group);
    return !error;
  }
};

// The wrapper for the kernel we use when we actually want to run a dot kernel
// on some buffers.
template <dot_mode Mode = dot_mode::normal>
slinky::call_stmt::callable make_dot_impl(dot_type type,
                                          bool consistent_arithmetic,
                                          bool symmetric_b, bool transposed_a,
                                          bool pack_b, size_t num_k_dims,
                                          int thread_count) {
  uint32_t kernel_flags = 0;
  if (consistent_arithmetic) {
    kernel_flags |= dot_flag::consistent_arithmetic;
  }
  if (symmetric_b) {
    kernel_flags |= dot_flag::symmetric_b;
  }
  if (!pack_b) {
    kernel_flags |= dot_flag::unaligned_b;
  }
  uint64_t arch_flags = get_supported_arch_flags();

  return [type, kernel_flags, transposed_a, pack_b, num_k_dims, arch_flags,
          thread_count](const slinky::call_stmt* call,
                        const slinky::eval_context& ctx) -> index_t {
    slinky::raw_buffer a = *ctx.lookup_buffer(call->inputs[0]);
    slinky::raw_buffer b = *ctx.lookup_buffer(call->inputs[1]);
    slinky::raw_buffer init_c = *ctx.lookup_buffer(call->inputs[2]);
    slinky::raw_buffer c = *ctx.lookup_buffer(call->outputs[0]);
    const slinky::raw_buffer& reduction_bounds =
        *ctx.lookup_buffer(call->outputs[1]);

    const slinky::dim& c_n = c.dim(0);
    const slinky::dim& c_m = c.dim(1);
    for (size_t d = 0; d < c.rank; ++d) {
      if (c.dim(d).empty()) {
        return 0;
      }
    }

    // If the dot has fewer than 3 reduction dimensions, we use this dummy
    // dimension instead.
    const slinky::dim& dummy_dim = slinky::dim::broadcast();

    const slinky::dim& r_k1 = reduction_bounds.dim(0);
    const slinky::dim& r_k2 = reduction_bounds.dim(1);
    const slinky::dim& r_k3 = reduction_bounds.dim(2);

    const index_t m = c_m.extent();
    const index_t n = c_n.extent();
    const index_t c_min_m = c_m.min();
    const index_t c_min_n = c_n.min();
    const index_t c_stride_m = c_m.stride();
    const index_t c_stride_n = c_n.stride();
    assert(!c_m.is_folded());
    assert(!c_n.is_folded());

    const slinky::dim& init_c_m = init_c.dim(1);
    const slinky::dim& init_c_n = init_c.dim(0);
    assert(!init_c_m.is_folded());
    assert(!init_c_n.is_folded());
    index_t init_c_stride_m = init_c_m.extent() == 1 ? 0 : init_c_m.stride();

    const bool is_first_k_chunk =
        r_k1.min() == 0 && r_k2.min() == 0 && r_k3.min() == 0;
    if (is_first_k_chunk) {
      if (init_c.base && init_c.base != c.base && n > 1) {
        if (init_c_n.stride() == 0 || init_c_n.extent() == 1) {
          // The initializer is broadcasted in the n dimension, which the kernel
          // cannot handle. We need to copy it to the output, and update the
          // initializer to point to the output.
          slinky::buffer<const void, max_tensor_rank> init_c_broadcast(init_c);
          for (size_t d = 0; d < init_c_broadcast.rank; ++d) {
            if (init_c_broadcast.dim(d).extent() == 1 &&
                init_c_broadcast.dim(d).fold_factor() ==
                    slinky::dim::unfolded &&
                init_c_broadcast.dim(d).stride() != 0) {
              init_c_broadcast.mutable_dim(d) = slinky::dim::broadcast();
            }
          }
          slinky::copy(init_c_broadcast, c);
          init_c_stride_m = c_stride_m;
          init_c = c;
        } else {
          assert(init_c_n.stride() == c_stride_n);
        }
      }
    } else {
      init_c_stride_m = c_stride_m;
      init_c = c;
    }

    if (init_c.rank >= 1) {
      const index_t slice_n =
          init_c.dim(0).extent() == 1 ? init_c.dim(0).min() : c_min_n;
      init_c.slice(0, slinky::in_bounds{slice_n});
    }
    if (init_c.rank >= 1) {
      const index_t slice_m =
          init_c.dim(0).extent() == 1 ? init_c.dim(0).min() : c_min_m;
      init_c.slice(0, slinky::in_bounds{slice_m});
    }
    slice_dims(c, 2);

    const int b_k1_dim = pack_b ? 2 : 1;
    const int b_n_dim = pack_b ? 3 : 0;
    const int b_k2_dim = pack_b ? 3 : 1;
    const slinky::dim& b_k1o = b.dim(b_k1_dim);
    const slinky::dim& b_k2 = num_k_dims >= 2 ? b.dim(b_k2_dim + 1) : dummy_dim;
    const slinky::dim& b_k3 = num_k_dims >= 3 ? b.dim(b_k2_dim + 2) : dummy_dim;

    const int a_k1_dim = transposed_a ? 2 : 0;
    const slinky::dim& a_k1o = a.dim(a_k1_dim);
    const slinky::dim& a_k2 = num_k_dims >= 2 ? a.dim(a_k1_dim + 1) : dummy_dim;
    const slinky::dim& a_k3 = num_k_dims >= 3 ? a.dim(a_k1_dim + 2) : dummy_dim;

    // `reduction_bounds` are clamped to `max(k, 1)` so Slinky still invokes us
    // to initialize `c` when `k == 0`; check the operand `k` dims instead.
    if (b_k1o.empty() || b_k2.empty() || b_k3.empty() || a_k1o.empty() ||
        a_k2.empty() || a_k3.empty()) {
      if (is_first_k_chunk) {
        const index_t c_elem_size = c.elem_size;
        auto fill_rows = [&](index_t begin, index_t end, void* c_ptr,
                             const void* init_c_ptr) {
          for (index_t i = begin; i < end; ++i) {
            void* dst_row = offset_bytes(c_ptr, i * c_stride_m);
            if (init_c_ptr) {
              const void* src_row =
                  offset_bytes(init_c_ptr, i * init_c_stride_m);
              if (src_row == dst_row) continue;
              if (c_stride_n == c_elem_size) {
                memcpy(dst_row, src_row, n * c_elem_size);
              } else {
                for (index_t j = 0; j < n; ++j) {
                  memcpy(offset_bytes(dst_row, j * c_stride_n),
                         offset_bytes(src_row, j * c_stride_n), c_elem_size);
                }
              }
            } else if (c_stride_n == c_elem_size) {
              memset(dst_row, 0, n * c_elem_size);
            } else {
              for (index_t j = 0; j < n; ++j) {
                memset(offset_bytes(dst_row, j * c_stride_n), 0, c_elem_size);
              }
            }
          }
        };
        if constexpr (Mode == dot_mode::ragged) {
          dot_mask<dot_mode::ragged> mask;
          mask.init_row_group(call, ctx, c_min_m, m,
                              b.dim(b_k2_dim + num_k_dims).extent());
          if (!mask.for_each_empty_k(c, init_c, m, fill_rows)) {
            return 1;
          }
        } else {
          slinky::for_each_element(
              [&](void* c_ptr, const void* init_c_ptr) {
                fill_rows(0, m, c_ptr, init_c_ptr);
              },
              c, init_c);
        }
      }
      return 0;
    }

    if constexpr (Mode == dot_mode::ragged) {
      if (b.dim(b_k2_dim + num_k_dims).empty()) {
        return 1;
      }
    }

    const index_t k1_extent = r_k1.extent();
    const index_t k2 = r_k2.extent();
    const index_t k3 = r_k3.extent();

    const slinky::dim& b_k1i = pack_b ? b.dim(0) : dummy_dim;
    const index_t tile_k =
        pack_b ? b_k1i.extent() * type_element_count(type.b) : 1;
    assert(is_power_of_two(tile_k));
    const slinky::dim& b_ni = pack_b ? b.dim(1) : dummy_dim;
    const index_t block_n = pack_b ? b_ni.extent() : n;

    assert(b_k1o.extent() == 1 || b_k1o.stride() % tile_k == 0);
    const slinky::dim& b_no = b.dim(b_n_dim);
    assert(pack_b ? b_no.extent() == 1 || b_no.stride() % block_n == 0
                  : b_no.extent() == 1 || b_no.stride() == b.elem_size);
    const index_t b_stride_n = pack_b ? b_no.stride() / block_n : b_no.stride();

    assert(b_k1i.min() == 0);
    assert(b_k1i.extent() == 1 || b_k1i.stride() == b.elem_size);
    if (pack_b) {
      assert(b_ni.min() == 0);
    } else {
      assert(b_ni.contains(c_min_n));
    }
    assert(b_ni.extent() == 1 || b_ni.stride() == b.elem_size * b_k1i.extent());
    assert(b_k1o.stride() % tile_k == 0);
    assert(!b_k1o.is_folded());
    assert(!b_no.is_folded());
    assert(!b_k2.is_folded());
    assert(!b_k3.is_folded());

    std::array<size_t, 3> b_k_strides = {
        static_cast<size_t>(b_k1o.stride() / tile_k),
        static_cast<size_t>(b_k2.stride()),
        static_cast<size_t>(b_k3.stride()),
    };

    b.base = offset_bytes(
        b.base, (r_k3.min() - b_k3.min()) * b_k_strides[2] +
                    (r_k2.min() - b_k2.min()) * b_k_strides[1] +
                    (r_k1.min() - b_k1o.min() * tile_k) * b_k_strides[0]);

    if (pack_b) {
      // If b is packed, we must slice b at blocks of n.
      assert(c_min_n % block_n == 0);
      slice_dims(b, 3);
      b.slice(0, slinky::in_bounds{c_min_n / block_n});
      slice_dims(b, num_k_dims - 1);
    } else {
      // If b is not packed, we need to just slice it at n.
      const index_t slice_n = b.dim(0).extent() == 1 ? b.dim(0).min() : c_min_n;
      b.slice(0, slinky::in_bounds{slice_n});
      slice_dims(b, num_k_dims);
    }

    const slinky::dim& a_k1i = transposed_a ? a.dim(0) : dummy_dim;
    const index_t a_tile_k = a_k1i.extent();
    const slinky::dim& a_mi = transposed_a ? a.dim(1) : dummy_dim;
    const slinky::dim& a_m = a.dim(a_k1_dim + num_k_dims);
    // Kernels with a transposed A assume the stride of m is tile_k elements.
    const index_t a_stride_m =
        transposed_a ? a.elem_size * a_tile_k : a_m.stride();

    assert(a_k1i.min() == 0);
    assert(a_tile_k == 1 || a_k1i.stride() == a.elem_size);
    assert(!a_m.is_folded(c_min_m, c_min_m + m - 1));
    assert(!a_k1i.is_folded());
    assert(!a_mi.is_folded());
    assert(!a_k1o.is_folded());
    assert(!a_k2.is_folded());
    assert(!a_k3.is_folded());

    std::array<size_t, 3> a_k_strides = {
        static_cast<size_t>(a_k1o.stride() / a_tile_k),
        static_cast<size_t>(a_k2.stride()),
        static_cast<size_t>(a_k3.stride()),
    };

    a.base = offset_bytes(
        a.base, (r_k3.min() - a_k3.min()) * a_k_strides[2] +
                    (r_k2.min() - a_k2.min()) * a_k_strides[1] +
                    (r_k1.min() - a_k1o.min() * a_tile_k) * a_k_strides[0]);

    // The kernels assume that the column dimension of a is stride 1 element.
    assert(a_mi.extent() == 1 || a_mi.stride() == a_stride_m);
    assert(transposed_a
               ? (a_m.extent() == 1 ||
                  a_m.stride() == a_stride_m * a_mi.extent())
               : (a_k1o.extent() == 1 ||
                  a_k_strides[0] == static_cast<size_t>(a.elem_size)));

    // `for_each_element` below handles the batch dimensions, we handle the loop
    // over m, and the kernel handles the rest (n, k1, k2, k3). We need to slice
    // off these dimensions so we can handle them.
    slice_dims(a, a_k1_dim + num_k_dims);
    if (transposed_a) {
      const index_t tile_m = a_mi.extent();
      assert(c_min_m % tile_m == 0);
      const index_t slice_m =
          a.dim(0).extent() == 1 ? a.dim(0).min() : c_min_m / tile_m;
      a.slice(0, slinky::in_bounds{slice_m});
    } else {
      const index_t slice_m = a.dim(0).extent() == 1 ? a.dim(0).min() : c_min_m;
      a.slice(0, slinky::in_bounds{slice_m});
    }

    dot_mask<Mode> mask;
    mask.init(call, ctx, c_min_m, m, b);

    const index_t k1 = k1_extent & ~(tile_k - 1);
    const index_t k1_tail = k1_extent & (tile_k - 1);

    std::array<size_t, 3> k = {
        static_cast<size_t>(k1),
        static_cast<size_t>(k2),
        static_cast<size_t>(k3),
    };

    // Find a kernel that is compatible with the packed data we have, and
    // matches whether A is transposed or not.
    std::optional<bool> require_transpose_a = std::make_optional(transposed_a);
    if (m == 1 && a_stride_m == a_k_strides[0] * a_tile_k) {
      // If the stride of m and k1 are the same (i.e. A is a vector of tile_k
      // values), then we don't care if the kernel is transposed or not.
      require_transpose_a = std::nullopt;
    }
    dot_shape shape;
    shape.m = m;
    shape.n = n;
    shape.k1 = k1;
    shape.k2 = k2;
    shape.k3 = k3;
    dot_packed_shape packed_shape;
    packed_shape.block_n = block_n;
    packed_shape.tile_k = tile_k;
    dot_kernel kernel = get_dot_kernel(
        type, get_dot_cost_models(ctx), shape, packed_shape, kernel_flags,
        require_transpose_a, arch_flags, thread_count);
    assert(kernel.kernel);
    assert(tile_k == kernel.tile_k);
    const index_t block_m = kernel.block_m;

    auto call_kernel = [transposed_a, c_stride_m, kernel = kernel.kernel](
                           index_t m, index_t n, span<const size_t> k,
                           const void* a, size_t a_stride_m,
                           span<const size_t> a_k_strides, const void* b,
                           span<const size_t> b_k_strides,
                           index_t init_c_stride_m, const void* init_c, void* c,
                           dot_kernel_state* state = nullptr) {
      kernel(m, n, k[2], k[1], k[0], transposed_a ? a_k_strides[0] : a_stride_m,
             a_k_strides[2], a_k_strides[1], a, b_k_strides[2], b_k_strides[1],
             b_k_strides[0], b, init_c_stride_m, init_c, c_stride_m, c, state);
    };

    dot_kernel_state kernel_state = {};

    const std::array<size_t, 3> cache_budgets = get_dot_cache_budgets();

    // `schedule_dot` emits at most 1 k-loop, 1 loop per cache level, and 2
    // inner microkernel loops.
    dot_loop loops_storage[std::size(cache_budgets) + 3];
    dot_loop loops_tail_storage[std::size(cache_budgets) + 3];

    const index_t a_elem_size = a.elem_size;
    const index_t b_elem_size = b.elem_size;
    const index_t a_padded_stride_m = a_elem_size * tile_k;
    void* a_padded = nullptr;
    if (k1_tail) {
      // Dot kernels can't handle k1 not aligned to tile_k. We handle that
      // here by making a padded copy of the unaligned elements and calling the
      // kernel again.
      //
      // We do this padding+kernel call once for each value of k3, k2, which
      // is pretty inefficient, but gives us an upper bound (tile_k * block_m)
      // on the amount of memory we need to allocate for the padded area. If
      // the performance of the tail case is an issue, we can improve this at
      // the cost of a bit of complexity.
      a_padded = YNN_ALLOCA(uint8_t, block_m* a_padded_stride_m);
      memset(a_padded, 0, a_padded_stride_m * block_m);
    }
    std::array<size_t, 3> k_tail = {
        static_cast<size_t>(k1_tail),
        static_cast<size_t>(k2),
        static_cast<size_t>(k3),
    };
    span<dot_loop> loops;
    span<dot_loop> loops_tail;
    if constexpr (Mode == dot_mode::normal) {
      if (k1) {
        loops = schedule_dot(cache_budgets, m, n, k, block_m, block_n,
                             a_elem_size, b_elem_size, loops_storage);
      }
      if (k1_tail) {
        loops_tail = schedule_dot(cache_budgets, m, n, k_tail, block_m, block_n,
                                  a_elem_size, b_elem_size, loops_tail_storage);
      }
    }
    auto call_kernel_tail =
        [&](index_t m, index_t n, span<const size_t> k, const void* a,
            size_t a_stride_m, span<const size_t> a_k_strides, const void* b,
            span<const size_t> b_k_strides, index_t init_c_stride_m,
            const void* init_c, void* c, dot_kernel_state* state = nullptr) {
          assert(m <= block_m);
          assert(n <= block_n);
          assert(k[0] < tile_k);
          for (index_t K3 = 0; K3 < k3; ++K3) {
            for (index_t K2 = 0; K2 < k2; ++K2) {
              for (index_t i = 0; i < m; ++i) {
                memcpy(offset_bytes(a_padded, i * a_padded_stride_m),
                       offset_bytes(a, i * a_stride_m + K3 * a_k_strides[2] +
                                           K2 * a_k_strides[1]),
                       k[0] * a_elem_size);
              }
              kernel.kernel(
                  m, n, /*k3=*/1, /*k2=*/1, tile_k, a_padded_stride_m,
                  /*a_stride_k3=*/0, /*a_stride_k2=*/0, a_padded,
                  /*b_stride_k3=*/0,
                  /*b_stride_k2=*/0, b_k_strides[0],
                  offset_bytes(b, K3 * b_k_strides[2] + K2 * b_k_strides[1]),
                  init_c_stride_m, init_c, c_stride_m, c, state);
              init_c_stride_m = c_stride_m;
              init_c = c;
            }
          }
        };
    if (!mask.for_each(
            c, a, b, init_c, m,
            [&](index_t begin, index_t end, void* c, const void* a,
                const void* b, const void* init_c) {
              void* run_c = offset_bytes(c, begin * c_stride_m);
              const void* run_a = offset_bytes(a, begin * a_stride_m);
              const void* run_init_c =
                  init_c ? offset_bytes(init_c, begin * init_c_stride_m)
                         : nullptr;
              index_t run_init_c_stride_m = init_c_stride_m;
              if (k1) {
                if constexpr (Mode == dot_mode::ragged) {
                  loops = schedule_dot(cache_budgets, end - begin, n, k,
                                       block_m, block_n, a_elem_size,
                                       b_elem_size, loops_storage);
                }
                run_dot(loops, end - begin, n, k, a_stride_m, a_k_strides,
                        run_a, b_k_strides, b_stride_n, b, run_init_c_stride_m,
                        run_init_c, c_stride_m, c_stride_n, run_c, call_kernel,
                        &kernel_state);
                run_init_c = run_c;
                run_init_c_stride_m = c_stride_m;
                run_a = offset_bytes(run_a, a_k_strides[0] * k1);
                b = offset_bytes(b, b_k_strides[0] * k1);
              }
              if (k1_tail) {
                if constexpr (Mode == dot_mode::ragged) {
                  loops_tail = schedule_dot(
                      cache_budgets, end - begin, n, k_tail, block_m, block_n,
                      a_elem_size, b_elem_size, loops_tail_storage);
                }
                run_dot(loops_tail, end - begin, n, k_tail, a_stride_m,
                        a_k_strides, run_a, b_k_strides, b_stride_n, b,
                        run_init_c_stride_m, run_init_c, c_stride_m, c_stride_n,
                        run_c, call_kernel_tail, &kernel_state);
              }
            })) {
      return 1;
    }

    return 0;
  };
}

inline void pack_and_convert(slinky::raw_buffer input,
                             slinky::raw_buffer output, index_t k, index_t n,
                             index_t tile_k, index_t block_n,
                             index_t in_elem_size, index_t out_elem_size,
                             index_t stride_k, index_t stride_n,
                             index_t output_ko_stride, index_t output_no_stride,
                             bool transpose, unary_kernel_fn convert_fn) {
  if (k == 0 || n == 0) {
    return;
  }
  const unary_params params = {};
  if (!transpose && tile_k == 1 && stride_n == in_elem_size) {
    slinky::for_each_element(
        [=, &params](void* out_ptr, const void* in_ptr) {
          index_t n_rem = n;
          while (n_rem > 0) {
            const index_t n_i = std::min(n_rem, block_n);
            convert_fn(k, n_i, stride_k, in_ptr, output_ko_stride, out_ptr,
                       &params);
            if (n_i < block_n) {
              const size_t row_bytes = n_i * out_elem_size;
              const size_t pad_bytes = (block_n - n_i) * out_elem_size;
              for (index_t i = 0; i < k; ++i) {
                memset(offset_bytes(out_ptr, i * output_ko_stride + row_bytes),
                       0, pad_bytes);
              }
            }
            in_ptr = offset_bytes(in_ptr, block_n * in_elem_size);
            out_ptr = offset_bytes(out_ptr, output_no_stride);
            n_rem = sub_sat(n_rem, block_n);
          }
        },
        output, input);
    return;
  }

  // Pack narrower elements into an L1-sized scratch chunk so transpose and
  // interleave operate on the narrow width, then widen into the output.
  constexpr size_t target_scratch_bytes = 8192;
  const size_t row_elems = static_cast<size_t>(tile_k) * block_n;
  const size_t in_row_bytes = row_elems * in_elem_size;
  const size_t out_row_bytes = row_elems * out_elem_size;
  const size_t chunk_k_tiles =
      std::max<size_t>(1, target_scratch_bytes / in_row_bytes);
  const size_t alloc_tiles =
      std::min(ceil_div<size_t>(k, tile_k), chunk_k_tiles);
  const size_t scratch_bytes = alloc_tiles * in_row_bytes;
  alignas(64) uint8_t stack_scratch[target_scratch_bytes];
  std::unique_ptr<uint8_t[]> heap_scratch;
  uint8_t* scratch = stack_scratch;
  if (scratch_bytes > sizeof(stack_scratch)) {
    heap_scratch = std::make_unique<uint8_t[]>(scratch_bytes);
    scratch = heap_scratch.get();
  }
  const index_t chunk_k = static_cast<index_t>(alloc_tiles) * tile_k;
  const bool contiguous_ko =
      output_ko_stride == static_cast<index_t>(out_row_bytes);
  packer p(stride_k, stride_n, in_elem_size * 8, tile_k, block_n, in_row_bytes,
           transpose);

  slinky::for_each_element(
      [=, &p, &params](void* out_panel, const void* in_panel) {
        index_t n_rem = n;
        while (n_rem > 0) {
          const index_t n_i = std::min(n_rem, block_n);
          for (index_t k_off = 0; k_off < k; k_off += chunk_k) {
            const index_t k_i = std::min(k - k_off, chunk_k);
            const size_t tiles_i = ceil_div<size_t>(k_i, tile_k);
            p.pack(k_i, n_i, offset_bytes(in_panel, k_off * stride_k),
                   /*output_block_stride=*/0, scratch);
            void* out_chunk =
                offset_bytes(out_panel, (k_off / tile_k) * output_ko_stride);
            if (tiles_i == 1 || contiguous_ko) {
              convert_fn(1, tiles_i * row_elems, 0, scratch, 0, out_chunk,
                         &params);
            } else {
              convert_fn(tiles_i, row_elems, in_row_bytes, scratch,
                         output_ko_stride, out_chunk, &params);
            }
          }
          in_panel = offset_bytes(in_panel, block_n * stride_n);
          out_panel = offset_bytes(out_panel, output_no_stride);
          n_rem = sub_sat(n_rem, block_n);
        }
      },
      output, input);
}

// Make a kernel wrapper for packing the input of a dot kernel, i.e.
// interleaving `tile_k` rows at a time. When `convert_fn` is non-null, widens
// elements on the fly (e.g. bf16 -> fp32) during packing.
auto make_pack_impl(int elem_count, bool transpose,
                    unary_kernel_fn convert_fn = nullptr) {
  return [elem_count, transpose, convert_fn](
             slinky::raw_buffer input, slinky::raw_buffer output) -> index_t {
    const slinky::dim& input_0 = input.dim(0);
    const slinky::dim& input_1 = input.dim(1);

    const slinky::dim& output_ki = output.dim(0);
    const slinky::dim& output_ni = output.dim(1);
    const slinky::dim& output_ko = output.dim(2);
    const slinky::dim& output_no = output.dim(3);
    if (output_ko.empty() || output_no.empty() || input_0.empty() ||
        input_1.empty()) {
      return 0;
    }

    const index_t in_elem_size = input.elem_size;
    const index_t out_elem_size = output.elem_size;
    const index_t tile_k = output_ki.extent() * elem_count;
    const index_t block_n = output_ni.extent();
    assert(output_ki.min() == 0);
    assert(output_ni.min() == 0);
    assert(output_ki.extent() == 1 || output_ki.stride() == out_elem_size);
    assert(output_ni.extent() == 1 || output_ki.extent() == 1 ||
           output_ni.stride() == output_ki.stride() * output_ki.extent());
    (void)output_ki;

    // We need the extent of the intersection of the input and output bounds.
    // For sub-byte datatypes (e.g. int4), Slinky's buffer extents along dim 0
    // represent physical bytes, not logical elements.
    const index_t input_0_end = input_0.end();
    const index_t input_1_end = input_1.end();
    const index_t k_end = transpose ? input_0_end * elem_count : input_1_end;
    const index_t n_end = transpose ? input_1_end : input_0_end * elem_count;
    const index_t k =
        std::max<index_t>(0, std::min(output_ko.end() * tile_k, k_end) -
                                 output_ko.min() * tile_k);
    const index_t n =
        std::max<index_t>(0, std::min(output_no.end() * block_n, n_end) -
                                 output_no.min() * block_n);

    const slinky::dim& input_k = transpose ? input_0 : input_1;
    const slinky::dim& input_n = transpose ? input_1 : input_0;
    const index_t stride_k =
        input_k.extent() == 1 ? in_elem_size : input_k.stride();
    const index_t stride_n =
        input_n.extent() == 1 ? in_elem_size : input_n.stride();
    const index_t output_ko_stride = output_ko.stride();
    const index_t output_no_stride = output_no.stride();

    if (transpose) {
      assert(input_0.min() * elem_count <= output_ko.min() * tile_k);
      assert(input_1.min() <= output_no.min() * block_n);
      input.slice(0, output_ko.min() * tile_k / elem_count);
      input.slice(0, output_no.min() * block_n);
    } else {
      assert(input_0.min() * elem_count <= output_no.min() * block_n);
      assert(input_1.min() <= output_ko.min() * tile_k);
      input.slice(0, output_no.min() * block_n / elem_count);
      input.slice(0, output_ko.min() * tile_k);
    }
    slice_dims(output, 4);

    if (convert_fn) {
      assert(elem_count == 1);
      pack_and_convert(input, output, k, n, tile_k, block_n, in_elem_size,
                       out_elem_size, stride_k, stride_n, output_ko_stride,
                       output_no_stride, transpose, convert_fn);
      return 0;
    }

    assert(in_elem_size == out_elem_size);
    packer p(stride_k, stride_n, out_elem_size * 8 / elem_count, tile_k,
             block_n, output_ko_stride, transpose);

    slinky::for_each_element(
        [=, &p](void* output, const void* input) {
          p.pack(k, n, input, output_no_stride, output);
        },
        output, input);
    return 0;
  };
}

// L1 and L2 act as simultaneous upper bounds on the tile working set: L2/4
// leaves L2 headroom for the other operand, accumulator, and set-associativity
// conflicts on smaller-L2 CPUs, while L1*4 prevents L1 thrashing and preserves
// enough parallel tiles on large-L2 (1-2 MiB) CPUs.
size_t get_dot_l1_l2_budget() {
  const std::array<size_t, 3> cache_sizes = get_cache_sizes();
  return std::min(cache_sizes[0] * 4, cache_sizes[1] / 4);
}

}  // namespace

// Packing means transposing
// b(n, k, ...) => b(k%tile_k, n%nr, k/tile_k, n/tile_n, ...)
// where tile_n is a multiple of the kernel's tile_n, but not greater than the
// kernel's block_n.
uint32_t define_pack_b(ynn_subgraph& subgraph, const dot_type& type,
                       const dot_kernel& kernel, size_t num_k_dims,
                       uint32_t input_b_id, bool transpose) {
  const ynn_value& b = subgraph.value(input_b_id);

  ynn_value& packed_b = subgraph.new_internal_value();
  // `type.b` may differ from `b.type` when widening during pack (e.g. bf16 ->
  // fp32).
  packed_b.type = type.b;
  uint32_t packed_b_id = packed_b.id;

  slinky::expr n = transpose ? b.extent(1) : b.extent(0);
  slinky::expr k1 = transpose ? b.extent(0) : b.extent(1);
  slinky::expr k2 = num_k_dims >= 2 ? b.extent(2) : 1;
  slinky::expr k3 = num_k_dims >= 3 ? b.extent(3) : 1;

  // When choosing block_n, we want to make the block at least as large as the
  // kernel's `max_block_n` (which is a power-of-2 multiple of all compatible
  // `tile_n`) so any compatible kernel can run without splitting a packed block
  // and `block_n` evenly divides standard power-of-2 column dimensions.
  slinky::expr block_n;
  if (type_size_bytes(packed_b.type) <= 1) {
    // We don't want the stride of the loads from B to be too big.
    // TODO: b/543245536 - We should probably do this for all types, not just
    // int8 or smaller. However, this uncovers an issue of uneven split factors
    // in some cases, so as a workaround, we only do this for 8-bit or smaller
    // types.
    block_n = kernel.max_block_n;
  } else {
    // - We want to maximize block_n if the block will fit in cache.
    // Set a maximum block size to prevent `block_n` from being too large that
    // it limits concurrency in the n dimension.
    constexpr size_t max_dot_block_bytes = 64 * dot_k_step_bytes;
    const size_t cache_size =
        std::min(get_dot_l1_l2_budget(), max_dot_block_bytes);
    const int cache_elements = cache_size * 8 / type_size_bits(packed_b.type);
    slinky::expr cache_blocks_n = slinky::floor_div<slinky::expr>(
        cache_elements, kernel.max_block_n * max(1, k1 * k2 * k3));
    block_n = kernel.max_block_n * max(1, cache_blocks_n);
  }

  // - We don't want the block to be bigger than n (the number of columns of B).
  // - We want it to be aligned to a multiple of the kernel's `tile_n`.
  block_n = min(slinky::align_up(n, kernel.tile_n), block_n);

  // Make a global variable for the alignment, which is a messy expression,
  // but keep the max outside it, so slinky can learn bounds from it
  // (hacky...).
  block_n = max(kernel.tile_n, subgraph.globals.get(block_n, "block_n"));
  slinky::expr tiles_k = slinky::ceil_div<slinky::expr>(k1, kernel.tile_k);
  slinky::expr blocks_n = slinky::ceil_div(n, block_n);

  assert(kernel.tile_k % type_element_count(b.type) == 0);
  assert(kernel.tile_k % type_element_count(packed_b.type) == 0);
  packed_b.extents = {kernel.tile_k, block_n, tiles_k, blocks_n};
  for (slinky::expr& i : packed_b.extents) {
    i = slinky::simplify(i);
  }
  packed_b.extents.insert(packed_b.extents.end(), b.extents.begin() + 2,
                          b.extents.end());

  ynn_node node;
  node.inputs = {input_b_id};
  node.outputs = {packed_b_id};
  node.op = ynn_node::pack_b{transpose};
  node.create = [](const ynn_node& node, ynn_runtime& runtime) {
    const ynn_node::pack_b& op = std::get<ynn_node::pack_b>(node.op);
    const ynn_runtime_value& input = runtime.value(node.inputs[0]);
    ynn_runtime_value& output = runtime.value(node.outputs[0]);

    unary_kernel_fn convert_fn = nullptr;
    if (input.type == output.type) {
      output.make_buffer(runtime, input.buffer->elem_size());
    } else {
      assert(type_element_count(input.type) == 1);
      assert(type_element_count(output.type) == 1);
      convert_fn = get_unary_kernel(ynn_unary_convert, input.type, output.type);
      assert(convert_fn);
      output.make_buffer(runtime);
    }

    const int element_count = type_element_count(input.type);

    // Split + Transpose
    std::vector<slinky::var> dims =
        runtime.globals.make_dims(output.buffer->rank());

    slinky::func::input func_input = {input.buffer};
    slinky::expr logical_tile_k = output.extent(0);
    slinky::expr logical_block_n = output.extent(1);
    slinky::var ko = dims[2];
    slinky::var no = dims[3];
    // The callback expects to produce whole ki x ni tiles at once.
    if (op.transpose) {
      func_input.bounds = {
          slinky::min_extent(ko * logical_tile_k, logical_tile_k) /
              element_count,
          slinky::min_extent(no * logical_block_n, logical_block_n),
      };
    } else {
      func_input.bounds = {
          slinky::min_extent(no * logical_block_n, logical_block_n) /
              element_count,
          slinky::min_extent(ko * logical_tile_k, logical_tile_k),
      };
    }
    for (size_t i = 4; i < dims.size(); ++i) {
      func_input.bounds.push_back(slinky::point(dims[i]));
    }
    // This packing handles padding the input up to tile_k x tile_n.
    func_input.input_crop = {
        all_bounds(input.physical_extent(0)),
        all_bounds(input.physical_extent(1)),
    };

    slinky::call_stmt::attributes attrs;
    attrs.name = "pack_b";
    auto func = slinky::func::make(
        make_pack_impl(element_count, op.transpose, convert_fn),
        {std::move(func_input)}, {{output.buffer, dims}}, std::move(attrs));

    // Pin ki, ni and ko to their full extents (the packing kernel produces
    // whole ki x ni tiles and all of ko at once), and let make_schedule pick
    // splits and workers for the blocks_n and batch dimensions, so the
    // packing is parallelized even when it is not fused into a dot's loop
    // nest (e.g. when it is constant folded). When it is fused, the splits
    // don't require their steps, so they adopt the loops of the dot as
    // before.
    std::vector<slinky::expr> given_splits = {
        output.physical_extent(0), output.physical_extent(1),
        slinky::max(1, output.physical_extent(2))};
    auto sched =
        runtime.make_schedule(dims, output.physical_extents(),
                              output.buffer->elem_size(), given_splits);
    sched.loop_splits[0].priority = ynn::step_priority::required;
    sched.loop_splits[1].priority = ynn::step_priority::required;

    // The real bounds of the input's n dimension are blocks of size block_n
    // indexed by `no`, which breaks the scheduler's source region inference.
    // Declare a virtual 1-to-1 mapping with `no` instead, so producers of the
    // input can be fused with loops derived from it.
    if (op.transpose) {
      sched.input_scheduler_bounds = {
          {slinky::interval_expr{}, slinky::point(no)}};
    } else {
      sched.input_scheduler_bounds = {{slinky::point(no)}};
    }

    runtime.funcs.push_back({std::move(func), std::move(sched)});
    return ynn_status_success;
  };
  subgraph.add_node(std::move(node));
  return packed_b_id;
}

namespace {

// Make a kernel wrapper for packing the input of a dot kernel, i.e.
// interleaving `tile_k` rows at a time.
// TODO(b/454146513): We should try to combine both pack_b and transpose_a into
// a `split_transpose` op that can handle padding, split, and transpose.
auto make_transpose_a_impl(int m_dim) {
  return [m_dim](slinky::buffer<const void, max_tensor_rank> input,
                 slinky::buffer<void, max_tensor_rank> output) -> index_t {
    const slinky::dim& input_k = input.dim(0);
    const slinky::dim& input_m = input.dim(m_dim);
    const slinky::dim& output_ki = output.dim(0);
    const slinky::dim& output_mi = output.dim(1);
    const slinky::dim& output_ko = output.dim(2);
    const slinky::dim& output_mo = output.dim(m_dim + 2);
    if (output_ko.empty() || output_mo.empty() || input_k.empty() ||
        input_m.empty()) {
      return 0;
    }

    const index_t tile_k = output_ki.extent();
    const index_t tile_m = output_mi.extent();
    const index_t elem_size = input.elem_size;
    assert(output_ki.min() == 0);
    assert(output_mi.min() == 0);
    assert(output_ki.extent() == 1 || output_ki.stride() == elem_size);
    assert(output_mi.extent() == 1 || output_mi.stride() == elem_size * tile_k);
    assert(output_mo.extent() == 1 ||
           output_mo.stride() == elem_size * tile_k * tile_m);

    // We need the intersection of the input and output bounds.
    const index_t m_begin = output_mo.begin() * tile_m;
    const index_t m_end = output_mo.end() * tile_m;
    const index_t m =
        std::max<index_t>(0, std::min(m_end, input_m.end()) - m_begin);
    assert(input_k.min() <= output_ko.min() * tile_k);
    const index_t k_begin = output_ko.begin() * tile_k;
    const index_t k_end = output_ko.end() * tile_k;
    const index_t k =
        std::max<index_t>(0, std::min(k_end, input_k.end()) - k_begin);

    // We're transposing columns of the input to rows of the output, but
    // doing tile_k of them at a time.
    const index_t stride_k =
        input_k.extent() == 1 ? elem_size : input_k.stride();
    const index_t stride_m =
        input_m.extent() == 1 ? elem_size : input_m.stride();

    const index_t output_ko_stride = output_ko.stride();

    input.slice(0, slinky::in_bounds{k_begin});
    input.slice(m_dim - 1, slinky::in_bounds{m_begin});
    output.slice({0, 1, 2, static_cast<size_t>(m_dim + 2)});

    packer p(stride_k, stride_m, elem_size * 8, tile_k, /*tile_n=*/m,
             output_ko_stride);
    slinky::for_each_element(
        [=, &p](void* output, const void* input) {
          p.pack(k, m, input, /*output_block_stride=*/0, output);
        },
        output, input);
    return 0;
  };
}

}  // namespace

// Packing means transposing
// a(k, m, ...) => a([0, tile_k), [0, tile_m), k/tile_k, ..., m/tile_m, ...)
void define_transpose_a(ynn_subgraph& subgraph, ynn_node& node, index_t tile_m,
                        index_t tile_k, int m_dim, uint32_t input_a_id,
                        uint32_t output_id) {
  const ynn_value& a = subgraph.value(input_a_id);
  ynn_value& output = subgraph.get_output_value(&output_id, a.type);
  output.type = a.type;

  slinky::expr k = a.extent(0);
  slinky::expr m = a.extent(m_dim);
  output.extents = a.extents;
  while (output.extents.size() <= static_cast<size_t>(m_dim)) {
    output.extents.push_back(slinky::expr{});
  }
  output.extents[m_dim] =
      slinky::simplify(slinky::ceil_div<slinky::expr>(m, tile_m));
  output.extents[0] =
      slinky::simplify(slinky::ceil_div<slinky::expr>(k, tile_k));
  output.extents.insert(output.extents.begin(), {tile_k, tile_m});

  node.inputs = {input_a_id};
  node.outputs = {output.id};
  node.op = ynn_node::transpose_a{static_cast<size_t>(tile_m),
                                  static_cast<size_t>(tile_k), m_dim};
  node.create = [](const ynn_node& node, ynn_runtime& runtime) {
    const ynn_node::transpose_a& op = std::get<ynn_node::transpose_a>(node.op);
    // pack_b gets tile_k, tile_n from the extents of the output buffer. Should
    // we do the same here?
    const index_t tile_m = op.tile_m;
    const index_t tile_k = op.tile_k;
    const int m_dim = op.m_dim;
    const ynn_runtime_value& input = runtime.value(node.inputs[0]);
    ynn_runtime_value& output = runtime.value(node.outputs[0]);

    slinky::expr elem_size = input.buffer->elem_size();
    output.make_buffer(runtime, elem_size);
    output.buffer->dim(0).stride = elem_size;
    output.buffer->dim(1).stride = elem_size * tile_k;
    output.buffer->dim(m_dim + 2).stride = elem_size * tile_k * tile_m;
    output.buffer->dim(2).stride = output.buffer->dim(m_dim + 2).stride *
                                   output.buffer->dim(m_dim + 2).extent();

    // Don't allow folding of dimensions we transpose.
    output.buffer->dim(0).fold_factor = slinky::dim::unfolded;
    output.buffer->dim(1).fold_factor = slinky::dim::unfolded;
    output.buffer->dim(m_dim + 2).fold_factor = slinky::dim::unfolded;
    output.buffer->dim(2).fold_factor = slinky::dim::unfolded;

    // Split + Transpose
    std::vector<slinky::var> dims =
        runtime.globals.make_dims(output.buffer->rank());

    slinky::expr ko = dims[2];
    slinky::expr mo = dims[m_dim + 2];

    slinky::func::input func_input = {input.buffer};
    func_input.bounds.resize(input.buffer->rank());
    if (input.buffer->rank() > 0) {
      func_input.bounds[0] = slinky::min_extent(ko * tile_k, tile_k);
    }
    for (int i = 1; i < std::min<int>(m_dim, input.buffer->rank()); ++i) {
      func_input.bounds[i] = slinky::point(dims[i + 2]);
    }
    if (static_cast<size_t>(m_dim) < input.buffer->rank()) {
      func_input.bounds[m_dim] = slinky::min_extent(mo * tile_m, tile_m);
    }
    for (size_t i = m_dim + 1; i < input.buffer->rank(); ++i) {
      func_input.bounds[i] = slinky::point(dims[i + 2]);
    }

    // This transpose handles padding the input up to tile_k and tile_m.
    func_input.input_crop.resize(input.buffer->rank());
    if (input.buffer->rank() > 0) {
      func_input.input_crop[0] = all_bounds(input.extent(0));
    }
    if (static_cast<size_t>(m_dim) < input.buffer->rank()) {
      func_input.input_crop[m_dim] = all_bounds(input.extent(m_dim));
    }

    slinky::call_stmt::attributes attrs;
    attrs.name = "transpose_a";
    auto func = slinky::func::make(make_transpose_a_impl(m_dim),
                                   {std::move(func_input)},
                                   {{output.buffer, dims}}, std::move(attrs));

    // Pin ki, mi and the k dimensions to their full extents (the transpose
    // kernel produces whole ki x mi tiles and all of ko at once), and let
    // make_schedule pick splits and workers for the mo and batch dimensions.
    // When it is fused, the splits don't require their steps, so they adopt
    // the loops of the dot.
    std::vector<slinky::expr> given_splits(m_dim + 2);
    for (int i = 0; i < m_dim + 2; ++i) {
      given_splits[i] = slinky::max(1, output.physical_extent(i));
    }
    auto sched =
        runtime.make_schedule(dims, output.physical_extents(),
                              output.buffer->elem_size(), given_splits);

    // The real bounds of the input's m dimension are tiles of size tile_m
    // indexed by `mo`, which breaks the scheduler's source region inference.
    // Declare a virtual 1-to-1 mapping with `mo` instead, so producers of the
    // input can be fused with loops derived from it.
    sched.input_scheduler_bounds.resize(1);
    sched.input_scheduler_bounds[0].resize(
        std::min<int>(m_dim + 1, input.buffer->rank()));
    if (m_dim < input.buffer->rank()) {
      sched.input_scheduler_bounds[0][m_dim] = slinky::point(mo);
    }

    runtime.funcs.push_back({std::move(func), std::move(sched)});
    return ynn_status_success;
  };
}

namespace {

uint32_t define_transpose_a(ynn_subgraph& subgraph, index_t tile_m,
                            index_t tile_k, int32_t m_dim,
                            uint32_t input_a_id) {
  ynn_node node;
  ynn_value& output = subgraph.new_internal_value();
  ynn::define_transpose_a(subgraph, node, tile_m, tile_k, m_dim, input_a_id,
                          output.id);
  subgraph.add_node(std::move(node));
  return output.id;
}

// Radices, maximum multipliers, and step sizes for packing split factors into a
// single 32-bit integer in choose_split_factors:
//   splits = (mult_k * radix_m + mult_m) * radix_n + mult_n
//
// Bit allocation (31 bits total, fitting in positive 32-bit signed int):
// - mult_n: 11 bits (bits 0-10, [0, 2047]), multiplied by block_n (step size =
//   block_n). Max representable split_n: 2047 * block_n (e.g. 131,008 for
//   block_n = 64).
// - mult_m: 11 bits (bits 11-21, [0, 2047]), multiplied by step_m (step size =
//   16). Max representable split_m: 2047 * 16 = 32,752.
// - mult_k: 9 bits (bits 22-30, [0, 511]), multiplied by step_k (step size =
//   1024). Max representable split_k: 511 * 1024 = 523,264.
//
// Maximum packed value: (511 * 2048 + 2047) * 2048 + 2047 = 2,147,483,647
// (INT32_MAX).
constexpr index_t radix_n = 2048;  // 2^11
constexpr index_t radix_m = 2048;  // 2^11
constexpr index_t radix_k = 512;   // 2^9

constexpr index_t max_multiplier_n = radix_n - 1;
constexpr index_t max_multiplier_m = radix_m - 1;
constexpr index_t max_multiplier_k = radix_k - 1;

constexpr index_t step_m = 16;
constexpr index_t step_k = 1024;

// Trade-offs for splitting k:
// - Benefit: For very large values of k, splitting the reduction dimension
//   keeps the active working set of inputs A and B within the L1 cache,
//   preventing input cache lines from being evicted before they can be reused
//   across the m and n tile loops.
// - Cost: Splitting k across multiple serial iterations forces the
//   intermediate accumulator buffer C (m_tile x n_tile) to be written to
//   memory and reloaded for each k chunk, adding memory bandwidth and loop
//   overhead.
// - Data-type dependence: For narrow data types (e.g. INT8 with 1-byte input
//   and 4-byte INT32 accumulator, or BF16 with 2-byte input and 4-byte FP32
//   accumulator), the accumulator is 2-4x larger than the inputs, making
//   accumulator spilling much more expensive. Moreover, at k = 8192
//   (threshold for FP32), narrow inputs take only 8-16 KB (already fitting in
//   L1).
//
// Sizing rationale:
// - When `m <= step_m`, there is only a single `m` tile, so B is not reused
//   across `m` tiles and `schedule_dot` already tiles `k` within each task.
//   Avoid splitting `k` so we don't force serial threadpool dispatches, spill
//   the accumulator, or prevent loop fusion of consumers into `dot`.
// - Otherwise, we set `k_threshold` so that k-splitting only triggers when a
//   single input slice along k reaches `proxy_cache_for_k`.
// - We use half of `proxy_cache_for_k` to set the split size so that both A
//   and B fit in L1.
// - A proxy L1 cache size is used to maintain a consistent splitting behavior
//   across different machines.
index_t choose_split_k(index_t m, index_t k, size_t a_elem_size) {
  assert(a_elem_size > 0);
  constexpr index_t proxy_cache_for_k = 32 * 1024;
  const index_t k_threshold = proxy_cache_for_k / a_elem_size;
  const index_t k_split_size = k_threshold / 2;
  index_t split_k = (m > step_m && k >= k_threshold) ? k_split_size : k;
  split_k = align_up<index_t>(split_k, step_k);
  return std::min<index_t>(split_k, max_multiplier_k * step_k);
}

// The estimated duration of a task below which it is not worth running in
// parallel with other tasks: waking up threads and synchronizing with them
// costs ~5-20us per parallel loop on x86 and ARM servers.
constexpr float min_task_seconds = 16e-6f;

// Conservative estimates of the bandwidths (in bytes per second) at which one
// core streams the operands of a task from L3 or DRAM, and writes its outputs
// (to cache, which is faster). The kernel cost models are fit to L1-resident
// benchmarks, and don't account for these, which dominate small tasks: adding
// them makes the estimated duration of tasks track their measured duration
// within ~2x on x86 and ARM servers, including AMX kernels, whose cost models
// alone underestimate it by ~10x.
constexpr float task_bytes_per_second = 8e9f;
constexpr float task_output_bytes_per_second = 16e9f;

// Returns the batch dimensions (d >= 2) of `output_id` that are reduced by a
// downstream reduction (directly or through single-consumer elementwise ops),
// such as in blockwise quantization.
axes_set output_reduced_batch_dims(const ynn_subgraph& subgraph,
                                   uint32_t output_id) {
  uint32_t cur_id = output_id;
  for (int depth = 0; depth < 8; ++depth) {
    const ynn_node* consumer = nullptr;
    for (const ynn_node& node : subgraph.nodes) {
      if (!node.is_valid()) continue;
      for (uint32_t in_id : node.inputs) {
        if (in_id == cur_id) {
          if (consumer != nullptr) return {};
          consumer = &node;
          break;
        }
      }
    }
    if (consumer == nullptr) return {};
    if (const auto* reduce = std::get_if<ynn_node::reduce>(&consumer->op)) {
      axes_set reduced_batch;
      for (size_t d = 2; d < reduce->k_dims.size(); ++d) {
        if (reduce->k_dims[d]) reduced_batch[d] = true;
      }
      return reduced_batch;
    }
    if (const auto* mul_reduce =
            std::get_if<ynn_node::multiply_reduce>(&consumer->op)) {
      axes_set reduced_batch;
      for (size_t d = 2; d < mul_reduce->k_dims.size(); ++d) {
        if (mul_reduce->k_dims[d]) reduced_batch[d] = true;
      }
      return reduced_batch;
    }
    if (std::holds_alternative<ynn_node::unary_elementwise>(consumer->op) ||
        std::holds_alternative<ynn_node::binary_elementwise>(consumer->op) ||
        std::holds_alternative<ynn_node::ternary_elementwise>(consumer->op)) {
      if (consumer->outputs.size() != 1) return {};
      cur_id = consumer->outputs[0];
      continue;
    }
    return {};
  }
  return {};
}

std::tuple<index_t, index_t, index_t> choose_split_factors(
    index_t m, index_t n, index_t k, index_t block_n, size_t a_elem_size,
    size_t b_elem_bits, size_t c_elem_size, float seconds_per_mac,
    bool a_is_produced, std::optional<index_t> num_groups = std::nullopt,
    std::optional<index_t> reduced_batch = std::nullopt) {
  assert(block_n > 0);
  const bool is_ragged = num_groups.has_value();
  const bool output_batch_reduced = reduced_batch.has_value();
  const index_t batch_k =
      output_batch_reduced ? std::max<index_t>(1, *reduced_batch) : 1;

  index_t active_groups = 1;
  if (is_ragged) {
    const int64_t active_m = std::max<int64_t>(1, m);
    const int64_t active_g = std::max<int64_t>(1, *num_groups);
    // Expected distinct groups under uniform routing: m*g / (m + g - 1).
    active_groups =
        static_cast<index_t>((active_m * active_g + active_m + active_g - 2) /
                             (active_m + active_g - 1));
  }
  const index_t group_m = is_ragged ? ceil_div(m, active_groups) : m;

  index_t split_k = choose_split_k(group_m, k, a_elem_size);
  const index_t task_k = std::min(k, split_k);
  const index_t total_task_k = task_k * batch_k;

  // Partitioning sorted `row_group` into `m_tiles` contiguous M-tiles splits
  // at most `m_tiles - 1` group runs across tile boundaries.
  auto operand_seconds = [&](index_t s_m) -> float {
    index_t streamed_groups = 1;
    if (is_ragged) {
      const index_t m_tiles =
          m > 0 ? ceil_div(m, std::max<index_t>(1, std::min(m, s_m))) : 1;
      streamed_groups = std::min<index_t>(std::max<index_t>(1, m),
                                          active_groups + m_tiles - 1);
    }
    return (m * a_elem_size +
            static_cast<float>(streamed_groups) * n * b_elem_bits / 8.0f) *
           total_task_k / task_bytes_per_second;
  };
  const double a_bytes_total = static_cast<double>(m) * task_k * a_elem_size;
  const double b_bytes_total =
      (static_cast<double>(n) * task_k * b_elem_bits) / 8.0;
  const float dot_seconds =
      static_cast<float>(m) * n * total_task_k * seconds_per_mac +
      operand_seconds(m);

  // If A is produced in this pipeline (neither an external input nor a
  // constant), each task computes its rows of A and reads them back alongside
  // B and C. Cap this working set at twice the L1/L2 budget when A's O(m*k)
  // traffic is a meaningful share of total dot time, and relax the cap
  // proportionally once GEMM compute and B traffic dominate A.
  uint64_t max_produced_task_bytes = 0;
  if (a_is_produced) {
    max_produced_task_bytes = 2 * get_dot_l1_l2_budget();
    const double a_seconds = a_bytes_total / task_bytes_per_second;
    const double l2_reload_seconds =
        a_seconds * (b_bytes_total / get_cache_sizes()[1]);
    const double total_dot_seconds = dot_seconds + l2_reload_seconds;
    constexpr double min_dot_to_a_ratio = 12.0;
    if (a_seconds > 0.0 && total_dot_seconds > min_dot_to_a_ratio * a_seconds) {
      const double scale = total_dot_seconds / (min_dot_to_a_ratio * a_seconds);
      constexpr double max_task_bytes = 1024.0 * 1024.0 * 1024.0;
      max_produced_task_bytes = static_cast<uint64_t>(
          std::min<double>(max_task_bytes, max_produced_task_bytes * scale));
    }
  }
  // If k gets big, we're going to tile k anyways. It could be faster to
  // parallelize more finely, but it will waste CPU cycles due to more memory
  // traffic out of the cache.
  const index_t effective_k = std::min<index_t>(k * batch_k, step_k);

  // Considerations for task size:
  // - We want tasks to be square-ish, to maximize the number of times we can
  // use data we load from either side.
  // - Tasks shouldn't be too small, to avoid parallelism overhead.
  // - Tasks shouldn't be too large, so we get enough parallelism.
  const index_t max_tiles_1d = 32;
  const index_t min_tile = std::max<index_t>(std::min(m, n) / max_tiles_1d, 64);
  const index_t min_area_2d =
      std::min<index_t>(m, min_tile) * std::min<index_t>(n, min_tile);
  const index_t min_area_1d = ceil_div<index_t>(
      std::max<index_t>(256, std::max(m, n) / (2 * max_tiles_1d)),
      active_groups);
  const index_t min_area = std::max<index_t>(min_area_2d, min_area_1d);
  const index_t max_area = 256 * 256;
  // The maximum cost of a tile, according to the cost function (m + n) * k.
  const index_t max_cost = 1024 * 64;

  // A parameter indicating the target split_m/split_n ratio.
  // TODO(b/438841352): Figure out why we want tall skinny tiles, at least on
  // AMD Rome.
  const index_t aspect_ratio = 4;

  // When a dot's batch dimension is reduced by a downstream reduction (e.g.
  // blockwise quantization), the accumulator tile `split_m * split_n` stays
  // live across all reduced blocks and the intermediate dot output grows by
  // `split_blocks`. Keep the accumulator tile within L1 cache and prefer wide
  // contiguous N tiles before growing M.
  const uint64_t max_reduced_c_bytes =
      output_batch_reduced ? get_cache_sizes()[0] : 0;

  // Make the tile bigger, doubling the dimension that keeps it closest to
  // `aspect_ratio` (or 1:1 in ragged mode once `split_m` covers a group run,
  // where growing `split_m` adds no intra-group B reuse). Returns false if the
  // tile cannot grow further.
  auto grow = [&](bool limit_produced_a, index_t& split_m, index_t& split_n) {
    bool can_grow_m = split_m < m;
    bool can_grow_n = split_n < n;
    if (can_grow_m && limit_produced_a) {
      const index_t next_m = split_m * 2;
      const uint64_t a_bytes =
          static_cast<uint64_t>(next_m) * task_k * a_elem_size;
      const uint64_t b_bytes =
          (static_cast<uint64_t>(split_n) * task_k * b_elem_bits) / 8;
      const uint64_t c_bytes =
          static_cast<uint64_t>(next_m) * split_n * c_elem_size;
      can_grow_m = a_bytes + b_bytes + c_bytes <= max_produced_task_bytes;
    }
    if (output_batch_reduced) {
      if (can_grow_n) {
        const uint64_t next_c =
            static_cast<uint64_t>(split_m) * (split_n * 2) * c_elem_size;
        can_grow_n = next_c <= max_reduced_c_bytes;
      }
      if (can_grow_m) {
        const uint64_t next_c =
            static_cast<uint64_t>(split_m * 2) * split_n * c_elem_size;
        can_grow_m = next_c <= max_reduced_c_bytes;
      }
      if (can_grow_n) {
        split_n *= 2;
        return true;
      }
      if (can_grow_m) {
        split_m *= 2;
        return true;
      }
      return false;
    }
    const index_t eff_aspect =
        (is_ragged && split_m >= group_m) ? 1 : aspect_ratio;
    if ((eff_aspect * split_n <= split_m || !can_grow_m) && can_grow_n) {
      split_n *= 2;
    } else if ((split_m <= eff_aspect * split_n || !can_grow_n) && can_grow_m) {
      split_m *= 2;
    } else {
      return false;
    }
    return true;
  };

  // Expected distinct groups touched by a contiguous `s_m`-row slice of a
  // non-decreasing `row_group` spanning `active_groups` groups over `m` rows.
  auto tile_groups = [&](index_t s_m) -> int64_t {
    if (!is_ragged || active_groups <= 1 || m <= 1) return 1;
    const int64_t clamped_m = std::min<int64_t>(m, std::max<int64_t>(1, s_m));
    const int64_t num = (clamped_m - 1) * (active_groups - 1);
    const int64_t den = m - 1;
    return 1 + (num + den - 1) / den;
  };

  index_t split_n = std::min<index_t>(n, block_n);
  index_t split_m = std::min<index_t>(m, step_m);
  while (true) {
    if (split_n * split_m >= min_area) {
      // We've reached the minimum tile size, should we stop?
      const int64_t tile_inputs =
          static_cast<int64_t>(split_m) + tile_groups(split_m) * split_n;
      if (tile_inputs * effective_k >= max_cost ||
          split_m * split_n >= max_area) {
        // We've reached the maximum task size, we should stop.
        break;
      }
    }
    // We want to make the tile bigger, figure out which dimension to grow.
    if (!grow(a_is_produced, split_m, split_n)) break;
  }

  // Make the tasks bigger if they are too small to be worth running in
  // parallel.
  while (true) {
    index_t next_m = split_m;
    index_t next_n = split_n;
    if (!grow(/*limit_produced_a=*/false, next_m, next_n)) break;
    const index_t tasks =
        ceil_div(m, std::min(m, split_m)) * ceil_div(n, std::min(n, split_n));
    const float area =
        static_cast<float>(std::min(m, split_m)) * std::min(n, split_n);
    // The estimated duration of a task: its arithmetic (according to the cost
    // model of the kernel), plus streaming its share of the operands.
    const float task_duration_s = area * total_task_k * seconds_per_mac +
                                  operand_seconds(split_m) / tasks;
    const bool output_bound =
        area * c_elem_size / task_output_bytes_per_second > task_duration_s;

    // Stop growing if tasks are large enough or further merging hurts
    // performance:
    // - Duration: The task duration already reaches `min_task_seconds`.
    // - Full-height tasks (`split_m >= m`): Merging along n reuses no more of B
    //   and reduces streaming threads; stop if the entire dot takes >= 4
    //   minimum tasks.
    // - Output-bound tasks: If writing outputs takes longer than compute,
    //   merging rows (`next_m > split_m`) reduces threads writing outputs.
    const bool large_enough =
        task_duration_s >= min_task_seconds ||
        (split_m >= m && dot_seconds >= 4 * min_task_seconds) ||
        (output_bound && next_m > split_m);
    if (large_enough) break;
    split_m = next_m;
    split_n = next_n;
  }

  // Each M-tile boundary can split a contiguous group run and reload its B
  // weights; coarsen `split_m` until boundary splits are <= 1/8 of
  // `active_groups` (at least 256 rows), while keeping >= 8 total tasks.
  if (is_ragged && m > 0) {
    const int64_t target_m = std::min<int64_t>(
        m, std::max<int64_t>(256, 8 * static_cast<int64_t>(group_m)));
    const index_t n_tasks =
        n > 0 ? ceil_div(n, std::max<index_t>(1, std::min(n, split_n))) : 1;
    while (split_m < target_m) {
      const index_t next_m = split_m * 2;
      if (ceil_div(m, std::min(m, next_m)) * n_tasks < 8) break;
      split_m = next_m;
    }
  }

  // Balance the tasks: use the smallest splits (multiples of the steps) that
  // give the same number of tasks, so the last task in each dimension is not
  // much smaller than the others (e.g. split 133 rows as 80 + 53 rather than
  // 128 + 5). Note `block_n` is not necessarily a power of 2.
  auto balance = [](index_t extent, index_t split, index_t step) {
    if (extent <= split) return split;
    const index_t splits = ceil_div(extent, split);
    return std::min(split, ceil_div(ceil_div(extent, splits), step) * step);
  };
  split_m = balance(m, split_m, step_m);
  split_n = balance(n, split_n, block_n);

  // Ensure the split factors do not exceed the maximum representable numbers
  // in the 32-bit packing scheme (11 bits for n, 11 bits for m, 9 bits for k).
  split_n = std::min<index_t>(split_n, max_multiplier_n * block_n);
  split_m = std::min<index_t>(split_m, max_multiplier_m * step_m);
  split_k = std::min<index_t>(split_k, max_multiplier_k * step_k);
  return {split_n, split_m, split_k};
}

std::tuple<slinky::expr, slinky::expr, slinky::expr> choose_split_factors(
    ynn_runtime& runtime, slinky::expr m, slinky::expr n, slinky::expr k,
    slinky::expr block_n, size_t a_elem_size, size_t b_elem_bits,
    size_t c_elem_size, float seconds_per_mac, bool a_is_produced,
    std::optional<slinky::expr> num_groups = std::nullopt,
    std::optional<slinky::expr> reduced_batch = std::nullopt) {
  const bool is_ragged = num_groups.has_value();
  const bool output_batch_reduced = reduced_batch.has_value();
  auto impl = [=](const slinky::call* op,
                  slinky::eval_context& ctx) -> index_t {
    index_t m = evaluate(op->args[0], ctx);
    index_t n = evaluate(op->args[1], ctx);
    index_t k = evaluate(op->args[2], ctx);
    index_t block_n = evaluate(op->args[3], ctx);
    size_t arg_idx = 4;
    std::optional<index_t> g =
        is_ragged ? std::make_optional(evaluate(op->args[arg_idx++], ctx))
                  : std::nullopt;
    std::optional<index_t> rb =
        output_batch_reduced
            ? std::make_optional(evaluate(op->args[arg_idx++], ctx))
            : std::nullopt;
    auto [split_n, split_m, split_k] = choose_split_factors(
        m, n, k, block_n, a_elem_size, b_elem_bits, c_elem_size,
        seconds_per_mac, a_is_produced, g, rb);
    index_t mult_n = std::max<index_t>(1, split_n / block_n);
    index_t mult_m = std::max<index_t>(1, split_m / step_m);
    index_t mult_k = std::max<index_t>(1, split_k / step_k);
    return (mult_k * radix_m + mult_m) * radix_n + mult_n;
  };
  std::vector<slinky::expr> args = {m, n, k, block_n};
  if (num_groups.has_value()) {
    args.push_back(*num_groups);
  }
  if (reduced_batch.has_value()) {
    args.push_back(*reduced_batch);
  }
  slinky::expr splits = slinky::call::make(impl, std::move(args));

  // Extract the splits from the single 32-bit index_t result.
  splits = runtime.globals.get(splits, "dot_splits");
  slinky::expr mult_n = splits % radix_n;
  slinky::expr splits_m_k = splits / radix_n;
  slinky::expr mult_m = splits_m_k % radix_m;
  slinky::expr mult_k = splits_m_k / radix_m;
  slinky::expr split_n = slinky::max(1, slinky::min(n, mult_n * block_n));
  slinky::expr split_m = slinky::max(1, slinky::min(m, mult_m * step_m));
  slinky::expr split_k = slinky::max(1, slinky::min(k, mult_k * step_k));
  split_n = runtime.globals.get(split_n, "split_n");
  split_m = runtime.globals.get(split_m, "split_m");
  split_k = runtime.globals.get(split_k, "split_k");

  // The choose_split_factors is an opaque call behind global variables, but its
  // result has provable structure: each split is min(extent, mult * step)
  // with a multiplier in [1, max_multiplier]. Register those intervals for
  // the globals so scheduler proofs and simplifications can reason about the
  // steps without evaluating the call.
  runtime.globals.learn_bounds(
      split_m, {slinky::max(1, slinky::min(m, step_m)),
                slinky::max(1, slinky::min(m, max_multiplier_m * step_m))});
  runtime.globals.learn_bounds(
      split_n, {slinky::max(1, slinky::min(n, block_n)),
                slinky::max(1, slinky::min(n, max_multiplier_n * block_n))});
  runtime.globals.learn_bounds(
      split_k, {slinky::max(1, slinky::min(k, step_k)),
                slinky::max(1, slinky::min(k, max_multiplier_k * step_k))});

  return {split_n, split_m, split_k};
}

void learn_shape_from_b(dot_shape& shape, size_t num_k_dims,
                        const ynn_value& b) {
  shape.n = as_constant(b.extent(0)).value_or(unknown_dot_extent);
  shape.k1 = as_constant(b.extent(1)).value_or(unknown_dot_extent);
  shape.k2 = num_k_dims >= 2
                 ? as_constant(b.extent(2)).value_or(unknown_dot_extent)
                 : 1;
  shape.k3 = num_k_dims >= 3
                 ? as_constant(b.extent(3)).value_or(unknown_dot_extent)
                 : 1;
}

ynn_status always_alias_transpose(ynn_subgraph& subgraph, uint32_t& id,
                                  int dim0, int dim1) {
  const ynn_value& value = subgraph.value(id);
  if (type_element_count(value.type) != 1) {
    // We can't alias a transpose of sub-byte types.
    return ynn_status_unsupported_parameter;
  }
  const ynn_node* producer = subgraph.get_producer(id);
  if (producer && std::get_if<ynn_node::static_transpose>(&producer->op)) {
    // The producer of this pack is a transpose. If it is transposing the rows
    // and columns of the matrix (dim0 and dim1), we can handle it with packing.
    const ynn_node::static_transpose& op =
        std::get<ynn_node::static_transpose>(producer->op);
    if (!op.alias && dim0 != dim1 && dim0 >= 0 && dim1 >= 0 &&
        static_cast<size_t>(dim0) < op.permutation.size() &&
        static_cast<size_t>(dim1) < op.permutation.size()) {
      const int p0 = op.permutation[dim0];
      const int p1 = op.permutation[dim1];
      if ((p0 == dim0 && p1 == dim1) || (p0 == dim1 && p1 == dim0)) {
        // We can handle a transpose of dim0 and dim1 by fusing the transpose
        // with packing, which avoids realizing the transpose into memory, which
        // is a significant optimization. To implement this, we need to make a
        // clone of the transpose op that allows aliasing, and use that instead.
        // We don't rewrite the existing transpose op in the (unlikely) event
        // that it is used elsewhere. The existing transpose op will likely be
        // invalidated as a dead operation.
        id = YNN_INVALID_VALUE_ID;
        ynn_node node;
        define_static_transpose(subgraph, node, op.permutation,
                                producer->inputs[0], &id,
                                /*alias=*/true);
        subgraph.add_node(std::move(node));
        return ynn_status_success;
      }
    }
  }
  return ynn_status_unsupported_parameter;
}

bool is_constant(const ynn_subgraph& subgraph, uint32_t id, int depth = 5) {
  if (id == YNN_INVALID_VALUE_ID) {
    return false;
  }
  if (depth-- <= 0) {
    // We hit our limit for how far we look for constants.
    return false;
  }
  const ynn_value& value = subgraph.value(id);
  if (value.is_static()) {
    return true;
  } else if (value.is_external_input()) {
    return false;
  }
  const ynn_node* producer = subgraph.get_producer(id);
  assert(producer);
  if (std::all_of(
          producer->inputs.begin(), producer->inputs.end(),
          [&](uint32_t i) { return is_constant(subgraph, i, depth); })) {
    // If all of the inputs to the producer are constant, this will be constant
    // too.
    return true;
  }
  return false;
}

bool is_constant_or_gather_of_constant(const ynn_subgraph& subgraph,
                                       uint32_t id, int depth = 3) {
  if (is_constant(subgraph, id, depth)) {
    return true;
  }
  const ynn_node* producer = subgraph.get_producer(id);
  if (!producer) return false;
  if (const auto* gather = std::get_if<ynn_node::gather>(&producer->op)) {
    if (std::any_of(gather->axes.begin(), gather->axes.end(),
                    [](int32_t axis) { return axis < 2; })) {
      // The gathered dimensions are transposed by the pack, we can't
      // reassociate the ops.
      return false;
    }
    return is_constant(subgraph, producer->inputs[0], depth);
  }
  return false;
}

bool should_pack_b(const ynn_subgraph& subgraph, size_t num_k_dims,
                   const ynn_value& a, const ynn_value& b,
                   const dot_kernel& kernel,
                   const dot_kernel& unpacked_kernel) {
  if (!unpacked_kernel.kernel ||
      (unpacked_kernel.flags & dot_flag::unaligned_b) == 0) {
    // We need to pack B.
    return true;
  }
  if (unpacked_kernel.cost > kernel.cost * 2.0f) {
    // We think the unpacked kernel is a lot slower than the packed kernel, we
    // should pack.
    return true;
  }
  if (is_constant_or_gather_of_constant(subgraph, b.id)) {
    // TODO(dsharlet): If B is huge and static, it might cost a lot of memory to
    // pre-pack B, and it might not be so bad to just not pack it (or pack it on
    // the fly as if B were dynamic).
    return true;
  }

  const int block_m = unpacked_kernel.block_m;
  slinky::expr a_batch = 1;
  slinky::expr b_batch = 1;
  for (size_t i = num_k_dims + 1; i < a.extents.size(); ++i) {
    if (a.extent(i).defined()) a_batch *= a.extent(i);
  }
  for (size_t i = num_k_dims + 1; i < b.extents.size(); ++i) {
    if (b.extent(i).defined()) b_batch *= b.extent(i);
  }

  // How many blocks are we going to split A into?
  slinky::expr blocks_m =
      slinky::ceil_div<slinky::expr>(a.extent(num_k_dims), block_m);

  // Assuming that the cost of packing is comparable to the cost of the packed
  // dot, how many blocks should we allow to be unpacked?
  int max_unpacked_blocks = 1;
  if (kernel.cost > 0.0f && unpacked_kernel.cost > kernel.cost) {
    const float relative_penalty =
        (unpacked_kernel.cost - kernel.cost) / kernel.cost;
    max_unpacked_blocks =
        std::clamp<int>(std::round(1.0f / relative_penalty), 1, 10);
  } else {
    max_unpacked_blocks = 10;
  }

  // The packing cost is not the only thing we need to consider. The logic so
  // far assumes that memory bandwidth is similar in both cases. However, the
  // loads of unpacked data are strided.
  const int b_elem_size = type_size_bytes(b.type);
  const int block_n = unpacked_kernel.block_n;
  if ((block_n * b_elem_size) % YNN_CACHE_LINE_SIZE != 0) {
    slinky::expr b_bytes = b_batch * b_elem_size;
    for (size_t i = 0; i < num_k_dims + 1; ++i) {
      if (b.extent(i).defined()) b_bytes *= b.extent(i);
    }

    const slinky::index_t cache_budget = get_dot_cache_budgets()[1];

    // The kernel doesn't load whole cache lines. This can require much more
    // memory bandwidth than the packed case.
    if (!slinky::prove_true(b_bytes < cache_budget || b.extent(0) <= block_n)) {
      // B doesn't fit in cache, we should pack if we load it more than once.
      max_unpacked_blocks = 1;
    }
  }

  // TODO: b/579134224 - Some CPUs perform very poorly with the large strided
  // loads of B in the unpacked case. It generally seems like newer CPUs do well
  // while older CPUs perform poorly. For now, we optimize for the newer CPU
  // case by not reducing `max_unpacked_blocks` for large B.

  if (slinky::prove_true(blocks_m * a_batch <= b_batch * max_unpacked_blocks)) {
    // A is small relative to B, we should not bother packing B because we're
    // not going to read it very much, and packing itself costs a read of B.
    return false;
  }
  return true;
}

ynn_type deduce_output_type(ynn_type a_type, ynn_type b_type) {
  // The rules here are:
  // - If either input is float, the result should be float, otherwise integer.
  // - The output should be max(max(a_bits, b_bits), 32) bits wide
#ifdef YNN_ENABLE_FP64
  if (a_type == ynn_type_fp64 || b_type == ynn_type_fp64) {
    return ynn_type_fp64;
  } else  // NOLINT
#endif
      if (type_is_floating_point(a_type) || type_is_floating_point(b_type)) {
    return ynn_type_fp32;
  } else {
    assert(type_is_integral(a_type) && type_is_integral(b_type));
    return ynn_type_int32;
  }
}

bool has_calibrated_cost_model(const dot_kernel& kernel) {
  // Default uncalibrated models (5-11) and `dot_cost_avoid` (100) are
  // dimensionless sentinels, whereas fitted models are in seconds (<< 1e-6).
  return kernel.kernel && kernel.cost_model &&
         kernel.cost_model->block_overhead < 1e-3f &&
         kernel.cost_model->load_a_cost < 1e-3f &&
         kernel.cost_model->load_b_cost < 1e-3f &&
         kernel.cost_model->output_cost < 1e-3f;
}

bool bf16_rewrite_profitable(size_t m, size_t n, double total_k, double a_reuse,
                             double b_reuse, double out_batch, bool b_is_const,
                             const dot_cost_models& cost_models,
                             std::optional<bool> require_transpose_a) {
  dot_shape shape;
  shape.m = std::min<size_t>(m, 480);
  shape.n = std::min<size_t>(n, 384);
  shape.k1 = static_cast<size_t>(std::min(total_k, 256.0));
  shape.k2 = 1;
  shape.k3 = 1;

  const dot_kernel bf16_kernel = get_dot_kernel(
      {ynn_type_bf16, ynn_type_bf16, ynn_type_fp32}, cost_models, shape,
      /*dot_packed_shape=*/{}, /*required_flags=*/0, require_transpose_a);
  const dot_kernel fp32_kernel = get_dot_kernel(
      {ynn_type_fp32, ynn_type_fp32, ynn_type_fp32}, cost_models, shape,
      /*dot_packed_shape=*/{}, /*required_flags=*/0, require_transpose_a);
  if (!has_calibrated_cost_model(bf16_kernel) ||
      !has_calibrated_cost_model(fp32_kernel)) {
    return false;
  }

  const double macs = static_cast<double>(shape.m) * shape.n * shape.k1;
  const double delta_s_per_mac =
      (static_cast<double>(bf16_kernel.cost) - fp32_kernel.cost) / macs;
  if (delta_s_per_mac <= 0.0) {
    return false;
  }

  // Extra bytes per element from upcasting bf16 -> fp32:
  // - A: 2B convert read + 4B convert write + 2B extra dot read = 8B.
  // - B: widened in place by `pack_b`, which is not constant-folded (output is
  //   2x the input size). Dynamic B adds +2B packed write + 2B extra dot read =
  //   4B; constant B also adds the runtime pack_b pass (2B read + 2B write)
  //   that bf16 constant-folds away = 8B.
  constexpr double a_extra_bytes = 8.0;
  const double b_extra_bytes = b_is_const ? 8.0 : 4.0;
  const double net_s_per_mac =
      delta_s_per_mac - (a_extra_bytes / a_reuse + b_extra_bytes / b_reuse) /
                            static_cast<double>(task_bytes_per_second);
  if (net_s_per_mac <= 0.0) {
    return false;
  }
  // Because widening `pack_b` is not constant-folded, making A internal splits
  // `convert(A)` and `pack_b` so one runs as an extra top-level parallel loop
  // before `dot`. Require savings to clear that parallel barrier overhead.
  constexpr double barrier_seconds = 64.0 * min_task_seconds;
  const double total_macs = static_cast<double>(m) * n * total_k * out_batch;
  return total_macs * net_s_per_mac > barrier_seconds;
}

bool should_rewrite_bf16_to_fp32(const ynn_subgraph& subgraph,
                                 size_t num_k_dims, const ynn_value& a,
                                 const ynn_value& b, uint32_t row_group_id,
                                 const dot_cost_models& cost_models,
                                 std::optional<bool> require_transpose_a) {
  if (a.type != ynn_type_bf16 || b.type != ynn_type_bf16) {
    return false;
  }
  if ((subgraph.flags & YNN_FLAG_CONSISTENT_ARITHMETIC) != 0) {
    // Software bf16 kernels match dpbf16ps's (k+1, k+0) reduction order.
    return false;
  }
  if (!get_unary_kernel(ynn_unary_convert, ynn_type_bf16, ynn_type_fp32)) {
    return false;
  }

  const auto m_opt = a.rank() > num_k_dims ? as_constant(a.extent(num_k_dims))
                                           : std::optional<index_t>(1);
  const auto n_opt = as_constant(b.extent(0));
  if (!m_opt || !n_opt || *m_opt <= 0 || *n_opt <= 0) {
    return false;
  }

  double total_k = 1.0;
  for (size_t d = 0; d < num_k_dims; ++d) {
    const auto k_d = as_constant(b.extent(d + 1));
    if (!k_d || *k_d <= 0) {
      return false;
    }
    total_k *= static_cast<double>(*k_d);
  }

  const bool is_ragged = row_group_id != YNN_INVALID_VALUE_ID;
  double num_groups = 1.0;
  if (is_ragged) {
    const auto g_opt = as_constant(b.extent(num_k_dims + 1));
    if (!g_opt || *g_opt <= 0) {
      return false;
    }
    num_groups = static_cast<double>(*g_opt);
  }
  double a_batch = 1.0;
  double b_batch = 1.0;
  double out_batch = 1.0;
  const size_t a_batch_start = num_k_dims + 1;
  const size_t b_batch_start = num_k_dims + 1 + (is_ragged ? 1 : 0);
  const size_t max_batch_dims = std::max(
      a.rank() > a_batch_start ? a.rank() - a_batch_start : 0,
      b.rank() > b_batch_start ? b.rank() - b_batch_start : 0);
  for (size_t i = 0; i < max_batch_dims; ++i) {
    const auto a_d = (a_batch_start + i < a.rank())
                         ? as_constant(a.extent(a_batch_start + i))
                         : std::optional<index_t>(1);
    const auto b_d = (b_batch_start + i < b.rank())
                         ? as_constant(b.extent(b_batch_start + i))
                         : std::optional<index_t>(1);
    if ((a_d && *a_d <= 0) || (b_d && *b_d <= 0)) {
      return false;
    }
    if (a_d && b_d) {
      a_batch *= static_cast<double>(*a_d);
      b_batch *= static_cast<double>(*b_d);
      out_batch *= static_cast<double>(std::max(*a_d, *b_d));
    }
  }

  const double a_reuse = static_cast<double>(*n_opt) * (out_batch / a_batch);
  const double b_reuse =
      static_cast<double>(*m_opt) * (out_batch / (b_batch * num_groups));
  return bf16_rewrite_profitable(
      static_cast<size_t>(*m_opt), static_cast<size_t>(*n_opt), total_k,
      a_reuse, b_reuse, out_batch,
      is_constant_or_gather_of_constant(subgraph, b.id), cost_models,
      require_transpose_a);
}

bool maybe_rewrite_bf16_to_fp32(ynn_subgraph& subgraph, size_t num_k_dims,
                                uint32_t& input_a_id, uint32_t input_b_id,
                                uint32_t row_group_id,
                                const dot_cost_models& cost_models,
                                std::optional<bool> require_transpose_a) {
  if (!should_rewrite_bf16_to_fp32(subgraph, num_k_dims,
                                   subgraph.value(input_a_id),
                                   subgraph.value(input_b_id), row_group_id,
                                   cost_models, require_transpose_a)) {
    return false;
  }

  YNN_LOG_DEBUG() << "Rewriting bf16 dot inputs (" << input_a_id << ", "
                  << input_b_id << ") to fp32";

  uint32_t converted_a_id = YNN_INVALID_VALUE_ID;
  if (ynn_define_convert(&subgraph, input_a_id, ynn_type_fp32, &converted_a_id,
                         /*flags=*/0) != ynn_status_success) {
    return false;
  }

  input_a_id = converted_a_id;
  return true;
}

ynn_status define_dot(ynn_subgraph& subgraph, size_t num_k_dims,
                      uint32_t input_a_id, uint32_t input_b_id,
                      uint32_t input_c_id, uint32_t row_group_id,
                      uint32_t* output_id, uint32_t flags) {
  assert(subgraph.is_valid_value(input_a_id));
  assert(subgraph.is_valid_value(input_b_id));
  assert(output_id);
  if (subgraph.value(input_a_id).rank() == 0) {
    // We could support broadcasting `a` more generally. For now, broadcast a
    // scalar `a` to [1, k...], where k... are the k dimensions of `b`.
    std::vector<slinky::expr> output_extents(num_k_dims + 1);
    for (size_t d = 0; d < num_k_dims; ++d) {
      output_extents[d] = subgraph.value(input_b_id).extent(d + 1);
    }
    uint32_t broadcast_a_id = YNN_INVALID_VALUE_ID;
    ynn_node broadcast;
    define_static_broadcast(subgraph, broadcast, std::move(output_extents),
                            input_a_id, &broadcast_a_id);
    if (broadcast.is_valid()) {
      subgraph.add_node(std::move(broadcast));
    }
    input_a_id = broadcast_a_id;
  }
  const bool b_transposed =
      always_alias_transpose(subgraph, input_b_id, 0, 1) == ynn_status_success;
  const bool is_ragged = row_group_id != YNN_INVALID_VALUE_ID;
  const dot_cost_models& cost_models = ynn::get_dot_cost_models();
  const bool a_broadcast_m =
      slinky::is_one(subgraph.value(input_a_id).extent(num_k_dims)) &&
      input_c_id != YNN_INVALID_VALUE_ID &&
      subgraph.value(input_c_id).rank() >= 2 &&
      !slinky::is_one(subgraph.value(input_c_id).extent(1));
  const std::optional<bool> require_transpose_a =
      (is_ragged || a_broadcast_m) ? std::make_optional(false) : std::nullopt;

  const bool widen_b = maybe_rewrite_bf16_to_fp32(
      subgraph, num_k_dims, input_a_id, input_b_id, row_group_id, cost_models,
      require_transpose_a);

  const ynn_value& a = subgraph.value(input_a_id);
  const ynn_value& b = subgraph.value(input_b_id);
  const ynn_type c_type = deduce_output_type(a.type, b.type);
  ynn_value& c = subgraph.get_output_value(output_id, c_type);
  if (input_c_id != YNN_INVALID_VALUE_ID) {
    const ynn_value& init_c = subgraph.value(input_c_id);
    assert(init_c.type == c.type);
    (void)init_c;
  }

  // Kernel selection is an interesting problem to solve. Here are the issues
  // affecting it:
  // - The optimal kernel may depend significantly on the shape of A and/or B.
  // - We may not know the shape of A, or B
  // - We may need to choose a kernel to pack B, before we know the shape of A.
  // - A kernel has parameters that once chosen, limit the choice of kernel:
  //   - `tile_k`, `block_n` determine the layout of packed B values.
  //   - `transpose_a` requires a transpose of A be inserted into the graph.
  // - It may be be unprofitable to pack B, in which case, we should choose a
  //   kernel that does not require packing B.
  //
  // Because of all of these issues, our procedure is as follows:
  // 1. When constructing the graph (while shapes are symbolic), use any known
  //    shape parameters to estimate what the optimal kernel is. If we don't
  //    know a shape parameter, just guess the shape is big.
  // 2. Use this estimated kernel to determine the packing layout of B, and to
  //    insert a transpose of A if needed.
  // 3. When running the dot, we can attempt to find a better kernel for the
  //    shape we have (now fully known), as long as the better kernel is
  //    compatible with the packed B layout and the transposed-ness of A.

  dot_type type = {a.type, widen_b ? ynn_type_fp32 : b.type, c.type};
  dot_shape shape;
  learn_shape_from_b(shape, num_k_dims, b);
  static constexpr dot_packed_shape no_tile_k = {0, 1};
  static constexpr dot_packed_shape packed_shape = {};
  const bool symmetric_b = (flags & YNN_NODE_FLAG_SYMMETRIC_B) != 0;
  const bool consistent_arithmetic =
      (!type_is_integral(a.type) || !type_is_integral(b.type)) &&
      (subgraph.flags & YNN_FLAG_CONSISTENT_ARITHMETIC) != 0;
  uint32_t kernel_flags =
      consistent_arithmetic ? dot_flag::consistent_arithmetic : 0;
  if (symmetric_b) {
    kernel_flags |= dot_flag::symmetric_b;
  }

  // Dot kernel cost models are fit on small tiles that fit in L1 cache. We also
  // assume that the dot will be tiled such that the operands fit in L1 cache.
  // To make these assumptions more valid, we can clamp the shape used for
  // kernel selection to a small size more like to be well represented by the
  // cost model.
  shape.m = std::min<size_t>(shape.m, 480);
  shape.n = std::min<size_t>(shape.n, 384);
  shape.k1 = std::min<size_t>(shape.k1, 256);

  dot_kernel kernel = get_dot_kernel(type, cost_models, shape, packed_shape,
                                     kernel_flags, require_transpose_a);
  if (!kernel.kernel) {
    YNN_LOG_ERROR() << "Unsupported dot type {" << type.a << ", " << type.b
                    << ", " << type.c << "}";
    return ynn_status_unsupported_parameter;
  }
  dot_kernel unpacked_kernel;
  if (b_transposed || widen_b) {
    // If b is transposed or widened on the fly, use packing to perform it.
    // TODO(dsharlet): If the input is transposed, and used elsewhere, it might
    // be better to let the input be transposed, and attempt to use an unpacked
    // kernel instead. This is a tricky global optimization to make. Two
    // transposes is not ideal, but packing should make the dot faster. It would
    // be nice if we could simply describe all the ways in which something could
    // be implemented, and let a global cost optimization decide what to do...
  } else {
    unpacked_kernel = kernel;
    if (kernel.tile_k != 1) {
      unpacked_kernel = get_dot_kernel(type, cost_models, shape, no_tile_k,
                                       kernel_flags | dot_flag::unaligned_b,
                                       require_transpose_a);
    }
  }

  // Insert a packing node (if necessary).
  const bool pack_b =
      widen_b ||
      should_pack_b(subgraph, num_k_dims, a, b, kernel, unpacked_kernel);
  uint32_t packed_b_id = input_b_id;
  if (pack_b) {
    packed_b_id = define_pack_b(subgraph, type, kernel, num_k_dims, input_b_id);
  } else {
    kernel = unpacked_kernel;
  }
  const bool transpose_a = (kernel.flags & dot_flag::transpose_a) != 0;

  ynn_node node;
  if (is_ragged) {
    node.inputs = {input_a_id, input_b_id, input_c_id, row_group_id};
  } else {
    node.inputs = {input_a_id, input_b_id, input_c_id};
  }
  node.outputs = {*output_id};
  node.op = ynn_node::dot{num_k_dims, symmetric_b, pack_b, transpose_a};

  // Propagate shape.
  const size_t c_input_rank = input_c_id != YNN_INVALID_VALUE_ID
                                  ? subgraph.value(input_c_id).rank()
                                  : 0;
  int c_rank;
  if (is_ragged) {
    const ynn_value& rg = subgraph.value(row_group_id);
    c_rank = std::max<int>(
        {2, static_cast<int>(a.rank()) + 1 - static_cast<int>(num_k_dims),
         static_cast<int>(b.rank()) - static_cast<int>(num_k_dims), rg.rank(),
         static_cast<int>(c_input_rank)});
  } else if (a.rank() == 1) {
    // TODO These special cases for a rank 1 are pretty anoying, there must be a
    // more elegant generalization of a rank 1 cases.
    c_rank = std::max<size_t>(b.rank() - num_k_dims, c_input_rank);
  } else {
    c_rank = std::max<size_t>(std::max(a.rank(), b.rank()) + 1 - num_k_dims,
                              c_input_rank);
  }
  c.extents.clear();
  c.extents.resize(c_rank);

  // The operation is
  //
  //   output(j, ...) = c(j, ...)
  //   output(j, ...) += a(k1, k2, k3, ...) * b(j, k1, k2, k3, ...)
  //
  // So we grab the two dimensions we know, and then propagate the elementwise
  // batch dimensions.

  // inputs `b` and `c` have an elementwise dimension 0.
  subgraph.infer_elementwise_shape(node, 1, 0, 0, 0);
  subgraph.infer_elementwise_shape(node, 2, 0, 0, 0);
  slinky::expr b_n_dim = b.extent(0);
  slinky::expr c_n_dim = c.extent(0);
  const auto b_n_c = as_constant(b_n_dim);
  const auto c_n_c = as_constant(c_n_dim);
  if (b_n_c && c_n_c && *b_n_c != *c_n_c) {
    YNN_LOG_ERROR() << "dimension 0 (" << *c_n_c
                    << ") of output does not match dimension 0 (" << *b_n_c
                    << ") of input_b";
    return ynn_status_invalid_parameter;
  }
  node.add_check(b_n_dim == c_n_dim,
                 {"dimension 0 (", c_n_dim, ") of ", ynn_node::output_idx{0},
                  " does not match dimension 0 (", b_n_dim, ") of ",
                  ynn_node::input_idx{1}});

  if (is_ragged) {
    assert(c_rank >= 2);
    subgraph.infer_elementwise_shape(node, 0, 0, num_k_dims, 1);
    subgraph.infer_elementwise_shape(node, 2, 0, 1, 1);
    slinky::expr rg_dim0 = subgraph.value(row_group_id).extent(0);
    node.add_check(rg_dim0 == 1, {"dimension 0 (", rg_dim0, ") of ",
                                  ynn_node::input_idx{3}, " must be 1"});
    subgraph.infer_elementwise_shape(node, 3, 0, 1, 1);
    for (size_t d = 2; d < c_rank; ++d) {
      subgraph.infer_elementwise_shape(node, 0, 0, d + num_k_dims - 1, d);
      subgraph.infer_elementwise_shape(node, 1, 0, d + num_k_dims, d);
      subgraph.infer_elementwise_shape(node, 2, 0, d, d);
      subgraph.infer_elementwise_shape(node, 3, 0, d, d);
    }
  } else {
    if (c_rank >= 2) {
      subgraph.infer_elementwise_shape(node, 0, 0, num_k_dims, 1);
      subgraph.infer_elementwise_shape(node, 2, 0, 1, 1);
    }

    // The rest of the dimensions are elementwise.
    for (size_t d = 2; d < c_rank; ++d) {
      subgraph.infer_elementwise_shape(node, 0, 0, d + num_k_dims - 1, d);
      subgraph.infer_elementwise_shape(node, 1, 0, d + num_k_dims - 1, d);
      subgraph.infer_elementwise_shape(node, 2, 0, d, d);
    }
  }

  // The k-dims must match.
  for (int d = 0; d < num_k_dims; ++d) {
    slinky::expr a_k_dim = a.extent(d);
    slinky::expr b_k_dim = b.extent(d + 1);
    node.add_check(
        a_k_dim == b_k_dim,
        {"reduction dimension ", d, " (", a_k_dim, ") of ",
         ynn_node::input_idx{0}, ") does not match reduction dimension ", d + 1,
         " (", b_k_dim, ") of ", ynn_node::input_idx{1}});
  }

  // After shape inference, replace input_b with packed_b in the node.
  // TODO(dsharlet): With a better API for `infer_elementwise_shape`, we
  // wouldn't need to put input_b into the inputs in the first place.
  node.inputs[1] = packed_b_id;

  if (transpose_a) {
    // The kernel we want to use has a transposed a.
    // By definition, `m_dim` is the first dimension after the k dims.
    const int m_dim = num_k_dims;
    always_alias_transpose(subgraph, input_a_id, 0, m_dim);
    node.inputs[0] = define_transpose_a(subgraph, kernel.tile_m, kernel.tile_k,
                                        m_dim, input_a_id);
  }

  // If we're using an unpacked kernel, we'll be reading columns of B, make sure
  // that we read at least a cache line at a time.
  const int b_elem_size = type_size_bytes(type.b);
  const int block_n_unpacked =
      std::max<int>(YNN_CACHE_LINE_SIZE / b_elem_size, unpacked_kernel.block_n);
  // Estimate the throughput of the kernel we expect to run from its cost model
  // (for the shape it was selected for), to decide how small tasks can be.
  const float seconds_per_mac =
      kernel.cost /
      (static_cast<float>(std::max<size_t>(1, shape.m)) *
       std::max<size_t>(1, shape.n) * std::max<size_t>(1, shape.k1));
  node.create = [block_n_unpacked, seconds_per_mac, tile_k = kernel.tile_k,
                 tile_m = kernel.tile_m](const ynn_node& node,
                                         ynn_runtime& runtime) {
    const ynn_node::dot& op = std::get<ynn_node::dot>(node.op);
    const size_t num_k_dims = op.num_k_dims;
    const bool symmetric_b = op.symmetric_b;
    const bool pack_b = op.pack_b;
    const bool transpose_a = op.transpose_a;
    const bool is_ragged = node.inputs.size() > 3;
    ynn_runtime_value& input_a = runtime.value(node.inputs[0]);
    ynn_runtime_value& input_b = runtime.value(node.inputs[1]);
    ynn_runtime_value input_c;
    if (node.inputs[2] != YNN_INVALID_VALUE_ID) {
      input_c = runtime.value(node.inputs[2]);
    } else {
      input_c.buffer = runtime.null_buffer();
    }
    ynn_runtime_value& output = runtime.value(node.outputs[0]);

    if (!transpose_a) {
      require_contiguous(*input_a.buffer, 1);
    }
    if (pack_b) {
      require_contiguous(*input_b.buffer, 3);
    } else {
      require_contiguous(*input_b.buffer, 1);
    }
    output.make_buffer(runtime);

    std::vector<slinky::var> output_dims =
        runtime.globals.make_dims(output.rank());
    slinky::var j = output_dims[0];

    slinky::buffer_expr_ptr reduction_buffer = slinky::buffer_expr::make(
        runtime.globals.symbols, "reduction", num_k_dims, 0);

    std::vector<slinky::var> all_dims;
    std::vector<slinky::var> reduction_dims;
    std::vector<slinky::expr> all_extents;
    all_dims.reserve(num_k_dims + output.rank());
    reduction_dims.reserve(num_k_dims);
    all_extents.reserve(num_k_dims + output.rank());

    int reduction_dim = 0;
    for (size_t d = 0; d < num_k_dims; ++d) {
      slinky::var r_dim = runtime.globals.make_reduction_dim(reduction_dim);
      all_dims.push_back(r_dim);
      reduction_dims.push_back(r_dim);

      const int a_k_dim = transpose_a ? 2 : 0;
      slinky::expr k_extent = input_a.extent(a_k_dim + d);
      if (transpose_a && d == 0) {
        // When A is transposed, its K1 dimension is split into blocks of size
        // tile_k. The logical extent of the reduction dimension should be the
        // total number of elements, so we multiply the number of blocks by the
        // block size.
        k_extent *= tile_k;
      }
      all_extents.push_back(k_extent);

      reduction_buffer->dim(reduction_dim).bounds =
          slinky::min_extent(0, slinky::max(k_extent, 1));
      reduction_buffer->dim(reduction_dim).stride = 0;
      reduction_buffer->dim(reduction_dim).fold_factor = slinky::dim::unfolded;
      ++reduction_dim;
    }

    for (int i = 0; i < output.rank(); ++i) {
      all_dims.push_back(output_dims[i]);
      all_extents.push_back(output.extent(i));
    }

    // A: We need all of the k dims, i is elementwise.
    const int num_a_k_dims = num_k_dims + (transpose_a ? 2 : 0);
    slinky::box_expr a_bounds(std::min<int>(input_a.rank(), num_a_k_dims));
    slinky::box_expr a_crop(a_bounds.size());
    if (transpose_a) {
      a_bounds[0] = all_bounds(input_a.physical_extent(0));
      a_bounds[1] = all_bounds(input_a.physical_extent(1));
      a_bounds[2] = slinky::point(slinky::simplify(reduction_dims[0] / tile_k));
      a_crop[2] = all_bounds(input_a.physical_extent(2));
      for (size_t d = 1; d < num_k_dims; ++d) {
        a_bounds[2 + d] = slinky::point(reduction_dims[d]);
        a_crop[2 + d] = all_bounds(input_a.physical_extent(2 + d));
      }
      if (output_dims.size() >= 2) {
        slinky::var i = output_dims[1];
        a_bounds.push_back(slinky::point(i) / tile_m);
      } else {
        a_bounds.push_back(slinky::point(0));
      }
    } else {
      for (size_t d = 0; d < a_bounds.size(); ++d) {
        a_bounds[d] = slinky::point(reduction_dims[d]);
        a_crop[d] = all_bounds(input_a.physical_extent(d));
      }
    }

    const int b_k1_dim = pack_b ? 2 : 1;
    const int b_n_dim = pack_b ? 3 : 0;
    const int b_k2_dim = pack_b ? 3 : 1;

    // B: We need all of the k dims, j is elementwise.
    slinky::box_expr b_bounds(num_k_dims + b_k2_dim);
    slinky::box_expr b_crop(b_bounds.size());
    if (pack_b) {
      b_bounds[0] = all_bounds(input_b.physical_extent(0));  // ki
      b_bounds[1] = all_bounds(input_b.physical_extent(1));  // ni
    }
    // When we split a packed dimension, the inner part of the split remains
    // packed, but the outer part is not.
    const index_t b_tile_k = pack_b ? tile_k : 1;
    b_bounds[b_k1_dim] =
        slinky::point(slinky::simplify(reduction_dims[0] / b_tile_k));
    b_crop[b_k1_dim] = all_bounds(input_b.physical_extent(b_k1_dim));
    b_bounds[b_n_dim] =
        slinky::point(j) / (pack_b ? input_b.physical_extent(1) : 1);
    for (size_t d = 1; d < num_k_dims; ++d) {
      b_bounds[b_k2_dim + d] = slinky::point(reduction_dims[d]);
      b_crop[b_k2_dim + d] = all_bounds(input_b.physical_extent(b_k2_dim + d));
    }

    // C: Elementwise
    slinky::box_expr c_bounds;
    if (input_c.rank() >= 1) {
      c_bounds.push_back(elementwise_bounds(j, input_c.extents[0]));
    }

    // Batch dims are elementwise too.
    if (is_ragged) {
      const size_t b_g_dim = b_k2_dim + num_k_dims;
      if (b_g_dim < input_b.rank()) {
        b_bounds.push_back(all_bounds(input_b.physical_extent(b_g_dim)));
      }
    }
    for (size_t i = 1; i < output_dims.size(); ++i) {
      if (transpose_a) {
        if (i >= 2 && i + num_a_k_dims - 1 < input_a.rank()) {
          a_bounds.push_back(elementwise_bounds(
              output_dims[i], input_a.extents[i + num_a_k_dims - 1]));
        }
      } else {
        if (i + num_a_k_dims - 1 < input_a.rank()) {
          a_bounds.push_back(elementwise_bounds(
              output_dims[i], input_a.extents[i + num_a_k_dims - 1]));
        }
      }
      if (i >= 2) {
        const size_t b_batch_dim =
            b_k2_dim + num_k_dims + (is_ragged ? 1 : 0) + (i - 2);
        if (b_batch_dim < input_b.rank()) {
          b_bounds.push_back(
              elementwise_bounds(output_dims[i], input_b.extents[b_batch_dim]));
        }
      }
      if (i < input_c.rank()) {
        c_bounds.push_back(
            elementwise_bounds(output_dims[i], input_c.extents[i]));
      }
    }

    while (a_bounds.size() < input_a.rank()) {
      a_bounds.push_back(slinky::point(0));
    }
    while (b_bounds.size() < input_b.rank()) {
      b_bounds.push_back(slinky::point(0));
    }
    while (c_bounds.size() < input_c.rank()) {
      c_bounds.push_back(slinky::point(0));
    }

    assert(a_bounds.size() == input_a.rank());
    assert(b_bounds.size() == input_b.rank());
    assert(c_bounds.size() == input_c.rank());

    slinky::call_stmt::attributes attrs;
    attrs.name = node.to_string();
    // Allow the input_c and output to be computed in-place, which means we
    // don't need to initialize the accumulator.
    if (allow_in_place(input_c.id, output.id, *runtime.subgraph)) {
      attrs.allow_in_place = (1 << 2);
    }
    dot_type dot_type = {input_a.type, input_b.type, output.type};
    const bool consistent_arithmetic =
        (!type_is_integral(input_a.type) || !type_is_integral(input_b.type)) &&
        (runtime.subgraph->flags & YNN_FLAG_CONSISTENT_ARITHMETIC) != 0;
    const int thread_count =
        runtime.threadpool() ? runtime.threadpool()->thread_count() + 1 : 1;
    std::vector<slinky::func::input> inputs = {
        {input_a.buffer, std::move(a_bounds), std::move(a_crop)},
        {input_b.buffer, std::move(b_bounds), std::move(b_crop)},
        {input_c.buffer, std::move(c_bounds)},
    };
    slinky::call_stmt::callable impl;
    if (is_ragged) {
      const ynn_runtime_value& rg = runtime.value(node.inputs[3]);
      slinky::box_expr rg_bounds;
      slinky::box_expr rg_crop;
      if (rg.rank() >= 1) {
        rg_bounds.push_back(slinky::point(0));
      }
      if (output_dims.size() >= 2 && rg.rank() >= 2) {
        if (rg.extents[1].defined()) {
          rg_bounds.push_back(
              slinky::bounds(output_dims[1] - 1, output_dims[1]));
          rg_crop.resize(2);
          rg_crop[1] = all_bounds(rg.physical_extent(1));
        } else {
          rg_bounds.push_back(slinky::point(0));
        }
      }
      for (size_t i = 2; i < output_dims.size() && i < rg.rank(); ++i) {
        rg_bounds.push_back(elementwise_bounds(output_dims[i], rg.extents[i]));
      }
      rg_bounds.resize(rg.rank(), slinky::point(0));
      assert(rg_bounds.size() == rg.rank());
      inputs.push_back({rg.buffer, std::move(rg_bounds), std::move(rg_crop)});
      impl = make_dot_impl<dot_mode::ragged>(dot_type, consistent_arithmetic,
                                             symmetric_b, transpose_a, pack_b,
                                             num_k_dims, thread_count);
    } else {
      impl = make_dot_impl(dot_type, consistent_arithmetic, symmetric_b,
                           transpose_a, pack_b, num_k_dims, thread_count);
    }
    auto func = slinky::func(std::move(impl), std::move(inputs),
                             {{output.buffer, output_dims},
                              {reduction_buffer, std::move(reduction_dims)}},
                             {}, std::move(attrs));

    slinky::expr block_n = pack_b ? input_b.extent(1) : block_n_unpacked;
    slinky::expr n = output.extent(0);
    slinky::expr m = output.extent(1);

    // Compute k from b because it is more likely to be constant.
    slinky::expr k = input_b.extent(b_k1_dim);
    if (pack_b) {
      k *= input_b.extent(0);
    }
    for (size_t d = 1; d < num_k_dims; ++d) {
      k *= input_b.extent(b_k2_dim + d);
    }

    std::optional<slinky::expr> num_groups =
        is_ragged ? std::make_optional(input_b.extent(b_k2_dim + num_k_dims))
                  : std::nullopt;
    std::optional<slinky::expr> reduced_batch;
    if (output.rank() > 2 && output.is_internal()) {
      const axes_set reduced_dims =
          output_reduced_batch_dims(*runtime.subgraph, output.id);
      if (reduced_dims.any()) {
        slinky::expr batch = 1;
        for (size_t d = 2; d < output.rank(); ++d) {
          if (reduced_dims[d] && output.extents[d].defined()) {
            batch *= output.extents[d];
          }
        }
        reduced_batch = slinky::simplify(batch);
      }
    }
    auto [split_n, split_m, split_k] = choose_split_factors(
        runtime, m, n, k, block_n, type_size_bytes(input_a.type),
        type_size_bits(input_b.type), type_size_bytes(output.type),
        seconds_per_mac, input_a.is_internal(), num_groups, reduced_batch);

    const int rank = output.rank();
    const bool is_split_k = slinky::prove_true(split_k < k);
    std::vector<int> loop_order;
    // We need to choose whether m or n is an outermost loop. n outermost allows
    // fusing producers of B, while m outermost allows fusing producers of A.
    // We should prefer fusing the larger of A or B if both are candidates for
    // fusion.
    // TODO: b/555814090 - More sophisticated automatic scheduling would help.
    const bool n_outer =
        rank >= 2 && !input_b.is_static() &&
        (!input_a.is_internal() || !slinky::prove_true(n < m));
    if (is_split_k) {
      if (n_outer) {
        loop_order.push_back(num_k_dims + 1);  // m (innermost)
        loop_order.push_back(num_k_dims);      // n
      } else {
        loop_order.push_back(num_k_dims);  // n (innermost)
        if (rank >= 2) {
          loop_order.push_back(num_k_dims + 1);  // m
        }
      }
      for (size_t i = 0; i < num_k_dims; ++i) {
        loop_order.push_back(i);  // k (outermost reduction loop)
      }
      for (size_t i = 2; i < rank; ++i) {
        loop_order.push_back(num_k_dims + i);  // batch dims (outermost)
      }
    } else if (n_outer) {
      loop_order.resize(num_k_dims + 2);
      for (size_t i = 0; i < loop_order.size(); ++i) {
        loop_order[i] = i;
      }
      // Loop over n first so we don't redundantly compute the packing for
      // each split of m.
      std::swap(loop_order[num_k_dims], loop_order[num_k_dims + 1]);
    }

    // Provide splits only for the reduction dims and n/m. The batch dims come
    // after these in all_dims and are intentionally left out: make_schedule
    // auto-computes a cache-aware tile for them.
    std::vector<slinky::expr> splits;

    // If output is rank >= 2, we want to split n, m, and k. Otherwise, we only
    // split n and k (e.g. fully-connected layers).
    if (is_split_k) {
      splits.push_back(split_k);
    } else {
      splits.push_back({});
    }
    for (size_t i = 1; i < num_k_dims; ++i) {
      // Do not create loops for the remaining k dims.
      splits.push_back({});
    }
    splits.push_back(split_n);
    if (output.rank() >= 2) {
      splits.push_back(split_m);
    }

    auto sched = runtime.make_schedule(
        all_dims, all_extents, output.buffer->elem_size(), splits, loop_order);

    // Set loop split priorities for the two innermost dot loops.
    for (size_t dim_idx = 0; dim_idx < std::min<size_t>(output_dims.size(), 2);
         ++dim_idx) {
      const ynn::step_priority priority =
          (dim_idx == 0 ? pack_b : (transpose_a && tile_m > 1))
              ? ynn::step_priority::required
              : ynn::step_priority::preferred;
      slinky::var sym = output_dims[dim_idx];
      for (size_t i = 0; i < sched.loop_splits.size(); ++i) {
        if (sched.loop_splits[i].var == sym) {
          sched.loop_splits[i].priority = priority;
          break;
        }
      }
    }

    // The real bounds of the packed input's blocks_n dimension are block
    // indices (j / block_n), which breaks the scheduler's source region
    // inference. Declare a virtual 1-to-1 mapping with `j` instead, so the
    // pack (and anything feeding it) can be fused with loops derived from j.
    sched.input_scheduler_bounds.resize(2);
    if (pack_b) {
      sched.input_scheduler_bounds[1].resize(4);
      sched.input_scheduler_bounds[1][3] = slinky::point(j);
    }
    if (transpose_a) {
      sched.input_scheduler_bounds[0].resize(num_a_k_dims + 1);
      if (output_dims.size() >= 2) {
        slinky::var i = output_dims[1];
        sched.input_scheduler_bounds[0][num_a_k_dims] = slinky::point(i);
      }
    }

    runtime.funcs.push_back({std::move(func), std::move(sched)});
    return ynn_status_success;
  };

  subgraph.add_node(std::move(node));
  return ynn_status_success;
}

ynn_status define_dot_api(const char* name, ynn_subgraph_t subgraph,
                          size_t num_k_dims, uint32_t input_a_id,
                          uint32_t input_b_id, uint32_t input_c_id,
                          uint32_t row_group_id, bool is_ragged,
                          uint32_t* output_id, uint32_t flags) {
  // Validate arguments.
  YNN_RETURN_IF_ERROR(validate_subgraph(name, subgraph));
  YNN_RETURN_IF_ERROR(
      validate_input_tensor(name, subgraph, "input_a_id", input_a_id));
  YNN_RETURN_IF_ERROR(
      validate_input_tensor(name, subgraph, "input_b_id", input_b_id));
  YNN_RETURN_IF_ERROR(validate_input_tensor(name, subgraph, "input_c_id",
                                            input_c_id, /*optional=*/true));
  YNN_RETURN_IF_ERROR(validate_input_tensor(
      name, subgraph, "row_group_id", row_group_id, /*optional=*/!is_ragged));
  YNN_RETURN_IF_ERROR(
      validate_output_tensor(name, subgraph, "output_id", output_id));

  if (num_k_dims == 0 || num_k_dims > 3) {
    YNN_LOG_ERROR() << "For node `" << name
                    << "`, `num_k_dims` must be in [1, 3], got " << num_k_dims;
    return ynn_status_invalid_parameter;
  }

  const ynn_value& a_orig = subgraph->value(input_a_id);
  const ynn_value& b_orig = subgraph->value(input_b_id);
  if (row_group_id != YNN_INVALID_VALUE_ID) {
    if (a_orig.rank() <= num_k_dims) {
      YNN_LOG_ERROR() << "For node `" << name << "`, `input_a_id` rank ("
                      << a_orig.rank() << ") must be > `num_k_dims` ("
                      << num_k_dims << ")";
      return ynn_status_invalid_parameter;
    }
    if (b_orig.rank() <= num_k_dims + 1) {
      YNN_LOG_ERROR() << "For node `" << name << "`, `input_b_id` rank ("
                      << b_orig.rank() << ") must be > `num_k_dims + 1` ("
                      << (num_k_dims + 1) << ")";
      return ynn_status_invalid_parameter;
    }
    const ynn_value& rg = subgraph->value(row_group_id);
    if (rg.type != ynn_type_int32 || rg.rank() < 2) {
      YNN_LOG_ERROR() << "For node `" << name
                      << "`, `row_group_id` must be rank >= 2 int32";
      return ynn_status_invalid_parameter;
    }
    const auto rg_dim0 = as_constant(rg.extent(0));
    if (rg_dim0 && *rg_dim0 != 1) {
      YNN_LOG_ERROR() << "For node `" << name
                      << "`, dimension 0 of `row_group_id` (" << *rg_dim0
                      << ") must be 1";
      return ynn_status_invalid_parameter;
    }
  }
  if (a_orig.rank() > 0) {
    for (size_t d = 0; d < num_k_dims; ++d) {
      const auto a_k = as_constant(a_orig.extent(d));
      const auto b_k = as_constant(b_orig.extent(d + 1));
      if (a_k && b_k && *a_k != *b_k) {
        YNN_LOG_ERROR() << "For node `" << name << "`, reduction dimension "
                        << d << " (" << *a_k << ") of `input_a_id` does not "
                        << "match reduction dimension " << (d + 1) << " ("
                        << *b_k << ") of `input_b_id`";
        return ynn_status_invalid_parameter;
      }
    }
  }

  if (input_c_id != YNN_INVALID_VALUE_ID) {
    const ynn_value& input_c = subgraph->value(input_c_id);
    if (input_c.rank() > 0 && input_c.extents[0].defined()) {
      const auto b_n = as_constant(b_orig.extent(0));
      const auto c_n = as_constant(input_c.extent(0));
      if (b_n && c_n && *b_n != *c_n) {
        YNN_LOG_ERROR() << "For node `" << name << "`, dimension 0 (" << *c_n
                        << ") of `input_c_id` does not match dimension 0 ("
                        << *b_n << ") of `input_b_id`";
        return ynn_status_invalid_parameter;
      }
    }
  }

  // TODO: b/531861696 - This and other dot graph rewrites should be done in a
  // separate graph optimization pass.
  uint32_t add_c_id = YNN_INVALID_VALUE_ID;
  if (input_c_id != YNN_INVALID_VALUE_ID &&
      (!is_ragged ||
       slinky::prove_true(subgraph->value(row_group_id).extent(1) == 1))) {
    const ynn_value& input_c = subgraph->value(input_c_id);
    if (a_orig.rank() != 1 &&
        slinky::prove_true(a_orig.extent(num_k_dims) == 1) &&
        !slinky::prove_true(a_orig.extent(num_k_dims) == input_c.extent(1))) {
      // If `a` broadcasts in `m` and `c` has `m > 1`, compute `dot(a, b)` first
      // and let `add` broadcast `m` instead of redundantly computing the
      // broadcasted dot output.
      add_c_id = input_c_id;
      input_c_id = YNN_INVALID_VALUE_ID;
    }
  }

  // TODO: b/531861696 - This and other dot graph rewrites should be done in a
  // separate graph optimization pass.
  maybe_rewrite_input_a_to_uint8(*subgraph, input_a_id, input_b_id, input_c_id,
                                 row_group_id, num_k_dims);
  const ynn_value& a = subgraph->value(input_a_id);
  const ynn_value& b = subgraph->value(input_b_id);
  const ynn_type c_type = deduce_output_type(a.type, b.type);

  auto maybe_convert_c = [&](uint32_t& c_id) -> ynn_status {
    if (c_id != YNN_INVALID_VALUE_ID) {
      const ynn_value& input_c = subgraph->value(c_id);
      if (input_c.type != c_type) {
        uint32_t input_c_converted_id = YNN_INVALID_VALUE_ID;
        YNN_RETURN_IF_ERROR(ynn_define_convert(subgraph, c_id, c_type,
                                               &input_c_converted_id, flags));
        c_id = input_c_converted_id;
      }
    }
    return ynn_status_success;
  };
  YNN_RETURN_IF_ERROR(maybe_convert_c(input_c_id));
  YNN_RETURN_IF_ERROR(maybe_convert_c(add_c_id));

  uint32_t dot_output_id = *output_id;
  uint32_t convert_to_id = YNN_INVALID_VALUE_ID;
  if (dot_output_id != YNN_INVALID_VALUE_ID) {
    const ynn_value& c = subgraph->value(dot_output_id);
    if (c.type != c_type) {
      // The type we want to compute is different from the output type. We're
      // going to compute the result into an intermediate tensor, and insert
      // a convert to the actual output_id after.
      convert_to_id = dot_output_id;

      // Just let define_dot make the output.
      dot_output_id = YNN_INVALID_VALUE_ID;
    }
  }

  if (add_c_id != YNN_INVALID_VALUE_ID) {
    uint32_t inner_dot_output_id = YNN_INVALID_VALUE_ID;
    YNN_RETURN_IF_ERROR(define_dot(*subgraph, num_k_dims, input_a_id,
                                   input_b_id, input_c_id, row_group_id,
                                   &inner_dot_output_id, flags));
    YNN_RETURN_IF_ERROR(ynn_define_binary(subgraph, ynn_binary_add,
                                          inner_dot_output_id, add_c_id,
                                          &dot_output_id, 0));
  } else {
    YNN_RETURN_IF_ERROR(define_dot(*subgraph, num_k_dims, input_a_id,
                                   input_b_id, input_c_id, row_group_id,
                                   &dot_output_id, flags));
  }

  if (convert_to_id != YNN_INVALID_VALUE_ID) {
    // We decided above to compute the output into an intermediate tensor, and
    // convert it to the output here.
    YNN_RETURN_IF_ERROR(ynn_define_unary(subgraph, ynn_unary_convert,
                                         dot_output_id, &convert_to_id, flags));
    *output_id = convert_to_id;
  } else {
    *output_id = dot_output_id;
  }

  return ynn_status_success;
}

}  // namespace

bool prefer_fp32_dot_for_bf16() {
  if (!get_unary_kernel(ynn_unary_convert, ynn_type_bf16, ynn_type_fp32)) {
    return false;
  }
  return bf16_rewrite_profitable(/*m=*/1024, /*n=*/1024, /*total_k=*/512.0,
                                 /*a_reuse=*/1024.0, /*b_reuse=*/1024.0,
                                 /*out_batch=*/1.0, /*b_is_const=*/true,
                                 get_dot_cost_models(), std::nullopt);
}

extern "C" {

ynn_status ynn_define_dot(ynn_subgraph_t subgraph, size_t num_k_dims,
                          uint32_t input_a_id, uint32_t input_b_id,
                          uint32_t input_c_id, uint32_t* output_id,
                          uint32_t flags) {
  return define_dot_api("dot", subgraph, num_k_dims, input_a_id, input_b_id,
                        input_c_id, /*row_group_id=*/YNN_INVALID_VALUE_ID,
                        /*is_ragged=*/false, output_id, flags);
}

ynn_status ynn_define_ragged_dot(ynn_subgraph_t subgraph, size_t num_k_dims,
                                 uint32_t input_a_id, uint32_t input_b_id,
                                 uint32_t input_c_id, uint32_t row_group_id,
                                 uint32_t* output_id, uint32_t flags) {
  return define_dot_api("ragged_dot", subgraph, num_k_dims, input_a_id,
                        input_b_id, input_c_id, row_group_id,
                        /*is_ragged=*/true, output_id, flags);
}

}  // extern "C"

}  // namespace ynn
