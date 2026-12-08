// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/subgraph/subgraph.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#ifdef YNN_ENABLE_PERFETTO
#include "ynnpack/subgraph/perfetto.h"
#endif
#include "ynnpack/base/algorithm.h"
#include "ynnpack/base/base.h"
#include "ynnpack/base/bfloat16.h"
#include "ynnpack/base/fp8.h"
#include "ynnpack/base/half.h"
#include "ynnpack/base/log.h"
#include "ynnpack/base/to_string.h"
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/kernels/ternary/ternary.h"
#include "ynnpack/subgraph/get_tensor_shape.h"
#include "ynnpack/subgraph/runtime.h"
#include "ynnpack/subgraph/tensor.h"
#include "slinky/base/ref_count.h"
#include "slinky/base/thread_pool.h"
#include "slinky/builder/simplify.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/evaluate.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/print.h"

namespace ynn {

// Validation helpers for public APIs.
ynn_status validate_subgraph(const char* node, ynn_subgraph_t subgraph) {
  if (subgraph == nullptr) {
    YNN_LOG_ERROR() << "For node `" << node << "`, subgraph must be non-null";
    return ynn_status_invalid_parameter;
  }
  return ynn_status_success;
}

ynn_status validate_rank(const char* node, const char* rank_of, size_t rank) {
  if (rank > YNN_MAX_TENSOR_RANK) {
    YNN_LOG_ERROR() << "For node `" << node << "`, rank " << rank
                    << " of tensor `" << rank_of
                    << "` exceeds YNN_MAX_TENSOR_RANK " << YNN_MAX_TENSOR_RANK;
    return ynn_status_unsupported_parameter;
  }
  return ynn_status_success;
}

ynn_status validate_axis(const char* node, const char* axis_of, int rank,
                         int32_t axis) {
  if (axis < -rank || axis >= rank) {
    YNN_LOG_ERROR() << "For node `" << node << "`, axis " << axis
                    << " exceeds rank " << rank << " of tensor `" << axis_of
                    << "`";
    return ynn_status_invalid_parameter;
  }
  return ynn_status_success;
}

ynn_status validate_input_tensor(const char* node, ynn_subgraph_t subgraph,
                                 const char* name, uint32_t id, bool optional) {
  if (optional && id == YNN_INVALID_VALUE_ID) {
    return ynn_status_success;
  }
  if (!subgraph->is_valid_value(id)) {
    YNN_LOG_ERROR() << "For node `" << node << "`, tensor ID " << id
                    << " is not valid for tensor `" << name << "`";
    return ynn_status_invalid_parameter;
  }
  return ynn_status_success;
}

ynn_status validate_input_tensor_array(const char* node,
                                       ynn_subgraph_t subgraph,
                                       const char* name, size_t count,
                                       const uint32_t* ids, bool allow_empty) {
  if (!allow_empty && count == 0) {
    YNN_LOG_ERROR() << "For node `" << node << "`, input array `" << name
                    << "` must be non-empty";
    return ynn_status_invalid_parameter;
  }
  if (count > 0 && ids == nullptr) {
    YNN_LOG_ERROR() << "For node `" << node << "`, input array `" << name
                    << "` must be non-null if count is " << count;
    return ynn_status_invalid_parameter;
  }
  for (size_t i = 0; i < count; ++i) {
    if (!subgraph->is_valid_value(ids[i])) {
      YNN_LOG_ERROR() << "For node `" << node << "`, tensor ID " << ids[i]
                      << " is not valid for tensor `" << name << "[" << i
                      << "]`";
      return ynn_status_invalid_parameter;
    }
  }
  return ynn_status_success;
}

ynn_status validate_output_tensor(const char* node, ynn_subgraph_t subgraph,
                                  const char* name, uint32_t* id_out) {
  if (id_out == nullptr) {
    YNN_LOG_ERROR() << "For node `" << node << "`, output `" << name
                    << "` must be non-null";
    return ynn_status_invalid_parameter;
  }
  if (*id_out != YNN_INVALID_VALUE_ID && !subgraph->is_valid_value(*id_out)) {
    YNN_LOG_ERROR() << "For node `" << node << "`, tensor ID " << *id_out
                    << " is not valid for tensor `" << name << "`";
    return ynn_status_invalid_parameter;
  }
  return ynn_status_success;
}

ynn_status validate_output_tensor_array(const char* node,
                                        ynn_subgraph_t subgraph,
                                        const char* name, size_t count,
                                        uint32_t* ids_out, bool allow_empty) {
  if (!allow_empty && count == 0) {
    YNN_LOG_ERROR() << "For node `" << node << "`, output array `" << name
                    << "` must be non-empty";
    return ynn_status_invalid_parameter;
  }
  if (count > 0 && ids_out == nullptr) {
    YNN_LOG_ERROR() << "For node `" << node << "`, output array `" << name
                    << "` must be non-null if count is " << count;
    return ynn_status_invalid_parameter;
  }
  for (size_t i = 0; i < count; ++i) {
    if (ids_out[i] != YNN_INVALID_VALUE_ID &&
        !subgraph->is_valid_value(ids_out[i])) {
      YNN_LOG_ERROR() << "For node `" << node << "`, tensor ID " << ids_out[i]
                      << " is not valid for tensor `" << name << "[" << i
                      << "]`";
      return ynn_status_invalid_parameter;
    }
  }
  return ynn_status_success;
}

ynn_status validate_runtime(ynn_runtime_t runtime) {
  if (runtime == nullptr) {
    YNN_LOG_ERROR() << "runtime must be non-null";
    return ynn_status_invalid_parameter;
  }
  return ynn_status_success;
}

}  // namespace ynn

std::string ynn_value::name() const {
  return name_prefix() + std::to_string(id);
}

ynn_status ynn_value::set_external_shape(size_t rank, const size_t* dims) {
  if (!is_external_input()) {
    YNN_LOG_ERROR() << "value " << id
                    << " is not an external input, cannot set shape.";
    return ynn_status_invalid_parameter;
  }
  assert(data);
  if (this->rank() != rank) {
    YNN_LOG_ERROR() << "new shape rank " << rank
                    << " does not match existing rank " << this->rank();
    return ynn_status_invalid_parameter;
  }

  size_t physical_dims[YNN_MAX_TENSOR_RANK];
  ynn_status status = ynn::to_physical_shape(type, rank, dims, physical_dims);
  if (status != ynn_status_success) {
    return status;
  }

  for (int i = 0; i < rank; ++i) {
    auto extent = slinky::as_constant(extents[rank - 1 - i]);
    if (extent && *extent != dims[i]) {
      YNN_LOG_ERROR() << "value " << id << " has fixed shape " << *extent
                      << " in dimension " << i << " and cannot be reshaped to "
                      << dims[i];
      return ynn_status_invalid_parameter;
    }
  }

  ynn::init_buffer(*data, ynn::type_size_bytes(type), rank, physical_dims,
                   data->base);

  for (size_t d = 0; d < rank; ++d) {
    if (!extents[d].defined() || slinky::is_constant(extents[d], 1)) {
      data->mutable_dim(d) = slinky::dim::broadcast();
    }
  }

  return ynn_status_success;
}

ynn_status ynn_value::get_external_shape(size_t* rank, size_t* dims) const {
  if (rank == nullptr) {
    YNN_LOG_ERROR() << "rank pointer is null";
    return ynn_status_invalid_parameter;
  }
  if (!data) {
    YNN_LOG_ERROR() << "value " << id << " has no data buffer.";
    return ynn_status_invalid_parameter;
  }
  if (*rank < data->rank) {
    YNN_LOG_ERROR() << "ynn_get_external_value_shape called with rank ("
                    << *rank << ") < value " << id << " rank (" << data->rank
                    << ")";
    return ynn_status_invalid_parameter;
  }
  *rank = data->rank;
  for (size_t i = 0; i < *rank; ++i) {
    dims[i] = data->dim(*rank - 1 - i).extent();
  }
  if (*rank > 0) {
    dims[*rank - 1] *= ynn::type_element_count(type);
  }
  return ynn_status_success;
}

std::optional<ynn::real> ynn_value::as_scalar() const {
  if (!is_static_scalar()) return std::nullopt;
  switch (type) {
    case ynn_type_fp64:
#ifdef YNN_ENABLE_FP64
      return static_cast<ynn::real>(static_scalar_value<double>());
#else
      break;
#endif
    case ynn_type_fp32:
      return static_scalar_value<float>();
    case ynn_type_fp16:
      return static_scalar_value<ynn::half>();
    case ynn_type_bf16:
      return static_scalar_value<ynn::bfloat16>();
    case ynn_type_int32:
      return static_cast<ynn::real>(static_scalar_value<int32_t>());
    case ynn_type_int8:
      return static_cast<ynn::real>(static_scalar_value<int8_t>());
    case ynn_type_uint8:
      return static_cast<ynn::real>(static_scalar_value<uint8_t>());
    case ynn_type_fp8_e5m2:
      return static_cast<ynn::real>(static_scalar_value<ynn::fp8_e5m2>());
    case ynn_type_fp8_e4m3:
      return static_cast<ynn::real>(static_scalar_value<ynn::fp8_e4m3>());
    case ynn_type_int4:
    case ynn_type_uint4:
    case ynn_type_int2:
    case ynn_type_uint2:
      // int4 & int2 values can't be scalars.
    case ynn_type_invalid:
      break;
  }
  return std::nullopt;
}

ynn_subgraph::ynn_subgraph(uint32_t external_value_ids, uint32_t flags)
    : external_value_ids(external_value_ids), flags(flags) {
  for (size_t i = 0; i < external_value_ids; ++i) {
    values.push_back(ynn_value(i));
  }
}

ynn_value& ynn_subgraph::new_internal_value(ynn_type type) {
  ynn_value value;
  value.id = values.size();
  value.type = type;
  values.push_back(std::move(value));
  return values.back();
}

ynn_value& ynn_subgraph::get_output_value(uint32_t* output_id,
                                          const ynn_value& template_value) {
  return get_output_value(output_id, template_value.type);
}

ynn_value& ynn_subgraph::get_output_value(uint32_t* output_id, ynn_type type) {
  if (*output_id == YNN_INVALID_VALUE_ID) {
    ynn_value& new_output = new_internal_value();
    new_output.type = type;
    *output_id = new_output.id;
    return new_output;
  } else {
    return value(*output_id);
  }
}

void ynn_subgraph::add_node(ynn_node node) { nodes.push_back(std::move(node)); }

const ynn_node* ynn_subgraph::get_producer(uint32_t id) const {
  return const_cast<ynn_subgraph*>(this)->get_producer(id);
}

ynn_node* ynn_subgraph::get_producer(uint32_t id) {
  if (id == YNN_INVALID_VALUE_ID) {
    return nullptr;
  }
  for (ynn_node& node : nodes) {
    if (!node.is_valid()) continue;
    for (uint32_t i : node.outputs) {
      if (i == id) {
        return &node;
      }
    }
  }
  return nullptr;
}

size_t ynn_subgraph::count_consumers(uint32_t id) const {
  if (id == YNN_INVALID_VALUE_ID) return 0;

  size_t count = 0;
  for (const ynn_node& node : nodes) {
    if (!node.is_valid()) continue;
    for (uint32_t i : node.inputs) {
      if (i == id) {
        ++count;
      }
    }
  }

  if (value(id).is_external_output()) {
    // Treat external outputs as having a consumer.
    ++count;
  }

  return count;
}

uint32_t ynn_subgraph::get_scalar_value_id(ynn_type type, float value_f32) {
  return get_static_value_id(type, /*rank=*/0, /*dims=*/nullptr, &value_f32);
}

uint32_t ynn_subgraph::get_static_value_id(ynn_type type, size_t rank,
                                           const size_t* dims,
                                           float* value_f32) {
  uint32_t id = YNN_INVALID_VALUE_ID;
  ynn_define_tensor(this, type, rank, dims, value_f32,
                    YNN_VALUE_FLAG_COPY_DATA_FP32, &id);
  return id;
}

void ynn_subgraph::infer_elementwise_shape(ynn_node& node, int input_idx,
                                           int output_idx, int input_dim,
                                           int output_dim) {
  const int input_id = node.inputs[input_idx];
  if (input_id == YNN_INVALID_VALUE_ID) {
    return;
  }
  const int output_id = node.outputs[output_idx];
  const ynn_value& input = value(input_id);
  if (input_dim >= input.extents.size()) {
    // We allow implicit broadcasting of dimensions that don't exist on inputs.
    return;
  }
  slinky::expr input_i = input.extents[input_dim];
  if (!input_i.defined()) {
    // This input is a broadcast, we don't learn anything from it.
    return;
  }
  ynn_value& output = value(output_id);
  assert(output_dim < output.extents.size());
  slinky::expr& output_i = output.extents[output_dim];
  if (output_i.defined()) {
    // If we already have an extent here, it must match the new extent.
    node.add_check(
        output_i == input_i,
        {"dimension ", output_dim, " (", output_i, ") of ",
         ynn_node::output_idx{output_idx}, " does not match dimension ",
         input_dim, " (", input_i, ") of ", ynn_node::input_idx{input_idx}});
  }
  if (!output_i.defined() || !as_constant(output_i)) {
    // We don't have an extent, or it wasn't constant. Maybe the new extent is
    // constant?
    output_i = input_i;
  }
}

namespace {

template <typename C, typename T>
std::optional<size_t> index_of(const C& container, const T& value) {
  auto it = std::find(container.begin(), container.end(), value);
  if (it == container.end()) {
    return std::nullopt;
  }
  return static_cast<size_t>(std::distance(container.begin(), it));
}

bool has_constant_shape(const ynn_value& value) {
  return std::all_of(value.extents.begin(), value.extents.end(),
                     [](const slinky::expr& e) {
                       return !e.defined() || slinky::as_constant(e);
                     });
}

size_t static_size_of_value(const ynn_value& value) {
  size_t n = 1;
  for (size_t i = 0; i < value.extents.size(); ++i) {
    if (auto extent_c = as_constant(value.extent(i))) {
      n *= *extent_c;
    } else {
      return 0;
    }
  }
  return ynn::type_size_bytes(value.type, n);
}

size_t static_size_of_inputs(const ynn_subgraph& subgraph,
                             const ynn_node& node) {
  size_t size = 0;
  for (uint32_t i : node.inputs) {
    if (i == YNN_INVALID_VALUE_ID) continue;
    const ynn_node* producer = subgraph.get_producer(i);
    if (producer) {
      size += static_size_of_inputs(subgraph, *producer);
    } else {
      size += static_size_of_value(subgraph.value(i));
    }
  }
  return size;
}

bool should_constant_fold(const ynn_subgraph& subgraph, const ynn_node& node) {
  const auto* transpose = std::get_if<ynn_node::static_transpose>(&node.op);
  if ((transpose && transpose->alias) ||
      std::holds_alternative<ynn_node::reshape>(node.op) ||
      std::holds_alternative<ynn_node::static_broadcast>(node.op)) {
    // Don't constant fold these "free" ops. If we allowed them to constant
    // fold and the heuristic below allowed it, it's possible we would produce
    // two copies of the same value.
    return false;
  }

  size_t size_of_inputs = static_size_of_inputs(subgraph, node);
  size_t size_of_outputs = 0;
  for (uint32_t i : node.outputs) {
    if (i == YNN_INVALID_VALUE_ID) continue;
    const ynn_value& value = subgraph.value(i);
    size_t s = static_size_of_value(value);
    size_of_outputs += s;
  }

  constexpr size_t small_constant_bytes = 64;
  if (size_of_outputs < small_constant_bytes) {
    // Always allow constant folding small constants.
    return true;
  } else if (size_of_outputs < size_of_inputs * 2) {
    // Allow constant folding because the outputs are not too big compared to
    // the inputs.
    return true;
  } else {
    YNN_LOG_DEBUG() << "Not folding " << node.to_string() << " because the "
                    << "outputs (" << size_of_outputs
                    << " bytes) are significantly larger than the inputs ("
                    << size_of_inputs << " bytes).";
    return false;
  }
}

// When caching folded constants, we need a cache key. The cache key is the tree
// of producers of the value, serialized in post-order (the producers of a
// node's inputs come before the node itself, in the order of the inputs). This
// is unambiguous because each node records how many inputs it has, and which of
// them are produced values. The following 3 structs define the 3 kinds of
// inputs a producer may have.
struct input_pointer {
  ynn_type ynn_type_val = ynn_type_invalid;
  std::array<slinky::index_t, ynn::max_tensor_rank> extents;
  const void* pointer = nullptr;

  bool operator==(const input_pointer& other) const {
    return std::tie(ynn_type_val, extents, pointer) ==
           std::tie(other.ynn_type_val, other.extents, other.pointer);
  }
  bool operator<(const input_pointer& other) const {
    return std::tie(ynn_type_val, extents, pointer) <
           std::tie(other.ynn_type_val, other.extents, other.pointer);
  }
};

struct input_value {
  ynn_type ynn_type_val = ynn_type_invalid;
  std::array<slinky::index_t, ynn::max_tensor_rank> extents;
  size_t value_hash = 0;

  bool operator==(const input_value& other) const {
    return std::tie(ynn_type_val, extents, value_hash) ==
           std::tie(other.ynn_type_val, other.extents, other.value_hash);
  }
  bool operator<(const input_value& other) const {
    return std::tie(ynn_type_val, extents, value_hash) <
           std::tie(other.ynn_type_val, other.extents, other.value_hash);
  }
};

struct input_producer {
  // Which output of the producer produces this value.
  size_t output_index = 0;

  bool operator==(const input_producer& other) const {
    return output_index == other.output_index;
  }
  bool operator<(const input_producer& other) const {
    return output_index < other.output_index;
  }
};

struct output_key {
  ynn_type type;
  std::vector<slinky::index_t> extents;

  bool operator==(const output_key& other) const {
    return type == other.type && extents == other.extents;
  }
  bool operator<(const output_key& other) const {
    return std::tie(type, extents) < std::tie(other.type, other.extents);
  }
};

struct op_key {
  decltype(ynn_node::op) op;
  using input_key = std::variant<input_pointer, input_value, input_producer>;
  std::vector<input_key> inputs;
  // Some ops have behavior that depends on the type and shape of their outputs
  // (e.g. `convert`, `static_broadcast`, `pack_b`), so the output type and
  // shape are part of the key. Undefined (broadcast) extents are 1, and
  // symbolic extents (such as `pack_b`'s `block_n`) are -1.
  std::vector<output_key> outputs;

  bool operator==(const op_key& other) const {
    return op == other.op && inputs == other.inputs && outputs == other.outputs;
  }
  bool operator<(const op_key& other) const {
    return std::tie(op, inputs, outputs) <
           std::tie(other.op, other.inputs, other.outputs);
  }
};

struct cache_key {
  std::vector<op_key> producers;
  size_t output_index;

  bool operator==(const cache_key& other) const {
    return output_index == other.output_index && producers == other.producers;
  }
  bool operator<(const cache_key& other) const {
    return std::tie(output_index, producers) <
           std::tie(other.output_index, other.producers);
  }
};

// Appends the producers of `v_id` to `producers` in post-order.
bool build_producers(const ynn_subgraph& subgraph, uint32_t v_id,
                     std::vector<op_key>& producers) {
  const ynn_node* producer = subgraph.get_producer(v_id);
  if (!producer) return false;

  op_key op_key;
  op_key.op = producer->op;
  for (uint32_t output_id : producer->outputs) {
    output_key& out_key = op_key.outputs.emplace_back();
    if (output_id == YNN_INVALID_VALUE_ID) {
      out_key.type = ynn_type_invalid;
      continue;
    }
    const ynn_value& out = subgraph.value(output_id);
    out_key.type = out.type;
    out_key.extents.reserve(out.extents.size());
    for (const slinky::expr& extent : out.extents) {
      if (!extent.defined()) {
        out_key.extents.push_back(1);
      } else {
        out_key.extents.push_back(slinky::as_constant(extent).value_or(-1));
      }
    }
  }

  for (uint32_t input_id : producer->inputs) {
    if (input_id == YNN_INVALID_VALUE_ID) {
      op_key.inputs.push_back(input_pointer{});
      continue;
    }

    const ynn_node* producer = subgraph.get_producer(input_id);
    if (!producer) {
      const ynn_value& input = subgraph.value(input_id);
      ynn_type type = input.type;
      assert(input.data);
      std::array<slinky::index_t, ynn::max_tensor_rank> extents;
      extents.fill(1);
      for (size_t d = 0; d < input.data->rank; ++d) {
        extents[d] = input.data->dim(d).extent();
      }

      if (input.flags & YNN_VALUE_FLAG_COPY_DATA) {
        // We made a copy of this value, so the pointer is not an identifier.
        std::string_view view(static_cast<const char*>(input.data->base),
                              input.data->size_bytes());
        size_t value_hash = std::hash<std::string_view>{}(view);
        op_key.inputs.push_back(input_value{type, extents, value_hash});
      } else {
        const void* pointer = input.data->base;
        op_key.inputs.push_back(input_pointer{type, extents, pointer});
      }
    } else {
      std::optional<size_t> output_index =
          index_of(producer->outputs, input_id);
      if (!output_index) return false;

      op_key.inputs.push_back(input_producer{*output_index});

      if (!build_producers(subgraph, input_id, producers)) {
        return false;
      }
    }
  }

  producers.push_back(std::move(op_key));
  return true;
}

bool build_cache_key(const ynn_subgraph& subgraph, uint32_t v_id,
                     cache_key& key) {
  const ynn_node* producer = subgraph.get_producer(v_id);
  if (!producer) return false;
  std::optional<size_t> output_index = index_of(producer->outputs, v_id);
  if (!output_index) return false;
  key.output_index = *output_index;

  key.producers.clear();
  return build_producers(subgraph, v_id, key.producers);
}

using constant_cache_map =
    std::map<cache_key, std::weak_ptr<slinky::raw_buffer>>;

// The cache and its mutex are function-local statics (that are intentionally
// never destroyed) rather than globals, because globals with non-trivial
// constructors or destructors require static initializers, which some clients
// (e.g. Chromium) do not allow.
std::mutex& constant_cache_mutex() {  // NOLINT
  static std::mutex* mutex = new std::mutex();  // NOLINT
  return *mutex;
}

constant_cache_map& constant_cache() {
  static constant_cache_map* cache = new constant_cache_map();
  return *cache;
}

// constant_cache_mutex() must be held when calling this function.
slinky::raw_buffer_ptr lookup_constant(const cache_key& key) {
  constant_cache_map& cache = constant_cache();
  auto it = cache.find(key);
  if (it != cache.end()) {
    if (slinky::raw_buffer_ptr ptr = it->second.lock()) {
      return ptr;
    } else {
      // The value was released by all subgraphs, we don't have it in the cache
      // any more.
      cache.erase(it);
    }
  }
  return nullptr;
}

// constant_cache_mutex() must be held when calling this function.
void insert_constant(const cache_key& key, slinky::raw_buffer_ptr& ptr) {
  // This must tolerate writing multiple buffers to the same cache key, because
  // graphs sometimes define multiple copies of the same computation, so within
  // one subgraph, multiple constants map to the same cache key.
  std::weak_ptr<slinky::raw_buffer>& cached = constant_cache()[key];
  if (slinky::raw_buffer_ptr existing = cached.lock()) {
    ptr = existing;
  } else {
    cached = ptr;
  }
}

// `get_tensor_shape` needs a special case for constant folding, because we can
// constant fold tensors with a constant extent, even if the data is not
// constant.
ynn_status fold_constant_get_tensor_shape(ynn_subgraph& subgraph) {
  for (ynn_node& node : subgraph.nodes) {
    if (!node.is_valid()) continue;
    const auto* op = std::get_if<ynn_node::get_tensor_shape>(&node.op);
    if (!op) continue;

    if (std::any_of(op->extents.begin(), op->extents.end(),
                    [](const slinky::expr& e) {
                      return !slinky::as_constant(e).has_value();
                    })) {
      continue;
    }

    uint32_t output_id = node.outputs[0];
    ynn_value& output = subgraph.value(output_id);
    if (output.is_external_output()) {
      continue;
    }

    assert(output.rank() <= ynn::max_tensor_rank);
    std::array<slinky::dim, ynn::max_tensor_rank> dims;
    for (size_t d = 0; d < output.rank(); ++d) {
      dims[d].set_min_extent(0, *slinky::as_constant(output.extent(d)));
    }

    output.data = slinky::raw_buffer::make(
        output.rank(), ynn::type_size_bytes(output.type), dims.data(),
        YNN_ALLOCATION_ALIGNMENT);

    ynn::implement_get_tensor_shape(op->extents, output.type, *output.data);

    node.invalidate();
  }
  return ynn_status_success;
}

}  // namespace

// Find parts of the graph that can be executed independently of any inputs.
ynn_status ynn_subgraph::fold_constants(slinky::thread_pool* threadpool) {
  // The number of nodes could be large, and we don't frequently read/write this
  // vector, so using std::vector<bool> makes sense.
  std::vector<bool> value_is_static(values.size(), false);

  // 1. mark all values that are static by construction.
  for (uint32_t i = 0; i < values.size(); ++i) {
    if (values[i].is_static()) {
      assert(!values[i].is_external_output());
      assert(has_constant_shape(values[i]));
      value_is_static[i] = true;
    }
  }

  // 2. If a node has all static inputs, mark all of the outputs static as well.
  std::vector<int> static_refs(values.size(), 0);
  for (ynn_node& node : nodes) {
    if (!node.is_valid()) continue;
    if (const auto* op = std::get_if<ynn_node::get_tensor_shape>(&node.op)) {
      if (std::any_of(op->extents.begin(), op->extents.end(),
                      [](const slinky::expr& e) {
                        return !slinky::as_constant(e).has_value();
                      })) {
        continue;
      }
    }
    if (std::any_of(node.inputs.begin(), node.inputs.end(), [&](uint32_t i) {
          return i != YNN_INVALID_VALUE_ID && !value_is_static[i];
        })) {
      // This op has a non-static input.
      continue;
    }

    if (std::any_of(node.outputs.begin(), node.outputs.end(), [&](uint32_t i) {
          return i != YNN_INVALID_VALUE_ID && (values[i].is_external_output() ||
                                               !has_constant_shape(values[i]));
        })) {
      // This op has an external output or symbolic shape, so it cannot be
      // constant folded.
      continue;
    }

    // Count references to the static inputs.
    for (uint32_t i : node.inputs) {
      if (i == YNN_INVALID_VALUE_ID) continue;
      static_refs[i]++;
    }

    // Mark outputs static.
    for (uint32_t i : node.outputs) {
      if (i == YNN_INVALID_VALUE_ID) continue;
      value_is_static[i] = true;
    }
  }

  // 3. Un-mark values as static if they are produced by "cheap" ops and not
  // needed by another folded op. We go in reverse order to find ops we should
  // not fold transitively.
  for (auto i = nodes.rbegin(); i != nodes.rend(); ++i) {
    ynn_node& node = *i;
    if (!node.is_valid()) continue;

    if (std::any_of(node.outputs.begin(), node.outputs.end(), [&](uint32_t i) {
          return i != YNN_INVALID_VALUE_ID && !value_is_static[i];
        })) {
      // This op is not constant folded.
      continue;
    }

    if (std::any_of(node.outputs.begin(), node.outputs.end(), [&](uint32_t i) {
          return i != YNN_INVALID_VALUE_ID && static_refs[i] != 0;
        })) {
      // This cheap op is still needed by another folded op.
      continue;
    }

    if (should_constant_fold(*this, node)) continue;

    // Drop references to the static inputs.
    for (uint32_t i : node.inputs) {
      if (i == YNN_INVALID_VALUE_ID) continue;
      assert(static_refs[i] > 0);
      static_refs[i]--;
    }

    // Mark the outputs as not static.
    for (uint32_t i : node.outputs) {
      if (i == YNN_INVALID_VALUE_ID) continue;
      value_is_static[i] = false;
      assert(static_refs[i] == 0);
    }
  }

  // 3. Move the static values and their producers to a different subgraph that
  // we can evaluate.
  std::set<uint32_t> to_fold;
  slinky::ref_count<ynn_subgraph> constants = new ynn_subgraph(*this);
  for (uint32_t i = 0; i < nodes.size(); ++i) {
    ynn_node& node = nodes[i];
    if (!node.is_valid()) continue;

    if (std::all_of(node.outputs.begin(), node.outputs.end(), [&](uint32_t i) {
          return i == YNN_INVALID_VALUE_ID || value_is_static[i];
        })) {
      // Fold this node.
      for (uint32_t i : node.outputs) {
        if (i == YNN_INVALID_VALUE_ID) continue;
        to_fold.insert(i);
      }
      // Remove the node from the subgraph.
      node.invalidate();
    } else {
      // Remove the node (and its outputs) from the constant subgraph.
      for (uint32_t i : node.outputs) {
        if (i == YNN_INVALID_VALUE_ID) continue;
        constants->values[i].invalidate();
      }
      constants->nodes[i].invalidate();
    }
  }

  // Find which constant values are actually needed by the remaining active
  // nodes of the main subgraph.
  std::set<uint32_t> needed_constants;
  for (const ynn_node& node : nodes) {
    if (!node.is_valid()) continue;
    for (uint32_t i : node.inputs) {
      if (i != YNN_INVALID_VALUE_ID && to_fold.count(i)) {
        needed_constants.insert(i);
      }
    }
  }

  if (needed_constants.empty()) {
    return ynn_status_success;
  }

  // Cache lookup.
  std::map<uint32_t, cache_key> keys;
  std::map<uint32_t, slinky::raw_buffer_ptr> cached_values;
  {
    std::lock_guard<std::mutex> lock(constant_cache_mutex());  // NOLINT
    for (uint32_t i : needed_constants) {
      cache_key key;
      // Build key using constants subgraph because it has folded nodes intact.
      if (build_cache_key(*constants, i, key)) {
        keys[i] = key;
        slinky::raw_buffer_ptr cached_ptr = lookup_constant(key);
        if (cached_ptr) {
          YNN_LOG_DEBUG() << "Constant cache hit for value " << i;
          cached_values[i] = cached_ptr;
        }
      }
    }
  }

  // Put cached values in constants subgraph.
  for (auto& [i, cached_ptr] : cached_values) {
    constants->values[i].data = cached_ptr;
    // Invalidate producer in constants
    ynn_node* producer = constants->get_producer(i);
    if (producer) {
      producer->invalidate();
    }
  }

  // Mark these values as external outputs in `constants` so we can reshape and
  // learn the shape of the constants.
  for (uint32_t i : needed_constants) {
    if (!cached_values.count(i)) {
      constants->values[i].flags |= YNN_VALUE_FLAG_EXTERNAL_OUTPUT;
    }
  }

  constants->invalidate_dead_values();

#if YNN_LOG_LEVEL >= YNN_LOG_LEVEL_DEBUG
  YNN_LOG_DEBUG() << "constant subgraph:\n";
  constants->dump(std::cout);
#endif

  ynn_runtime runtime(constants, threadpool, 0);
  ynn_status status = runtime.build();
  if (status != ynn_status_success) {
    return status;
  }

  status = runtime.reshape();
  if (status != ynn_status_success) {
    return status;
  }

  // Use the results of reshape to allocate static buffers for the constants.
  for (uint32_t i : needed_constants) {
    auto cached = cached_values.find(i);
    const slinky::raw_buffer_ptr& data =
        cached != cached_values.end() ? cached->second : runtime.value(i).data;
    assert(data);
    assert(values[i].extents.size() == data->rank);
    for (size_t d = 0; d < data->rank; ++d) {
      slinky::index_t extent = data->dim(d).extent();
      if (d == 0) {
        extent *= ynn::type_element_count(values[i].type);
      }
      values[i].extents[d] = extent;
    }
    if (cached != cached_values.end()) {
      values[i].data = cached->second;
    } else {
      ynn_runtime_value& folded = runtime.value(i);
      // The producer of the constant may require strides that are not those of
      // a dense array.
      for (size_t d = 0; d < folded.data->rank; ++d) {
        if (folded.data->dim(d) != slinky::dim::broadcast()) {
          folded.data->mutable_dim(d).set_stride(folded.required_strides[d]);
        }
      }
      if (!folded.data->init_strides()) {
        return ynn_status_error;
      }
      // Make a new value to put the constant in.
      values[i].data =
          slinky::raw_buffer::make(folded.data->rank, folded.data->elem_size,
                                   folded.data->dims, YNN_ALLOCATION_ALIGNMENT);
      // Write directly into the new constant's buffer without replacing
      // `folded.data`, so `pipeline.setup` bindings remain valid.
      folded.data->base = values[i].data->base;
    }
  }

  status = runtime.invoke();
  if (status != ynn_status_success) {
    return status;
  }

  // Insert newly folded constants into cache.
  // Since we unlocked and relocked the mutex, it is possible that multiple
  // subgraphs constant folded the same value. In this case, `insert_constant`
  // will use only the existing cached value.
  {
    std::lock_guard<std::mutex> lock(constant_cache_mutex());  // NOLINT
    for (uint32_t i : needed_constants) {
      if (cached_values.count(i)) continue;
      auto it = keys.find(i);
      if (it != keys.end()) {
        insert_constant(it->second, values[i].data);
      }
    }
  }

  return ynn_status_success;
}

void ynn_subgraph::invalidate_dead_values() {
  std::vector<int> value_uses(values.size(), 0);

  // Count all the consumers of values.
  for (ynn_node& node : nodes) {
    if (!node.is_valid()) continue;
    for (uint32_t i : node.inputs) {
      if (i == YNN_INVALID_VALUE_ID) continue;
      value_uses[i]++;
    }
  }

  // Count external values as used.
  for (size_t i = 0; i < values.size(); ++i) {
    if (values[i].is_valid() && values[i].is_external()) {
      value_uses[i]++;
    }
  }

  // Going in reverse order, remove dead nodes, and discount the uses of the
  // inputs to newly dead nodes.
  for (auto i = nodes.rbegin(); i != nodes.rend(); ++i) {
    ynn_node& node = *i;
    if (!node.is_valid()) continue;
    bool dead =
        std::all_of(node.outputs.begin(), node.outputs.end(), [&](uint32_t i) {
          return i == YNN_INVALID_VALUE_ID || value_uses[i] == 0;
        });
    if (dead) {
      for (uint32_t i : node.inputs) {
        if (i == YNN_INVALID_VALUE_ID) continue;
        value_uses[i]--;
      }
      node.invalidate();
    }
  }

  for (size_t i = 0; i < values.size(); ++i) {
    if (values[i].is_valid() && value_uses[i] == 0) {
      values[i].invalidate();
    }
  }
}

namespace {

bool outputs_are_compatible(const ynn_subgraph& subgraph,
                            const std::vector<uint32_t>& a_outputs,
                            const std::vector<uint32_t>& b_outputs) {
  if (a_outputs.size() != b_outputs.size()) {
    return false;
  }
  for (size_t i = 0; i < a_outputs.size(); ++i) {
    if (a_outputs[i] == YNN_INVALID_VALUE_ID) continue;
    if (b_outputs[i] == YNN_INVALID_VALUE_ID) continue;
    const ynn_value& a_output = subgraph.value(a_outputs[i]);
    const ynn_value& b_output = subgraph.value(b_outputs[i]);

    if (a_output.type != b_output.type) {
      return false;
    }
    if (a_output.rank() != b_output.rank()) {
      return false;
    }
    for (size_t d = 0; d < a_output.extents.size(); ++d) {
      if (!slinky::prove_true(a_output.extent(d) == b_output.extent(d))) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace

ynn_status ynn_subgraph::eliminate_common_subgraphs() {
  // We characterize a node as unique by its combination of inputs and its op.
  using key_type = std::pair<std::vector<uint32_t>, decltype(ynn_node::op)>;
  // `seen_ops` keeps track of the nodes we've already seen. Map key is the node
  // signature, map value is a list of output value ids from previously seen
  // nodes with the same signature. It is possible for multiple ops to have the
  // same signature, hence the vector of vectors.
  std::map<key_type, std::vector<std::vector<uint32_t>>> seen_ops;

  // `replacements` is used to replace the output of a node with the output of
  // a previously seen node. Initially, every value maps to itself.
  std::vector<uint32_t> replacements(values.size());
  std::iota(replacements.begin(), replacements.end(), 0);

  for (ynn_node& node : nodes) {
    if (!node.is_valid()) continue;

    // If an input to the current node was previously determined redundant,
    // update it with the replaced value id.
    for (uint32_t& input : node.inputs) {
      if (input != YNN_INVALID_VALUE_ID) {
        input = replacements[input];
      }
    }

    // If the node produces an external output, we don't want to replace it in
    // order to preserve the graph's public interface.
    const bool produces_external_output = std::any_of(
        node.outputs.begin(), node.outputs.end(), [this](uint32_t i) {
          return i != YNN_INVALID_VALUE_ID && values[i].is_external_output();
        });
    const key_type key = {node.inputs, node.op};
    if (produces_external_output) {
      seen_ops[key].push_back(node.outputs);
      continue;
    }

    bool matched = false;
    // Check if the node matches any previously seen node.
    // If so, replace the outputs of this node with the outputs of the
    // existing node.
    for (const std::vector<uint32_t>& existing_outputs : seen_ops[key]) {
      if (outputs_are_compatible(*this, node.outputs, existing_outputs)) {
        // We found a duplicate node. Replace the outputs of this node with
        // the outputs of the existing node.
        for (size_t i = 0; i < node.outputs.size(); ++i) {
          if (node.outputs[i] != YNN_INVALID_VALUE_ID) {
            replacements[node.outputs[i]] = existing_outputs[i];
          }
        }
        node.invalidate();
        matched = true;
        break;
      }
    }

    if (!matched) {
      seen_ops[key].push_back(node.outputs);
    }
  }

  return ynn_status_success;
}

void ynn_subgraph::topological_sort() {
  constexpr uint32_t no_producer = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> producer(values.size(), no_producer);
  size_t num_valid = 0;
  for (uint32_t i = 0; i < nodes.size(); ++i) {
    if (!nodes[i].is_valid()) continue;
    ++num_valid;
    for (uint32_t output_id : nodes[i].outputs) {
      if (output_id != YNN_INVALID_VALUE_ID) {
        producer[output_id] = i;
      }
    }
  }
  auto is_ready = [&](uint32_t id) {
    return id == YNN_INVALID_VALUE_ID || values[id].is_external_input() ||
           values[id].is_static();
  };

  enum : uint8_t { unvisited, visiting, emitted, failed };
  std::vector<uint8_t> state(nodes.size(), unvisited);
  std::vector<uint32_t> order;
  order.reserve(num_valid);
  // (node, index of the next input to visit)
  std::vector<std::pair<uint32_t, size_t>> stack;
  for (uint32_t root = 0; root < nodes.size(); ++root) {
    if (!nodes[root].is_valid() || state[root] != unvisited) continue;
    state[root] = visiting;
    stack.push_back({root, 0});
    while (!stack.empty()) {
      const uint32_t n = stack.back().first;
      const ynn_node& node = nodes[n];
      if (stack.back().second < node.inputs.size()) {
        const uint32_t id = node.inputs[stack.back().second++];
        if (is_ready(id)) continue;
        const uint32_t p = producer[id];
        if (p != no_producer && state[p] == unvisited) {
          state[p] = visiting;
          stack.push_back({p, 0});
        }
        continue;
      }
      stack.pop_back();
      const bool inputs_emitted =
          std::all_of(node.inputs.begin(), node.inputs.end(), [&](uint32_t id) {
            return is_ready(id) || (producer[id] != no_producer &&
                                    state[producer[id]] == emitted);
          });
      state[n] = inputs_emitted ? emitted : failed;
      if (inputs_emitted) {
        order.push_back(n);
      }
    }
  }

  if (order.size() < num_valid) {
    YNN_LOG_WARNING()
        << "Failed to topologically sort subgraph; graph may have "
           "cycles.";
  }

  bool sorted = order.size() == nodes.size();
  for (size_t i = 0; sorted && i < order.size(); ++i) {
    sorted = order[i] == i;
  }
  if (sorted) return;

  std::vector<ynn_node> sorted_nodes;
  sorted_nodes.reserve(order.size());
  for (uint32_t i : order) {
    sorted_nodes.push_back(std::move(nodes[i]));
  }
  nodes.resize(sorted_nodes.size());
  std::move(sorted_nodes.begin(), sorted_nodes.end(), nodes.begin());
}

ynn_status ynn_subgraph::optimize(slinky::thread_pool* threadpool) {
  ynn_status status;

  status = fold_constant_get_tensor_shape(*this);
  if (status != ynn_status_success) {
    return status;
  }

  status = fusion();
  if (status != ynn_status_success) {
    return status;
  }

  status = eliminate_common_subgraphs();
  if (status != ynn_status_success) {
    return status;
  }

  status = fold_constants(threadpool);
  if (status != ynn_status_success) {
    return status;
  }

  invalidate_dead_values();

  return ynn_status_success;
}

namespace {

const char* name_of(const ynn_node::invalid&) { return "invalid"; }
const char* name_of(const ynn_node::opaque&) { return "opaque"; }
const char* name_of(const ynn_node::unary_elementwise&) {
  return "unary_elementwise";
}

const char* name_of(const ynn_node::binary_elementwise&) {
  return "binary_elementwise";
}
const char* name_of(const ynn_node::ternary_elementwise&) {
  return "ternary_elementwise";
}
const char* name_of(const ynn_node::reduce&) { return "reduce"; }
const char* name_of(const ynn_node::multiply_reduce&) {
  return "multiply_reduce";
}
const char* name_of(const ynn_node::concatenate&) { return "concatenate"; }
const char* name_of(const ynn_node::stack&) { return "stack"; }
const char* name_of(const ynn_node::even_split&) { return "even_split"; }
const char* name_of(const ynn_node::copy&) { return "copy"; }
const char* name_of(const ynn_node::gather&) { return "gather"; }
const char* name_of(const ynn_node::reshape&) { return "reshape"; }
const char* name_of(const ynn_node::static_broadcast&) {
  return "static_broadcast";
}
const char* name_of(const ynn_node::static_pad&) { return "static_pad"; }
const char* name_of(const ynn_node::static_slice&) { return "static_slice"; }
const char* name_of(const ynn_node::slice_like&) { return "slice_like"; }
const char* name_of(const ynn_node::static_transpose&) {
  return "static_transpose";
}
const char* name_of(const ynn_node::stencil_copy&) { return "stencil_copy"; }
const char* name_of(const ynn_node::dot&) { return "dot"; }
const char* name_of(const ynn_node::iota&) { return "iota"; }
const char* name_of(const ynn_node::pack_b&) { return "pack_b"; }
const char* name_of(const ynn_node::transpose_a&) { return "transpose_a"; }
const char* name_of(const ynn_node::dequantize_dot&) {
  return "dequantize_dot";
}
const char* name_of(const ynn_node::dynamic_quantization&) {
  return "dynamic_quantization";
}
const char* name_of(const ynn_node::get_tensor_shape&) {
  return "get_tensor_shape";
}

using ynn::operator<<;  // NOLINT(misc-unused-using-decls)

std::ostream& operator<<(std::ostream& os,
                         const ynn_node::reshape::group& group) {
  os << group.input_dims << ":" << group.output_dims;
  return os;
}

std::ostream& operator<<(std::ostream& os,
                         const ynn_node::static_pad::padding& padding) {
  os << "{axis=" << padding.axis << ",pre_padding=" << padding.pre_padding
     << ",post_padding=" << padding.post_padding << "}";
  return os;
}

std::ostream& operator<<(std::ostream& os,
                         const ynn_node::stencil_copy::stencil& stencil) {
  os << "{axis=" << stencil.axis << ",new_axis=" << stencil.new_axis
     << ",extent=" << stencil.extent << ",stride=" << stencil.stride
     << ",dilation=" << stencil.dilation << "}";
  return os;
}

template <typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& vec) {
  os << "{";
  const char* sep = "";
  for (const T& v : vec) {
    os << sep << v;
    sep = ",";
  }
  os << "}";
  return os;
}

std::ostream& operator<<(std::ostream& os, const ynn::axes_set& axes) {
  os << "{";
  const char* sep = "";
  for (size_t i = 0; i < axes.size(); ++i) {
    if (axes[i]) {
      os << sep << i;
      sep = ",";
    }
  }
  os << "}";
  return os;
}

void print(std::ostream& os, const ynn_node::invalid&) { YNN_UNREACHABLE; }

void print(std::ostream& os, const ynn_node::opaque& op) {
  if (op.name) {
    os << op.name;
  }
}

void print(std::ostream& os, const ynn_node::unary_elementwise& op) {
  os << "op=" << op.op;
}

void print(std::ostream& os, const ynn_node::binary_elementwise& op) {
  os << "op=" << op.op;
}

void print(std::ostream& os, const ynn_node::ternary_elementwise& op) {
  os << "op=" << op.op;
}

void print(std::ostream& os, const ynn_node::reduce& op) {
  os << "op=" << op.op << " axes=" << op.k_dims;
  if (op.keep_dims) {
    os << " keep_dims";
  }
}

void print(std::ostream& os, const ynn_node::multiply_reduce& op) {
  os << "axes=" << op.k_dims;
  if (op.keep_dims) {
    os << " keep_dims";
  }
}

void print(std::ostream& os, const ynn_node::concatenate& op) {
  os << "axis=" << op.axis;
}

void print(std::ostream& os, const ynn_node::stack& op) {
  os << "axis=" << op.axis;
}

void print(std::ostream& os, const ynn_node::even_split& op) {
  os << "axis=" << op.axis;
}

void print(std::ostream& os, const ynn_node::copy& op) { os << "copy"; }
void print(std::ostream& os, const ynn_node::gather& op) {
  os << "axes=" << op.axes;
}

void print(std::ostream& os, const ynn_node::reshape& op) {
  os << "groups=" << op.groups;
}

void print(std::ostream& os, const ynn_node::static_broadcast& op) {}

void print(std::ostream& os, const ynn_node::static_pad& op) {
  os << "paddings=" << op.paddings;
}

void print(std::ostream& os, const ynn_node::static_slice& op) {
  os << "slices={";
  for (size_t i = 0; i < op.slices.size(); ++i) {
    const ynn_node::static_slice::slice& slice = op.slices[i];
    if (op.slice_dims) {
      os << "{axis=" << slice.axis << ",at=" << slice.begin << "}";
    } else {
      os << "{axis=" << slice.axis << ",begin=" << slice.begin
         << ",end=" << slice.end << ",stride=" << slice.stride << "}";
    }
    if (i + 1 < op.slices.size()) {
      os << ",";
    }
  }
  os << "}";
}

void print(std::ostream& os, const ynn_node::slice_like& op) {
  os << "axes=" << op.axes;
}

void print(std::ostream& os, const ynn_node::static_transpose& op) {
  os << "permutation=" << op.permutation;
  if (op.alias) {
    os << " alias";
  }
}

void print(std::ostream& os, const ynn_node::stencil_copy& op) {
  os << "stencils=" << op.stencils;
}

void print(std::ostream& os, const ynn_node::dot& op) {
  os << "num_k_dims=" << op.num_k_dims;
}

void print(std::ostream& os, const ynn_node::iota& op) {}

void print(std::ostream& os, const ynn_node::pack_b& op) {
  if (op.transpose) {
    os << "transpose";
  }
}
void print(std::ostream& os, const ynn_node::transpose_a& op) {
  os << "tile_m=" << op.tile_m << " tile_k=" << op.tile_k
     << " m_dim=" << op.m_dim;
}

void print(std::ostream& os, const ynn_node::dequantize_dot& op) {}
void print(std::ostream& os, const ynn_node::dynamic_quantization& op) {
  if (op.output_zero_point.has_value()) {
    os << "output_zero_point=" << *op.output_zero_point;
  } else {
    os << "symmetric";
  }
}

void print(std::ostream& os, const ynn_node::get_tensor_shape& op) {
  os << "extents=" << op.extents;
}

std::string value_ids_to_string(const std::vector<uint32_t>& value_ids) {
  std::stringstream ss;
  ss << "{";
  const char* sep = "";
  for (uint32_t value_id : value_ids) {
    ss << sep;
    if (value_id != YNN_INVALID_VALUE_ID) {
      ss << value_id;
    }
    sep = ",";
  }
  ss << "}";
  return ss.str();
}

}  // namespace

const char* ynn_node::name() const {
  return std::visit([&](const auto& op) { return name_of(op); }, op);
}

std::string ynn_node::to_string() const {
  std::stringstream ss;
  ss << name() << " ";
  std::visit([&](const auto& op) { print(ss, op); }, op);
  return ss.str();
}

void ynn_node::add_check(slinky::expr condition,
                         std::vector<check::message_part> message) {
  condition = slinky::simplify(condition);
  if (!slinky::is_true(condition)) {
    checks.push_back({std::move(condition), std::move(message)});
  }
}

void ynn_subgraph::dump(std::ostream& os) const {
  // Values header.
  constexpr int id_width = 10;
  constexpr int rank_width = 4;
  constexpr int type_width = 6;
  os << std::setw(id_width) << "value id" << " ";
  os << std::setw(rank_width) << "rank" << " ";
  os << std::setw(type_width) << "type" << std::endl;

  os << std::string(id_width, '-') << " ";
  os << std::string(rank_width, '-') << " ";
  os << std::string(type_width, '-') << std::endl;

  // Values
  int values_count = 0;
  for (const ynn_value& value : values) {
    if (!value.is_valid()) continue;
    os << std::setw(id_width) << value.id << " ";
    os << std::setw(rank_width) << value.rank() << " ";
    os << std::setw(type_width) << value.type << " ";
    if (value.flags & YNN_VALUE_FLAG_EXTERNAL_OUTPUT) {
      os << "external_output ";
    }
    if (value.flags & YNN_VALUE_FLAG_EXTERNAL_INPUT) {
      os << "external_input ";
    }
    if (value.is_static()) {
      os << "static ";
      if (auto v = value.as_scalar()) {
        os << "value=" << *v << " ";
      }
    }
    os << "extents={";
    for (const slinky::expr& i : value.extents) {
      if (!i.defined()) {
        os << 1;
      } else if (const auto v = as_constant(i)) {
        os << *v;
      } else {
        os << i;
        // os << "?";
      }
      os << ",";
    }
    os << "}";
    os << std::endl;
    ++values_count;
  }

  // Nodes header
  const int inputs_width = (std::ceil(std::log10(values.size())) + 1) * 6 + 3;
  constexpr int outputs_width = 10;
  os << std::setw(inputs_width) << "node inputs" << " ";
  os << std::setw(outputs_width) << "outputs" << std::endl;
  os << std::string(inputs_width, '-') << " ";
  os << std::string(outputs_width, '-') << std::endl;

  // Nodes
  int nodes_count = 0;
  for (const ynn_node& node : nodes) {
    if (!node.is_valid()) continue;
    os << std::setw(inputs_width) << value_ids_to_string(node.inputs) << " ";
    os << std::setw(outputs_width) << value_ids_to_string(node.outputs) << " ";
    os << node.to_string() << std::endl;
    ++nodes_count;
  }
  os << "subgraph contains " << values_count << " values and " << nodes_count
     << " nodes." << std::endl;
}

extern "C" {

ynn_status ynn_create_subgraph(uint32_t external_value_ids, uint32_t flags,
                               ynn_subgraph_t* subgraph) {
  if (subgraph == nullptr) {
    YNN_LOG_ERROR() << "output subgraph must be non-null";
    return ynn_status_invalid_parameter;
  }
  *subgraph = new ynn_subgraph(external_value_ids, flags);
  (*subgraph)->add_ref();
  return ynn_status_success;
}

ynn_status ynn_optimize_subgraph(ynn_subgraph_t subgraph,
                                 ynn_threadpool_t threadpool, uint32_t flags) {
#ifdef YNN_ENABLE_PERFETTO
  ynn::scoped_perfetto_trace trace("ynn_optimize_subgraph");
#endif
  if (subgraph == nullptr) {
    YNN_LOG_ERROR() << "subgraph must be non-null";
    return ynn_status_invalid_parameter;
  }
#if YNN_LOG_LEVEL >= YNN_LOG_LEVEL_DEBUG
  YNN_LOG_DEBUG() << "subgraph before optimization:\n";
  subgraph->dump(std::cout);
#endif

  slinky::thread_pool* slinky_threadpool =
      reinterpret_cast<slinky::thread_pool*>(threadpool);
  ynn_status status = subgraph->optimize(slinky_threadpool);
  if (status != ynn_status_success) {
    return status;
  }

#if YNN_LOG_LEVEL >= YNN_LOG_LEVEL_INFO
  YNN_LOG_INFO() << "subgraph after optimization:\n";
  subgraph->dump(std::cout);
#endif

  return ynn_status_success;
}

void ynn_delete_subgraph(ynn_subgraph_t subgraph) {
  if (subgraph) subgraph->release();
}

}  // extern "C"
