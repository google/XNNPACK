// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/subgraph/gather.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/log.h"
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/kernels/lut/lut.h"
#include "ynnpack/subgraph/copy.h"
#include "ynnpack/subgraph/runtime.h"
#include "ynnpack/subgraph/slinky.h"
#include "ynnpack/subgraph/subgraph.h"
#include "ynnpack/subgraph/utils.h"
#include "slinky/builder/pipeline.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/stmt.h"

namespace ynn {

namespace {

// Call a lut kernel.
auto make_lut_impl(lut_kernel_fn kernel, size_t index_elem_count) {
  return [kernel, index_elem_count](slinky::raw_buffer lut,
                                    slinky::raw_buffer a,
                                    slinky::raw_buffer x) -> slinky::index_t {
    assert(is_contiguous(x.dim(0), x.elem_size));

    slinky::dim x_dim = ynn::slice_dim0(x);
    if (x_dim.empty()) {
      return 0;
    }
    assert(x_dim.min() % static_cast<slinky::index_t>(index_elem_count) == 0);
    slinky::dim a_dim = ynn::slice_dim0(
        a, slinky::in_bounds{x_dim.min() /
                             static_cast<slinky::index_t>(index_elem_count)});

    assert(is_contiguous(a_dim, a.elem_size));
    assert(is_contiguous(x_dim, x.elem_size));
    (void)a_dim;

    const slinky::index_t x_n_extent = x_dim.extent();

    // Slice the lookup dimension of lut (dim 0).
    const size_t lut_size = lut.dim(0).extent();
    lut.slice(0, 0);

    bool success = true;
    slinky::for_each_element(
        [=, &success](void* x, const void* a, const void* lut_ptr) {
          success = success && kernel(x_n_extent, a, lut_size, lut_ptr, x);
        },
        x, a, lut);
    return success ? 0 : 1;
  };
}

slinky::index_t read_index_value(const void* ptr, ynn_type type) {
  switch (type) {
    case ynn_type_int8:
      return *reinterpret_cast<const int8_t*>(ptr);
    case ynn_type_uint8:
      return *reinterpret_cast<const uint8_t*>(ptr);
    case ynn_type_int32:
      return *reinterpret_cast<const int32_t*>(ptr);
    default:
      assert(false && "Unsupported index type");
      return 0;
  }
}

auto make_gather_impl(std::vector<int32_t> gathered_axes, size_t output_rank,
                      ynn_type index_type) {
  return
      [gathered_axes = std::move(gathered_axes), output_rank, index_type](
          slinky::buffer<const void, max_tensor_rank> input,
          slinky::buffer<const void, max_tensor_rank> index,
          slinky::buffer<void, max_tensor_rank> output) -> slinky::index_t {
        slinky::dim axis_index_dim = index.dim(output_rank);
        index.slice(output_rank);

        // We're going to address the gathered dimensions separately from the
        // loop over the output.
        slinky::dim gathered_input_dims[max_tensor_rank];
        size_t num_gathered_dims = gathered_axes.size();
        for (size_t i = 0; i < num_gathered_dims; ++i) {
          if (gathered_axes[i] < static_cast<int32_t>(input.rank)) {
            gathered_input_dims[i] = input.dim(gathered_axes[i]);
            input.mutable_dim(gathered_axes[i]).set_stride(0);
          } else {
            gathered_input_dims[i] = slinky::dim::broadcast();
          }
        }

        // We need two sets of buffers: one for defining an outer loop, and one
        // to define how we can slinky::copy inside that outer loop.
        slinky::buffer<void, max_tensor_rank> output_slice = output;
        slinky::buffer<const void, max_tensor_rank> input_slice = input;

        for (int i = output.rank - 1; i >= 0; --i) {
          if (is_broadcast(index, i)) {
            // The index is a broadcast, we should handle it with slinky::copy.
            output.slice(i);
            index.slice(i);
            input.slice(i);
          } else {
            // The index is not a broadcast, we should handle it with the outer
            // loop.
            output_slice.slice(i);
            input_slice.slice(i);
          }
        }

        bool error = false;
        slinky::for_each_element(
            [=, &error, &output_slice, &input_slice](void* output_ptr,
                                                     const void* index_ptr,
                                                     const void* input_ptr) {
              for (size_t j = 0; j < num_gathered_dims; ++j) {
                slinky::index_t idx = read_index_value(
                    slinky::offset_bytes(index_ptr,
                                         axis_index_dim.flat_offset_bytes(j)),
                    index_type);

                if (!gathered_input_dims[j].contains(idx)) {
                  error = true;
                  return;
                }
                input_ptr = slinky::offset_bytes(
                    input_ptr, gathered_input_dims[j].flat_offset_bytes(idx));
              }

              output_slice.raw_buffer::base = output_ptr;
              input_slice.raw_buffer::base = const_cast<void*>(input_ptr);

              slinky::copy(input_slice, output_slice);
            },
            output, index, input);

        return error;
      };
}

}  // namespace

void define_gather(ynn_subgraph& subgraph, ynn_node& node,
                   std::vector<int32_t> axes, size_t output_rank,
                   uint32_t input_id, uint32_t index_id, uint32_t& output_id) {
  const ynn_value& input = subgraph.value(input_id);

  ynn_value& output = subgraph.get_output_value(&output_id, input);

  node.inputs = {input_id, index_id};
  node.outputs = {output_id};

  // Infer output shape.
  output.extents.clear();
  output.extents.resize(output_rank);
  for (size_t d = 0; d < output_rank; ++d) {
    subgraph.infer_elementwise_shape(node, /*input_idx=*/1,
                                     /*output_idx=*/0,
                                     /*input_dim=*/d,
                                     /*output_dim=*/d);

    if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
      // This dimension is not gathered.
      subgraph.infer_elementwise_shape(node, /*input_idx=*/0,
                                       /*output_idx=*/0,
                                       /*input_dim=*/d,
                                       /*output_dim=*/d);
    }
  }
  if (static_cast<size_t>(subgraph.value(index_id).rank()) > output_rank) {
    slinky::expr coord_dim = subgraph.value(index_id).extent(output_rank);
    const slinky::index_t expected = static_cast<slinky::index_t>(axes.size());
    node.add_check(
        coord_dim == expected,
        {"coordinate dimension (", coord_dim, ") of ", ynn_node::input_idx{1},
         " does not match num_axes (", expected, ")"});
  }
  for (int d = static_cast<int>(output_rank); d < input.rank(); ++d) {
    if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
      slinky::expr ext = input.extent(d);
      node.add_check(ext == 1, {"ungathered dimension ", d, " (", ext, ") of ",
                                ynn_node::input_idx{0}, " must be 1"});
    }
  }

  node.op = ynn_node::gather{std::move(axes)};

  node.create = [](const ynn_node& node, ynn_runtime& runtime) {
    const auto& axes = std::get<ynn_node::gather>(node.op).axes;
    ynn_runtime_value& input = runtime.value(node.inputs[0]);
    ynn_runtime_value& index = runtime.value(node.inputs[1]);
    ynn_runtime_value& output = runtime.value(node.outputs[0]);
    const size_t output_rank = output.rank();

    output.make_buffer(runtime, input.buffer->elem_size());

    require_contiguous(*input.buffer, 1);
    require_contiguous(*index.buffer, 1);
    require_contiguous(*output.buffer, 1);

    std::vector<slinky::var> dims = runtime.globals.make_dims(output_rank);

    slinky::box_expr input_bounds =
        make_elementwise_bounds(dims, input.physical_extents());
    input_bounds.resize(input.rank(), slinky::point(0));
    for (size_t d : axes) {
      if (d < static_cast<size_t>(input.rank())) {
        // We need all of the gathered dimensions.
        input_bounds[d] = all_bounds(input.physical_extents()[d]);
      }
    }

    slinky::box_expr index_bounds =
        make_elementwise_bounds(dims, index.physical_extents());
    index_bounds.resize(std::min<size_t>(output_rank, index.rank()));
    size_t index_elem_count = type_element_count(index.type);
    if (index_elem_count != 1 && !index_bounds.empty()) {
      index_bounds[0] /= (int)index_elem_count;
    }
    if (static_cast<size_t>(index.rank()) > output_rank) {
      // We need an index for each axis we are gathering.
      index_bounds.push_back(all_bounds(axes.size()));
    }

    bool can_use_lut = axes.size() == 1 && axes[0] == 0 && input.rank() > 0 &&
                       input.extents[0].defined();
    lut_kernel_fn kernel =
        can_use_lut ? get_lut_kernel(index.type, type_size_bits(input.type))
                    : nullptr;

    slinky::func func;
    if (kernel) {
      slinky::call_stmt::attributes attrs;
      attrs.name = "lut";
      attrs.min_rank = 1;
      if (allow_in_place(node.inputs[1], node.outputs[0], *runtime.subgraph)) {
        attrs.allow_in_place = (1 << 1);
      }
      func = slinky::func::make(make_lut_impl(kernel, index_elem_count),
                                {{input.buffer, std::move(input_bounds)},
                                 {index.buffer, std::move(index_bounds)}},
                                {{output.buffer, dims}}, std::move(attrs));
    } else {
      slinky::call_stmt::attributes attrs;
      attrs.name = "gather";
      attrs.allow_in_place = 0;
      func = slinky::func::make(make_gather_impl(axes, output_rank, index.type),
                                {{input.buffer, std::move(input_bounds)},
                                 {index.buffer, std::move(index_bounds)}},
                                {{output.buffer, dims}}, std::move(attrs));
    }

    auto sched = runtime.make_schedule(dims, output.physical_extents(),
                                       output.buffer->elem_size());
    runtime.funcs.push_back({std::move(func), std::move(sched)});
    return ynn_status_success;
  };
}

}  // namespace ynn

extern "C" {

ynn_status ynn_define_gather(ynn_subgraph_t subgraph, size_t num_axes,
                             const int32_t* axes, size_t output_rank,
                             uint32_t input_id, uint32_t index_id,
                             uint32_t* output_id, uint32_t flags) {
  YNN_RETURN_IF_ERROR(ynn::validate_subgraph("gather", subgraph));
  YNN_RETURN_IF_ERROR(
      ynn::validate_input_tensor("gather", subgraph, "input_id", input_id));
  YNN_RETURN_IF_ERROR(
      ynn::validate_input_tensor("gather", subgraph, "index_id", index_id));
  YNN_RETURN_IF_ERROR(
      ynn::validate_output_tensor("gather", subgraph, "output_id", output_id));

  if (num_axes == 0) {
    YNN_LOG_ERROR() << "For node `gather`, num_axes must be greater than 0";
    return ynn_status_invalid_parameter;
  }
  if (axes == nullptr) {
    YNN_LOG_ERROR() << "For node `gather`, axes must not be null";
    return ynn_status_invalid_parameter;
  }

  const ynn_value& input = subgraph->value(input_id);
  const ynn_value& index = subgraph->value(index_id);

  if (!ynn::type_is_integral(index.type)) {
    YNN_LOG_ERROR() << "For node `gather`, index must be integral, got "
                    << index.type;
    return ynn_status_invalid_parameter;
  }

  if (*output_id != YNN_INVALID_VALUE_ID) {
    const ynn_value& output = subgraph->value(*output_id);
    if (ynn::type_size_bits(output.type) != ynn::type_size_bits(input.type)) {
      YNN_LOG_ERROR()
          << "For node `gather`, input and output types must be the "
             "same size, got "
          << input.type << " and " << output.type;
      return ynn_status_invalid_parameter;
    }
  }

  std::vector<int32_t> axes_vec(num_axes);
  for (size_t i = 0; i < num_axes; ++i) {
    if (axes[i] < 0) {
      const int dim = ynn::axis_to_slinky_dim(input.rank(), axes[i]);
      if (dim >= YNN_MAX_TENSOR_RANK) {
        YNN_LOG_ERROR() << "For node `gather`, axis " << axes[i]
                        << " exceeds YNN_MAX_TENSOR_RANK";
        return ynn_status_invalid_parameter;
      }
      axes_vec[i] = dim;
    } else {
      YNN_RETURN_IF_ERROR(
          ynn::validate_axis("gather", "input", input.rank(), axes[i]));
      axes_vec[i] = ynn::axis_to_slinky_dim(input.rank(), axes[i]);
    }
    if (std::find(axes_vec.begin(), axes_vec.begin() + i, axes_vec[i]) !=
        axes_vec.begin() + i) {
      YNN_LOG_ERROR() << "For node `gather`, duplicate axis " << axes[i];
      return ynn_status_invalid_parameter;
    }
  }

  size_t ungathered_input_rank = 0;
  for (int d = 0; d < input.rank(); ++d) {
    if (std::find(axes_vec.begin(), axes_vec.end(), d) == axes_vec.end()) {
      ungathered_input_rank = static_cast<size_t>(d) + 1;
    }
  }
  if (*output_id != YNN_INVALID_VALUE_ID) {
    const ynn_value& out = subgraph->value(*output_id);
    size_t declared_rank = YNN_UNKNOWN_RANK;
    if (!out.extents.empty()) {
      declared_rank = out.rank();
    } else if (out.data) {
      declared_rank = out.data->rank;
    }
    if (declared_rank != YNN_UNKNOWN_RANK) {
      if (output_rank == YNN_UNKNOWN_RANK) {
        output_rank = declared_rank;
      } else if (output_rank != declared_rank) {
        YNN_LOG_ERROR() << "For node `gather`, output_rank (" << output_rank
                        << ") does not match pre-defined output tensor rank ("
                        << declared_rank << ")";
        return ynn_status_invalid_parameter;
      }
    }
  }
  if (output_rank == YNN_UNKNOWN_RANK) {
    const size_t coord_dims = num_axes > 1 ? 1 : 0;
    const size_t index_output_rank = ynn::sub_sat(index.rank(), coord_dims);
    size_t effective_ungathered_rank = ungathered_input_rank;
    if (num_axes > 1) {
      while (effective_ungathered_rank > index_output_rank) {
        const int d = static_cast<int>(effective_ungathered_rank - 1);
        const bool is_ungathered =
            std::find(axes_vec.begin(), axes_vec.end(), d) == axes_vec.end();
        const auto ext_c = slinky::as_constant(input.extent(d));
        if (is_ungathered && (!ext_c || *ext_c != 1)) {
          break;
        }
        --effective_ungathered_rank;
      }
    }
    output_rank = std::max(effective_ungathered_rank, index_output_rank);
  }
  YNN_RETURN_IF_ERROR(ynn::validate_rank("gather", "output", output_rank));
  if (static_cast<size_t>(index.rank()) > output_rank + 1) {
    YNN_LOG_ERROR() << "For node `gather`, index rank (" << index.rank()
                    << ") must be at most output_rank + 1 ("
                    << (output_rank + 1) << ")";
    return ynn_status_invalid_parameter;
  }
  if (num_axes > 1 && static_cast<size_t>(index.rank()) <= output_rank) {
    YNN_LOG_ERROR() << "For node `gather`, multi-axis index rank ("
                    << index.rank() << ") must exceed output rank ("
                    << output_rank << ")";
    return ynn_status_invalid_parameter;
  }
  if (static_cast<size_t>(index.rank()) > output_rank) {
    const auto coord_c = slinky::as_constant(index.extent(output_rank));
    if (coord_c && *coord_c != static_cast<slinky::index_t>(num_axes)) {
      YNN_LOG_ERROR() << "For node `gather`, coordinate dimension (" << *coord_c
                      << ") of index does not match num_axes (" << num_axes
                      << ")";
      return ynn_status_invalid_parameter;
    }
  }
  for (int d = static_cast<int>(output_rank); d < input.rank(); ++d) {
    if (std::find(axes_vec.begin(), axes_vec.end(), d) == axes_vec.end()) {
      const auto ext_c = slinky::as_constant(input.extent(d));
      if (ext_c && *ext_c != 1) {
        YNN_LOG_ERROR() << "For node `gather`, ungathered input dimension " << d
                        << " (" << *ext_c << ") exceeds output_rank ("
                        << output_rank << ")";
        return ynn_status_invalid_parameter;
      }
    }
  }

  const bool needs_dynamic_coord_check =
      static_cast<size_t>(index.rank()) > output_rank &&
      !slinky::as_constant(index.extent(output_rank)).has_value();
  const bool all_broadcast =
      output_rank >= static_cast<size_t>(input.rank()) &&
      !needs_dynamic_coord_check &&
      std::all_of(axes_vec.begin(), axes_vec.end(), [&](int32_t d) {
        return d >= input.rank() || !input.extents[d].defined();
      });
  if (all_broadcast) {
    std::vector<slinky::expr> output_extents(output_rank);
    for (size_t d = 0; d < output_rank; ++d) {
      if (d < static_cast<size_t>(index.rank()) && index.extents[d].defined()) {
        output_extents[d] = index.extents[d];
      }
      if (d < static_cast<size_t>(input.rank()) && input.extents[d].defined()) {
        if (!output_extents[d].defined() || slinky::is_one(output_extents[d])) {
          output_extents[d] = input.extents[d];
        }
      }
    }
    ynn_node node;
    ynn::define_static_broadcast(*subgraph, node, std::move(output_extents),
                                 input_id, output_id);
    if (node.is_valid()) {
      subgraph->add_node(std::move(node));
    }
    return ynn_status_success;
  }

  ynn_node node;
  ynn::define_gather(*subgraph, node, std::move(axes_vec), output_rank,
                     input_id, index_id, *output_id);
  subgraph->add_node(std::move(node));
  return ynn_status_success;
}

}  // extern "C"
