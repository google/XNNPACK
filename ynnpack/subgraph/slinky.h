// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// Copyright 2024 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_YNNPACK_SUBGRAPH_SLINKY_H_
#define XNNPACK_YNNPACK_SUBGRAPH_SLINKY_H_

#include <cassert>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/base.h"
#include "ynnpack/base/span.h"
#include "slinky/builder/pipeline.h"
#include "slinky/builder/simplify.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"

#define XNN_ALLOCA(T, N) reinterpret_cast<T*>(alloca((N) * sizeof(T)))

namespace ynn {

static constexpr char reduction_dim_prefix[] = "k";
static constexpr char pure_dim_prefix[] = "d";

class slinky_globals {
 public:
  // Make a global variable for the given expression. Deduplicates identical
  // expressions to the same variable.
  slinky::expr get(slinky::expr value, const char* prefix);

  // Unconditionally create a new global variable for the given expression.
  slinky::expr make_split_var(slinky::expr value, const char* prefix);

  // Update the value of an existing global variable.
  bool update_let(slinky::var sym, slinky::expr new_value);

  // Make a single dimension with index `d`.
  slinky::var make_dim(int d, const char* prefix = pure_dim_prefix);
  slinky::var make_reduction_dim(int d);

  bool is_reduction_dim(slinky::var dim);
  bool is_pure_dim(slinky::var dim);

  // Make an array of dimensions that is begin, 1, ... end - 1.
  std::vector<slinky::var> make_dims(int begin, int end,
                                     const char* prefix = pure_dim_prefix);
  std::vector<slinky::var> make_dims(int rank,
                                     const char* prefix = pure_dim_prefix);

  slinky::buffer_expr_ptr make_buffer_expr(const std::string& name, int rank,
                                           slinky::expr elem_size);

  // Record provable facts about a global variable whose defining expression
  // is opaque to the simplifier (e.g. the result of a runtime split-factor
  // call). The facts can be passed to prove_true/simplify wherever the
  // scheduler reasons about expressions referencing these variables. Bounds
  // may be symbolic. No-op if `e` is not a variable.
  void learn_bounds(const slinky::expr& e, slinky::interval_expr bounds);
  void learn_alignment(const slinky::expr& e, slinky::alignment_type a);

  // Facts registered by learn_bounds/learn_alignment, keyed by variable.
  slinky::bounds_map fact_bounds;
  slinky::alignment_map fact_alignment;

  // Symbols we've named in Slinky.
  slinky::node_context symbols;

  // This is a list of global variables and their (symbolic) value that will be
  // lifted out of the pipeline.
  std::vector<std::pair<slinky::var, slinky::expr>> lets;
};

inline int axis_to_slinky_dim(int rank, int axis) {
  if (axis < 0) {
    return -(axis + 1);
  } else if (axis < rank) {
    return rank - (axis + 1);
  } else {
    return rank;
  }
}

slinky::buffer_expr_ptr make_buffer_expr(slinky::var sym, int rank,
                                         slinky::expr elem_size);

// Constrain the strides of the first `dims` dimensions of a buffer such that
// the strides are dense (no padding between dimensions) and in the order that
// XNNPACK/TFlite expect.
void require_contiguous(slinky::buffer_expr& buf,
                        size_t dims = std::numeric_limits<size_t>::max());

// Get bounds for an elementwise dimension, allowing for the possibility of a
// broadcast.
slinky::interval_expr elementwise_bounds(slinky::var dim,
                                         const slinky::expr& extent);

// Get bounds for a dimension we require the entire extent of, allowing for the
// possibility of a broadcast.
slinky::interval_expr all_bounds(const slinky::expr& extent);

// Make an array of bounds that is point(i) for i in dims in [begin, end),
// accounting for the possibility of broadcasting.
slinky::box_expr make_elementwise_bounds(
    const std::vector<slinky::var>& dims,
    const std::vector<slinky::expr>& extents, size_t begin, size_t end);

slinky::box_expr make_elementwise_bounds(
    const std::vector<slinky::var>& dims,
    const std::vector<slinky::expr>& extents);

slinky::interval_expr make_broadcast_bounds(const slinky::var& dim,
                                            const slinky::expr& src_extent,
                                            const slinky::expr& dst_extent,
                                            bool no_broadcast = false);

// Like make_elementwise_bounds, but inserts conditionals to handle
// broadcasting if needed.
slinky::box_expr make_broadcast_bounds(
    std::vector<slinky::var> dims, const std::vector<slinky::expr>& src_extents,
    const std::vector<slinky::expr>& dst_extents, bool no_broadcast = false);

// Copies `src` to `dst` with `pad`, respecting the bounds of each dimension
// regardless of stride (so `dim::broadcast()` dimensions with bounds [0, 0]
// and stride 0 are still padded).
void padded_copy(const slinky::raw_buffer& src, const slinky::raw_buffer& dst,
                 const slinky::raw_buffer& pad);

// Computes a split factor for each dimension by distributing a cache-sized
// tile area between the dimensions, visited in `loop_order` (dimensions
// earlier in the order get the first claim on the area). `alignments` is a
// positional vector (undefined entries mean no alignment): a dimension with an
// alignment gets a split that is a multiple of it, and at least one
// alignment-sized block is reserved for it before the remaining area is
// distributed between the other dimensions. Alignments must not exceed the
// corresponding extents (callers should clamp them), otherwise the computed
// split exceeds the extent and the reservation wastes area the dimension
// can't use.
std::vector<slinky::expr> make_split_factors(
    ynn::slinky_globals& globals, ynn::span<const slinky::expr> extents,
    const slinky::expr& element_cost,
    ynn::span<const slinky::expr> given_splits = {},
    ynn::span<const int> loop_order = {},
    ynn::span<const slinky::expr> alignments = {});

enum class step_priority : uint8_t {
  optional,
  preferred,
  required,
};

// A loop split for a given function.
struct scheduling_split {
  slinky::var var;
  slinky::expr step;
  slinky::expr extent;
  // Priority of this split's step when reconciling shared loops and deciding
  // loop elision/reordering:
  // - `optional`: may be overridden by a higher-priority step or elided.
  // - `preferred`: beats `optional` (e.g., dot tile over elementwise), is not
  //   elided, and reconciles with `max` against another `preferred` step, but
  //   does not force `lcm_sat` or block out-of-order fusion with other dots.
  // - `required`: hard kernel blocking (e.g., `pack_b`, `transpose_a`);
  //   reconciles with `lcm_sat` against another `required` step and preserves
  //   required blocking order.
  step_priority priority = step_priority::optional;
};

struct scheduling_info {
  // A set of loop splits for a given function.
  std::vector<scheduling_split> loop_splits;

  // Scheduler-only bounds for the inputs of this function, used by the
  // scheduler's source region inference in place of the function's real input
  // bounds. The outer vector parallels the function's inputs, the inner vector
  // is indexed by the input's dimension; missing or undefined entries mean
  // "use the real bounds". This lets a consumer that understands a non-trivial
  // layout (e.g. dot reading blocks_n of a packed buffer, or pack_b reading
  // blocks of its source) declare an input dimension as a virtual 1-to-1
  // mapping with one of its loop variables, so producers of that input can be
  // fused with loops derived from it.
  std::vector<std::vector<slinky::interval_expr>> input_scheduler_bounds;

  bool force_root = false;
};

namespace internal {

// Helper to apply a function to pairs of elements in a parameter pack.
template <typename F, typename A, typename B>
YNN_ALWAYS_INLINE void apply_to_pairs(F&& f, A&& a, B&& b) {
  f(std::forward<A>(a), std::forward<B>(b));
}

template <typename F, typename A, typename B, typename... Pairs>
YNN_ALWAYS_INLINE void apply_to_pairs(F&& f, A&& a, B&& b, Pairs&&... pairs) {
  f(std::forward<A>(a), std::forward<B>(b));
  apply_to_pairs(std::forward<F>(f), std::forward<Pairs>(pairs)...);
}

// Helper to apply a predicate to pairs of elements in a parameter pack and
// return true if the predicate is true for all pairs.
template <typename F, typename A, typename B>
YNN_ALWAYS_INLINE bool all_of_pairs(F&& f, A&& a, B&& b) {
  return f(std::forward<A>(a), std::forward<B>(b));
}

template <typename F, typename A, typename B, typename... Pairs>
YNN_ALWAYS_INLINE bool all_of_pairs(F&& f, A&& a, B&& b, Pairs&&... pairs) {
  return f(std::forward<A>(a), std::forward<B>(b)) &&
         all_of_pairs(std::forward<F>(f), std::forward<Pairs>(pairs)...);
}

}  // namespace internal

YNN_ALWAYS_INLINE bool same_bounds(const slinky::dim& a, const slinky::dim& b) {
  // Return true if the dimensions have the same min and max or if they are
  // both broadcasts.
  return (a.min() == b.min() && a.max() == b.max()) ||
         (a.stride() == 0 && b.stride() == 0);
}

template <typename... Dims>
YNN_ALWAYS_INLINE bool same_bounds(const slinky::dim& a, const slinky::dim& b,
                                   const Dims&... dims) {
  return same_bounds(a, b) && same_bounds(b, dims...);
}

// A dimension is contiguous if it satisfies one of the following:
//   1. Its extent is 1. In this case, we disregard stride.
//   2. Its stride is equal to its element size.
YNN_ALWAYS_INLINE bool is_contiguous(const slinky::dim& dim,
                                     const int element_size) {
  return dim.min() == dim.max() || dim.stride() == element_size;
}

YNN_ALWAYS_INLINE bool is_contiguous(const slinky::raw_buffer& buf, size_t dim,
                                     const int element_size) {
  if (dim >= buf.rank) return true;
  const slinky::dim& d = buf.dims[dim];
  return is_contiguous(d, element_size);
}

YNN_ALWAYS_INLINE bool is_broadcast(const slinky::raw_buffer& buf, size_t dim) {
  if (dim >= buf.rank) return true;
  const slinky::dim& d = buf.dims[dim];
  return d.min() == d.max() || d.stride() == 0;
}

inline size_t first_non_trivial_dim(ynn::span<const slinky::expr> extents) {
  for (size_t i = 0; i < extents.size(); ++i) {
    if (extents[i].defined() && !slinky::is_one(extents[i])) {
      return i;
    }
  }
  return extents.size();
}

// Remove dimension 0 from the buffer and return a reference to it. This
// function is only possible because slicing dimension 0 will not modify the
// dims array.
YNN_ALWAYS_INLINE const slinky::dim& slice_dim0(slinky::raw_buffer& buffer) {
  const slinky::dim& dim0 = buffer.dim(0);
  buffer.slice(0);
  return dim0;
}
YNN_ALWAYS_INLINE const slinky::dim& slice_dim0(slinky::raw_buffer& buffer,
                                                slinky::in_bounds at) {
  const slinky::dim& dim0 = buffer.dim(0);
  buffer.slice(0, at);
  return dim0;
}

YNN_ALWAYS_INLINE void slice_dims(slinky::raw_buffer& buffer,
                                  size_t num_dims_to_slice) {
  if (num_dims_to_slice < buffer.rank) {
    buffer.dims += num_dims_to_slice;
  }
  buffer.rank = sub_sat(buffer.rank, num_dims_to_slice);
}

namespace internal {

// Try to fuse the next dimension of `x` and `inputs` into the `i`-th dimension
// of `x_dims` and `in_dims`. This helper is a non-inlined part of the function
// below, so we can inline that function, which gives a fast path for low-rank
// buffers that don't need fusion.
template <bool AllowBroadcastDim0 = true, typename... DimBufferPairs>
YNN_NO_INLINE void fuse_and_slice_leading_dims(int i, slinky::dim* x_dims,
                                               slinky::raw_buffer& x,
                                               DimBufferPairs&&... inputs) {
  assert(x.rank > 0);
  do {
    const slinky::dim& x_dim_0 = x.dims[0];
    if (x_dim_0.empty()) {
      return;
    }

    // First check the common case: fusing `x_dim_0` into `x_dims[i]`.
    bool can_fuse_all =
        slinky::can_fuse(x_dims[i], x_dim_0) &&
        all_of_pairs(
            [x_dims, i, &x_dim_0](const slinky::dim* in_dims,
                                  const slinky::raw_buffer& in_buf) {
              const slinky::dim& in_dim_0 = in_buf.dim(0);
              return ((same_bounds(x_dims[i], in_dims[i]) &&
                       same_bounds(x_dim_0, in_dim_0)) ||
                      ((AllowBroadcastDim0 || i != 0) &&
                       in_dims[i].stride() == 0 && in_dim_0.stride() == 0)) &&
                     slinky::can_fuse(in_dims[i], in_dim_0);
            },
            inputs...);
    if (can_fuse_all) {
      // Fuse the dimensions and slice.
      x_dims[i] = slinky::fuse(x_dims[i], x_dim_0);
      --x.rank;
      ++x.dims;
      apply_to_pairs(
          [i, x_min_i = x_dim_0.min()](slinky::dim* in_dims,
                                       slinky::raw_buffer& in_buf) {
            if (in_buf.rank > 0) {
              const slinky::dim& in_dim_0 =
                  slice_dim0(in_buf, slinky::in_bounds{x_min_i});
              in_dims[i] = slinky::fuse(in_dims[i], in_dim_0);
            }
          },
          inputs...);
      continue;
    }

    // Drop dimensions of extent 1: `x.base` already points to `x_dim_0.min()`,
    // so we just offset each input to `x_dim_0.min()` and discard the dim.
    if (x_dim_0.is_point() && x_dim_0.fold_factor() <= 0) {
      const slinky::index_t x_min_0 = slice_dim0(x).min();
      apply_to_pairs(
          [x_min_0](slinky::dim*, slinky::raw_buffer& in_buf) {
            in_buf.slice(0, slinky::in_bounds{x_min_0});
          },
          inputs...);
      continue;
    }

    // If the current sliced dimension has extent 1, replace it with the next
    // dimension provided dim 0 contiguity and broadcast invariants hold.
    if (x_dims[i].is_point() && x_dim_0.fold_factor() <= 0 &&
        (i != 0 ||
         x_dim_0.stride() == static_cast<slinky::index_t>(x.elem_size)) &&
        all_of_pairs(
            [i](const slinky::dim*, const slinky::raw_buffer& in_buf) {
              const slinky::dim& in_dim_0 = in_buf.dim(0);
              return in_dim_0.fold_factor() <= 0 &&
                     (i != 0 ||
                      in_dim_0.stride() ==
                          static_cast<slinky::index_t>(in_buf.elem_size) ||
                      (AllowBroadcastDim0 && in_dim_0.stride() == 0));
            },
            inputs...)) {
      x_dims[i] = slice_dim0(x);
      apply_to_pairs(
          [i, x_min_i = x_dims[i].min()](slinky::dim* in_dims,
                                         slinky::raw_buffer& in_buf) {
            in_dims[i] = slice_dim0(in_buf, slinky::in_bounds{x_min_i});
          },
          inputs...);
      continue;
    }

    return;
  } while (x.rank > 0);
}

// Helper for fusing dimensions > 0 into dim 0 when `x` or `a` is sub-byte
// packed along dim 0. Dimensions > 0 have 1-to-1 element counts and can be
// fused as long as dim 0 has matching logical bounds and both buffers are
// contiguous across the fused dimension.
void fuse_and_slice_leading_dims_subbyte(slinky::dim* x_dims, int x_elem_count,
                                         slinky::raw_buffer& x,
                                         slinky::dim* a_dims, int a_elem_count,
                                         slinky::raw_buffer& a);

}  // namespace internal

// Peels off the innermost `NumInnerDims` dimensions of `x` and `inputs`,
// and where possible, fuses dimensions of buffers from the innermost to the
// outermost.
//
// `x` is the output buffer.
// `x_dims` is an array of size `NumInnerDims` that is used to store the
// dimensions of `x` after the peeling.
//
// `inputs` is a parameter pack of pairs of pointers to the dimensions of the
// inputs after the peeling, and the buffers themselves e.g. { &a_dims[0], a,
// &b_dims[0], b, ... }. The dimensions must be pointers to arrays of size
// `NumInnerDims`.
//
// This function assumes that all of the input buffers are in bounds.
template <int NumInnerDims, bool AllowBroadcastDim0 = true,
          typename... DimBufferPairs>
YNN_ALWAYS_INLINE bool fuse_and_slice_leading_dims(slinky::dim* x_dims,
                                                   slinky::raw_buffer& x,
                                                   DimBufferPairs&&... inputs) {
  for (int i = 0; i < NumInnerDims; ++i) {
    // If the output innermost (n) dimension has extent 1, we need to make the n
    // dimension of all inputs a broadcast. This case is not expected to happen.
    // For now, we add an assert to catch this case if it does.
    assert(i != 0 || is_contiguous(x, 0, x.elem_size));

    x_dims[i] = slice_dim0(x);
    if (x_dims[i].empty()) {
      return false;
    }

    // Initialize `in_dims[i]` for each input.
    // `x` is already a view to the correct tile in the larger output buffer.
    // Inputs are not. We must explicitly set their offsets according to `x`
    // before slicing.
    internal::apply_to_pairs(
        [i, x_min_i = x_dims[i].min()](slinky::dim* in_dims,
                                       slinky::raw_buffer& in_buf) {
          in_dims[i] = slice_dim0(in_buf, slinky::in_bounds{x_min_i});
        },
        inputs...);

    // Try to fuse more dimensions into this new dimension.
    if (x.rank > 0) {
      internal::fuse_and_slice_leading_dims<AllowBroadcastDim0>(i, x_dims, x,
                                                                inputs...);
    }
  }

  return true;
}

// This overload of fuse_and_slice_leading_dims allows sub-byte types.
template <int NumInnerDims>
YNN_ALWAYS_INLINE bool fuse_and_slice_leading_dims(
    slinky::dim* x_dims, int x_elem_count, slinky::raw_buffer& x,
    slinky::dim* a_dims, int a_elem_count, slinky::raw_buffer& a) {
  assert(is_contiguous(x.dim(0), x.elem_size));

  x_dims[0] = slice_dim0(x);
  if (x_dims[0].empty()) {
    return false;
  }

  slinky::index_t x_min_0 = x_dims[0].min() * x_elem_count;
  assert(x_min_0 % a_elem_count == 0);
  // We might need to avoid this division by a_elem_count when it is 1.
  a_dims[0] = slice_dim0(a, slinky::in_bounds{x_min_0 / a_elem_count});

  if (x.rank > 0) {
    if (x_elem_count == 1 && a_elem_count == 1) {
      internal::fuse_and_slice_leading_dims</*AllowBroadcastDim0=*/false>(
          0, x_dims, x, a_dims, a);
    } else {
      internal::fuse_and_slice_leading_dims_subbyte(x_dims, x_elem_count, x,
                                                    a_dims, a_elem_count, a);
    }
  }

  for (int i = 1; i < NumInnerDims; ++i) {
    x_dims[i] = slice_dim0(x);
    if (x_dims[i].empty()) {
      return false;
    }

    a_dims[i] = slice_dim0(a, slinky::in_bounds{x_dims[i].min()});

    if (x.rank > 0) {
      internal::fuse_and_slice_leading_dims</*AllowBroadcastDim0=*/false>(
          i, x_dims, x, a_dims, a);
    }
  }

  return true;
}

}  // namespace ynn

#endif  // XNNPACK_YNNPACK_SUBGRAPH_SLINKY_H_
