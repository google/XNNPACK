// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/subgraph/reduce.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "ynnpack/base/algorithm.h"
#include "ynnpack/base/arch.h"
#include "ynnpack/base/arithmetic.h"
#include "ynnpack/base/base.h"
#include "ynnpack/base/log.h"
#include "ynnpack/base/span.h"
#include "ynnpack/base/to_string.h"
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/kernels/reduce/reduce.h"
#include "ynnpack/kernels/ternary/ternary.h"
#include "ynnpack/subgraph/runtime.h"
#include "ynnpack/subgraph/slinky.h"
#include "ynnpack/subgraph/subgraph.h"
#include "ynnpack/subgraph/utils.h"
#include "slinky/base/arithmetic.h"
#include "slinky/builder/pipeline.h"
#include "slinky/builder/simplify.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"
#include "slinky/runtime/stmt.h"

namespace ynn {

float get_reduce_identity(ynn_reduce_operator op) {
  switch (op) {
    case ynn_reduce_sum:
    case ynn_reduce_sum_squared:
    case ynn_reduce_propagate_nan:
      return 0.0f;
    case ynn_reduce_max:
      return -std::numeric_limits<float>::infinity();
    case ynn_reduce_min:
      return std::numeric_limits<float>::infinity();
    default:
      return std::numeric_limits<float>::quiet_NaN();
  }
}

namespace {

ynn_type get_promoted_type(ynn_type type) {
  switch (type) {
    case ynn_type_int2:
    case ynn_type_int4:
      return ynn_type_int8;
    case ynn_type_fp8_e5m2:
      return ynn_type_fp16;
    case ynn_type_fp8_e4m3:
      return ynn_type_bf16;
    default:
      return type;
  }
}

// The wrapper for the kernel we use when we actually want to run a reduce
// kernel on some buffers.
auto make_unary_reduce_impl(const ynn_node::reduce& op, reduce_kernel kernel) {
  return [op, kernel](
             slinky::buffer<const void, max_tensor_rank> a,
             slinky::buffer<const void, max_tensor_rank> init_c,
             slinky::buffer<void, max_tensor_rank> c,
             const slinky::raw_buffer& reduction_bounds) -> slinky::index_t {
    bool init_output = true;
    if (op.keep_dims) {
      int r_dim = 0;
      // Slinky can omit trailing broadcast dimensions from a. They still
      // index distinct partial results, so visit all reduction dimensions.
      for (int i = 0; r_dim < reduction_bounds.rank; ++i) {
        if (op.k_dims[i]) {
          const slinky::dim& r_dim_i = reduction_bounds.dim(r_dim++);
          if (c.dim(i).stride() == 0) {
            assert(c.dim(i).is_point());
            if (r_dim_i.min() != 0) {
              // Only initialize the output of a broadcast if it's the first
              // tile.
              init_output = false;
            }
          } else {
            // We are writing a partial reduction result (avoiding a race
            // condition if this reduction dimension is parallelized). We need
            // to figure out which partial result to write to, which is the
            // index divided by the split factor of the partial results.
            slinky::index_t split_factor = r_dim_i.fold_factor();
            if (split_factor != slinky::dim::unfolded) {
              assert(split_factor > 0);
              // This currently allows for multiple partial reduction results,
              // but the way this works now is we will only write to the first
              // one. We initialize the rest, so the final reduction computes
              // the right thing, but this is a little wasteful if it happens.
              slinky::index_t c_min_i = r_dim_i.min() / split_factor;
              slinky::index_t c_max_i = r_dim_i.max() / split_factor;
              c.crop(i, c_min_i, c_max_i);
            }
          }
        }
      }
    } else {
      // Determine if this is the first tile in the reduction.
      for (int i = 0; i < reduction_bounds.rank; ++i) {
        if (reduction_bounds.dim(i).min() != 0) {
          init_output = false;
          break;
        }
      }
    }
    if (init_output) {
      // If this is the first tile, we need to initialize the output.
      if (init_c.base() == c.base()) {
        // The input and accumulator were aliased to the same buffer, we don't
        // need to copy it.
        // TODO: Do we need to slice init_c first? Or maybe just fall through to
        // slinky::copy and make it optimize this case?
      } else {
        slinky::copy(init_c, c);
      }
    }

    // Slice off the "channel" dimension if any.
    slinky::index_t c_stride_m = 0;
    if (op.channel_dim != max_tensor_rank) {
      assert(c.rank > 0);
      c_stride_m = c.dim(c.rank - 1).stride();
      c.slice(c.rank - 1);
    }

    // Conceptually, a reduction is c = f(c, a) for all indices of a. We need to
    // do a few things to implement this:
    // 1. We need broadcast dimensions in c corresponding to the reduction
    // dimensions in a. If `keep_dims` is false, that means inserting new
    // broadcast dimensions.
    // 2. Remove the dimensions handled by the kernel.
    // 3. We can optimize the loops over the buffers by fusing contiguous
    // dimensions where possible.
    size_t n = 1;
    size_t k1 = 1;
    size_t k2 = 1;
    size_t a_stride_n = 0;
    size_t a_stride_k2 = 0;

    int sliced = 0;
    int reduction_idx = 0;
    for (int i = 0; i < a.rank;) {
      const slinky::dim& a_dim_i = a.dim(i);
      if (a_dim_i.empty()) {
        // The reduction is an empty reduction, so we are done after
        // initializing the output.
        return 0;
      } else if (op.k_dims[i + sliced]) {
        const slinky::dim& r_dim_i = reduction_bounds.dim(reduction_idx);
        assert(r_dim_i.stride() == 0);

        assert(a_dim_i.contains(r_dim_i));
        const slinky::index_t r_extent_i = r_dim_i.extent();
        assert(!a_dim_i.is_folded(r_dim_i.min(), r_dim_i.max()));
        if (r_extent_i == 1) {
          // Slice extent 1 dimensions, they don't affect the result.
        } else if (k1 * a.elem_size == a_dim_i.stride()) {
          k1 *= r_extent_i;
        } else if (a_stride_k2 * k2 == a_dim_i.stride()) {
          k2 *= r_extent_i;
        } else if (k2 == 1) {
          k2 = r_extent_i;
          a_stride_k2 = a_dim_i.stride();
        } else {
          // This is a reduction dimension that is not handled by the kernel.
          if (op.keep_dims) {
            // Replace the existing dimension in c with the reduction dimension.
            c.mutable_dim(i) = r_dim_i;
          } else {
            // Add the reduction dimension to c.
            c.unslice(i, r_dim_i);
          }
          ++i;
          ++reduction_idx;
          continue;
        }
        // This is a reduction dimension that is handled by the kernel.
        a.slice(i, slinky::in_bounds{r_dim_i.min()});
        if (op.keep_dims) {
          // If op.keep_dims is true, that means the buffer has these
          // dimensions, but we don't want them there for dimensions we handle
          // with the kernel.
          c.slice(i);
        }
        ++sliced;
        ++reduction_idx;
      } else {
        const slinky::dim& c_dim_i = c.dim(i);
        const slinky::index_t c_extent_i = c_dim_i.extent();
        // Not a reduction dimension. If we haven't already found a dimension
        // for the kernel, give it this one.
        if (c_extent_i == 1) {
          // Slice extent 1 dimensions, they don't affect the result.
        } else if (c_dim_i.stride() == n * c.elem_size) {
          if (a_stride_n * n == a_dim_i.stride()) {
            n *= c_dim_i.extent();
          } else if (n == 1) {
            n = c_dim_i.extent();
            a_stride_n = a_dim_i.stride();
          } else {
            ++i;
            continue;
          }
        } else {
          ++i;
          continue;
        }
        assert(!a_dim_i.is_folded(c_dim_i));
        assert(!c_dim_i.is_folded());
        a.slice(i, slinky::in_bounds{c_dim_i.min()});
        c.slice(i);
        ++sliced;
      }
    }

    // The k1 kernel always works.
    reduce_kernel_fn kernel_fn = kernel.k1;
    if (k1 == 1 && (n == 1 || a_stride_n == a.elem_size)) {
      // There is no reduction in the k1 dimension, and the n dimension is
      // contiguous in a, the kn kernel will be much faster.
      kernel_fn = kernel.kn;
      k1 = k2;
      a_stride_n = a_stride_k2;
      k2 = 1;
    }

    slinky::for_each_element(
        [&](void* c0, const void* a) {
          void* c1 = offset_bytes(c0, c_stride_m);
          for (size_t i = 0; i < k2; ++i) {
            kernel_fn(n, k1, a_stride_n, a, c0, c1);
            a = offset_bytes(a, a_stride_k2);
          }
        },
        c, a);

    return 0;
  };
}

auto make_multiply_reduce_impl(const ynn_node::multiply_reduce& op,
                               ternary_kernel_fn kernel,
                               ternary_kernel_fn kernel_256,
                               ternary_kernel_fn kernel_128) {
  return [op, kernel, kernel_256, kernel_128](
             slinky::buffer<const void, max_tensor_rank> a,
             slinky::buffer<const void, max_tensor_rank> b,
             slinky::buffer<const void, max_tensor_rank> init_c,
             slinky::buffer<void, max_tensor_rank> c,
             const slinky::raw_buffer& reduction_bounds) -> slinky::index_t {
    bool init_output = true;
    for (int i = 0; i < reduction_bounds.rank; ++i) {
      if (reduction_bounds.dim(i).min() != 0) {
        init_output = false;
        break;
      }
    }
    if (init_output && init_c.base() != c.base()) {
      slinky::copy(init_c, c);
    }

    for (int i = 0; i < reduction_bounds.rank; ++i) {
      if (reduction_bounds.dim(i).empty()) {
        return 0;
      }
    }
    for (int i = 0; i < c.rank; ++i) {
      if (c.dim(i).empty()) {
        return 0;
      }
    }

    assert(!op.k_dims[0]);
    const int num_k_dims = op.k_dims.count();
    int first_k_dim = -1;
    int reduction_idx = 0;
    for (int i = 0; reduction_idx < num_k_dims; ++i) {
      if (op.k_dims[i]) {
        const slinky::dim r_dim_i = reduction_idx < reduction_bounds.rank
                                        ? reduction_bounds.dim(reduction_idx)
                                        : slinky::dim(0, 0, 0);
        ++reduction_idx;
        assert(r_dim_i.stride() == 0);
        if (first_k_dim == -1) {
          first_k_dim = i;
        }
        if (op.keep_dims) {
          while (c.rank <= i) {
            c.unslice(c.rank, slinky::dim::broadcast());
          }
          c.mutable_dim(i) = r_dim_i;
        } else {
          while (c.rank < i) {
            c.unslice(c.rank, slinky::dim::broadcast());
          }
          c.unslice(i, r_dim_i);
        }
      }
    }
    assert(first_k_dim > 0);

    // Peel dim 0 (the vectorized `n` dimension) and fuse any leading
    // non-reduction dimensions before `first_k_dim` into it. We must not fuse a
    // reduction dimension into `n` because `c` has stride 0 along reduction
    // dimensions, whereas ternary kernels require `n` to be dense in `x`.
    slinky::dim c_dims[2], a_dims[2], b_dims[2];
    c_dims[0] = slice_dim0(c);
    if (c_dims[0].empty()) {
      return 0;
    }
    a_dims[0] = slice_dim0(a, slinky::in_bounds{c_dims[0].min()});
    b_dims[0] = slice_dim0(b, slinky::in_bounds{c_dims[0].min()});

    auto same_exact_bounds = [](const slinky::dim& x, const slinky::dim& y) {
      return x.min() == y.min() && x.max() == y.max();
    };

    auto can_fuse_input_dim = [&](const slinky::dim& c_cur,
                                  const slinky::dim& c_next,
                                  const slinky::dim& in_cur,
                                  const slinky::dim& in_next,
                                  size_t elem_size) {
      if (in_cur.stride() == 0 && in_next.stride() == 0) {
        return true;
      }
      if (c_cur.min() == c_cur.max() && in_cur.min() == in_cur.max()) {
        return same_exact_bounds(c_next, in_next) &&
               (in_next.stride() == 0 || is_contiguous(in_next, elem_size));
      }
      return same_exact_bounds(c_cur, in_cur) &&
             same_exact_bounds(c_next, in_next) &&
             slinky::can_fuse(in_cur, in_next);
    };

    auto fuse_or_replace = [](const slinky::dim& cur,
                              const slinky::dim& next) -> slinky::dim {
      if (cur.stride() == 0 && next.stride() == 0) {
        return slinky::dim::broadcast();
      }
      if (cur.min() == cur.max()) {
        return next;
      }
      return slinky::fuse(cur, next);
    };

    for (int d = 1; d < first_k_dim && c.rank > 0; ++d) {
      const slinky::dim& c_next = c.dims[0];
      const slinky::dim& a_next = a.dim(0);
      const slinky::dim& b_next = b.dim(0);
      const bool can_fuse_c = (c_dims[0].min() == c_dims[0].max() &&
                               is_contiguous(c_next, c.elem_size)) ||
                              slinky::can_fuse(c_dims[0], c_next);
      if (c_next.empty() || !can_fuse_c ||
          !can_fuse_input_dim(c_dims[0], c_next, a_dims[0], a_next,
                              a.elem_size) ||
          !can_fuse_input_dim(c_dims[0], c_next, b_dims[0], b_next,
                              b.elem_size)) {
        break;
      }
      const slinky::index_t c_next_min = c_next.min();
      c_dims[0] = fuse_or_replace(c_dims[0], c_next);
      --c.rank;
      ++c.dims;
      if (a.rank > 0) {
        a_dims[0] = fuse_or_replace(
            a_dims[0], slice_dim0(a, slinky::in_bounds{c_next_min}));
      }
      if (b.rank > 0) {
        b_dims[0] = fuse_or_replace(
            b_dims[0], slice_dim0(b, slinky::in_bounds{c_next_min}));
      }
    }

    // Peel the `m` dimension (which may be a non-reduction dimension like M for
    // sequential memory access, or a reduction dimension when no inner
    // non-reduction dimension remains). We fuse additional leading dims into
    // `m` using exact bounds checks (not `same_bounds`), because `c` contains
    // reduction dimensions with `stride == 0` and `extent > 1`.
    c_dims[1] = slice_dim0(c);
    if (c_dims[1].empty()) {
      return 0;
    }
    a_dims[1] = slice_dim0(a, slinky::in_bounds{c_dims[1].min()});
    b_dims[1] = slice_dim0(b, slinky::in_bounds{c_dims[1].min()});
    auto can_fuse_m_input = [&](const slinky::dim& c_cur,
                                const slinky::dim& c_next,
                                const slinky::dim& in_cur,
                                const slinky::dim& in_next) {
      if (in_cur.stride() == 0 && in_next.stride() == 0) {
        return true;
      }
      return same_exact_bounds(c_cur, in_cur) &&
             same_exact_bounds(c_next, in_next) &&
             slinky::can_fuse(in_cur, in_next);
    };
    while (c.rank > 0) {
      const slinky::dim& c_next = c.dims[0];
      if (c_next.empty()) {
        return 0;
      }
      if (c_next.is_point() && c_next.fold_factor() <= 0) {
        const slinky::index_t c_next_min = slice_dim0(c).min();
        a.slice(0, slinky::in_bounds{c_next_min});
        b.slice(0, slinky::in_bounds{c_next_min});
        continue;
      }
      if (c_dims[1].is_point() && c_next.fold_factor() <= 0 &&
          a.dim(0).fold_factor() <= 0 && b.dim(0).fold_factor() <= 0) {
        c_dims[1] = slice_dim0(c);
        const slinky::index_t c_min = c_dims[1].min();
        a_dims[1] = slice_dim0(a, slinky::in_bounds{c_min});
        b_dims[1] = slice_dim0(b, slinky::in_bounds{c_min});
        continue;
      }
      const slinky::dim& a_next = a.dim(0);
      const slinky::dim& b_next = b.dim(0);
      if (!slinky::can_fuse(c_dims[1], c_next) ||
          !can_fuse_m_input(c_dims[1], c_next, a_dims[1], a_next) ||
          !can_fuse_m_input(c_dims[1], c_next, b_dims[1], b_next)) {
        break;
      }
      const slinky::index_t c_next_min = c_next.min();
      c_dims[1] = slinky::fuse(c_dims[1], c_next);
      --c.rank;
      ++c.dims;
      if (a.rank > 0) {
        const slinky::dim& a_sliced =
            slice_dim0(a, slinky::in_bounds{c_next_min});
        a_dims[1] = (a_dims[1].stride() == 0 && a_sliced.stride() == 0)
                        ? slinky::dim::broadcast()
                        : slinky::fuse(a_dims[1], a_sliced);
      }
      if (b.rank > 0) {
        const slinky::dim& b_sliced =
            slice_dim0(b, slinky::in_bounds{c_next_min});
        b_dims[1] = (b_dims[1].stride() == 0 && b_sliced.stride() == 0)
                        ? slinky::dim::broadcast()
                        : slinky::fuse(b_dims[1], b_sliced);
      }
    }

    const size_t m = c_dims[1].extent();
    const size_t n = c_dims[0].extent();
    const size_t stride_a_m =
        (m == 1 || a_dims[1].is_point()) ? 0 : a_dims[1].stride();
    const size_t stride_a_n =
        (n == 1 || a_dims[0].is_point() || a_dims[0].stride() == 0)
            ? 0
            : a_dims[0].stride();
    const size_t stride_b_m =
        (m == 1 || b_dims[1].is_point()) ? 0 : b_dims[1].stride();
    const size_t stride_b_n =
        (n == 1 || b_dims[0].is_point() || b_dims[0].stride() == 0)
            ? 0
            : b_dims[0].stride();
    const size_t stride_c_m =
        (m == 1 || c_dims[1].is_point()) ? 0 : c_dims[1].stride();
    const size_t stride_c_n =
        (n == 1 || c_dims[0].is_point() || c_dims[0].stride() == 0)
            ? 0
            : c_dims[0].stride();
    assert(stride_a_n == 0 || stride_a_n == a.elem_size);
    assert(stride_b_n == 0 || stride_b_n == b.elem_size);
    assert(stride_c_n == 0 || stride_c_n == c.elem_size);

    bool has_outer_loop = false;
    for (int i = 0; i < c.rank; ++i) {
      if (c.dim(i).extent() > 1) {
        has_outer_loop = true;
        break;
      }
    }

    // Tile `m` so the active slice of `c` stays in L1 cache across outer
    // reduction iterations.
    constexpr size_t kTargetCBytes = 16384;
    const size_t row_bytes = n * c.elem_size;
    const size_t tile_m =
        (has_outer_loop && stride_c_m != 0 && m * row_bytes > kTargetCBytes)
            ? std::max<size_t>(1, kTargetCBytes / row_bytes)
            : m;

    // Dispatch to a narrower kernel when the row is smaller than a 512-bit or
    // 256-bit vector to avoid masked store-to-load forwarding stalls across
    // tightly packed rows or reduction iterations.
    ternary_kernel_fn active_kernel = kernel;
    if (row_bytes < 32 && kernel_128 != nullptr) {
      active_kernel = kernel_128;
    } else if (row_bytes < 64 && kernel_256 != nullptr) {
      active_kernel = kernel_256;
    }

    for (size_t m_off = 0; m_off < m; m_off += tile_m) {
      const size_t cur_m = std::min(tile_m, m - m_off);
      slinky::for_each_element(
          [=](void* c_ptr, const void* a_ptr, const void* b_ptr) {
            void* c_tile = offset_bytes(c_ptr, m_off * stride_c_m);
            active_kernel(cur_m, n, stride_a_m, stride_a_n,
                          offset_bytes(a_ptr, m_off * stride_a_m), stride_b_m,
                          stride_b_n, offset_bytes(b_ptr, m_off * stride_b_m),
                          stride_c_m, stride_c_n, c_tile, stride_c_m, c_tile,
                          nullptr);
          },
          c, a, b);
    }

    return 0;
  };
}

ynn_type get_accumulator_type(ynn_reduce_operator op, ynn_type a_type) {
#ifdef YNN_ENABLE_FP64
  if (a_type == ynn_type_fp64) {
    return ynn_type_fp64;
  }
#endif
  switch (op) {
    case ynn_reduce_sum:
    case ynn_reduce_sum_squared:
      return ynn::type_is_integral(a_type) ? ynn_type_int32 : ynn_type_fp32;
    case ynn_reduce_max:
    case ynn_reduce_min:
    case ynn_reduce_min_max:
    case ynn_reduce_propagate_nan:
      return a_type;
    default:
      YNN_UNREACHABLE;
  }
}

// Makes an identity for a reduction. For most reductions, this is a simple
// rank-zero scalar. But for min_max reductions, we need a different reduction
// identity value for the min and the max.
slinky::raw_buffer_ptr make_reduce_identity(ynn_type type, int rank,
                                            ynn_reduce_operator op) {
  slinky::dim dims[max_tensor_rank];
  slinky::raw_buffer value;
  value.rank = 0;
  value.elem_size = ynn::type_size_bytes(type);
  value.dims = dims;

  float value_f32[2];
  size_t n = 1;
  if (op == ynn_reduce_min_max) {
    value.rank = rank;
    for (int i = 0; i < rank - 1; ++i) {
      value.mutable_dim(i) = slinky::dim::broadcast();
    }
    value.mutable_dim(rank - 1) = slinky::dim(0, 1, value.elem_size);
    value_f32[0] = get_reduce_identity(ynn_reduce_min);
    value_f32[1] = get_reduce_identity(ynn_reduce_max);
    n = 2;
  } else {
    value_f32[0] = get_reduce_identity(op);
  }

  assert(type_size_bytes(type) <= sizeof(double));
  alignas(double) char storage[2 * sizeof(double)] = {
      0,
  };
  value.base = storage;
  convert_n(value_f32, n, type, value.base);
  return slinky::raw_buffer::make_copy(value);
}

// make_split_factors hands out the tile area innermost-first, so an early
// large dimension can consume all of it and leave later dimensions with a
// split of 1. Guard against that with two reservation floors (alignments),
// both counted in the *stored* type: a sub-byte input is promoted, but
// the promoting convert fuses into the reduction loops and reads the
// packed stored input, so byte-derived floors must use its density, not
// the promoted one.
std::vector<slinky::expr> compute_reduce_alignments(
    ynn_type stored_type, span<const slinky::expr> extents,
    const axes_set& k_dims, slinky::index_t min_reduction_elems = 256,
    bool reserve_row_target = true) {
  // A tile is read as contiguous rows: dimension 0's split, extended by the
  // kept dimensions above it while their extents are covered whole. Short
  // rows are dominated by per-row kernel startup, which is especially
  // expensive for the sub-byte unpack.
  constexpr slinky::index_t row_target_bytes = 1024;
  // Each tile must reduce at least `min_reduction_elems` elements, as the
  // *product* of its reduction-dimension chunks, so writing out the partial
  // accumulators is amortized: with a chunk of 1 the "partial reduction" is
  // just an expensive copy of the input. This floor is also what lets a
  // reduction dimension small enough to fit in the tile reach its full extent,
  // so no partial reduction is created at all.

  const size_t stored_size = std::max<size_t>(1, type_size_bytes(stored_type));
  const slinky::index_t row_elems = std::max<size_t>(
      1, row_target_bytes * type_element_count(stored_type) / stored_size);
  // Alignments passed to make_split_factors must not exceed the extents, so
  // every floor below is clamped by the extent of its dimension.
  const int rank = extents.size();
  std::vector<slinky::expr> alignments(rank);
  if (reserve_row_target && rank > 0) {
    slinky::expr prefix = 1;
    for (int i = 0; i < rank && (i == 0 || (!k_dims[0] && !k_dims[i])); ++i) {
      if (!extents[i].defined()) continue;
      alignments[i] = slinky::simplify(slinky::max(
          1, slinky::min(slinky::ceil_div(slinky::expr(row_elems), prefix),
                         extents[i])));
      prefix = slinky::simplify(prefix * alignments[i]);
    }
  }
  // Visiting dimensions inner to outer, k_chunk_so_far accumulates the
  // chunk product already guaranteed by the inner reduction dimensions
  // (including dimension 0's row reservation when it is a reduction
  // dimension), so each outer reduction dimension only reserves the factor
  // still missing from the target.
  slinky::expr k_chunk_so_far = 1;
  for (int i = 0; i < rank; ++i) {
    if (!k_dims[i] || !extents[i].defined()) continue;
    if (!alignments[i].defined()) {
      alignments[i] = slinky::simplify(slinky::max(
          1, slinky::min(slinky::ceil_div(slinky::expr(min_reduction_elems),
                                          k_chunk_so_far),
                         extents[i])));
    }
    k_chunk_so_far = slinky::simplify(k_chunk_so_far * alignments[i]);
  }
  return alignments;
}

ynn_runtime_value make_reduce_init_input(ynn_runtime& runtime, uint32_t init_id,
                                         const ynn_runtime_value& output,
                                         ynn_reduce_operator op) {
  if (init_id != YNN_INVALID_VALUE_ID) {
    return runtime.value(init_id);
  }
  ynn_runtime_value input_c;
  input_c.buffer = slinky::buffer_expr::make_constant(
      runtime.globals.symbols, "identity",
      make_reduce_identity(output.type, output.rank(), op));
  return input_c;
}

slinky::box_expr make_reduce_c_bounds(
    const std::vector<slinky::var>& output_dims,
    const ynn_runtime_value& input_c) {
  slinky::box_expr c_bounds =
      make_elementwise_bounds(output_dims, input_c.physical_extents());
  while (c_bounds.size() < input_c.rank()) {
    c_bounds.push_back(all_bounds(input_c.physical_extent(c_bounds.size())));
  }
  return c_bounds;
}

std::vector<int> make_reduction_loop_order(
    slinky_globals& globals, const std::vector<slinky::var>& all_dims) {
  std::vector<int> order;
  order.reserve(all_dims.size());
  for (size_t d = 0; d < all_dims.size(); ++d) {
    if (!globals.is_pure_dim(all_dims[d])) order.push_back(d);
  }
  for (size_t d = 0; d < all_dims.size(); ++d) {
    if (globals.is_pure_dim(all_dims[d])) order.push_back(d);
  }
  return order;
}

struct reduce_loop_dims {
  slinky::buffer_expr_ptr reduction_buffer;
  std::vector<slinky::var> output_dims;
  std::vector<slinky::var> reduction_dims;
  std::vector<slinky::var> all_dims;
};

reduce_loop_dims make_reduce_loop_dims(
    ynn_runtime& runtime, int rank, const ynn::axes_set& k_dims, bool keep_dims,
    const std::vector<slinky::expr>& extents,
    const std::vector<slinky::expr>& split_factors = {}) {
  reduce_loop_dims result;
  // We want to be able to schedule producers for the reduction inside the
  // reduction loops. To be able to do this, we need the loops to be in the
  // slinky pipeline. To implement this, we make a dummy buffer that contains
  // the reduction dimensions as its dimensions, but with an element size and
  // stride of 0 (so it will not actually occupy any memory).
  // Both the output and this reduction buffer are outputs to the pipeline
  // stage, so slinky generates loops for both sets of dimensions. We can then
  // schedule these loops like any other dimensions.
  result.reduction_buffer = slinky::buffer_expr::make(
      runtime.globals.symbols, "reduction", k_dims.count(), 0);

  auto split_factor = [&](size_t i) {
    return i < split_factors.size() ? split_factors[i] : slinky::expr{};
  };

  int reduction_dim = 0;
  for (int i = 0; i < rank; ++i) {
    slinky::var dim_i = runtime.globals.make_dim(i);
    if (k_dims[i]) {
      // While this is a reduction dimension, we don't want the scheduling
      // mechanism to treat it like one. We can parallelize it.
      slinky::var reduction_dim_i =
          split_factor(i).defined()
              ? runtime.globals.make_dim(reduction_dim, "r")
              : runtime.globals.make_reduction_dim(reduction_dim);
      result.all_dims.push_back(reduction_dim_i);
      result.reduction_dims.push_back(reduction_dim_i);
      if (keep_dims) {
        result.output_dims.push_back(dim_i);
      }

      const slinky::expr& ext_i = extents[i];
      // Set up the reduction buffer. We pass the split factor to the callback
      // via the fold factor (since we don't actually need it otherwise).
      result.reduction_buffer->dim(reduction_dim).bounds =
          slinky::min_extent(0, max(ext_i.defined() ? ext_i : 1, 1));
      result.reduction_buffer->dim(reduction_dim).stride = 0;
      result.reduction_buffer->dim(reduction_dim).fold_factor = split_factor(i);
      ++reduction_dim;
    } else {
      result.all_dims.push_back(dim_i);
      result.output_dims.push_back(dim_i);
    }
  }
  return result;
}

}  // namespace

void define_reduce(ynn_subgraph& subgraph, ynn_node& node,
                   ynn_reduce_operator op, const ynn::axes_set& k_dims,
                   uint32_t input_a_id, uint32_t input_b_id,
                   uint32_t* output_id, bool keep_dims,
                   std::vector<slinky::expr> split_factors) {
  const ynn_value& a = subgraph.value(input_a_id);

  ynn_type output_type = get_accumulator_type(op, a.type);
  ynn_value& output = subgraph.get_output_value(output_id, output_type);

  auto split_factor = [&](size_t i) {
    return i < split_factors.size() ? split_factors[i] : slinky::expr{};
  };

  // Propagate shape
  output.extents = a.extents;
  for (int i = static_cast<int>(output.extents.size()) - 1; i >= 0; --i) {
    if (k_dims[i]) {
      if (keep_dims) {
        if (split_factor(i).defined()) {
          output.extents[i] = slinky::simplify(
              slinky::ceil_div(max(1, output.extents[i]), split_factor(i)));
        } else {
          output.extents[i] = {};
        }
      } else {
        output.extents.erase(output.extents.begin() + i);
      }
    }
  }

  int channel_dim = max_tensor_rank;
  if ((op == ynn_reduce_min_max) ||
      (input_b_id != YNN_INVALID_VALUE_ID &&
       subgraph.value(input_b_id).extents.size() ==
           output.extents.size() + 1)) {
    // This reduction adds a dimension for the min/max index.
    channel_dim = output.extents.size();
    output.extents.push_back(2);
  }

  if (input_b_id != YNN_INVALID_VALUE_ID) {
    const ynn_value& b = subgraph.value(input_b_id);
    if (b.as_scalar() == get_reduce_identity(op)) {
      // This is the default value, using the default enables some fusions to
      // happen.
      input_b_id = YNN_INVALID_VALUE_ID;
    } else if (b.type != output.type) {
      input_b_id = YNN_INVALID_VALUE_ID;
      ynn_define_convert(&subgraph, b.id, output.type, &input_b_id,
                         /*flags=*/0);
    }
  }

  node.inputs = {input_a_id, input_b_id};
  node.outputs = {*output_id};
  node.op = ynn_node::reduce{k_dims, op, keep_dims, channel_dim};

  node.create = [split_factors](const ynn_node& node, ynn_runtime& runtime) {
    const ynn_node::reduce& op = std::get<ynn_node::reduce>(node.op);
    const ynn_runtime_value& input_a = runtime.value(node.inputs[0]);
    ynn_runtime_value& output = runtime.value(node.outputs[0]);

    // Get the reduce kernel we are going to use.
    reduce_kernel kernel = get_reduce_kernel(op.op, input_a.type, output.type);
    if (!kernel.k1 || !kernel.kn) {
      YNN_LOG_ERROR() << "Unsupported reduction " << to_string(op.op) << " for "
                      << to_string(input_a.type) << " to "
                      << to_string(output.type);
      return ynn_status_unsupported_parameter;
    }

    ynn_runtime_value input_c =
        make_reduce_init_input(runtime, node.inputs[1], output, op.op);

    output.make_buffer(runtime);

    std::vector<slinky::expr> a_extents(input_a.rank());
    for (int i = 0; i < input_a.rank(); ++i) {
      a_extents[i] = input_a.extent(i);
    }
    reduce_loop_dims loop_dims = make_reduce_loop_dims(
        runtime, input_a.rank(), op.k_dims, op.keep_dims, a_extents,
        split_factors);

    slinky::box_expr a_bounds;
    slinky::box_expr a_crop;
    for (int i = 0; i < input_a.rank(); ++i) {
      if (op.k_dims[i]) {
        a_bounds.push_back(slinky::point(loop_dims.all_dims[i]));
        a_crop.push_back(slinky::min_extent(0, a_extents[i]));
      } else {
        a_bounds.push_back(
            elementwise_bounds(loop_dims.all_dims[i], a_extents[i]));
        a_crop.push_back({});
      }
    }

    slinky::box_expr c_bounds =
        make_reduce_c_bounds(loop_dims.output_dims, input_c);

    slinky::call_stmt::attributes attrs;
    attrs.name = node.to_string();
    // Allow the input_c and output to be computed in-place, which means we
    // don't need to initialize the accumulator.
    if (allow_in_place(input_c.id, output.id, *runtime.subgraph)) {
      attrs.allow_in_place = (1 << 1);
    }
    {
      int max_k_dim = -1;
      for (size_t d = 0; d < op.k_dims.size(); ++d) {
        if (op.k_dims[d]) max_k_dim = static_cast<int>(d);
      }
      const int in_batch_start = max_k_dim + 1;
      const int out_batch_start =
          op.keep_dims ? in_batch_start
                       : in_batch_start - static_cast<int>(op.k_dims.count());
      attrs.output_min_ranks = {out_batch_start,
                                std::numeric_limits<int>::max()};
      attrs.input_min_ranks = {in_batch_start, out_batch_start};
    }

    // Schedule the computed reduction loops innermost. A reduction loop is
    // always serial, so leaving it outside the parallel pure loops re-enters
    // the thread pool on every one of its iterations. It is also a matching
    // fence: nothing fuses at or below the first non-pure split, so an outer
    // reduction loop blocks the pure loops behind it from fusing at all.
    // Splits are still computed per dimension as before; only the loop order
    // changes (a partial reduction's given pr_split loops are pure and stay
    // where they are declared).
    std::vector<slinky::expr> phys_extents = input_a.physical_extents();
    ynn::scheduling_info sched;
    bool computed_reduction = false;
    for (size_t d = split_factors.size(); d < loop_dims.all_dims.size(); ++d) {
      if (phys_extents[d].defined() &&
          !runtime.globals.is_pure_dim(loop_dims.all_dims[d])) {
        computed_reduction = true;
      }
    }
    if (computed_reduction) {
      // When the reduction input is computed in this graph, reserve at least a
      // few reduction elements per tile (e.g. 8 blocks) so the reduction kernel
      // doesn't get called with k=1 per iteration while keeping intermediate
      // tiles small enough to stay in cache.
      constexpr slinky::index_t min_computed_reduction_elems = 4;
      std::vector<slinky::expr> alignments =
          input_a.is_internal()
              ? compute_reduce_alignments(input_a.type, phys_extents, op.k_dims,
                                          min_computed_reduction_elems,
                                          /*reserve_row_target=*/false)
              : std::vector<slinky::expr>{};
      std::vector<slinky::expr> splits = make_split_factors(
          runtime.globals, phys_extents, input_a.buffer->elem_size(),
          split_factors, /*loop_order=*/{}, alignments);
      sched = runtime.make_schedule(
          loop_dims.all_dims, phys_extents, splits,
          make_reduction_loop_order(runtime.globals, loop_dims.all_dims));
    } else {
      sched = runtime.make_schedule(loop_dims.all_dims, phys_extents,
                                    input_a.buffer->elem_size(), split_factors);
    }

    auto func = slinky::func::make(
        make_unary_reduce_impl(op, kernel),
        {{input_a.buffer, std::move(a_bounds), std::move(a_crop)},
         {input_c.buffer, std::move(c_bounds)}},
        {{output.buffer, std::move(loop_dims.output_dims)},
         {loop_dims.reduction_buffer, std::move(loop_dims.reduction_dims)}},
        std::move(attrs));

    runtime.funcs.push_back({std::move(func), std::move(sched)});
    return ynn_status_success;
  };
}

void define_multiply_reduce(ynn_subgraph& subgraph, ynn_node& node,
                            const ynn::axes_set& k_dims, uint32_t input_a_id,
                            uint32_t input_b_id, uint32_t input_c_id,
                            uint32_t* output_id, bool keep_dims,
                            ternary_kernel_fn kernel) {
  assert(kernel != nullptr);
  assert(!k_dims[0]);
  assert(*output_id != YNN_INVALID_VALUE_ID);

  node.inputs = {input_a_id, input_b_id, input_c_id};
  node.outputs = {*output_id};
  node.op = ynn_node::multiply_reduce{k_dims, keep_dims};

  const ynn_value& a_val = subgraph.value(input_a_id);
  const ynn_value& b_val = subgraph.value(input_b_id);
  const size_t min_rank = std::min(a_val.extents.size(), b_val.extents.size());
  for (size_t i = 0; i < min_rank; ++i) {
    if (a_val.extents[i].defined() && b_val.extents[i].defined()) {
      node.add_check(
          a_val.extents[i] == b_val.extents[i],
          {"dimension ", static_cast<int>(i), " (", a_val.extents[i], ") of ",
           ynn_node::input_idx{0}, " does not match dimension ",
           static_cast<int>(i), " (", b_val.extents[i], ") of ",
           ynn_node::input_idx{1}});
    }
  }

  node.create = [kernel](const ynn_node& node, ynn_runtime& runtime) {
    const ynn_node::multiply_reduce& op =
        std::get<ynn_node::multiply_reduce>(node.op);
    const ynn_runtime_value& input_a = runtime.value(node.inputs[0]);
    const ynn_runtime_value& input_b = runtime.value(node.inputs[1]);
    ynn_runtime_value& output = runtime.value(node.outputs[0]);

    ynn_runtime_value input_c =
        make_reduce_init_input(runtime, node.inputs[2], output, ynn_reduce_sum);

    output.make_buffer(runtime);

    const int rank = std::max(input_a.rank(), input_b.rank());
    const std::vector<slinky::expr> a_extents = input_a.physical_extents();
    const std::vector<slinky::expr> b_extents = input_b.physical_extents();
    std::vector<slinky::expr> phys_extents(rank);
    for (int i = 0; i < rank; ++i) {
      const slinky::expr a_ext = i < static_cast<int>(a_extents.size())
                                     ? a_extents[i]
                                     : slinky::expr{};
      const slinky::expr b_ext = i < static_cast<int>(b_extents.size())
                                     ? b_extents[i]
                                     : slinky::expr{};
      if (a_ext.defined() && b_ext.defined()) {
        phys_extents[i] = slinky::simplify(slinky::max(a_ext, b_ext));
      } else {
        phys_extents[i] = a_ext.defined() ? a_ext : b_ext;
      }
    }

    reduce_loop_dims loop_dims = make_reduce_loop_dims(
        runtime, rank, op.k_dims, op.keep_dims, phys_extents);

    auto make_input_bounds_and_crop =
        [&](const ynn_runtime_value& input,
            const std::vector<slinky::expr>& extents) {
          slinky::box_expr bounds;
          slinky::box_expr crop;
          for (int i = 0; i < input.rank(); ++i) {
            bounds.push_back(
                elementwise_bounds(loop_dims.all_dims[i], extents[i]));
            crop.push_back((op.k_dims[i] && extents[i].defined())
                               ? slinky::min_extent(0, extents[i])
                               : slinky::interval_expr{});
          }
          return std::make_pair(std::move(bounds), std::move(crop));
        };
    auto [a_bounds, a_crop] = make_input_bounds_and_crop(input_a, a_extents);
    auto [b_bounds, b_crop] = make_input_bounds_and_crop(input_b, b_extents);

    slinky::box_expr c_bounds =
        make_reduce_c_bounds(loop_dims.output_dims, input_c);

    slinky::call_stmt::attributes attrs;
    attrs.name = node.to_string();
    if (allow_in_place(input_c.id, output.id, *runtime.subgraph)) {
      attrs.allow_in_place = (1 << 2);
    }
    {
      int max_k_dim = -1;
      for (size_t d = 0; d < op.k_dims.size(); ++d) {
        if (op.k_dims[d]) max_k_dim = static_cast<int>(d);
      }
      const int in_batch_start = max_k_dim + 1;
      const int out_batch_start =
          op.keep_dims ? in_batch_start
                       : in_batch_start - static_cast<int>(op.k_dims.count());
      attrs.output_min_ranks = {out_batch_start,
                                std::numeric_limits<int>::max()};
      attrs.input_min_ranks = {in_batch_start, in_batch_start, out_batch_start};
    }

    const slinky::index_t min_reduction_elems =
        (input_a.is_internal() || input_b.is_internal()) ? 4 : 256;
    std::vector<slinky::expr> alignments = compute_reduce_alignments(
        output.type, phys_extents, op.k_dims, min_reduction_elems,
        /*reserve_row_target=*/false);
    std::vector<slinky::expr> splits = make_split_factors(
        runtime.globals, phys_extents, output.buffer->elem_size(),
        /*given_splits=*/{}, /*loop_order=*/{}, alignments);
    ynn::scheduling_info sched = runtime.make_schedule(
        loop_dims.all_dims, phys_extents, splits,
        make_reduction_loop_order(runtime.globals, loop_dims.all_dims));

    ternary_kernel_fn kernel_256 = nullptr;
    ternary_kernel_fn kernel_128 = nullptr;
#ifdef YNN_ARCH_X86
    const uint32_t required_flags =
        (runtime.subgraph->flags & YNN_FLAG_CONSISTENT_ARITHMETIC)
            ? ternary_flag::consistent_arithmetic
            : 0;
    const uint64_t supported = get_supported_arch_flags();
    constexpr uint64_t avx512_mask =
        arch_flag::avx512 | arch_flag::avx512bf16 | arch_flag::avx512fp16 |
        arch_flag::avx512vnni;
    constexpr uint64_t avx_mask = avx512_mask | arch_flag::avx |
                                  arch_flag::avx2 | arch_flag::fma3 |
                                  arch_flag::f16c | arch_flag::avxvnni;
    if (is_arch_supported(arch_flag::avx512, supported)) {
      kernel_256 = get_ternary_kernel(
          ternary_op::multiply_add, input_a.type, input_b.type, output.type,
          output.type, required_flags, supported & ~avx512_mask);
    }
    if (is_arch_supported(arch_flag::avx, supported)) {
      kernel_128 = get_ternary_kernel(
          ternary_op::multiply_add, input_a.type, input_b.type, output.type,
          output.type, required_flags, supported & ~avx_mask);
    }
#endif

    auto func = slinky::func::make(
        make_multiply_reduce_impl(op, kernel, kernel_256, kernel_128),
        {{input_a.buffer, std::move(a_bounds), std::move(a_crop)},
         {input_b.buffer, std::move(b_bounds), std::move(b_crop)},
         {input_c.buffer, std::move(c_bounds)}},
        {{output.buffer, std::move(loop_dims.output_dims)},
         {loop_dims.reduction_buffer, std::move(loop_dims.reduction_dims)}},
        std::move(attrs));

    runtime.funcs.push_back({std::move(func), std::move(sched)});
    return ynn_status_success;
  };
}

extern "C" {

ynn_status ynn_define_reduce(ynn_subgraph_t subgraph, ynn_reduce_operator op,
                             size_t num_axes, const int32_t* axes,
                             uint32_t input_a_id, uint32_t input_b_id,
                             uint32_t* output_id, uint32_t flags) {
  // Validate arguments.
  YNN_RETURN_IF_ERROR(validate_subgraph("reduce", subgraph));
  YNN_RETURN_IF_ERROR(
      validate_input_tensor("reduce", subgraph, "input_a_id", input_a_id));
  YNN_RETURN_IF_ERROR(validate_input_tensor("reduce", subgraph, "input_b_id",
                                            input_b_id, /*optional=*/true));
  YNN_RETURN_IF_ERROR(
      validate_output_tensor("reduce", subgraph, "output_id", output_id));

  const ynn_value* a_ptr = &subgraph->value(input_a_id);
  // The type the input is stored as. Sub-byte inputs may be promoted below,
  // but the (fused) convert still reads the stored input, so byte-density
  // derived floors must be computed from this type, not the promoted one.
  const ynn_type stored_type = a_ptr->type;
  ynn_type target_accumulator_type = get_accumulator_type(op, a_ptr->type);
  reduce_kernel kernel =
      get_reduce_kernel(op, a_ptr->type, target_accumulator_type);

  if ((flags & YNN_NODE_FLAG_PROPAGATE_NAN) &&
      (kernel.flags & reduce_flag::no_nan) && type_has_nan(a_ptr->type)) {
    // We've been asked to propagate NaNs, but this operation will not do so.
    // First, do the operation normally, which will fail to propagate NaNs.
    uint32_t min_max_id = YNN_INVALID_VALUE_ID;
    YNN_RETURN_IF_ERROR(
        ynn_define_reduce(subgraph, op, num_axes, axes, input_a_id, input_b_id,
                          &min_max_id, flags & ~YNN_NODE_FLAG_PROPAGATE_NAN));

    // Do a follow-up pass that propagates NaN where appropriate.
    return ynn_define_reduce(subgraph, ynn_reduce_propagate_nan, num_axes, axes,
                             input_a_id, min_max_id, output_id,
                             flags & ~YNN_NODE_FLAG_PROPAGATE_NAN);
  }
  if (!kernel.k1 || !kernel.kn) {
    if (type_element_count(a_ptr->type) == 1 ||
        (op != ynn_reduce_min && op != ynn_reduce_max &&
         op != ynn_reduce_min_max)) {
      ynn_type promoted_type = get_promoted_type(a_ptr->type);
      if (promoted_type != a_ptr->type) {
        uint32_t promoted_input_id = YNN_INVALID_VALUE_ID;
        YNN_RETURN_IF_ERROR(ynn_define_convert(
            subgraph, input_a_id, promoted_type, &promoted_input_id, flags));
        input_a_id = promoted_input_id;
      }
    }
  }
  const ynn_value& a = subgraph->value(input_a_id);

  ynn::axes_set k_dims;
  for (size_t i = 0; i < num_axes; ++i) {
    const int axis = axis_to_slinky_dim(a.rank(), axes[i]);
    if (axis < a.rank()) {
      k_dims[axis] = true;
    } else {
      // This is a reduction of an implicit broadcast, which is a no-op.
    }
  }

  uint32_t convert_to_id = YNN_INVALID_VALUE_ID;
  if (*output_id != YNN_INVALID_VALUE_ID) {
    ynn_type output_type = get_accumulator_type(op, a.type);
    if (subgraph->value(*output_id).type != output_type) {
      // We need to compute the reduction into an intermediate accumulator, and
      // convert to the output after.
      convert_to_id = *output_id;
      *output_id = YNN_INVALID_VALUE_ID;
    }
  }

  if (op != ynn_reduce_min_max && op != ynn_reduce_propagate_nan) {
    std::vector<slinky::expr> alignments =
        compute_reduce_alignments(stored_type, a.extents, k_dims);
    std::vector<slinky::expr> split_factors = make_split_factors(
        subgraph->globals, a.extents, type_size_bytes(a.type),
        /*given_splits=*/{}, /*loop_order=*/{}, alignments);

    // We should only do a partial reduction if we can prove that a dimension is
    // split. If needed, we could add a flag that would indicate we should
    // parallelize the reduction even if we don't know any of the dimensions are
    // split.
    bool partial_reduction = any_n(split_factors.size(), [&](size_t i) {
      return k_dims[i] && slinky::prove_true(split_factors[i] < a.extents[i]);
    });

    if (partial_reduction) {
      for (size_t i = 0; i < split_factors.size(); ++i) {
        // We need to create a separate variable for the partial reduction
        // splits to make them symbolic, so they can be overridden by the
        // scheduling algorithm later.
        if (k_dims[i] && split_factors[i].defined()) {
          split_factors[i] =
              subgraph->globals.make_split_var(split_factors[i], "pr_split");
        }
      }
      // We want to parallelize the reduction. If so, we need to split it into
      // two reductions: a parallelized reduction that produces partial
      // reductions of the result, and a secondary reduction that reduces the
      // partial results to the final result.
      uint32_t intermediate_id = YNN_INVALID_VALUE_ID;
      ynn_node node;
      define_reduce(*subgraph, node, op, k_dims, input_a_id,
                    YNN_INVALID_VALUE_ID, &intermediate_id, /*keep_dims=*/true,
                    split_factors);
      subgraph->add_node(std::move(node));

      input_a_id = intermediate_id;

      if (op == ynn_reduce_sum_squared) {
        // The partial results of a sum_squared reduction should be summed (and
        // not squared).
        op = ynn_reduce_sum;
      }
    }
  }

  // Make the node.
  const bool keep_dims = flags & YNN_NODE_FLAG_KEEP_DIMS;
  ynn_node node;
  define_reduce(*subgraph, node, op, k_dims, input_a_id, input_b_id, output_id,
                keep_dims);
  subgraph->add_node(std::move(node));

  if (convert_to_id != YNN_INVALID_VALUE_ID) {
    YNN_RETURN_IF_ERROR(ynn_define_unary(subgraph, ynn_unary_convert,
                                         *output_id, &convert_to_id, flags));
    *output_id = convert_to_id;
  }

  return ynn_status_success;
}

}  // extern "C"

}  // namespace ynn
