// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_YNNPACK_SUBGRAPH_DOT_H_
#define XNNPACK_YNNPACK_SUBGRAPH_DOT_H_

#include <cstddef>
#include <cstdint>

#include "ynnpack/include/ynnpack.h"
#include "ynnpack/kernels/dot/dot.h"
#include "ynnpack/subgraph/subgraph.h"
#include "slinky/runtime/buffer.h"
#include "slinky/runtime/expr.h"

namespace ynn {

void define_transpose_a(ynn_subgraph& subgraph, ynn_node& node,
                        slinky::index_t tile_m, slinky::index_t tile_k,
                        int m_dim, uint32_t input_a_id, uint32_t output_id);

// Returns true if dots of type uint8 x `b_type` are faster than dots of type
// int8 x `b_type`.
bool prefer_uint8_dot(ynn_type b_type);

// Packs `b` for `kernel`. If `block_n` is defined, it is used instead of the
// block size of n that this would choose.
uint32_t define_pack_b(ynn_subgraph& subgraph, const dot_type& type,
                       const dot_kernel& kernel, size_t num_k_dims,
                       uint32_t input_b_id, bool transpose = false,
                       slinky::expr block_n = slinky::expr());

// Defines a blockwise dot, where the blocks of `block_size` values of k each
// have their own scale:
//
//   output(m, n) = c(m, n) + sum_kb scale(kb, n) *
//       sum_{k in block kb} a(m, k) * b(k, n)
//
// `a` is [m, k], `b` is [k, n], `scale` is [k / block_size, n] (with any
// dimensions of extent 1 in between) of fp32 or fp16 values, and `c` and the
// output are fp32. Returns `ynn_status_unsupported_parameter` without modifying
// the subgraph if `can_define_scaled_dot` is false.
ynn_status define_scaled_dot(ynn_subgraph& subgraph, uint32_t input_a_id,
                             uint32_t input_b_id, uint32_t input_scale_id,
                             uint32_t input_c_id, uint32_t* output_id,
                             uint32_t flags);

// Returns true if there is a kernel for a scaled dot of an `a_type` A.
bool can_define_scaled_dot(const ynn_subgraph& subgraph, ynn_type a_type,
                           uint32_t input_b_id, uint32_t input_scale_id);

}  // namespace ynn

#endif  // XNNPACK_YNNPACK_SUBGRAPH_DOT_H_
