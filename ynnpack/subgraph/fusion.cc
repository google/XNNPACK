// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "ynnpack/base/algorithm.h"
#include "ynnpack/base/log.h"
#include "ynnpack/base/span.h"
#include "ynnpack/base/to_string.h"
#include "ynnpack/base/type.h"
#include "ynnpack/include/ynnpack.h"
#include "ynnpack/kernels/binary/binary.h"
#include "ynnpack/kernels/dequantize_dot/dequantize_dot.h"
#include "ynnpack/kernels/reduce/reduce.h"
#include "ynnpack/kernels/ternary/ternary.h"
#include "ynnpack/kernels/unary/unary.h"
#include "ynnpack/subgraph/copy.h"
#include "ynnpack/subgraph/dot.h"
#include "ynnpack/subgraph/elementwise.h"
#include "ynnpack/subgraph/fusion_lut.h"
#include "ynnpack/subgraph/fusion_types.h"
#include "ynnpack/subgraph/gather.h"
#include "ynnpack/subgraph/reduce.h"
#include "ynnpack/subgraph/static_transpose.h"
#include "ynnpack/subgraph/stencil_copy.h"
#include "ynnpack/subgraph/subgraph.h"
#include "slinky/builder/simplify.h"
#include "slinky/runtime/expr.h"

namespace ynn {

namespace {

bool is_unary_node(const ynn_node& node, ynn_unary_operator op) {
  const ynn_node::unary_elementwise* unary =
      std::get_if<ynn_node::unary_elementwise>(&node.op);
  return unary && unary->op == op;
}
bool is_binary_node(const ynn_node& node, ynn_binary_operator op) {
  const ynn_node::binary_elementwise* binary =
      std::get_if<ynn_node::binary_elementwise>(&node.op);
  return binary && binary->op == op;
}
bool is_ternary_node(const ynn_node& node, ternary_op op) {
  const ynn_node::ternary_elementwise* ternary =
      std::get_if<ynn_node::ternary_elementwise>(&node.op);
  return ternary && ternary->op == op;
}

// Returns true if `node` is a convert that consumers can read through, i.e.
// read the input of the convert instead of its output. This is only allowed if
// the convert is lossless, or excess precision is allowed.
bool is_elidable_convert(const ynn_subgraph& subgraph, const ynn_node& node) {
  if (!is_unary_node(node, ynn_unary_convert)) return false;
  const ynn_value& input = subgraph.value(node.inputs[0]);
  const ynn_value& output = subgraph.value(node.outputs[0]);
  if (is_convert_lossless(input.type, output.type)) return true;
  return (subgraph.flags & YNN_FLAG_NO_EXCESS_PRECISION) == 0 &&
         (output.flags & YNN_VALUE_FLAG_NO_EXCESS_PRECISION) == 0;
}

bool is_square_node(const ynn_node& node) {
  if (is_unary_node(node, ynn_unary_square)) {
    return true;
  } else if (is_binary_node(node, ynn_binary_multiply) &&
             node.inputs[0] == node.inputs[1]) {
    return true;
  }
  return false;
}

struct scalar_arithmetic {
  // This represents an operation a*x + b
  ynn_node* producer = nullptr;
  uint32_t x_id = YNN_INVALID_VALUE_ID;
  real a = 1.0;
  real b = 0.0;
  ynn_node* consumer = nullptr;
};

// These nodes do not change the value of any element in a value.
bool is_layout_transform(const ynn_node& node) {
  return std::holds_alternative<ynn_node::copy>(node.op) ||
         std::holds_alternative<ynn_node::gather>(node.op) ||
         std::holds_alternative<ynn_node::reshape>(node.op) ||
         std::holds_alternative<ynn_node::static_broadcast>(node.op) ||
         std::holds_alternative<ynn_node::static_slice>(node.op) ||
         std::holds_alternative<ynn_node::static_transpose>(node.op);
}

// If `node` is a linear expression of scalar constants, returns
// `scalar_arithmetic` describing the operation.
std::optional<scalar_arithmetic> is_scalar_arithmetic(
    const ynn_subgraph& subgraph, subgraph_analysis& analysis, ynn_node& node,
    bool allow_layout_transform = false) {
  if (is_layout_transform(node)) {
    if (!allow_layout_transform) return std::nullopt;
    // If this is a layout transform, scalar arithmetic is invariant, so we can
    // skip it.
    ynn_node* producer = analysis.producer_of(node.inputs[0]);
    if (!producer) return std::nullopt;
    uint32_t output_id = producer->outputs[0];
    if (analysis.consumers[output_id].size() != 1 ||
        subgraph.value(output_id).is_external_output()) {
      return std::nullopt;
    }
    return is_scalar_arithmetic(subgraph, analysis, *producer,
                                allow_layout_transform);
  }
  if (const auto* ternary =
          std::get_if<ynn_node::ternary_elementwise>(&node.op)) {
    auto a = subgraph.value(node.inputs[0]).as_scalar();
    auto b = subgraph.value(node.inputs[1]).as_scalar();
    auto c = subgraph.value(node.inputs[2]).as_scalar();

    if (ternary->op == ternary_op::multiply_add) {
      if (!a && b && c) {
        return scalar_arithmetic{&node, node.inputs[0], *b, *c};
      }
      if (a && !b && c) {
        return scalar_arithmetic{&node, node.inputs[1], *a, *c};
      }
      if (a && b && !c) {
        return scalar_arithmetic{&node, node.inputs[2], 1.0, (*a) * (*b)};
      }
    } else if (ternary->op == ternary_op::subtract_multiply) {
      if (!a && b && c) {
        return scalar_arithmetic{&node, node.inputs[0], -*b, *c};
      }
      if (a && !b && c) {
        return scalar_arithmetic{&node, node.inputs[1], -*a, *c};
      }
      if (a && b && !c) {
        return scalar_arithmetic{&node, node.inputs[2], 1.0, -(*a) * (*b)};
      }
    } else if (ternary->op == ternary_op::multiply) {
      if (!a && b && c) {
        return scalar_arithmetic{&node, node.inputs[0], (*b) * (*c), 0.0};
      }
      if (a && !b && c) {
        return scalar_arithmetic{&node, node.inputs[1], (*a) * (*c), 0.0};
      }
      if (a && b && !c) {
        return scalar_arithmetic{&node, node.inputs[2], (*a) * (*b), 0.0};
      }
    }
  }
  if (is_unary_node(node, ynn_unary_negate)) {
    return scalar_arithmetic{&node, node.inputs[0], -1.0, 0.0};
  }
  const ynn_node::binary_elementwise* binary =
      std::get_if<ynn_node::binary_elementwise>(&node.op);
  if (binary == nullptr) return std::nullopt;

  if (const auto b = subgraph.value(node.inputs[1]).as_scalar()) {
    switch (binary->op) {
      case ynn_binary_add:
        return scalar_arithmetic{&node, node.inputs[0], 1.0, *b};
      case ynn_binary_subtract:
        return scalar_arithmetic{&node, node.inputs[0], 1.0, -*b};
      case ynn_binary_multiply:
        return scalar_arithmetic{&node, node.inputs[0], *b, 0.0};
      case ynn_binary_divide:
        return scalar_arithmetic{&node, node.inputs[0], real(1.0) / *b, 0.0};
      default:
        return std::nullopt;
    }
  }

  if (const auto a = subgraph.value(node.inputs[0]).as_scalar()) {
    switch (binary->op) {
      case ynn_binary_add:
        return scalar_arithmetic{&node, node.inputs[1], 1.0, *a};
      case ynn_binary_subtract:
        return scalar_arithmetic{&node, node.inputs[1], -1.0, *a};
      case ynn_binary_multiply:
        return scalar_arithmetic{&node, node.inputs[1], *a, 0.0};
      default:
        return std::nullopt;
    }
  }
  return std::nullopt;
}

// Replace `from_id` with `to_id` in the subgraph, assuming `node` is the
// producer of `from_id`. If `from_id` is an external output, replaces `node`
// with a copy node from `to_id` to `from_id`, otherwise invalidates the node.
// Returns true if `node` was made obsolete.
bool replace_uses(subgraph_analysis& analysis, ynn_subgraph& subgraph,
                  ynn_node& node, uint32_t from_id, uint32_t to_id) {
  if (subgraph.value(from_id).is_external_output()) {
    // The output is external. Can we rewrite the producer of the new value to
    // produce this value instead?
    if (!subgraph.value(to_id).is_external()) {
      if (ynn_node* producer = analysis.producer_of(to_id)) {
        // Redefine the producer of `to_id` to produce `from_id` instead.
        analysis.invalidate_node(node);
        analysis.update_node(*producer, [&]() {
          for (uint32_t& o : producer->outputs) {
            if (o == to_id) o = from_id;
          }
        });
        // Update consumers of the producer.
        replace_uses(analysis, subgraph, *producer, to_id, from_id);
        return true;
      }
    }
    YNN_LOG_DEBUG() << "Replacing node " << node.to_string() << " with copy";
    analysis.update_node(node, [&]() {
      ynn::define_copy(subgraph, node, to_id, from_id, /*flags=*/0);
    });
    return false;
  } else {
    YNN_LOG_DEBUG() << "Replacing uses of " << from_id << " with " << to_id;
    analysis.replace_all_uses(from_id, to_id);
    return true;
  }
}

uint32_t binary_flags(const ynn_subgraph& subgraph) {
  return (subgraph.flags & YNN_FLAG_CONSISTENT_ARITHMETIC)
             ? ynn::binary_flag::consistent_arithmetic
             : 0;
}

uint32_t ternary_flags(const ynn_subgraph& subgraph) {
  return (subgraph.flags & YNN_FLAG_CONSISTENT_ARITHMETIC)
             ? ynn::ternary_flag::consistent_arithmetic
             : 0;
}

// Rewrite divide(x, sqrt(y)) to multiply(x, rsqrt(y))
bool rewrite_divide_sqrt(ynn_subgraph& subgraph, ynn_node& node,
                         subgraph_analysis& analysis) {
  if (!is_binary_node(node, ynn_binary_divide)) {
    return false;
  }

  ynn_node* producer = analysis.producer_of(node.inputs[1]);
  if (!producer) return false;
  const auto* unary = std::get_if<ynn_node::unary_elementwise>(&producer->op);
  if (!unary || unary->op != ynn_unary_sqrt) {
    // The denominator of the divide is not a square root.
    return false;
  }

  if (analysis.consumers[producer->outputs[0]].size() != 1 ||
      subgraph.value(producer->outputs[0]).is_external_output()) {
    // The square root is used by something else.
    return false;
  }

  // This is x/sqrt(y).
  const ynn_value& x = subgraph.value(node.inputs[0]);
  const ynn_value& sqrt_y = subgraph.value(producer->outputs[0]);
  const ynn_value& y = subgraph.value(producer->inputs[0]);
  const ynn_value& output = subgraph.value(node.outputs[0]);

  const ynn::unary_kernel_fn rsqrt_kernel =
      ynn::get_unary_kernel(ynn_unary_rsqrt, y.type, sqrt_y.type);
  const ynn::binary_kernel_fn multiply_kernel =
      ynn::get_binary_kernel(ynn_binary_multiply, x.type, sqrt_y.type,
                             output.type, binary_flags(subgraph));

  if (rsqrt_kernel != nullptr && multiply_kernel != nullptr) {
    YNN_LOG_DEBUG() << "Rewriting x/sqrt(y) to x*rsqrt(y)";
    ynn::define_unary(subgraph, *producer, y.id, sqrt_y.id, ynn_unary_rsqrt,
                      rsqrt_kernel, unary->params);
    ynn::define_binary(subgraph, node, x.id, sqrt_y.id, output.id,
                       ynn_binary_multiply, multiply_kernel);
    return true;
  }
  return false;
}

// Rewrite x * (1/y) to x / y
bool rewrite_multiply_reciprocal(ynn_subgraph& subgraph, ynn_node& node,
                                 subgraph_analysis& analysis) {
  if (!is_binary_node(node, ynn_binary_multiply)) {
    return false;
  }

  // Check if a value is 1/y.
  // Returns the value ID of y if it is 1/y, otherwise returns
  // YNN_INVALID_VALUE_ID.
  auto get_reciprocal_denominator = [&](uint32_t value_id) -> uint32_t {
    ynn_node* producer = analysis.producer_of(value_id);
    if (!producer || !is_binary_node(*producer, ynn_binary_divide)) {
      return YNN_INVALID_VALUE_ID;
    }
    const ynn_value& numerator = subgraph.value(producer->inputs[0]);
    std::optional<ynn::real> scalar = numerator.as_scalar();
    if (scalar && *scalar == 1.0) {
      if (analysis.consumers[producer->outputs[0]].size() == 1 &&
          !subgraph.value(producer->outputs[0]).is_external_output()) {
        return producer->inputs[1];
      }
    }
    return YNN_INVALID_VALUE_ID;
  };

  uint32_t y_id = get_reciprocal_denominator(node.inputs[1]);
  uint32_t x_id = node.inputs[0];
  if (y_id == YNN_INVALID_VALUE_ID) {
    y_id = get_reciprocal_denominator(node.inputs[0]);
    x_id = node.inputs[1];
  }

  if (y_id == YNN_INVALID_VALUE_ID) {
    return false;
  }

  // We found x * (1/y). Rewrite to x / y.
  const ynn_value& x = subgraph.value(x_id);
  const ynn_value& y = subgraph.value(y_id);
  const ynn_value& output = subgraph.value(node.outputs[0]);

  const ynn::binary_kernel_fn divide_kernel = ynn::get_binary_kernel(
      ynn_binary_divide, x.type, y.type, output.type, binary_flags(subgraph));

  if (divide_kernel != nullptr) {
    YNN_LOG_DEBUG() << "Rewriting x * (1/y) to x / y";
    analysis.update_node(node, [&]() {
      ynn::define_binary(subgraph, node, x.id, y.id, output.id,
                         ynn_binary_divide, divide_kernel);
    });
    return true;
  }

  return false;
}

// We rewrite outer(inner(op[0], op[1]), op[2]) or
// outer(op[2], inner(op[0], op[1])) to
// ternary(op[a], op[b], op[c])
struct ternary_rewrite {
  ternary_op op = ternary_op::invalid;
  int a = 0;
  int b = 1;
  int c = 2;
  // Which operands can be commuted with any other operand in the set.
  int commutative_set = 0;
  // If this rewrite requires the inner binary op to appear as operand 0 or 1 of
  // the outer binary op, this optional should be set to that index.
  std::optional<int> inner_operand = std::nullopt;
};

ternary_rewrite get_ternary_rewrite(ynn_binary_operator outer,
                                    ynn_binary_operator inner) {
  if (outer == ynn_binary_add && inner == ynn_binary_multiply) {
    return {ternary_op::multiply_add, /*a=*/0, /*b=*/1, /*c=*/2,
            /*commutative_set=*/0b011};
  } else if (outer == ynn_binary_multiply && inner == ynn_binary_multiply) {
    return {ternary_op::multiply, /*a=*/0, /*b=*/1, /*c=*/2,
            /*commutative_set=*/0b111};
  } else if (outer == ynn_binary_min && inner == ynn_binary_max) {
    return {ternary_op::clamp, /*a=*/0, /*b=*/1, /*c=*/2,
            /*commutative_set=*/0b011};
  } else if (outer == ynn_binary_subtract && inner == ynn_binary_multiply) {
    return {ternary_op::subtract_multiply,
            /*a=*/2,
            /*b=*/0,
            /*c=*/1,
            /*commutative_set=*/0b110,
            /*inner_operand=*/1};
  } else {
    return {};
  }
}

// Rewrite outer(inner(a, b), c) to ternary(a, b, c)
bool rewrite_ternary(ynn_subgraph& subgraph, ynn_node& node,
                     subgraph_analysis& analysis) {
  const auto* outer = std::get_if<ynn_node::binary_elementwise>(&node.op);
  if (!outer) return false;

  for (int i : {0, 1}) {
    ynn_node* producer = analysis.producer_of(node.inputs[i]);
    if (!producer) continue;
    ynn_binary_operator inner;
    if (const auto* unary =
            std::get_if<ynn_node::unary_elementwise>(&producer->op)) {
      if (unary->op == ynn_unary_square) {
        inner = ynn_binary_multiply;
      } else {
        continue;
      }
    } else if (const auto* binary =
                   std::get_if<ynn_node::binary_elementwise>(&producer->op)) {
      inner = binary->op;
    } else {
      continue;
    }

    if (analysis.consumers[producer->outputs[0]].size() != 1) continue;

    ternary_rewrite r = get_ternary_rewrite(outer->op, inner);
    if (r.op == ternary_op::invalid) continue;
    if (r.inner_operand && r.inner_operand != i) continue;

    // If the inner operator was a unary op, we duplicate the operand.
    const uint32_t ops[] = {
        producer->inputs[0],
        producer->inputs[producer->inputs.size() == 1 ? 0 : 1],
        node.inputs[1 - i],
    };

    const uint32_t input_ids[] = {
        ops[r.a],
        ops[r.b],
        ops[r.c],
    };

    // This sequence of binary ops matches. Do we have a kernel for this case?
    int perm[3] = {0, 1, 2};
    do {
      if (any_n(3, [&](int i) {
            return perm[i] != i && (r.commutative_set & (1 << i)) == 0;
          })) {
        // We commuted an operand we aren't allowed to commute.
        continue;
      }

      const ynn_value& a = subgraph.value(input_ids[perm[0]]);
      const ynn_value& b = subgraph.value(input_ids[perm[1]]);
      const ynn_value& c = subgraph.value(input_ids[perm[2]]);
      const ynn_value& x = subgraph.value(node.outputs[0]);
      const ynn::ternary_kernel_fn kernel = ynn::get_ternary_kernel(
          r.op, a.type, b.type, c.type, x.type, ternary_flags(subgraph));
      if (kernel != nullptr) {
        // Yes we do. Rewrite this to a ternary op.
        YNN_LOG_DEBUG() << "Rewriting " << to_string(outer->op) << "("
                        << to_string(inner) << "(a, b), c) to "
                        << to_string(r.op) << "(a, b, c)";
        analysis.update_node(node, [&]() {
          ynn::define_ternary(subgraph, node, a.id, b.id, c.id, x.id, r.op,
                              kernel);
        });
        return true;
      }
    } while (std::next_permutation(perm, perm + 3));
  }
  return false;
}

// Rewrite binary(convert(x), y) to binary(x, y) if a kernel exists for the
// input types.
bool rewrite_binary_convert(ynn_subgraph& subgraph, ynn_node& node,
                            subgraph_analysis& analysis) {
  const ynn_node::binary_elementwise* binary =
      std::get_if<ynn_node::binary_elementwise>(&node.op);
  if (!binary) return false;

  ynn_node* producers[2] = {analysis.producer_of(node.inputs[0]),
                            analysis.producer_of(node.inputs[1])};
  bool is_convert[2] = {
      producers[0] && is_elidable_convert(subgraph, *producers[0]),
      producers[1] && is_elidable_convert(subgraph, *producers[1])};

  if (!is_convert[0] && !is_convert[1]) {
    return false;
  }

  const ynn_value& a =
      subgraph.value(is_convert[0] ? producers[0]->inputs[0] : node.inputs[0]);
  const ynn_value& b =
      subgraph.value(is_convert[1] ? producers[1]->inputs[0] : node.inputs[1]);
  const ynn_value& output = subgraph.value(node.outputs[0]);

  // If it's a square, we must rewrite both or neither to keep it a square.
  if (node.inputs[0] == node.inputs[1] && is_convert[0]) {
    ynn::binary_kernel_fn kernel = ynn::get_binary_kernel(
        binary->op, a.type, b.type, output.type, binary_flags(subgraph));
    if (kernel != nullptr) {
      YNN_LOG_DEBUG() << "Rewriting " << to_string(binary->op)
                      << "(convert(x), convert(x)) to " << to_string(binary->op)
                      << "(x, x)";
      analysis.update_node(node, [&]() {
        ynn::define_binary(subgraph, node, a.id, b.id, output.id, binary->op,
                           kernel);
      });
      return true;
    }
    return false;
  }

  // If both are converts, try rewriting both.
  if (is_convert[0] && is_convert[1]) {
    ynn::binary_kernel_fn kernel = ynn::get_binary_kernel(
        binary->op, a.type, b.type, output.type, binary_flags(subgraph));
    if (kernel != nullptr) {
      YNN_LOG_DEBUG() << "Rewriting " << to_string(binary->op)
                      << "(convert(x), convert(y)) to " << to_string(binary->op)
                      << "(x, y)";
      analysis.update_node(node, [&]() {
        ynn::define_binary(subgraph, node, a.id, b.id, output.id, binary->op,
                           kernel);
      });
      return true;
    }
  }

  // Try rewriting just one.
  for (int i : {0, 1}) {
    if (!is_convert[i]) continue;
    ynn_type type_a = i == 0 ? a.type : subgraph.value(node.inputs[0]).type;
    ynn_type type_b = i == 1 ? b.type : subgraph.value(node.inputs[1]).type;
    ynn::binary_kernel_fn kernel = ynn::get_binary_kernel(
        binary->op, type_a, type_b, output.type, binary_flags(subgraph));
    if (kernel != nullptr) {
      YNN_LOG_DEBUG() << "Rewriting " << to_string(binary->op)
                      << "(convert(x), y) to " << to_string(binary->op)
                      << "(x, y)";
      analysis.update_node(node, [&]() {
        ynn::define_binary(subgraph, node, i == 0 ? a.id : node.inputs[0],
                           i == 1 ? b.id : node.inputs[1], output.id,
                           binary->op, kernel);
      });
      return true;
    }
  }

  return false;
}

// Rewrite convert(elementwise(a, ...)) to elementwise(a, ...) if a kernel
// exists for the output type.
bool rewrite_convert_elementwise(ynn_subgraph& subgraph, ynn_node& node,
                                 subgraph_analysis& analysis) {
  if (!is_unary_node(node, ynn_unary_convert)) return false;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;
  if (const auto* unary =
          std::get_if<ynn_node::unary_elementwise>(&producer->op)) {
    const ynn_value& a = subgraph.value(producer->inputs[0]);
    const ynn_value& x = subgraph.value(node.outputs[0]);

    if (unary->op == ynn_unary_convert) {
      // We fuse two converts elsewhere.
      return false;
    }

    ynn::unary_kernel_fn kernel =
        ynn::get_unary_kernel(unary->op, a.type, x.type);
    if (!kernel) return false;
    YNN_LOG_DEBUG() << "Rewriting "
                    << "convert(" << to_string(unary->op) << "(a)) to "
                    << to_string(unary->op) << "(a)";
    analysis.update_node(node, [&]() {
      ynn::define_unary(subgraph, node, a.id, x.id, unary->op, kernel,
                        unary->params);
    });
    return true;
  } else if (const auto* binary =
                 std::get_if<ynn_node::binary_elementwise>(&producer->op)) {
    const ynn_value& a = subgraph.value(producer->inputs[0]);
    const ynn_value& b = subgraph.value(producer->inputs[1]);
    const ynn_value& x = subgraph.value(node.outputs[0]);

    ynn::binary_kernel_fn kernel = ynn::get_binary_kernel(
        binary->op, a.type, b.type, x.type, binary_flags(subgraph));
    if (!kernel) return false;
    YNN_LOG_DEBUG() << "Rewriting "
                    << "convert(" << to_string(binary->op) << "(a, b)) to "
                    << to_string(binary->op) << "(a, b)";
    analysis.update_node(node, [&]() {
      ynn::define_binary(subgraph, node, a.id, b.id, x.id, binary->op, kernel);
    });
    return true;
  } else if (const auto* ternary =
                 std::get_if<ynn_node::ternary_elementwise>(&producer->op)) {
    const ynn_value& a = subgraph.value(producer->inputs[0]);
    const ynn_value& b = subgraph.value(producer->inputs[1]);
    const ynn_value& c = subgraph.value(producer->inputs[2]);
    const ynn_value& x = subgraph.value(node.outputs[0]);

    ynn::ternary_kernel_fn kernel = ynn::get_ternary_kernel(
        ternary->op, a.type, b.type, c.type, x.type, ternary_flags(subgraph));
    if (!kernel) return false;
    YNN_LOG_DEBUG() << "Rewriting "
                    << "convert(" << to_string(ternary->op) << "(a, b, c)) to "
                    << to_string(ternary->op) << "(a, b, c)";
    analysis.update_node(node, [&]() {
      ynn::define_ternary(subgraph, node, a.id, b.id, c.id, x.id, ternary->op,
                          kernel);
    });
    return true;
  }
  return false;
}

// Rewrite -multiply(b, c) to subtract_multiply(a, b, c)
bool rewrite_negate_multiply(ynn_subgraph& subgraph, ynn_node& node,
                             subgraph_analysis& analysis) {
  if (!is_unary_node(node, ynn_unary_negate)) return false;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (producer && is_binary_node(*producer, ynn_binary_multiply) &&
      analysis.consumers[producer->outputs[0]].size() == 1) {
    // This is a subtract_multiply. Do we have a kernel for this case?
    const ynn_value& b = subgraph.value(producer->inputs[0]);
    const ynn_value& c = subgraph.value(producer->inputs[1]);
    const ynn_value& x = subgraph.value(node.outputs[0]);
    uint32_t a_id = subgraph.get_scalar_value_id(x.type, 0.0f);
    const ynn_value& a = subgraph.value(a_id);

    const ynn::ternary_kernel_fn kernel = ynn::get_ternary_kernel(
        ynn::ternary_op::subtract_multiply, a.type, b.type, c.type, x.type,
        ternary_flags(subgraph));
    if (kernel != nullptr) {
      YNN_LOG_DEBUG()
          << "Rewriting -multiply(b, c) to ternary subtract_multiply";
      analysis.update_node(node, [&]() {
        ynn::define_ternary(subgraph, node, a.id, b.id, c.id, x.id,
                            ynn::ternary_op::subtract_multiply, kernel);
      });
      return true;
    }
  }
  return false;
}

// Rewrite exp(subtract(a, b)) to exp_subtract(a, b)
bool rewrite_exp_subtract(ynn_subgraph& subgraph, ynn_node& node,
                          subgraph_analysis& analysis) {
  const ynn_node::unary_elementwise* unary =
      std::get_if<ynn_node::unary_elementwise>(&node.op);
  if (!unary || unary->op != ynn_unary_exp ||
      unary->params.exp.input_multiplier != 1.0f ||
      unary->params.exp.output_multiplier != 1.0f) {
    return false;
  }

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer || !is_binary_node(*producer, ynn_binary_subtract)) {
    return false;
  }

  if (analysis.consumers[producer->outputs[0]].size() != 1 ||
      subgraph.value(producer->outputs[0]).is_external_output()) {
    return false;
  }

  const ynn_value& a = subgraph.value(producer->inputs[0]);
  const ynn_value& b = subgraph.value(producer->inputs[1]);
  const ynn_value& output = subgraph.value(node.outputs[0]);

  const ynn::binary_kernel_fn kernel =
      ynn::get_binary_kernel(ynn_binary_exp_subtract, a.type, b.type,
                             output.type, binary_flags(subgraph));
  if (kernel != nullptr) {
    YNN_LOG_DEBUG() << "Rewriting exp(subtract(a, b)) to exp_subtract(a, b)";
    analysis.update_node(node, [&]() {
      ynn::define_binary(subgraph, node, a.id, b.id, output.id,
                         ynn_binary_exp_subtract, kernel);
    });
    analysis.invalidate_node(*producer);
    return true;
  }
  return false;
}

bool can_implicitly_broadcast(const ynn_node& node, uint32_t input_id) {
  if (std::get_if<ynn_node::binary_elementwise>(&node.op)) {
    return true;
  } else if (std::get_if<ynn_node::ternary_elementwise>(&node.op)) {
    // TODO: b/491453504 - Not all ternary ops can implicitly broadcast all
    // operands.
    return true;
  } else if (std::get_if<ynn_node::static_broadcast>(&node.op)) {
    return true;
  }
  return false;
}

// Returns true if a broadcast of `input_id` in `axes` is a no-op for `node`.
bool is_broadcast_noop(const ynn_subgraph& subgraph, const ynn_node& node,
                       uint32_t input_id, axes_set axes,
                       mutable_span<int32_t> perm = {}) {
  std::iota(perm.begin(), perm.end(), 0);
  if (std::holds_alternative<ynn_node::unary_elementwise>(node.op) ||
      std::holds_alternative<ynn_node::binary_elementwise>(node.op) ||
      std::holds_alternative<ynn_node::ternary_elementwise>(node.op) ||
      std::holds_alternative<ynn_node::dequantize_dot>(node.op)) {
    // A broadcast is a no-op if the other inputs in the broadcasted dimension
    // are broadcasts.
    for (size_t d = 0; d < axes.size(); ++d) {
      if (!axes[d]) continue;
      for (uint32_t i : node.inputs) {
        if (i == input_id) continue;
        const ynn_value& input = subgraph.value(i);
        if (!slinky::is_one(input.extent(d))) {
          return false;
        }
      }
    }
    return true;
  } else if (const auto* g = std::get_if<ynn_node::gather>(&node.op)) {
    const ynn_value& table = subgraph.value(node.inputs[0]);
    if (table.rank() == 1 && g->axes.size() == 1 && g->axes[0] == 0 &&
        input_id == node.inputs[1] && input_id != node.inputs[0]) {
      return true;
    }
  } else if (const auto* t =
                 std::get_if<ynn_node::static_transpose>(&node.op)) {
    assert(input_id == node.inputs[0]);
    if (type_element_count(subgraph.value(input_id).type) != 1 &&
        !t->permutation.empty() && t->permutation[0] > 0 &&
        axes[t->permutation[0]]) {
      return false;
    }
    std::copy_n(t->permutation.begin(),
                std::min(perm.size(), t->permutation.size()), perm.begin());
    return true;
  }
  // We can handle more ops here, especially if we allow changing which
  // dimensions are broadcasted.
  return false;
}

// Returns the dimensions in which the output of a static_broadcast `node`
// differs from its input.
ynn::axes_set get_static_broadcast_axes(const ynn_subgraph& subgraph,
                                        const ynn_node& node) {
  const ynn_value& input = subgraph.value(node.inputs[0]);
  const ynn_value& output = subgraph.value(node.outputs[0]);
  ynn::axes_set axes;
  for (size_t d = 0; d < output.extents.size(); ++d) {
    if (d < input.rank() &&
        slinky::prove_true(input.extent(d) == output.extent(d))) {
      continue;
    }
    axes[d] = true;
  }
  return axes;
}

// Get the axes that `node` broadcasts, if any.
ynn::axes_set get_broadcast_axes(const ynn_subgraph& subgraph,
                                 const ynn_node& node) {
  if (std::holds_alternative<ynn_node::static_broadcast>(node.op)) {
    return get_static_broadcast_axes(subgraph, node);
  }
  // We don't handle broadcast here because it doesn't actually broadcast the
  // data, so it's harmless.
  return ynn::axes_set{};
}

// Rewrite f(broadcast(x)) -> broadcast(f(x)) when possible.
bool move_broadcast_to_output(ynn_subgraph& subgraph, ynn_node& broadcast,
                              subgraph_analysis& analysis) {
  const ynn::axes_set axes = get_broadcast_axes(subgraph, broadcast);
  if (!axes.any()) return false;

  uint32_t broadcast_id = broadcast.outputs[0];

  // Do not retype/reshape a value that is visible to the caller.
  if (subgraph.value(broadcast_id).is_external_output()) return false;

  std::vector<ynn_node> new_broadcasts;
  for (ynn_node* consumer : analysis.consumers[broadcast_id]) {
    if (consumer->outputs.size() != 1) continue;
    if (std::find(consumer->inputs.begin(), consumer->inputs.end(),
                  broadcast_id) == consumer->inputs.end()) {
      continue;
    }

    uint32_t consumer_output_id = consumer->outputs[0];
    const ynn_value& consumer_output = subgraph.value(consumer_output_id);
    std::vector<int32_t> perm(consumer_output.rank());
    if (!is_broadcast_noop(subgraph, *consumer, broadcast_id, axes, perm)) {
      continue;
    }

    uint32_t input_id = broadcast.inputs[0];
    ynn_type new_type = consumer_output.type;
    std::vector<slinky::expr> new_extents;
    if (std::holds_alternative<ynn_node::static_transpose>(consumer->op)) {
      new_extents =
          permute(perm, subgraph.value(input_id).extents, slinky::expr{});
    } else {
      new_extents = consumer_output.extents;
      const std::vector<slinky::expr>& input_extents =
          subgraph.value(input_id).extents;
      for (size_t d = 0; d < new_extents.size(); ++d) {
        if (axes[d]) {
          new_extents[d] =
              d < input_extents.size() ? input_extents[d] : slinky::expr{};
        }
      }
    }
    std::vector<slinky::expr> output_extents = consumer_output.extents;

    // Create a new internal value for the unbroadcasted consumer output.
    // new_internal_value() may reallocate subgraph.values, so do not hold
    // references into subgraph.values across this call.
    ynn_value& new_value = subgraph.new_internal_value();
    new_value.type = new_type;
    new_value.extents = std::move(new_extents);
    uint32_t new_value_id = new_value.id;

    for (uint32_t& id : consumer->inputs) {
      if (id == broadcast_id) {
        id = input_id;
      }
    }
    consumer->outputs[0] = new_value_id;

    ynn_node new_broadcast;
    define_static_broadcast(subgraph, new_broadcast, std::move(output_extents),
                            new_value_id, &consumer_output_id);
    new_broadcasts.push_back(std::move(new_broadcast));
  }

  if (new_broadcasts.empty()) return false;

  for (ynn_node& new_broadcast : new_broadcasts) {
    subgraph.add_node(std::move(new_broadcast));
  }
  subgraph.topological_sort();
  analysis.invalidate();
  return true;
}

bool is_expand_dims_noop(const ynn_value& input,
                         const ynn::axes_set& new_axes) {
  size_t output_rank = input.rank() + new_axes.count();
  for (int d = static_cast<int>(new_axes.size()) - 1; d >= 0; --d) {
    if (!new_axes[d]) continue;
    if (d + 1 > output_rank) {
    } else if (d + 1 == output_rank) {
      --output_rank;
    } else {
      return false;
    }
  }
  return true;
}

bool remove_broadcast_expand_dims(ynn_subgraph& subgraph, ynn_node& node,
                                  subgraph_analysis& analysis) {
  auto* transpose = std::get_if<ynn_node::static_transpose>(&node.op);
  if (!transpose) return false;

  const ynn_value& input = subgraph.value(node.inputs[0]);
  auto expand_dims_axes = get_static_expand_dims_axes(*transpose, input.rank());
  if (!expand_dims_axes) return false;

  ynn_value& output = subgraph.value(node.outputs[0]);
  if (output.is_external_output()) return false;

  if (!is_expand_dims_noop(input, *expand_dims_axes)) return false;

  std::vector<ynn_node*>& consumers = analysis.consumers[node.outputs[0]];
  if (!std::all_of(consumers.begin(), consumers.end(), [&](const ynn_node* i) {
        return can_implicitly_broadcast(*i, output.id);
      })) {
    // One of the consumers can't handle implicit broadcasts.
    return false;
  }

  // This broadcast is a no-op, replace consumers with our input, and remove
  // the op.
  YNN_LOG_DEBUG() << "Removing expand_dims";
  analysis.replace_all_uses(node.outputs[0], node.inputs[0]);
  analysis.invalidate_node(node);
  return true;
}

// If the producer of an elementwise op is a static_broadcast, and the dimension
// being broadcast is known to be a broadcast, we don't need the broadcast.
bool remove_static_broadcast_from_elementwise(ynn_subgraph& subgraph,
                                              ynn_node& node,
                                              subgraph_analysis& analysis) {
  if (!std::holds_alternative<ynn_node::binary_elementwise>(node.op) &&
      !std::holds_alternative<ynn_node::ternary_elementwise>(node.op)) {
    // This is not an op that we can assume implicitly broadcasts statically
    // extent 1 dimensions.
    return false;
  }

  bool change = false;

  for (uint32_t& input_id : node.inputs) {
    ynn_node* producer = analysis.producer_of(input_id);
    if (!producer) continue;

    if (!std::holds_alternative<ynn_node::static_broadcast>(producer->op)) {
      continue;
    }

    if (!can_implicitly_broadcast(node, input_id)) continue;

    const ynn_value& broadcasted = subgraph.value(producer->inputs[0]);
    const ynn_value& broadcast = subgraph.value(producer->outputs[0]);
    const ynn::axes_set axes = get_static_broadcast_axes(subgraph, *producer);
    auto broadcast_needed = [&](size_t d) {
      if (!axes[d]) {
        // This dimension is not broadcasted, we can drop this dimension.
        return false;
      }

      if (d < broadcasted.rank() && broadcasted.extents[d].defined()) {
        // This dimension has an explicit extent, we can't implicitly broadcast
        // it.
        return true;
      }

      // We weed the broadcast if this dimension is not implicitly broadcasted
      // by any other input.
      auto implicitly_broadcasts = [&](uint32_t id) {
        if (id == input_id) return false;

        const ynn_value& input = subgraph.value(id);
        return d < input.extents.size() &&
               slinky::prove_true(input.extent(d) == broadcast.extent(d));
      };
      return !std::any_of(node.inputs.begin(), node.inputs.end(),
                          implicitly_broadcasts);
    };
    if (!any_n(broadcast.rank(), broadcast_needed)) {
      YNN_LOG_DEBUG() << "Removing static_broadcast from elementwise input.";
      analysis.replace_input_id(node, input_id, producer->inputs[0]);
      change = true;
    }
  }

  return change;
}

// Rewrite transpose_a(stencil_copy(x)) to stencil_copy(transpose_a(x)).
bool rewrite_transpose_stencil_copy(ynn_subgraph& subgraph, ynn_node& node,
                                    subgraph_analysis& analysis) {
  const ynn_node::transpose_a* transpose_a =
      std::get_if<ynn_node::transpose_a>(&node.op);
  if (transpose_a == nullptr) {
    return false;
  }
  const int tile_m = transpose_a->tile_m;
  const int tile_k = transpose_a->tile_k;
  const int m_dim = transpose_a->m_dim;

  auto producer_it = analysis.producers.find(node.inputs[0]);
  if (producer_it == analysis.producers.end()) {
    return false;
  }

  ynn_node* stencil_node = producer_it->second;
  const ynn_node::stencil_copy* stencil_copy_ptr =
      std::get_if<ynn_node::stencil_copy>(&stencil_node->op);
  if (stencil_copy_ptr == nullptr) {
    return false;
  }
  ynn_node::stencil_copy stencil_copy = *stencil_copy_ptr;

  const uint32_t y_id = stencil_node->outputs[0];
  if (analysis.consumers[y_id].size() != 1 ||
      subgraph.value(y_id).is_external_output()) {
    return false;
  }

  if (stencil_node->inputs.size() > 1 &&
      stencil_node->inputs[1] != YNN_INVALID_VALUE_ID) {
    // Stencil node has both a buffer and a padding input. If padding is SAME,
    // we cannot rewrite this.
    YNN_LOG_DEBUG() << "Stencil node has both a buffer and a padding input.";
    return false;
  }

  // `stencil_copy` inserts a dimension at each `new_axis` position, so
  // `stencil_copy` caused `m_dim` to increase by 1 for each new dimension
  // before `m_dim`. We restore `m_dim` to its original value.
  int new_m_dim = m_dim;
  for (const ynn_node::stencil_copy::stencil& stencil : stencil_copy.stencils) {
    // We do not support stencils with stride > 1 yet.
    if (stencil.stride != 1) {
      YNN_LOG_DEBUG() << "Stencil node has stride > 1.";
      return false;
    }

    if (stencil.new_axis < m_dim) {
      new_m_dim--;
    } else if (stencil.new_axis == m_dim) {
      // The transposed dimension is one of the new dimensions.
      YNN_LOG_DEBUG() << "Transposed dimension is a new dimension.";

      // We could handle this in some cases, if the extent and dilation of
      // all dimensions is divided evenly by tile_k.
      return false;
    }
  }

  for (const ynn_node::stencil_copy::stencil& stencil : stencil_copy.stencils) {
    if (stencil.axis == new_m_dim) {
      if (stencil.dilation % tile_m != 0) {
        YNN_LOG_DEBUG() << "Stencil dilation on transposed m dimension is not "
                           "divisible by tile_m.";
        return false;
      }
    }
  }

  YNN_LOG_DEBUG() << "Rewriting transpose_a(stencil_copy(x)) to "
                     "stencil_copy(transpose_a(x))";

  // transpose_a inserts new dimensions at 0 and 1, update our stencil
  // dimensions to account for this.
  for (ynn_node::stencil_copy::stencil& stencil : stencil_copy.stencils) {
    if (stencil.axis == new_m_dim) {
      stencil.dilation /= tile_m;
    }
    stencil.axis += 2;
    stencil.new_axis += 2;
  }

  uint32_t stencil_input_id = stencil_node->inputs[0];
  uint32_t stencil_padding_id = stencil_node->inputs.size() > 1
                                    ? stencil_node->inputs[1]
                                    : YNN_INVALID_VALUE_ID;
  uint32_t stencil_output_id = stencil_node->outputs[0];

  // Replace stencil_copy(x) with transpose_a'(x), reusing the stencil_node's x
  // input and y output.
  analysis.update_node(*stencil_node, [&]() {
    ynn::define_transpose_a(subgraph, *stencil_node, tile_m, tile_k, new_m_dim,
                            stencil_input_id, stencil_output_id);
  });

  uint32_t output_id = node.outputs[0];
  // Replace transpose_a(x) with stencil_copy'(transpose_a'(x)), reusing
  // transpose_a's output.
  analysis.update_node(node, [&]() {
    ynn::define_stencil_copy(subgraph, node, std::move(stencil_copy),
                             stencil_output_id, stencil_padding_id, &output_id,
                             /*flags=*/0);
  });

  return true;
}

bool is_static_zero(const ynn_value& value) {
  if (!value.is_static()) {
    return false;
  }
  const char* bytes = static_cast<const char*>(value.data->base);
  size_t size = value.data->size_bytes();
  return std::all_of(bytes, bytes + size, [](char c) { return c == 0; });
}

bool is_copy_node(const ynn_node& node, const ynn_subgraph& subgraph) {
  if (std::holds_alternative<ynn_node::static_pad>(node.op) ||
      std::holds_alternative<ynn_node::stencil_copy>(node.op)) {
    uint32_t padding_id =
        node.inputs.size() > 1 ? node.inputs[1] : YNN_INVALID_VALUE_ID;
    return padding_id == YNN_INVALID_VALUE_ID ||
           is_static_zero(subgraph.value(padding_id));
  }
  return false;
}

// Walks up the producer chain from `start_id`, skipping copy nodes
// whose outputs have a single non-external consumer. Returns a pointer to the
// first non-copy producer node, or nullptr if the chain cannot be
// followed.
ynn_node* find_non_copy_producer(const ynn_subgraph& subgraph,
                                 subgraph_analysis& analysis,
                                 uint32_t start_id) {
  uint32_t search_id = start_id;
  while (true) {
    ynn_node* producer = analysis.producer_of(search_id);
    if (!producer || !is_copy_node(*producer, subgraph)) {
      return producer;
    }

    // Check that the intermediate output has exactly one consumer
    // and is not an external output, so it's safe to modify the chain.
    uint32_t output_id = producer->outputs[0];
    if (analysis.consumers[output_id].size() != 1 ||
        subgraph.value(output_id).is_external_output()) {
      return nullptr;
    }
    search_id = producer->inputs[0];
  }
  return nullptr;
}

// Rewrite static_expand_dims(reduce(x)) to reduce(x, keep_dims=true)
bool rewrite_expand_dims_reduce(ynn_subgraph& subgraph, ynn_node& node,
                                subgraph_analysis& analysis) {
  auto* transpose = std::get_if<ynn_node::static_transpose>(&node.op);
  if (!transpose) return false;

  const ynn_value& input = subgraph.value(node.inputs[0]);
  auto expand_dims_axes = get_static_expand_dims_axes(*transpose, input.rank());
  if (!expand_dims_axes) return false;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;

  ynn_node::reduce* reduce = std::get_if<ynn_node::reduce>(&producer->op);
  if (!reduce || reduce->keep_dims) return false;

  if (*expand_dims_axes != reduce->k_dims) return false;

  // Check that the intermediate output has exactly one consumer
  // and is not an external output.
  uint32_t intermediate_id = producer->outputs[0];
  if (analysis.consumers[intermediate_id].size() != 1 ||
      subgraph.value(intermediate_id).is_external_output()) {
    return false;
  }

  YNN_LOG_DEBUG() << "Fusing expand_dims and " << to_string(reduce->op)
                  << " to " << to_string(reduce->op) << "(keep_dims=true)";

  if (producer->inputs[1] != YNN_INVALID_VALUE_ID) {
    const ynn_value& init = subgraph.value(producer->inputs[1]);
    if (!is_expand_dims_noop(init, *expand_dims_axes)) {
      // We need to move the expand_dims to the initializer input.
      std::get<ynn_node::reduce>(producer->op).keep_dims = true;
      producer->outputs[0] = node.outputs[0];
      uint32_t expanded_id = node.inputs[0];
      ynn::define_static_expand_dims(subgraph, node, producer->inputs[1],
                                     &expanded_id, *expand_dims_axes);
      producer->inputs[1] = expanded_id;
      subgraph.topological_sort();
      analysis.invalidate();
      return true;
    }
  }
  uint32_t final_output_id = node.outputs[0];
  analysis.invalidate_node(node);
  analysis.update_node(*producer, [&]() {
    std::get<ynn_node::reduce>(producer->op).keep_dims = true;
    producer->outputs[0] = final_output_id;
  });
  return true;
}

// Rewrites ynn_reduce_sum(x*x) to ynn_reduce_sum_squared(x).
// Also handles the windowed case where copy shape ops (stencil_copy,
// static_pad) appear between the multiply and the reduce:
//   reduce_sum(stencil_copy(static_pad(x*x))) ->
//     reduce_sum_squared(stencil_copy(static_pad(x)))
// Specifically:
//   ynn_reduce_sum(fp32 * fp32) -> ynn_reduce_sum_squared(fp32)
//   ynn_reduce_sum(int32 * int32) -> ynn_reduce_sum_squared(int32)
bool rewrite_reduce_sum_of_squared(ynn_subgraph& subgraph, ynn_node& node,
                                   subgraph_analysis& analysis) {
  ynn_node::reduce* reduce_op = std::get_if<ynn_node::reduce>(&node.op);
  if (reduce_op == nullptr || reduce_op->op != ynn_reduce_sum) {
    return false;
  }

  ynn_node* mul_node =
      find_non_copy_producer(subgraph, analysis, node.inputs[0]);
  if (mul_node == nullptr || !is_square_node(*mul_node)) {
    return false;
  }

  uint32_t x_id = mul_node->inputs[0];
  const ynn_value* x = &subgraph.value(x_id);

  switch (x->type) {
#ifdef YNN_ENABLE_FP64
    case ynn_type_fp64:
#endif
    case ynn_type_fp32:
    case ynn_type_int32:
      break;
    default:
      return false;
  }

  uint32_t mul_output_id = mul_node->outputs[0];
  if (mul_output_id != node.inputs[0]) {
    // If there are intervening copy nodes, we need to rewrite the copy op to
    // consume the multiply's input. We can only do this if the reduce is the
    // only consumer of the copy, and the copy is the only consumer of the
    // multiply. `find_non_copy_producer` checks that there are no other
    // consumers of any output in this sequence of ops.
    if (analysis.consumers[mul_output_id].size() != 1 ||
        subgraph.value(mul_output_id).is_external_output()) {
      return false;
    }

    ynn_node* copy = analysis.consumers[mul_output_id].front();
    assert(copy);
    assert(analysis.consumers[copy->outputs[0]].size() == 1 &&
           !subgraph.value(copy->outputs[0]).is_external_output());
    analysis.replace_input(*copy, 0, mul_node->inputs[0]);
  } else {
    // The reduce is consuming the multiply, just consume x instead.
    analysis.replace_input(node, 0, x_id);
  }

  YNN_LOG_DEBUG() << "Rewriting reduce_sum(x*x) to reduce_sum_squared(x)";
  reduce_op->op = ynn_reduce_sum_squared;
  return true;
}

// Rewrites reduce_sum(multiply(a, b)) to multiply_reduce(a, b) when the
// innermost dimension is not reduced and a matching multiply_add ternary
// kernel is available.
bool rewrite_reduce_multiply(ynn_subgraph& subgraph, ynn_node& node,
                             subgraph_analysis& analysis) {
  const ynn_node::reduce* reduce_op = std::get_if<ynn_node::reduce>(&node.op);
  if (reduce_op == nullptr || reduce_op->op != ynn_reduce_sum ||
      reduce_op->k_dims.none() || reduce_op->k_dims[0]) {
    return false;
  }

  const ynn_value& output = subgraph.value(node.outputs[0]);
  if (!type_is_integral(output.type) &&
      (subgraph.flags & YNN_FLAG_FAST_MATH) == 0) {
    return false;
  }
  if (reduce_op->keep_dims) {
    for (size_t i = 0; i < output.extents.size(); ++i) {
      if (reduce_op->k_dims[i] && output.extents[i].defined()) {
        // Partial reduction: output extent along a k_dim is non-trivial.
        return false;
      }
    }
  }

  ynn_node* mul_node = analysis.producer_of(node.inputs[0]);
  if (mul_node == nullptr || !is_binary_node(*mul_node, ynn_binary_multiply)) {
    return false;
  }

  const ynn_value& mul_out = subgraph.value(mul_node->outputs[0]);
  if (analysis.consumers[mul_out.id].size() != 1 ||
      mul_out.is_external_output()) {
    return false;
  }

  // Skip trivial extent-1 reductions: multiply_reduce zero-initializes and
  // read-modify-writes the output, whereas a plain multiply writes once.
  bool trivial_reduction = true;
  for (size_t i = 0; i < mul_out.extents.size(); ++i) {
    if (reduce_op->k_dims[i] && mul_out.extents[i].defined()) {
      auto ext = slinky::as_constant(mul_out.extents[i]);
      if (!ext || *ext > 1) {
        trivial_reduction = false;
        break;
      }
    }
  }
  if (trivial_reduction) {
    return false;
  }

  uint32_t a_id = mul_node->inputs[0];
  uint32_t b_id = mul_node->inputs[1];
  const ynn_value& a = subgraph.value(a_id);
  const ynn_value& b = subgraph.value(b_id);

  const uint32_t required_flags = ternary_flags(subgraph);
  ternary_kernel_fn kernel =
      get_ternary_kernel(ternary_op::multiply_add, a.type, b.type, output.type,
                         output.type, required_flags);
  if (!kernel) {
    kernel = get_ternary_kernel(ternary_op::multiply_add, b.type, a.type,
                                output.type, output.type, required_flags);
    if (!kernel) {
      return false;
    }
    std::swap(a_id, b_id);
  }

  const ynn::axes_set k_dims = reduce_op->k_dims;
  const bool keep_dims = reduce_op->keep_dims;
  uint32_t init_c_id = node.inputs[1];
  uint32_t output_id = node.outputs[0];

  YNN_LOG_DEBUG() << "Rewriting reduce_sum(multiply(a, b)) to "
                     "multiply_reduce(a, b)";
  analysis.update_node(node, [&]() {
    define_multiply_reduce(subgraph, node, k_dims, a_id, b_id, init_c_id,
                           &output_id, keep_dims, kernel);
  });
  return true;
}

// Rewrites ynn_reduce_sum of convert to ynn_reduce_sum of convert's input.
// Specifically:
//   ynn_reduce_sum(f32(x_fp16)) -> ynn_reduce_sum(x_fp16)
//   ynn_reduce_sum(f32(x_bf16)) -> ynn_reduce_sum(x_bf16)
//   ynn_reduce_sum(int32(x_int8)) -> ynn_reduce_sum(x_int8)
bool rewrite_reduce_convert(ynn_subgraph& subgraph, ynn_node& node,
                            subgraph_analysis& analysis) {
  const ynn_node::reduce* reduce_op = std::get_if<ynn_node::reduce>(&node.op);
  if (!reduce_op) return false;

  ynn_node* convert = analysis.producer_of(node.inputs[0]);
  if (!convert || !is_elidable_convert(subgraph, *convert)) {
    return false;
  }

  const ynn_value& x = subgraph.value(convert->inputs[0]);

  const ynn_value& output = subgraph.value(node.outputs[0]);
  reduce_kernel kernel = get_reduce_kernel(reduce_op->op, x.type, output.type);
  if (!kernel.k1 || !kernel.kn) {
    // We don't have a kernel for this converted reduction.
    return false;
  }

  YNN_LOG_DEBUG() << "Rewriting reduce(" << to_string(reduce_op->op)
                  << ", convert(x)) to reduce(" << to_string(reduce_op->op)
                  << ", x)";
  analysis.replace_input(node, 0, x.id);
  return true;
}

bool fuse_converts(ynn_subgraph& subgraph, ynn_node& node,
                   subgraph_analysis& analysis) {
  const ynn_node::unary_elementwise* unary =
      std::get_if<ynn_node::unary_elementwise>(&node.op);
  if (unary == nullptr || unary->op != ynn_unary_convert) {
    return false;
  }

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (producer == nullptr || !is_unary_node(*producer, ynn_unary_convert)) {
    return false;
  }

  const ynn_value& input = subgraph.value(producer->inputs[0]);
  const ynn_value& output = subgraph.value(node.outputs[0]);
  if (input.type != output.type) {
    return false;
  }

  assert(producer->outputs[0] == node.inputs[0]);
  const ynn_value& intermediate = subgraph.value(node.inputs[0]);
  if (!is_convert_lossless(input.type, intermediate.type) &&
      ((subgraph.flags & YNN_FLAG_NO_EXCESS_PRECISION) != 0 ||
       (intermediate.flags & YNN_VALUE_FLAG_NO_EXCESS_PRECISION) != 0)) {
    if (intermediate.type == ynn_type_bf16) {
      unary_kernel_fn kernel = ynn::get_unary_kernel(ynn_unary_round_to_bf16,
                                                     input.type, output.type);
      if (kernel) {
        YNN_LOG_DEBUG() << "Rewriting convert(" << to_string(input.type)
                        << ", convert(bf16, x)) to round_to_bf16(x)";
        analysis.update_node(node, [&]() {
          define_unary(subgraph, node, producer->inputs[0], node.outputs[0],
                       ynn_unary_round_to_bf16, kernel);
        });
        return true;
      }
    }

    // This conversion loses information, and the converts might have been
    // inserted because we don't have a kernel for this type.
    YNN_LOG_DEBUG()
        << "Not fusing no-op converts because YNN_FLAG_NO_EXCESS_PRECISION or "
           "YNN_VALUE_FLAG_NO_EXCESS_PRECISION is set.";
    return false;
  }

  YNN_LOG_DEBUG() << "Rewriting convert(" << to_string(input.type)
                  << ", convert(" << to_string(intermediate.type)
                  << ", x)) to x";

  if (replace_uses(analysis, subgraph, node, output.id, input.id)) {
    analysis.invalidate_node(node);
  }
  return true;
}

bool fuse_quantize(ynn_subgraph& subgraph, ynn_node& node,
                   subgraph_analysis& analysis) {
  if (!is_ternary_node(node, ternary_op::dequantize)) {
    return false;
  }

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (producer == nullptr ||
      (!is_ternary_node(*producer, ternary_op::quantize_int8) &&
       !is_ternary_node(*producer, ternary_op::quantize_uint8))) {
    return false;
  }

  if (node.inputs[1] != producer->inputs[2] ||
      node.inputs[2] != producer->inputs[1]) {
    return false;
  }

  const ynn_value& input = subgraph.value(producer->inputs[0]);
  const ynn_value& output = subgraph.value(node.outputs[0]);
  if (input.type != output.type) {
    return false;
  }

  assert(producer->outputs[0] == node.inputs[0]);
  if ((subgraph.flags & YNN_FLAG_CONSISTENT_ARITHMETIC) != 0 ||
      (subgraph.flags & YNN_FLAG_NO_EXCESS_PRECISION) != 0) {
    // This conversion loses information, and the converts might have been
    // inserted because we don't have a kernel for this type, which could vary
    // depending on the machine we're running on.
    // TODO(dsharlet): We could add a `round_to` operator for this case to fuse
    // two operators into one.
    YNN_LOG_DEBUG() << "Not fusing quantization because "
                       "YNN_FLAG_CONSISTENT_ARITHMETIC or "
                       "YNN_FLAG_NO_EXCESS_PRECISION is set.";
    return false;
  }

  YNN_LOG_DEBUG() << "Rewriting dequantize(quantize(x)) to x";

  if (replace_uses(analysis, subgraph, node, output.id, input.id)) {
    analysis.invalidate_node(node);
  }
  return true;
}

// Rewrite multiply(dot(..., subtract_multiply(0, a, b)), c, d) or
// multiply(subtract_multiply(x, a, b), c, d) to
// dequantize_dot(dot(..., YNN_INVALID_VALUE_ID), a, b, c, d, 0) or
// dequantize_dot(x, a, b, c, d, 0).
bool rewrite_dequantize_dot(ynn_subgraph& subgraph, ynn_node& node,
                            subgraph_analysis& analysis) {
  if (!is_ternary_node(node, ternary_op::multiply)) {
    return false;
  }

  ynn_node* dot_node = nullptr;
  uint32_t dot_id = YNN_INVALID_VALUE_ID;
  uint32_t a_offset_id = YNN_INVALID_VALUE_ID;
  uint32_t b_offset_id = YNN_INVALID_VALUE_ID;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;

  if (const auto* dot_op = std::get_if<ynn_node::dot>(&producer->op)) {
    (void)dot_op;
    if (producer->inputs.size() < 3) return false;
    dot_node = producer;

    uint32_t input_c_id = dot_node->inputs[2];
    ynn_node* input_c_producer = analysis.producer_of(input_c_id);
    if (!input_c_producer ||
        !is_ternary_node(*input_c_producer, ternary_op::subtract_multiply)) {
      return false;
    }

    if (analysis.consumers[dot_node->outputs[0]].size() != 1 ||
        subgraph.value(dot_node->outputs[0]).is_external_output()) {
      return false;
    }
    if (analysis.consumers[input_c_id].size() != 1 ||
        subgraph.value(input_c_id).is_external_output()) {
      return false;
    }

    // Check if subtract_multiply(0, a, b)
    const ynn_value& sm_a = subgraph.value(input_c_producer->inputs[0]);
    if (!sm_a.is_static_scalar() || sm_a.as_scalar() != 0.0f) {
      return false;
    }

    dot_id = dot_node->outputs[0];
    a_offset_id = input_c_producer->inputs[1];
    b_offset_id = input_c_producer->inputs[2];
  } else if (is_ternary_node(*producer, ternary_op::subtract_multiply)) {
    if (analysis.consumers[producer->outputs[0]].size() != 1 ||
        subgraph.value(producer->outputs[0]).is_external_output()) {
      return false;
    }
    dot_id = producer->inputs[0];
    a_offset_id = producer->inputs[1];
    b_offset_id = producer->inputs[2];
    if (subgraph.value(dot_id).type != ynn_type_int32 ||
        subgraph.value(a_offset_id).type != ynn_type_int32 ||
        subgraph.value(b_offset_id).type != ynn_type_int32) {
      return false;
    }
  } else {
    return false;
  }

  uint32_t a_scale_id = node.inputs[1];
  uint32_t b_scale_id = node.inputs[2];

  // dequantize_dot only supports specific broadcasting of the scale and zero
  // point operands.
  auto is_a_operand = [&](uint32_t id) {
    return slinky::is_constant(subgraph.value(id).extent(0), 1);
  };
  auto is_b_operand = [&](uint32_t id) {
    return slinky::is_constant(subgraph.value(id).extent(1), 1);
  };
  auto order_operands = [&](uint32_t& a_id, uint32_t& b_id) {
    if (!is_a_operand(a_id) || !is_b_operand(b_id)) {
      std::swap(a_id, b_id);
    }
    return is_a_operand(a_id) && is_b_operand(b_id);
  };
  if (!order_operands(a_offset_id, b_offset_id) ||
      !order_operands(a_scale_id, b_scale_id)) {
    return false;
  }

  YNN_LOG_DEBUG() << "Rewriting dot + zero-point + scale to dequantize_dot";

  const ynn_value& output = subgraph.value(node.outputs[0]);
  if (!get_dequantize_dot_kernel(output.type)) {
    return false;
  }
  uint32_t offset_id = subgraph.get_scalar_value_id(ynn_type_fp32, 0.0f);

  if (dot_node) {
    analysis.replace_input(*dot_node, 2, YNN_INVALID_VALUE_ID);
  }
  analysis.update_node(node, [&]() {
    ynn::define_dequantize_dot(subgraph, node, output.type, dot_id,
                               a_offset_id, b_offset_id, a_scale_id, b_scale_id,
                               offset_id, node.outputs[0],
                               dequantize_dot_params{});
  });
  return true;
}

// Rewrite add(dequantize_dot(..., 0), x) to dequantize_dot(..., x)
bool rewrite_dequantize_dot_add(ynn_subgraph& subgraph, ynn_node& node,
                                subgraph_analysis& analysis) {
  if (!is_binary_node(node, ynn_binary_add)) {
    return false;
  }

  for (int i : {0, 1}) {
    uint32_t dequantize_dot_output_id = node.inputs[i];
    ynn_node* dequantize_dot_node =
        analysis.producer_of(dequantize_dot_output_id);
    if (!dequantize_dot_node) continue;
    const ynn_node::dequantize_dot* dequantize_dot_op =
        std::get_if<ynn_node::dequantize_dot>(&dequantize_dot_node->op);
    if (!dequantize_dot_op) continue;

    if (analysis.consumers[dequantize_dot_output_id].size() != 1 ||
        subgraph.value(dequantize_dot_output_id).is_external_output()) {
      continue;
    }

    uint32_t offset_id = dequantize_dot_node->inputs[5];
    const ynn_value& offset = subgraph.value(offset_id);
    if (!offset.is_static_scalar() || offset.as_scalar() != 0.0f) {
      continue;
    }

    uint32_t new_offset_id = node.inputs[1 - i];
    if (subgraph.value(new_offset_id).type != ynn_type_fp32) {
      continue;
    }

    YNN_LOG_DEBUG()
        << "Rewriting add(dequantize_dot(..., 0), x) to dequantize_dot(..., x)";

    const ynn_value& output = subgraph.value(node.outputs[0]);
    bool result = analysis.update_node(node, [&]() {
      return ynn::define_dequantize_dot(
          subgraph, node, output.type, dequantize_dot_node->inputs[0],
          dequantize_dot_node->inputs[1], dequantize_dot_node->inputs[2],
          dequantize_dot_node->inputs[3], dequantize_dot_node->inputs[4],
          new_offset_id, node.outputs[0], dequantize_dot_op->params);
    });

    if (!result) {
      continue;
    }
    analysis.invalidate_node(*dequantize_dot_node);
    return true;
  }
  return false;
}

// Rewrite convert(dequantize_dot(...)) to dequantize_dot(...) with the
// target type if a kernel exists for that type.
bool rewrite_dequantize_dot_convert(ynn_subgraph& subgraph, ynn_node& node,
                                    subgraph_analysis& analysis) {
  if (!is_unary_node(node, ynn_unary_convert)) {
    return false;
  }

  uint32_t dequantize_dot_output_id = node.inputs[0];
  ynn_node* dequantize_dot_node =
      analysis.producer_of(dequantize_dot_output_id);
  if (!dequantize_dot_node) return false;
  const ynn_node::dequantize_dot* dequantize_dot_op =
      std::get_if<ynn_node::dequantize_dot>(&dequantize_dot_node->op);
  if (!dequantize_dot_op) return false;

  if (analysis.consumers[dequantize_dot_output_id].size() != 1 ||
      subgraph.value(dequantize_dot_output_id).is_external_output()) {
    return false;
  }

  const ynn_value& output = subgraph.value(node.outputs[0]);

  // Check if we have a dequantize_dot kernel for the target type.
  dequantize_dot_kernel_fn kernel = get_dequantize_dot_kernel(output.type);
  if (!kernel) return false;

  YNN_LOG_DEBUG()
      << "Rewriting convert(dequantize_dot(...)) to dequantize_dot(...) "
         "with type "
      << to_string(output.type);

  uint32_t final_output_id = node.outputs[0];
  analysis.invalidate_node(node);
  analysis.update_node(*dequantize_dot_node, [&]() {
    dequantize_dot_node->outputs[0] = final_output_id;
  });
  return true;
}

// Rewrite ternary(convert(x), ...) to ternary(x, ...) if a kernel exists for
// the input types.
bool rewrite_ternary_convert(ynn_subgraph& subgraph, ynn_node& node,
                             subgraph_analysis& analysis) {
  const ynn_node::ternary_elementwise* ternary =
      std::get_if<ynn_node::ternary_elementwise>(&node.op);
  if (!ternary) return false;

  ynn_node* producers[3] = {analysis.producer_of(node.inputs[0]),
                            analysis.producer_of(node.inputs[1]),
                            analysis.producer_of(node.inputs[2])};
  bool is_convert[3] = {
      producers[0] && is_elidable_convert(subgraph, *producers[0]),
      producers[1] && is_elidable_convert(subgraph, *producers[1]),
      producers[2] && is_elidable_convert(subgraph, *producers[2])};

  if (!is_convert[0] && !is_convert[1] && !is_convert[2]) {
    return false;
  }

  uint32_t input_ids[3] = {
      is_convert[0] ? producers[0]->inputs[0] : node.inputs[0],
      is_convert[1] ? producers[1]->inputs[0] : node.inputs[1],
      is_convert[2] ? producers[2]->inputs[0] : node.inputs[2]};

  const ynn_value& a = subgraph.value(input_ids[0]);
  const ynn_value& b = subgraph.value(input_ids[1]);
  const ynn_value& c = subgraph.value(input_ids[2]);
  const ynn_value& output = subgraph.value(node.outputs[0]);

  // Try rewriting all converts.
  ynn::ternary_kernel_fn kernel =
      ynn::get_ternary_kernel(ternary->op, a.type, b.type, c.type, output.type,
                              ternary_flags(subgraph));
  if (kernel != nullptr) {
    YNN_LOG_DEBUG() << "Rewriting " << to_string(ternary->op)
                    << "(convert(x), ...) to " << to_string(ternary->op)
                    << "(x, ...)";
    analysis.update_node(node, [&]() {
      ynn::define_ternary(subgraph, node, a.id, b.id, c.id, output.id,
                          ternary->op, kernel);
    });
    return true;
  }

  // Try rewriting individual convert inputs.
  for (int i = 0; i < 3; ++i) {
    if (!is_convert[i]) continue;
    uint32_t test_ids[3] = {node.inputs[0], node.inputs[1], node.inputs[2]};
    test_ids[i] = producers[i]->inputs[0];

    const ynn_value& ta = subgraph.value(test_ids[0]);
    const ynn_value& tb = subgraph.value(test_ids[1]);
    const ynn_value& tc = subgraph.value(test_ids[2]);

    kernel = ynn::get_ternary_kernel(ternary->op, ta.type, tb.type, tc.type,
                                     output.type, ternary_flags(subgraph));
    if (kernel != nullptr) {
      YNN_LOG_DEBUG() << "Rewriting " << to_string(ternary->op)
                      << "(convert(x), ...) to " << to_string(ternary->op)
                      << "(x, ...)";
      analysis.update_node(node, [&]() {
        ynn::define_ternary(subgraph, node, ta.id, tb.id, tc.id, output.id,
                            ternary->op, kernel);
      });
      return true;
    }
  }

  return false;
}

// Rewrite f(x * A + B) to fold the arithmetic into the params.
bool fold_unary_input(ynn_subgraph& subgraph, ynn_node& node,
                      subgraph_analysis& analysis) {
  ynn_node::unary_elementwise* unary =
      std::get_if<ynn_node::unary_elementwise>(&node.op);
  if (unary == nullptr) {
    return false;
  }
  switch (unary->op) {
    case ynn_unary_exp:
    case ynn_unary_expm1:
    case ynn_unary_log:
    case ynn_unary_log1p:
    case ynn_unary_erf:
    case ynn_unary_approx_erf:
    case ynn_unary_rsqrt:
    case ynn_unary_sqrt:
      break;
    default:
      return false;
  }

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) {
    return false;
  }
  if (auto mul = is_scalar_arithmetic(subgraph, analysis, *producer,
                                      /*allow_layout_transform=*/true)) {
    if (mul->b != 0.0f) {
      switch (unary->op) {
        case ynn_unary_rsqrt:
        case ynn_unary_sqrt:
          break;
        default:
          // We can't handle addition here.
          return false;
      }
    }

    uint32_t x_id = mul->x_id;
    ynn_type input_type = subgraph.value(x_id).type;
    ynn_type folded_type = subgraph.value(node.inputs[0]).type;

    unary_kernel_fn convert_kernel = nullptr;
    if (input_type != folded_type) {
      if (analysis.consumers[node.inputs[0]].size() != 1) {
        return false;
      }
      convert_kernel =
          get_unary_kernel(ynn_unary_convert, input_type, folded_type);
      if (!convert_kernel) {
        return false;
      }
    }

    YNN_LOG_DEBUG() << "Folding multiply by " << mul->a << " into "
                    << to_string(unary->op);

    if (unary->op == ynn_unary_exp || unary->op == ynn_unary_expm1) {
      unary->params.exp.input_multiplier *= mul->a;
    } else if (unary->op == ynn_unary_approx_erf) {
      unary->params.approx_erf.input_multiplier *= mul->a;
    } else if (unary->op == ynn_unary_rsqrt || unary->op == ynn_unary_sqrt) {
      unary->params.sqrt.input_offset +=
          mul->b * unary->params.sqrt.input_multiplier;
      unary->params.sqrt.input_multiplier *= mul->a;
    } else {
      unary->params.erf.input_multiplier *= mul->a;
    }

    // We folded the scalar arithmetic. We need to skip the scalar arithmetic
    // nodes. This may not be the immediate producers of this op.
    uint32_t output_id = mul->producer->outputs[0];
    if (input_type != folded_type) {
      analysis.update_node(*mul->producer, [&]() {
        define_unary(subgraph, *mul->producer, x_id, output_id,
                     ynn_unary_convert, convert_kernel);
      });
    } else {
      ynn_node* consumer = &node;
      if (producer != mul->producer) {
        consumer = analysis.consumers[output_id].front();
      }
      analysis.replace_input(*consumer, 0, x_id);
    }

    return true;
  }
  return false;
}

// Rewrite f(x) * A + B to fold the arithmetic into the params
bool fold_unary_output(ynn_subgraph& subgraph, ynn_node& node,
                       subgraph_analysis& analysis) {
  auto scalar_arithmetic = is_scalar_arithmetic(subgraph, analysis, node);
  if (!scalar_arithmetic || scalar_arithmetic->producer != &node) return false;

  ynn_node* producer = analysis.producer_of(scalar_arithmetic->x_id);
  if (producer == nullptr) return false;

  ynn_node::unary_elementwise* unary =
      std::get_if<ynn_node::unary_elementwise>(&producer->op);
  if (unary == nullptr) return false;

  switch (unary->op) {
    case ynn_unary_exp:
    case ynn_unary_expm1:
    case ynn_unary_log:
    case ynn_unary_log1p:
      if (scalar_arithmetic->b != 0.0f) {
        // exp/log does not support output offset
        return false;
      }
      break;
    case ynn_unary_erf:
    case ynn_unary_approx_erf:
    case ynn_unary_tanh:
    case ynn_unary_approx_tanh:
    case ynn_unary_sin:
    case ynn_unary_cos:
    case ynn_unary_poly3:
      break;
    default:
      return false;
  }

  // Check if the output is only used by this binary node.
  if (analysis.consumers[producer->outputs[0]].size() != 1) return false;

  ynn_type folded_type = subgraph.value(producer->outputs[0]).type;
  ynn_type output_type = subgraph.value(node.outputs[0]).type;

  unary_kernel_fn convert_kernel = nullptr;
  if (folded_type != output_type) {
    convert_kernel =
        get_unary_kernel(ynn_unary_convert, folded_type, output_type);
    if (!convert_kernel) return false;
  }

  YNN_LOG_DEBUG() << "Folding scalar arithmetic onto " << to_string(unary->op);

  unary->params.poly3.c0 *= scalar_arithmetic->a;
  unary->params.poly3.c1 *= scalar_arithmetic->a;
  if (unary->op == ynn_unary_poly3) {
    unary->params.poly3.c2 *= scalar_arithmetic->a;
    unary->params.poly3.c3 *= scalar_arithmetic->a;
  }
  unary->params.poly3.c0 += scalar_arithmetic->b;

  if (folded_type != output_type) {
    analysis.update_node(node, [&]() {
      define_unary(subgraph, node, producer->outputs[0], node.outputs[0],
                   ynn_unary_convert, convert_kernel);
    });
  } else {
    uint32_t final_output_id = node.outputs[0];
    analysis.invalidate_node(node);
    analysis.update_node(*producer,
                         [&]() { producer->outputs[0] = final_output_id; });
  }

  return true;
}

// Rewrite iota(x) * A + B to fold the arithmetic into the params
bool fold_iota_output(ynn_subgraph& subgraph, ynn_node& node,
                      subgraph_analysis& analysis) {
  // iota supports dynamic begin/stride values too, so we could also fold non-
  // constant arithmetic into it, but it's messier to do that...
  auto scalar_arithmetic = is_scalar_arithmetic(subgraph, analysis, node);
  if (!scalar_arithmetic || scalar_arithmetic->producer != &node) return false;

  ynn_node* producer = analysis.producer_of(scalar_arithmetic->x_id);
  if (!producer || !std::holds_alternative<ynn_node::iota>(producer->op)) {
    return false;
  }

  YNN_LOG_DEBUG() << "Folding iota into scalar arithmetic";

  uint32_t output_id = node.outputs[0];
  const ynn_value& output = subgraph.value(output_id);
  if (ynn::type_is_integral(output.type)) {
    if (scalar_arithmetic->a != static_cast<int>(scalar_arithmetic->a) ||
        scalar_arithmetic->b != static_cast<int>(scalar_arithmetic->b)) {
      // We can't fuse arithmetic we can't exactly represent the scalars as
      // integers.
      return false;
    }
  }

  analysis.update_node(node, [&]() {
    node = *producer;
    node.outputs[0] = output_id;
    ynn_node::iota& node_iota = std::get<ynn_node::iota>(node.op);
    node_iota.params.scale *= scalar_arithmetic->a;
    node_iota.params.offset *= scalar_arithmetic->a;
    node_iota.params.offset += scalar_arithmetic->b;
  });
  return true;
}

bool rewrite_binary(ynn_subgraph& subgraph, ynn_node& node,
                    subgraph_analysis& analysis) {
  if (is_binary_node(node, ynn_binary_multiply) &&
      node.inputs[0] == node.inputs[1]) {
    const ynn_value& input = subgraph.value(node.inputs[0]);
    const ynn_value& output = subgraph.value(node.outputs[0]);
    unary_kernel_fn kernel =
        get_unary_kernel(ynn_unary_square, input.type, output.type);
    if (!kernel) return false;

    YNN_LOG_DEBUG() << "Rewriting multiply(x, x) to square(x)";
    analysis.update_node(node, [&]() {
      define_unary(subgraph, node, node.inputs[0], node.outputs[0],
                   ynn_unary_square, kernel);
    });
    return true;
  }
  return false;
}

// Rewrite reshape(reshape(x)) to reshape(x)
bool rewrite_reshape_reshape(ynn_subgraph& subgraph, ynn_node& node,
                             subgraph_analysis& analysis) {
  const auto* reshape2 = std::get_if<ynn_node::reshape>(&node.op);
  if (!reshape2) return false;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;

  const auto* reshape1 = std::get_if<ynn_node::reshape>(&producer->op);
  if (!reshape1) return false;

  const uint32_t input_id = producer->inputs[0];
  uint32_t output_id = node.outputs[0];
  std::vector<ynn_node::reshape::group> groups =
      compose_reshape_groups(reshape1->groups, reshape2->groups);
  std::vector<slinky::expr> output_extents = subgraph.value(output_id).extents;

  YNN_LOG_DEBUG() << "Rewriting reshape(reshape(x)) to reshape(x)";
  // The first reshape might become dead and get removed, so we need to keep
  // its checks.
  node.checks.insert(node.checks.end(), producer->checks.begin(),
                     producer->checks.end());
  analysis.update_node(node, [&]() {
    ynn::define_reshape(subgraph, node, input_id, &output_id,
                        std::move(output_extents), std::move(groups));
  });
  return true;
}

// Rewrite transpose(transpose(x)) to transpose(x)
bool rewrite_transpose_transpose(ynn_subgraph& subgraph, ynn_node& node,
                                 subgraph_analysis& analysis) {
  auto* transpose2 = std::get_if<ynn_node::static_transpose>(&node.op);
  if (!transpose2) return false;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;

  auto* transpose1 = std::get_if<ynn_node::static_transpose>(&producer->op);
  if (!transpose1) return false;

  // Only rewrite if the intermediate value is not an external output
  // and has no other consumers.
  uint32_t intermediate_id = producer->outputs[0];
  if (analysis.consumers[intermediate_id].size() != 1 ||
      subgraph.value(intermediate_id).is_external_output()) {
    return false;
  }

  const ynn_value& input = subgraph.value(producer->inputs[0]);
  const ynn_value& intermediate = subgraph.value(intermediate_id);

  int32_t R_in = input.rank();
  int32_t R_int = intermediate.rank();

  std::vector<int32_t> combined_perm(transpose2->permutation.size());
  for (size_t i = 0; i < combined_perm.size(); ++i) {
    int32_t idx = transpose2->permutation[i];
    if (idx < R_int) {
      combined_perm[i] = transpose1->permutation[idx];
      if (combined_perm[i] >= R_in) {
        combined_perm[i] = R_in;
      }
    } else {
      combined_perm[i] = R_in;
    }
  }

  YNN_LOG_DEBUG() << "Rewriting transpose(transpose(x)) to transpose(x)";

  bool alias = transpose1->alias && transpose2->alias;
  uint32_t output_id = node.outputs[0];
  uint32_t input_id = producer->inputs[0];
  analysis.invalidate_node(*producer);
  analysis.update_node(node, [&]() {
    ynn::define_static_transpose(subgraph, node, std::move(combined_perm),
                                 input_id, &output_id, alias);
  });
  return true;
}

// Rewrite op(reduce_op(x, identity), y) to reduce_op(x, y)
bool rewrite_reduce_binary_identity(ynn_subgraph& subgraph, ynn_node& node,
                                    subgraph_analysis& analysis) {
  const ynn_node::binary_elementwise* binary =
      std::get_if<ynn_node::binary_elementwise>(&node.op);
  if (!binary) return false;

  for (int i : {0, 1}) {
    ynn_node* producer = analysis.producer_of(node.inputs[i]);
    if (!producer) continue;
    const ynn_node::reduce* reduce =
        std::get_if<ynn_node::reduce>(&producer->op);
    if (!reduce) continue;

    // Check if the reduction operator is compatible with the binary operator.
    if (binary->op == ynn_binary_add &&
        (reduce->op == ynn_reduce_sum ||
         reduce->op == ynn_reduce_sum_squared)) {
    } else if (binary->op == ynn_binary_min && reduce->op == ynn_reduce_min) {
    } else if (binary->op == ynn_binary_max && reduce->op == ynn_reduce_max) {
    } else {
      continue;
    }

    if (producer->inputs[1] != YNN_INVALID_VALUE_ID) {
      // The first reduce op has a non-identity initial value.
      continue;
    }

    if (analysis.consumers[producer->outputs[0]].size() != 1 ||
        subgraph.value(producer->outputs[0]).is_external_output()) {
      // The first reduce op is used by some other op.
      continue;
    }

    uint32_t y_id = node.inputs[1 - i];
    uint32_t reduce_output_id = producer->outputs[0];

    const ynn_value& reduce_output = subgraph.value(reduce_output_id);
    const ynn_value& y = subgraph.value(y_id);

    for (size_t d = 0; d < y.rank(); ++d) {
      if (slinky::is_constant(reduce_output.extent(d), 1) &&
          !slinky::is_constant(y.extent(d), 1)) {
        // y causes x to be broadcasted, which the reduce op does not do.
        return false;
      }
    }

    // Rewrite: binary_op(reduce_op(x, identity), y) -> reduce_op(x, y)
    YNN_LOG_DEBUG() << "Rewriting " << to_string(binary->op) << "("
                    << to_string(reduce->op) << "(x, identity), y) to "
                    << to_string(reduce->op) << "(x, y)";

    uint32_t x_id = producer->inputs[0];
    uint32_t output_id = node.outputs[0];

    analysis.remove_node(*producer);
    analysis.update_node(node, [&]() {
      node = std::move(*producer);
      node.inputs = {x_id, y_id};
      node.outputs[0] = output_id;
    });
    producer->invalidate();
    return true;
  }
  return false;
}

bool rewrite_reduce_static_transpose(ynn_subgraph& subgraph, ynn_node& node,
                                     subgraph_analysis& analysis) {
  const ynn_node::reduce* reduce_op = std::get_if<ynn_node::reduce>(&node.op);
  if (!reduce_op) return false;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;

  ynn_node* transpose = producer;
  const ynn_node::static_transpose* transpose_op =
      std::get_if<ynn_node::static_transpose>(&transpose->op);
  if (!transpose_op) return false;

  if (analysis.consumers[transpose->outputs[0]].size() != 1 ||
      subgraph.value(transpose->outputs[0]).is_external_output()) {
    return false;
  }

  // We have reduce(static_transpose(x, P), R). We can rewrite this to
  // static_transpose(reduce(x, R'), P').
  uint32_t x_id = transpose->inputs[0];
  uint32_t init_id = node.inputs[1];
  uint32_t y_id = node.outputs[0];

  if (init_id != YNN_INVALID_VALUE_ID) {
    return false;
  }

  const ynn_value& x = subgraph.value(x_id);

  ynn::axes_set new_axes;
  for (size_t d = 0; d < transpose_op->permutation.size(); ++d) {
    if (reduce_op->k_dims[d]) {
      if (transpose_op->permutation[d] >= x.rank()) {
        // This seems like it should work, but probably is of marginal value to
        // implement.
        YNN_LOG_DEBUG()
            << "Not rewriting reduce(static_transpose(x)) because the "
               "reduced dimension is a new dimension.";
        return false;
      }
      new_axes[transpose_op->permutation[d]] = true;
    }
  }

  std::vector<int32_t> new_perm;
  if (reduce_op->keep_dims) {
    new_perm = transpose_op->permutation;
  } else {
    std::vector<int> num_reduced_before(new_axes.size() + 1, 0);
    for (size_t i = 0; i < new_axes.size(); ++i) {
      num_reduced_before[i + 1] =
          num_reduced_before[i] + (new_axes.test(i) ? 1 : 0);
    }
    for (size_t d = 0; d < transpose_op->permutation.size(); ++d) {
      if (!reduce_op->k_dims[d]) {
        new_perm.push_back(transpose_op->permutation[d] -
                           num_reduced_before[transpose_op->permutation[d]]);
      }
    }
  }

  // Save properties before clearing
  ynn_reduce_operator op = reduce_op->op;
  bool keep_dims = reduce_op->keep_dims;
  bool alias = transpose_op->alias;

  bool is_identity = true;
  for (size_t i = 0; i < new_perm.size(); ++i) {
    if (new_perm[i] != i) {
      is_identity = false;
      break;
    }
  }

  if (is_identity) {
    analysis.invalidate_node(*transpose);
    analysis.update_node(node, [&]() {
      node.checks.clear();
      ynn::define_reduce(subgraph, node, op, new_axes, x_id, init_id, &y_id,
                         keep_dims);
    });
  } else {
    // Clear checks on the old nodes to avoid runtime failure
    // Redefine transpose node as reduce node
    uint32_t r_id = YNN_INVALID_VALUE_ID;
    analysis.update_node(*transpose, [&]() {
      transpose->checks.clear();
      ynn::define_reduce(subgraph, *transpose, op, new_axes, x_id, init_id,
                         &r_id, keep_dims);
    });

    // Redefine the old reduce node as a transpose node
    analysis.update_node(node, [&]() {
      node.checks.clear();
      ynn::define_static_transpose(subgraph, node, std::move(new_perm), r_id,
                                   &y_id, alias);
    });
  }

  return true;
}

// Rewrite static_transpose(static_broadcast(x)) to
// static_broadcast(static_transpose(x))
bool rewrite_transpose_broadcast(ynn_subgraph& subgraph, ynn_node& node,
                                 subgraph_analysis& analysis) {
  ynn_node::static_transpose* transpose =
      std::get_if<ynn_node::static_transpose>(&node.op);
  if (!transpose) return false;

  ynn_node* broadcast_node = analysis.producer_of(node.inputs[0]);
  if (!broadcast_node) return false;

  if (!std::holds_alternative<ynn_node::static_broadcast>(broadcast_node->op)) {
    return false;
  }

  // Only do this rewrite if we won't break other consumers of the broadcast.
  if (analysis.consumers[broadcast_node->outputs[0]].size() != 1 ||
      subgraph.value(broadcast_node->outputs[0]).is_external_output()) {
    return false;
  }

  uint32_t x_id = broadcast_node->inputs[0];
  uint32_t z_id = node.outputs[0];

  std::vector<int32_t> perm = transpose->permutation;
  bool alias = transpose->alias;

  YNN_LOG_DEBUG() << "Rewriting transpose(static_broadcast(x)) to "
                     "static_broadcast(transpose(x))";

  broadcast_node->checks.clear();
  node.checks.clear();

  // Redefine B (broadcast_node) to be T' (new_transpose)
  uint32_t y_prime_id = YNN_INVALID_VALUE_ID;
  analysis.update_node(*broadcast_node, [&]() {
    ynn::define_static_transpose(subgraph, *broadcast_node, std::move(perm),
                                 x_id, &y_prime_id, alias);
  });

  // Redefine T (node) to be B' (new_broadcast), which broadcasts to the shape
  // of z.
  analysis.update_node(node, [&]() {
    ynn::define_static_broadcast(subgraph, node, subgraph.value(z_id).extents,
                                 y_prime_id, &z_id);
  });

  return true;
}

bool is_constant_value(const ynn_subgraph& subgraph, uint32_t value_id,
                       const subgraph_analysis& analysis) {
  if (value_id == YNN_INVALID_VALUE_ID) return false;
  const ynn_value& value = subgraph.value(value_id);
  if (value.is_static()) return true;
  if (value.is_external()) return false;
  const ynn_node* producer = analysis.producer_of(value_id);
  if (!producer) return false;
  for (uint32_t input_id : producer->inputs) {
    if (input_id != YNN_INVALID_VALUE_ID &&
        !is_constant_value(subgraph, input_id, analysis)) {
      return false;
    }
  }
  return true;
}

// Rewrite reduce(gather(w, index, axes), r) to gather(reduce(w, r), index, r').
//
// `gather` here is dimension aligned: output dimension `d` takes its extent
// from the index if `d` is a gathered axis, and from the input otherwise. The
// reduced axes therefore map onto the gather input unchanged, as long as they
// are not themselves gathered and lie within the input's rank.
//
// This is only performed when the gather input is constant, so that the
// reduction constant folds and costs nothing at runtime. Without a constant
// input the rewrite can be a large pessimization: when the gather narrows, the
// reduction is much cheaper after the gather than before it.
bool rewrite_reduce_gather(ynn_subgraph& subgraph, ynn_node& node,
                           subgraph_analysis& analysis) {
  const ynn_node::reduce* reduce_op = std::get_if<ynn_node::reduce>(&node.op);
  if (!reduce_op) return false;

  // A non-trivial reduction initializer is shaped for the gathered output and
  // would not match the pre-gather reduction result.
  if (node.inputs.size() > 1 && node.inputs[1] != YNN_INVALID_VALUE_ID) {
    return false;
  }

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;

  const ynn_node::gather* gather_op =
      std::get_if<ynn_node::gather>(&producer->op);
  if (!gather_op) return false;

  // The gather node is not modified: this rewrite adds a second, much cheaper
  // gather of the constant folded reduction. The number of consumers of the
  // gather therefore doesn't matter, and the gather is removed as dead code if
  // this was its only consumer.
  const uint32_t w_id = producer->inputs[0];
  const uint32_t index_id = producer->inputs[1];
  const ynn_value& w = subgraph.value(w_id);

  if (!is_constant_value(subgraph, w_id, analysis)) return false;

  const size_t output_rank = subgraph.value(producer->outputs[0]).rank();

  // `k_dims` can legitimately be empty: `ynn_define_reduce` drops axes that
  // are out of range of the input rank (reductions of implicit broadcasts).
  // Such a reduce is a copy, and rewriting it replaces the copy with a
  // duplicate of the gather plus a no-op reduce of `w`, which constant folds
  // into a second copy of `w` and doesn't make sense.
  if (reduce_op->k_dims.none()) return false;

  // `ynn_reduce_min_max` appends a dimension holding the min/max pair to the
  // reduction output, so its output rank is one more than the rank the
  // rewritten gather produces. Hoisting it would silently drop that dimension.
  if (reduce_op->op == ynn_reduce_min_max) return false;

  const ynn_value& index = subgraph.value(index_id);

  // Every reduced axis must exist in the gather input and must not be gathered.
  for (size_t d = 0; d < output_rank; ++d) {
    if (!reduce_op->k_dims[d]) continue;
    if (d >= w.rank()) return false;
    if (std::find(gather_op->axes.begin(), gather_op->axes.end(),
                  static_cast<int32_t>(d)) != gather_op->axes.end()) {
      return false;
    }
    // The index must also be a broadcast along the reduced axes. If it varies
    // along a reduced axis, `reduce(gather(w, index))` combines elements of
    // `w` selected by *different* indices, which `gather(reduce(w), index)`
    // cannot express: it reduces `w` along the axis first and then applies a
    // single index.
    if (d < index.rank() && index.extents[d].defined()) return false;
  }

  // Only rewrite rank preserving reductions. `gather` is dimension aligned, so
  // dropping the reduced dimensions from the data would leave the index
  // tensor, whose rank still matches the original output, misaligned against
  // it.
  if (!reduce_op->keep_dims) return false;

  // Save the reduce properties: `reduce_op` points into `node.op`, which is
  // overwritten below.
  const ynn_reduce_operator op = reduce_op->op;
  const ynn::axes_set k_dims = reduce_op->k_dims;

  YNN_LOG_DEBUG()
      << "Rewriting reduce(gather(w, index)) to gather(reduce(w), index)";

  // 1. Reduce the constant input.
  uint32_t w_reduced_id = YNN_INVALID_VALUE_ID;
  ynn_node reduce_node;
  ynn::define_reduce(subgraph, reduce_node, op, k_dims, w_id,
                     YNN_INVALID_VALUE_ID, &w_reduced_id, /*keep_dims=*/true);
  subgraph.add_node(std::move(reduce_node));

  // 2. Redefine the reduce node as a gather of the reduced constant. The
  // original gather node is left untouched for its remaining consumers.
  node.checks.clear();
  uint32_t output_id = node.outputs[0];
  ynn::define_gather(subgraph, node, gather_op->axes, output_rank, w_reduced_id,
                     index_id, output_id);

  subgraph.topological_sort();
  analysis.invalidate();
  return true;
}

// Rewrite pack_b(gather(w, index, axes)) to
// gather(pack_b(w), expand_dims(index), axes + 2)
// where w is a constant tensor and all axes in gather are >= 2 (batch
// dimensions).
//
// The gather node is not modified: this rewrite adds a new `pack_b` of the
// constant `w`, which constant folds, and gathers its result instead. The
// number of consumers of the gather therefore doesn't matter, and the gather
// is removed as dead code if this was its only consumer.
bool rewrite_pack_b_gather(ynn_subgraph& subgraph, ynn_node& node,
                           subgraph_analysis& analysis) {
  if (!std::holds_alternative<ynn_node::pack_b>(node.op)) return false;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;

  const ynn_node::gather* gather_op =
      std::get_if<ynn_node::gather>(&producer->op);
  if (!gather_op) return false;

  // Check if gather axes are all >= 2 (batch dimensions in Slinky).
  if (std::any_of(gather_op->axes.begin(), gather_op->axes.end(),
                  [](int32_t axis) { return axis < 2; })) {
    return false;
  }

  uint32_t w_id = producer->inputs[0];
  uint32_t index_id = producer->inputs[1];
  const ynn_value& w = subgraph.value(w_id);

  // We only rewrite if the weights input is constant (so pack_b can be constant
  // folded).
  if (!is_constant_value(subgraph, w_id, analysis)) return false;

  uint32_t packed_b_id = node.outputs[0];
  const ynn_value& packed_b = subgraph.value(packed_b_id);

  YNN_LOG_DEBUG()
      << "Rewriting pack_b(gather(w, index)) to gather(pack_b(w), index)";

  // 1. Shift gather axes by +2 (since pack_b expands dims 0, 1 into dims 0, 1,
  // 2, 3)
  std::vector<int32_t> new_axes = gather_op->axes;
  for (int32_t& axis : new_axes) {
    axis += 2;
  }

  // 2. Create a new value for packed_w
  ynn_value& packed_w = subgraph.new_internal_value();
  packed_w.type = w.type;
  assert(packed_b.rank() >= 4);
  packed_w.extents = {packed_b.extents[0], packed_b.extents[1],
                      packed_b.extents[2], packed_b.extents[3]};
  for (size_t d = 2; d < w.rank(); ++d) {
    packed_w.extents.push_back(w.extents[d]);
  }
  uint32_t packed_w_id = packed_w.id;

  // 3. Add a new pack_b(w) node. The gather node is left untouched for its
  // remaining consumers.
  ynn_node pack_w_node;
  pack_w_node.inputs = {w_id};
  pack_w_node.outputs = {packed_w_id};
  pack_w_node.op = node.op;
  pack_w_node.create = node.create;
  subgraph.add_node(std::move(pack_w_node));

  // 4. Expand index dimensions by inserting 2 unit dimensions at dims 0, 1 so
  // that index batch dimensions align with packed_w batch dimensions (shifted
  // by +2).
  uint32_t new_index_id = YNN_INVALID_VALUE_ID;
  ynn_node expand_node;
  define_static_expand_dims(subgraph, expand_node, index_id, &new_index_id,
                            /*new_axes=*/0b11);
  subgraph.add_node(std::move(expand_node));

  // 5. Redefine node (the old pack_b node) as gather(packed_w, new_index,
  // new_axes)
  node.checks.clear();
  uint32_t output_id = packed_b_id;
  define_gather(subgraph, node, std::move(new_axes), packed_b.rank(),
                packed_w_id, new_index_id, output_id);

  subgraph.topological_sort();
  analysis.invalidate();
  return true;
}

// Rewrite pack_b(transpose(x)) to pack_b(x), updating the transpose flag.
// If the transpose also permutes other dimensions, leave an aliased transpose
// behind that performs the minimal transpose to keep dimension 0 = 0.
bool rewrite_pack_b_transpose(ynn_subgraph& subgraph, ynn_node& node,
                              subgraph_analysis& analysis) {
  auto* pack_b_op = std::get_if<ynn_node::pack_b>(&node.op);
  if (!pack_b_op) return false;

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer) return false;

  auto* transpose_op = std::get_if<ynn_node::static_transpose>(&producer->op);
  if (!transpose_op) return false;

  const auto& perm = transpose_op->permutation;
  if (perm.size() < 2) return false;

  // In the transposed tensor t (input to pack_b):
  // When pack_b has transpose=false, t[0] is N and t[1] is K.
  // When pack_b has transpose=true,  t[0] is K and t[1] is N.
  const int n_dim_in_t = pack_b_op->transpose ? 1 : 0;
  const int k_dim_in_t = pack_b_op->transpose ? 0 : 1;

  // In x (input to the transpose), find which dimensions hold N and K:
  const int n_dim_in_x = perm[n_dim_in_t];
  const int k_dim_in_x = perm[k_dim_in_t];

  // For pack_b to consume x (or an aliased transpose of x that keeps dim 0 =
  // 0), dimension 0 of x must be either N or K:
  // - If dim 0 is N, the new pack_b has transpose = false.
  // - If dim 0 is K, the new pack_b has transpose = true.
  bool new_transpose;
  int other_packed_dim_in_x;
  if (n_dim_in_x == 0) {
    new_transpose = false;
    other_packed_dim_in_x = k_dim_in_x;
  } else if (k_dim_in_x == 0) {
    new_transpose = true;
    other_packed_dim_in_x = n_dim_in_x;
  } else {
    // Neither N nor K is at dimension 0 of x.
    return false;
  }

  // The minimal transpose keeps dimension 0 = 0, moves the other packed
  // dimension to dimension 1, and preserves the order of batch dimensions.
  std::vector<int32_t> new_perm(perm.size());
  new_perm[0] = 0;
  new_perm[1] = other_packed_dim_in_x;
  std::copy_n(perm.begin() + 2, perm.size() - 2, new_perm.begin() + 2);

  const bool is_identity =
      !any_n(new_perm.size(), [&](int d) { return new_perm[d] != d; });

  // If the transpose is already minimal and the transpose flag does not change,
  // there is nothing to rewrite.
  if (new_transpose == pack_b_op->transpose && new_perm == perm &&
      !is_identity) {
    return false;
  }

  uint32_t x_id = producer->inputs[0];
  uint32_t new_input_id = x_id;
  if (!is_identity) {
    new_input_id = YNN_INVALID_VALUE_ID;
    ynn_node new_node;
    define_static_transpose(subgraph, new_node, std::move(new_perm), x_id,
                            &new_input_id, /*alias=*/true);
    subgraph.add_node(std::move(new_node));
  }

  YNN_LOG_DEBUG() << "Rewriting pack_b(transpose) with transpose="
                  << new_transpose;
  node.inputs[0] = new_input_id;
  pack_b_op->transpose = new_transpose;

  subgraph.topological_sort();
  analysis.invalidate();
  return true;
}

// Rewrites sum(a * b) to dot(a, b).
// dot(a, b) is sum(a(., k1, k2, k3, i, ...) * b(j, k1, k2, k3, ., ...)) where .
// indicates a new dimension. This rewrite looks for sums that can be transposed
// and have the new dimensions inserted to match the dot layout (and the result
// then transposed back to the sum's output layout).
bool rewrite_sum_to_dot(ynn_subgraph& subgraph, ynn_node& node,
                        subgraph_analysis& analysis) {
  const ynn_node::reduce* reduce_op = std::get_if<ynn_node::reduce>(&node.op);
  if (!reduce_op || reduce_op->op != ynn_reduce_sum) {
    return false;
  }

  ynn_node* mul_node = analysis.producer_of(node.inputs[0]);
  if (!mul_node || !is_binary_node(*mul_node, ynn_binary_multiply)) {
    return false;
  }

  if (analysis.consumers[mul_node->outputs[0]].size() != 1 ||
      subgraph.value(mul_node->outputs[0]).is_external_output()) {
    return false;
  }

  if (reduce_op->k_dims.count() != 1) {
    YNN_LOG_DEBUG()
        << "not rewriting sum(a*b) to dot(a, b) because the sum does not have "
           "exactly 1 reduction dimension.";
    return false;
  }

  uint32_t a_id = mul_node->inputs[0];
  uint32_t b_id = mul_node->inputs[1];

  if (slinky::prove_true(subgraph.value(b_id).extent(0) == 1)) {
    // B already has a broadcast where we want it in A, swap them to make
    // the transposes less likely to be needed.
    // TODO: dsharlet - We could probably be smarter about this optimization.
    std::swap(a_id, b_id);
  }

  const ynn_value& a = subgraph.value(a_id);
  const ynn_value& b = subgraph.value(b_id);

  if (a.type != ynn_type_fp32 || b.type != ynn_type_fp32) {
    // TODO: dsharlet - Support more types.
    YNN_LOG_DEBUG() << "not rewriting sum(a*b) to dot(a, b) because the inputs "
                       "are not fp32.";
    return false;
  }

  const int max_rank = std::max(a.rank(), b.rank());
  std::vector<int32_t> perm_a(max_rank);
  std::iota(perm_a.begin(), perm_a.end(), 0);

  // 1. permute the operation such that the reduction dimensions are in the
  // first num_k_dims dimensions:
  // sum(a(k1, k2, ..., d1, d2, ...) * b(k1, k2, ..., d1, d2, ...))
  int num_k_dims = 0;
  for (size_t i = 0; i < max_rank; ++i) {
    if (reduce_op->k_dims[i]) {
      if (!slinky::prove_true(a.extent(i) == b.extent(i))) {
        // Don't handle broadcasted reduction dimensions.
        return false;
      }
      std::swap(perm_a[num_k_dims++], perm_a[i]);
    }
  }

  // Helper to find a broadcast dimension in a, and not a broadcast in b.
  // TODO: dsharlet - This should find the broadcast with the biggest extent in
  // the other buffer to maximize the value of the dot.
  auto find_broadcast = [&](const ynn_value& a, const ynn_value& b,
                            ynn::span<const int32_t> perm,
                            int exclude = -1) -> int {
    for (size_t i = num_k_dims; i < perm.size(); ++i) {
      if (static_cast<int>(i) != exclude &&
          slinky::prove_true(a.extent(perm[i]) == 1) &&
          !slinky::prove_true(b.extent(perm[i]) == 1)) {
        return i;
      }
    }
    return -1;
  };
  // 2. Find broadcasts from b to move into the i dimension for a, and from a to
  // move into the j dimension for b.
  // sum(a(., k1, k2, i, ..., d1, d2, ...) * b(j, k1, k2, ., ..., d1, d2, ...))
  int i_dim = find_broadcast(b, a, perm_a);
  int j_dim = find_broadcast(a, b, perm_a, i_dim);
  if (i_dim == -1 && j_dim == -1) {
    YNN_LOG_DEBUG()
        << "Not rewriting sum(a*b) to dot(a, b) because there are no "
           "broadcast dimensions.";
    return false;
  }

  std::vector<int32_t> perm_b = perm_a;

  if (i_dim != -1) {
    std::rotate(perm_a.begin() + num_k_dims, perm_a.begin() + i_dim,
                perm_a.begin() + i_dim + 1);
  } else {
    perm_a.insert(perm_a.begin() + num_k_dims, max_tensor_rank);
  }
  if (j_dim != -1) {
    perm_a.erase(perm_a.begin() +
                 (j_dim < i_dim || i_dim == -1 ? j_dim + 1 : j_dim));
  }

  if (j_dim != -1) {
    std::rotate(perm_b.begin(), perm_b.begin() + j_dim,
                perm_b.begin() + j_dim + 1);
  } else {
    perm_b.insert(perm_b.begin(), max_tensor_rank);
  }
  if (i_dim != -1) {
    perm_b.erase(perm_b.begin() +
                 (i_dim < j_dim || j_dim == -1 ? i_dim + 1 : i_dim));
  }

  YNN_LOG_DEBUG() << "Rewriting sum(a * b) to dot(a, b)";

  // Do the transposes of the inputs.
  uint32_t a_t_id = YNN_INVALID_VALUE_ID;
  uint32_t b_t_id = YNN_INVALID_VALUE_ID;
  ynn_node transpose_a, transpose_b;
  define_static_transpose(subgraph, transpose_a, perm_a, a_id, &a_t_id);
  define_static_transpose(subgraph, transpose_b, perm_b, b_id, &b_t_id);
  if (a_t_id != a_id) subgraph.add_node(std::move(transpose_a));
  if (b_t_id != b_id) subgraph.add_node(std::move(transpose_b));

  // 3. Construct the output permutation.
  uint32_t output_id = node.outputs[0];
  std::vector<int32_t> perm_output;
  const int dot_output_rank =
      (perm_a.size() == static_cast<size_t>(num_k_dims))
          ? static_cast<int>(perm_b.size()) - num_k_dims
          : static_cast<int>(std::max(perm_a.size(), perm_b.size())) + 1 -
                num_k_dims;
  bool is_perm_output_identity =
      subgraph.value(output_id).rank() == dot_output_rank;

  auto add_to_perm_output = [&](int32_t dim) {
    is_perm_output_identity =
        is_perm_output_identity && (dim == perm_output.size());
    perm_output.push_back(dim);
  };
  for (int d = 0; d < max_rank; ++d) {
    if (reduce_op->k_dims[d]) {
      if (reduce_op->keep_dims) {
        add_to_perm_output(max_tensor_rank);
      }
    } else {
      // Find where original dimension is in the dot output.
      if (perm_b[0] == static_cast<int32_t>(d)) {
        add_to_perm_output(0);
      } else if (perm_a[num_k_dims] == static_cast<int32_t>(d)) {
        add_to_perm_output(1);
      } else {
        int dot_idx = -1;
        for (int k = num_k_dims + 1; k < perm_a.size(); ++k) {
          if (perm_a[k] == static_cast<int32_t>(d)) {
            dot_idx = k - num_k_dims + 1;
            break;
          }
        }
        if (dot_idx != -1) {
          add_to_perm_output(dot_idx);
        } else {
          // This must be a dimension that was 1 in both inputs, and was not
          // selected as i or j, and thus is not in the dot output at all.
          add_to_perm_output(max_tensor_rank);
        }
      }
    }
  }

  // Prepare the initializer
  uint32_t init_id = node.inputs[1];
  uint32_t init_t_id = YNN_INVALID_VALUE_ID;
  if (init_id != YNN_INVALID_VALUE_ID) {
    std::vector<int32_t> perm_init(dot_output_rank, max_tensor_rank);
    for (int d = 0; d < static_cast<int>(perm_output.size()); ++d) {
      if (perm_output[d] != max_tensor_rank) {
        perm_init[perm_output[d]] = d;
      }
    }
    ynn_node transpose_init;
    define_static_transpose(subgraph, transpose_init, perm_init, init_id,
                            &init_t_id);
    if (init_t_id != init_id) {
      subgraph.add_node(std::move(transpose_init));
    }
  }

  // Do the dot.
  uint32_t dot_id = is_perm_output_identity ? output_id : YNN_INVALID_VALUE_ID;
  ynn_status status = ynn_define_dot(&subgraph, num_k_dims, a_t_id, b_t_id,
                                     init_t_id, &dot_id, /*flags=*/0);
  if (status != ynn_status_success) {
    return false;
  }

  node.invalidate();
  if (!is_perm_output_identity) {
    // Transpose the output back to the original layout.
    ynn_node transpose;
    define_static_transpose(subgraph, transpose, perm_output, dot_id,
                            &output_id);
    subgraph.add_node(std::move(transpose));
  }

  subgraph.topological_sort();
  analysis.invalidate();
  return true;
}

// Rewrite the blocks of a blockwise quantized dot (see `define_blockwise_dot`),
//
//   a_blocks = transpose(split(a[m, k]))           [blocks, m, k1]
//   b_blocks = split(b[k, n])                      [blocks, k1, n]
//   d = dot(a_blocks, b_blocks)                    [blocks, m, n] (int32)
//   output = reduce_sum(multiply(d, scale[blocks, 1, n]), blocks)
//
// to a scaled dot (see `define_scaled_dot`), which applies the scales in the
// dot kernels, without computing and storing the int32 dot of each block:
//
//   output[m, n] = scaled_dot(a[m, k], b[k, n], scale)
//
// The scales are fp32, or a conversion of fp16 scales to fp32, in which case
// the scaled dot reads the fp16 scales.
bool rewrite_blockwise_dot(ynn_subgraph& subgraph, ynn_node& node,
                           subgraph_analysis& analysis) {
  const ynn_node::reduce* reduce_op = std::get_if<ynn_node::reduce>(&node.op);
  if (!reduce_op || reduce_op->op != ynn_reduce_sum || reduce_op->keep_dims) {
    return false;
  }
  if (node.inputs.size() > 1 && node.inputs[1] != YNN_INVALID_VALUE_ID) {
    return false;
  }
  // The blocks are dimension 2 of the [blocks, m, n] dot.
  if (reduce_op->k_dims.count() != 1 || !reduce_op->k_dims[2]) {
    return false;
  }
  const ynn_value& output = subgraph.value(node.outputs[0]);
  if (output.type != ynn_type_fp32) {
    return false;
  }

  ynn_node* mul_node = analysis.producer_of(node.inputs[0]);
  if (!mul_node || !is_binary_node(*mul_node, ynn_binary_multiply) ||
      analysis.consumers[mul_node->outputs[0]].size() != 1 ||
      subgraph.value(mul_node->outputs[0]).is_external_output()) {
    return false;
  }

  for (int i : {0, 1}) {
    uint32_t dot_output_id = mul_node->inputs[i];
    uint32_t scale_id = mul_node->inputs[1 - i];
    if (const ynn_node* convert = analysis.producer_of(scale_id);
        convert && is_unary_node(*convert, ynn_unary_convert) &&
        subgraph.value(convert->inputs[0]).type == ynn_type_fp16 &&
        analysis.consumers[scale_id].size() == 1 &&
        !subgraph.value(scale_id).is_external_output()) {
      // Look through a conversion of fp16 scales to fp32, which the scaled dot
      // kernels can read directly.
      scale_id = convert->inputs[0];
    }
    ynn_node* dot_node = analysis.producer_of(dot_output_id);
    if (dot_node && is_unary_node(*dot_node, ynn_unary_convert) &&
        analysis.consumers[dot_output_id].size() == 1 &&
        !subgraph.value(dot_output_id).is_external_output()) {
      // Look through a conversion of the int32 dot to fp32, which multiplies by
      // scales of other types (e.g. bf16) need.
      dot_output_id = dot_node->inputs[0];
      dot_node = analysis.producer_of(dot_output_id);
    }
    if (!dot_node) continue;
    const ynn_node::dot* dot_op = std::get_if<ynn_node::dot>(&dot_node->op);
    if (!dot_op || dot_op->num_k_dims != 1 || dot_node->inputs.size() != 3 ||
        dot_node->inputs[2] != YNN_INVALID_VALUE_ID) {
      continue;
    }
    if (analysis.consumers[dot_output_id].size() != 1 ||
        subgraph.value(dot_output_id).is_external_output()) {
      continue;
    }
    // Any dimensions of the dot after [blocks, m, n] are batch dimensions of
    // A, which the scales are broadcast over.
    const ynn_value& dot_output = subgraph.value(dot_output_id);
    const ynn_value& scale = subgraph.value(scale_id);
    if (dot_output.type != ynn_type_int32 || dot_output.rank() < 3 ||
        (scale.type != ynn_type_fp32 && scale.type != ynn_type_fp16) ||
        scale.rank() != 3) {
      continue;
    }
    // The scales must be [blocks, 1, n].
    if (!scale.extent(0).defined() || !scale.extent(2).defined() ||
        (scale.extent(1).defined() &&
         !slinky::prove_true(scale.extent(1) == 1))) {
      continue;
    }

    // The dot's B is a split of b[k, n] into [blocks, k1, n] (and then
    // packed), and A is a split of a[..., m, k] into [..., m, blocks, k1],
    // transposed to [..., blocks, m, k1]. The scaled dot uses a and b directly.
    uint32_t b_split_id = dot_node->inputs[1];
    if (const ynn_node* pack = analysis.producer_of(b_split_id);
        pack && std::holds_alternative<ynn_node::pack_b>(pack->op)) {
      b_split_id = pack->inputs[0];
    }
    const ynn_node* b_split = analysis.producer_of(b_split_id);
    const ynn_node* a_transpose = analysis.producer_of(dot_node->inputs[0]);
    if (!b_split || !std::holds_alternative<ynn_node::reshape>(b_split->op) ||
        !a_transpose ||
        !std::holds_alternative<ynn_node::static_transpose>(a_transpose->op)) {
      continue;
    }
    std::vector<int32_t> swap_blocks_and_m(
        subgraph.value(dot_node->inputs[0]).rank());
    std::iota(swap_blocks_and_m.begin(), swap_blocks_and_m.end(), 0);
    if (swap_blocks_and_m.size() < 3) continue;
    std::swap(swap_blocks_and_m[1], swap_blocks_and_m[2]);
    if (std::get<ynn_node::static_transpose>(a_transpose->op).permutation !=
        swap_blocks_and_m) {
      continue;
    }
    const ynn_node* a_split = analysis.producer_of(a_transpose->inputs[0]);
    if (!a_split || !std::holds_alternative<ynn_node::reshape>(a_split->op)) {
      continue;
    }
    const uint32_t a_id = a_split->inputs[0];
    const uint32_t b_id = b_split->inputs[0];
    const ynn_value& a = subgraph.value(a_id);
    const ynn_value& b = subgraph.value(b_id);
    const ynn_value& a_blocks = subgraph.value(a_split->outputs[0]);
    const ynn_value& b_blocks = subgraph.value(b_split_id);
    // The reshapes imply that k = blocks * k1 for both a and b, if the other
    // dimensions and the block sizes match.
    if (a.rank() < 2 || a_blocks.rank() != a.rank() + 1 || b.rank() != 2 ||
        b_blocks.rank() != 3 ||
        !slinky::prove_true(a.extent(1) == a_blocks.extent(2) &&
                            b.extent(0) == b_blocks.extent(0) &&
                            a_blocks.extent(0) == b_blocks.extent(1) &&
                            scale.extent(0) == b_blocks.extent(0) &&
                            scale.extent(2) == b_blocks.extent(2))) {
      continue;
    }
    bool same_batch_dims = true;
    for (int d = 2; d < a.rank(); ++d) {
      same_batch_dims =
          same_batch_dims &&
          slinky::prove_true(a.extent(d) == a_blocks.extent(d + 1));
    }
    if (!same_batch_dims) continue;
    if (!can_define_scaled_dot(subgraph, a.type, b_id, scale_id)) {
      YNN_LOG_DEBUG() << "Not rewriting blockwise dot, no scaled dot kernel";
      continue;
    }

    YNN_LOG_DEBUG() << "Rewriting reduce_sum(multiply(dot, scale)) to a scaled "
                       "dot";

    uint32_t output_id = node.outputs[0];
    const size_t num_nodes = subgraph.nodes.size();
    const ynn_status status =
        define_scaled_dot(subgraph, a_id, b_id, scale_id, YNN_INVALID_VALUE_ID,
                          &output_id, /*flags=*/0);
    assert(status == ynn_status_success);
    (void)status;
    assert(output_id == node.outputs[0]);

    // Update the analysis instead of invalidating it, which would make
    // `fusion` rebuild it and start over for each blockwise dot. The new nodes
    // replace `node`, and are at the end of the subgraph, which `fusion` sorts
    // topologically afterwards. The nodes that only computed the blocks are
    // dead, which other rewrites need to know.
    analysis.invalidate_node(node);
    for (size_t i = num_nodes; i < subgraph.nodes.size(); ++i) {
      analysis.add_node(subgraph.nodes[i]);
    }
    std::vector<ynn_node*> maybe_dead = {mul_node};
    while (!maybe_dead.empty()) {
      ynn_node* n = maybe_dead.back();
      maybe_dead.pop_back();
      if (!n->is_valid()) continue;
      const bool dead =
          std::all_of(n->outputs.begin(), n->outputs.end(), [&](uint32_t id) {
            if (id == YNN_INVALID_VALUE_ID) return true;
            if (subgraph.value(id).is_external_output()) return false;
            auto consumers = analysis.consumers.find(id);
            return consumers == analysis.consumers.end() ||
                   consumers->second.empty();
          });
      if (!dead) continue;
      for (uint32_t id : n->inputs) {
        if (id == YNN_INVALID_VALUE_ID) continue;
        if (ynn_node* producer = analysis.producer_of(id)) {
          maybe_dead.push_back(producer);
        }
      }
      analysis.invalidate_node(*n);
    }
    return true;
  }
  return false;
}

bool rewrite_fast_math(ynn_subgraph& subgraph, ynn_node& node,
                       subgraph_analysis& analysis) {
  if ((subgraph.flags & YNN_FLAG_FAST_MATH) == 0) return false;

  ynn_node::unary_elementwise* unary =
      std::get_if<ynn_node::unary_elementwise>(&node.op);
  if (!unary) return false;

  struct FastMathOpRewrite {
    ynn_unary_operator op;
    ynn_unary_operator fast_op;
  };
  constexpr FastMathOpRewrite kFastMathRewrites[] = {
      {ynn_unary_erf, ynn_unary_approx_erf},
      {ynn_unary_tanh, ynn_unary_approx_tanh},
  };

  for (const auto& rewrite : kFastMathRewrites) {
    if (unary->op == rewrite.op) {
      const ynn_value& input = subgraph.value(node.inputs[0]);
      const ynn_value& output = subgraph.value(node.outputs[0]);
      const ynn::unary_kernel_fn kernel =
          ynn::get_unary_kernel(rewrite.fast_op, input.type, output.type);
      if (kernel) {
        YNN_LOG_DEBUG() << "Rewriting " << to_string(rewrite.op) << " to "
                        << to_string(rewrite.fast_op) << " (fast math)";
        unary_params new_params = unary->params;

        ynn::define_unary(subgraph, node, node.inputs[0], node.outputs[0],
                          rewrite.fast_op, kernel, new_params);
        return true;
      }
    }
  }
  return false;
}

// Rewrite requantize_to_uint8(quantize_int8(x, scale, zp)) to
// quantize_uint8(x, scale, zp + 128)
bool rewrite_requantize_quantize(ynn_subgraph& subgraph, ynn_node& node,
                                 subgraph_analysis& analysis) {
  if (!is_unary_node(node, ynn_unary_requantize_to_uint8)) {
    return false;
  }

  ynn_node* producer = analysis.producer_of(node.inputs[0]);
  if (!producer || !is_ternary_node(*producer, ternary_op::quantize_int8)) {
    return false;
  }

  uint32_t input_id = producer->inputs[0];
  uint32_t scale_id = producer->inputs[1];
  uint32_t zp_id = producer->inputs[2];

  const ynn_value& zp_val = subgraph.value(zp_id);
  if (!zp_val.is_static_scalar()) {
    return false;
  }
  std::optional<ynn::real> zp_scalar = zp_val.as_scalar();
  if (!zp_scalar) {
    return false;
  }
  int32_t new_zp_val = static_cast<int32_t>(*zp_scalar) + 128;
  uint32_t new_zp_id = subgraph.get_scalar_value_id(
      ynn_type_int32, static_cast<float>(new_zp_val));

  uint32_t output_id = node.outputs[0];

  const ynn_value& input = subgraph.value(input_id);
  const ynn_value& output = subgraph.value(output_id);

  const ynn::ternary_kernel_fn kernel = ynn::get_ternary_kernel(
      ternary_op::quantize_uint8, input.type, ynn_type_fp32, ynn_type_int32,
      output.type, ternary_flags(subgraph));
  if (!kernel) {
    return false;
  }

  // Redefine node as quantize_uint8
  analysis.update_node(node, [&]() {
    ynn::define_ternary(subgraph, node, input_id, scale_id, new_zp_id,
                        output_id, ternary_op::quantize_uint8, kernel);
  });

  return true;
}

}  // namespace

}  // namespace ynn

ynn_status ynn_subgraph::fusion() {
  // Fuse graph as much as possible before unary LUT optimization.
  bool changed;
  do {
    subgraph_analysis analysis(*this);
    changed = false;
    // Some rewrites add nodes to the end of the subgraph without invalidating
    // the analysis, which invalidates iterators of `nodes` (but not
    // references), so we index it instead.
    const size_t num_nodes = nodes.size();
    for (size_t i = 0; i < nodes.size(); ++i) {
      ynn_node& node = nodes[i];
      if (!node.is_valid()) continue;

      changed = ynn::fold_unary_input(*this, node, analysis) ||
                ynn::fold_unary_output(*this, node, analysis) ||
                ynn::fold_iota_output(*this, node, analysis) ||
                ynn::rewrite_binary(*this, node, analysis) ||
                ynn::rewrite_exp_subtract(*this, node, analysis) ||
                ynn::rewrite_reduce_binary_identity(*this, node, analysis) ||
                ynn::rewrite_expand_dims_reduce(*this, node, analysis) ||
                ynn::rewrite_reshape_reshape(*this, node, analysis) ||
                ynn::rewrite_transpose_transpose(*this, node, analysis) ||
                ynn::rewrite_divide_sqrt(*this, node, analysis) ||
                ynn::rewrite_multiply_reciprocal(*this, node, analysis) ||
                ynn::rewrite_blockwise_dot(*this, node, analysis) ||
                ynn::rewrite_sum_to_dot(*this, node, analysis) ||
                ynn::rewrite_ternary(*this, node, analysis) ||
                ynn::rewrite_binary_convert(*this, node, analysis) ||
                ynn::rewrite_ternary_convert(*this, node, analysis) ||
                ynn::rewrite_convert_elementwise(*this, node, analysis) ||
                ynn::rewrite_negate_multiply(*this, node, analysis) ||
                ynn::rewrite_dequantize_dot(*this, node, analysis) ||
                ynn::rewrite_dequantize_dot_add(*this, node, analysis) ||
                ynn::rewrite_dequantize_dot_convert(*this, node, analysis) ||
                ynn::move_broadcast_to_output(*this, node, analysis) ||
                ynn::remove_broadcast_expand_dims(*this, node, analysis) ||
                ynn::rewrite_transpose_broadcast(*this, node, analysis) ||
                ynn::remove_static_broadcast_from_elementwise(*this, node,
                                                              analysis) ||
                ynn::rewrite_transpose_stencil_copy(*this, node, analysis) ||
                ynn::rewrite_reduce_sum_of_squared(*this, node, analysis) ||
                ynn::rewrite_reduce_multiply(*this, node, analysis) ||
                ynn::rewrite_reduce_convert(*this, node, analysis) ||
                ynn::rewrite_reduce_static_transpose(*this, node, analysis) ||
                ynn::rewrite_reduce_gather(*this, node, analysis) ||
                ynn::rewrite_pack_b_gather(*this, node, analysis) ||
                ynn::rewrite_pack_b_transpose(*this, node, analysis) ||
                ynn::rewrite_fast_math(*this, node, analysis) ||
                ynn::rewrite_requantize_quantize(*this, node, analysis) ||
                changed;

      if (!analysis.is_valid) {
        break;
      }
    }
    if (nodes.size() != num_nodes) {
      // Nodes added to the end of the subgraph may produce the inputs of
      // earlier nodes.
      topological_sort();
    }
    if (changed) invalidate_dead_values();
  } while (changed);

  do {
    subgraph_analysis analysis(*this);
    changed = ynn::rewrite_subgraph_for_unary_lut(*this, analysis);
    if (changed) invalidate_dead_values();
  } while (changed);

  do {
    subgraph_analysis analysis(*this);
    changed = false;
    for (ynn_node& node : nodes) {
      if (!node.is_valid()) continue;

      changed = ynn::fuse_converts(*this, node, analysis) ||
                ynn::fuse_quantize(*this, node, analysis) || changed;

      if (!analysis.is_valid) {
        break;
      }
    }
    if (changed) invalidate_dead_values();
  } while (changed);

  return ynn_status_success;
}
