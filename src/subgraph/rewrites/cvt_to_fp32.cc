#include "src/subgraph/rewrites/cvt_to_fp32.h"

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "include/xnnpack.h"
#include "src/xnnpack/allocation-type.h"
#include "src/xnnpack/allocator.h"
#include "src/xnnpack/cache.h"
#include "src/xnnpack/common.h"
#include "src/xnnpack/config-types.h"
#include "src/xnnpack/config.h"
#include "src/xnnpack/fp16.h"
#include "src/xnnpack/hardware-config.h"
#include "src/xnnpack/internal.h"
#include "src/xnnpack/log.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/node-type.h"
#include "src/xnnpack/operator.h"
#include "src/xnnpack/subgraph.h"

namespace xnnpack {

namespace {

// Replaces all instances `old_value` with `new_value` in the given array.
//
// Returns `true` if at least a value was replaced.
bool ReplaceInSet(uint32_t* arr, uint32_t size, uint32_t old_value,
                  uint32_t new_value) {
  bool replaced = false;
  for (uint32_t i = 0; i < size; i++) {
    if (arr[i] == old_value) {
      arr[i] = new_value;
      replaced = true;
    }
  }
  return replaced;
}

enum class OpAction {
  kNone,             // Don't do anything, skip the node.
  kRewrite,          // Force outputs to fp32, insert converts from the source
                     // 16-bit type to fp32
  kNeedsXF16Inputs,  // The inputs must be converted back to the source 16-bit
                     // type if they were rewritten.
  kTransparent,  // If the inputs have been rewritten, the outputs must be also.
  kElide,        // This op should be removed (eg. convert(fp32, fp32)).
  kFp32Outputs,  // Keep the source 16-bit inputs, force the outputs to fp32
                 // (eg. bf16 x bf16 -> fp32 convolutions).
};

template <class T, class = void>
struct HasUKernel : std::false_type {};

template <class T>
struct HasUKernel<T, std::void_t<decltype(T::ukernel)>> : std::true_type {};

template <class Config>
bool IsValid(const Config* config) {
  if constexpr (HasUKernel<Config>::value) {
    // Reject scalar_u1/scalar_c1 fallbacks (tile == 1) when FP16 arithmetic is
    // not natively supported so they fall back to vectorized FP32.
    if constexpr (std::is_same_v<Config, xnn_avgpool_config>) {
      return config && config->ukernel &&
             (xnn_is_f16_supported_natively(xnn_init_hardware_config()) ||
              config->channel_tile > 1);
    } else if constexpr (std::is_same_v<Config, xnn_unary_elementwise_config>) {
      return config && config->ukernel &&
             (xnn_is_f16_supported_natively(xnn_init_hardware_config()) ||
              config->element_tile > 1);
    }
    return config && config->ukernel;
  } else if constexpr (std::is_same_v<Config, xnn_dwconv_config>) {
    return config && config->minmax;
  } else if constexpr (std::is_same_v<Config, xnn_gemm_config>) {
    return config && config->minmax.gemm[0].function[0];
  } else if constexpr (std::is_same_v<Config, xnn_binary_elementwise_config>) {
    return config && config->op_ukernel &&
           (xnn_is_f16_supported_natively(xnn_init_hardware_config()) ||
            config->element_tile > 1);
  } else {
    return config && config->op_ukernel;
  }
}

bool IsValidPackedLhs(const xnn_gemm_config* config) {
  return config && config->minmax.qp8gemm[0].function[0];
}

bool IsValidDqGemm(const xnn_gemm_config* config) {
  return config && config->minmax.dqgemm[0].function[0];
}

bool IsValidDqGemmQc2w(const xnn_gemm_config* config) {
  return config && config->minmax.dqgemm_qc2w[0].function[0];
}

bool IsAcceleratedF16Gemm(const xnn_gemm_config* config) {
  // Reject the scalar fallback (nr == 4) so subgraphs use vectorized FP32;
  // all SIMD/HMX f16 GEMM configs have nr >= 8.
  return IsValid(config) && config->nr > 4;
}

#define XNN_EXPAND(x) x

#define XNN_OP_ACTION_CASE(prefix, ...)                                    \
  XNN_EXPAND(XNN_OP_ACTION_CASE_IMPL_OVERLOAD(__VA_ARGS__, 5, 4, 3, 2, 1)( \
      prefix, __VA_ARGS__))

#define XNN_OP_ACTION_CASE_IMPL_OVERLOAD(op, i, i2, i3, i4, count, ...) \
  XNN_OP_ACTION_CASE_IMPL_##count

#define XNN_OP_ACTION_CASE_IMPL_1(prefix, op) \
  XNN_OP_ACTION_CASE_IMPL_2(prefix, op, op)

#define XNN_OP_ACTION_CASE_IMPL_2(prefix, op, impl) \
  case xnn_##prefix##_##op: {                       \
    if (IsValid(xnn_init_f16_##impl##_config())) {  \
      return OpAction::kTransparent;                \
    }                                               \
  } break

#define XNN_OP_ACTION_CASE_IMPL_3(prefix, op, impl1, impl2) \
  case xnn_##prefix##_##op: {                               \
    if (IsValid(xnn_init_f16_##impl1##_config()) &&         \
        IsValid(xnn_init_f16_##impl2##_config())) {         \
      return OpAction::kTransparent;                        \
    }                                                       \
  } break

#define XNN_OP_ACTION_CASE_IMPL_4(prefix, op, impl1, impl2, impl3) \
  case xnn_##prefix##_##op: {                                      \
    if (IsValid(xnn_init_f16_##impl1##_config()) &&                \
        IsValid(xnn_init_f16_##impl2##_config()) &&                \
        IsValid(xnn_init_f16_##impl3##_config())) {                \
      return OpAction::kTransparent;                               \
    }                                                              \
  } break

#define XNN_OP_ACTION_CASE_FLAGS(prefix, op, impl)         \
  case xnn_##prefix##_##op: {                              \
    if (IsValid(xnn_init_f16_##impl##_config(flags))) {    \
      return OpAction::kTransparent;                       \
    }                                                      \
  } break

// Is this op supported when fp16 hardware is missing (allow-list).
OpAction GetOpActionFp16(const xnn_subgraph_t subgraph, const xnn_node& node,
                         uint32_t flags) {
  switch (node.type) {
    case xnn_node_type_unary_elementwise:
      switch (node.unary_operator) {
        XNN_OP_ACTION_CASE(unary, abs);
        XNN_OP_ACTION_CASE(unary, clamp);
        XNN_OP_ACTION_CASE(unary, elu);
        XNN_OP_ACTION_CASE_FLAGS(unary, approxgelu, approxgelu);
        XNN_OP_ACTION_CASE(unary, cosine);
        XNN_OP_ACTION_CASE(unary, exp);
        XNN_OP_ACTION_CASE(unary, gelu);
        XNN_OP_ACTION_CASE(unary, hardswish, hswish);
        XNN_OP_ACTION_CASE(unary, leaky_relu, lrelu);
        XNN_OP_ACTION_CASE(unary, log);
        XNN_OP_ACTION_CASE(unary, negate, neg);
        XNN_OP_ACTION_CASE(unary, sigmoid);
        XNN_OP_ACTION_CASE(unary, sine);
        XNN_OP_ACTION_CASE(unary, square, sqr);
        XNN_OP_ACTION_CASE_FLAGS(unary, square_root, sqrt);
        XNN_OP_ACTION_CASE_FLAGS(unary, tanh, tanh);
        XNN_OP_ACTION_CASE_FLAGS(unary, reciprocal_square_root, rsqrt);
        XNN_OP_ACTION_CASE(unary, ceiling, rndu);
        XNN_OP_ACTION_CASE(unary, floor, rndd);
        XNN_OP_ACTION_CASE(unary, bankers_rounding, rndne);
        case xnn_unary_convert: {
          const xnn_value& output = subgraph->values[node.outputs[0]];
          const xnn_value& input = subgraph->values[node.inputs[0]];
          if (output.datatype == input.datatype &&
              (output.datatype == xnn_datatype_fp16 ||
               output.datatype == xnn_datatype_fp32)) {
            // Elide converts from T to T. These are no-ops that may be
            // introduced by the rewrite.
            return OpAction::kElide;
          }
          if (output.datatype == xnn_datatype_fp16 ||
              input.datatype == xnn_datatype_fp16) {
            return OpAction::kNone;
          }
        } break;
        default:
          break;
      }
      break;
    case xnn_node_type_binary_elementwise:
      switch (node.binary_operator) {
        XNN_OP_ACTION_CASE(binary, add, vadd);
        XNN_OP_ACTION_CASE(binary, subtract, vsub);
        XNN_OP_ACTION_CASE(binary, multiply, vmul);
        XNN_OP_ACTION_CASE(binary, divide, vdiv);
        XNN_OP_ACTION_CASE(binary, maximum, vmax);
        XNN_OP_ACTION_CASE(binary, minimum, vmin);
        XNN_OP_ACTION_CASE(binary, prelu, vprelu);
        XNN_OP_ACTION_CASE(binary, squared_difference, vsqrdiff);
        default:
          break;
      }
      break;

      XNN_OP_ACTION_CASE(node_type, silu);
    case xnn_node_type_softmax: {
      if (IsValid(xnn_init_f16_rmax_config()) &&
          IsValid(xnn_init_f16_raddstoreexpminusmax_config(flags)) &&
          IsValid(xnn_init_f16_vmul_config())) {
        return OpAction::kTransparent;
      }
    } break;
      XNN_OP_ACTION_CASE(node_type, static_resize_bilinear_2d, ibilinear,
                         ibilinear_chw);
      XNN_OP_ACTION_CASE(node_type, rope, cmul);
      XNN_OP_ACTION_CASE(node_type, average_pooling_2d, avgpool);
      XNN_OP_ACTION_CASE(node_type, global_average_pooling_1d, avgpool);
      XNN_OP_ACTION_CASE(node_type, global_average_pooling_2d, avgpool);
      XNN_OP_ACTION_CASE(node_type, max_pooling_2d, maxpool);
      XNN_OP_ACTION_CASE_FLAGS(node_type, static_mean, f32acc_rsum);
      XNN_OP_ACTION_CASE_FLAGS(node_type, static_sum, f32acc_rsum);
    case xnn_node_type_static_mean_squared:
    case xnn_node_type_static_sum_squared:
      if (IsValid(xnn_init_f16_f32acc_rsum2_config(flags)) &&
          (subgraph->values[node.outputs[0]].datatype == xnn_datatype_fp32 ||
           IsValid(xnn_init_f32_to_f16_cvt_config()))) {
        return OpAction::kTransparent;
      }
      break;
      XNN_OP_ACTION_CASE_FLAGS(node_type, global_sum_pooling_1d, f32acc_rsum);
      XNN_OP_ACTION_CASE_FLAGS(node_type, global_sum_pooling_2d, f32acc_rsum);
      XNN_OP_ACTION_CASE(node_type, static_reduce_max, rmax);
      XNN_OP_ACTION_CASE(node_type, static_reduce_min, rmin);
    case xnn_node_type_deconvolution_2d: {
      if (IsAcceleratedF16Gemm(xnn_init_f16_gemm_config(flags))) {
        return OpAction::kTransparent;
      }
      break;
    }
    case xnn_node_type_fully_connected: {
      const xnn_value& input = subgraph->values[node.inputs[0]];
      const xnn_value& filter = subgraph->values[node.inputs[1]];
      const xnn_datatype input_datatype =
          node.flags & XNN_FLAG_INLINE_LHS_PACKING ? node.packed_input_datatype
                                                   : input.datatype;
      if (filter.datatype != xnn_datatype_fp16 &&
          filter.datatype != xnn_datatype_fp32) {
        bool supported = false;
        switch (input_datatype) {
          case xnn_datatype_qdint8:
            switch (filter.datatype) {
              case xnn_datatype_qcint2:
                supported =
                    IsValidDqGemmQc2w(xnn_init_qd8_f16_qc2w_gemm_config());
                break;
              case xnn_datatype_qcint4:
                supported = IsValidDqGemm(xnn_init_qd8_f16_qc4w_gemm_config());
                break;
              case xnn_datatype_qbint4:
                supported = IsValidDqGemm(xnn_init_qd8_f16_qb4w_gemm_config());
                break;
              case xnn_datatype_qcint8:
                supported = IsValidDqGemm(xnn_init_qd8_f16_qc8w_gemm_config());
                break;
              default:
                break;
            }
            break;
          case xnn_datatype_qduint8:
            switch (filter.datatype) {
              case xnn_datatype_qcint2:
                supported =
                    IsValidDqGemmQc2w(xnn_init_qdu8_f16_qc2w_gemm_config());
                break;
              case xnn_datatype_qcint4:
                supported = IsValidDqGemm(xnn_init_qdu8_f16_qc4w_gemm_config());
                break;
              case xnn_datatype_qcint8:
                supported = IsValidDqGemm(xnn_init_qdu8_f16_qc8w_gemm_config());
                break;
              default:
                break;
            }
            break;
          case xnn_datatype_qpint8:
            if (filter.datatype == xnn_datatype_qcint8) {
              supported = IsValidPackedLhs(xnn_init_qp8_f16_qc8w_gemm_config());
            }
            break;
          default:
            break;
        }
        return supported ? OpAction::kTransparent : OpAction::kRewrite;
      }
      [[fallthrough]];
    }
    case xnn_node_type_batch_matrix_multiply: {
      if (node.flags & XNN_FLAG_INLINE_LHS_PACKING) {
        if (IsValidPackedLhs(xnn_init_pf16_gemm_config())) {
          return OpAction::kTransparent;
        }
      } else {
        if (IsAcceleratedF16Gemm(xnn_init_f16_gemm_config(flags))) {
          // Convert rewritten FP32 inputs back to FP16 so GEMMs stay in FP16
          // when an upstream op fell back to FP32.
          if (subgraph->values[node.inputs[1]].datatype == xnn_datatype_fp16 &&
              subgraph->values[node.outputs[0]].datatype == xnn_datatype_fp16) {
            return OpAction::kNeedsXF16Inputs;
          }
          return OpAction::kTransparent;
        }
      }
      break;
    }
    case xnn_node_type_convolution_2d: {
      if (node.flags & XNN_FLAG_INLINE_LHS_PACKING) {
        if (IsValidPackedLhs(xnn_init_pf16_gemm_config()) &&
            IsValid(xnn_init_f16_vmulcaddc_config()) &&
            IsValid(xnn_init_f16_dwconv_config())) {
          return OpAction::kTransparent;
        }
      } else {
        if (IsAcceleratedF16Gemm(xnn_init_f16_gemm_config(flags)) &&
            IsValid(xnn_init_f16_vmulcaddc_config()) &&
            IsValid(xnn_init_f16_dwconv_config())) {
          return OpAction::kTransparent;
        }
      }
      break;
    }
      XNN_OP_ACTION_CASE(node_type, depthwise_convolution_2d, dwconv);
      XNN_OP_ACTION_CASE(node_type, fully_connected_sparse, spmm);
    case xnn_node_type_convert: {
      const xnn_value& input = subgraph->values[node.inputs[0]];
      const xnn_value& output = subgraph->values[node.outputs[0]];
      if (input.datatype == output.datatype &&
          (input.datatype == xnn_datatype_fp16 ||
           input.datatype == xnn_datatype_fp32)) {
        return OpAction::kElide;
      }
      if (input.datatype == xnn_datatype_fp16 &&
          output.datatype == xnn_datatype_qdint8) {
        if (IsValid(xnn_init_f16_to_qs8_cvt_config()) &&
            IsValid(xnn_init_f16_rminmax_config()) &&
            IsValid(xnn_init_qs8_rsum_config())) {
          return OpAction::kTransparent;
        }
      } else if (input.datatype == xnn_datatype_fp16 &&
                 output.datatype == xnn_datatype_qduint8) {
        if (IsValid(xnn_init_f16_to_qu8_cvt_config()) &&
            IsValid(xnn_init_f16_rminmax_config()) &&
            IsValid(xnn_init_qu8_rsum_config())) {
          return OpAction::kTransparent;
        }
      } else if (input.datatype == xnn_datatype_fp32 &&
                 output.datatype == xnn_datatype_fp16) {
        if (IsValid(xnn_init_f32_to_f16_cvt_config())) {
          return OpAction::kTransparent;
        }
      } else if (input.datatype == xnn_datatype_fp16 &&
                 output.datatype == xnn_datatype_fp32) {
        if (IsValid(xnn_init_f16_to_f32_cvt_config())) {
          return OpAction::kTransparent;
        }
      }
      break;
    }
    case xnn_node_type_static_reshape:
    case xnn_node_type_static_transpose:
    case xnn_node_type_even_split:
    case xnn_node_type_concatenate:
    case xnn_node_type_copy:
    case xnn_node_type_static_slice:
    case xnn_node_type_depth_to_space_2d:
    case xnn_node_type_space_to_depth_2d:
    case xnn_node_type_static_expand_dims:
    case xnn_node_type_fuse_dims:
    case xnn_node_type_split_dims:
    case xnn_node_type_static_broadcast:
    case xnn_node_type_static_constant_pad:
    case xnn_node_type_pack_lh:
      return OpAction::kTransparent;
    default:
      break;
  }
  return OpAction::kRewrite;
}

// Native bf16 GEMM and convolution nodes are only kept on CPUs with hardware
// bf16 (FEAT_BF16 or AVX512BF16). Apple cores are excluded: they issue BFDOT at
// only ~2/3 of the FMLA rate, so the fp32 fallback is faster there.
bool PreferNativeBf16Gemm() {
  return !(XNN_PLATFORM_IOS || XNN_PLATFORM_MAC) &&
         xnn_is_bf16_compatible_config(xnn_init_hardware_config());
}

// Whether a bf16 convolution (or depthwise convolution) node can run natively
// as a bf16 x bf16 -> fp32 convolution operator.
bool IsNativeBf16Convolution(const xnn_subgraph_t subgraph,
                             const xnn_node& node) {
  if (!PreferNativeBf16Gemm()) {
    return false;
  }
  const xnn_value& input = subgraph->values[node.inputs[0]];
  const xnn_value& filter = subgraph->values[node.inputs[1]];
  // Inputs that were already rewritten to fp32 are cheaper to convolve in fp32
  // than to convert back to bf16.
  if (input.datatype != xnn_datatype_bf16 ||
      filter.datatype != xnn_datatype_bf16 ||
      !xnn_value_is_static(filter.allocation_type)) {
    return false;
  }
  if (node.num_inputs > 2 && node.inputs[2] != XNN_INVALID_VALUE_ID &&
      subgraph->values[node.inputs[2]].datatype != xnn_datatype_fp32) {
    return false;
  }
  if (node.flags & XNN_FLAG_INLINE_LHS_PACKING) {
    return false;
  }

  size_t kernel_size;
  bool is_depthwise;
  if (node.type == xnn_node_type_convolution_2d) {
    kernel_size = node.params.convolution_2d.kernel_height *
                  node.params.convolution_2d.kernel_width;
    is_depthwise = node.params.convolution_2d.group_input_channels == 1 &&
                   node.params.convolution_2d.group_output_channels == 1;
  } else {
    assert(node.type == xnn_node_type_depthwise_convolution_2d);
    kernel_size = node.params.depthwise_convolution_2d.kernel_height *
                  node.params.depthwise_convolution_2d.kernel_width;
    is_depthwise = node.params.depthwise_convolution_2d.depth_multiplier == 1;
  }
  if (is_depthwise) {
    const xnn_dwconv_config* dwconv_config = xnn_init_bf16_f32_dwconv_config();
    for (size_t i = 0; dwconv_config && i < XNN_MAX_BF16_F32_DWCONV_UKERNELS;
         i++) {
      if (dwconv_config[i].minmax != nullptr &&
          dwconv_config[i].primary_tile >= kernel_size) {
        return true;
      }
    }
  }
  const xnn_gemm_config* igemm_config = xnn_init_bf16_f32_igemm_config();
  return igemm_config != nullptr && igemm_config->mr != 0;
}

bool IsNativeBf16FullyConnected(const xnn_subgraph_t subgraph,
                                const xnn_node& node) {
  if (!PreferNativeBf16Gemm()) {
    return false;
  }
  const xnn_value& input = subgraph->values[node.inputs[0]];
  const xnn_value& filter = subgraph->values[node.inputs[1]];
  const bool widened_input = node.num_inputs == 2 &&
                             input.datatype == xnn_datatype_fp32 &&
                             input.to_fp32_fallback.was_overwritten;
  if ((input.datatype != xnn_datatype_bf16 && !widened_input) ||
      filter.datatype != xnn_datatype_bf16 ||
      !xnn_value_is_static(filter.allocation_type) ||
      (node.flags & XNN_FLAG_INLINE_LHS_PACKING)) {
    return false;
  }
  // The bf16_f32 operator packs the bias at creation time and has no dynamic
  // weights path, so a non-static bias must go through the fp32 fallback.
  if (node.num_inputs > 2 &&
      !xnn_value_is_static(subgraph->values[node.inputs[2]].allocation_type)) {
    return false;
  }
  const xnn_gemm_config* config = xnn_init_bf16_f32_gemm_config();
  if (!widened_input || config == nullptr) {
    return config != nullptr;
  }
  // A partial tile or an fp32 filter that fits in L1 may not repay the cast.
  const size_t l1_bytes = xnn_init_hardware_config()->l1_data_cache_bytes;
  const size_t output_dim = (node.flags & XNN_FLAG_TRANSPOSE_WEIGHTS) ? 1 : 0;
  return filter.shape.dim[output_dim] >= config->nr && l1_bytes != 0 &&
         filter.size > l1_bytes / 2;
}

// Is this op supported when bf16 hardware is missing (allow-list).
//
// bf16 has very few native microkernels, so most ops fall back to fp32. The
// notable exceptions are the bf16 GEMM (bf16 x bf16 -> fp32), reductions,
// binary elementwise operators, and selected unary operators, which are kept
// native when their configs are available.
OpAction GetOpActionBf16(const xnn_subgraph_t subgraph, const xnn_node& node,
                         uint32_t /*flags*/) {
  switch (node.type) {
    case xnn_node_type_convolution_2d:
    case xnn_node_type_depthwise_convolution_2d:
      if (IsNativeBf16Convolution(subgraph, node)) {
        return OpAction::kFp32Outputs;
      }
      break;
    case xnn_node_type_fully_connected: {
      const xnn_value& filter = subgraph->values[node.inputs[1]];
      if (filter.datatype == xnn_datatype_qbint4) {
        const xnn_value& input = subgraph->values[node.inputs[0]];
        const xnn_value& output = subgraph->values[node.outputs[0]];
        const bool inline_lhs_packing = node.flags & XNN_FLAG_INLINE_LHS_PACKING;
        const xnn_datatype packed_input_datatype =
            inline_lhs_packing ? node.packed_input_datatype : input.datatype;
        switch (packed_input_datatype) {
          case xnn_datatype_qduint8:
            if (xnn_init_qdu8_bf16_qb4w_gemm_config() != nullptr) {
              return OpAction::kTransparent;
            }
            break;
          case xnn_datatype_qdint8: {
            const xnn_gemm_config* config =
                xnn_init_qd8_bf16_qb4w_gemm_config();
            if (config != nullptr && config->arch != 0 &&
                output.datatype == xnn_datatype_bf16 &&
                filter.quantization.scale_type == xnn_datatype_bf16 &&
                (!inline_lhs_packing ||
                 input.datatype == xnn_datatype_bf16)) {
              return OpAction::kTransparent;
            }
            break;
          }
          default:
            break;
        }
      }
      if (IsNativeBf16FullyConnected(subgraph, node)) {
        return subgraph->values[node.inputs[0]].datatype == xnn_datatype_bf16
                   ? OpAction::kNone
                   : OpAction::kNeedsXF16Inputs;
      }
      break;
    }
    case xnn_node_type_unary_elementwise:
      switch (node.unary_operator) {
        case xnn_unary_reciprocal_square_root:
          if (IsValid(xnn_init_bf16_rsqrt_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_unary_sigmoid:
          if (IsValid(xnn_init_bf16_sigmoid_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_unary_square:
          if (IsValid(xnn_init_bf16_sqr_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_unary_convert: {
          const xnn_value& output = subgraph->values[node.outputs[0]];
          const xnn_value& input = subgraph->values[node.inputs[0]];
          if (output.datatype == input.datatype &&
              (output.datatype == xnn_datatype_bf16 ||
               output.datatype == xnn_datatype_fp32)) {
            // Elide converts from T to T. These are no-ops that may be
            // introduced by the rewrite.
            return OpAction::kElide;
          }
          if (output.datatype == xnn_datatype_bf16 ||
              input.datatype == xnn_datatype_bf16) {
            // Leave bf16<->fp32 converts native (these are the converts the
            // rewrite itself inserts).
            return OpAction::kNone;
          }
        } break;
        default:
          break;
      }
      break;
    case xnn_node_type_binary_elementwise:
      switch (node.binary_operator) {
        case xnn_binary_add:
          if (IsValid(xnn_init_bf16_vadd_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_binary_subtract:
          if (IsValid(xnn_init_bf16_vsub_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_binary_multiply:
          if (IsValid(xnn_init_bf16_vmul_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_binary_divide:
          if (IsValid(xnn_init_bf16_vdiv_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_binary_maximum:
          if (IsValid(xnn_init_bf16_vmax_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_binary_minimum:
          if (IsValid(xnn_init_bf16_vmin_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_binary_prelu:
          if (IsValid(xnn_init_bf16_vprelu_config())) {
            return OpAction::kTransparent;
          }
          break;
        case xnn_binary_squared_difference:
          if (IsValid(xnn_init_bf16_vsqrdiff_config())) {
            return OpAction::kTransparent;
          }
          break;
        default:
          break;
      }
      break;
    case xnn_node_type_convert: {
      const xnn_value& input = subgraph->values[node.inputs[0]];
      const xnn_value& output = subgraph->values[node.outputs[0]];
      if (input.datatype == output.datatype &&
          (input.datatype == xnn_datatype_bf16 ||
           input.datatype == xnn_datatype_fp32)) {
        return OpAction::kElide;
      }
      if (input.datatype == xnn_datatype_bf16 &&
          output.datatype == xnn_datatype_qdint8) {
        if (IsValid(xnn_init_bf16_to_qs8_cvt_config()) &&
            IsValid(xnn_init_bf16_rminmax_config()) &&
            IsValid(xnn_init_qs8_rsum_config())) {
          return OpAction::kTransparent;
        }
      } else if (input.datatype == xnn_datatype_bf16 &&
                 output.datatype == xnn_datatype_qduint8) {
        if (IsValid(xnn_init_bf16_to_qu8_cvt_config()) &&
            IsValid(xnn_init_bf16_rminmax_config()) &&
            IsValid(xnn_init_qu8_rsum_config())) {
          return OpAction::kTransparent;
        }
      } else if (input.datatype == xnn_datatype_fp32 &&
                 output.datatype == xnn_datatype_bf16) {
        if (IsValid(xnn_init_f32_to_bf16_cvt_config())) {
          return OpAction::kTransparent;
        }
      } else if (input.datatype == xnn_datatype_bf16 &&
                 output.datatype == xnn_datatype_fp32) {
        if (IsValid(xnn_init_bf16_to_f32_cvt_config())) {
          return OpAction::kTransparent;
        }
      }
      break;
    }
    case xnn_node_type_static_reduce_max:
      if (IsValid(xnn_init_bf16_rmax_config())) {
        return OpAction::kTransparent;
      }
      break;
    case xnn_node_type_static_reduce_min:
      if (IsValid(xnn_init_bf16_rmin_config())) {
        return OpAction::kTransparent;
      }
      break;
    case xnn_node_type_static_reshape:
    case xnn_node_type_static_transpose:
    case xnn_node_type_even_split:
    case xnn_node_type_concatenate:
    case xnn_node_type_copy:
    case xnn_node_type_static_slice:
    case xnn_node_type_depth_to_space_2d:
    case xnn_node_type_space_to_depth_2d:
    case xnn_node_type_static_expand_dims:
    case xnn_node_type_fuse_dims:
    case xnn_node_type_split_dims:
    case xnn_node_type_static_broadcast:
    case xnn_node_type_static_constant_pad:
    case xnn_node_type_pack_lh:
      return OpAction::kTransparent;
    default:
      break;
  }
  return OpAction::kRewrite;
}

// Checks if an op has an input or output of type `from_dt` (or one that was
// already overwritten to fp32 by the fallback) and whether we currently support
// that.
bool HasValuesOfType(const xnn_subgraph_t subgraph, const xnn_node& node,
                     xnn_datatype from_dt) {
  auto IsFromValue = [subgraph, from_dt](uint32_t id) {
    assert(id < subgraph->num_values);
    return subgraph->values[id].datatype == from_dt ||
           subgraph->values[id].to_fp32_fallback.was_overwritten;
  };
  return std::any_of(node.inputs, node.inputs + node.num_inputs, IsFromValue) ||
         std::any_of(node.outputs, node.outputs + node.num_outputs,
                     IsFromValue);
}

void RemoveFlag(uint32_t& bitfield, uint32_t flag) {
  const uint32_t mask = 0xFFFFFFFF ^ flag;
  bitfield &= mask;
}

static xnn_value kInvalidValue{};

struct CloneValueRet {
  xnn_status status;
  xnn_value& value;
};

// Creates a clone of the specified value in the subgraph and returns the
// original and the new value.
//
// We use this to avoid getting dangling references to the original value when
// the subgraph value array is reallocated when adding a new value.
//
// Warning: `value` will be updated if expanding the internal value array
// requires a reallocation.
//
// Note: we don't provide an overload for anything other than an lvalue pointer
// reference to avoid inadvertently dangling a reference.
CloneValueRet CloneValue(xnn_subgraph_t subgraph, const xnn_value*& value) {
  assert(value);
  assert(value->id < subgraph->num_values);
  const int value_id = value->id;
  if (xnn_status status = xnn_subgraph_add_internal_values(subgraph, 1);
      status != xnn_status_success) {
    return {status, kInvalidValue};
  }
  value = &subgraph->values[value_id];
  xnn_value_copy(&subgraph->values[subgraph->num_values - 1], value);
  return {xnn_status_success, subgraph->values[subgraph->num_values - 1]};
}

CloneValueRet CloneValue(xnn_subgraph_t subgraph, xnn_value*& value) {
  return CloneValue(subgraph, const_cast<const xnn_value*&>(value));
}

// Rewrites unsupported `from_dt` (fp16 or bf16) operations to fp32.
//
// `get_op_action` is the per-datatype allow-list that decides what to do with
// each node. The rest of the logic (inserting converts, converting static data,
// eliding no-ops, etc.) is datatype agnostic.
xnn_status FallbackToFp32(xnn_subgraph_t subgraph, int optimization_flags,
                          xnn_datatype from_dt,
                          OpAction (*get_op_action)(const xnn_subgraph_t,
                                                    const xnn_node&,
                                                    uint32_t)) {
  xnn_subgraph_analyze_consumers_and_producers(subgraph);
  // Maps `from_dt` value ids to the corresponding fp32 value id if a conversion
  // has been inserted.
  std::vector<uint32_t> from_id_to_fp32_id(subgraph->num_values,
                                           XNN_INVALID_VALUE_ID);
  // Maps fp32 value ids to the corresponding `from_dt` value id if a conversion
  // has been inserted.
  std::vector<uint32_t> fp32_id_to_from_id(subgraph->num_values,
                                           XNN_INVALID_VALUE_ID);

  xnn_log_debug("Running %s analysis and falling back to fp32.",
                xnn_datatype_to_string(from_dt));

  // Count changes that are made to the graph.
  size_t changes = 0;

  // Go through the graph. Count nodes that will need to be converted.
  const uint32_t original_num_nodes = subgraph->num_nodes;
  for (uint32_t node_id = 0; node_id < original_num_nodes; ++node_id) {
    // Editing the subgraph may reallocate nodes, we need to access the
    // current node through the array each time.
    auto CurrentNode = [=]() -> xnn_node& { return subgraph->nodes[node_id]; };
    if (CurrentNode().type == xnn_node_type_invalid) {
      continue;
    }

    if (!HasValuesOfType(subgraph, CurrentNode(), from_dt)) {
      xnn_log_debug("node %d doesn't have %s values", node_id,
                    xnn_datatype_to_string(from_dt));
      continue;
    }

    OpAction op_action = get_op_action(
        subgraph, CurrentNode(),
        CurrentNode().flags | static_cast<uint32_t>(optimization_flags));
    if (op_action == OpAction::kNone) {
      continue;
    }

    if (op_action == OpAction::kNeedsXF16Inputs) {
      // Check for overwritten inputs that need to be converted back to the
      // source 16-bit type.
      for (uint32_t i = 0; i < CurrentNode().num_inputs; i++) {
        // The value is copied because adding new values may invalidate
        // references.
        const xnn_value value = subgraph->values[CurrentNode().inputs[i]];
        if (value.datatype == xnn_datatype_fp32 &&
            value.to_fp32_fallback.was_overwritten) {
          if (value.id >= fp32_id_to_from_id.size()) {
            fp32_id_to_from_id.resize(subgraph->num_values,
                                      XNN_INVALID_VALUE_ID);
          }
          if (fp32_id_to_from_id[value.id] == XNN_INVALID_VALUE_ID) {
            const xnn_value* value_ptr =
                subgraph->values + CurrentNode().inputs[i];
            XNN_ASSIGN_OR_RETURN_CXX(xnn_value & from_value,
                                     CloneValue(subgraph, value_ptr),
                                     "Failed to clone value.");
            from_value.datatype = from_dt;
            from_value.size = xnn_tensor_get_size(&from_value);
            if (from_value.size == SIZE_MAX) {
              xnn_log_error("failed to get size for %s value",
                            xnn_datatype_to_string(from_dt));
              return xnn_status_out_of_memory;
            }
            RemoveFlag(from_value.flags, XNN_VALUE_FLAG_EXTERNAL_INPUT |
                                             XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
            from_value.to_fp32_fallback.was_overwritten = false;
            from_value.allocation_type = xnn_allocation_type_workspace;
            xnn_log_debug("Adding a convert[fp32, %s](%d, %d) node.",
                          xnn_datatype_to_string(from_dt), value.id,
                          from_value.id);
            const xnn_status status =
                xnn_define_unary(subgraph, xnn_unary_convert,
                                 /*params=*/nullptr, value.id,
                                 from_value.id, /*flags=*/0);
            if (status != xnn_status_success) {
              return status;
            }
            fp32_id_to_from_id[value.id] = from_value.id;
            ++changes;
          } else {
            xnn_log_debug("Reusing convert[fp32, %s](%d, %d) node.",
                          xnn_datatype_to_string(from_dt), value.id,
                          fp32_id_to_from_id[value.id]);
          }
          CurrentNode().inputs[i] = fp32_id_to_from_id[value.id];
        }
      }
      continue;
    }

    if (op_action == OpAction::kElide) {
      // If the inputs and outputs cannot be directly mapped, we don't elide.
      // This log an error because that would mean that the elision strategy
      // needs to be specified when marking a node as elidable.
      if (CurrentNode().num_inputs != CurrentNode().num_outputs) {
        xnn_log_error("Node %" PRIu32
                      " should be elided but it doesn't have that same number "
                      "of inputs and outputs.",
                      node_id);
      } else {
        xnn_node& node = CurrentNode();
        // To elide an operation, we need to either:
        //
        // - remove the inputs and directly write to the outputs;
        // - remove the outputs and directly read from the inputs.
        //
        // The choice of which action to take depends on whether some
        // inputs/outputs are external as these cannot be orphaned.
        bool can_write_to_outputs = true;
        bool can_read_from_inputs = true;
        for (uint32_t i = 0; i < node.num_inputs; ++i) {
          xnn_value& output = subgraph->values[node.outputs[i]];
          if (xnn_value_is_external_output(output.flags)) {
            can_read_from_inputs = false;
          }
          xnn_value& input = subgraph->values[node.inputs[i]];
          if (xnn_value_is_external(input.flags) ||
              input.producer == XNN_INVALID_NODE_ID) {
            can_write_to_outputs = false;
          }
        }

        if (!can_read_from_inputs && !can_write_to_outputs) {
          xnn_log_debug("Node %" PRIu32
                        " cannot be elided because it connects an external "
                        "input to an external output.",
                        node_id);
          // If we cannot elide a T->T convert, we leave it as is.
          continue;
        } else {
          xnn_log_debug("Eliding node %" PRIu32, node_id);
          for (uint32_t i = 0; i < node.num_inputs; ++i) {
            xnn_value& output = subgraph->values[node.outputs[i]];
            xnn_value& input = subgraph->values[node.inputs[i]];
            if (can_read_from_inputs) {
              // Remove the outputs and update the consumers to directly reuse
              // the inputs.
              uint32_t candidate_consumer_id =
                  std::min(node_id, output.first_consumer);
              for (int consumers_updated_count = 0;
                   consumers_updated_count < output.num_consumers &&
                   candidate_consumer_id < subgraph->num_nodes;
                   ++candidate_consumer_id) {
                xnn_node& node_k = subgraph->nodes[candidate_consumer_id];
                consumers_updated_count += ReplaceInSet(
                    node_k.inputs, node_k.num_inputs, output.id, input.id);
              }
              input.num_consumers += output.num_consumers - 1;
              input.first_consumer =
                  std::min(input.first_consumer, output.first_consumer);
            } else {  // can_write_to_outputs == true
              // Remove the inputs and update the producers to directly reuse
              // the outputs.
              //
              // Update the input producer to write to the output directly.
              xnn_node& producer = subgraph->nodes[input.producer];
              ReplaceInSet(producer.outputs, producer.num_outputs, input.id,
                           output.id);
              // Update all of the input consumers to reuse the output value.
              uint32_t candidate_consumer_id =
                  std::min(node_id, input.first_consumer);
              for (int consumers_updated_count = 0;
                   consumers_updated_count < input.num_consumers &&
                   candidate_consumer_id < subgraph->num_nodes;
                   ++candidate_consumer_id) {
                xnn_node& node_k = subgraph->nodes[candidate_consumer_id];
                consumers_updated_count += ReplaceInSet(
                    node_k.inputs, node_k.num_inputs, input.id, output.id);
              }
              output.producer = input.producer;
              output.num_consumers += input.num_consumers - 1;
              output.first_consumer =
                  std::min(input.first_consumer, output.first_consumer);
            }
            node.type = xnn_node_type_invalid;
            ++changes;
          }
          continue;
        }
      }
    }

    if (op_action == OpAction::kTransparent) {
      // If an input has been rewritten from the source 16-bit type to fp32, the
      // outputs should also be rewritten.
      bool needs_output_rewrite = false;
      for (uint32_t i = 0; i < CurrentNode().num_inputs; i++) {
        xnn_value& value = subgraph->values[CurrentNode().inputs[i]];
        if (value.datatype == xnn_datatype_fp32 &&
            value.to_fp32_fallback.was_overwritten) {
          needs_output_rewrite = true;
          break;
        }
      }
      if (!needs_output_rewrite) {
        continue;
      }
      xnn_log_debug("Node %" PRIu32
                    " is transparent and it's inputs have been rewritten.",
                    node_id);
    }

    // Force node outputs to be fp32.
    for (uint32_t i = 0; i < CurrentNode().num_outputs; i++) {
      if (subgraph->values[CurrentNode().outputs[i]].datatype != from_dt) {
        continue;
      }

      if (xnn_value_is_external(
              subgraph->values[CurrentNode().outputs[i]].flags)) {
        // External values can't be overwritten, so we insert a value to get
        // the fp32 output and a conversion to the original external tensor.
        struct xnn_value* value = subgraph->values + CurrentNode().outputs[i];
        XNN_ASSIGN_OR_RETURN_CXX(xnn_value & fp32_value,
                                 CloneValue(subgraph, value),
                                 "Failed to clone value");
        fp32_value.datatype = xnn_datatype_fp32;
        fp32_value.size = xnn_tensor_get_size(&fp32_value);
        if (fp32_value.size == SIZE_MAX) {
          xnn_log_error(
              "failed to get size for %s fp32 fallback output buffer",
              xnn_datatype_to_string(from_dt));
          return xnn_status_out_of_memory;
        }
        RemoveFlag(
            fp32_value.flags,
            XNN_VALUE_FLAG_EXTERNAL_INPUT | XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
        fp32_value.to_fp32_fallback.was_overwritten = true;

        if (fp32_value.data != nullptr) {
          fp32_value.to_fp32_fallback.original_data = fp32_value.data;
          size_t allocation_size = 0;
          if (!xnn_safe_add(fp32_value.size, XNN_EXTRA_BYTES,
                            &allocation_size)) {
            return xnn_status_out_of_memory;
          }
          fp32_value.data = xnn_allocate_zero_memory(allocation_size);
          if (fp32_value.data == nullptr) {
            xnn_log_error(
                "failed to allocate %zu bytes for %s fp32 fallback output "
                "buffer",
                allocation_size,
                xnn_datatype_to_string(from_dt));
            return xnn_status_out_of_memory;
          }
          fp32_value.flags |= XNN_VALUE_FLAG_NEEDS_CLEANUP;
        } else {
          fp32_value.allocation_type = xnn_allocation_type_workspace;
        }

        CurrentNode().outputs[i] = fp32_value.id;

        // Update internal nodes that may be reusing the output node to point to
        // the fp32 value.
        uint32_t k = std::min(node_id, value->first_consumer);
        // Note: value is an external output, which means that num_consumers is
        // offset by one.
        for (int j = 0; j < value->num_consumers - 1 && k < subgraph->num_nodes;
             ++k) {
          xnn_node& node_k = subgraph->nodes[k];
          j += ReplaceInSet(node_k.inputs, node_k.num_inputs, value->id,
                            fp32_value.id);
        }

        xnn_log_debug("Adding a convert[fp32, %s](%d, %d) node.",
                      xnn_datatype_to_string(from_dt), fp32_value.id,
                      value->id);
        const xnn_status status =
            xnn_define_unary(subgraph, xnn_unary_convert, /*params=*/nullptr,
                             fp32_value.id, value->id, /*flags=*/0);
        if (status != xnn_status_success) {
          return status;
        }
      } else {
        xnn_value& value = subgraph->values[CurrentNode().outputs[i]];
        xnn_log_debug("Overriding value %d from %s to fp32.", value.id,
                      xnn_datatype_to_string(from_dt));
        value.datatype = xnn_datatype_fp32;
        value.size = xnn_tensor_get_size(&value);
        if (value.size == SIZE_MAX) {
          xnn_log_error("failed to get size for %s value",
                        xnn_datatype_to_string(from_dt));
          return xnn_status_out_of_memory;
        }
        value.to_fp32_fallback.was_overwritten = true;
      }
      ++changes;
    }

    if (op_action == OpAction::kFp32Outputs) {
      continue;
    }

    // Insert conversions to fp32 for `from_dt` inputs.
    for (uint32_t i = 0; i < CurrentNode().num_inputs; i++) {
      const uint32_t input_id = CurrentNode().inputs[i];
      assert(input_id != XNN_INVALID_VALUE_ID);
      assert(input_id < subgraph->num_values);
      // The value is copied because adding new values may invalidate
      // references.
      const xnn_value value = subgraph->values[input_id];
      if (value.datatype == from_dt) {
        if (value.id >= from_id_to_fp32_id.size()) {
          from_id_to_fp32_id.resize(subgraph->num_values, XNN_INVALID_VALUE_ID);
        }
        if (from_id_to_fp32_id[value.id] == XNN_INVALID_VALUE_ID) {
          const xnn_value* value_ptr =
              subgraph->values + CurrentNode().inputs[i];
          XNN_ASSIGN_OR_RETURN_CXX(xnn_value & fp32_value,
                                   CloneValue(subgraph, value_ptr),
                                   "Failed to clone value.");
          fp32_value.datatype = xnn_datatype_fp32;
          fp32_value.size = xnn_tensor_get_size(&fp32_value);
          if (fp32_value.size == SIZE_MAX) {
            xnn_log_error(
                "failed to get size for %s fp32 fallback static "
                "conversion buffer",
                xnn_datatype_to_string(from_dt));
            return xnn_status_out_of_memory;
          }
          RemoveFlag(
              fp32_value.flags,
              XNN_VALUE_FLAG_EXTERNAL_INPUT | XNN_VALUE_FLAG_EXTERNAL_OUTPUT);
          if (xnn_value_is_static(value.allocation_type)) {
            xnn_log_debug("Converting static value %d to new fp32 value %d.",
                          value.id, fp32_value.id);
            // We convert static values directly to the new value without
            // inserting a convert node.
            size_t allocation_size = 0;
            if (!xnn_safe_add(fp32_value.size, XNN_EXTRA_BYTES,
                              &allocation_size)) {
              return xnn_status_out_of_memory;
            }
            fp32_value.data = xnn_allocate_zero_memory(allocation_size);
            if (fp32_value.data == nullptr) {
              xnn_log_error(
                  "failed to allocate %zu bytes for %s fp32 fallback static "
                  "conversion buffer",
                  allocation_size,
                  xnn_datatype_to_string(from_dt));
              return xnn_status_out_of_memory;
            }
            fp32_value.flags |= XNN_VALUE_FLAG_NEEDS_CLEANUP;
            fp32_value.to_fp32_fallback.original_data = value.data;
            const size_t batch_size =
                xnn_shape_multiply_all_dims(&value.shape);
            if (batch_size == SIZE_MAX) {
              xnn_log_error(
                  "overflow computing batch size for %s fp32 fallback static "
                  "conversion",
                  xnn_datatype_to_string(from_dt));
              return xnn_status_out_of_memory;
            }
            const xnn_status status = xnn_run_unary_elementwise_nc(
                xnn_unary_convert, from_dt, xnn_datatype_fp32,
                /*params=*/nullptr, /*input_quantization=*/nullptr,
                /*output_quantization=*/nullptr, /*flags=*/0,
                /*batch_size=*/batch_size,
                /*channels=*/1,
                /*input_stride=*/1, /*output_stride=*/1,
                /*threadpool=*/nullptr,
                /*input=*/value.data, /*output=*/fp32_value.data);
            if (status != xnn_status_success) {
              return status;
            }
          } else {
            xnn_log_debug("Adding a convert[%s, fp32](%d, %d) node.",
                          xnn_datatype_to_string(from_dt), value.id,
                          fp32_value.id);
            fp32_value.allocation_type = xnn_allocation_type_workspace;
            const xnn_status status =
                xnn_define_unary(subgraph, xnn_unary_convert,
                                 /*params=*/nullptr,
                                 value.id, fp32_value.id,
                                 /*flags=*/0);
            if (status != xnn_status_success) {
              return status;
            }
          }
          from_id_to_fp32_id[value.id] = fp32_value.id;
        }
        CurrentNode().inputs[i] = from_id_to_fp32_id[value.id];
        ++changes;
      }
    }

    // Handle node parameters that may have been stored as a 16-bit type.
    switch (CurrentNode().type) {
      case xnn_node_type_batch_matrix_multiply:
      case xnn_node_type_convolution_2d:
      case xnn_node_type_deconvolution_2d:
      case xnn_node_type_fully_connected: {
        if (from_dt == xnn_datatype_fp16 &&
            CurrentNode().packed_input_datatype == xnn_datatype_pfp16 &&
            subgraph->values[CurrentNode().inputs[0]].datatype ==
                xnn_datatype_fp32) {
          if (CurrentNode().type != xnn_node_type_deconvolution_2d &&
              IsValidPackedLhs(xnn_init_pf32_gemm_config()) &&
              !(optimization_flags & XNN_FLAG_NO_INLINED_LHS_PACKING)) {
            CurrentNode().packed_input_datatype = xnn_datatype_pfp32;
          } else {
            CurrentNode().packed_input_datatype = xnn_datatype_invalid;
            RemoveFlag(CurrentNode().flags, XNN_FLAG_INLINE_LHS_PACKING);
          }
        }
      } break;
      case xnn_node_type_static_constant_pad: {
        uint32_t from_val = CurrentNode().params.static_pad.padding_value;
        float fp32_float =
            from_dt == xnn_datatype_bf16
                ? xnn_bfloat16_to_float(
                      xnn_bfloat16_from_bits((uint16_t)from_val))
                : fp16_ieee_to_fp32_value((uint16_t)from_val);
        CurrentNode().params.static_pad.padding_value =
            fp32_to_bits(fp32_float);
        xnn_log_debug(
            "Rewriting static_constant_pad padding_value from %s bits to "
            "FP32 bits: %04X -> %08X",
            xnn_datatype_to_string(from_dt), from_val,
            CurrentNode().params.static_pad.padding_value);
      } break;
      default:
        break;
    }
  }

  if (changes) {
    XNN_RETURN_IF_ERROR(xnn_subgraph_clean_up(subgraph));
  }
  return xnn_status_success;
}

}  // namespace

}  // namespace xnnpack

extern "C" enum xnn_status xnn_subgraph_fallback_from_fp16_to_fp32(
    xnn_subgraph_t subgraph, int optimization_flags) {
  return xnnpack::FallbackToFp32(subgraph, optimization_flags,
                                 xnn_datatype_fp16, xnnpack::GetOpActionFp16);
}

extern "C" enum xnn_status xnn_subgraph_fallback_from_bf16_to_fp32(
    xnn_subgraph_t subgraph, int optimization_flags) {
  return xnnpack::FallbackToFp32(subgraph, optimization_flags,
                                 xnn_datatype_bf16, xnnpack::GetOpActionBf16);
}

enum xnn_status xnn_subgraph_alias_fp32_fallback_data(
    xnn_subgraph_t subgraph, xnn_weights_cache_t cache) {
  if (cache) {
    for (uint32_t i = 0; i < subgraph->num_values; ++i) {
      const xnn_value& value = subgraph->values[i];
      if (value.to_fp32_fallback.original_data) {
        XNN_RETURN_IF_ERROR(xnn_weights_cache_alias_data(
            cache, value.data, value.to_fp32_fallback.original_data));
      }
    }
  }
  return xnn_status_success;
}
