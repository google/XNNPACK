// Copyright 2023 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_BENCH_GEMM_BENCHMARK_H_
#define XNNPACK_BENCH_GEMM_BENCHMARK_H_

#include <cstddef>
#include <cstdint>
#include <functional>

#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/pack.h"

#if XNN_ENABLE_KLEIDIAI
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0.h"
#endif  // XNN_ENABLE_KLEIDIAI

#include "bench/conv.h"  // IWYU pragma: export
#include "bench/gemm.h"  // IWYU pragma: export
#include <benchmark/benchmark.h>

struct ConstantOrFunction {
  ConstantOrFunction(size_t x) : fn([x]() { return x; }) {}  //NOLINT
  ConstantOrFunction(int x) : fn([x]() { return x; }) {}  //NOLINT
  template <typename Fn>
  ConstantOrFunction(Fn fn) : fn(std::move(fn)) {}  //NOLINT

  std::function<size_t()> fn;

  operator size_t() const { return fn(); }  //NOLINT
};

void GEMMBenchmark_QS8(benchmark::State& state,
                       xnn_qs8_gemm_minmax_ukernel_fn gemm,
                       xnn_init_qs8_conv_minmax_params_fn init_params,
                       xnn_pack_qs8_gemm_fn pack, size_t mr, size_t nr,
                       size_t kr, size_t sr, uint64_t arch_flags = 0);

void GEMMBenchmark_QS8QC2W(benchmark::State& state,
                           xnn_qs8_qc2w_gemm_minmax_ukernel_fn gemm,
                           xnn_init_qs8_qc8w_conv_minmax_params_fn init_params,
                           xnn_pack_qs8_qc2w_gemm_fn pack, size_t mr, size_t nr,
                           size_t kr, size_t sr, uint64_t arch_flags = 0);

void GEMMBenchmark_QS8QC4W(benchmark::State& state,
                           xnn_qs8_qc4w_gemm_minmax_ukernel_fn gemm,
                           xnn_init_qs8_qc8w_conv_minmax_params_fn init_params,
                           xnn_pack_qs8_qc4w_gemm_fn pack, size_t mr, size_t nr,
                           size_t kr, size_t sr, uint64_t arch_flags = 0);

void GEMMBenchmark_QS8QC8W(benchmark::State& state,
                           xnn_qs8_qc8w_gemm_minmax_ukernel_fn gemm,
                           xnn_init_qs8_qc8w_conv_minmax_params_fn init_params,
                           xnn_pack_qs8_gemm_fn pack, size_t mr, size_t nr,
                           size_t kr, size_t sr, uint64_t arch_flags = 0);

void GEMMBenchmark_QD8F16QC8W(benchmark::State& state,
                              xnn_qd8_f16_qc8w_gemm_ukernel_fn gemm,
                              xnn_init_f16_minmax_params_fn init_params,
                              xnn_pack_qs8_gemm_fn pack, size_t mr, size_t nr,
                              size_t kr, size_t sr, uint64_t arch_flags = 0);

void GEMMBenchmark_QD8F32QC8W(benchmark::State& state,
                              xnn_qd8_f32_qc8w_gemm_ukernel_fn gemm,
                              xnn_init_f32_minmax_params_fn init_params,
                              xnn_pack_qs8_gemm_fn pack, size_t mr, size_t nr,
                              size_t kr, size_t sr, uint64_t arch_flags = 0);

inline void GEMMBenchmark_QS8QC8W(
    benchmark::State& state, xnn_qs8_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_qs8_qc8w_conv_minmax_params_fn init_params,
    xnn_qs8_packw_gemm_goi_ukernel_fn pack, size_t mr, size_t nr, size_t kr,
    size_t sr, uint64_t arch_flags = 0) {
  GEMMBenchmark_QS8QC8W(state, gemm, init_params,
                        reinterpret_cast<xnn_pack_qs8_gemm_fn>(pack), mr, nr,
                        kr, sr, arch_flags);
}

inline void GEMMBenchmark_QD8F16QC8W(benchmark::State& state,
                                     xnn_qd8_f16_qc8w_gemm_ukernel_fn gemm,
                                     xnn_init_f16_minmax_params_fn init_params,
                                     xnn_qs8_packw_gemm_goi_ukernel_fn pack,
                                     size_t mr, size_t nr, size_t kr, size_t sr,
                                     uint64_t arch_flags = 0) {
  GEMMBenchmark_QD8F16QC8W(state, gemm, init_params,
                           reinterpret_cast<xnn_pack_qs8_gemm_fn>(pack), mr, nr,
                           kr, sr, arch_flags);
}

inline void GEMMBenchmark_QD8F32QC8W(benchmark::State& state,
                                     xnn_qd8_f32_qc8w_gemm_ukernel_fn gemm,
                                     xnn_init_f32_minmax_params_fn init_params,
                                     xnn_qs8_packw_gemm_goi_ukernel_fn pack,
                                     size_t mr, size_t nr, size_t kr, size_t sr,
                                     uint64_t arch_flags = 0) {
  GEMMBenchmark_QD8F32QC8W(state, gemm, init_params,
                           reinterpret_cast<xnn_pack_qs8_gemm_fn>(pack), mr, nr,
                           kr, sr, arch_flags);
}

void GEMMBenchmark_QD8F16QB4W(benchmark::State& state,
                              xnn_qd8_f16_qb4w_gemm_ukernel_fn gemm,
                              xnn_init_f16_qb4w_minmax_params_fn init_params,
                              xnn_pack_qs8_qb4w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags = 0);

void GEMMBenchmark_QD8BF16QB4W(benchmark::State& state,
                               xnn_qd8_bf16_qb4w_gemm_ukernel_fn gemm,
                               xnn_init_bf16_qb4w_minmax_params_fn init_params,
                               xnn_pack_qs8_qb4w_gemm_fn pack, size_t mr,
                               size_t nr, size_t kr, size_t sr,
                               uint64_t arch_flags = 0);

void GEMMBenchmark_QD8F16QC4W(benchmark::State& state,
                              xnn_qd8_f16_qc4w_gemm_ukernel_fn gemm,
                              xnn_init_f16_qc4w_minmax_params_fn init_params,
                              xnn_pack_qs8_qc4w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags = 0);

void GEMMBenchmark_QD8F32QB4W(benchmark::State& state,
                              xnn_qd8_f32_qb4w_gemm_ukernel_fn gemm,
                              xnn_init_f32_qb4w_minmax_params_fn init_params,
                              xnn_pack_qs8_qb4w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags = 0);

void GEMMBenchmark_QD8F32QC2W(benchmark::State& state,
                              xnn_qd8_f32_qc2w_gemm_ukernel_fn gemm,
                              xnn_init_f32_minmax_params_fn init_params,
                              xnn_pack_qd8_qc2w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags = 0);

void GEMMBenchmark_QD8F16QC2W(benchmark::State& state,
                              xnn_qd8_f16_qc2w_gemm_ukernel_fn gemm,
                              xnn_init_f16_minmax_params_fn init_params,
                              xnn_pack_qd8_qc2w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags = 0);

void GEMMBenchmark_QD8F32QC4W(benchmark::State& state,
                              xnn_qd8_f32_qc4w_gemm_ukernel_fn gemm,
                              xnn_init_f32_qc4w_minmax_params_fn init_params,
                              xnn_pack_qs8_qc4w_gemm_fn pack, size_t mr,
                              size_t nr, size_t kr, size_t sr,
                              uint64_t arch_flags = 0);

void GEMMBenchmark_QP8F32QC2W(
    benchmark::State& state, xnn_qp8_f32_qc2w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags = 0);

void GEMMBenchmark_QP8F32QC4W(
    benchmark::State& state, xnn_qp8_f32_qc4w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_qc4w_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags = 0);

void GEMMBenchmark_QP8F32QC8W(
    benchmark::State& state, xnn_qp8_f32_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags = 0);

void GEMMBenchmark_QP8F32QB4W(
    benchmark::State& state, xnn_qp8_f32_qb4w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_qb4w_minmax_params_fn init_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags = 0);

void GEMMBenchmark_QU8(benchmark::State& state,
                       xnn_qu8_gemm_minmax_ukernel_fn gemm,
                       xnn_init_qu8_conv_minmax_params_fn init_params,
                       xnn_pack_qu8_gemm_fn pack, size_t mr, size_t nr,
                       size_t kr, size_t sr, uint64_t arch_flags = 0);

void GEMMBenchmark_F32(benchmark::State& state,
                       xnn_f32_gemm_minmax_ukernel_fn gemm,
                       xnn_init_f32_minmax_params_fn init_params,
                       xnn_pack_f32_gemm_fn pack, size_t mr, size_t nr,
                       size_t kr, size_t sr, uint64_t arch_flags = 0);

void GEMMBenchmark_F32(benchmark::State& state,
                       xnn_f32_gemm_minmax_ukernel_fn gemm,
                       xnn_init_f32_minmax_params_fn init_params, size_t mr,
                       size_t nr, size_t kr, size_t sr,
                       uint64_t arch_flags = 0);

void GEMMBenchmark_F16(benchmark::State& state,
                       xnn_f16_gemm_minmax_ukernel_fn gemm,
                       xnn_init_f16_minmax_params_fn init_params,
                       xnn_pack_f16_gemm_fn pack, size_t mr, size_t nr,
                       size_t kr, size_t sr, uint64_t arch_flags = 0);

void IGEMMBenchmark(benchmark::State& state,
                    xnn_f16_igemm_minmax_ukernel_fn igemm,
                    xnn_init_f16_minmax_params_fn init_params,
                    xnn_pack_f16_igemm_fn pack, size_t mr,
                    size_t nr, size_t kr, size_t sr, uint64_t arch_flags = 0);

typedef void (*xnn_x32_pack_lh_ukernel_fn)(size_t m, size_t k, size_t mr,
                                           size_t kr, size_t sr,
                                           size_t m_idx_start,
                                           const void* lhs,
                                           size_t lhs_stride,
                                           void* lhs_packed);

#if XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE
typedef void (*xnn_pqs8_qc8w_gemm_minmax_ukernel_fn)(
    size_t, size_t, size_t, const void*, const void*, void*, size_t, size_t,
    const union xnn_qs8_qc8w_conv_minmax_params*);

typedef void (*xnn_x8_pack_lh_ukernel_fn)(size_t m, size_t k, size_t mr,
                                          size_t kr, size_t sr,
                                          size_t m_idx_start,
                                          const void* lhs,
                                          size_t lhs_stride,
                                          void* lhs_packed);

void GEMMBenchmark_PQS8QC8W(
    benchmark::State& state, xnn_pqs8_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_qs8_qc8w_conv_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    xnn_x8_pack_lh_ukernel_fn pack_lh, xnn_pack_lh_size_fn pack_lh_size,
    xnn_pack_lh_offset_fn pack_lh_offset, ConstantOrFunction mr,
    ConstantOrFunction nr, size_t kr, size_t sr, ConstantOrFunction mr_packed,
    uint64_t arch_flags = 0);

inline void GEMMBenchmark_PQS8QC4W(
    benchmark::State& state, xnn_pqs8_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_qs8_qc8w_conv_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    xnn_x8_pack_lh_ukernel_fn pack_lh, xnn_pack_lh_size_fn pack_lh_size,
    xnn_pack_lh_offset_fn pack_lh_offset, ConstantOrFunction mr,
    ConstantOrFunction nr, size_t kr, size_t sr, ConstantOrFunction mr_packed,
    uint64_t arch_flags = 0) {
  GEMMBenchmark_PQS8QC8W(state, gemm, init_minmax_params, pack_weights,
                         packed_stride, pack_lh, pack_lh_size, pack_lh_offset,
                         mr, nr, kr, sr, mr_packed, arch_flags);
}
#endif  // XNN_ENABLE_KLEIDIAI || XNN_ENABLE_ARM_SME_ACLE

#if XNN_ENABLE_KLEIDIAI
void GEMMBenchmark_PQS8QC8W(
    benchmark::State& state, xnn_pqs8_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_qs8_qc8w_conv_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags = 0);

inline void GEMMBenchmark_PQS8QC4W(
    benchmark::State& state, xnn_pqs8_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_qs8_qc8w_conv_minmax_params_fn init_minmax_params,
    xnn_pack_weights_and_biases_fn pack_weights,
    xnn_packed_stride_weights_and_biases_fn packed_stride,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags = 0) {
  GEMMBenchmark_PQS8QC8W(state, gemm, init_minmax_params, pack_weights,
                         packed_stride, mr, nr, kr, sr, mr_packed, arch_flags);
}

typedef void (*xnn_x16_pack_lh_ukernel_fn)(size_t m, size_t k, size_t mr,
                                           size_t kr, size_t sr,
                                           size_t m_idx_start, const void* lhs,
                                           size_t lhs_stride, void* lhs_packed);

// The LHS is packed with `pack_lh`, which must produce the layout expected by
// `gemm` for `mr_packed`, `kr` and `sr`.
void GEMMBenchmark_PF32(benchmark::State& state,
                        xnn_pf32_gemm_minmax_ukernel_fn gemm,
                        xnn_init_f32_minmax_params_fn init_minmax_params,
                        xnn_pack_weights_and_biases_fn pack_weights,
                        xnn_packed_stride_weights_and_biases_fn packed_stride,
                        xnn_x32_pack_lh_ukernel_fn pack_lh,
                        xnn_pack_lh_size_fn pack_lh_size,
                        xnn_pack_lh_offset_fn pack_lh_offset,
                        ConstantOrFunction mr, ConstantOrFunction nr, size_t kr,
                        size_t sr, ConstantOrFunction mr_packed,
                        uint64_t arch_flags = 0);
// Packs the LHS with the KleidiAI `xnn_x16_pack_lh_*__neonsme(2)` functions.
void GEMMBenchmark_PF16(benchmark::State& state,
                        xnn_pf16_gemm_minmax_ukernel_fn gemm,
                        xnn_init_f16_minmax_params_fn init_minmax_params,
                        xnn_pack_weights_and_biases_fn pack_weights,
                        xnn_packed_stride_weights_and_biases_fn packed_stride,
                        ConstantOrFunction mr, ConstantOrFunction nr, size_t kr,
                        size_t sr, ConstantOrFunction mr_packed,
                        uint64_t arch_flags = 0);
// The LHS is packed with `pack_lh`, which must produce the layout expected by
// `gemm` for `mr_packed`, `kr` and `sr`.
void GEMMBenchmark_PF16(benchmark::State& state,
                        xnn_pf16_gemm_minmax_ukernel_fn gemm,
                        xnn_init_f16_minmax_params_fn init_minmax_params,
                        xnn_pack_weights_and_biases_fn pack_weights,
                        xnn_packed_stride_weights_and_biases_fn packed_stride,
                        xnn_x16_pack_lh_ukernel_fn pack_lh,
                        xnn_pack_lh_size_fn pack_lh_size,
                        xnn_pack_lh_offset_fn pack_lh_offset,
                        ConstantOrFunction mr, ConstantOrFunction nr, size_t kr,
                        size_t sr, ConstantOrFunction mr_packed,
                        uint64_t arch_flags = 0);
#endif  // XNN_ENABLE_KLEIDIAI

void GEMMBenchmark_PF32QC8W(
    benchmark::State& state, xnn_pf32_qc8w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_minmax_params_fn init_minmax_params,
    xnn_pack_f32_qs8w_gemm_fn pack, xnn_x32_pack_lh_ukernel_fn pack_lh,
    xnn_pack_lh_size_fn pack_lh_size, xnn_pack_lh_offset_fn pack_lh_offset,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags = 0);

void GEMMBenchmark_PF32QC4W(
    benchmark::State& state, xnn_pf32_qc4w_gemm_minmax_ukernel_fn gemm,
    xnn_init_f32_qc4w_minmax_params_fn init_minmax_params,
    xnn_pack_f32_qc4w_gemm_fn pack, xnn_x32_pack_lh_ukernel_fn pack_lh,
    xnn_pack_lh_size_fn pack_lh_size, xnn_pack_lh_offset_fn pack_lh_offset,
    ConstantOrFunction mr, ConstantOrFunction nr, size_t kr, size_t sr,
    ConstantOrFunction mr_packed, uint64_t arch_flags = 0);

#endif  // XNNPACK_BENCH_GEMM_BENCHMARK_H_
