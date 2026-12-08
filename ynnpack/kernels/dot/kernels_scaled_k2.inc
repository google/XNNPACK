// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// Dot kernels with `dot_flag::scaled_k2`. These are separate from
// `kernels.inc`, because they need a `dot_scaled_k2_params` in their state,
// which the generic dot kernel tests and benchmarks don't provide.

// clang-format off

#ifdef YNN_ARCH_X86_AVX512VNNI
#include "ynnpack/kernels/dot/x86_avx512vnni_uint8_int4_fp32_k2scaled.inc"
#include "ynnpack/kernels/dot/x86_avx512vnni_uint8_int4_fp32_k2scaled_fp16.inc"
#endif  // YNN_ARCH_X86_AVX512VNNI
#ifdef YNN_ARCH_X86_AVXVNNI
#include "ynnpack/kernels/dot/x86_avxvnni_uint8_int4_fp32_k2scaled.inc"
#endif  // YNN_ARCH_X86_AVXVNNI
#ifdef YNN_ARCH_X86_AVX512
#include "ynnpack/kernels/dot/x86_avx512_uint8_int4_fp32_k2scaled.inc"
#include "ynnpack/kernels/dot/x86_avx512_uint8_int4_fp32_k2scaled_fp16.inc"
#include "ynnpack/kernels/dot/x86_avx512_int8_int8_fp32_k2scaled.inc"
#include "ynnpack/kernels/dot/x86_avx512_int8_int8_fp32_k2scaled_fp16.inc"
#endif  // YNN_ARCH_X86_AVX512
#ifdef YNN_ARCH_X86_AVX2
#include "ynnpack/kernels/dot/x86_avx2_uint8_int4_fp32_k2scaled.inc"
#include "ynnpack/kernels/dot/x86_avx2_uint8_int4_fp32_k2scaled_fp16.inc"
#include "ynnpack/kernels/dot/x86_avx2_int8_int8_fp32_k2scaled.inc"
#include "ynnpack/kernels/dot/x86_avx2_int8_int8_fp32_k2scaled_fp16.inc"
#endif  // YNN_ARCH_X86_AVX2
