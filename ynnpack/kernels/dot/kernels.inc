// clang-format off

#if !YNN_COMPILER_HAS_FEATURE(memory_sanitizer)
#ifdef YNN_ARCH_X86_AMXBF16
YNN_DOT_KERNEL(arch_flag::amxbf16, dot_bf16_bf16_fp32_16x64x32_16x16x2_amxbf16,
               16, 64, 32, 16, 16, 2,
               /*flags=*/0, bfloat16, bfloat16, float,
               cost_models.x86_amx_bf16)
YNN_DOT_KERNEL(arch_flag::amxbf16, dot_bf16_bf16_fp32_32x32x32_16x16x2_amxbf16,
               32, 32, 32, 16, 16, 2,
               /*flags=*/0, bfloat16, bfloat16, float,
               cost_models.x86_amx_bf16)
YNN_DOT_KERNEL(arch_flag::amxbf16, dot_bf16_bf16_fp32_32x48x32_16x16x2_amxbf16,
               32, 48, 32, 16, 16, 2,
               /*flags=*/0, bfloat16, bfloat16, float,
               cost_models.x86_amx_bf16)
#endif  // YNN_ARCH_X86_AMXBF16
#ifdef YNN_ARCH_X86_AMXFP16
YNN_DOT_KERNEL(arch_flag::amxfp16, dot_fp16_fp16_fp32_16x64x32_16x16x2_amxfp16,
               16, 64, 32, 16, 16, 2,
               /*flags=*/0, half, half, float,
               cost_models.x86_amx_fp16)
#endif  // YNN_ARCH_X86_AMXFP16
#ifdef YNN_ARCH_X86_AMXINT8
YNN_DOT_KERNEL(arch_flag::amxint8, dot_int8_int8_int32_16x64x64_16x16x4_amxint8,
               16, 64, 64, 16, 16, 4,
               dot_flag::consistent_arithmetic, int8_t, int8_t, int32_t,
               cost_models.x86_amx_int8)
YNN_DOT_KERNEL(arch_flag::amxint8, dot_int8_int8_int32_32x32x64_16x16x4_amxint8,
               32, 32, 64, 16, 16, 4,
               dot_flag::consistent_arithmetic, int8_t, int8_t, int32_t,
               cost_models.x86_amx_int8)
YNN_DOT_KERNEL(arch_flag::amxint8, dot_uint8_int8_int32_16x64x64_16x16x4_amxint8,
               16, 64, 64, 16, 16, 4,
               dot_flag::consistent_arithmetic, uint8_t, int8_t, int32_t,
               cost_models.x86_amx_uint8)
YNN_DOT_KERNEL(arch_flag::amxint8, dot_uint8_int8_int32_32x32x64_16x16x4_amxint8,
               32, 32, 64, 16, 16, 4,
               dot_flag::consistent_arithmetic, uint8_t, int8_t, int32_t,
               cost_models.x86_amx_uint8)
YNN_DOT_KERNEL(arch_flag::amxint8, dot_uint8_int4_int32_16x32x64_16x16x8_amxint8,
               16, 32, 64, 16, 16, 8,
               dot_flag::consistent_arithmetic, uint8_t, int4x2, int32_t,
               cost_models.x86_amx_uint8_int4)
YNN_DOT_KERNEL(arch_flag::amxint8, dot_uint8_int4_int32_32x32x64_16x16x8_amxint8,
               32, 32, 64, 16, 16, 8,
               dot_flag::consistent_arithmetic, uint8_t, int4x2, int32_t,
               cost_models.x86_amx_uint8_int4)
YNN_DOT_KERNEL(arch_flag::amxint8, dot_uint8_int2_int32_16x32x64_16x16x16_amxint8,
               16, 32, 64, 16, 16, 16,
               dot_flag::consistent_arithmetic, uint8_t, int2x4, int32_t,
               cost_models.x86_amx_uint8_int2)
YNN_DOT_KERNEL(arch_flag::amxint8, dot_uint8_int2_int32_32x32x64_16x16x16_amxint8,
               32, 32, 64, 16, 16, 16,
               dot_flag::consistent_arithmetic, uint8_t, int2x4, int32_t,
               cost_models.x86_amx_uint8_int2)
#endif  // YNN_ARCH_X86_AMXINT8
#ifdef YNN_ARCH_X86_ACE
YNN_DOT_KERNEL(arch_flag::ace, dot_int8_int8_int32_16x32x4_1x16x4_ace,
               16, 32, 4, 1, 16, 4,
               dot_flag::transpose_a | dot_flag::consistent_arithmetic,
               int8_t, int8_t, int32_t,
               cost_models.x86_ace_int8)
#endif  // YNN_ARCH_X86_ACE
#endif  // YNN_COMPILER_HAS_FEATURE(memory_sanitizer)

#ifdef YNN_ARCH_X86_AVX512VNNIGFNI
#include "ynnpack/kernels/dot/x86_avx512vnnigfni_uint8_int2_int32.inc"
#include "ynnpack/kernels/dot/x86_avx512vnnigfni_uint8_int4_int32.inc"
#endif  // YNN_ARCH_X86_AVX512VNNIGFNI
#ifdef YNN_ARCH_X86_AVX512VNNI
#include "ynnpack/kernels/dot/x86_avx512vnni_uint8_int2_int32.inc"
#include "ynnpack/kernels/dot/x86_avx512vnni_uint8_int4_int32.inc"
#include "ynnpack/kernels/dot/x86_avx512vnni_uint8_int8_int32.inc"
#include "ynnpack/kernels/dot/x86_avx512vnni_uint8_int8_int32_k16.inc"
#endif  // YNN_ARCH_X86_AVX512VNNI
#ifdef YNN_ARCH_X86_AVXVNNI
#include "ynnpack/kernels/dot/x86_avxvnni_uint8_int2_int32.inc"
#include "ynnpack/kernels/dot/x86_avxvnni_uint8_int4_int32.inc"
#include "ynnpack/kernels/dot/x86_avxvnni_uint8_int8_int32.inc"
#endif  // YNN_ARCH_X86_AVXVNNI
#ifdef YNN_ARCH_X86_AVX512BF16
#include "ynnpack/kernels/dot/x86_avx512bf16_bf16_bf16_fp32.inc"
#endif  // YNN_ARCH_X86_AVX512BF16
#ifdef YNN_ARCH_X86_AVX512
#include "ynnpack/kernels/dot/x86_avx512_bf16_bf16_fp32.inc"
#include "ynnpack/kernels/dot/x86_avx512_bf16_bf16_fp32_k1.inc"
#include "ynnpack/kernels/dot/x86_avx512_fp16_fp16_fp32.inc"
#include "ynnpack/kernels/dot/x86_avx512_fp32.inc"
#include "ynnpack/kernels/dot/x86_avx512_fp32_int8_fp32.inc"
#include "ynnpack/kernels/dot/x86_avx512_fp32_k2.inc"
#include "ynnpack/kernels/dot/x86_avx512_fp32_k4.inc"
#include "ynnpack/kernels/dot/x86_avx512_fp64.inc"
#include "ynnpack/kernels/dot/x86_avx512_int8_int8_int32_symmetric_b.inc"
#include "ynnpack/kernels/dot/x86_avx512_int8_int8_int32.inc"
#include "ynnpack/kernels/dot/x86_avx512_int8_int8_int32_k1.inc"
#include "ynnpack/kernels/dot/x86_avx512_int8_int8_int32_k16.inc"
#include "ynnpack/kernels/dot/x86_avx512_uint8_int2_int32.inc"
#include "ynnpack/kernels/dot/x86_avx512_uint8_int4_int32.inc"
#endif  // YNN_ARCH_X86_AVX512
#ifdef YNN_ARCH_X86_FMA3
#include "ynnpack/kernels/dot/x86_fma3_fp32.inc"
#include "ynnpack/kernels/dot/x86_fma3_fp64.inc"
#endif  // YNN_ARCH_X86_FMA3
#ifdef YNN_ARCH_X86_AVX2_FMA3
#include "ynnpack/kernels/dot/x86_avx2_fma3_bf16_bf16_fp32.inc"
#include "ynnpack/kernels/dot/x86_avx2_fma3_bf16_bf16_fp32_k1.inc"
#include "ynnpack/kernels/dot/x86_avx2_fma3_fp32_int8_fp32.inc"
#include "ynnpack/kernels/dot/x86_avx2_fma3_fp32_k8.inc"
#include "ynnpack/kernels/dot/x86_avx2_fma3_fp32_k2.inc"
#endif  // YNN_ARCH_X86_AVX2_FMA3
#ifdef YNN_ARCH_X86_AVX2
#include "ynnpack/kernels/dot/x86_avx2_int8_int8_int32_symmetric_b.inc"
#include "ynnpack/kernels/dot/x86_avx2_int8_int8_int32.inc"
#include "ynnpack/kernels/dot/x86_avx2_int8_int8_int32_k1.inc"
#include "ynnpack/kernels/dot/x86_avx2_uint8_int2_int32.inc"
#include "ynnpack/kernels/dot/x86_avx2_uint8_int4_int32.inc"
#include "ynnpack/kernels/dot/x86_avx2_fp32_k2.inc"
#endif  // YNN_ARCH_X86_AVX2
#ifdef YNN_ARCH_X86_AVX
#include "ynnpack/kernels/dot/x86_avx_fp32.inc"
#include "ynnpack/kernels/dot/x86_avx_fp64.inc"
#endif  // YNN_ARCH_X86_AVX
#ifdef YNN_ARCH_X86_F16C_FMA3
#include "ynnpack/kernels/dot/x86_f16c_fma3_fp16_fp16_fp32.inc"
#endif  // YNN_ARCH_X86_F16C_FMA3
#ifdef YNN_ARCH_X86_F16C
#include "ynnpack/kernels/dot/x86_f16c_fp16_fp16_fp32.inc"
#endif  // YNN_ARCH_X86_F16C
#ifdef YNN_ARCH_X86_SSE2
#include "ynnpack/kernels/dot/x86_sse2_fp32.inc"
#endif  // YNN_ARCH_X86_SSE2

#ifndef YNN_DISABLE_SME
#ifdef YNN_ARCH_ARM64_SME2
YNN_DOT_KERNEL(arch_flag::sme2, dot_fp32_sme2,
               sme_vl(float{}), 4 * sme_vl(float{}), 1, 1, sme_vl(float{}), 1,
               dot_flag::transpose_a | dot_flag::consistent_arithmetic,
               float, float, float,
               cost_models.arm64_sme2_fp32)
YNN_DOT_KERNEL(arch_flag::sme2, dot_bf16_bf16_fp32_sme2,
               sme_vl(float{}), 4 * sme_vl(float{}), 2, 1, sme_vl(float{}), 2,
               dot_flag::transpose_a,
               bfloat16, bfloat16, float,
               cost_models.arm64_sme2_bf16)
YNN_DOT_KERNEL(arch_flag::sme2, dot_fp16_fp16_fp32_sme2,
               sme_vl(float{}), 4 * sme_vl(float{}), 2, 1, sme_vl(float{}), 2,
               dot_flag::transpose_a,
               half, half, float,
               cost_models.arm64_sme2_fp16)
YNN_DOT_KERNEL(arch_flag::sme2, dot_int8_int8_int32_sme2,
               sme_vl(int32_t{}), 4 * sme_vl(int32_t{}), 4, 1, sme_vl(int32_t{}), 4,
               dot_flag::transpose_a | dot_flag::consistent_arithmetic,
               int8_t, int8_t, int32_t,
               cost_models.arm64_sme2_int8)
#endif  // YNN_ARCH_ARM64_SME2

#ifdef YNN_ARCH_ARM64_SME
YNN_DOT_KERNEL(arch_flag::sme, dot_fp32_sme,
               sme_vl(float{}), 4 * sme_vl(float{}), 1, 1, sme_vl(float{}), 1,
               dot_flag::transpose_a | dot_flag::consistent_arithmetic,
               float, float, float,
               cost_models.arm64_sme_fp32)
YNN_DOT_KERNEL(arch_flag::sme, dot_bf16_bf16_fp32_sme,
               sme_vl(float{}), 4 * sme_vl(float{}), 2, 1, sme_vl(float{}), 2,
               dot_flag::transpose_a,
               bfloat16, bfloat16, float,
               cost_models.arm64_sme_bf16)
YNN_DOT_KERNEL(arch_flag::sme, dot_fp16_fp16_fp32_sme,
               sme_vl(float{}), 4 * sme_vl(float{}), 2, 1, sme_vl(float{}), 2,
               dot_flag::transpose_a,
               half, half, float,
               cost_models.arm64_sme_fp16)
YNN_DOT_KERNEL(arch_flag::sme, dot_int8_int8_int32_sme,
               sme_vl(int32_t{}), 4 * sme_vl(int32_t{}), 4, 1, sme_vl(int32_t{}), 4,
               dot_flag::transpose_a | dot_flag::consistent_arithmetic,
               int8_t, int8_t, int32_t,
               cost_models.arm64_sme_int8)
YNN_DOT_KERNEL(arch_flag::sme, dot_int8_int4_int32_sme,
               sme_vl(int32_t{}), 4 * sme_vl(int32_t{}), 8, 1, sme_vl(int32_t{}), 8,
               dot_flag::transpose_a | dot_flag::consistent_arithmetic,
               int8_t, int4x2, int32_t,
               cost_models.arm64_sme_int4)
YNN_DOT_KERNEL(arch_flag::sme, dot_int8_int2_int32_sme,
               sme_vl(int32_t{}), 4 * sme_vl(int32_t{}), 16, 1, sme_vl(int32_t{}), 16,
               dot_flag::transpose_a | dot_flag::consistent_arithmetic,
               int8_t, int2x4, int32_t,
               cost_models.arm64_sme_int2)
#endif  // YNN_ARCH_ARM64_SME
#endif  // YNN_DISABLE_SME

#ifdef YNN_ARCH_ARM64_NEONFP8DOT4
#include "ynnpack/kernels/dot/arm64_neonfp8dot4_fp8_e5m2_fp8_e5m2_fp32.inc"
#include "ynnpack/kernels/dot/arm64_neonfp8dot4_fp8_e4m3_fp8_e4m3_fp32.inc"
#endif  // YNN_ARCH_ARM64_NEONFP8DOT4
#ifdef YNN_ARCH_ARM64_NEONI8MM
//
//#include "ynnpack/kernels/dot/arm64_neoni8mm_int8_int2_int32.inc"
#include "ynnpack/kernels/dot/arm64_neoni8mm_int8_int4_int32.inc"
#include "ynnpack/kernels/dot/arm64_neoni8mm_int8_int8_int32.inc"
#endif  // YNN_ARCH_ARM64_NEONI8MM
#ifdef YNN_ARCH_ARM_NEONBF16
#include "ynnpack/kernels/dot/arm_neonbf16_bf16_bf16_fp32_k4.inc"
#include "ynnpack/kernels/dot/arm_neonbf16_bf16_bf16_fp32_k2.inc"
#endif  // YNN_ARCH_ARM_NEONBF16
#ifdef YNN_ARCH_ARM64_SVE
#include "ynnpack/kernels/dot/arm64_sve_fp32_int8_fp32.inc"
#endif  // YNN_ARCH_ARM64_SVE
#ifdef YNN_ARCH_ARM64_NEON
#include "ynnpack/kernels/dot/arm64_neon_fp32.inc"
#include "ynnpack/kernels/dot/arm64_neon_fp32_int8_fp32.inc"
#include "ynnpack/kernels/dot/arm64_neon_fp64.inc"
#include "ynnpack/kernels/dot/arm64_neon_bf16_bf16_fp32.inc"
#endif  // YNN_ARCH_ARM64_NEON

#ifdef YNN_ARCH_ARM_NEONDOT
#include "ynnpack/kernels/dot/arm_neondot_int8_int2_int32.inc"
#include "ynnpack/kernels/dot/arm_neondot_int8_int4_int32.inc"
#include "ynnpack/kernels/dot/arm_neondot_int8_int8_int32.inc"
#endif  // YNN_ARCH_ARM_NEONDOT
#ifdef YNN_ARCH_ARM_NEON
#include "ynnpack/kernels/dot/arm_neon_int8_int8_int32.inc"
#endif  // YNN_ARCH_ARM_NEON

#ifdef YNN_ARCH_WASM_SIMD128
#include "ynnpack/kernels/dot/wasm_simd128_fp32.inc"
#include "ynnpack/kernels/dot/wasm_simd128_fp64.inc"
#include "ynnpack/kernels/dot/wasm_simd128_int8_int8_int32.inc"
#endif  // YNN_ARCH_WASM_SIMD128

#ifdef YNN_ARCH_HEXAGON_HVX
#include "ynnpack/kernels/dot/hexagon_hvx_fp32_32x1.inc"
#endif  // YNN_ARCH_HEXAGON_HVX

#if defined(YNN_ARCH_X86) || defined(YNN_ARCH_ARM64)
// On x86 and on ARM64, we consider kernels that use FMA to be consistent (and
// not ones that don't).
#define YNN_DOT_KERNEL_CONSISTENT_ARITHMETIC 0
#else
#define YNN_DOT_KERNEL_CONSISTENT_ARITHMETIC dot_flag::consistent_arithmetic
#endif


YNN_DOT_KERNEL(arch_flag::none, dot_fp32_1xNx1_1x1x1,
               1, 32, 1, 1, 1, 1,
               YNN_DOT_KERNEL_CONSISTENT_ARITHMETIC,
               float, float, float,
               dot_cost_avoid)
YNN_DOT_KERNEL(arch_flag::none, dot_fp32_int8_fp32_1xNx1_1x1x1,
               1, 32, 1, 1, 1, 1,
               YNN_DOT_KERNEL_CONSISTENT_ARITHMETIC,
               float, int8_t, float,
               dot_cost_avoid)
#ifdef YNN_ENABLE_FP64
YNN_DOT_KERNEL(arch_flag::none, dot_fp64_1xNx1_1x1x1,
               1, 32, 1, 1, 1, 1,
               YNN_DOT_KERNEL_CONSISTENT_ARITHMETIC,
               double, double, double,
               dot_cost_avoid)
#endif
YNN_DOT_KERNEL(arch_flag::none, dot_fp16_fp16_fp32_1xNx1_1x1x1,
               1, 32, 1, 1, 1, 1,
               dot_flag::consistent_arithmetic, half, half, float,
               dot_cost_avoid)
YNN_DOT_KERNEL(arch_flag::none, dot_bf16_bf16_fp32_1xNx1_1x1x1,
               1, 32, 1, 1, 1, 1,
               YNN_DOT_KERNEL_CONSISTENT_ARITHMETIC,
               bfloat16, bfloat16, float, dot_cost_avoid)
YNN_DOT_KERNEL(arch_flag::none, dot_int8_int8_int32_1xNx1_1x1x1,
               1, 32, 1, 1, 1, 1,
               dot_flag::consistent_arithmetic, int8_t, int8_t, int32_t,
               dot_cost_avoid)
YNN_DOT_KERNEL(arch_flag::none, dot_uint8_int8_int32_1xNx1_1x1x1,
               1, 32, 1, 1, 1, 1,
               dot_flag::consistent_arithmetic, uint8_t, int8_t, int32_t,
               dot_cost_avoid)
YNN_DOT_KERNEL(arch_flag::none, dot_int8_int4_int32_1xNx2_1x1x2,
               1, 32, 2, 1, 1, 2,
               dot_flag::consistent_arithmetic, int8_t, int4x2, int32_t,
               dot_cost_avoid)
YNN_DOT_KERNEL(arch_flag::none, dot_int8_int2_int32_1xNx4_1x1x4,
               1, 32, 4, 1, 1, 4,
               dot_flag::consistent_arithmetic, int8_t, int2x4, int32_t,
               dot_cost_avoid)
