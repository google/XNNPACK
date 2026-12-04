// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include "ynnpack/base/arch.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "ynnpack/base/base.h"

#ifdef YNN_ENABLE_CPUINFO
#include "ynnpack/base/log.h"
#include <cpuinfo.h>
#endif

namespace ynn {

#if defined(YNN_ARCH_X86_64) && defined(__linux__) && !defined(CHROMIUM)
#include <sys/syscall.h>
#include <sys/types.h>

#define XFEATURE_XTILEDATA 18
#define ARCH_REQ_XCOMP_PERM 0x1023

ssize_t ynn_syscall(size_t rax, size_t rdi, size_t rsi, size_t rdx) {
  __asm("syscall"
        : "+a"(rax)
        : "D"(rdi), "S"(rsi), "d"(rdx)
        : "rcx", "r11", "memory");
  return rax;
}

bool can_use_amx_tile() {
  return ynn_syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA,
                     0) == 0;
}

#else
bool can_use_amx_tile() { return false; }
#endif

uint64_t get_supported_arch_flags() {
  static uint64_t flags = []() -> uint64_t {
    uint64_t result = 0;
#ifdef YNN_ENABLE_CPUINFO
    if (!cpuinfo_initialize()) {
      YNN_LOG_WARNING() << "Failed to initialize cpuinfo";
      return 0;
    }

#ifdef YNN_ARCH_X86
    result |= arch_flag::sse2;
    result |= arch_flag::sse2_fma;
    if (cpuinfo_has_x86_ssse3()) result |= arch_flag::ssse3;
    if (cpuinfo_has_x86_sse4_1()) result |= arch_flag::sse41;
    if (cpuinfo_has_x86_avx()) result |= arch_flag::avx;
    if (cpuinfo_has_x86_f16c()) result |= arch_flag::f16c;
    if (cpuinfo_has_x86_avx2()) result |= arch_flag::avx2;
    if (cpuinfo_has_x86_fma3()) result |= arch_flag::fma3;
    if (cpuinfo_has_x86_avx512f()) result |= arch_flag::avx512f;
    if (cpuinfo_has_x86_avx512bw()) result |= arch_flag::avx512bw;
    if (cpuinfo_has_x86_avx512vl()) result |= arch_flag::avx512vl;
    if (cpuinfo_has_x86_avx512dq()) result |= arch_flag::avx512dq;
    if (cpuinfo_has_x86_avx512bf16()) result |= arch_flag::avx512bf16;
    if (cpuinfo_has_x86_avx512fp16()) result |= arch_flag::avx512fp16;
    if (cpuinfo_has_x86_avx512vbmi()) result |= arch_flag::avx512vbmi;
    if (cpuinfo_has_x86_avx512vnni()) {
      result |= arch_flag::avx512vnni;
      if (cpuinfo_has_x86_gfni()) result |= arch_flag::avx512vnnigfni;
    }
    if (cpuinfo_has_x86_avxvnni() && cpuinfo_has_x86_gfni()) {
      result |= arch_flag::avxvnni;
    }
    if (cpuinfo_has_x86_amx_tile() && can_use_amx_tile()) {
      if (cpuinfo_has_x86_amx_bf16()) result |= arch_flag::amxbf16;
      if (cpuinfo_has_x86_amx_fp16()) result |= arch_flag::amxfp16;
      if (cpuinfo_has_x86_amx_int8() && cpuinfo_has_x86_gfni()) {
        result |= arch_flag::amxint8;
      }
#ifdef YNN_ENABLE_X86_ACE
      if (cpuinfo_has_x86_avx10_2() && cpuinfo_has_x86_ace()) {
        result |= arch_flag::ace;
      }
#endif
    }
#endif  // YNN_ARCH_X86
#ifdef YNN_ARCH_ARM
    if (cpuinfo_has_arm_neon()) result |= arch_flag::neon;
    if (cpuinfo_has_arm_neon_fma()) result |= arch_flag::neonfma;
    if (cpuinfo_has_arm_neon_dot()) result |= arch_flag::neondot;
    if (cpuinfo_has_arm_neon_fp16()) result |= arch_flag::neonfp16;
    if (cpuinfo_has_arm_neon_fp16_arith()) result |= arch_flag::neonfp16arith;
    if (cpuinfo_has_arm_neon_bf16()) result |= arch_flag::neonbf16;
    if (cpuinfo_has_arm_i8mm()) result |= arch_flag::neoni8mm;
    if (cpuinfo_has_arm_fp8()) result |= arch_flag::neonfp8;
    if (cpuinfo_has_arm_neon_f8dot4()) result |= arch_flag::neonfp8dot4;
#if !YNN_COMPILER_HAS_FEATURE(memory_sanitizer)
    // msan (understandably) does not support SVE/SME (b/494230133).
    // TODO(b/581442477): Remove once
    // https://github.com/pytorch/cpuinfo/issues/442 is fixed and smelen is
    // implemented for Windows ARM.
    if (cpuinfo_has_arm_sme() && cpuinfo_get_max_arm_sme_length() > 0) {
      result |= arch_flag::sme;
      if (cpuinfo_has_arm_sme2()) result |= arch_flag::sme2;
    }
    if (cpuinfo_has_arm_sve()) result |= arch_flag::sve;
#endif  //  YNN_COMPILER_HAS_FEATURE(memory_sanitizer)
#endif  // YNN_ARCH_ARM
#ifdef YNN_ARCH_RISCV
    if (cpuinfo_has_riscv_v()) {
      result |= arch_flag::rvv;
      if (cpuinfo_has_riscv_zvfh()) result |= arch_flag::zvfh;
    }
#endif  // YNN_ARCH_RISCV
#endif  // YNN_ENABLE_CPUINFO
#ifdef YNN_ARCH_HEXAGON
    result |= arch_flag::hvx;
#endif  // YNN_ARCH_HEXAGON
#ifdef YNN_ARCH_WASM
    result |= arch_flag::simd128;
#endif  // YNN_ARCH_WASM
    return result;
  }();
  return flags;
}

#ifdef YNN_ENABLE_CPUINFO
size_t get_cache_size_per_core(const cpuinfo_cache* cache) {
  if (!cache || cache->size == 0) {
    return 0;
  }
  const uint32_t processors = std::max<uint32_t>(1, cache->processor_count);
  const cpuinfo_processor* proc = cpuinfo_get_processor(cache->processor_start);
  const uint32_t threads_per_core =
      (proc && proc->core) ? std::max<uint32_t>(1, proc->core->processor_count)
                           : 1;
  const uint32_t cores_sharing =
      std::max<uint32_t>(1, processors / threads_per_core);
  return cache->size / cores_sharing;
}

struct cache_level_sizes {
  // Smallest per-core cache size, in bytes (0 if unknown).
  size_t per_core = 0;
  // Smallest undivided cache size, in bytes (0 if unknown).
  size_t total = 0;
};

// Returns the smallest sizes among the `count` caches of one cache level.
// Heterogeneous CPUs have different caches per core cluster, and tiles sized
// once must fit the cores with the smallest caches.
cache_level_sizes get_min_cache_sizes(const cpuinfo_cache* caches,
                                      uint32_t count) {
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  cache_level_sizes result = {kMax, kMax};
  for (uint32_t i = 0; caches && i < count; ++i) {
    const size_t per_core = get_cache_size_per_core(&caches[i]);
    if (per_core == 0) continue;
    result.per_core = std::min(result.per_core, per_core);
    result.total = std::min<size_t>(result.total, caches[i].size);
  }
  return result.per_core == kMax ? cache_level_sizes{} : result;
}
#endif  // YNN_ENABLE_CPUINFO

std::array<size_t, 3> get_cache_sizes() {
  static const std::array<size_t, 3> sizes = []() {
    // Unlike L1 and L2, many CPUs (e.g., mobile SoCs) do not have an L3 cache,
    // or cpuinfo is disabled/unable to detect it. Default L3 to 0 so callers
    // know no L3 cache is available and can skip L3-level tiling.
    std::array<size_t, 3> result = {32 * 1024, 512 * 1024, 0};
#ifdef YNN_ENABLE_CPUINFO
    if (cpuinfo_initialize()) {
      const cache_level_sizes l1 = get_min_cache_sizes(
          cpuinfo_get_l1d_caches(), cpuinfo_get_l1d_caches_count());
      const cache_level_sizes l2 = get_min_cache_sizes(
          cpuinfo_get_l2_caches(), cpuinfo_get_l2_caches_count());
      const cache_level_sizes l3 = get_min_cache_sizes(
          cpuinfo_get_l3_caches(), cpuinfo_get_l3_caches_count());
      if (l1.per_core > 0) result[0] = l1.per_core;
      if (l2.per_core > result[0]) {
        result[1] = l2.per_core;
      } else if (l2.total > result[0]) {
        // Containerized or missing sysfs on ARM servers can report all cores on
        // the socket as sharing a private per-core L2 cache, dividing a 1-2 MiB
        // private L2 below L1. Use the undivided L2 size.
        result[1] = l2.total;
      }
      if (l3.per_core > 0) result[2] = l3.per_core;
    }
#endif  // YNN_ENABLE_CPUINFO
    return result;
  }();
  return sizes;
}

}  // namespace ynn
