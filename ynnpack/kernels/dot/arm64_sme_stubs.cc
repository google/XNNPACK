// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// This file contains stubs of the AArch64 SME ABI support routines, defined in
// the AAPCS64.
// See:
// https://github.com/ARM-software/abi-aa/blob/main/aapcs64/aapcs64.rst#81sme-support-routines.
//
// We don't expect these to actually be called because we don't call SME
// functions from other SME functions (that we don't expect to inline).
// These functions are missing on some platforms, so to avoid linker problems,
// we define a fake implementation (that will crash if they actually get
// called).

// Apple's compiler-rt (Xcode 16.2+ / AppleClang 17+) ships private-external
// implementations of these four routines, and AppleClang < 17 disables YNNPACK
// SME via arm64_sme.h. Omit the stubs when targeting Apple with AppleClang so
// weak definitions do not shadow Apple's runtime routines.
#if !defined(__APPLE__) || !defined(__apple_build_version__)

#include <cstdint>
#include <cstdlib>

#include "ynnpack/base/base.h"

#if YNN_COMPILER_HAS_BUILTIN(__builtin_trap) || defined(__GNUC__)
#define YNN_SME_STUB_TRAP() __builtin_trap()
#else
#define YNN_SME_STUB_TRAP() std::abort()
#endif

typedef struct sme_state {
  int64_t x0;
  int64_t x1;
} sme_state_t;

extern "C" {

// Trap explicitly rather than using YNN_UNREACHABLE (__builtin_unreachable()),
// which emits 0-byte fall-through functions on ELF instead of crashing.
YNN_HIDDEN YNN_WEAK sme_state_t __arm_sme_state() { YNN_SME_STUB_TRAP(); }
YNN_HIDDEN YNN_WEAK void __arm_tpidr2_restore(void* blk) {
  YNN_SME_STUB_TRAP();
}
YNN_HIDDEN YNN_WEAK void __arm_tpidr2_save() { YNN_SME_STUB_TRAP(); }
YNN_HIDDEN YNN_WEAK void __arm_za_disable() { YNN_SME_STUB_TRAP(); }

}  // extern "C"

#undef YNN_SME_STUB_TRAP

#endif  // !defined(__APPLE__) || !defined(__apple_build_version__)
