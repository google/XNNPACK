// Copyright (c) Facebook, Inc. and its affiliates.
// All rights reserved.
//
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// clang-format off

#if defined(__ASSEMBLER__) && defined(__aarch64__) && defined(_WIN32)
// Windows ARM64 is excluded from the aarch64 defaults (CMakeLists.txt), so no
// -march flags reach the integrated assembler there. Declare the full feature
// union so the generated kernels assemble; kernels only emit written mnemonics,
// and runtime dispatch still gates execution on detected CPU features.
.arch armv8.2-a+fp16+dotprod+i8mm+bf16
#endif

#ifdef __wasm__
  .macro BEGIN_FUNCTION name
    .text
    .section    .text.\name,"",@
    .hidden     \name
    .globl      \name
    .type       \name,@function
    \name:
  .endm

  .macro END_FUNCTION name
    end_function
  .endm
#elif defined(__ELF__)
  .macro BEGIN_FUNCTION name
    .text
    .p2align 4
    .global \name
    .internal \name
    .type \name, %function
    \name:
#if defined(__aarch64__)
      bti c
#endif
  .endm

  .macro END_FUNCTION name
    .size \name, .-\name
  .endm
#elif defined(__MACH__)
  .macro BEGIN_FUNCTION name
    .text
    .p2align 4
    .global _\name
    .private_extern _\name
    _\name:
  .endm

  .macro END_FUNCTION name
  .endm
#elif defined(_WIN64)
  .macro BEGIN_FUNCTION name
    .text
    .p2align 4
    .global \name
    \name:
  .endm

  .macro END_FUNCTION name
  .endm
#elif defined(_WIN32)
  .macro BEGIN_FUNCTION name
    .text
    .p2align 4
    .global _\name
    _\name:
  .endm

  .macro END_FUNCTION name
  .endm
#endif

#ifdef __has_feature
#define XNN_HAS_FEATURE(feature) __has_feature(feature)
#else
#define XNN_HAS_FEATURE(feature) 0
#endif
