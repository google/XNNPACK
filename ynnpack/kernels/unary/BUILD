# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_binary.bzl", "py_binary")
load("//ynnpack:build_defs.bzl", "ynn_benchmark_deps", "ynn_binary_linkopts", "ynn_binary_malloc", "ynn_cc_library", "ynn_generate_src_hdr", "ynn_kernel_copts", "ynn_test_deps")

_COMPATIBLE_WITH = []

py_binary(
    name = "generator",
    srcs = [
        "convert.py",
        "erf.py",
        "exp.py",
        "generator.py",
        "kernels.py",
        "log.py",
        "sigmoid.py",
        "tanh.py",
        "trig.py",
    ],
    tags = [
        "manual",
        "notap",
    ],
    deps = ["//ynnpack/kernels/elementwise:generator"],
)

ARCHS = [
    "x86_sse2",
    "x86_sse2_fma",
    "x86_sse41",
    "x86_avx",
    "x86_avx2",
    "x86_avx2_fma3",
    "x86_fma3",
    "x86_f16c",
    "x86_avx512",
    "x86_avx512bf16",
    "arm64_neon",
    "arm_neonfma",
    "arm_neon",
    "arm_neonbf16",
    "arm_neonfp16",
    "wasm_simd128",
    "hexagon_hvx",
]

[ynn_generate_src_hdr(
    name = arch,
    compatible_with = _COMPATIBLE_WITH,
    generator = ":generator",
    generator_args = [arch],
    output_hdr = arch + ".inc",
    output_src = arch + ".cc",
) for arch in ARCHS]

ynn_cc_library(
    name = "unary",
    srcs = ["unary.cc"],
    hdrs = [
        "kernels.inc",
        "riscv_rvv.inc",
        "unary.h",
    ] + [arch + ".inc" for arch in ARCHS],
    compatible_with = _COMPATIBLE_WITH,
    copts = ynn_kernel_copts(),
    per_arch_srcs = dict(
        {arch: [arch + ".cc"] for arch in ARCHS},
        riscv_rvv = ["riscv_rvv.cc"],
    ),
    visibility = ["//ynnpack:__subpackages__"],
    deps = [
        "//ynnpack:ynnpack_h",
        "//ynnpack/base",
        "//ynnpack/base:log",
        "//ynnpack/base/simd",
    ],
)

cc_library(
    name = "reference",
    testonly = True,
    srcs = ["reference.cc"],
    hdrs = ["reference.h"],
    visibility = ["//ynnpack:__subpackages__"],
    deps = [
        ":unary",
        "//ynnpack:ynnpack_h",
        "//ynnpack/base",
        "//ynnpack/base/test:tensor",
        "//ynnpack/base/test:util",
        "@com_google_googletest//:gtest",  # no g3
    ],
)

cc_test(
    name = "test",
    srcs = ["test.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":reference",
        ":unary",
        "//ynnpack:ynnpack_h",
        "//ynnpack/base",
        "//ynnpack/base/test:fuzz_test",
        "//ynnpack/base/test:random",
        "//ynnpack/base/test:tensor",
        "//ynnpack/base/test:util",
    ] + ynn_test_deps(),
)

cc_test(
    name = "bench",
    srcs = ["bench.cc"],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":unary",
        "//ynnpack/base",
        "//ynnpack/base/test:random",
        "//ynnpack/base/test:tensor",
    ] + ynn_benchmark_deps(),
)

cc_test(
    name = "consistent_arithmetic_test",
    srcs = ["consistent_arithmetic_test.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":unary",
        "//ynnpack:ynnpack_h",
        "//ynnpack/base",
        "//ynnpack/base/test:fuzz_test",
        "//ynnpack/base/test:random",
        "//ynnpack/base/test:tensor",
        "//ynnpack/base/test:util",
    ] + ynn_test_deps(),
)
