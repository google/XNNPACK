# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load("@bazel_skylib//:bzl_library.bzl", "bzl_library")
load("@bazel_skylib//lib:selects.bzl", "selects")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//ynnpack:build_defs.bzl", "define_build_option")

package(default_visibility = ["//ynnpack:__subpackages__"])

_COMPATIBLE_WITH = []

cc_library(
    name = "ynnpack_h",
    hdrs = ["include/ynnpack.h"],
    compatible_with = _COMPATIBLE_WITH,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "ynnpack",
    hdrs = ["include/ynnpack.h"],
    compatible_with = _COMPATIBLE_WITH,
    visibility = ["//visibility:public"],
    deps = [
        ":ynnpack_h",
        "//ynnpack/subgraph",  # buildcleaner: keep
    ],
)

bzl_library(
    name = "build_defs_bzl",
    srcs = ["build_defs.bzl"],
    visibility = ["//visibility:private"],
)

selects.config_setting_group(
    name = "arm64",
    match_any = [
        "@platforms//cpu:aarch64",
        "@platforms//cpu:arm64e",
        "@platforms//cpu:arm64_32",
    ],
)

selects.config_setting_group(
    name = "arm32",
    match_any = [
        "@platforms//cpu:aarch32",
        "@platforms//cpu:arm",
        "@platforms//cpu:armv7",
    ],
)

selects.config_setting_group(
    name = "arm",
    match_any = [
        ":arm32",
        ":arm64",
    ],
)

selects.config_setting_group(
    name = "x86",
    match_any = [
        "@platforms//cpu:x86_32",
        "@platforms//cpu:x86_64",
    ],
)

selects.config_setting_group(
    name = "riscv32",
    match_any = [
        "@platforms//cpu:riscv32",
    ],
)

selects.config_setting_group(
    name = "riscv64",
    match_any = [
        "@platforms//cpu:riscv64",
    ],
)

selects.config_setting_group(
    name = "riscv",
    match_any = [
        ":riscv32",
        ":riscv64",
    ],
)

# TODO(dsharlet): This doesn't actually do anything yet, it's just a placeholder for a proper
# toolchain configuration.
config_setting(
    name = "hexagon-clang",
    define_values = {"ynn_hexagon_clang": "true"},
)

selects.config_setting_group(
    name = "hexagon",
    match_any = [
        ":hexagon-clang",
    ],
)

selects.config_setting_group(
    name = "apple_clang",
    match_any = [
        "@platforms//os:ios",
        "@platforms//os:macos",
    ],
)

selects.config_setting_group(
    name = "not_apple",
    match_any = [
        "@platforms//os:linux",
        "@platforms//os:android",
        "@platforms//os:windows",
    ],
)

selects.config_setting_group(
    name = "msvc",
    match_any = [
        "@rules_cc//cc/compiler:clang-cl",
        "@rules_cc//cc/compiler:msvc-cl",
    ],
)

selects.config_setting_group(
    name = "wasm",
    match_any = [
        "@platforms//os:emscripten",
    ],
)

define_build_option(
    name = "ynn_enable_cpuinfo",
    default_any = [
        ":arm",
        ":x86",
        ":riscv",
    ],
)

define_build_option(
    name = "ynn_enable_fp64",
    default_any = [
        ":x86",
        ":arm64",
        ":riscv64",
    ],
)

define_build_option(
    name = "ynn_enable_arm_neon",
    default_all = [":arm"],
)

define_build_option(
    name = "ynn_enable_arm_neondot",
    default_all = [":ynn_enable_arm_neon"],
)

define_build_option(
    name = "ynn_enable_arm_neonfma",
    default_all = [":ynn_enable_arm_neon"],
)

define_build_option(
    name = "ynn_enable_arm_neonfp16",
    default_all = [":ynn_enable_arm_neon"],
)

define_build_option(
    name = "ynn_enable_arm_neonfp16arith",
    default_all = [":ynn_enable_arm_neon"],
)

define_build_option(
    name = "ynn_enable_arm_neonbf16",
    default_all = [":ynn_enable_arm_neon"],
)

define_build_option(
    name = "ynn_enable_arm64",
    default_all = [":arm64"],
)

define_build_option(
    name = "ynn_enable_arm64_neon",
    default_all = [":ynn_enable_arm64"],
)

define_build_option(
    name = "ynn_enable_arm64_neoni8mm",
    default_all = [":ynn_enable_arm64_neon"],
)

define_build_option(
    name = "ynn_enable_arm64_neonfp8",
    default_all = [],  # Waiting for better compiler support.
)

define_build_option(
    name = "ynn_enable_arm64_neonfp8dot4",
    default_all = [":ynn_enable_arm64_neonfp8"],
)

define_build_option(
    name = "ynn_enable_arm64_sme",
    default_all = [":ynn_enable_arm64"],
)

define_build_option(
    name = "ynn_enable_arm64_sme2",
    default_all = [":ynn_enable_arm64_sme"],
)

define_build_option(
    name = "ynn_enable_arm64_sve",
    default_all = [
        ":ynn_enable_arm64",
        # Apple's compilers appear to generate SVE code in *any* function, regardless of whether
        # the function actually uses it, which causes us to execute SVE code on non-apple targets.
        ":not_apple",
    ],
)

define_build_option(
    name = "ynn_enable_x86_sse",
    default_all = [":x86"],
)

define_build_option(
    name = "ynn_enable_x86_sse2",
    default_all = [":ynn_enable_x86_sse"],
)

define_build_option(
    name = "ynn_enable_x86_sse2_fma",
    default_all = [":ynn_enable_x86_sse2"],
)

define_build_option(
    name = "ynn_enable_x86_ssse3",
    default_all = [":ynn_enable_x86_sse"],
)

define_build_option(
    name = "ynn_enable_x86_sse41",
    default_all = [":ynn_enable_x86_sse"],
)

define_build_option(
    name = "ynn_enable_x86_avx",
    default_all = [":ynn_enable_x86_sse"],
)

define_build_option(
    name = "ynn_enable_x86_f16c",
    default_all = [":ynn_enable_x86_avx"],
)

define_build_option(
    name = "ynn_enable_x86_f16c_fma3",
    default_all = [
        ":ynn_enable_x86_f16c",
        ":ynn_enable_x86_fma3",
    ],
)

define_build_option(
    name = "ynn_enable_x86_avx2",
    default_all = [":ynn_enable_x86_avx"],
)

define_build_option(
    name = "ynn_enable_x86_fma3",
    default_all = [":ynn_enable_x86_avx"],
)

define_build_option(
    name = "ynn_enable_x86_avx2_fma3",
    default_all = [
        ":ynn_enable_x86_avx2",
        ":ynn_enable_x86_fma3",
    ],
)

define_build_option(
    name = "ynn_enable_x86_avxvnni",
    default_all = [":ynn_enable_x86_avx2"],
)

define_build_option(
    name = "ynn_enable_x86_avx512",
    default_all = [":ynn_enable_x86_avx"],
)

define_build_option(
    name = "ynn_enable_x86_avx512bf16",
    default_all = [
        ":ynn_enable_x86_avx512",
        # This hits internal compiler errors on MSVC on windows. "not_windows" is hard to express in
        # the build system, and I think linux is the only place we need this to work for now.
        "@platforms//os:linux",
    ],
)

define_build_option(
    name = "ynn_enable_x86_avx512fp16",
    default_all = [":ynn_enable_x86_avx512"],
)

define_build_option(
    name = "ynn_enable_x86_avx512vbmi",
    default_all = [":ynn_enable_x86_avx512"],
)

define_build_option(
    name = "ynn_enable_x86_avx512vnni",
    default_all = [":ynn_enable_x86_avx512"],
)

define_build_option(
    name = "ynn_enable_x86_avx512vnnigfni",
    default_all = [":ynn_enable_x86_avx512vnni"],
)

define_build_option(
    name = "ynn_enable_x86_amx",
    default_all = ["@platforms//cpu:x86_64"],
)

define_build_option(
    name = "ynn_enable_x86_amxbf16",
    default_all = [":ynn_enable_x86_amx"],
)

define_build_option(
    name = "ynn_enable_x86_amxfp16",
    default_all = [":ynn_enable_x86_amx"],
)

define_build_option(
    name = "ynn_enable_x86_amxint8",
    default_all = [":ynn_enable_x86_amx"],
)

config_setting(
    name = "xnnpack_enable_ace_true",
    define_values = {"xnnpack_enable_ace": "true"},
)

config_setting(
    name = "xnn_enable_ace_true",
    define_values = {"xnn_enable_ace": "true"},
)

selects.config_setting_group(
    name = "ace_flag_enabled",
    match_any = [
        ":xnnpack_enable_ace_true",
        ":xnn_enable_ace_true",
    ],
)

define_build_option(
    name = "ynn_enable_x86_ace",
    default_all = [
        ":ynn_enable_x86_amx",
        ":ace_flag_enabled",
    ],
)

define_build_option(
    name = "ynn_enable_riscv_rvv",
    default_all = [":riscv"],
)

define_build_option(
    name = "ynn_enable_riscv_zvfh",
    default_all = [":ynn_enable_riscv_rvv"],
)

define_build_option(
    name = "ynn_enable_hvx",
    default_all = [":hexagon"],
)

define_build_option(
    name = "ynn_enable_wasm_simd128",
    default_all = [":wasm"],
)

define_build_option(
    name = "ynn_enable_gnu_vector",
    default_all = [],
)
