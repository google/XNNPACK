# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

py_library(
    name = "generator",
    srcs = [
        "arm.py",
        "compiler.py",
        "generator.py",
        "hexagon.py",
        "rules.py",
        "wasm.py",
        "x86.py",
    ],
    tags = [
        "manual",
        "notap",
    ],
    type_checking = False,
    visibility = [
        "//ynnpack/kernels/binary:__pkg__",
        "//ynnpack/kernels/ternary:__pkg__",
        "//ynnpack/kernels/unary:__pkg__",
    ],
)

py_test(
    name = "compiler_test",
    srcs = ["compiler_test.py"],
    tags = [
        "manual",
        "notap",
        "xnnpack_tap_main_only",
    ],
    type_checking = False,
    deps = [":generator"],
)
