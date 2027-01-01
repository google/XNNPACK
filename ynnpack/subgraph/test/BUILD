# Copyright 2025 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//ynnpack:build_defs.bzl", "ynn_benchmark_deps", "ynn_binary_linkopts", "ynn_binary_malloc", "ynn_test_deps")

cc_library(
    name = "scheduler",
    testonly = True,
    srcs = ["scheduler.cc"],
    hdrs = ["scheduler.h"],
    visibility = ["//ynnpack:__subpackages__"],
    deps = [
        "//ynnpack:ynnpack_h",
        "@slinky//slinky/base:thread_pool_impl",
    ],
)

cc_library(
    name = "subgraph_builder",
    testonly = True,
    srcs = ["subgraph_builder.cc"],
    hdrs = ["subgraph_builder.h"],
    visibility = ["//ynnpack:__subpackages__"],
    deps = [
        ":scheduler",
        "//ynnpack",
        "//ynnpack/base",
        "//ynnpack/base/test:tensor",
    ],
)

cc_library(
    name = "matchers",
    testonly = True,
    hdrs = ["matchers.h"],
    deps = [
        "//ynnpack:ynnpack_h",
        "//ynnpack/base",
        "//ynnpack/subgraph",
        "@com_google_googletest//:gtest",  # no g3
    ],
)

cc_test(
    name = "slinky",
    srcs = ["slinky.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        "//ynnpack/subgraph",
        "@slinky//slinky/runtime",
    ] + ynn_test_deps(),
)

cc_test(
    name = "slinky_thread_pool",
    srcs = ["slinky_thread_pool.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":scheduler",
        "//ynnpack/subgraph:slinky_thread_pool",
    ] + ynn_test_deps(),
)

cc_test(
    name = "fold_constants",
    srcs = ["fold_constants.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":matchers",
        ":subgraph_builder",
        "//ynnpack:ynnpack_h",
        "//ynnpack/base",
        "//ynnpack/subgraph",
    ] + ynn_test_deps(),
)

cc_test(
    name = "invalidate_dead_values",
    srcs = ["invalidate_dead_values.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":matchers",
        ":subgraph_builder",
        "//ynnpack:ynnpack_h",
        "//ynnpack/base",
        "//ynnpack/subgraph",
    ] + ynn_test_deps(),
)

cc_test(
    name = "tensor",
    srcs = ["tensor.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":matchers",
        ":subgraph_builder",
        "//ynnpack:ynnpack_h",
        "//ynnpack/base",
        "//ynnpack/subgraph",
    ] + ynn_test_deps(),
)

TEST_DEPS = [
    ":matchers",
    ":subgraph_builder",
    ":scheduler",
    "//ynnpack",
    "//ynnpack/base",
    "//ynnpack/base/test:buffer",
    "//ynnpack/base/test:fuzz_test",
    "//ynnpack/base/test:random",
    "//ynnpack/base/test:tensor",
    "//ynnpack/base/test:util",
] + ynn_test_deps()

cc_test(
    name = "binary",
    srcs = ["binary.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + [
        "//ynnpack/kernels/binary:reference",
    ],
)

cc_test(
    name = "unary",
    srcs = ["unary.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + [
        "//ynnpack/kernels/unary:reference",
    ],
)

cc_test(
    name = "dot",
    srcs = ["dot.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    shard_count = 36,
    tags = ["nowasm"],  # b/525770952
    deps = TEST_DEPS + ["//ynnpack/kernels/dot"],
)

cc_test(
    name = "ragged_dot",
    srcs = ["ragged_dot.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    shard_count = 18,
    tags = ["nowasm"],  # b/525770952
    deps = TEST_DEPS,
)

cc_test(
    name = "dot_scheduling",
    srcs = ["dot_scheduling.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    tags = [
        "noemulator",
        "nowasm",  # b/525770952
    ],
    deps = TEST_DEPS + [
        "//ynnpack/subgraph",
        "@slinky//slinky/builder",
        "@slinky//slinky/runtime",
    ],
)

cc_test(
    name = "fusion",
    srcs = [
        "fusion_copy.cc",
        "fusion_lut.cc",
        "fusion_reduce.cc",
    ] + select({
        # This test assumes we can pattern match and use kernels, which are only guaranteed to exist
        # on x86, and the logic being tested is architecture independent.
        "//ynnpack:x86": ["fusion_arithmetic.cc"],
        "//conditions:default": [],
    }),
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + [
        "//ynnpack/kernels/binary",
        "//ynnpack/kernels/dequantize_dot",
        "//ynnpack/kernels/ternary",
        "//ynnpack/subgraph",
    ],
)

cc_test(
    name = "gelu",
    srcs = ["gelu.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + [
        "//ynnpack/subgraph",
    ],
)

cc_test(
    name = "subgraphs",
    srcs = ["subgraphs.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + ["//ynnpack/subgraph"],
)

cc_test(
    name = "eliminate_common_subgraphs",
    srcs = ["eliminate_common_subgraphs.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + ["//ynnpack/subgraph"],
)

cc_test(
    name = "dynamically_quantized_dot",
    srcs = ["dynamically_quantized_dot.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + ["//ynnpack/subgraph"],
)

[cc_test(
    name = name,
    srcs = [name + ".cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS,
) for name in [
    "concatenate",
    "copy",
    "dynamic_quantization",
    "broadcast_like",
    "errors",
    "even_split",
    "fuse_dim",
    "fuse_dims",
    "gather",
    "get_tensor_shape",
    "iota",
    "multiply_reduce",
    "reduce",
    "reduce_dot",
    "split_dim",
    "stack",
    "static_broadcast",
    "static_expand_dims",
    "static_pad",
    "static_reshape",
    "static_slice",
    "slice_like",
    "static_transpose",
    "stencil_copy",
    "polynomial",
    "partial_reduce_dot",
    "sub_byte_types",
]]

cc_test(
    name = "reduce_window",
    srcs = ["reduce_window.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + ["//ynnpack/subgraph"],
)

cc_test(
    name = "runtime",
    srcs = ["runtime.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + ["//ynnpack/subgraph"],
)

cc_test(
    name = "loop_fusion",
    srcs = ["loop_fusion.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + [
        "//ynnpack/subgraph",
        "@slinky//slinky/base",
        "@slinky//slinky/base:thread_pool",
        "@slinky//slinky/runtime",
    ],
)

cc_test(
    name = "utils",
    srcs = ["utils.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = TEST_DEPS + ["//ynnpack/subgraph"],
)

cc_test(
    name = "attention_bench",
    srcs = [
        "attention_bench.cc",
        "attention_graph.cc",
        "attention_graph.h",
    ],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    tags = [
        "manual",
        "notap",
    ],
    deps = [
        ":scheduler",
        "//ynnpack",
        "//ynnpack/base",
        "//ynnpack/composites",
    ] + ynn_benchmark_deps(),
)

cc_test(
    name = "dot_bench",
    srcs = ["dot_bench.cc"],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":scheduler",
        "//ynnpack",
        "//ynnpack/base",
        "//ynnpack/base/test:util",
        "@com_google_benchmark//:benchmark",
    ],
)

cc_test(
    name = "slinky_bench",
    srcs = ["slinky_bench.cc"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        "//ynnpack/subgraph",
        "@com_google_benchmark//:benchmark",
        "@slinky//slinky/runtime",
    ],
)

cc_test(
    name = "pi_bench",
    srcs = ["pi_bench.cc"],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":scheduler",
        "//ynnpack",
        "//ynnpack/base",
        "//ynnpack/subgraph",
    ] + ynn_benchmark_deps(),
)

cc_test(
    name = "gather_bench",
    srcs = ["gather_bench.cc"],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        "//ynnpack",
        "//ynnpack/base",
        "//ynnpack/base/test:buffer",
        "//ynnpack/base/test:random",
        "//ynnpack/base/test:tensor",
    ] + ynn_benchmark_deps(),
)

cc_test(
    name = "transpose_bench",
    srcs = ["transpose_bench.cc"],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":scheduler",
        "//ynnpack",
        "//ynnpack/base",
    ] + ynn_benchmark_deps(),
)

cc_test(
    name = "concatenated_mixed_dot_bench",
    srcs = ["concatenated_mixed_dot_bench.cc"],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    tags = ["noemulator"],
    deps = [
        ":scheduler",
        ":subgraph_builder",
        "//ynnpack",
        "//ynnpack/base",
        "//ynnpack/base/test:tensor",
    ] + ynn_benchmark_deps(),
)

cc_test(
    name = "reduce_bench",
    srcs = ["reduce_bench.cc"],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":scheduler",
        ":subgraph_builder",
        "//ynnpack",
        "//ynnpack/base",
        "//ynnpack/base/test:tensor",
        "//ynnpack/base/test:util",
    ] + ynn_benchmark_deps(),
)

cc_test(
    name = "multiply_reduce_bench",
    srcs = ["multiply_reduce_bench.cc"],
    args = ["--benchmark_min_time=1x"],
    linkopts = ynn_binary_linkopts(),
    malloc = ynn_binary_malloc(),
    deps = [
        ":scheduler",
        "//ynnpack",
        "//ynnpack/base",
    ] + ynn_benchmark_deps(),
)
