# Copyright 2023 Google LLC
#
# Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

load(
    "//:build_defs.bzl",
    "xnnpack_binary",
    "xnnpack_cxx_library",
    "xnnpack_test_deps_for_library",
    "xnnpack_unit_test",
)

SUBGRAPH_TEST_DEPS = [
    ":quantization_helpers",
    ":runtime_flags",
    ":subgraph_tester",
    "//:buffer",
    "//:common",
    "//:datatype",
    "//:math",
    "//:node_type",
    "//:operator_utils",
    "//:reference_ukernels",
    "//:requantization",
    "//:subgraph_h",
    "//:XNNPACK",
    "//src/configs:hardware_config",
    "//test:replicable_random_device",
]

############################## Testing utilities ###############################

xnnpack_cxx_library(
    name = "runtime_flags",
    testonly = True,
    srcs = ["runtime-flags.cc"],
    hdrs = ["runtime-flags.h"],
    deps = xnnpack_test_deps_for_library(),
)

xnnpack_cxx_library(
    name = "stencil",
    hdrs = ["stencil.h"],
    deps = [
        "//:buffer",
        "//:math",
    ],
)

xnnpack_cxx_library(
    name = "quantization_helpers",
    testonly = True,
    hdrs = ["quantization-helpers.h"],
    deps = xnnpack_test_deps_for_library() + [
        "//:buffer",
        "//:common",
        "//:datatype",
        "//:microparams_h",
        "//:quantization",
        "//:xnnpack_h",
    ],
)

########################## Size tests for the library #########################

xnnpack_binary(
    name = "subgraph_size_test",
    srcs = ["subgraph-size.c"],
    deps = ["//:XNNPACK"],
)

########################### Unit tests for subgraph ###########################

xnnpack_cxx_library(
    name = "subgraph_tester",
    testonly = True,
    srcs = ["subgraph-tester.cc"],
    hdrs = ["subgraph-tester.h"],
    deps = xnnpack_test_deps_for_library() + [
        ":runtime_flags",
        "//:XNNPACK",
        "//:buffer",
        "//:datatype",
        "//:math",
        "//:subgraph_h",
        "//:xnnpack_h",
        "//test:replicable_random_device",
        "@pthreadpool",
    ],
)

xnnpack_cxx_library(
    name = "runtime_tester",
    testonly = True,
    hdrs = [
        "runtime-tester.h",
    ],
    deps = xnnpack_test_deps_for_library() + [
        ":runtime_flags",
        ":subgraph_tester",
        "//:subgraph_h",
        "//:xnnpack_h",
    ],
)

xnnpack_unit_test(
    name = "unary_test",
    srcs = ["unary.cc"],
    deps = SUBGRAPH_TEST_DEPS + ["//test:unary_ops"],
)

NO_YNNPACK = [
    "input_output",
    "static_resize_bilinear_2d",
]

[xnnpack_unit_test(
    name = "%s_test" % operator,
    srcs = [
        "%s.cc" % operator.replace("_", "-"),
    ],
    tags = ["no_ynnpack"] if operator in NO_YNNPACK else [],
    deps = SUBGRAPH_TEST_DEPS + ["//:subgraph"],
) for operator in [
    "binary",
    "broadcast",
    "concatenate",
    "copy",
    "depth_to_space_2d",
    "even_split",
    "input_output",
    "softmax",
    "space_to_depth_2d",
    "split_fuse",
    "static_constant_pad",
    "static_expand_dims",
    "static_reshape",
    "static_resize_bilinear_2d",
    "static_slice",
]]

xnnpack_unit_test(
    name = "rewrites_test",
    srcs = ["rewrites.cc"],
    tags = ["no_ynnpack"],
    deps = SUBGRAPH_TEST_DEPS + [
        "//:subgraph",
        "//src/configs:config_hdrs",
    ],
)

xnnpack_unit_test(
    name = "fp16_to_fp32_fallback_test",
    srcs = [
        "fp16-to-fp32-fallback.cc",
        "mock-allocator.h",
    ],
    tags = ["no_ynnpack"],
    deps = [
        "//:XNNPACK",
        "//:allocator",
        "//:common",
        "//:node_type",
        "//:operator_utils",
        "//:params",
        "//:subgraph",
        "//litert/tensor",
        "//litert/tensor:arithmetic",
        "//litert/tensor:buffer",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/xnnpack:arithmetic",
        "//litert/tensor/backends/xnnpack:conversion",
        "//litert/tensor/backends/xnnpack:graph",
        "//litert/tensor/utils:matchers_no_g3",
        "//src/configs:config_h",
        "//src/configs:hardware_config",
        "//src/subgraph/rewrites:cvt_to_fp32",
        "//test/subgraph/rewrites:subgraph_matcher",
    ],
)

xnnpack_unit_test(
    name = "bf16_to_fp32_fallback_test",
    srcs = ["bf16-to-fp32-fallback.cc"],
    tags = ["no_ynnpack"],
    deps = [
        "//:XNNPACK",
        "//:node_type",
        "//:operator_utils",
        "//:subgraph",
        "//litert/tensor",
        "//litert/tensor:arithmetic",
        "//litert/tensor:buffer",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/xnnpack:arithmetic",
        "//litert/tensor/backends/xnnpack:conversion",
        "//litert/tensor/backends/xnnpack:graph",
        "//litert/tensor/utils:matchers_no_g3",
        "//src/configs:hardware_config",
        "//src/subgraph/rewrites:cvt_to_fp32",
        "//test/subgraph/rewrites:subgraph_matcher",
    ],
)

xnnpack_unit_test(
    name = "workspace_test",
    srcs = ["workspace.cc"],
    tags = ["no_ynnpack"],
    deps = SUBGRAPH_TEST_DEPS + [
        "//:allocation_type",
        "//:operators",
        "//:subgraph",
    ],
)

xnnpack_unit_test(
    name = "argmax_pooling_2d_test",
    timeout = "moderate",
    srcs = ["argmax-pooling-2d.cc"],
    tags = ["no_ynnpack"],
    deps = SUBGRAPH_TEST_DEPS + [":stencil"],
)

xnnpack_unit_test(
    name = "average_pooling_2d_test",
    timeout = "moderate",
    srcs = ["average-pooling-2d.cc"],
    deps = SUBGRAPH_TEST_DEPS + [":stencil"],
)

xnnpack_unit_test(
    name = "batch_matrix_multiply_test",
    srcs = ["batch-matrix-multiply.cc"],
    shard_count = 5,
    deps = SUBGRAPH_TEST_DEPS + [
        "//:microparams_h",
        "//:quantization",
    ],
)

xnnpack_unit_test(
    name = "convolution_2d_test",
    srcs = ["convolution-2d.cc"],
    deps = SUBGRAPH_TEST_DEPS + [":stencil"] + select({
        "//ynnpack/xnnpack:use_ynnpack": [],
        "//conditions:default": [
            "//:operator_h",
            "//:operator_type",
            "//src/configs:config_h",
        ],
    }),
)

xnnpack_unit_test(
    name = "deconvolution_2d_test",
    srcs = ["deconvolution-2d.cc"],
    tags = ["no_ynnpack"],
    deps = SUBGRAPH_TEST_DEPS + [":stencil"] + select({
        "//ynnpack/xnnpack:use_ynnpack": [],
        "//conditions:default": [
            "//:microkernel_type",
            "//:operator_h",
            "//:operator_type",
        ],
    }),
)

xnnpack_unit_test(
    name = "depthwise_convolution_2d_test",
    srcs = ["depthwise-convolution-2d.cc"],
    deps = SUBGRAPH_TEST_DEPS + [":stencil"],
)

xnnpack_unit_test(
    name = "fully_connected_test",
    timeout = "moderate",
    srcs = ["fully-connected.cc"],
    deps = SUBGRAPH_TEST_DEPS + select({
        "//ynnpack/xnnpack:use_ynnpack": [],
        "//conditions:default": [
            "//:operator_h",
            "//src/configs:config_h",
        ],
    }),
)

xnnpack_unit_test(
    name = "max_pooling_2d_test",
    timeout = "moderate",
    srcs = ["max-pooling-2d.cc"],
    deps = SUBGRAPH_TEST_DEPS + [":stencil"],
)

xnnpack_unit_test(
    name = "pack_lh_test",
    srcs = ["pack-lh.cc"],
    tags = ["no_ynnpack"],
    deps = SUBGRAPH_TEST_DEPS + [
        "//:internal",
        "//:subgraph",
    ],
)

xnnpack_unit_test(
    name = "rope_test",
    timeout = "moderate",
    srcs = ["rope.cc"],
    deps = SUBGRAPH_TEST_DEPS,
)

xnnpack_unit_test(
    name = "static_reduce_test",
    srcs = ["static-reduce.cc"],
    shard_count = 5,
    deps = SUBGRAPH_TEST_DEPS + [":runtime_tester"],
)

xnnpack_unit_test(
    name = "static_transpose_test",
    timeout = "moderate",
    srcs = ["static-transpose.cc"],
    shard_count = 5,
    deps = SUBGRAPH_TEST_DEPS,
)

xnnpack_unit_test(
    name = "unpooling_2d_test",
    srcs = ["unpooling-2d.cc"],
    tags = ["no_ynnpack"],
    deps = SUBGRAPH_TEST_DEPS + [":stencil"],
)

xnnpack_unit_test(
    name = "fusion_test",
    srcs = [
        "fusion.cc",
    ],
    tags = ["no_ynnpack"],
    deps = [
        ":runtime_tester",
        ":subgraph_tester",
        "//:buffer",
        "//:common",
        "//:math",
        "//:node_type",
        "//:params",
        "//:subgraph_h",
        "//:xnnpack_h",
        "//src/configs:hardware_config",
        "//test:unary_ops",
    ],
)

############################### Misc unit tests ###############################

xnnpack_unit_test(
    name = "runtime_test",
    srcs = [
        "runtime.cc",
    ],
    tags = ["no_ynnpack"],
    deps = [
        ":runtime_tester",
    ],
)

xnnpack_unit_test(
    name = "subgraph_test",
    srcs = [
        "subgraph.cc",
    ],
    tags = ["no_ynnpack"],
    deps = [
        ":runtime_tester",
        ":subgraph_tester",
        "//:subgraph_h",
    ],
)

xnnpack_unit_test(
    name = "memory_planner_test",
    srcs = [
        "memory-planner.cc",
    ],
    tags = ["no_ynnpack"],
    deps = [
        ":runtime_flags",
        ":runtime_tester",
        ":subgraph_tester",
        "//:node_type",
        "//:subgraph",
        "//:subgraph_h",
        "//:xnnpack_h",
    ],
)

xnnpack_unit_test(
    name = "subgraph_nchw_test",
    srcs = ["subgraph-nchw.cc"],
    tags = ["no_ynnpack"],
    deps = [
        ":subgraph_tester",
        "//:node_type",
        "//:subgraph_h",
    ],
)

xnnpack_unit_test(
    name = "subgraph_fp16_test",
    srcs = [
        "mock-allocator.h",
        "subgraph-fp16.cc",
    ],
    tags = ["no_ynnpack"],
    deps = [
        ":runtime_flags",
        ":runtime_tester",
        ":subgraph_tester",
        "//:allocation_type",
        "//:allocator",
        "//:buffer",
        "//:internal",
        "//:math",
        "//:node_type",
        "//:operator_h",
        "//:params",
        "//:subgraph_h",
        "//:xnnpack_h",
        "//src/configs:hardware_config",
        "//src/subgraph/rewrites:cvt_to_fp32",
        "//test:replicable_random_device",
    ],
)

xnnpack_unit_test(
    name = "stencil_test",
    srcs = ["stencil.cc"],
    deps = [
        ":stencil",
        "//:buffer",
        "//:operator_utils",
        "//test:replicable_random_device",
    ],
)

xnnpack_unit_test(
    name = "planning_test",
    srcs = ["planning.cc"],
    tags = ["no_ynnpack"],
    deps = [
        "//:xnnpack_h",
        "//litert/tensor",
        "//litert/tensor:arithmetic",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/xnnpack:arithmetic",
        "//litert/tensor/backends/xnnpack:conversion",
        "//litert/tensor/backends/xnnpack:graph",
        "//litert/tensor/utils:matchers_no_g3",
    ],
)
