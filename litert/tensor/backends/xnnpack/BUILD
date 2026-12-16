# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "graph",
    hdrs = ["graph.h"],
    deps = [
        ":utils",
        "//:XNNPACK",
        "//litert/tensor:arithmetic_graph",
        "//litert/tensor:buffer",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/common_nnpack:graph",
        "//litert/tensor/utils:macros",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/status",
    ],
)

cc_library(
    name = "utils",
    hdrs = ["utils.h"],
    deps = [
        "//:XNNPACK",
        "//litert/tensor/utils:macros",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:source_location",
    ],
)

cc_test(
    name = "utils_test",
    srcs = ["utils_test.cc"],
    deps = [
        ":utils",
        "//:XNNPACK",
        "//litert/tensor/utils:macros",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/types:source_location",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",  # gunit
    ],
)

cc_library(
    name = "arithmetic",
    srcs = ["arithmetic.cc"],
    hdrs = ["arithmetic.h"],
    deps = [
        ":conversion",
        ":utils",
        "//:XNNPACK",
        "//litert/tensor:arithmetic_graph",
        "//litert/tensor:buffer",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/common_nnpack:utils",
        "//litert/tensor/internal:graph",
        "//litert/tensor/internal:mixin",
        "//litert/tensor/internal:type_id",
        "//litert/tensor/utils:macros",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "dequantize",
    srcs = ["dequantize.cc"],
    hdrs = ["dequantize.h"],
    deps = [
        "//litert/tensor",
        "//litert/tensor:datatypes",
        "//litert/tensor/internal:graph",
        "//litert/tensor/utils:macros",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "dequantize_test",
    srcs = ["dequantize_test.cc"],
    deps = [
        ":dequantize",
        "//litert/tensor",
        "//litert/tensor:datatypes",
        "//litert/tensor/internal:graph",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",  # gunit
    ],
)

cc_library(
    name = "conversion",
    srcs = ["conversion.cc"],
    hdrs = ["conversion.h"],
    deps = [
        ":dequantize",
        ":graph",
        ":utils",
        "//:XNNPACK",
        "//litert/tensor",
        "//litert/tensor:arithmetic_graph",
        "//litert/tensor:buffer",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/common_nnpack:conversion",
        "//litert/tensor/backends/common_nnpack:graph",
        "//litert/tensor/internal:graph",
        "//litert/tensor/internal:graph_traversal",
        "//litert/tensor/internal:tensor_hash",
        "//litert/tensor/internal:type_id",
        "//litert/tensor/utils:macros",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/log:absl_log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:string_view",
        "@abseil-cpp//absl/synchronization",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "conversion_test",
    srcs = ["conversion_test.cc"],
    deps = [
        ":arithmetic",
        ":conversion",
        ":graph",
        "//:XNNPACK",
        "//litert/tensor",
        "//litert/tensor:arithmetic",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/common_nnpack:graph",
        "//litert/tensor/utils:matchers",
        "@abseil-cpp//absl/cleanup",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",  # gunit
    ],
)

cc_test(
    name = "xnnpack_conversion_numerical_test",
    srcs = ["xnnpack_conversion_numerical_test.cc"],
    deps = [
        ":arithmetic",
        ":conversion",
        "//:XNNPACK",
        "//litert/tensor",
        "//litert/tensor:arithmetic",
        "//litert/tensor:buffer",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/testing:numerical_test_suite",
        "//litert/tensor/runners/xnnpack:runner",
        "//litert/tensor/utils:macros",
        "//litert/tensor/utils:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",  # gunit
    ],
)

cc_test(
    name = "arithmetic_test",
    srcs = ["arithmetic_test.cc"],
    deps = [
        ":arithmetic",
        ":conversion",
        "//:XNNPACK",
        "//litert/tensor",
        "//litert/tensor:arithmetic",
        "//litert/tensor:buffer",
        "//litert/tensor:datatypes",
        "//litert/tensor/backends/common_nnpack:graph",
        "//litert/tensor/runners/xnnpack:runner",
        "//litert/tensor/utils:matchers",
        "@abseil-cpp//absl/status",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",  # gunit
    ],
)
