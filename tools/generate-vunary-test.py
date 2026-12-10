#!/usr/bin/env python
# Copyright 2019 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import math
import os
import sys
import types
from typing import NamedTuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xngen
import xnncommon


parser = argparse.ArgumentParser(
    description="Vector unary operation microkernel test generator"
)
parser.add_argument(
    "-k",
    "--ukernel",
    required=True,
    help="Microkernel to generate",
)
parser.add_argument(
    "-o",
    "--output",
    metavar="FILE",
    required=True,
    help="Output (C++ source) file",
)
parser.set_defaults(defines=list())


class SpecialValues(NamedTuple):
    num_elements: int
    inputs: str
    expected_outputs: str
    tolerance_ulp: int

OP_TYPES = {
    "vabs": "Abs",
    "vapproxgelu": "ApproxGELU",
    "vclamp": "Clamp",
    "vcos": "Cosine",
    "velu": "ELU",
    "vexp": "Exp",
    "vgelu": "GELU",
    "vhswish": "HardSwish",
    "vlog": "Log",
    "vlrelu": "LeakyReLU",
    "vneg": "Negate",
    "vrndd": "RoundDown",
    "vrndne": "RoundToNearestEven",
    "vrndu": "RoundUp",
    "vrndz": "RoundTowardsZero",
    "vrsqrt": "ReciprocalSquareRoot",
    "vsigmoid": "Sigmoid",
    "vsin": "Sine",
    "vsqr": "Square",
    "vsqrt": "SquareRoot",
    "vtanh": "TanH",
}

PARAMS_TYPES = ["Clamp", "ELU", "LeakyReLU"]

SPECIAL_VALUES_BY_OP_TYPE_F32 = types.MappingProxyType({
    "SquareRoot": SpecialValues(
        num_elements=7,
        inputs="{0.0f, -0.0f, 1.0f, -1.0f, INFINITY, -INFINITY, NAN}",
        expected_outputs="{0.0f, -0.0f, 1.0f, NAN, INFINITY, NAN, NAN}",
        tolerance_ulp=1,
    ),
    "ReciprocalSquareRoot": SpecialValues(
        num_elements=3,
        inputs="{INFINITY, -INFINITY, NAN}",
        expected_outputs="{0, NAN, NAN}",
        tolerance_ulp=1,
    ),
    "TanH": SpecialValues(
        num_elements=7,
        inputs="{0.0f, -0.0f, 10.0f, -10.0f, INFINITY, -INFINITY, NAN}",
        expected_outputs="{0.0f, -0.0f, 1.0f, -1.0f, 1.0f, -1.0f, NAN}",
        # TODO: b/338934971 - This should be `1` ulp, but this fails on
        # `cmake-linux-riscv64-rvv` (but not on `cmake-linux-riscv64`).
        tolerance_ulp=3,
    ),
    "Log": SpecialValues(
        num_elements=4,
        inputs="{1.0f, -1.0f, 0.0f, -0.0f}",
        expected_outputs="{0.0f, NAN, -INFINITY, -INFINITY}",
        tolerance_ulp=1,
    ),
    "GELU": SpecialValues(
        num_elements=3,
        inputs="{-6.0f, 6.0f, 0.0f}",
        expected_outputs="{0.0f, 6.0f, 0.0f}",
        tolerance_ulp=1,
    ),
    "ApproxGELU": SpecialValues(
        num_elements=3,
        inputs="{-6.0f, 6.0f, 0.0f}",
        expected_outputs="{0.0f, 6.0f, 0.0f}",
        tolerance_ulp=1,
    ),
    "Exp": SpecialValues(
        num_elements=3,
        inputs="{0.0f, -1e3f, 1e3f}",
        expected_outputs="{1.0f, 0.0f, INFINITY}",
        tolerance_ulp=1,
    ),
    "Sine": SpecialValues(
        num_elements=3,
        inputs=f"{{0.0f, {-math.pi/2:.8e},  {math.pi/2:.8e}}}",
        expected_outputs="{0.0f, -1.0f, 1.0f}",
        tolerance_ulp=1,
    ),
    "Cosine": SpecialValues(
        num_elements=3,
        inputs=f"{{0.0f, {-math.pi:.8e},  {math.pi:.8e}}}",
        expected_outputs="{1.0f, -1.0f, -1.0f}",
        tolerance_ulp=1,
    ),
})


SPECIAL_VALUES_BY_OP_TYPE_F16 = types.MappingProxyType({
    "Log": SpecialValues(
        num_elements=4,
        inputs="{1.0f, -1.0f, 0.0f, -0.0f}",
        expected_outputs="{0.0f, NAN, -INFINITY, -INFINITY}",
        tolerance_ulp=1,
    ),
    "SquareRoot": SpecialValues(
        num_elements=7,
        inputs="{0.0f, -0.0f, 1.0f, -1.0f, INFINITY, -INFINITY, NAN}",
        expected_outputs="{0.0f, -0.0f, 1.0f, NAN, INFINITY, NAN, NAN}",
        tolerance_ulp=1,
    ),
})

SPECIAL_VALUES_BY_OP_TYPE_BF16 = types.MappingProxyType({
    "ReciprocalSquareRoot": SpecialValues(
        num_elements=6,
        inputs="{0.0f, -0.0f, -1.0f, INFINITY, -INFINITY, NAN}",
        expected_outputs="{INFINITY, -INFINITY, NAN, 0.0f, NAN, NAN}",
        tolerance_ulp=1,
    ),
    "Sigmoid": SpecialValues(
        num_elements=5,
        inputs="{0x1.FEp127f, -0x1.FEp127f, INFINITY, -INFINITY, NAN}",
        expected_outputs="{1.0f, 0.0f, 1.0f, 0.0f, NAN}",
        tolerance_ulp=1,
    ),
    "Square": SpecialValues(
        num_elements=5,
        inputs="{0.0f, -0.0f, INFINITY, -INFINITY, NAN}",
        expected_outputs="{0.0f, 0.0f, INFINITY, INFINITY, NAN}",
        tolerance_ulp=1,
    ),
})

TEST_TEMPLATE = """\
#define XNN_UKERNEL(arch_flags, ukernel, batch_tile, vector_tile, datatype, params_type, init_params)
  TEST(ukernel, batch_eq) { TestBatchEq<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
  TEST(ukernel, batch_div) { TestBatchDiv<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
  TEST(ukernel, batch_lt) { TestBatchLT<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
  TEST(ukernel, batch_gt) { TestBatchGT<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
  TEST(ukernel, inplace) { TestInPlace<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
$if OP_TYPE == "Exp":
  TEST(ukernel, propagates_nan) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    const size_t n = 3 * batch_tile * get_batch_scale<datatype>() - 1;
    const std::array<float, 4> values = {NAN, 0.0f, -NAN, 1.0f};
    xnnpack::Buffer<datatype> inputs(n, xnnpack::XnnExtraBytes);
    xnnpack::Buffer<datatype> outputs(n);
    for (size_t rotation = 0; rotation < values.size(); rotation++) {
      for (size_t i = 0; i < n; i++) {
        inputs[i] = values[(i + rotation) % values.size()];
      }
      ukernel(n * sizeof(datatype), inputs.data(), outputs.data(), nullptr);
      for (size_t i = 0; i < n; i++) {
        EXPECT_EQ(std::fpclassify(static_cast<float>(outputs[i])), (i + rotation) % 2 == 0 ? FP_NAN : FP_NORMAL)
            << "at " << i << ", rotation " << rotation;
      }
    }
  }
$if OP_TYPE == "Clamp":
  TEST(ukernel, clamp_min) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    const size_t batch_scale = get_batch_scale<datatype>();
    const size_t batch_size = batch_tile * batch_scale;
    for (int16_t min : {-128, -20, -1, 0, 1, 30, 127, 255}) {
      xnn_unary_params params;
      params.clamp.min = min;
      params.clamp.max = 255;
      VUnaryMicrokernelTester()
          .batch_size(batch_size)
          .Test<TestInfo, datatype, datatype>(ukernel, init_params, params);
    }
  }

  TEST(ukernel, clamp_max) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    const size_t batch_scale = get_batch_scale<datatype>();
    const size_t batch_size = batch_tile * batch_scale;
    for (int16_t max : {-127, -11, 0, 40, 127, 255}) {
      xnn_unary_params params;
      params.clamp.min = -128;
      params.clamp.max = max;
      VUnaryMicrokernelTester()
          .batch_size(batch_size)
          .Test<TestInfo, datatype, datatype>(ukernel, init_params, params);
    }
  }
$if OP_TYPE == "ELU":
  TEST(ukernel, alpha) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    const size_t batch_scale = get_batch_scale<datatype>();
    const size_t batch_size = batch_tile * batch_scale;
    for (float alpha : std::array<float, 2>({0.3f, 3.0f})) {
      xnn_unary_params params;
      params.elu.alpha = alpha;
      ${TESTER}()
        .batch_size(batch_size)
        .Test<TestInfo, datatype, datatype>(ukernel, init_params, params);
    }
  }
$if OP_TYPE == "LeakyReLU":
  TEST(ukernel, negative_slope) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    const size_t batch_scale = get_batch_scale<datatype>();
    const size_t batch_size = batch_tile * batch_scale;
    for (float negative_slope : {0.01f, 0.3f, 1.3f}) {
      xnn_unary_params params;
      params.leaky_relu.negative_slope = negative_slope;
      ${TESTER}()
        .batch_size(batch_size)
        .Test<TestInfo, datatype, datatype>(ukernel, init_params, params);
    }
  }
$if "q" in DATATYPE:
  TEST(ukernel, input_scale) { TestInputScale<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
  TEST(ukernel, output_scale) { TestOutputScale<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
  TEST(ukernel, input_zero_point) { TestInputZeroPoint<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
  TEST(ukernel, output_zero_point) { TestOutputZeroPoint<TestInfo, datatype, datatype>(arch_flags, batch_tile, ukernel, init_params); }
$if DATATYPE == "f32" and OP_TYPE in ("Sine", "Cosine"):
  TEST(ukernel, large_inputs_stay_in_range) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    const size_t n = 3 * batch_tile * get_batch_scale<datatype>() - 1;
    const std::array<float, 8> values = {1.0e5f, -1.0e8f, 1.0e10f, -1.0e10f, 1.0e15f, -1.0e20f, 1.0e30f, -3.4028235e38f};
    xnnpack::Buffer<datatype> inputs(n, xnnpack::XnnExtraBytes);
    xnnpack::Buffer<datatype> outputs(n);
    for (size_t i = 0; i < n; i++) {
      inputs[i] = values[i % values.size()];
    }
    ukernel(n * sizeof(datatype), inputs.data(), outputs.data(), nullptr);
    for (size_t i = 0; i < n; i++) {
      EXPECT_LE(std::abs(outputs[i]), 1.0f + 4 * std::numeric_limits<float>::epsilon())
          << "at " << i << ", x = " << inputs[i];
    }
  }
$if DATATYPE == "f32" and OP_TYPE in SPECIAL_VALUES_BY_OP_TYPE_F32:
  TEST(ukernel, special_values) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    VUnaryMicrokernelTester().Test<TestInfo, datatype, datatype>(ukernel, init_params,
      /*inputs=*/${SPECIAL_VALUES_BY_OP_TYPE_F32[OP_TYPE].inputs},
      /*outputs=*/${SPECIAL_VALUES_BY_OP_TYPE_F32[OP_TYPE].expected_outputs},
      /*tolerance_ulp=*/${SPECIAL_VALUES_BY_OP_TYPE_F32[OP_TYPE].tolerance_ulp});
  }
$if DATATYPE == "f16" and OP_TYPE in SPECIAL_VALUES_BY_OP_TYPE_F16:
  TEST(ukernel, special_values) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    VUnaryMicrokernelTester().Test<TestInfo, datatype, datatype>(ukernel, init_params,
      /*inputs=*/${SPECIAL_VALUES_BY_OP_TYPE_F16[OP_TYPE].inputs},
      /*outputs=*/${SPECIAL_VALUES_BY_OP_TYPE_F16[OP_TYPE].expected_outputs},
      /*tolerance_ulp=*/${SPECIAL_VALUES_BY_OP_TYPE_F16[OP_TYPE].tolerance_ulp});
  }
$if DATATYPE == "bf16" and OP_TYPE in SPECIAL_VALUES_BY_OP_TYPE_BF16:
  TEST(ukernel, special_values) {
    TEST_REQUIRES_ARCH_FLAGS(arch_flags);
    VUnaryMicrokernelTester().Test<TestInfo, datatype, datatype>(ukernel, init_params,
      /*inputs=*/${SPECIAL_VALUES_BY_OP_TYPE_BF16[OP_TYPE].inputs},
      /*outputs=*/${SPECIAL_VALUES_BY_OP_TYPE_BF16[OP_TYPE].expected_outputs},
      /*tolerance_ulp=*/${SPECIAL_VALUES_BY_OP_TYPE_BF16[OP_TYPE].tolerance_ulp});
  }
"""


def main(args):
  options = parser.parse_args(args)

  parts = options.ukernel.split("-")
  datatype = parts[-2]
  op = parts[-1]
  op_type = OP_TYPES[op]

  tester = "VUnaryMicrokernelTester"
  tester_header = "vunary-microkernel-tester.h"
  op_header = "vunary.h"
  tests = """\
// clang-format off
// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// Auto-generated file. Do not edit!
//   Microkernel: {microkernel}
//   Generator: {generator}


#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <limits>

#include <gtest/gtest.h>
#include "include/xnnpack.h"{extra_includes}
#include "src/xnnpack/common.h"
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/microparams.h"
#include "src/xnnpack/{op_header}"
#include "test/next_prime.h"
#include "test/unary-ops.h"
#include "test/{tester_header}"

""".format(
      microkernel=options.ukernel,
      extra_includes='\n#include "src/xnnpack/buffer.h"' if op_type == "Exp" or (datatype == "f32" and op_type in ("Sine", "Cosine")) else "",
      generator=sys.argv[0],
      op_header=op_header,
      tester_header=tester_header,
  )

  test_args = ["ukernel", "init_params"]

  tests += """\
using TestInfo = {op_type};

""".format(op_type=op_type)

  tests += "#define XNN_QUANTIZED(T) xnnpack::quantized<T>\n"
  tests += xnncommon.make_multiline_macro(
      xngen.preprocess(
          TEST_TEMPLATE,
          {
              "TESTER": tester,
              "TEST_ARGS": test_args,
              "DATATYPE": datatype,
              "OP_TYPE": op_type,
              "OP_NAME": op,
              "SPECIAL_VALUES_BY_OP_TYPE_F32": SPECIAL_VALUES_BY_OP_TYPE_F32,
              "SPECIAL_VALUES_BY_OP_TYPE_F16": SPECIAL_VALUES_BY_OP_TYPE_F16,
              "SPECIAL_VALUES_BY_OP_TYPE_BF16": SPECIAL_VALUES_BY_OP_TYPE_BF16,
          },
      )
  )

  folder = options.ukernel
  if "rnd" in folder:
    folder = folder[0:8]

  tests += (
      f'#include "src/{folder}/{options.ukernel}.inc"\n'
  )
  tests += "#undef XNN_UKERNEL\n"
  tests += "#undef XNN_QUANTIZED\n"

  xnncommon.overwrite_if_changed(options.output, tests)


if __name__ == "__main__":
  main(sys.argv[1:])
