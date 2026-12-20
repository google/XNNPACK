// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"  // IWYU pragma: keep
#include "src/xnnpack/hardware-config.h"  // IWYU pragma: keep
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"  // IWYU pragma: keep
#include "src/xnnpack/reduce.h"  // IWYU pragma: keep
#include "test/replicable_random_device.h"

template <typename Output>
using Scale =
    std::conditional_t<std::is_same_v<Output, xnn_float16>, xnn_float16, float>;

class Tester {
 public:
  Tester& batch_size(size_t size) {
    batch_size_ = size;
    return *this;
  }
  size_t batch_size() const { return batch_size_; }

  Tester& scale(float scale) {
    scale_ = scale;
    return *this;
  }
  float scale() const { return scale_; }

  // Fill the input with random values, or with the min or max of the type.
  enum class InputFill { kRandom, kMin, kMax };
  Tester& input_fill(InputFill fill) {
    input_fill_ = fill;
    return *this;
  }
  InputFill input_fill() const { return input_fill_; }

  template <typename Input, typename Output, typename Params,
            typename UKernelFn>
  void Test(UKernelFn ukernel,
            size_t (*init_params)(Params*, Scale<Output>)) const {
    xnnpack::ReplicableRandomDevice rng;
    xnnpack::Buffer<Input> input(batch_size(), xnnpack::XnnExtraBytes);

    const float max_abs_value = 10.0f;
    xnnpack::DatatypeGenerator<Input> input_gen(-max_abs_value, max_abs_value);
    switch (input_fill()) {
      case InputFill::kRandom:
        std::generate_n(input.data(), input.size(),
                        [&]() { return input_gen(rng); });
        break;
      case InputFill::kMin:
        std::fill_n(input.data(), input.size(),
                    xnnpack::NumericLimits<Input>::min());
        break;
      case InputFill::kMax:
        std::fill_n(input.data(), input.size(),
                    xnnpack::NumericLimits<Input>::max());
        break;
    }

    xnnpack::DatatypeGenerator<Output> output_gen(-max_abs_value,
                                                  max_abs_value);
    Output output = output_gen(rng);

    float expected = 0.0f;
    for (size_t i = 0; i < batch_size(); ++i) {
      expected += input[i];
    }

    // Note accumulation with output happens after scale.
    const float scale = init_params ? this->scale() : 1.0f;
    expected *= scale;
    expected += output;

    Params params;
    if (init_params) {
      init_params(&params, scale);
    }

    ukernel(batch_size() * sizeof(Input), input.data(), &output, &params);

    const float tolerance = batch_size() * max_abs_value * scale * 2.0f *
                            xnnpack::NumericLimits<Output>::epsilon();
    ASSERT_NEAR(expected, output, tolerance);
  }

  void Test(void (*kernel)(const Tester&)) const { kernel(*this); }

 private:
  size_t batch_size_;
  float scale_ = 1.0f;
  InputFill input_fill_ = InputFill::kRandom;
};

struct KernelInfo {
  const char* name;
  uint64_t arch_flags;
  void (*kernel)(const Tester&);
  size_t batch_tile;
  bool vector_tile;
  size_t elem_size;
};

KernelInfo kernels[] = {
#define XNN_UKERNEL(arch_flags, ukernel, batch_tile, vector_tile, datatype_in, \
                    datatype_out, params_type, init_params)                    \
  {#ukernel,                                                                   \
   arch_flags,                                                                 \
   [](const Tester& tester) {                                                  \
     tester.Test<datatype_in, datatype_out, params_type>(ukernel,              \
                                                         init_params);         \
   },                                                                          \
   batch_tile,                                                                 \
   vector_tile,                                                                \
   sizeof(datatype_in)},
#include "src/f16-f32acc-rsum/f16-f32acc-rsum.inc"
#include "src/f16-rsum/f16-rsum.inc"
#include "src/f32-rsum/f32-rsum.inc"
#include "src/qs8-rsum/qs8-rsum.inc"
#include "src/qu8-rsum/qu8-rsum.inc"
#undef XNN_UKERNEL
};

class Test : public testing::TestWithParam<KernelInfo> {};

INSTANTIATE_TEST_SUITE_P(
    rsum, Test, testing::ValuesIn(kernels),
    [](const testing::TestParamInfo<Test::ParamType>& info) {
      return info.param.name;
    });

TEST_P(Test, batch_eq) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  Tester()
      .batch_size(batch_tile * get_batch_scale(param.elem_size))
      .Test(param.kernel);
}

TEST_P(Test, batch_div) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  for (size_t batch_size = batch_tile; batch_size < batch_tile * 5;
       batch_size += batch_tile) {
    Tester().batch_size(batch_size).Test(param.kernel);
  }
}

TEST_P(Test, batch_lt) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  for (size_t batch_size = 1; batch_size < batch_tile; batch_size++) {
    Tester().batch_size(batch_size).Test(param.kernel);
  }
}

TEST_P(Test, batch_gt) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  for (size_t batch_size = batch_tile + 1; batch_size < batch_tile * 2;
       batch_size++) {
    Tester().batch_size(batch_size).Test(param.kernel);
  }
}

TEST_P(Test, scale) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  for (float scale = 0.3f; scale < 5.0f; scale *= 3.0f) {
    Tester().batch_size(2).scale(scale).Test(param.kernel);
  }
}

TEST_P(Test, overflow_accumulator) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  Tester().batch_size(128).Test(param.kernel);
}

TEST_P(Test, overflow_int16_accumulator) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  if (param.elem_size != 1) {
    GTEST_SKIP() << "Only 8-bit kernels accumulate in int16";
  }
  const size_t batch_sizes[] = {8191, 16384, 16384 + 17, 65536 + 17};
  for (size_t batch_size : batch_sizes) {
    Tester()
        .batch_size(batch_size)
        .input_fill(Tester::InputFill::kMin)
        .Test(param.kernel);
    Tester()
        .batch_size(batch_size)
        .input_fill(Tester::InputFill::kMax)
        .Test(param.kernel);
  }
}
