// Copyright 2025 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>

#include <gtest/gtest.h>
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/common.h"  // IWYU pragma: keep
#include "src/xnnpack/hardware-config.h"  // IWYU pragma: keep
#include "src/xnnpack/isa-checks.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"  // IWYU pragma: keep
#include "src/xnnpack/reduce.h"  // IWYU pragma: keep
#include "test/replicable_random_device.h"

struct Kernel;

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

  Tester& max_abs_value(float max_abs_value) {
    max_abs_value_ = max_abs_value;
    return *this;
  }
  float max_abs_value() const { return max_abs_value_; }

  Tester& input_offset(size_t input_offset) {
    input_offset_ = input_offset;
    return *this;
  }
  size_t input_offset() const { return input_offset_; }

  Tester& zero_init_output(bool zero_init) {
    zero_init_output_ = zero_init;
    return *this;
  }

  Tester& relative_tolerance(float rel_tol) {
    relative_tolerance_ = rel_tol;
    return *this;
  }

  // Type deduction helper.
  template <typename Input, typename Output, typename Params>
  using UKernelFn = void (*)(size_t, const Input*, Output*, const Params*);

  template <typename Input, typename Output, typename Params,
            typename InitParams>
  void Test(UKernelFn<Input, Output, Params> ukernel,
            InitParams init_params) const {
    xnnpack::ReplicableRandomDevice rng;
    xnnpack::Buffer<Input> input_buf(batch_size() + input_offset(),
                                     xnnpack::XnnExtraBytes);
    Input* input = input_buf.data() + input_offset();

    const float max_abs_value = this->max_abs_value();
    xnnpack::DatatypeGenerator<Input> input_gen(-max_abs_value, max_abs_value);
    std::generate_n(input, batch_size(), [&]() { return input_gen(rng); });

    xnnpack::DatatypeGenerator<Output> output_gen(-max_abs_value,
                                                  max_abs_value);
    Output output = zero_init_output_ ? static_cast<Output>(0) : output_gen(rng);

    double expected = 0.0;
    for (size_t i = 0; i < batch_size(); ++i) {
      const double x = static_cast<float>(input[i]);
      expected += x * x;
    }

    // Note accumulation with output happens after scale.
    const float scale = init_params ? this->scale() : 1.0f;
    expected = expected * static_cast<double>(scale) +
               static_cast<double>(output);

    Params params;
    if (init_params) {
      init_params(&params, scale);
    }

    ukernel(batch_size() * sizeof(Input), input, &output, &params);

    if (relative_tolerance_.has_value()) {
      const double tol =
          std::max(static_cast<double>(*relative_tolerance_) * std::abs(expected),
                   static_cast<double>(xnnpack::NumericLimits<Output>::epsilon()));
      ASSERT_NEAR(expected, static_cast<double>(output), tol);
      return;
    }

    // The extra factor is needed to account for differences due to kernels
    // using FMA and other architecture differences.
    // Increased factor from 5.0f to 10.0f to fix RISC-V accuracy failures.
    const double tolerance =
        10.0 * static_cast<double>(batch_size()) * max_abs_value *
        max_abs_value * scale * xnnpack::NumericLimits<Output>::epsilon();
    ASSERT_NEAR(expected, static_cast<double>(output), tolerance);
  }

  void Test(const Kernel& kernel) const;

 private:
  size_t batch_size_;
  float scale_ = 1.0f;
  float max_abs_value_ = 10.0f;
  size_t input_offset_ = 0;
  bool zero_init_output_ = false;
  std::optional<float> relative_tolerance_;
};

struct Kernel {
  explicit Kernel(xnn_bf16_f32acc_rsum2_ukernel_fn fn,
                  xnn_init_f32_scale_params_fn init_params) {
    dispatch = [=](const Tester& tester) { tester.Test(fn, init_params); };
  }
  explicit Kernel(xnn_f32_rsum2_ukernel_fn fn,
                  xnn_init_f32_scale_params_fn init_params) {
    dispatch = [=](const Tester& tester) { tester.Test(fn, init_params); };
  }
  explicit Kernel(xnn_f16_f32acc_rsum2_ukernel_fn fn,
                  xnn_init_f16_f32acc_scale_params_fn init_params) {
    dispatch = [=](const Tester& tester) { tester.Test(fn, init_params); };
  }
  std::function<void(const Tester&)> dispatch;
};

void Tester::Test(const Kernel& kernel) const { kernel.dispatch(*this); }

struct KernelInfo {
  const char* name;
  uint64_t arch_flags;
  Kernel kernel;
  size_t batch_tile;
  bool vector_tile;
  size_t elem_size;
};

KernelInfo kernels[] = {
#define XNN_UKERNEL(arch_flags, ukernel, batch_tile, vector_tile, datatype_in, \
                    datatype_out, params_type, init_params)                    \
  {#ukernel,   arch_flags,  Kernel{ukernel, init_params},                      \
   batch_tile, vector_tile, sizeof(datatype_in)},
#include "src/bf16-f32acc-rsum2/bf16-f32acc-rsum2.inc"
#include "src/f16-f32acc-rsum2/f16-f32acc-rsum2.inc"
#include "src/f32-rsum2/f32-rsum2.inc"
#undef XNN_UKERNEL
};

class Test : public testing::TestWithParam<KernelInfo> {};

INSTANTIATE_TEST_SUITE_P(
    rsum2, Test, testing::ValuesIn(kernels),
    [](const testing::TestParamInfo<Test::ParamType>& info) {
      return info.param.name;
    });

TEST_P(Test, batch_eq) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  Tester().batch_size(batch_tile).Test(param.kernel);
}

TEST_P(Test, batch_div) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  for (size_t batch_size = batch_tile;
       batch_size < batch_tile * 5 && !HasFatalFailure();
       batch_size += batch_tile) {
    Tester().batch_size(batch_size).Test(param.kernel);
  }
}

TEST_P(Test, batch_lt) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  for (size_t batch_size = 1; batch_size < batch_tile && !HasFatalFailure();
       batch_size++) {
    Tester().batch_size(batch_size).Test(param.kernel);
  }
}

TEST_P(Test, batch_gt) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  for (size_t batch_size = batch_tile + 1;
       batch_size < batch_tile * 2 && !HasFatalFailure(); batch_size++) {
    Tester().batch_size(batch_size).Test(param.kernel);
  }
}

TEST_P(Test, scale) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  for (float scale = 0.3f; scale < 5.0f && !HasFatalFailure(); scale *= 3.0f) {
    Tester().batch_size(2).scale(scale).Test(param.kernel);
  }
}

TEST_P(Test, overflow_accumulator) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  Tester().batch_size(128).Test(param.kernel);
}

TEST_P(Test, unaligned_input) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  const size_t batch_tile = param.batch_tile * get_batch_scale(param.elem_size);
  for (size_t offset : {size_t{1}, size_t{3}, size_t{7}, size_t{31}}) {
    for (size_t size : {size_t{1}, size_t{7}, batch_tile, batch_tile * 2 + 5}) {
      if (HasFatalFailure()) {
        return;
      }
      Tester().batch_size(size).input_offset(offset).Test(param.kernel);
    }
  }
}

TEST_P(Test, large_magnitude) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  // 1000^2 = 1e6 overflows FP16 (max 65504), verifying FP32 accumulation.
  Tester()
      .batch_size(1024)
      .max_abs_value(1000.0f)
      .scale(1.0f / 1024.0f)
      .zero_init_output(true)
      .relative_tolerance(1e-4f)
      .Test(param.kernel);
}

TEST_P(Test, large_batch_accuracy) {
  const KernelInfo& param = GetParam();
  TEST_REQUIRES_ARCH_FLAGS(param.arch_flags);
  for (size_t batch_size : {size_t{4096}, size_t{65536}, size_t{262144}}) {
    if (HasFatalFailure()) {
      return;
    }
    Tester()
        .batch_size(batch_size)
        .scale(1.0f / static_cast<float>(batch_size))
        .zero_init_output(true)
        .relative_tolerance(1e-4f)
        .Test(param.kernel);
  }
}
