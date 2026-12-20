// Copyright 2019 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_TEST_RADDSTOREEXPMINUSMAX_MICROKERNEL_TESTER_H_
#define XNNPACK_TEST_RADDSTOREEXPMINUSMAX_MICROKERNEL_TESTER_H_

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "include/xnnpack.h"
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams.h"
#include "test/replicable_random_device.h"

class RAddStoreExpMinusMaxMicrokernelTester {
 public:
  RAddStoreExpMinusMaxMicrokernelTester& elements(size_t elements) {
    assert(elements != 0);
    this->elements_ = elements;
    return *this;
  }

  size_t elements() const { return this->elements_; }

  RAddStoreExpMinusMaxMicrokernelTester& iterations(size_t iterations) {
    this->iterations_ = iterations;
    return *this;
  }

  size_t iterations() const { return this->iterations_; }

  void Test_F16(xnn_f16_raddstoreexpminusmax_ukernel_fn raddstoreexpminusmax,
            xnn_init_f16_expminus_params_fn init_params) const {
    xnnpack::ReplicableRandomDevice rng;
    // Choose such range that exph(x[i]) overflows, but exph(x[i] - x_max)
    // doesn't. However, the range is still narrow enough that double-precision
    // exp doesn't overflow.
    std::uniform_real_distribution<float> f32dist(15.0f, 20.0f);
    std::uniform_int_distribution<uint16_t> f16dist(0x8000, 0xFBFF);
    constexpr std::array<uint16_t, 10> input_bits = {
        0x0000, 0x8001, 0xB807, 0xC500, 0xC8D9,
        0xC8DA, 0xC8DB, 0xC900, 0xCD00, 0xFBFF};

    xnnpack::Buffer<xnn_float16> x(elements(), xnnpack::XnnExtraBytes);
    xnnpack::Buffer<xnn_float16> y(elements());
    xnnpack::Buffer<float> y_ref(elements());
    for (size_t iteration = 0;
         iteration < 2 * iterations() + input_bits.size(); iteration++) {
      float x_max_as_float = 0.0f;
      if (iteration < iterations()) {
        std::generate(x.begin(), x.end(), [&]() { return f32dist(rng); });
        x_max_as_float = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < elements(); i++) {
          x_max_as_float = std::max<float>(x_max_as_float, x[i]);
        }
      } else if (iteration < 2 * iterations()) {
        std::generate(x.begin(), x.end(), [&]() {
          return xnn_float16_from_bits(f16dist(rng));
        });
      } else {
        for (size_t i = 0; i < elements(); i++) {
          x[i] = xnn_float16_from_bits(
              input_bits[(i + iteration - 2 * iterations()) % input_bits.size()]);
        }
      }

      // Compute reference results.
      float sum_ref = 0.0f;
      const xnn_float16 x_max_as_half =
          static_cast<xnn_float16>(x_max_as_float);
      for (size_t i = 0; i < elements(); i++) {
        const float x_delta = xnn_float16_to_float(x[i]) - x_max_as_float;
        const float y_ref_value =
            x_delta < -0x1.368000p+3f ? 0.0f : exp(x_delta);
        y_ref[i] = y_ref_value;
        sum_ref += y_ref_value;
      }

      // Call optimized micro-kernel.
      float sum;
      raddstoreexpminusmax(elements() * sizeof(xnn_float16), x.data(),
                           &x_max_as_half, y.data(), &sum, nullptr);

      // Verify results.
      for (size_t i = 0; i < elements(); i++) {
        ASSERT_NEAR(y_ref[i], y[i], std::abs(y_ref[i]) * 5.0e-3f)
            << "element " << i << " / " << elements() << ", x_max "
            << x_max_as_float;
      }
      ASSERT_NEAR(sum_ref, sum, std::abs(sum_ref) * 5.0e-3f)
          << "batch " << elements() << ", x_max " << x_max_as_float;
    }
  }

  void Test_F32(xnn_f32_raddstoreexpminusmax_ukernel_fn raddstoreexpminusmax,
            xnn_init_f32_expminus_params_fn init_params) const {
    xnnpack::ReplicableRandomDevice rng;
    // Choose such range that expf(x[i]) overflows, but expf(x[i] - x_max)
    // doesn't. However, the range is still narrow enough that double-precision
    // exp doesn't overflow.
    std::uniform_real_distribution<float> f32dist(90.0f, 100.0f);

    xnnpack::Buffer<float> x(elements(), xnnpack::XnnExtraBytes);
    xnnpack::Buffer<float> y(elements());
    xnnpack::Buffer<double> y_ref(elements());
    for (size_t iteration = 0; iteration < iterations(); iteration++) {
      std::generate(x.begin(), x.end(), [&]() { return f32dist(rng); });

      // Compute reference results.
      double sum_ref = 0.0f;
      const float x_max = *std::max_element(x.begin(), x.begin() + elements());
      for (size_t i = 0; i < elements(); i++) {
        const double y_ref_value = exp(double(x[i]) - double(x_max));
        y_ref[i] = y_ref_value;
        sum_ref += y_ref_value;
      }

      // Call optimized micro-kernel.
      float sum;
      raddstoreexpminusmax(elements() * sizeof(float), x.data(), &x_max,
                           y.data(), &sum, nullptr);

      // Verify results.
      for (size_t i = 0; i < elements(); i++) {
        ASSERT_NEAR(y_ref[i], double(y[i]), std::abs(y_ref[i]) * 1.0e-6)
            << "element " << i << " / " << elements() << ", x_max " << x_max;
      }
      ASSERT_NEAR(sum_ref, double(sum), std::abs(sum_ref) * 1.0e-6)
          << "batch " << elements() << ", x_max " << x_max;
    }
  }

  void TestSpecialValues(
      xnn_f32_raddstoreexpminusmax_ukernel_fn raddstoreexpminusmax,
      xnn_init_f32_expminus_params_fn init_params,
      bool test_neg_inf = true) const {
    xnnpack::Buffer<float> x(elements(), xnnpack::XnnExtraBytes);
    xnnpack::Buffer<float> y(elements());
    const float x_max = 0.0f;

    // Large negative finite inputs must underflow cleanly to 0.0f.
    auto check_underflow = [&](float underflow_val) {
      double sum_ref = 0.0;
      for (size_t i = 0; i < elements(); i++) {
        x[i] = (i % 2 == 0) ? underflow_val : 0.0f;
        sum_ref += (i % 2 == 0) ? 0.0 : 1.0;
      }
      float sum = -1.0f;
      raddstoreexpminusmax(elements() * sizeof(float), x.data(), &x_max,
                           y.data(), &sum, nullptr);
      for (size_t i = 0; i < elements(); i++) {
        if (i % 2 == 0) {
          EXPECT_EQ(y[i], 0.0f)
              << "element " << i << " / " << elements() << ", x=" << x[i];
        } else {
          EXPECT_NEAR(1.0, double(y[i]), 1.0e-6)
              << "element " << i << " / " << elements();
        }
      }
      EXPECT_NEAR(sum_ref, double(sum), std::abs(sum_ref) * 1.0e-6)
          << "batch " << elements() << ", underflow_val=" << underflow_val;
    };

    check_underflow(-1000.0f);
    if (test_neg_inf) {
      check_underflow(-std::numeric_limits<float>::infinity());
    }

    // NaN inputs must propagate as NaN rather than being swallowed.
    for (size_t i = 0; i < elements(); i++) {
      x[i] = (i % 2 == 0) ? std::numeric_limits<float>::quiet_NaN() : 0.0f;
    }
    float sum = 0.0f;
    raddstoreexpminusmax(elements() * sizeof(float), x.data(), &x_max, y.data(),
                         &sum, nullptr);
    for (size_t i = 0; i < elements(); i++) {
      if (i % 2 == 0) {
        EXPECT_TRUE(std::isnan(y[i]))
            << "element " << i << " / " << elements() << ", got " << y[i];
      } else {
        EXPECT_NEAR(1.0, double(y[i]), 1.0e-6)
            << "element " << i << " / " << elements();
      }
    }
    EXPECT_TRUE(std::isnan(sum)) << "batch " << elements() << ", got " << sum;
  }

 private:
  size_t elements_{1};
  size_t iterations_{15};
};

#endif  // XNNPACK_TEST_RADDSTOREEXPMINUSMAX_MICROKERNEL_TESTER_H_
