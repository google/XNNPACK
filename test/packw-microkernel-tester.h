// Copyright 2022 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#ifndef XNNPACK_TEST_PACKW_MICROKERNEL_TESTER_H_
#define XNNPACK_TEST_PACKW_MICROKERNEL_TESTER_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "src/xnnpack/buffer.h"
#include "src/xnnpack/math.h"
#include "src/xnnpack/microfnptr.h"
#include "src/xnnpack/microparams-init.h"
#include "src/xnnpack/pack.h"
#include "test/replicable_random_device.h"

class PackWMicrokernelTester {
 public:
  PackWMicrokernelTester& g(size_t g) {
    this->g_ = g;
    return *this;
  }

  size_t g() const { return this->g_; }

  PackWMicrokernelTester& nr(size_t nr) {
    this->nr_ = nr;
    return *this;
  }

  size_t nr() const { return this->nr_; }

  PackWMicrokernelTester& kr(size_t kr) {
    this->kr_ = kr;
    return *this;
  }

  size_t kr() const { return this->kr_; }

  PackWMicrokernelTester& sr(size_t sr) {
    this->sr_ = sr;
    return *this;
  }

  size_t sr() const { return this->sr_; }

  PackWMicrokernelTester& izp(size_t izp) {
    this->izp_ = izp;
    return *this;
  }

  size_t izp() const { return this->izp_; }

  PackWMicrokernelTester& unsigned_weight(bool unsigned_weight) {
    this->unsigned_weight_ = unsigned_weight;
    return *this;
  }

  bool unsigned_weight() const { return this->unsigned_weight_; }

  PackWMicrokernelTester& n(size_t n) {
    assert(n != 0);
    this->n_ = n;
    return *this;
  }

  size_t n() const { return this->n_; }

  size_t packed_k() const { return round_up_po2(k(), kr() * sr()); }

  size_t packed_n() const { return round_up(n(), nr()); }

  PackWMicrokernelTester& k(size_t k) {
    this->k_ = k;
    return *this;
  }

  size_t k() const { return this->k_; }

  PackWMicrokernelTester& n_stride(size_t n_stride) {
    this->n_stride_ = n_stride;
    return *this;
  }

  size_t n_stride() const {
    return this->n_stride_ == 0 ? k() : this->n_stride_;
  }

  PackWMicrokernelTester& k_stride(size_t k_stride) {
    this->k_stride_ = k_stride;
    return *this;
  }

  size_t k_stride() const {
    return this->k_stride_ == 0 ? n() : this->k_stride_;
  }

  PackWMicrokernelTester& bl(size_t bl) {
    this->bl_ = bl;
    return *this;
  }

  size_t bl() const { return this->bl_; }

  PackWMicrokernelTester& kzp(size_t kzp) {
    this->kzp_ = kzp;
    return *this;
  }

  size_t kzp() const { return this->kzp_; }

  PackWMicrokernelTester& nullbias(bool nullbias) {
    this->nullbias_ = nullbias;
    return *this;
  }

  bool nullbias() const { return this->nullbias_; }

  PackWMicrokernelTester& bias_offset(int32_t bias_offset) {
    this->bias_offset_ = bias_offset;
    return *this;
  }

  int32_t bias_offset() const { return this->bias_offset_; }

  PackWMicrokernelTester& nullkzp(bool nullkzp) {
    this->nullkzp_ = nullkzp;
    return *this;
  }

  bool nullkzp() const { return this->nullkzp_; }

  PackWMicrokernelTester& extra_bytes(size_t extra_bytes) {
    this->extra_bytes_ = extra_bytes;
    return *this;
  }

  size_t extra_bytes() const { return this->extra_bytes_; }

  void Test_QS8(xnn_qs8_packw_gemm_goi_ukernel_fn packw) const {
    const size_t block_size =
        nr() * sizeof(int32_t) + nr() * packed_k() + nr() * extra_bytes();
    const size_t num_blocks = packed_n() / nr();

    xnnpack::Buffer<int8_t> weights(g() * n() * n_stride());
    xnnpack::Buffer<int32_t> bias(g() * n());
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_size);
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        g() * num_blocks * block_size);

    std::iota(weights.begin(), weights.end(), 0);
    std::iota(bias.begin(), bias.end(), static_cast<uint32_t>(bias_offset()));
    std::fill(packed_w.begin(), packed_w.end(), INT8_C(0x7B));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), INT8_C(0x7B));

    const int32_t* bias_data = nullbias() ? nullptr : bias.data();
    const xnn_qs8_packing_params packing_params = {127};

    // Compute reference results.
    auto* pack_function =
        izp() == 128 ? xnn_pack_qs8_to_qu8_gemm_goi_w : xnn_pack_qs8_gemm_goi_w;
    pack_function(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/n_stride(),
                  reinterpret_cast<const int8_t*>(weights.data()), bias_data,
                  /*scale=*/nullptr,
                  reinterpret_cast<void*>(packed_w_ref.data()),
                  nr() * extra_bytes(), &packing_params);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/n_stride(),
          weights.data(), bias_data,
          /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          &packing_params);

    // Verify bias, all packed weight bytes and extra bytes, block by block.
    // Columns beyond n() are not written by the reference, so only the first
    // n() columns of each block are compared.
    for (size_t gi = 0; gi < g(); gi++) {
      for (size_t nb = 0; nb < n(); nb += nr()) {
        const size_t block_n = std::min(n() - nb, nr());
        const size_t offset = (gi * num_blocks + nb / nr()) * block_size;
        const int8_t* block = packed_w.data() + offset;
        const int8_t* block_ref = packed_w_ref.data() + offset;
        for (size_t ni = 0; ni < block_n; ni++) {
          int32_t b, b_ref;
          std::memcpy(&b, block + ni * sizeof(int32_t), sizeof(b));
          std::memcpy(&b_ref, block_ref + ni * sizeof(int32_t), sizeof(b));
          EXPECT_EQ(b, b_ref) << "bias at g " << gi << " n " << nb + ni
                              << " of " << n() << ", k " << k();
        }
        const int8_t* w = block + nr() * sizeof(int32_t);
        const int8_t* w_ref = block_ref + nr() * sizeof(int32_t);
        for (size_t kb = 0; kb < packed_k(); kb += kr() * sr()) {
          for (size_t i = 0; i < nr() * kr() * sr(); i++) {
            const size_t ni = i / kr() % nr();
            if (ni < block_n) {
              EXPECT_EQ((int32_t)w[kb * nr() + i],
                        (int32_t)w_ref[kb * nr() + i])
                  << "weight at g " << gi << " n " << nb + ni << " of " << n()
                  << ", k block " << kb << " of " << packed_k();
            }
          }
        }
        const int8_t* extra = w + nr() * packed_k();
        const int8_t* extra_ref = w_ref + nr() * packed_k();
        for (size_t i = 0; i < nr() * extra_bytes(); i++) {
          EXPECT_EQ((int32_t)extra[i], (int32_t)extra_ref[i])
              << "extra byte " << i << " at g " << gi << " n " << nb;
        }
      }
    }
  }

  void Test_QU8(xnn_qu8_packw_gemm_goi_ukernel_fn packw) const {
    xnnpack::ReplicableRandomDevice rng;
    std::uniform_int_distribution<int32_t> u8dist(0, 255);
    std::uniform_int_distribution<int32_t> bdist(-10000, 10000);

    const size_t block_size =
        nr() * sizeof(int32_t) + nr() * packed_k() + nr() * extra_bytes();
    const size_t num_blocks = packed_n() / nr();

    xnnpack::Buffer<uint8_t> weights(g() * n() * n_stride());
    xnnpack::Buffer<int32_t> bias(g() * n());
    const size_t packed_size = g() * num_blocks * block_size;
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(packed_size);
    xnnpack::Buffer<uint8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        packed_size);

    std::generate(weights.begin(), weights.end(),
                  [&]() { return static_cast<uint8_t>(u8dist(rng)); });
    std::generate(bias.begin(), bias.end(), [&]() { return bdist(rng); });
    const int32_t* bias_data = nullbias() ? nullptr : bias.data();

    // {input_zero_point, kernel_zero_point}
    const xnn_qu8_packing_params zero_points[] = {
        {0, 0}, {127, 127}, {128, 1}, {3, 250}, {255, 255}};
    for (const xnn_qu8_packing_params& packing_params : zero_points) {
      std::fill(packed_w.begin(), packed_w.end(), UINT8_C(0x7B));
      std::fill(packed_w_ref.begin(), packed_w_ref.end(), UINT8_C(0x7B));

      // Compute reference results.
      xnn_pack_qu8_gemm_goi_w(g(), n(), k(), nr(), kr(), sr(), n_stride(),
                              weights.data(), bias_data, /*scale=*/nullptr,
                              packed_w_ref.data(), nr() * extra_bytes(),
                              &packing_params);

      // Call optimized micro-kernel.
      packw(g(), n(), k(), nr(), kr(), sr(), n_stride(), weights.data(),
            bias_data, /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
            &packing_params);

      // Verify bias, packed weights and extra bytes, block by block. Columns
      // beyond n() are not written by the reference, so only the first n()
      // columns of each block are compared.
      for (size_t gi = 0; gi < g(); gi++) {
        for (size_t nb = 0; nb < n(); nb += nr()) {
          const size_t block_n = std::min(n() - nb, nr());
          const size_t offset = (gi * num_blocks + nb / nr()) * block_size;
          const uint8_t* block = packed_w.data() + offset;
          const uint8_t* block_ref = packed_w_ref.data() + offset;
          for (size_t ni = 0; ni < block_n; ni++) {
            int32_t b, b_ref;
            std::memcpy(&b, block + ni * sizeof(int32_t), sizeof(b));
            std::memcpy(&b_ref, block_ref + ni * sizeof(int32_t), sizeof(b));
            EXPECT_EQ(b, b_ref)
                << "bias at g " << gi << " n " << nb + ni << " of " << n()
                << ", k " << k() << ", izp "
                << (int)packing_params.input_zero_point << ", kzp "
                << (int)packing_params.kernel_zero_point;
          }
          const uint8_t* w = block + nr() * sizeof(int32_t);
          const uint8_t* w_ref = block_ref + nr() * sizeof(int32_t);
          for (size_t kb = 0; kb < packed_k(); kb += kr() * sr()) {
            for (size_t i = 0; i < nr() * kr() * sr(); i++) {
              const size_t ni = i / kr() % nr();
              if (ni < block_n) {
                EXPECT_EQ((int32_t)w[kb * nr() + i],
                          (int32_t)w_ref[kb * nr() + i])
                    << "weight at g " << gi << " n " << nb + ni << " of " << n()
                    << ", k block " << kb << " of " << packed_k() << ", kzp "
                    << (int)packing_params.kernel_zero_point;
              }
            }
          }
          const uint8_t* extra = w + nr() * packed_k();
          const uint8_t* extra_ref = w_ref + nr() * packed_k();
          for (size_t i = 0; i < nr() * extra_bytes(); i++) {
            EXPECT_EQ((int32_t)extra[i], (int32_t)extra_ref[i])
                << "extra byte " << i << " at g " << gi << " n " << nb;
          }
        }
      }
    }
  }

  void TestGIO_QS8(xnn_qs8_packw_gemm_gio_ukernel_fn packw) const {
    const size_t block_size =
        nr() * sizeof(int32_t) + nr() * packed_k() + nr() * extra_bytes();
    const size_t num_blocks = packed_n() / nr();

    xnnpack::Buffer<int8_t> weights(g() * n() * k());
    xnnpack::Buffer<int32_t> bias(g() * n());
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_size);
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        g() * num_blocks * block_size);

    std::iota(weights.begin(), weights.end(), 0);
    std::iota(bias.begin(), bias.end(), static_cast<uint32_t>(bias_offset()));
    std::fill(packed_w.begin(), packed_w.end(), INT8_C(0x7B));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), INT8_C(0x7B));

    const int32_t* bias_data = nullbias() ? nullptr : bias.data();
    const xnn_qs8_packing_params packing_params = {127};

    // Compute reference results.
    auto* pack_function =
        izp() == 128 ? xnn_pack_qs8_to_qu8_gemm_gio_w : xnn_pack_qs8_gemm_gio_w;
    pack_function(g(), n(), k(), nr(), kr(), sr(), n(),
                  reinterpret_cast<const int8_t*>(weights.data()), bias_data,
                  /*scale=*/nullptr,
                  reinterpret_cast<void*>(packed_w_ref.data()),
                  nr() * extra_bytes(), &packing_params);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), n(), weights.data(), bias_data,
          /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          &packing_params);

    // Verify bias, all packed weight bytes and extra bytes, block by block.
    for (size_t gi = 0; gi < g(); gi++) {
      for (size_t nb = 0; nb < n(); nb += nr()) {
        const size_t block_n = std::min(n() - nb, nr());
        const size_t offset = (gi * num_blocks + nb / nr()) * block_size;
        const int8_t* block = packed_w.data() + offset;
        const int8_t* block_ref = packed_w_ref.data() + offset;
        for (size_t ni = 0; ni < block_n; ni++) {
          int32_t b, b_ref;
          std::memcpy(&b, block + ni * sizeof(int32_t), sizeof(b));
          std::memcpy(&b_ref, block_ref + ni * sizeof(int32_t), sizeof(b));
          EXPECT_EQ(b, b_ref) << "bias at g " << gi << " n " << nb + ni
                              << " of " << n() << ", k " << k();
        }
        const int8_t* w = block + nr() * sizeof(int32_t);
        const int8_t* w_ref = block_ref + nr() * sizeof(int32_t);
        for (size_t kb = 0; kb < packed_k(); kb += kr() * sr()) {
          for (size_t i = 0; i < nr() * kr() * sr(); i++) {
            const size_t ni = i / kr() % nr();
            if (ni < block_n) {
              EXPECT_EQ((int32_t)w[kb * nr() + i],
                        (int32_t)w_ref[kb * nr() + i])
                  << "weight at g " << gi << " n " << nb + ni << " of " << n()
                  << ", k block " << kb << " of " << packed_k();
            }
          }
        }
        const int8_t* extra = w + nr() * packed_k();
        const int8_t* extra_ref = w_ref + nr() * packed_k();
        for (size_t i = 0; i < nr() * extra_bytes(); i++) {
          EXPECT_EQ((int32_t)extra[i], (int32_t)extra_ref[i])
              << "extra byte " << i << " at g " << gi << " n " << nb;
        }
      }
    }
  }

  void Test_X8(xnn_x8_packw_gemm_goi_ukernel_fn packw) const {
    const size_t block_size =
        nr() * sizeof(int32_t) + nr() * packed_k() + nr() * extra_bytes();
    const size_t num_blocks = packed_n() / nr();

    xnnpack::Buffer<int8_t> weights(g() * n() * k());
    xnnpack::Buffer<uint32_t> bias(g() * n());
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_size);
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        g() * num_blocks * block_size);
    std::iota(weights.begin(), weights.end(), 0);
    std::iota(bias.begin(), bias.end(), UINT32_C(0));
    std::fill(packed_w.begin(), packed_w.end(), INT8_C(0x7B));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), INT8_C(0x7B));

    const uint32_t* bias_data = nullbias() ? nullptr : bias.data();
    const xnn_qs8_packing_params packing_params = {127};

    // Compute reference results.
    xnn_pack_f32_qs8w_gemm_goi_w(
        g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/k(),
        reinterpret_cast<const int8_t*>(weights.data()),
        reinterpret_cast<const float*>(bias_data),
        /*scale=*/nullptr, reinterpret_cast<void*>(packed_w_ref.data()),
        nr() * extra_bytes(), &packing_params);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/k(), weights.data(),
          bias_data,
          /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          &packing_params);

    // Verify bias, all packed weight bytes and extra bytes, block by block.
    // Columns beyond n() are not written by the reference, so only the first
    // n() columns of each block are compared.
    for (size_t gi = 0; gi < g(); gi++) {
      for (size_t nb = 0; nb < n(); nb += nr()) {
        const size_t block_n = std::min(n() - nb, nr());
        const size_t offset = (gi * num_blocks + nb / nr()) * block_size;
        const int8_t* block = packed_w.data() + offset;
        const int8_t* block_ref = packed_w_ref.data() + offset;
        for (size_t ni = 0; ni < block_n; ni++) {
          int32_t b, b_ref;
          std::memcpy(&b, block + ni * sizeof(int32_t), sizeof(b));
          std::memcpy(&b_ref, block_ref + ni * sizeof(int32_t), sizeof(b));
          EXPECT_EQ(b, b_ref) << "bias at g " << gi << " n " << nb + ni
                              << " of " << n() << ", k " << k();
        }
        const int8_t* w = block + nr() * sizeof(int32_t);
        const int8_t* w_ref = block_ref + nr() * sizeof(int32_t);
        for (size_t kb = 0; kb < packed_k(); kb += kr() * sr()) {
          for (size_t i = 0; i < nr() * kr() * sr(); i++) {
            const size_t ni = i / kr() % nr();
            if (ni < block_n) {
              EXPECT_EQ((int32_t)w[kb * nr() + i],
                        (int32_t)w_ref[kb * nr() + i])
                  << "weight at g " << gi << " n " << nb + ni << " of " << n()
                  << ", k block " << kb << " of " << packed_k();
            }
          }
        }
        const int8_t* extra = w + nr() * packed_k();
        const int8_t* extra_ref = w_ref + nr() * packed_k();
        for (size_t i = 0; i < nr() * extra_bytes(); i++) {
          EXPECT_EQ((int32_t)extra[i], (int32_t)extra_ref[i])
              << "extra byte " << i << " at g " << gi << " n " << nb;
        }
      }
    }
  }

  void TestGIO_X8(xnn_x8_packw_gemm_gio_ukernel_fn packw) const {
    const size_t block_size =
        nr() * sizeof(int32_t) + nr() * packed_k() + nr() * extra_bytes();
    const size_t num_blocks = packed_n() / nr();

    xnnpack::Buffer<int8_t> weights(g() * n() * k());
    xnnpack::Buffer<uint32_t> bias(g() * n());
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_size);
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        g() * num_blocks * block_size);
    std::iota(weights.begin(), weights.end(), 0);
    std::iota(bias.begin(), bias.end(), UINT32_C(0));
    std::fill(packed_w.begin(), packed_w.end(), INT8_C(0x7B));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), INT8_C(0x7B));

    const uint32_t* bias_data = nullbias() ? nullptr : bias.data();
    const xnn_qs8_packing_params packing_params = {127};

    // Compute reference results.
    xnn_pack_f32_qs8w_gemm_gio_w(
        g(), n(), k(), nr(), kr(), sr(), n(),
        reinterpret_cast<const int8_t*>(weights.data()),
        reinterpret_cast<const float*>(bias_data),
        /*scale=*/nullptr, reinterpret_cast<void*>(packed_w_ref.data()),
        nr() * extra_bytes(), &packing_params);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), n(), weights.data(), bias_data,
          /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          &packing_params);

    // Verify bias, all packed weight bytes and extra bytes, block by block.
    for (size_t gi = 0; gi < g(); gi++) {
      for (size_t nb = 0; nb < n(); nb += nr()) {
        const size_t block_n = std::min(n() - nb, nr());
        const size_t offset = (gi * num_blocks + nb / nr()) * block_size;
        const int8_t* block = packed_w.data() + offset;
        const int8_t* block_ref = packed_w_ref.data() + offset;
        for (size_t ni = 0; ni < block_n; ni++) {
          int32_t b, b_ref;
          std::memcpy(&b, block + ni * sizeof(int32_t), sizeof(b));
          std::memcpy(&b_ref, block_ref + ni * sizeof(int32_t), sizeof(b));
          EXPECT_EQ(b, b_ref) << "bias at g " << gi << " n " << nb + ni
                              << " of " << n() << ", k " << k();
        }
        const int8_t* w = block + nr() * sizeof(int32_t);
        const int8_t* w_ref = block_ref + nr() * sizeof(int32_t);
        for (size_t kb = 0; kb < packed_k(); kb += kr() * sr()) {
          for (size_t i = 0; i < nr() * kr() * sr(); i++) {
            const size_t ni = i / kr() % nr();
            if (ni < block_n) {
              EXPECT_EQ((int32_t)w[kb * nr() + i],
                        (int32_t)w_ref[kb * nr() + i])
                  << "weight at g " << gi << " n " << nb + ni << " of " << n()
                  << ", k block " << kb << " of " << packed_k();
            }
          }
        }
        const int8_t* extra = w + nr() * packed_k();
        const int8_t* extra_ref = w_ref + nr() * packed_k();
        for (size_t i = 0; i < nr() * extra_bytes(); i++) {
          EXPECT_EQ((int32_t)extra[i], (int32_t)extra_ref[i])
              << "extra byte " << i << " at g " << gi << " n " << nb;
        }
      }
    }
  }

  void Test_QS8QC4W(xnn_qs8_qc4w_packw_gemm_goi_ukernel_fn packw) const {
    xnnpack::ReplicableRandomDevice rng;
    auto i32rng = std::bind(
        std::uniform_int_distribution<int32_t>(-10000, 10000), std::ref(rng));

    const size_t k2 = round_up_po2(k(), 2);  // Round up to byte aligned rows
    // Each KR block holds kr() bytes (2 * kr() nibbles) per column.
    const size_t packed_k_bytes_per_n = round_up_po2(k2, kr() * sr() * 2) / 2;
    const size_t block_size = nr() * sizeof(int32_t) +
                              nr() * packed_k_bytes_per_n +
                              nr() * extra_bytes();
    const size_t num_blocks = packed_n() / nr();

    xnnpack::Buffer<uint8_t> weights(g() * n() * k2 / 2);
    xnnpack::Buffer<int32_t> bias(g() * n());
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_size);
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        g() * num_blocks * block_size);

    xnnpack::fill_uniform_random_bits(weights.data(), weights.size(), rng);
    std::generate(bias.begin(), bias.end(), std::ref(i32rng));
    std::fill(packed_w.begin(), packed_w.end(), INT8_C(0x7B));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), INT8_C(0x7B));

    const int32_t* bias_data = nullbias() ? nullptr : bias.data();
    const xnn_qs8_qc4w_packing_params packing_params = {
        127, static_cast<uint8_t>(kzp())};

    // Compute reference results.
    auto reference_fn =
        unsigned_weight() ? (izp() == 128 ? xnn_pack_qs8_to_qu8_qc4uw_gemm_goi_w
                                          : xnn_pack_qs8_qc4uw_gemm_goi_w)
                          : (izp() == 128 ? xnn_pack_qs8_to_qu8_qc4w_gemm_goi_w
                                          : xnn_pack_qs8_qc4w_gemm_goi_w);
    // KC may be odd.  Rows are byte aligned (n_stride is k2) and the padding
    // nibble of the last byte of each row is random, so it must be ignored.
    reference_fn(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/k2,
                 weights.data(), bias_data,
                 /*scale=*/nullptr,
                 reinterpret_cast<void*>(packed_w_ref.data()),
                 nr() * extra_bytes(), &packing_params);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/k2, weights.data(),
          bias_data,
          /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          &packing_params);

    // Verify bias, all packed weight bytes and extra bytes, block by block.
    // Columns beyond n() are not written by the reference, so only the first
    // n() columns of each block are compared.
    for (size_t gi = 0; gi < g(); gi++) {
      for (size_t nb = 0; nb < n(); nb += nr()) {
        const size_t block_n = std::min(n() - nb, nr());
        const size_t offset = (gi * num_blocks + nb / nr()) * block_size;
        const int8_t* block = packed_w.data() + offset;
        const int8_t* block_ref = packed_w_ref.data() + offset;
        for (size_t ni = 0; ni < block_n; ni++) {
          int32_t b, b_ref;
          std::memcpy(&b, block + ni * sizeof(int32_t), sizeof(b));
          std::memcpy(&b_ref, block_ref + ni * sizeof(int32_t), sizeof(b));
          EXPECT_EQ(b, b_ref)
              << "bias at g " << gi << " n " << nb + ni << " of " << n()
              << ", k " << k2 << ", kzp " << kzp();
        }
        const int8_t* w = block + nr() * sizeof(int32_t);
        const int8_t* w_ref = block_ref + nr() * sizeof(int32_t);
        for (size_t kb = 0; kb < packed_k_bytes_per_n; kb += kr() * sr()) {
          for (size_t i = 0; i < nr() * kr() * sr(); i++) {
            const size_t ni = i / kr() % nr();
            if (ni < block_n) {
              EXPECT_EQ((int32_t)w[kb * nr() + i],
                        (int32_t)w_ref[kb * nr() + i])
                  << "weight at g " << gi << " n " << nb + ni << " of " << n()
                  << ", k byte " << kb << " of " << packed_k_bytes_per_n
                  << ", kzp " << kzp();
            }
          }
        }
        const int8_t* extra = w + nr() * packed_k_bytes_per_n;
        const int8_t* extra_ref = w_ref + nr() * packed_k_bytes_per_n;
        for (size_t i = 0; i < nr() * extra_bytes(); i++) {
          EXPECT_EQ((int32_t)extra[i], (int32_t)extra_ref[i])
              << "extra byte " << i << " at g " << gi << " n " << nb;
        }
      }
    }
  }

  void Test_QD8QC2W(xnn_qd8_qc2w_packw_gemm_goi_ukernel_fn packw) const {
    xnnpack::ReplicableRandomDevice rng;
    auto i32rng = std::bind(
        std::uniform_int_distribution<int32_t>(-10000, 10000), std::ref(rng));
    auto f32rng = std::bind(std::uniform_real_distribution<float>(-8.0f, 8.0f),
                            std::ref(rng));

    // Rows are byte aligned: KC is rounded up to 4 crumbs.  The padding crumbs
    // of the last byte of each row are random, so they must be ignored.
    const size_t k4 = round_up_po2(k(), 4);
    const size_t row_bytes = k4 / 4;
    // Each KR block holds kr() bytes (4 * kr() crumbs) per column.
    const size_t packed_k_bytes = round_up_po2(k4, kr() * sr() * 4) / 4;
    const size_t block_size = nr() * sizeof(int32_t) + nr() * sizeof(float) +
                              nr() * packed_k_bytes + nr() * extra_bytes();
    const size_t num_blocks = packed_n() / nr();

    xnnpack::Buffer<uint8_t> weights(g() * n() * row_bytes);
    xnnpack::Buffer<int32_t> bias(g() * n());
    xnnpack::Buffer<float> kernel_zero_point(n());
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_size);
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        g() * num_blocks * block_size);

    xnnpack::fill_uniform_random_bits(weights.data(), weights.size(), rng);
    std::generate(bias.begin(), bias.end(), std::ref(i32rng));
    std::generate(kernel_zero_point.begin(), kernel_zero_point.end(),
                  std::ref(f32rng));
    std::fill(packed_w.begin(), packed_w.end(), INT8_C(0x7B));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), INT8_C(0x7B));

    const int32_t* bias_data = nullbias() ? nullptr : bias.data();
    const xnn_qd8_qc2w_packing_params packing_params = {
        static_cast<int8_t>(izp()),
        nullkzp() ? nullptr : kernel_zero_point.data()};

    // Compute reference results.
    xnn_pack_qd8_qc2w_gemm_goi_w(g(), n(), k(), nr(), kr(), sr(),
                                 /*n_stride=*/k4, weights.data(), bias_data,
                                 /*scale=*/nullptr, packed_w_ref.data(),
                                 nr() * extra_bytes(), &packing_params);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/k4, weights.data(),
          bias_data, /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          &packing_params);

    // Verify bias, kernel zero points, all packed weight bytes and extra bytes,
    // block by block.  Columns beyond n() are not written by the reference, so
    // only the first n() columns of each block are compared.
    for (size_t gi = 0; gi < g(); gi++) {
      for (size_t nb = 0; nb < n(); nb += nr()) {
        const size_t block_n = std::min(n() - nb, nr());
        const size_t offset = (gi * num_blocks + nb / nr()) * block_size;
        const int8_t* block = packed_w.data() + offset;
        const int8_t* block_ref = packed_w_ref.data() + offset;
        for (size_t ni = 0; ni < block_n; ni++) {
          int32_t b, b_ref;
          std::memcpy(&b, block + ni * sizeof(int32_t), sizeof(b));
          std::memcpy(&b_ref, block_ref + ni * sizeof(int32_t), sizeof(b));
          ASSERT_EQ(b, b_ref) << "bias at g " << gi << " n " << nb + ni
                              << " of " << n() << ", k " << k();
        }
        const int8_t* kzp = block + nr() * sizeof(int32_t);
        const int8_t* kzp_ref = block_ref + nr() * sizeof(int32_t);
        for (size_t ni = 0; ni < block_n; ni++) {
          float z, z_ref;
          std::memcpy(&z, kzp + ni * sizeof(float), sizeof(z));
          std::memcpy(&z_ref, kzp_ref + ni * sizeof(float), sizeof(z));
          ASSERT_EQ(z, z_ref) << "kernel zero point at g " << gi << " n "
                              << nb + ni << " of " << n();
        }
        const int8_t* w = kzp + nr() * sizeof(float);
        const int8_t* w_ref = kzp_ref + nr() * sizeof(float);
        for (size_t kb = 0; kb < packed_k_bytes; kb += kr() * sr()) {
          for (size_t i = 0; i < nr() * kr() * sr(); i++) {
            const size_t ni = i / kr() % nr();
            if (ni < block_n) {
              ASSERT_EQ((int32_t)w[kb * nr() + i],
                        (int32_t)w_ref[kb * nr() + i])
                  << "weight at g " << gi << " n " << nb + ni << " of " << n()
                  << ", k byte " << kb + i % kr() << " of " << packed_k_bytes
                  << ", k " << k();
            }
          }
        }
        const int8_t* extra = w + nr() * packed_k_bytes;
        const int8_t* extra_ref = w_ref + nr() * packed_k_bytes;
        for (size_t i = 0; i < nr() * extra_bytes(); i++) {
          ASSERT_EQ((int32_t)extra[i], (int32_t)extra_ref[i])
              << "extra byte " << i << " at g " << gi << " n " << nb;
        }
      }
    }
  }

  void Test_QS8QC2W(xnn_qs8_qc2w_packw_gemm_goi_ukernel_fn packw) const {
    xnnpack::ReplicableRandomDevice rng;
    auto i32rng = std::bind(
        std::uniform_int_distribution<int32_t>(-10000, 10000), std::ref(rng));

    // Rows are byte aligned: KC is rounded up to 4 crumbs.  The padding crumbs
    // of the last byte of each row are random, so they must be ignored.
    const size_t k4 = round_up_po2(k(), 4);
    const size_t row_bytes = k4 / 4;
    // Each KR block holds kr() bytes (4 * kr() crumbs) per column.
    const size_t packed_k_bytes = round_up_po2(k4, kr() * sr() * 4) / 4;
    const size_t block_size =
        nr() * sizeof(int32_t) + nr() * packed_k_bytes + nr() * extra_bytes();
    const size_t num_blocks = packed_n() / nr();

    xnnpack::Buffer<uint8_t> weights(g() * n() * row_bytes);
    xnnpack::Buffer<int32_t> bias(g() * n());
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_size);
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        g() * num_blocks * block_size);

    xnnpack::fill_uniform_random_bits(weights.data(), weights.size(), rng);
    std::generate(bias.begin(), bias.end(), std::ref(i32rng));
    std::fill(packed_w.begin(), packed_w.end(), INT8_C(0x7B));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), INT8_C(0x7B));

    const int32_t* bias_data = nullbias() ? nullptr : bias.data();
    const xnn_qs8_qc2w_packing_params packing_params = {
        static_cast<int8_t>(izp()), 0.0f};

    // Compute reference results.
    auto reference_fn = unsigned_weight() ? xnn_pack_qs8_to_qu8_qc2w_gemm_goi_w
                                          : xnn_pack_qs8_qc2w_gemm_goi_w;
    reference_fn(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/k4,
                 weights.data(), bias_data, /*scale=*/nullptr,
                 packed_w_ref.data(), nr() * extra_bytes(), &packing_params);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/k4, weights.data(),
          bias_data, /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          &packing_params);

    // Verify bias, all packed weight bytes and extra bytes, block by block.
    // Columns beyond n() are not written by the reference, so only the first
    // n() columns of each block are compared.
    for (size_t gi = 0; gi < g(); gi++) {
      for (size_t nb = 0; nb < n(); nb += nr()) {
        const size_t block_n = std::min(n() - nb, nr());
        const size_t offset = (gi * num_blocks + nb / nr()) * block_size;
        const int8_t* block = packed_w.data() + offset;
        const int8_t* block_ref = packed_w_ref.data() + offset;
        for (size_t ni = 0; ni < block_n; ni++) {
          int32_t b, b_ref;
          std::memcpy(&b, block + ni * sizeof(int32_t), sizeof(b));
          std::memcpy(&b_ref, block_ref + ni * sizeof(int32_t), sizeof(b));
          ASSERT_EQ(b, b_ref) << "bias at g " << gi << " n " << nb + ni
                              << " of " << n() << ", k " << k();
        }
        const int8_t* w = block + nr() * sizeof(int32_t);
        const int8_t* w_ref = block_ref + nr() * sizeof(int32_t);
        for (size_t kb = 0; kb < packed_k_bytes; kb += kr() * sr()) {
          for (size_t i = 0; i < nr() * kr() * sr(); i++) {
            const size_t ni = i / kr() % nr();
            if (ni < block_n) {
              ASSERT_EQ((int32_t)w[kb * nr() + i],
                        (int32_t)w_ref[kb * nr() + i])
                  << "weight at g " << gi << " n " << nb + ni << " of " << n()
                  << ", k byte " << kb + i % kr() << " of " << packed_k_bytes
                  << ", k " << k();
            }
          }
        }
        const int8_t* extra = w + nr() * packed_k_bytes;
        const int8_t* extra_ref = w_ref + nr() * packed_k_bytes;
        for (size_t i = 0; i < nr() * extra_bytes(); i++) {
          ASSERT_EQ((int32_t)extra[i], (int32_t)extra_ref[i])
              << "extra byte " << i << " at g " << gi << " n " << nb;
        }
      }
    }
  }

  void Test_X16(xnn_x16_packw_gemm_goi_ukernel_fn packw) const {
    assert(extra_bytes() % sizeof(xnn_float16) == 0);
    const size_t extra_elems = extra_bytes() / sizeof(xnn_float16);
    const size_t block_elems = nr() * (1 + packed_k() + extra_elems);
    const size_t num_blocks = packed_n() / nr();
    xnnpack::Buffer<xnn_float16> weights(g() * n() * n_stride());
    xnnpack::Buffer<xnn_float16> padded_weights(g() * n() * packed_k());
    xnnpack::Buffer<xnn_float16> bias(g() * n());
    xnnpack::Buffer<xnn_float16, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_elems);
    xnnpack::Buffer<xnn_float16> packed_w_ref(g() * num_blocks * block_elems);

    const xnn_float16 init_value = xnn_float16_from_bits(UINT16_C(0x1234));
    const xnn_float16 pad_value = xnn_float16_from_bits(UINT16_C(0xDEAD));
    std::iota(weights.begin(), weights.end(), 1.0f);
    std::iota(bias.begin(), bias.end(), 0.5f);
    std::fill(packed_w.begin(), packed_w.end(), init_value);
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), pad_value);

    // Mandate zero-padding of weights to packed_k() in K dimension.
    std::fill(padded_weights.begin(), padded_weights.end(), 0.0f);
    for (size_t gid = 0; gid < g(); gid++) {
      for (size_t i = 0; i < n(); i++) {
        for (size_t j = 0; j < k(); j++) {
          padded_weights[(gid * n() + i) * packed_k() + j] =
              weights[(gid * n() + i) * n_stride() + j];
        }
      }
    }

    const xnn_float16* bias_data = nullbias() ? nullptr : bias.data();

    // Compute reference results.
    xnn_pack_f16_gemm_goi_w(
        g(), n(), packed_k(), nr(), kr(), sr(), /*n_stride=*/packed_k(),
        reinterpret_cast<const uint16_t*>(padded_weights.data()),
        reinterpret_cast<const uint16_t*>(bias_data),
        /*scale=*/nullptr, reinterpret_cast<uint16_t*>(packed_w_ref.data()),
        nr() * extra_bytes(), /*params=*/nullptr);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/n_stride(),
          reinterpret_cast<const uint16_t*>(weights.data()),
          reinterpret_cast<const uint16_t*>(bias_data), /*scale=*/nullptr,
          reinterpret_cast<uint16_t*>(packed_w.data()), nr() * extra_bytes(),
          /*params=*/nullptr);

    // Verify results.
    for (size_t i = 0; i < packed_w.size(); i++) {
      // Ignore padding in N dimension.
      if (packed_w_ref[i] != pad_value) {
        ASSERT_EQ(packed_w[i], packed_w_ref[i])
            << "at position " << i << " / " << packed_w.size() << ", n " << n()
            << ", k " << k();
      }
    }
    if (extra_elems > 0) {
      for (size_t gi = 0; gi < g(); gi++) {
        for (size_t bi = 0; bi < num_blocks; bi++) {
          const size_t base =
              (gi * num_blocks + bi) * block_elems + nr() * (1 + packed_k());
          for (size_t i = 0; i < nr() * extra_elems; i++) {
            ASSERT_EQ(packed_w[base + i], init_value)
                << "extra element " << i << " at g " << gi << " block " << bi;
          }
        }
      }
    }
  }

  void TestGIO_X16X32(xnn_x16_x32_packw_gemm_gio_ukernel_fn packw) const {
    assert(extra_bytes() % sizeof(xnn_bfloat16) == 0);
    const size_t extra_elems = extra_bytes() / sizeof(xnn_bfloat16);
    const size_t block_elems = nr() * (2 + packed_k() + extra_elems);
    const size_t num_blocks = packed_n() / nr();
    xnnpack::Buffer<xnn_bfloat16> weights(g() * n() * k());
    xnnpack::Buffer<float> bias(g() * n());
    xnnpack::Buffer<xnn_bfloat16, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_elems);
    xnnpack::Buffer<xnn_bfloat16> packed_w_ref(g() * num_blocks * block_elems);

    const xnn_bfloat16 init_value = xnn_bfloat16_from_bits(UINT16_C(0x1234));
    const xnn_bfloat16 pad_value = xnn_bfloat16_from_bits(
        std::max(sr(), kr()) == 1 ? UINT16_C(0xDEAD) : 0);
    std::iota(weights.begin(), weights.end(), 1.0f);

    std::iota(bias.begin(), bias.end(), 0.5f);
    std::fill(packed_w.begin(), packed_w.end(), init_value);
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), pad_value);

    const float* bias_data = nullbias() ? nullptr : bias.data();

    // Compute reference results.
    xnn_pack_bf16_f32_gemm_gio_w(g(), n(), k(), nr(), kr(), sr(), n(),
                                 weights.data(), bias_data,
                                 /*scale=*/nullptr, packed_w_ref.data(),
                                 nr() * extra_bytes(), /*params=*/nullptr);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), n(),
          reinterpret_cast<const uint16_t*>(weights.data()),
          reinterpret_cast<const uint32_t*>(bias_data), /*scale=*/nullptr,
          reinterpret_cast<uint16_t*>(packed_w.data()), nr() * extra_bytes(),
          /*params=*/nullptr);

    // Verify results.
    for (size_t i = 0; i < packed_w.size(); i++) {
      // Ignore padding in N dimension.
      if (packed_w_ref[i] != pad_value) {
        ASSERT_EQ(packed_w[i], packed_w_ref[i])
            << "at position " << i << " / " << packed_w.size() << ", n " << n()
            << ", k " << k();
      }
    }
    if (extra_elems > 0) {
      for (size_t gi = 0; gi < g(); gi++) {
        for (size_t bi = 0; bi < num_blocks; bi++) {
          const size_t base =
              (gi * num_blocks + bi) * block_elems + nr() * (2 + packed_k());
          for (size_t i = 0; i < nr() * extra_elems; i++) {
            ASSERT_EQ(packed_w[base + i], init_value)
                << "extra element " << i << " at g " << gi << " block " << bi;
          }
        }
      }
    }
  }

  void Test_X16X32(xnn_x16_x32_packw_gemm_goi_ukernel_fn packw) const {
    assert(extra_bytes() % sizeof(xnn_bfloat16) == 0);
    const size_t extra_elems = extra_bytes() / sizeof(xnn_bfloat16);
    const size_t block_elems = nr() * (2 + packed_k() + extra_elems);
    const size_t num_blocks = packed_n() / nr();
    xnnpack::Buffer<xnn_bfloat16> weights(g() * n() * n_stride());
    xnnpack::Buffer<float> bias(g() * n());
    xnnpack::Buffer<xnn_bfloat16, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_elems);
    xnnpack::Buffer<xnn_bfloat16> packed_w_ref(g() * num_blocks * block_elems);

    const xnn_bfloat16 init_value = xnn_bfloat16_from_bits(UINT16_C(0x1234));
    const xnn_bfloat16 pad_value = xnn_bfloat16_from_bits(
        std::max(sr(), kr()) == 1 ? UINT16_C(0xDEAD) : 0);
    std::iota(weights.begin(), weights.end(), 1.0f);
    std::iota(bias.begin(), bias.end(), 0.5f);
    std::fill(packed_w.begin(), packed_w.end(), init_value);
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), pad_value);

    const float* bias_data = nullbias() ? nullptr : bias.data();

    // Compute reference results.
    xnn_pack_bf16_f32_gemm_goi_w(g(), n(), k(), nr(), kr(), sr(),
                                 /*n_stride=*/n_stride(), weights.data(),
                                 bias_data,
                                 /*scale=*/nullptr, packed_w_ref.data(),
                                 nr() * extra_bytes(), /*params=*/nullptr);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/n_stride(),
          reinterpret_cast<const uint16_t*>(weights.data()),
          reinterpret_cast<const uint32_t*>(bias_data), /*scale=*/nullptr,
          reinterpret_cast<uint16_t*>(packed_w.data()), nr() * extra_bytes(),
          /*params=*/nullptr);

    // Verify results.
    for (size_t i = 0; i < packed_w.size(); i++) {
      // Ignore padding in N dimension.
      if (packed_w_ref[i] != pad_value) {
        ASSERT_EQ(packed_w[i], packed_w_ref[i])
            << "at position " << i << " / " << packed_w.size() << ", n " << n()
            << ", k " << k();
      }
    }
    if (extra_elems > 0) {
      for (size_t gi = 0; gi < g(); gi++) {
        for (size_t bi = 0; bi < num_blocks; bi++) {
          const size_t base =
              (gi * num_blocks + bi) * block_elems + nr() * (2 + packed_k());
          for (size_t i = 0; i < nr() * extra_elems; i++) {
            ASSERT_EQ(packed_w[base + i], init_value)
                << "extra element " << i << " at g " << gi << " block " << bi;
          }
        }
      }
    }
  }

  void Test_X32(xnn_x32_packw_gemm_goi_ukernel_fn packw) const {
    assert(extra_bytes() % sizeof(uint32_t) == 0);
    const size_t extra_elems = extra_bytes() / sizeof(uint32_t);
    const size_t block_elems = nr() * (1 + packed_k() + extra_elems);
    const size_t num_blocks = packed_n() / nr();
    xnnpack::Buffer<uint32_t> weights(g() * n() * n_stride());
    xnnpack::Buffer<uint32_t> padded_weights(g() * n() * packed_k());
    xnnpack::Buffer<uint32_t> bias(g() * n());
    xnnpack::Buffer<uint32_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_elems);
    xnnpack::Buffer<uint32_t> packed_w_ref(g() * num_blocks * block_elems);

    const uint32_t init_value = UINT32_C(0x12345678);
    const uint32_t pad_value = UINT32_C(0xDEADBEEF);
    std::iota(weights.begin(), weights.end(), UINT32_C(0x00000001));
    std::iota(bias.begin(), bias.end(), UINT32_C(0x80000000));
    std::fill(packed_w.begin(), packed_w.end(), init_value);
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), pad_value);

    // Mandate zero-padding of weights to packed_k() in K dimension.
    std::fill(padded_weights.begin(), padded_weights.end(), 0);
    for (size_t gid = 0; gid < g(); gid++) {
      for (size_t i = 0; i < n(); i++) {
        for (size_t j = 0; j < k(); j++) {
          padded_weights[(gid * n() + i) * packed_k() + j] =
              weights[(gid * n() + i) * n_stride() + j];
        }
      }
    }

    const uint32_t* bias_data = nullbias() ? nullptr : bias.data();

    // Compute reference results.
    xnn_pack_f32_gemm_goi_w(
        g(), n(), packed_k(), nr(), kr(), sr(), /*n_stride=*/packed_k(),
        reinterpret_cast<const float*>(padded_weights.data()),
        reinterpret_cast<const float*>(bias_data),
        /*scale=*/nullptr, reinterpret_cast<float*>(packed_w_ref.data()),
        nr() * extra_bytes(), /*params=*/nullptr);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), /*n_stride=*/n_stride(),
          weights.data(), bias_data,
          /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          /*params=*/nullptr);

    // Verify results.
    for (size_t i = 0; i < packed_w.size(); i++) {
      // Ignore padding in N dimension.
      if (packed_w_ref[i] != pad_value) {
        ASSERT_EQ(packed_w[i], packed_w_ref[i])
            << "at position " << i << " / " << packed_w.size() << ", n " << n()
            << ", k " << k();
      }
    }
    if (extra_elems > 0) {
      for (size_t gi = 0; gi < g(); gi++) {
        for (size_t bi = 0; bi < num_blocks; bi++) {
          const size_t base =
              (gi * num_blocks + bi) * block_elems + nr() * (1 + packed_k());
          for (size_t i = 0; i < nr() * extra_elems; i++) {
            ASSERT_EQ(packed_w[base + i], init_value)
                << "extra element " << i << " at g " << gi << " block " << bi;
          }
        }
      }
    }
  }

  void TestGIO_X32(xnn_x32_packw_gemm_gio_ukernel_fn packw) const {
    assert(extra_bytes() % sizeof(uint32_t) == 0);
    const size_t extra_elems = extra_bytes() / sizeof(uint32_t);
    const size_t block_elems = nr() * (1 + packed_k() + extra_elems);
    const size_t num_blocks = packed_n() / nr();
    xnnpack::Buffer<uint32_t> weights(g() * n() * k());
    xnnpack::Buffer<uint32_t> padded_weights(g() * n() * packed_k());
    xnnpack::Buffer<uint32_t> bias(g() * n());
    xnnpack::Buffer<uint32_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_elems);
    xnnpack::Buffer<uint32_t> packed_w_ref(g() * num_blocks * block_elems);

    const uint32_t init_value = UINT32_C(0x12345678);
    const uint32_t pad_value = UINT32_C(0xDEADBEEF);
    std::iota(weights.begin(), weights.end(), UINT32_C(0x00000003));
    std::iota(bias.begin(), bias.end(), UINT32_C(0x80000000));
    std::fill(packed_w.begin(), packed_w.end(), init_value);
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), pad_value);

    // Mandate zero-padding of weights to packed_k() in K dimension.
    std::fill(padded_weights.begin(), padded_weights.end(), 0);
    for (size_t gid = 0; gid < g(); gid++) {
      for (size_t i = 0; i < n(); i++) {
        for (size_t j = 0; j < k(); j++) {
          padded_weights[(gid * n() + i) * packed_k() + j] =
              weights[(gid * n() + i) * k() + j];
        }
      }
    }

    const uint32_t* bias_data = nullbias() ? nullptr : bias.data();

    // Compute reference results.
    xnn_pack_f32_gemm_gio_w(
        g(), n(), packed_k(), nr(), kr(), sr(), n(),
        reinterpret_cast<const float*>(padded_weights.data()),
        reinterpret_cast<const float*>(bias_data),
        /*scale=*/nullptr, reinterpret_cast<float*>(packed_w_ref.data()),
        nr() * extra_bytes(), /*params=*/nullptr);

    // Call optimized micro-kernel.
    packw(g(), n(), k(), nr(), kr(), sr(), n(), weights.data(), bias_data,
          /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          /*params=*/nullptr);

    // Verify results.
    for (size_t i = 0; i < packed_w.size(); i++) {
      // Ignore padding in N dimension.
      if (packed_w_ref[i] != pad_value) {
        ASSERT_EQ(packed_w[i], packed_w_ref[i])
            << "kr " << kr() << " of kc " << k() << " packed_k " << packed_k()
            << "\n"
            << "nr " << nr() << " of nc " << n() << " packed_n " << packed_n()
            << "\n"
            << "at n " << i << " of " << packed_w.size();
      }
    }
    if (extra_elems > 0) {
      for (size_t gi = 0; gi < g(); gi++) {
        for (size_t bi = 0; bi < num_blocks; bi++) {
          const size_t base =
              (gi * num_blocks + bi) * block_elems + nr() * (1 + packed_k());
          for (size_t i = 0; i < nr() * extra_elems; i++) {
            ASSERT_EQ(packed_w[base + i], init_value)
                << "extra element " << i << " at g " << gi << " block " << bi;
          }
        }
      }
    }
  }

  void TestGIO_X16(xnn_x16_packw_gemm_gio_ukernel_fn packw) const {
    assert(extra_bytes() % sizeof(uint16_t) == 0);
    const size_t extra_elems = extra_bytes() / sizeof(uint16_t);
    const size_t block_elems = nr() * (1 + packed_k() + extra_elems);
    const size_t num_blocks = packed_n() / nr();
    xnnpack::Buffer<uint16_t> weights(g() * k() * k_stride());
    xnnpack::Buffer<uint16_t> padded_weights(g() * packed_k() * k_stride());
    xnnpack::Buffer<uint16_t> bias(g() * n());
    xnnpack::Buffer<uint16_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        g() * num_blocks * block_elems);
    xnnpack::Buffer<uint16_t> packed_w_ref(g() * num_blocks * block_elems);

    const uint16_t init_value = UINT16_C(0x1234);
    const uint16_t pad_value = UINT16_C(0xBEEF);
    std::iota(weights.begin(), weights.end(), UINT16_C(0x0003));
    std::iota(bias.begin(), bias.end(), UINT16_C(0x8000));
    std::fill(packed_w.begin(), packed_w.end(), init_value);
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), pad_value);

    std::fill(padded_weights.begin(), padded_weights.end(), 0);
    for (size_t gid = 0; gid < g(); gid++) {
      for (size_t j = 0; j < k(); j++) {
        for (size_t i = 0; i < n(); i++) {
          padded_weights[(gid * packed_k() + j) * k_stride() + i] =
              weights[(gid * k() + j) * k_stride() + i];
        }
      }
    }

    const uint16_t* bias_data = nullbias() ? nullptr : bias.data();

    xnn_pack_f16_gemm_gio_w(g(), n(), packed_k(), nr(), kr(), sr(), k_stride(),
                            padded_weights.data(), bias_data,
                            /*scale=*/nullptr, packed_w_ref.data(),
                            nr() * extra_bytes(), /*params=*/nullptr);

    packw(g(), n(), k(), nr(), kr(), sr(), k_stride(), weights.data(),
          bias_data, /*scale=*/nullptr, packed_w.data(), nr() * extra_bytes(),
          /*params=*/nullptr);

    for (size_t i = 0; i < packed_w.size(); i++) {
      if (packed_w_ref[i] != pad_value) {
        ASSERT_EQ(packed_w[i], packed_w_ref[i])
            << "at position " << i << " / " << packed_w.size() << ", n " << n()
            << ", k " << k();
      }
    }
    if (extra_elems > 0) {
      for (size_t gi = 0; gi < g(); gi++) {
        for (size_t bi = 0; bi < num_blocks; bi++) {
          const size_t base =
              (gi * num_blocks + bi) * block_elems + nr() * (1 + packed_k());
          for (size_t i = 0; i < nr() * extra_elems; i++) {
            ASSERT_EQ(packed_w[base + i], init_value)
                << "extra element " << i << " at g " << gi << " block " << bi;
          }
        }
      }
    }
  }

  void Test(xnn_qb4_packw_gemm_goi_ukernel_fn packw) const {
    size_t packed_k2 = round_up_po2(k(), kr() * sr() * 2);
    size_t k_num_blocks = packed_k2 / bl();
    size_t packed_k_bytes = packed_k2 / 2;
    size_t packed_weight_size =
        packed_n() * (packed_k_bytes + sizeof(float) +
                      k_num_blocks * sizeof(uint16_t) + sizeof(float));

    xnnpack::Buffer<uint8_t> weights(XNN_EXTRA_BYTES / sizeof(int8_t) +
                                     n() * k());
    xnnpack::Buffer<int32_t> bias(packed_n());
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w(
        packed_weight_size);
    xnnpack::Buffer<int8_t, XNN_ALLOCATION_ALIGNMENT> packed_w_ref(
        packed_weight_size);
    xnnpack::Buffer<xnn_bfloat16, XNN_ALLOCATION_ALIGNMENT> bf16_scales(
        n() * k_num_blocks);

    std::iota(weights.begin(), weights.end(), 0);
    std::iota(bias.begin(), bias.end(), UINT32_C(15));
    std::fill(packed_w.begin(), packed_w.end(), INT8_C(0));
    std::fill(packed_w_ref.begin(), packed_w_ref.end(), INT8_C(0));
    std::iota(bf16_scales.begin(), bf16_scales.end(), 3.75f);

    const int32_t* bias_data = nullbias() ? nullptr : bias.data();
    const xnn_bfloat16* scale_data = bf16_scales.data();
    const xnn_qs8_qc4w_packing_params packing_params = {
        1, static_cast<uint8_t>(kzp())};

    // Compute reference results.
    xnn_pack_qs8_qb4w_gemm_goi_w(
        /*g=*/1, n(), k(), nr(), kr(), sr(), bl(), /*n_stride=*/k(),
        weights.data(), nullptr,
        /*scale=*/scale_data, packed_w_ref.data(), sizeof(uint16_t) * nr(),
        /*extra_bytes=*/sizeof(float) * nr(), &packing_params);

    // fill in scale as second step (reference)
    size_t stride = nr() * (packed_k_bytes + k_num_blocks * sizeof(uint16_t) +
                            sizeof(float) + sizeof(float));
    size_t block_stride = (bl() / 2 + sizeof(uint16_t)) * nr();
    size_t start_offset =
        nr() * (packed_k_bytes / k_num_blocks + sizeof(float));
    xnn_init_blockwise_scale_bf16_params(
        /*channels=*/n(),
        /*channels_tile=*/nr(),
        /*stride=*/stride,
        /*num_blocks=*/k_num_blocks,
        /*block_stride=*/block_stride,
        /*scale=*/scale_data,
        /*packed_w=*/packed_w_ref.data() + start_offset);

    void* bias_start =
        (void*)((uintptr_t)packed_w_ref.data() + stride - nr() * sizeof(float));

    if (!nullbias()) {
      xnn_init_qs8_qc8w_scale_fp32_params(n(), nr(), stride, (float*)bias_data,
                                          bias_start);
    }

    // Call optimized micro-kernel.
    packw(/*g=*/1, n(), k(), nr(), kr(), sr(), bl(), /*n_stride=*/k(),
          weights.data(), bias_data,
          /*scale=*/scale_data, packed_w.data(), sizeof(uint16_t) * nr(),
          /*extra_bytes=*/sizeof(float) * nr(), &packing_params);

    const uint8_t* packed_data = (uint8_t*)packed_w.data();
    const uint8_t* packed_ref_data = (uint8_t*)packed_w_ref.data();

    // Compare Packed Tensors.
    for (size_t n_block_start = 0; n_block_start < packed_n();
         n_block_start += nr()) {
      // Number of output channels in this block
      size_t n_remainder = min(nr(), n() - n_block_start);
      // Check KScaledSums
      float* kscale_sum_start = (float*)packed_data;
      float* kscale_sum_ref_start = (float*)packed_ref_data;
      for (size_t ni = 0; ni < n_remainder; ni++) {
        EXPECT_EQ((float)kscale_sum_start[ni], (float)kscale_sum_ref_start[ni])
            << "kscaled sum at index: " << ni
            << " of n_block_start: " << n_block_start << "\n";
      }

      packed_data += nr() * sizeof(float);
      packed_ref_data += nr() * sizeof(float);

      for (size_t bl_start = 0; bl_start < k(); bl_start += bl()) {
        // Check nibbles
        size_t num_planes_block = bl() / (2 * kr());
        for (size_t pi = 0; pi < num_planes_block; pi += 1) {
          for (size_t ni = 0; ni < n_remainder; ni++) {
            for (size_t ki = 0; ki < 2 * kr(); ki++) {
              size_t i = (2 * kr()) * (nr() * pi + ni) + ki;
              uint8_t val_ref = ((i & 1) ? (uint8_t)packed_ref_data[i >> 1] >> 4
                                         : packed_ref_data[i >> 1] & 0xF);
              uint8_t val = ((i & 1) ? (uint8_t)packed_data[i >> 1] >> 4
                                     : packed_data[i >> 1] & 0xF);
              EXPECT_EQ(val_ref, val)
                  << " nibbles do not match location at \n"
                  << "nr_block_start: " << n_block_start << ", plane: " << pi
                  << "\n"
                  << " ni: " << ni << " ki: " << ki << " i: " << i << "\n";
            }
          }
        }
        packed_data += ((bl() * nr()) >> 1) * sizeof(uint8_t);
        packed_ref_data += ((bl() * nr()) >> 1) * sizeof(uint8_t);
        // check scales
        uint16_t* scales_start = (uint16_t*)packed_data;
        uint16_t* scales_ref_start = (uint16_t*)packed_ref_data;
        for (size_t ni = 0; ni < n_remainder; ni++) {
          // Packing divides the scales by 16, multiplying back is a bit easier
          // for readability
          EXPECT_EQ(math_cvt_fp32_bf16(scales_start[ni]) * 16,
                    math_cvt_fp32_bf16(scales_ref_start[ni]) * 16)
              << "n_block_start " << n_block_start << " ni " << ni;
        }

        packed_data += nr() * sizeof(uint16_t);
        packed_ref_data += nr() * sizeof(uint16_t);
      }
      // check bias
      uint32_t* bias_start = (uint32_t*)packed_data;
      uint32_t* bias_ref_start = (uint32_t*)packed_ref_data;
      for (size_t ni = 0; ni < nr(); ni++) {
        const uint32_t expected_bias =
            ni < n_remainder ? bias_ref_start[ni] : 0;
        EXPECT_EQ(bias_start[ni], expected_bias)
            << "n_block_start " << n_block_start << " ni " << ni;
      }
      packed_ref_data += nr() * sizeof(uint32_t);
      packed_data += nr() * sizeof(uint32_t);
    }
  }

 private:
  size_t g_{1};
  size_t n_{1};
  size_t nr_{1};
  size_t kr_{1};
  size_t sr_{1};
  size_t k_{1};
  size_t n_stride_{0};
  size_t k_stride_{0};
  size_t bl_{1};
  bool nullbias_{false};
  int32_t bias_offset_{0};
  bool nullkzp_{false};
  size_t extra_bytes_{0};
  size_t izp_{0};
  bool unsigned_weight_{false};
  size_t kzp_{8};
};

#endif  // XNNPACK_TEST_PACKW_MICROKERNEL_TESTER_H_
