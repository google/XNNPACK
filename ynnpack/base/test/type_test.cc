#include "ynnpack/base/type.h"

#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace ynn {

using testing::ElementsAre;

TEST(copy_n, int4x2) {
  const int8_t src[6] = {0, 1, 2, 3, 4, 5};
  int4x2 dst[3];
  copy_n(src, 0, 6, dst, 0);
  EXPECT_THAT(dst, ElementsAre(int4x2(0, 1), int4x2(2, 3), int4x2(4, 5)));
}

TEST(copy_n, int2x4) {
  const int8_t src[12] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
  int2x4 dst[3];
  copy_n(src, 0, 12, dst, 0);
  EXPECT_THAT(dst, ElementsAre(int2x4(0, 1, 2, 0), int2x4(1, 2, 0, 1),
                               int2x4(2, 0, 1, 2)));
}

TEST(generate_n, int4x2) {
  int i = 0;
  auto f = [&i]() { return i++; };
  int4x2 dst[3];
  generate_n(dst, 0, 6, f);
  EXPECT_THAT(dst, ElementsAre(int4x2(0, 1), int4x2(2, 3), int4x2(4, 5)));
}

TEST(generate_n, int2x4) {
  int i = 0;
  auto f = [&i]() { return (i++) % 3; };
  int2x4 dst[3];
  generate_n(dst, 0, 12, f);
  EXPECT_THAT(dst, ElementsAre(int2x4(0, 1, 2, 0), int2x4(1, 2, 0, 1),
                               int2x4(2, 0, 1, 2)));
}

TEST(promote_type, is_wider_and_lossless) {
  for (ynn_type type :
       {ynn_type_int2, ynn_type_uint2, ynn_type_int4, ynn_type_uint4,
        ynn_type_int8, ynn_type_uint8, ynn_type_int32, ynn_type_fp8_e5m2,
        ynn_type_fp8_e4m3, ynn_type_fp16, ynn_type_bf16, ynn_type_fp32,
        ynn_type_fp64}) {
    const ynn_type promoted = promote_type(type);
    if (promoted == type) continue;
    EXPECT_GT(type_size_bits(promoted), type_size_bits(type))
        << type << " -> " << promoted;
    EXPECT_TRUE(is_convert_lossless(type, promoted))
        << type << " -> " << promoted;
  }
}

}  // namespace ynn
