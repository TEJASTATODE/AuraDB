#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "aura/distance.hpp"

using namespace aura;

TEST(Distance, L2SquaredKnownValue) {
    const std::vector<float> a{1.0f, 2.0f, 3.0f};
    const std::vector<float> b{4.0f, 6.0f, 3.0f};
    // (1-4)^2 + (2-6)^2 + (3-3)^2 = 9 + 16 + 0 = 25
    EXPECT_FLOAT_EQ(l2_squared(a.data(), b.data(), a.size()), 25.0f);
}

TEST(Distance, L2OfSameVectorIsZero) {
    const std::vector<float> a{0.5f, -1.5f, 2.0f, 7.0f};
    EXPECT_FLOAT_EQ(l2_squared(a.data(), a.data(), a.size()), 0.0f);
}

TEST(Distance, InnerProductKnownValue) {
    const std::vector<float> a{1.0f, 2.0f, 3.0f};
    const std::vector<float> b{4.0f, -5.0f, 6.0f};
    // 4 - 10 + 18 = 12
    EXPECT_FLOAT_EQ(inner_product(a.data(), b.data(), a.size()), 12.0f);
}

TEST(Distance, NormalizeGivesUnitLength) {
    std::vector<float> v{3.0f, 4.0f};
    normalize(v.data(), v.size());
    EXPECT_FLOAT_EQ(v[0], 0.6f);
    EXPECT_FLOAT_EQ(v[1], 0.8f);
    EXPECT_NEAR(std::sqrt(inner_product(v.data(), v.data(), v.size())), 1.0f, 1e-6f);
}

TEST(Distance, NormalizeZeroVectorStaysZero) {
    std::vector<float> v{0.0f, 0.0f, 0.0f};
    normalize(v.data(), v.size());
    for (float x : v) {
        EXPECT_EQ(x, 0.0f);
    }
}