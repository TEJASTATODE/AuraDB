// Proves the AVX2 kernels give the same answers as the scalar reference.
//
// "Same" means equal within a tiny tolerance: SIMD adds the numbers in a
// different order, and floating-point addition is not perfectly associative,
// so the last bits can differ. That is expected and harmless.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "aura/distance.hpp"

using namespace aura;

namespace {

std::vector<float> random_floats(std::mt19937& rng, std::size_t n) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

// Relative tolerance, with an absolute floor for results near zero.
void expect_close(float simd, float reference, std::size_t dim) {
    const float tol = 1e-5f * std::max(1.0f, std::fabs(reference));
    EXPECT_NEAR(simd, reference, tol) << "dim = " << dim;
}

}  // namespace

class Avx2Test : public ::testing::Test {
protected:
    void SetUp() override {
        if (!avx2::supported()) {
            GTEST_SKIP() << "CPU has no AVX2/FMA";
        }
    }
};

// Every dimension from 1 to 300: covers the 32-wide loop, the 8-wide loop,
// and the scalar leftover loop, in every combination.
TEST_F(Avx2Test, L2MatchesScalarForAllDims) {
    std::mt19937 rng(1);
    for (std::size_t dim = 1; dim <= 300; ++dim) {
        const auto a = random_floats(rng, dim);
        const auto b = random_floats(rng, dim);
        expect_close(avx2::l2_squared(a.data(), b.data(), dim),
                     scalar::l2_squared(a.data(), b.data(), dim), dim);
    }
}

TEST_F(Avx2Test, InnerProductMatchesScalarForAllDims) {
    std::mt19937 rng(2);
    for (std::size_t dim = 1; dim <= 300; ++dim) {
        const auto a = random_floats(rng, dim);
        const auto b = random_floats(rng, dim);
        expect_close(avx2::inner_product(a.data(), b.data(), dim),
                     scalar::inner_product(a.data(), b.data(), dim), dim);
    }
}

TEST_F(Avx2Test, CommonEmbeddingSizes) {
    std::mt19937 rng(3);
    for (std::size_t dim : {128u, 384u, 768u, 1024u, 1536u, 3072u}) {
        const auto a = random_floats(rng, dim);
        const auto b = random_floats(rng, dim);
        expect_close(avx2::l2_squared(a.data(), b.data(), dim),
                     scalar::l2_squared(a.data(), b.data(), dim), dim);
        expect_close(avx2::inner_product(a.data(), b.data(), dim),
                     scalar::inner_product(a.data(), b.data(), dim), dim);
    }
}

// Exact whole-number inputs (like SIFT): both versions must agree exactly.
TEST_F(Avx2Test, ExactForSmallIntegers) {
    std::mt19937 rng(4);
    std::uniform_int_distribution<int> dist(0, 255);
    std::vector<float> a(128), b(128);
    for (std::size_t i = 0; i < 128; ++i) {
        a[i] = static_cast<float>(dist(rng));
        b[i] = static_cast<float>(dist(rng));
    }
    EXPECT_EQ(avx2::l2_squared(a.data(), b.data(), 128), scalar::l2_squared(a.data(), b.data(), 128));
}

TEST_F(Avx2Test, UnalignedPointersWork) {
    std::mt19937 rng(5);
    const auto buf_a = random_floats(rng, 101);
    const auto buf_b = random_floats(rng, 101);
    // Start one float in: deliberately NOT 32-byte aligned.
    expect_close(avx2::l2_squared(buf_a.data() + 1, buf_b.data() + 1, 100),
                 scalar::l2_squared(buf_a.data() + 1, buf_b.data() + 1, 100), 100);
}

TEST(DistanceDispatch, PicksAvx2WhenSupported) {
    const std::string name = distance_kernels().name;
    EXPECT_EQ(name, avx2::supported() ? "avx2" : "scalar");
}