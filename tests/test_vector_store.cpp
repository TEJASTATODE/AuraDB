#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "aura/distance.hpp"
#include "aura/vector_store.hpp"

using namespace aura;

TEST(VectorStore, AddAndReadBack) {
    VectorStore store(3, Metric::L2);
    const std::vector<float> v{1.0f, 2.0f, 3.0f};
    const InternalId i = store.add(42, v);

    EXPECT_EQ(i, 0u);
    EXPECT_EQ(store.size(), 1u);
    EXPECT_EQ(store.id_at(i), 42u);
    EXPECT_FLOAT_EQ(store.row(i)[0], 1.0f);
    EXPECT_FLOAT_EQ(store.row(i)[1], 2.0f);
    EXPECT_FLOAT_EQ(store.row(i)[2], 3.0f);
}

TEST(VectorStore, PaddingIsZeroAndRowsAreAligned) {
    VectorStore store(3, Metric::L2);
    EXPECT_EQ(store.padded_dim(), 16u);
    store.add(1, std::vector<float>{1.0f, 2.0f, 3.0f});
    store.add(2, std::vector<float>{4.0f, 5.0f, 6.0f});

    for (InternalId i = 0; i < 2; ++i) {
        const auto addr = reinterpret_cast<std::uintptr_t>(store.row(i));
        EXPECT_EQ(addr % kAlignment, 0u) << "row " << i << " is not 64-byte aligned";
        for (std::size_t d = 3; d < 16; ++d) {
            EXPECT_EQ(store.row(i)[d], 0.0f);
        }
    }
}

TEST(VectorStore, WrongDimensionThrowsAndChangesNothing) {
    VectorStore store(4, Metric::L2);
    EXPECT_THROW(store.add(1, std::vector<float>{1.0f, 2.0f}), std::invalid_argument);
    EXPECT_EQ(store.size(), 0u);
    EXPECT_FALSE(store.find(1).has_value());
}

TEST(VectorStore, DuplicateIdThrows) {
    VectorStore store(2, Metric::L2);
    store.add(7, std::vector<float>{1.0f, 1.0f});
    EXPECT_THROW(store.add(7, std::vector<float>{2.0f, 2.0f}), std::invalid_argument);
    EXPECT_EQ(store.size(), 1u);
}

TEST(VectorStore, ZeroDimensionIsRejected) {
    EXPECT_THROW(VectorStore(0, Metric::L2), std::invalid_argument);
}

TEST(VectorStore, GrowthKeepsAllData) {
    VectorStore store(5, Metric::L2);
    const std::size_t n = 5000;  // forces several reallocations
    for (std::size_t i = 0; i < n; ++i) {
        const float x = static_cast<float>(i);
        store.add(i * 10, std::vector<float>{x, x + 1, x + 2, x + 3, x + 4});
    }
    ASSERT_EQ(store.size(), n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto internal = store.find(i * 10);
        ASSERT_TRUE(internal.has_value());
        EXPECT_FLOAT_EQ(store.row(*internal)[0], static_cast<float>(i));
        EXPECT_FLOAT_EQ(store.row(*internal)[4], static_cast<float>(i) + 4.0f);
    }
}

TEST(VectorStore, CosineRowsAreNormalized) {
    VectorStore store(2, Metric::Cosine);
    store.add(1, std::vector<float>{3.0f, 4.0f});
    const float* r = store.row(0);
    EXPECT_FLOAT_EQ(r[0], 0.6f);
    EXPECT_FLOAT_EQ(r[1], 0.8f);
}

TEST(VectorStore, ReserveAvoidsRegrowth) {
    VectorStore store(8, Metric::L2);
    store.reserve(10000);
    const float* first_row_before = nullptr;
    for (std::size_t i = 0; i < 10000; ++i) {
        store.add(i, std::vector<float>(8, 1.0f));
        if (i == 0) first_row_before = store.row(0);
    }
    EXPECT_EQ(store.row(0), first_row_before);  // never moved
    EXPECT_GT(store.memory_bytes(), 10000u * 16u * sizeof(float) - 1);
}