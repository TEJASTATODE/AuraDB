#include <gtest/gtest.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "aura/dataset.hpp"

using namespace aura;

TEST(Dataset, FvecsRoundTrip) {
    Matrix<float> m;
    m.rows = 3;
    m.cols = 4;
    m.data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

    const std::string path = ::testing::TempDir() + "aura_roundtrip.fvecs";
    save_fvecs(path, m);
    const auto loaded = load_fvecs(path);
    std::remove(path.c_str());

    EXPECT_EQ(loaded.rows, 3u);
    EXPECT_EQ(loaded.cols, 4u);
    EXPECT_EQ(loaded.data, m.data);
    EXPECT_FLOAT_EQ(loaded.row(2)[0], 9.0f);
}

TEST(Dataset, MaxRowsLimitsLoading) {
    Matrix<float> m;
    m.rows = 5;
    m.cols = 2;
    m.data = {1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
    const std::string path = ::testing::TempDir() + "aura_maxrows.fvecs";
    save_fvecs(path, m);
    const auto loaded = load_fvecs(path, 2);
    std::remove(path.c_str());
    EXPECT_EQ(loaded.rows, 2u);
}

TEST(Dataset, MissingFileThrows) {
    EXPECT_THROW(load_fvecs("/definitely/not/here.fvecs"), std::runtime_error);
}

TEST(Dataset, RecallAtK) {
    const std::vector<std::int32_t> truth{1, 2, 3, 4, 5};
    const std::vector<SearchResult> perfect{{1, 0}, {2, 0}, {3, 0}};
    const std::vector<SearchResult> partial{{1, 0}, {9, 0}, {3, 0}};
    const std::vector<SearchResult> none{{7, 0}, {8, 0}, {9, 0}};
    EXPECT_DOUBLE_EQ(recall_at_k(perfect, truth, 3), 1.0);
    EXPECT_NEAR(recall_at_k(partial, truth, 3), 2.0 / 3.0, 1e-12);
    EXPECT_DOUBLE_EQ(recall_at_k(none, truth, 3), 0.0);
}

TEST(Dataset, RecallWithTiesCountsEqualDistancesAsHits) {
    // True 3rd-nearest distance is 5.0. Our 3rd result is a DIFFERENT vector
    // at the same distance 5.0: a tie, so it is correct.
    const std::vector<SearchResult> got{{1, 1.0f}, {2, 3.0f}, {99, 5.0f}};
    EXPECT_DOUBLE_EQ(recall_at_k_with_ties(got, 5.0f, 3), 1.0);
    // A result farther than the true k-th neighbor is a real miss.
    const std::vector<SearchResult> worse{{1, 1.0f}, {2, 3.0f}, {99, 6.0f}};
    EXPECT_NEAR(recall_at_k_with_ties(worse, 5.0f, 3), 2.0 / 3.0, 1e-12);
}