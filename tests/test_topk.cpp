#include <gtest/gtest.h>

#include <cmath>

#include "aura/topk.hpp"

using namespace aura;

TEST(TopK, KeepsTheKSmallestSorted) {
    TopK top(3);
    top.push(1, 5.0f);
    top.push(2, 1.0f);
    top.push(3, 9.0f);
    top.push(4, 3.0f);
    top.push(5, 2.0f);

    const auto r = top.take_sorted();
    ASSERT_EQ(r.size(), 3u);
    EXPECT_EQ(r[0].id, 2u);  // 1.0
    EXPECT_EQ(r[1].id, 5u);  // 2.0
    EXPECT_EQ(r[2].id, 4u);  // 3.0
}

TEST(TopK, FewerCandidatesThanK) {
    TopK top(10);
    top.push(7, 0.5f);
    top.push(8, 0.25f);
    const auto r = top.take_sorted();
    ASSERT_EQ(r.size(), 2u);
    EXPECT_EQ(r[0].id, 8u);
    EXPECT_EQ(r[1].id, 7u);
}

TEST(TopK, ZeroKKeepsNothing) {
    TopK top(0);
    top.push(1, 1.0f);
    EXPECT_TRUE(top.take_sorted().empty());
}

TEST(TopK, TiesBrokenBySmallerId) {
    TopK top(2);
    top.push(30, 1.0f);
    top.push(10, 1.0f);
    top.push(20, 1.0f);
    const auto r = top.take_sorted();
    ASSERT_EQ(r.size(), 2u);
    EXPECT_EQ(r[0].id, 10u);
    EXPECT_EQ(r[1].id, 20u);
}

TEST(TopK, ThresholdIsInfiniteUntilFull) {
    TopK top(2);
    EXPECT_TRUE(std::isinf(top.threshold()));
    top.push(1, 4.0f);
    EXPECT_TRUE(std::isinf(top.threshold()));
    top.push(2, 6.0f);
    EXPECT_FLOAT_EQ(top.threshold(), 6.0f);
}