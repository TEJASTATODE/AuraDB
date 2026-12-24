#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

#include "aura/distance.hpp"
#include "aura/flat_index.hpp"

using namespace aura;

namespace {

std::vector<float> random_vector(std::mt19937& rng, std::size_t dim) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = dist(rng);
    return v;
}

// Deliberately naive reference: compute every distance, sort everything.
std::vector<VectorId> brute_force(const std::vector<std::vector<float>>& data,
                                  const std::vector<float>& q, Metric metric, std::size_t k) {
    std::vector<std::pair<float, VectorId>> all;
    for (std::size_t i = 0; i < data.size(); ++i) {
        std::vector<float> a = data[i];
        std::vector<float> b = q;
        float d = 0.0f;
        if (metric == Metric::L2) {
            d = l2_squared(a.data(), b.data(), a.size());
        } else if (metric == Metric::InnerProduct) {
            d = -inner_product(a.data(), b.data(), a.size());
        } else {
            normalize(a.data(), a.size());
            normalize(b.data(), b.size());
            d = 1.0f - inner_product(a.data(), b.data(), a.size());
        }
        all.emplace_back(d, static_cast<VectorId>(i));
    }
    std::sort(all.begin(), all.end());
    std::vector<VectorId> ids;
    for (std::size_t i = 0; i < std::min(k, all.size()); ++i) ids.push_back(all[i].second);
    return ids;
}

}  // namespace

class FlatIndexMetricTest : public ::testing::TestWithParam<Metric> {};

TEST_P(FlatIndexMetricTest, MatchesBruteForce) {
    const Metric metric = GetParam();
    const std::size_t dim = 37;  // not a multiple of 16: exercises padding
    const std::size_t n = 500;
    const std::size_t k = 10;
    std::mt19937 rng(42);

    std::vector<std::vector<float>> data;
    FlatIndex index(dim, metric);
    for (std::size_t i = 0; i < n; ++i) {
        data.push_back(random_vector(rng, dim));
        index.add(i, data.back());
    }

    for (int t = 0; t < 20; ++t) {
        const auto q = random_vector(rng, dim);
        const auto got = index.search(q, k);
        const auto expected = brute_force(data, q, metric, k);
        ASSERT_EQ(got.size(), expected.size());
        for (std::size_t i = 0; i < k; ++i) {
            EXPECT_EQ(got[i].id, expected[i]) << "query " << t << ", rank " << i;
        }
        for (std::size_t i = 1; i < got.size(); ++i) {
            EXPECT_LE(got[i - 1].distance, got[i].distance) << "results not sorted";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(AllMetrics, FlatIndexMetricTest,
                         ::testing::Values(Metric::L2, Metric::InnerProduct, Metric::Cosine));

TEST(FlatIndex, QueryingAStoredVectorFindsItselfFirst) {
    std::mt19937 rng(7);
    FlatIndex index(16, Metric::L2);
    std::vector<std::vector<float>> data;
    for (std::size_t i = 0; i < 100; ++i) {
        data.push_back(random_vector(rng, 16));
        index.add(1000 + i, data.back());
    }
    const auto r = index.search(data[37], 1);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0].id, 1037u);
    EXPECT_FLOAT_EQ(r[0].distance, 0.0f);
}

TEST(FlatIndex, KLargerThanSizeReturnsEverything) {
    FlatIndex index(2, Metric::L2);
    index.add(1, std::vector<float>{0.0f, 0.0f});
    index.add(2, std::vector<float>{1.0f, 1.0f});
    EXPECT_EQ(index.search(std::vector<float>{0.0f, 0.0f}, 50).size(), 2u);
}

TEST(FlatIndex, EmptyIndexReturnsNothing) {
    FlatIndex index(4, Metric::L2);
    EXPECT_TRUE(index.search(std::vector<float>(4, 1.0f), 10).empty());
}

TEST(FlatIndex, WrongQueryDimensionThrows) {
    FlatIndex index(4, Metric::L2);
    index.add(1, std::vector<float>(4, 1.0f));
    EXPECT_THROW(index.search(std::vector<float>(3, 1.0f), 1), std::invalid_argument);
}

TEST(FlatIndex, SearchBatchMatchesSingleSearch) {
    std::mt19937 rng(11);
    const std::size_t dim = 24;
    FlatIndex index(dim, Metric::L2);
    for (std::size_t i = 0; i < 2000; ++i) {
        index.add(i, random_vector(rng, dim));
    }
    const std::size_t nq = 37;
    std::vector<float> queries;
    for (std::size_t q = 0; q < nq; ++q) {
        const auto v = random_vector(rng, dim);
        queries.insert(queries.end(), v.begin(), v.end());
    }

    ThreadPool pool(4);
    const auto batch = index.search_batch(queries, nq, 10, pool);
    ASSERT_EQ(batch.size(), nq);
    for (std::size_t q = 0; q < nq; ++q) {
        const auto single = index.search(std::span<const float>(queries).subspan(q * dim, dim), 10);
        ASSERT_EQ(batch[q].size(), single.size());
        for (std::size_t i = 0; i < single.size(); ++i) {
            EXPECT_EQ(batch[q][i].id, single[i].id);
            EXPECT_EQ(batch[q][i].distance, single[i].distance);
        }
    }
}

TEST(FlatIndex, SearchBatchRejectsWrongSize) {
    FlatIndex index(4, Metric::L2);
    ThreadPool pool(2);
    EXPECT_THROW(index.search_batch(std::vector<float>(7, 0.0f), 2, 1, pool), std::invalid_argument);
}