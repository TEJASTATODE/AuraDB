#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

#include "aura/flat_index.hpp"
#include "aura/hnsw_index.hpp"

using namespace aura;

namespace {

std::vector<float> random_vector(std::mt19937& rng, std::size_t dim) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = dist(rng);
    return v;
}

// Builds the same data into HNSW and Flat, then measures HNSW recall@k
// against Flat (the exact answer).
double measure_recall(Metric metric, std::size_t n, std::size_t dim, std::size_t ef,
                      std::size_t num_queries = 100, std::size_t k = 10) {
    std::mt19937 rng(123);
    HnswIndex hnsw(dim, metric);
    FlatIndex flat(dim, metric);
    for (std::size_t i = 0; i < n; ++i) {
        const auto v = random_vector(rng, dim);
        hnsw.add(i, v);
        flat.add(i, v);
    }
    std::size_t hits = 0;
    for (std::size_t q = 0; q < num_queries; ++q) {
        const auto query = random_vector(rng, dim);
        const auto exact = flat.search(query, k);
        const auto approx = hnsw.search(query, k, ef);
        for (const auto& a : approx) {
            for (const auto& e : exact) {
                if (a.id == e.id) {
                    ++hits;
                    break;
                }
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(num_queries * k);
}

}  // namespace

TEST(Hnsw, EmptyIndexReturnsNothing) {
    HnswIndex index(8, Metric::L2);
    EXPECT_TRUE(index.search(std::vector<float>(8, 0.0f), 5).empty());
    EXPECT_EQ(index.max_level(), -1);
}

TEST(Hnsw, SingleVector) {
    HnswIndex index(3, Metric::L2);
    index.add(77, std::vector<float>{1.0f, 2.0f, 3.0f});
    const auto r = index.search(std::vector<float>{1.0f, 2.0f, 3.0f}, 5);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0].id, 77u);
    EXPECT_FLOAT_EQ(r[0].distance, 0.0f);
}

TEST(Hnsw, RejectsBadInput) {
    EXPECT_THROW(HnswIndex(4, Metric::L2, HnswParams{1, 200, 42}), std::invalid_argument);
    HnswIndex index(4, Metric::L2);
    EXPECT_THROW(index.add(1, std::vector<float>(3, 0.0f)), std::invalid_argument);
    index.add(1, std::vector<float>(4, 0.0f));
    EXPECT_THROW(index.add(1, std::vector<float>(4, 1.0f)), std::invalid_argument);
    EXPECT_THROW(index.search(std::vector<float>(5, 0.0f), 1), std::invalid_argument);
}

TEST(Hnsw, HighRecallL2) {
    EXPECT_GE(measure_recall(Metric::L2, 5000, 32, 100), 0.95);
}

TEST(Hnsw, HighRecallCosine) {
    EXPECT_GE(measure_recall(Metric::Cosine, 5000, 32, 100), 0.95);
}

TEST(Hnsw, HighRecallInnerProduct) {
    // Inner product is harder for graphs (it is not a true distance); a
    // slightly lower bar is normal.
    EXPECT_GE(measure_recall(Metric::InnerProduct, 5000, 32, 200), 0.90);
}

TEST(Hnsw, LargerEfGivesBetterRecall) {
    const double low = measure_recall(Metric::L2, 5000, 32, 10);
    const double high = measure_recall(Metric::L2, 5000, 32, 200);
    EXPECT_GT(high, low);
    EXPECT_GE(high, 0.97);
}

TEST(Hnsw, FindsEveryStoredVectorItself) {
    std::mt19937 rng(9);
    const std::size_t n = 2000, dim = 16;
    HnswIndex index(dim, Metric::L2);
    std::vector<std::vector<float>> data;
    for (std::size_t i = 0; i < n; ++i) {
        data.push_back(random_vector(rng, dim));
        index.add(i, data.back());
    }
    std::size_t found = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto r = index.search(data[i], 1, 50);
        if (!r.empty() && r[0].id == i) ++found;
    }
    EXPECT_GE(static_cast<double>(found) / n, 0.99);
}

TEST(Hnsw, GraphInvariantsHold) {
    std::mt19937 rng(5);
    const std::size_t n = 3000, dim = 16;
    HnswParams p;
    p.M = 8;
    HnswIndex index(dim, Metric::L2, p);
    for (std::size_t i = 0; i < n; ++i) index.add(i, random_vector(rng, dim));

    for (std::size_t node = 0; node < n; ++node) {
        for (int level = 0; level <= index.max_level(); ++level) {
            const auto links = index.neighbors(static_cast<InternalId>(node), level);
            const std::size_t limit = level == 0 ? 2 * p.M : p.M;
            ASSERT_LE(links.size(), limit) << "node " << node << " level " << level;
            std::set<InternalId> unique(links.begin(), links.end());
            ASSERT_EQ(unique.size(), links.size()) << "duplicate link at node " << node;
            for (InternalId nb : links) {
                ASSERT_LT(nb, n) << "link to a node that doesn't exist";
                ASSERT_NE(nb, node) << "self-link at node " << node;
            }
        }
        // Every node must be reachable: it needs at least one link on layer 0.
        ASSERT_GT(index.neighbors(static_cast<InternalId>(node), 0).size(), 0u) << node;
    }
}

TEST(Hnsw, SameSeedSameResults) {
    std::mt19937 rng_a(1), rng_b(1);
    HnswIndex a(16, Metric::L2), b(16, Metric::L2);
    for (std::size_t i = 0; i < 1000; ++i) {
        a.add(i, random_vector(rng_a, 16));
        b.add(i, random_vector(rng_b, 16));
    }
    std::mt19937 qrng(2);
    for (int t = 0; t < 20; ++t) {
        const auto q = random_vector(qrng, 16);
        const auto ra = a.search(q, 10);
        const auto rb = b.search(q, 10);
        ASSERT_EQ(ra.size(), rb.size());
        for (std::size_t i = 0; i < ra.size(); ++i) EXPECT_EQ(ra[i].id, rb[i].id);
    }
}

TEST(Hnsw, SearchBatchMatchesSingleSearch) {
    std::mt19937 rng(4);
    const std::size_t dim = 16;
    HnswIndex index(dim, Metric::L2);
    for (std::size_t i = 0; i < 3000; ++i) index.add(i, random_vector(rng, dim));
    const std::size_t nq = 50;
    std::vector<float> queries;
    for (std::size_t q = 0; q < nq; ++q) {
        const auto v = random_vector(rng, dim);
        queries.insert(queries.end(), v.begin(), v.end());
    }
    ThreadPool pool(4);
    const auto batch = index.search_batch(queries, nq, 10, 64, pool);
    for (std::size_t q = 0; q < nq; ++q) {
        const auto single =
            index.search(std::span<const float>(queries).subspan(q * dim, dim), 10, 64);
        ASSERT_EQ(batch[q].size(), single.size());
        for (std::size_t i = 0; i < single.size(); ++i) EXPECT_EQ(batch[q][i].id, single[i].id);
    }
}

// ---------- Parallel build (Step 3B) ----------

namespace {

struct Dataset {
    std::vector<VectorId> ids;
    std::vector<float> data;  // n * dim, back to back
};

Dataset make_dataset(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    Dataset d;
    for (std::size_t i = 0; i < n; ++i) {
        d.ids.push_back(i);
        const auto v = random_vector(rng, dim);
        d.data.insert(d.data.end(), v.begin(), v.end());
    }
    return d;
}

double recall_vs_flat(const HnswIndex& hnsw, const Dataset& d, std::size_t dim, std::size_t ef) {
    FlatIndex flat(dim, Metric::L2);
    for (std::size_t i = 0; i < d.ids.size(); ++i) {
        flat.add(d.ids[i], std::span<const float>(d.data).subspan(i * dim, dim));
    }
    std::mt19937 rng(999);
    std::size_t hits = 0;
    const std::size_t nq = 100, k = 10;
    for (std::size_t q = 0; q < nq; ++q) {
        const auto query = random_vector(rng, dim);
        const auto exact = flat.search(query, k);
        for (const auto& a : hnsw.search(query, k, ef)) {
            for (const auto& e : exact) {
                if (a.id == e.id) {
                    ++hits;
                    break;
                }
            }
        }
    }
    return static_cast<double>(hits) / static_cast<double>(nq * k);
}

}  // namespace

TEST(HnswParallel, BuildGivesHighRecall) {
    const std::size_t dim = 32;
    const auto d = make_dataset(5000, dim, 77);
    HnswIndex index(dim, Metric::L2);
    ThreadPool pool(4);
    index.add_batch(d.ids, d.data, pool);
    EXPECT_EQ(index.size(), 5000u);
    EXPECT_GE(recall_vs_flat(index, d, dim, 100), 0.95);
}

TEST(HnswParallel, GraphInvariantsHold) {
    const std::size_t dim = 16;
    const auto d = make_dataset(4000, dim, 3);
    HnswParams p;
    p.M = 8;
    HnswIndex index(dim, Metric::L2, p);
    ThreadPool pool(8);
    index.add_batch(d.ids, d.data, pool);

    for (std::size_t node = 0; node < d.ids.size(); ++node) {
        for (int level = 0; level <= index.max_level(); ++level) {
            const auto links = index.neighbors(static_cast<InternalId>(node), level);
            ASSERT_LE(links.size(), level == 0 ? 2 * p.M : p.M);
            std::set<InternalId> unique(links.begin(), links.end());
            ASSERT_EQ(unique.size(), links.size());
            for (InternalId nb : links) {
                ASSERT_LT(nb, d.ids.size());
                ASSERT_NE(nb, node);
            }
        }
        ASSERT_GT(index.neighbors(static_cast<InternalId>(node), 0).size(), 0u) << node;
    }
}

TEST(HnswParallel, DuplicateIdsAddNothing) {
    HnswIndex index(4, Metric::L2);
    ThreadPool pool(2);
    index.add(5, std::vector<float>(4, 1.0f));

    const std::vector<VectorId> dup_in_batch{1, 2, 1};
    EXPECT_THROW(index.add_batch(dup_in_batch, std::vector<float>(12, 0.0f), pool),
                 std::invalid_argument);
    const std::vector<VectorId> dup_existing{7, 5};
    EXPECT_THROW(index.add_batch(dup_existing, std::vector<float>(8, 0.0f), pool),
                 std::invalid_argument);
    EXPECT_EQ(index.size(), 1u);  // nothing from either failed batch was added
}

TEST(HnswParallel, MixesWithSingleAdds) {
    const std::size_t dim = 16;
    auto d = make_dataset(3000, dim, 21);
    HnswIndex index(dim, Metric::L2);
    ThreadPool pool(4);
    // First 1000 one by one, the rest in two batches.
    for (std::size_t i = 0; i < 1000; ++i) {
        index.add(d.ids[i], std::span<const float>(d.data).subspan(i * dim, dim));
    }
    const std::span<const VectorId> ids(d.ids);
    const std::span<const float> data(d.data);
    index.add_batch(ids.subspan(1000, 1000), data.subspan(1000 * dim, 1000 * dim), pool);
    index.add_batch(ids.subspan(2000, 1000), data.subspan(2000 * dim, 1000 * dim), pool);
    EXPECT_EQ(index.size(), 3000u);
    EXPECT_GE(recall_vs_flat(index, d, dim, 100), 0.95);
}

TEST(HnswParallel, EmptyBatchIsFine) {
    HnswIndex index(4, Metric::L2);
    ThreadPool pool(2);
    index.add_batch({}, {}, pool);
    EXPECT_EQ(index.size(), 0u);
}

// ---------- Deletes (Step 3C) ----------

TEST(HnswDelete, DeletedVectorsNeverAppearInResults) {
    const std::size_t dim = 16;
    const auto d = make_dataset(3000, dim, 31);
    HnswIndex index(dim, Metric::L2);
    ThreadPool pool(4);
    index.add_batch(d.ids, d.data, pool);

    // Delete every 3rd vector.
    for (std::size_t i = 0; i < d.ids.size(); i += 3) {
        ASSERT_TRUE(index.remove(d.ids[i]));
    }
    EXPECT_EQ(index.deleted_count(), 1000u);

    std::mt19937 rng(8);
    for (int t = 0; t < 50; ++t) {
        for (const auto& r : index.search(random_vector(rng, dim), 10, 64)) {
            EXPECT_NE(r.id % 3, 0u) << "deleted id " << r.id << " was returned";
        }
    }
}

TEST(HnswDelete, RecallStaysHighAmongLiveVectors) {
    const std::size_t dim = 16;
    const auto d = make_dataset(4000, dim, 41);
    HnswIndex index(dim, Metric::L2);
    ThreadPool pool(4);
    index.add_batch(d.ids, d.data, pool);

    // Delete 20%, then compare against an exact search over the live 80%.
    FlatIndex live(dim, Metric::L2);
    for (std::size_t i = 0; i < d.ids.size(); ++i) {
        if (i % 5 == 0) {
            index.remove(d.ids[i]);
        } else {
            live.add(d.ids[i], std::span<const float>(d.data).subspan(i * dim, dim));
        }
    }
    std::mt19937 rng(12);
    std::size_t hits = 0;
    const std::size_t nq = 100, k = 10;
    for (std::size_t q = 0; q < nq; ++q) {
        const auto query = random_vector(rng, dim);
        const auto exact = live.search(query, k);
        for (const auto& a : index.search(query, k, 100)) {
            for (const auto& e : exact) {
                if (a.id == e.id) {
                    ++hits;
                    break;
                }
            }
        }
    }
    EXPECT_GE(static_cast<double>(hits) / (nq * k), 0.95);
}

TEST(HnswDelete, RemoveUnknownOrTwiceReturnsFalse) {
    HnswIndex index(4, Metric::L2);
    index.add(1, std::vector<float>(4, 1.0f));
    EXPECT_FALSE(index.remove(99));
    EXPECT_TRUE(index.remove(1));
    EXPECT_FALSE(index.remove(1));
    EXPECT_TRUE(index.is_deleted(1));
    EXPECT_FALSE(index.is_deleted(99));
}

TEST(HnswDelete, DeletingTheEntryPointStillWorks) {
    // The entry point is the first node here (single-node graph grows from it).
    const std::size_t dim = 8;
    const auto d = make_dataset(500, dim, 51);
    HnswIndex index(dim, Metric::L2);
    for (std::size_t i = 0; i < d.ids.size(); ++i) {
        index.add(d.ids[i], std::span<const float>(d.data).subspan(i * dim, dim));
    }
    for (std::size_t i = 0; i < 250; ++i) index.remove(d.ids[i]);  // first half
    std::mt19937 rng(3);
    const auto r = index.search(random_vector(rng, dim), 10, 64);
    EXPECT_EQ(r.size(), 10u);
    for (const auto& x : r) EXPECT_GE(x.id, 250u);
}

TEST(HnswDelete, AllDeletedReturnsNothing) {
    HnswIndex index(4, Metric::L2);
    index.add(1, std::vector<float>(4, 1.0f));
    index.add(2, std::vector<float>(4, 2.0f));
    index.remove(1);
    index.remove(2);
    EXPECT_TRUE(index.search(std::vector<float>(4, 1.0f), 5).empty());
}