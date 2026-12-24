#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "aura/database.hpp"
#include "aura/distance.hpp"
#include "aura/thread_pool.hpp"
#include "aura/tuner.hpp"

using namespace aura;
namespace fs = std::filesystem;

namespace {

// Clustered data, like real embeddings. Same centers_seed = same clusters
// (queries should come from the same clusters as the data, like real ones do).
std::vector<float> clustered(std::size_t n, std::size_t dim, unsigned seed, unsigned centers_seed = 0) {
    std::mt19937 crng(centers_seed);
    std::mt19937 rng(seed);
    std::normal_distribution<float> center(0.0f, 2.0f), noise(0.0f, 1.0f);
    std::vector<std::vector<float>> centers(40, std::vector<float>(dim));
    for (auto& c : centers)
        for (auto& x : c) x = center(crng);
    std::vector<float> data(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& c = centers[rng() % centers.size()];
        for (std::size_t d = 0; d < dim; ++d) data[i * dim + d] = c[d] + noise(rng);
    }
    return data;
}

std::string fresh_dir(const std::string& name) {
    const std::string d = ::testing::TempDir() + name;
    fs::remove_all(d);
    return d;
}

// Fill a database; return it plus the raw data for brute-force answers.
std::unique_ptr<Database> filled(const std::string& dir, std::size_t n, std::size_t dim,
                                 const std::vector<float>& data, std::size_t seal) {
    DatabaseOptions o;
    o.dim = dim;
    o.seal_threshold = seal;
    o.sync_every_write = false;
    o.threads = 2;
    o.hnsw.ef_construction = 40;  // a deliberately modest graph, so ef really matters
    o.hnsw.M = 8;
    auto db = Database::open(dir, o);
    std::vector<VectorId> ids(n);
    for (std::size_t i = 0; i < n; ++i) ids[i] = i;
    db->add_batch(ids, data);
    return db;
}

double measured_recall(const Database& db, const std::vector<float>& data, std::size_t n,
                       std::size_t dim, double target, std::size_t k = 10) {
    const auto queries = clustered(100, dim, 777);
    std::size_t hits = 0;
    for (std::size_t q = 0; q < 100; ++q) {
        const float* query = queries.data() + q * dim;
        std::vector<std::pair<float, VectorId>> all(n);
        for (std::size_t i = 0; i < n; ++i) all[i] = {l2_squared(query, data.data() + i * dim, dim), i};
        std::partial_sort(all.begin(), all.begin() + static_cast<long>(k), all.end());
        for (const auto& r : db.search_target(std::span<const float>(query, dim), k, target)) {
            for (std::size_t j = 0; j < k; ++j) hits += r.id == all[j].second;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(100 * k);
}

}  // namespace

TEST(Tuner, CurvePicksTheSmallestEfThatReachesTheTarget) {
    RecallCurve c;
    c.points = {{10, 0.80}, {16, 0.90}, {24, 0.95}, {32, 0.97}};
    EXPECT_EQ(c.ef_for(0.5), 10u);
    EXPECT_EQ(c.ef_for(0.90), 16u);
    EXPECT_EQ(c.ef_for(0.96), 32u);
    EXPECT_EQ(c.ef_for(0.99), 32u);  // unreachable: the largest measured ef
    EXPECT_DOUBLE_EQ(c.recall_for(0.92), 0.95);
    EXPECT_EQ(RecallCurve{}.ef_for(0.9), 64u);
}

TEST(Tuner, MeasuredCurveRisesWithEf) {
    const std::size_t dim = 32, n = 4000;
    const auto data = clustered(n, dim, 1);
    HnswIndex index(dim, Metric::L2, HnswParams{8, 40, 42});
    ThreadPool pool(2);
    std::vector<VectorId> ids(n);
    for (std::size_t i = 0; i < n; ++i) ids[i] = i;
    index.add_batch(ids, data, pool);
    const RecallCurve c = measure_recall_curve(index);
    ASSERT_GE(c.points.size(), 2u);
    for (const auto& [ef, r] : c.points) {
        EXPECT_GE(r, 0.0);
        EXPECT_LE(r, 1.0);
    }
    EXPECT_GT(c.points.back().second, c.points.front().second);
    EXPECT_GE(c.points.back().second, 0.98);
}

TEST(Tuner, SearchTargetMeetsTheRequestedRecall) {
    const std::size_t dim = 32, n = 6000;
    const auto data = clustered(n, dim, 2);
    auto db = filled(fresh_dir("aura_tuner_target"), n, dim, data, 2000);
    ASSERT_EQ(db->segment_count(), 3u);
    std::size_t last_ef = 0;
    for (double target : {0.80, 0.90, 0.97}) {
        const double got = measured_recall(*db, data, n, dim, target);
        EXPECT_GE(got, target - 0.04) << "target " << target;
        // A higher target never gets a smaller ef.
        const auto report = db->tuning_report(target);
        ASSERT_EQ(report.size(), 4u);  // active + 3 sealed
        std::size_t ef = 0;
        for (const auto& s : report) ef = std::max(ef, s.ef);
        EXPECT_GE(ef, last_ef);
        last_ef = ef;
    }
}

// Queries unlike the stored vectors (here: from other clusters) are harder.
// After seeing enough of them, AuraDB re-measures with them and meets the target.
TEST(Tuner, LearnsFromRealQueries) {
    const std::size_t dim = 32, n = 6000;
    const auto data = clustered(n, dim, 2);
    auto db = filled(fresh_dir("aura_tuner_learn"), n, dim, data, 2000);
    const auto warmup = clustered(40, dim, 900, /*centers_seed=*/1);  // other clusters
    for (std::size_t q = 0; q < 40; ++q) {
        db->search_target(std::span<const float>(warmup.data() + q * dim, dim), 10, 0.95);
    }
    for (const auto& s : db->tuning_report(0.95)) {
        if (s.ef != 0) EXPECT_TRUE(s.from_real_queries) << "segment " << s.segment;
    }
    // Fresh queries of the same kind now get the requested recall.
    const auto queries = clustered(100, dim, 901, 1);
    std::size_t hits = 0;
    for (std::size_t q = 0; q < 100; ++q) {
        const float* query = queries.data() + q * dim;
        std::vector<std::pair<float, VectorId>> all(n);
        for (std::size_t i = 0; i < n; ++i) all[i] = {l2_squared(query, data.data() + i * dim, dim), i};
        std::partial_sort(all.begin(), all.begin() + 10, all.end());
        for (const auto& r : db->search_target(std::span<const float>(query, dim), 10, 0.95)) {
            for (std::size_t j = 0; j < 10; ++j) hits += r.id == all[j].second;
        }
    }
    EXPECT_GE(static_cast<double>(hits) / 1000.0, 0.91);
}

TEST(Tuner, SmallActiveSegmentIsSearchedExactly) {
    const std::size_t dim = 16, n = 800;
    const auto data = clustered(n, dim, 3);
    auto db = filled(fresh_dir("aura_tuner_exact"), n, dim, data, 100'000);  // nothing sealed
    EXPECT_DOUBLE_EQ(measured_recall(*db, data, n, dim, 0.5), 1.0);
    const auto report = db->tuning_report();
    ASSERT_EQ(report.size(), 1u);
    EXPECT_EQ(report[0].ef, 0u);
    EXPECT_DOUBLE_EQ(report[0].recall, 1.0);
}

TEST(Tuner, WorksWithFiltersAndDeletes) {
    const std::size_t dim = 16, n = 3000;
    const auto data = clustered(n, dim, 4);
    DatabaseOptions o;
    o.dim = dim;
    o.seal_threshold = 1000;
    o.sync_every_write = false;
    o.exact_search_limit = 100;  // force the graph plan for the filter
    auto db = Database::open(fresh_dir("aura_tuner_filter"), o);
    for (std::size_t i = 0; i < n; ++i) {
        db->add(i, std::span<const float>(data.data() + i * dim, dim),
                Metadata{{"even", i % 2 == 0}});
    }
    for (VectorId i = 0; i < n; i += 10) db->remove(i);
    const Filter even = Filter::eq("even", true);
    const auto r = db->search_target(std::span<const float>(data.data() + 42 * dim, dim), 10, 0.95, &even);
    ASSERT_EQ(r.size(), 10u);
    EXPECT_EQ(r[0].id, 42u);
    for (const auto& x : r) {
        EXPECT_EQ(x.id % 2, 0u);
        EXPECT_NE(x.id % 10, 0u);
    }
}

TEST(Tuner, RejectsImpossibleTargets) {
    auto db = filled(fresh_dir("aura_tuner_bad"), 10, 4, clustered(10, 4, 5), 1000);
    const std::vector<float> q(4, 0.0f);
    EXPECT_THROW(db->search_target(q, 5, 0.0), std::invalid_argument);
    EXPECT_THROW(db->search_target(q, 5, 1.5), std::invalid_argument);
    EXPECT_NO_THROW(db->search_target(q, 5, 1.0));
}

// Self-tuning searches (which measure curves and learn queries) while a writer
// adds vectors and segments get sealed. Run under ThreadSanitizer.
TEST(Tuner, TuningWhileWriting) {
    const std::size_t dim = 16;
    const auto data = clustered(4000, dim, 6);
    const std::vector<float> first(data.begin(), data.begin() + 1500 * dim);
    auto db = filled(fresh_dir("aura_tuner_concurrent"), 1500, dim, first, 500);
    std::atomic<bool> stop{false};
    std::atomic<std::size_t> searches{0};
    std::thread writer([&] {
        for (VectorId id = 1500; id < 4000 && !stop; ++id) {
            db->add(id, std::span<const float>(data.data() + id * dim, dim));
        }
    });
    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&, r] {
            for (int i = 0; i < 60; ++i) {
                const std::size_t row = static_cast<std::size_t>(r * 60 + i) % 1500;
                db->search_target(std::span<const float>(data.data() + row * dim, dim), 10, 0.9);
                ++searches;
            }
        });
    }
    for (auto& t : readers) t.join();
    stop = true;
    writer.join();
    EXPECT_EQ(searches.load(), 240u);
    EXPECT_FALSE(db->tuning_report(0.9).empty());
}
