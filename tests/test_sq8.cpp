#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "aura/database.hpp"
#include "aura/distance.hpp"
#include "aura/flat_index.hpp"
#include "aura/hnsw_index.hpp"
#include "aura/sq8.hpp"
#include "aura/thread_pool.hpp"

using namespace aura;

namespace {

std::string temp_path(const std::string& name) { return ::testing::TempDir() + name; }

std::vector<float> random_vector(std::mt19937& rng, std::size_t dim) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = d(rng);
    return v;
}

// Random data in clusters, like real embeddings (pure noise is unrealistically hard).
std::vector<float> clustered_data(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> center(0.0f, 3.0f);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    std::vector<std::vector<float>> centers(32, std::vector<float>(dim));
    for (auto& c : centers)
        for (auto& x : c) x = center(rng);
    std::vector<float> data(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& c = centers[rng() % centers.size()];
        for (std::size_t d = 0; d < dim; ++d) data[i * dim + d] = c[d] + noise(rng);
    }
    return data;
}

std::unique_ptr<HnswIndex> build(const std::vector<float>& data, std::size_t dim, Metric metric) {
    auto index = std::make_unique<HnswIndex>(dim, metric);
    ThreadPool pool(2);
    std::vector<VectorId> ids(data.size() / dim);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = i;
    index->add_batch(ids, data, pool);
    return index;
}

double recall(const HnswIndex& index, const std::vector<float>& data, std::size_t dim,
              Metric metric, std::size_t ef) {
    FlatIndex exact(dim, metric);
    for (std::size_t i = 0; i < data.size() / dim; ++i)
        exact.add(i, std::span<const float>(data.data() + i * dim, dim));
    const std::size_t k = 10, nq = 100;
    const auto queries = clustered_data(nq, dim, 999);
    std::size_t hits = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        const std::span<const float> query(queries.data() + q * dim, dim);
        const auto truth = exact.search(query, k);
        for (const auto& r : index.search(query, k, ef))
            for (const auto& t : truth) hits += r.id == t.id;
    }
    return static_cast<double>(hits) / static_cast<double>(nq * k);
}

}  // namespace

// ---------- Quantizer ----------

TEST(Sq8, EncodeDecodeErrorIsAtMostHalfAStep) {
    const std::size_t dim = 20, pdim = padded_dim(dim), n = 500;
    std::mt19937 rng(1);
    std::vector<float> rows(n * pdim, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        const auto v = random_vector(rng, dim);
        std::copy(v.begin(), v.end(), rows.begin() + static_cast<long>(i * pdim));
    }
    const auto q = Sq8Quantizer::train(rows.data(), n, pdim, dim, pdim);
    ASSERT_EQ(q.padded_dim(), pdim);
    std::vector<std::uint8_t> code(pdim);
    std::vector<float> back(pdim);
    for (std::size_t i = 0; i < n; ++i) {
        q.encode(rows.data() + i * pdim, code.data());
        q.decode(code.data(), back.data());
        for (std::size_t d = 0; d < dim; ++d) {
            EXPECT_LE(std::abs(back[d] - rows[i * pdim + d]), q.scale()[d] * 0.5f + 1e-5f);
        }
        for (std::size_t d = dim; d < pdim; ++d) EXPECT_EQ(back[d], 0.0f);  // padding stays 0
    }
}

TEST(Sq8, ValuesOutsideTheTrainedRangeAreClamped) {
    const std::size_t pdim = 16;
    std::vector<float> rows(2 * pdim, 0.0f);
    rows[pdim] = 1.0f;  // dimension 0 ranges over [0, 1]
    const auto q = Sq8Quantizer::train(rows.data(), 2, pdim, pdim, pdim);
    std::vector<float> big(pdim, 0.0f), small(pdim, 0.0f);
    big[0] = 50.0f;
    small[0] = -50.0f;
    std::vector<std::uint8_t> code(pdim);
    q.encode(big.data(), code.data());
    EXPECT_EQ(code[0], 255);
    q.encode(small.data(), code.data());
    EXPECT_EQ(code[0], 0);
}

TEST(Sq8, Avx2KernelsMatchScalar) {
    if (!avx2::supported()) GTEST_SKIP() << "no AVX2 on this CPU";
    std::mt19937 rng(2);
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t n : {16u, 32u, 128u, 960u, 37u}) {
        const auto a = random_vector(rng, n);
        const auto s = random_vector(rng, n);
        std::vector<std::uint8_t> c(n);
        for (auto& x : c) x = static_cast<std::uint8_t>(byte(rng));
        const float l2s = sq8::scalar::l2(a.data(), s.data(), c.data(), n);
        const float l2v = sq8::avx2::l2(a.data(), s.data(), c.data(), n);
        EXPECT_NEAR(l2v, l2s, 1e-4f * std::max(1.0f, std::abs(l2s))) << n;
        const float ds = sq8::scalar::dot(a.data(), c.data(), n);
        const float dv = sq8::avx2::dot(a.data(), c.data(), n);
        EXPECT_NEAR(dv, ds, 1e-4f * std::max(1.0f, std::abs(ds))) << n;
    }
}

TEST(Sq8, ApproximateDistanceIsCloseToExact) {
    const std::size_t dim = 64, pdim = padded_dim(dim), n = 300;
    std::mt19937 rng(3);
    std::vector<float> rows(n * pdim, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        auto v = random_vector(rng, dim);
        std::copy(v.begin(), v.end(), rows.begin() + static_cast<long>(i * pdim));
    }
    const auto q = Sq8Quantizer::train(rows.data(), n, pdim, dim, pdim);
    std::vector<std::uint8_t> code(pdim);
    for (Metric metric : {Metric::L2, Metric::InnerProduct}) {
        std::vector<float> query(pdim, 0.0f);
        const auto v = random_vector(rng, dim);
        std::copy(v.begin(), v.end(), query.begin());
        const Sq8Query prepared = q.prepare(query.data(), metric);
        for (std::size_t i = 0; i < n; i += 7) {
            const float* row = rows.data() + i * pdim;
            q.encode(row, code.data());
            const float exact = metric == Metric::L2 ? l2_squared(query.data(), row, pdim)
                                                     : -inner_product(query.data(), row, pdim);
            const float approx = prepared.distance(code.data());
            EXPECT_NEAR(approx, exact, 0.03f * std::abs(exact) + 0.5f);
        }
    }
}

// ---------- Compressed HNSW ----------

TEST(Sq8Index, CompressedSearchKeepsRecallForEveryMetric) {
    const std::size_t dim = 48;
    const auto data = clustered_data(4000, dim, 4);
    for (Metric metric : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
        auto index = build(data, dim, metric);
        const double before = recall(*index, data, dim, metric, 64);
        index->compress();
        ASSERT_TRUE(index->is_compressed());
        EXPECT_EQ(index->code_bytes(), 4000 * padded_dim(dim));  // 1 byte per float
        const double after = recall(*index, data, dim, metric, 64);
        // Compression may cost at most 2 points of recall versus the float index.
        EXPECT_GE(after, before - 0.02) << "metric " << static_cast<int>(metric);
        EXPECT_GE(after, 0.80) << "metric " << static_cast<int>(metric);
    }
}

TEST(Sq8Index, ReturnedDistancesAreExact) {
    const std::size_t dim = 32;
    const auto data = clustered_data(1000, dim, 5);
    auto index = build(data, dim, Metric::L2);
    index->compress();
    std::mt19937 rng(6);
    const auto q = random_vector(rng, dim);
    for (const auto& r : index->search(q, 10, 64)) {
        const float* row = data.data() + r.id * dim;
        EXPECT_NEAR(r.distance, l2_squared(q.data(), row, dim), 1e-3f);  // re-ranked = exact
    }
}

TEST(Sq8Index, AddAndRemoveAfterCompressing) {
    const std::size_t dim = 32;
    const auto data = clustered_data(1500, dim, 7);
    auto index = build(data, dim, Metric::L2);
    index->compress();
    // New vectors are encoded with the trained quantizer, even far outside its range.
    std::vector<float> far(dim, 40.0f);
    index->add(100'000, far);
    EXPECT_EQ(index->code_bytes(), 1501 * padded_dim(dim));
    const auto r = index->search(far, 1, 64);
    ASSERT_FALSE(r.empty());
    EXPECT_EQ(r[0].id, 100'000u);
    ASSERT_TRUE(index->remove(100'000));
    EXPECT_NE(index->search(far, 1, 64)[0].id, 100'000u);
}

TEST(Sq8Index, FilterWorksWithCompression) {
    const std::size_t dim = 16;
    const auto data = clustered_data(1000, dim, 8);
    auto index = build(data, dim, Metric::L2);
    index->compress();
    const IdFilter even = [](VectorId id) { return id % 2 == 0; };
    std::mt19937 rng(9);
    const auto results = index->search(random_vector(rng, dim), 20, 64, &even);
    EXPECT_EQ(results.size(), 20u);
    for (const auto& r : results) EXPECT_EQ(r.id % 2, 0u);
}

// ---------- Format 3 ----------

TEST(Sq8Index, SaveLoadKeepsCodesMemoryMapped) {
    const std::size_t dim = 40;
    const auto data = clustered_data(2000, dim, 10);
    auto index = build(data, dim, Metric::Cosine);
    index->compress();
    const std::string path = temp_path("aura_sq8.aidx");
    index->save(path);  // format 3 is the default
    for (bool verify : {true, false}) {
        LoadOptions options;
        options.verify_checksum = verify;
        const auto loaded = HnswIndex::load(path, options);
        ASSERT_TRUE(loaded->is_compressed());
        EXPECT_EQ(loaded->code_bytes(), index->code_bytes());
        // Codes live in the mapped file: the heap holds far less than the original.
        EXPECT_LT(loaded->memory_bytes(), index->memory_bytes() / 4);
        std::mt19937 rng(11);
        for (int t = 0; t < 20; ++t) {
            const auto q = random_vector(rng, dim);
            const auto a = index->search(q, 10, 64);
            const auto b = loaded->search(q, 10, 64);
            ASSERT_EQ(a.size(), b.size());
            for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].id, b[i].id);
        }
    }
    std::remove(path.c_str());
}

TEST(Sq8Index, OlderFormatsStillWorkAndRefuseCompressedIndexes) {
    const std::size_t dim = 16;
    const auto data = clustered_data(500, dim, 12);
    auto index = build(data, dim, Metric::L2);
    const std::string path = temp_path("aura_v2_again.aidx");
    index->save(path, 2);  // uncompressed index in the old format: fine
    EXPECT_FALSE(HnswIndex::load(path)->is_compressed());
    index->compress();
    EXPECT_THROW(index->save(path, 2), std::invalid_argument);
    EXPECT_THROW(index->save(path, 1), std::invalid_argument);
    std::remove(path.c_str());
}

TEST(Sq8Index, DamagedSq8SectionIsDetected) {
    const std::size_t dim = 32;
    const auto data = clustered_data(1000, dim, 13);
    auto index = build(data, dim, Metric::L2);
    index->compress();
    const std::string path = temp_path("aura_sq8_bad.aidx");
    index->save(path);
    // The codes are the last section: damage a byte just before the trailer.
    const auto size = std::filesystem::file_size(path);
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(static_cast<std::streamoff>(size - 200));
        char c = 0;
        f.read(&c, 1);
        c = static_cast<char>(c ^ 0x5A);
        f.seekp(static_cast<std::streamoff>(size - 200));
        f.write(&c, 1);
    }
    EXPECT_THROW(HnswIndex::load(path), std::runtime_error);
    std::remove(path.c_str());
}

// ---------- Database ----------

TEST(Sq8Database, SealedSegmentsAreCompressedAndAccurate) {
    const std::string dir = temp_path("aura_sq8_db");
    std::filesystem::remove_all(dir);
    const std::size_t dim = 32, n = 1200;
    const auto data = clustered_data(n, dim, 14);
    DatabaseOptions options;
    options.dim = dim;
    options.seal_threshold = 400;
    options.sync_every_write = false;
    options.threads = 2;
    {
        auto db = Database::open(dir, options);
        for (std::size_t i = 0; i < n; ++i)
            db->add(i, std::span<const float>(data.data() + i * dim, dim));
        EXPECT_EQ(db->segment_count(), 3u);
        db->sync();
    }
    // Every segment file on disk holds SQ8 codes.
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".aidx") {
            EXPECT_TRUE(HnswIndex::load(e.path().string())->is_compressed()) << e.path();
        }
    }
    auto db = Database::open(dir, options);
    std::size_t found = 0;
    for (std::size_t i = 0; i < n; i += 10) {
        const auto r = db->search(std::span<const float>(data.data() + i * dim, dim), 1, 64);
        found += !r.empty() && r[0].id == i;
    }
    EXPECT_GE(found, 118u);  // >= 98% of 120 vectors find themselves
    EXPECT_TRUE(db->compact());
    EXPECT_EQ(db->segment_count(), 1u);
    found = 0;
    for (std::size_t i = 0; i < n; i += 10) {
        const auto r = db->search(std::span<const float>(data.data() + i * dim, dim), 1, 64);
        found += !r.empty() && r[0].id == i;
    }
    EXPECT_GE(found, 118u);
}
