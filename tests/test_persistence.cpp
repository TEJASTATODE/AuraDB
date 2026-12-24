#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "aura/hnsw_index.hpp"
#include "aura/io.hpp"

using namespace aura;

namespace {

std::vector<float> random_vector(std::mt19937& rng, std::size_t dim) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = dist(rng);
    return v;
}

std::string temp_path(const std::string& name) { return ::testing::TempDir() + name; }

// Builds an index with n vectors (ids 0..n-1) using several threads.
std::unique_ptr<HnswIndex> build(std::size_t n, std::size_t dim, Metric metric, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<VectorId> ids;
    std::vector<float> data;
    for (std::size_t i = 0; i < n; ++i) {
        ids.push_back(i);
        const auto v = random_vector(rng, dim);
        data.insert(data.end(), v.begin(), v.end());
    }
    auto index = std::make_unique<HnswIndex>(dim, metric);
    ThreadPool pool(4);
    index->add_batch(ids, data, pool);
    return index;
}

void flip_byte(const std::string& path, std::uintmax_t offset) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(static_cast<std::streamoff>(offset));
    char c;
    f.read(&c, 1);
    c = static_cast<char>(c ^ 0x5A);
    f.seekp(static_cast<std::streamoff>(offset));
    f.write(&c, 1);
}

}  // namespace

TEST(Crc32, KnownValue) {
    // The standard CRC-32 check value for the ASCII string "123456789".
    const char* s = "123456789";
    EXPECT_EQ(crc32_update(0, s, 9), 0xCBF43926u);
    // Chaining in pieces gives the same result as one call.
    EXPECT_EQ(crc32_update(crc32_update(0, s, 4), s + 4, 5), 0xCBF43926u);
}

TEST(Persistence, RoundTripGivesIdenticalResults) {
    const std::size_t dim = 24;
    auto original = build(3000, dim, Metric::L2, 1);
    for (VectorId id = 0; id < 3000; id += 7) original->remove(id);

    const std::string path = temp_path("aura_roundtrip.aidx");
    original->save(path);
    const auto loaded = HnswIndex::load(path);

    EXPECT_EQ(loaded->size(), original->size());
    EXPECT_EQ(loaded->dim(), original->dim());
    EXPECT_EQ(loaded->max_level(), original->max_level());
    EXPECT_EQ(loaded->deleted_count(), original->deleted_count());
    EXPECT_TRUE(loaded->is_deleted(7));

    std::mt19937 rng(2);
    for (int t = 0; t < 50; ++t) {
        const auto q = random_vector(rng, dim);
        const auto a = original->search(q, 10, 64);
        const auto b = loaded->search(q, 10, 64);
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_EQ(a[i].id, b[i].id);
            EXPECT_EQ(a[i].distance, b[i].distance);
        }
    }
    std::remove(path.c_str());
}

TEST(Persistence, CosineRoundTrip) {
    const std::size_t dim = 16;
    auto original = build(1500, dim, Metric::Cosine, 3);
    const std::string path = temp_path("aura_cosine.aidx");
    original->save(path);
    const auto loaded = HnswIndex::load(path);
    std::mt19937 rng(4);
    for (int t = 0; t < 30; ++t) {
        const auto q = random_vector(rng, dim);
        const auto a = original->search(q, 10, 64);
        const auto b = loaded->search(q, 10, 64);
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].id, b[i].id);
    }
    std::remove(path.c_str());
}

TEST(Persistence, LoadedIndexAcceptsMoreVectors) {
    const std::size_t dim = 16;
    auto original = build(1000, dim, Metric::L2, 5);
    const std::string path = temp_path("aura_grow.aidx");
    original->save(path);
    auto loaded = HnswIndex::load(path);

    std::mt19937 rng(6);
    std::vector<std::vector<float>> extra;
    for (std::size_t i = 0; i < 500; ++i) {
        extra.push_back(random_vector(rng, dim));
        loaded->add(10'000 + i, extra.back());
    }
    EXPECT_EQ(loaded->size(), 1500u);
    // Every new vector must be findable.
    std::size_t found = 0;
    for (std::size_t i = 0; i < extra.size(); ++i) {
        const auto r = loaded->search(extra[i], 1, 64);
        if (!r.empty() && r[0].id == 10'000 + i) ++found;
    }
    EXPECT_GE(found, 495u);
    EXPECT_THROW(loaded->add(5, extra[0]), std::invalid_argument);  // id 5 came from the file
    std::remove(path.c_str());
}

TEST(Persistence, EmptyIndexRoundTrip) {
    HnswIndex empty(8, Metric::L2);
    const std::string path = temp_path("aura_empty.aidx");
    empty.save(path);
    const auto loaded = HnswIndex::load(path);
    EXPECT_EQ(loaded->size(), 0u);
    EXPECT_TRUE(loaded->search(std::vector<float>(8, 0.0f), 5).empty());
    std::remove(path.c_str());
}

TEST(Persistence, NoTempFileLeftBehind) {
    auto index = build(200, 8, Metric::L2, 7);
    const std::string path = temp_path("aura_tmp.aidx");
    index->save(path);
    EXPECT_TRUE(std::filesystem::exists(path));
    EXPECT_FALSE(std::filesystem::exists(path + ".tmp"));
    std::remove(path.c_str());
}

TEST(Persistence, SaveReplacesOldFile) {
    const std::string path = temp_path("aura_replace.aidx");
    build(100, 8, Metric::L2, 8)->save(path);
    build(300, 8, Metric::L2, 9)->save(path);
    EXPECT_EQ(HnswIndex::load(path)->size(), 300u);
    std::remove(path.c_str());
}

TEST(Persistence, DetectsAFlippedByte) {
    auto index = build(500, 16, Metric::L2, 10);
    const std::string path = temp_path("aura_flip.aidx");
    index->save(path);
    const auto size = std::filesystem::file_size(path);
    // Damage one byte at several places: header, vectors, graph, trailer.
    for (std::uintmax_t offset : {std::uintmax_t{20}, size / 4, size / 2, size - 20}) {
        index->save(path);
        flip_byte(path, offset);
        EXPECT_THROW(HnswIndex::load(path), std::runtime_error) << "offset " << offset;
    }
    std::remove(path.c_str());
}

TEST(Persistence, DetectsATruncatedFile) {
    auto index = build(500, 16, Metric::L2, 11);
    const std::string path = temp_path("aura_trunc.aidx");
    index->save(path);
    const auto size = std::filesystem::file_size(path);
    for (std::uintmax_t keep : {std::uintmax_t{5}, std::uintmax_t{60}, size / 2, size - 1}) {
        index->save(path);
        std::filesystem::resize_file(path, keep);
        EXPECT_THROW(HnswIndex::load(path), std::runtime_error) << "kept " << keep << " bytes";
    }
    std::remove(path.c_str());
}

TEST(Persistence, RejectsMissingAndForeignFiles) {
    EXPECT_THROW(HnswIndex::load("/definitely/not/here.aidx"), std::runtime_error);
    const std::string path = temp_path("aura_foreign.aidx");
    {
        std::ofstream f(path, std::ios::binary);
        f << "this is not an index file, just some text that is long enough";
    }
    EXPECT_THROW(HnswIndex::load(path), std::runtime_error);
    std::remove(path.c_str());
}

// ---------- Memory-mapped format 2 (Step 4B) ----------

TEST(PersistenceV2, LoadedIndexIsMemoryMapped) {
    auto index = build(2000, 32, Metric::L2, 20);
    const std::string path = temp_path("aura_mmap.aidx");
    index->save(path);  // format 2 is the default
    const auto loaded = HnswIndex::load(path);
    EXPECT_EQ(loaded->mapped_bytes(), std::filesystem::file_size(path));
    // Vectors live in the mapped file, so the heap holds far less than the original.
    EXPECT_LT(loaded->memory_bytes(), index->memory_bytes());
    std::remove(path.c_str());
}

TEST(PersistenceV2, OldFormatOneFilesStillLoad) {
    const std::size_t dim = 16;
    auto index = build(1000, dim, Metric::L2, 21);
    const std::string path = temp_path("aura_v1.aidx");
    index->save(path, 1);
    const auto loaded = HnswIndex::load(path);  // same load() call, any version
    EXPECT_EQ(loaded->mapped_bytes(), 0u);      // format 1 is read, not mapped
    std::mt19937 rng(22);
    for (int t = 0; t < 20; ++t) {
        const auto q = random_vector(rng, dim);
        const auto a = index->search(q, 10, 64);
        const auto b = loaded->search(q, 10, 64);
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i].id, b[i].id);
    }
    std::remove(path.c_str());
}

TEST(PersistenceV2, UnknownVersionIsRejected) {
    auto index = build(100, 8, Metric::L2, 23);
    EXPECT_THROW(index->save(temp_path("x.aidx"), 99), std::invalid_argument);
    const std::string path = temp_path("aura_v99.aidx");
    index->save(path);
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(8);  // the version field right after the magic bytes
    const std::uint32_t v99 = 99;
    f.write(reinterpret_cast<const char*>(&v99), sizeof(v99));
    f.close();
    EXPECT_THROW(HnswIndex::load(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST(PersistenceV2, ChangesAfterLoadNeverTouchTheFile) {
    const std::size_t dim = 16;
    auto index = build(1000, dim, Metric::L2, 24);
    const std::string path = temp_path("aura_cow.aidx");
    index->save(path);
    {
        auto loaded = HnswIndex::load(path);
        ASSERT_TRUE(loaded->remove(5));
        std::mt19937 rng(25);
        loaded->add(50'000, random_vector(rng, dim));  // grows: copies out of the mapping
        EXPECT_EQ(loaded->mapped_bytes(), 0u);         // mapping released after the copy
        EXPECT_EQ(loaded->size(), 1001u);
    }
    // The file on disk is exactly as saved.
    const auto again = HnswIndex::load(path);
    EXPECT_EQ(again->size(), 1000u);
    EXPECT_FALSE(again->is_deleted(5));
    std::remove(path.c_str());
}

TEST(PersistenceV2, FastOpenSkipsOnlyTheChecksum) {
    auto index = build(1000, 32, Metric::L2, 26);
    const std::string path = temp_path("aura_fast.aidx");
    index->save(path);
    // Damage one byte inside the vectors section (about 1/4 into the file).
    flip_byte(path, std::filesystem::file_size(path) / 4);
    EXPECT_THROW(HnswIndex::load(path), std::runtime_error);  // default: checksum on
    LoadOptions fast;
    fast.verify_checksum = false;
    EXPECT_NO_THROW(HnswIndex::load(path, fast));  // vector bytes aren't structure
    // ...but a broken STRUCTURE is always caught, checksum or not.
    index->save(path);
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    EXPECT_THROW(HnswIndex::load(path, fast), std::runtime_error);
    std::remove(path.c_str());
}