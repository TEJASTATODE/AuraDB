#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "aura/database.hpp"
#include "aura/flat_index.hpp"

using namespace aura;
namespace fs = std::filesystem;

namespace {

std::string fresh_dir(const std::string& name) {
    const std::string d = ::testing::TempDir() + name;
    fs::remove_all(d);
    return d;
}

std::vector<float> vec_for(VectorId id, std::size_t dim) {
    std::mt19937 rng(static_cast<unsigned>(id * 7919 + 1));
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = d(rng);
    return v;
}

bool finds_itself(const Database& db, VectorId id, std::size_t dim) {
    const auto r = db.search(vec_for(id, dim), 1, 64);
    return !r.empty() && r[0].id == id;
}

std::size_t count_segment_files(const std::string& dir) {
    std::size_t n = 0;
    for (const auto& e : fs::directory_iterator(dir)) {
        n += e.path().extension() == ".aidx";
    }
    return n;
}

DatabaseOptions small_segments(std::size_t dim) {
    DatabaseOptions o;
    o.dim = dim;
    o.seal_threshold = 100;
    o.sync_every_write = false;  // tests: speed over per-write fsync
    o.threads = 2;
    return o;
}

}  // namespace

TEST(Segments, SealsIntoSegmentsAndReopens) {
    const std::string dir = fresh_dir("aura_seg_seal");
    const std::size_t dim = 16;
    {
        auto db = Database::open(dir, small_segments(dim));
        for (VectorId i = 0; i < 1050; ++i) db->add(i, vec_for(i, dim));
        EXPECT_EQ(db->segment_count(), 10u);  // 10 full segments + 50 in the active one
        EXPECT_EQ(db->size(), 1050u);
        EXPECT_TRUE(finds_itself(*db, 7, dim));     // in a sealed segment
        EXPECT_TRUE(finds_itself(*db, 1049, dim));  // still in the active segment
        db->sync();
    }
    auto db = Database::open(dir, small_segments(dim));
    EXPECT_EQ(db->segment_count(), 10u);
    EXPECT_EQ(db->replayed_on_open(), 50u);  // only the unsealed tail came from the WAL
    EXPECT_EQ(db->size(), 1050u);
    for (VectorId id : {0u, 333u, 999u, 1049u}) EXPECT_TRUE(finds_itself(*db, id, dim)) << id;
}

TEST(Segments, RecallAcrossSegmentsMatchesExactSearch) {
    const std::string dir = fresh_dir("aura_seg_recall");
    const std::size_t dim = 24, n = 2000, k = 10;
    auto db = Database::open(dir, small_segments(dim));
    FlatIndex exact(dim, Metric::L2);
    for (VectorId i = 0; i < n; ++i) {
        db->add(i, vec_for(i, dim));
        exact.add(i, vec_for(i, dim));
    }
    std::size_t hits = 0;
    for (VectorId q = 100'000; q < 100'100; ++q) {
        const auto query = vec_for(q, dim);
        const auto truth = exact.search(query, k);
        for (const auto& a : db->search(query, k, 64))
            for (const auto& t : truth) hits += a.id == t.id;
    }
    EXPECT_GE(hits / 1000.0, 0.97);
}

TEST(Segments, DeletesWorkAcrossSegmentsAndPersist) {
    const std::string dir = fresh_dir("aura_seg_delete");
    const std::size_t dim = 16;
    {
        auto db = Database::open(dir, small_segments(dim));
        for (VectorId i = 0; i < 500; ++i) db->add(i, vec_for(i, dim));
        for (VectorId i = 0; i < 500; i += 5) EXPECT_TRUE(db->remove(i));
        EXPECT_FALSE(db->remove(0));    // already deleted
        EXPECT_FALSE(db->remove(9999)); // unknown
        EXPECT_EQ(db->size(), 400u);
        for (const auto& r : db->search(vec_for(10, dim), 20)) EXPECT_NE(r.id % 5, 0u);
        db->checkpoint();  // deletes now live in the MANIFEST
        EXPECT_EQ(db->wal_bytes(), 0u);
    }
    auto db = Database::open(dir, small_segments(dim));
    EXPECT_EQ(db->size(), 400u);
    for (const auto& r : db->search(vec_for(10, dim), 20)) EXPECT_NE(r.id % 5, 0u);
}

TEST(Segments, CompactionMergesAndDropsDeletedVectors) {
    const std::string dir = fresh_dir("aura_seg_compact");
    const std::size_t dim = 16;
    {
        auto db = Database::open(dir, small_segments(dim));
        for (VectorId i = 0; i < 800; ++i) db->add(i, vec_for(i, dim));
        for (VectorId i = 0; i < 800; i += 4) db->remove(i);
        db->checkpoint();
        EXPECT_EQ(db->segment_count(), 8u);
        EXPECT_TRUE(db->compact());
        EXPECT_EQ(db->segment_count(), 1u);
        EXPECT_EQ(count_segment_files(dir), 1u);  // old files removed
        EXPECT_EQ(db->size(), 600u);
        EXPECT_FALSE(db->compact());  // nothing left to merge
        EXPECT_TRUE(finds_itself(*db, 801 - 2, dim));
        // A compacted-away deleted id may be reused.
        EXPECT_NO_THROW(db->add(0, vec_for(0, dim)));
    }
    auto db = Database::open(dir, small_segments(dim));
    EXPECT_EQ(db->size(), 601u);
    EXPECT_TRUE(finds_itself(*db, 0, dim));
    EXPECT_TRUE(finds_itself(*db, 555, dim));
}

TEST(Segments, LeftoverFilesFromACrashAreIgnored) {
    const std::string dir = fresh_dir("aura_seg_orphan");
    const std::size_t dim = 8;
    {
        auto db = Database::open(dir, small_segments(dim));
        for (VectorId i = 0; i < 150; ++i) db->add(i, vec_for(i, dim));
        db->sync();
    }
    // A crash during a seal can leave a segment file the MANIFEST never named.
    std::ofstream(dir + "/seg_999.aidx") << "half-written garbage";
    std::ofstream(dir + "/MANIFEST.tmp") << "half-written garbage";
    auto db = Database::open(dir, small_segments(dim));
    EXPECT_EQ(db->size(), 150u);
    EXPECT_FALSE(fs::exists(dir + "/seg_999.aidx"));
    EXPECT_FALSE(fs::exists(dir + "/MANIFEST.tmp"));
}

// Searches, writes and compaction all at the same time. Run under
// ThreadSanitizer to prove there are no data races.
TEST(Segments, SearchWhileWritingAndCompacting) {
    const std::string dir = fresh_dir("aura_seg_concurrent");
    const std::size_t dim = 16;
    auto options = small_segments(dim);
    options.max_segments = 3;
    auto db = Database::open(dir, options);
    for (VectorId i = 0; i < 300; ++i) db->add(i, vec_for(i, dim));
    db->start_background_compaction(std::chrono::milliseconds(20));

    std::atomic<bool> stop{false};
    std::atomic<VectorId> next_id{300};
    std::atomic<std::size_t> searches{0}, wrong{0};

    std::vector<std::thread> threads;
    for (int w = 0; w < 2; ++w) {  // writers
        threads.emplace_back([&] {
            while (!stop) {
                const VectorId id = next_id++;
                db->add(id, vec_for(id, dim));
                if (id % 7 == 0) db->remove(id);
            }
        });
    }
    for (int r = 0; r < 6; ++r) {  // readers
        threads.emplace_back([&, r] {
            std::mt19937 rng(r);
            while (!stop) {
                const VectorId id = rng() % 300;  // stable ids, never deleted
                if (!finds_itself(*db, id, dim)) ++wrong;
                ++searches;
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    stop = true;
    for (auto& t : threads) t.join();
    db->stop_background_compaction();

    EXPECT_GT(searches.load(), 100u);
    EXPECT_LE(wrong.load(), searches.load() / 100);  // HNSW is approximate: allow <=1%
    const VectorId written = next_id.load();
    for (VectorId id = 300; id < written; id += 37) {
        const auto r = db->search(vec_for(id, dim), 1, 128);
        if (id % 7 == 0) {
            EXPECT_TRUE(r.empty() || r[0].id != id) << "deleted id " << id << " returned";
        }
    }
    EXPECT_LE(db->segment_count(), options.max_segments + 2);
}
