#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "aura/database.hpp"
#include "aura/distance.hpp"
#include "aura/metadata.hpp"
#include "aura/wal.hpp"

using namespace aura;
namespace fs = std::filesystem;

namespace {

std::string fresh_dir(const std::string& name) {
    const std::string d = ::testing::TempDir() + name;
    fs::remove_all(d);
    return d;
}

std::vector<float> vec_for(VectorId id, std::size_t dim) {
    std::mt19937 rng(static_cast<unsigned>(id * 7919 + 3));
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(dim);
    for (auto& x : v) x = d(rng);
    return v;
}

// Every vector gets: category = id % 10, price = (id % 100) / 100.0, tag = "even"/"odd".
Metadata meta_for(VectorId id) {
    return Metadata{{"category", static_cast<std::int64_t>(id % 10)},
                    {"price", static_cast<double>(id % 100) / 100.0},
                    {"tag", std::string(id % 2 == 0 ? "even" : "odd")}};
}

DatabaseOptions options(std::size_t dim) {
    DatabaseOptions o;
    o.dim = dim;
    o.seal_threshold = 500;
    o.sync_every_write = false;
    o.threads = 2;
    return o;
}

// The true top-k among vectors that match, by brute force.
std::vector<VectorId> brute_force(const std::vector<float>& q, std::size_t n, std::size_t dim,
                                  std::size_t k, const Filter& f) {
    std::vector<std::pair<float, VectorId>> all;
    for (VectorId id = 0; id < n; ++id) {
        if (!f.matches(meta_for(id))) continue;
        const auto v = vec_for(id, dim);
        all.emplace_back(l2_squared(q.data(), v.data(), dim), id);
    }
    std::sort(all.begin(), all.end());
    std::vector<VectorId> ids;
    for (std::size_t i = 0; i < std::min(k, all.size()); ++i) ids.push_back(all[i].second);
    return ids;
}

}  // namespace

// ---------- Filter logic ----------

TEST(Filter, ComparisonsAndLogic) {
    const Metadata m{{"color", std::string("red")}, {"size", std::int64_t{42}},
                     {"price", 9.5}, {"new", true}};
    EXPECT_TRUE(Filter::eq("color", std::string("red")).matches(m));
    EXPECT_FALSE(Filter::eq("color", std::string("blue")).matches(m));
    EXPECT_TRUE(Filter::ne("color", std::string("blue")).matches(m));
    EXPECT_TRUE(Filter::eq("size", 42.0).matches(m));  // int vs double: compared as numbers
    EXPECT_TRUE(Filter::lt("price", std::int64_t{10}).matches(m));
    EXPECT_TRUE(Filter::ge("size", std::int64_t{42}).matches(m));
    EXPECT_FALSE(Filter::gt("size", std::int64_t{42}).matches(m));
    EXPECT_TRUE(Filter::eq("new", true).matches(m));
    EXPECT_TRUE(Filter::in("color", {std::string("blue"), std::string("red")}).matches(m));
    EXPECT_FALSE(Filter::in("size", {std::int64_t{1}, std::int64_t{2}}).matches(m));
    EXPECT_TRUE(Filter::exists("price").matches(m));
    EXPECT_FALSE(Filter::exists("brand").matches(m));
    // Missing field or mismatched kinds: no match.
    EXPECT_FALSE(Filter::eq("brand", std::string("x")).matches(m));
    EXPECT_FALSE(Filter::ne("brand", std::string("x")).matches(m));
    EXPECT_FALSE(Filter::lt("color", std::int64_t{5}).matches(m));
    // And / Or / Not
    const Filter red_and_cheap = Filter::eq("color", std::string("red")) && Filter::lt("price", 5.0);
    EXPECT_FALSE(red_and_cheap.matches(m));
    EXPECT_TRUE((red_and_cheap || Filter::eq("new", true)).matches(m));
    EXPECT_TRUE((!red_and_cheap).matches(m));
    EXPECT_TRUE(Filter::not_(Filter::exists("brand")).matches(m));
}

TEST(Filter, EncodingRoundTripsAndRejectsDamage) {
    const Metadata m{{"a", true}, {"b", std::int64_t{-7}}, {"c", 3.25}, {"d", std::string("hello")},
                     {"empty", std::string()}};
    const std::string bytes = encode_metadata(m);
    EXPECT_EQ(decode_metadata(bytes), m);
    EXPECT_EQ(decode_metadata(encode_metadata({})), Metadata{});
    EXPECT_THROW(decode_metadata(bytes.substr(0, bytes.size() - 1)), std::runtime_error);
    EXPECT_THROW(decode_metadata(bytes + "x"), std::runtime_error);
}

TEST(Filter, MetadataFileRoundTripsAndDetectsDamage) {
    const std::string path = ::testing::TempDir() + "aura_test.meta";
    const Metadata a = meta_for(1), b = meta_for(2);
    save_metadata_file(path, {{1, &a}, {2, &b}});
    const auto loaded = load_metadata_file(path);
    ASSERT_EQ(loaded.size(), 2u);
    EXPECT_EQ(loaded.at(1), a);
    EXPECT_EQ(loaded.at(2), b);
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(30);
        f.put('\x7f');
    }
    EXPECT_THROW(load_metadata_file(path), std::runtime_error);
    fs::remove(path);
}

TEST(Filter, WalCarriesMetadata) {
    const std::string path = ::testing::TempDir() + "aura_meta_wal.log";
    fs::remove(path);
    {
        WalWriter w(path);
        w.append({WalOp::Add, 1, {1.0f, 2.0f}, encode_metadata(meta_for(1))});
        w.append({WalOp::Add, 2, {3.0f, 4.0f}, {}});  // no metadata: the old record form
        w.append({WalOp::Remove, 1, {}, {}});
        w.sync();
    }
    const auto log = read_wal(path);
    ASSERT_EQ(log.records.size(), 3u);
    EXPECT_FALSE(log.torn_tail);
    EXPECT_EQ(log.records[0].op, WalOp::Add);
    EXPECT_EQ(decode_metadata(log.records[0].metadata), meta_for(1));
    EXPECT_EQ(log.records[0].vector, (std::vector<float>{1.0f, 2.0f}));
    EXPECT_TRUE(log.records[1].metadata.empty());
    EXPECT_EQ(log.records[2].op, WalOp::Remove);
    fs::remove(path);
}

// ---------- Filtered search ----------

TEST(FilteredSearch, SelectiveFilterIsExact) {
    const std::string dir = fresh_dir("aura_filter_exact");
    const std::size_t dim = 16, n = 3000, k = 10;
    auto db = Database::open(dir, options(dim));
    for (VectorId id = 0; id < n; ++id) db->add(id, vec_for(id, dim), meta_for(id));
    // 1% of vectors match: few enough for the exact plan, which must be perfect.
    const Filter f = Filter::eq("category", std::int64_t{3}) && Filter::lt("price", 0.5);
    for (VectorId q = 50'000; q < 50'020; ++q) {
        const auto query = vec_for(q, dim);
        const auto got = db->search(query, k, 64, &f);
        const auto want = brute_force(query, n, dim, k, f);
        ASSERT_EQ(got.size(), want.size());
        for (std::size_t i = 0; i < got.size(); ++i) EXPECT_EQ(got[i].id, want[i]);
    }
}

TEST(FilteredSearch, BroadFilterUsesTheGraphAndKeepsRecall) {
    const std::string dir = fresh_dir("aura_filter_graph");
    const std::size_t dim = 16, n = 6000, k = 10;
    auto opts = options(dim);
    opts.exact_search_limit = 500;  // force the graph plan for this filter (~3000 matches)
    auto db = Database::open(dir, opts);
    std::vector<VectorId> ids(n);
    std::vector<float> data;
    std::vector<Metadata> metas;
    for (VectorId id = 0; id < n; ++id) {
        ids[id] = id;
        const auto v = vec_for(id, dim);
        data.insert(data.end(), v.begin(), v.end());
        metas.push_back(meta_for(id));
    }
    db->add_batch(ids, data, metas);
    const Filter f = Filter::eq("tag", std::string("even"));
    std::size_t hits = 0, total = 0;
    for (VectorId q = 60'000; q < 60'050; ++q) {
        const auto query = vec_for(q, dim);
        const auto got = db->search(query, k, 64, &f);
        for (const auto& r : got) EXPECT_EQ(r.id % 2, 0u) << "filter not applied";
        const auto want = brute_force(query, n, dim, k, f);
        for (const auto& r : got) hits += std::count(want.begin(), want.end(), r.id);
        total += want.size();
    }
    EXPECT_GE(static_cast<double>(hits) / static_cast<double>(total), 0.95);
}

TEST(FilteredSearch, VectorsWithoutMetadataNeverMatchAFilter) {
    const std::string dir = fresh_dir("aura_filter_none");
    auto db = Database::open(dir, options(8));
    db->add(1, vec_for(1, 8));                // no metadata
    db->add(2, vec_for(2, 8), meta_for(2));
    const Filter f = Filter::not_(Filter::eq("category", std::int64_t{9}));
    const auto r = db->search(vec_for(1, 8), 10, 64, &f);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0].id, 2u);
    EXPECT_FALSE(db->get_metadata(1).has_value());
    EXPECT_EQ(db->get_metadata(2), meta_for(2));
}

// ---------- Durability ----------

TEST(FilteredSearch, MetadataSurvivesRestartSealAndCompaction) {
    const std::string dir = fresh_dir("aura_filter_durable");
    const std::size_t dim = 16, n = 1700;  // 3 sealed segments + 200 in the WAL
    const Filter f = Filter::eq("category", std::int64_t{7});
    {
        auto db = Database::open(dir, options(dim));
        for (VectorId id = 0; id < n; ++id) db->add(id, vec_for(id, dim), meta_for(id));
        EXPECT_EQ(db->segment_count(), 3u);
        db->remove(7);
        db->sync();
    }
    auto check = [&](Database& db) {
        EXPECT_FALSE(db.get_metadata(7).has_value());       // deleted
        EXPECT_EQ(db.get_metadata(17), meta_for(17));       // in a sealed segment
        EXPECT_EQ(db.get_metadata(1607), meta_for(1607));   // replayed from the WAL
        const auto r = db.search(vec_for(1607, dim), 5, 64, &f);
        ASSERT_FALSE(r.empty());
        EXPECT_EQ(r[0].id, 1607u);
        for (const auto& x : r) EXPECT_EQ(x.id % 10, 7u);
        for (const auto& x : r) EXPECT_NE(x.id, 7u);
    };
    {
        auto db = Database::open(dir, options(dim));
        check(*db);
        db->checkpoint();
        EXPECT_TRUE(db->compact());
        check(*db);
    }
    auto db = Database::open(dir, options(dim));  // after compaction, from files only
    EXPECT_EQ(db->replayed_on_open(), 0u);
    check(*db);
    for (const auto& e : fs::directory_iterator(dir)) {  // old .meta files were removed
        const auto name = e.path().filename().string();
        if (name.ends_with(".meta")) EXPECT_EQ(name, "seg_4.meta");
    }
}

TEST(FilteredSearch, AddBatchIsAllOrNothing) {
    const std::string dir = fresh_dir("aura_batch_atomic");
    auto db = Database::open(dir, options(4));
    db->add(5, vec_for(5, 4));
    const std::vector<VectorId> ids{1, 2, 5};  // 5 already exists
    std::vector<float> data(12, 0.5f);
    EXPECT_THROW(db->add_batch(ids, data), std::invalid_argument);
    EXPECT_EQ(db->size(), 1u);
    const std::vector<VectorId> dup{8, 8};
    EXPECT_THROW(db->add_batch(dup, std::span<const float>(data.data(), 8)), std::invalid_argument);
    const std::vector<Metadata> one{meta_for(1)};
    EXPECT_THROW(db->add_batch(std::vector<VectorId>{1, 2}, std::span<const float>(data.data(), 8), one),
                 std::invalid_argument);
    EXPECT_EQ(db->size(), 1u);
}

// Regression: sealing empties the WAL, so a batch that crosses the seal
// threshold must not lose the part of the batch logged after the seal.
TEST(FilteredSearch, BatchAcrossSealPointSurvivesRestart) {
    const std::string dir = fresh_dir("aura_batch_seal");
    const std::size_t dim = 8, n = 1234;  // seal_threshold 500: 2 seals + 234 in the WAL
    {
        auto db = Database::open(dir, options(dim));
        std::vector<VectorId> ids(n);
        std::vector<float> data;
        std::vector<Metadata> metas;
        for (VectorId id = 0; id < n; ++id) {
            ids[id] = id;
            const auto v = vec_for(id, dim);
            data.insert(data.end(), v.begin(), v.end());
            metas.push_back(meta_for(id));
        }
        db->add_batch(ids, data, metas);
        EXPECT_EQ(db->segment_count(), 2u);
        db->sync();
    }
    auto db = Database::open(dir, options(dim));
    EXPECT_EQ(db->size(), n);
    EXPECT_EQ(db->replayed_on_open(), 234u);
    EXPECT_EQ(db->get_metadata(1233), meta_for(1233));
}

// Writers add vectors with metadata while readers run filtered searches.
// Run under ThreadSanitizer to prove there are no data races.
TEST(FilteredSearch, FilteredSearchWhileWriting) {
    const std::string dir = fresh_dir("aura_filter_concurrent");
    const std::size_t dim = 8;
    auto opts = options(dim);
    opts.seal_threshold = 150;
    auto db = Database::open(dir, opts);
    for (VectorId id = 0; id < 300; ++id) db->add(id, vec_for(id, dim), meta_for(id));
    std::atomic<bool> stop{false};
    std::atomic<VectorId> next{300};
    std::atomic<std::size_t> wrong{0}, searches{0};
    std::vector<std::thread> threads;
    threads.emplace_back([&] {
        while (!stop) {
            const VectorId id = next++;
            db->add(id, vec_for(id, dim), meta_for(id));
            if (id % 5 == 0) db->remove(id);
        }
    });
    for (int r = 0; r < 4; ++r) {
        threads.emplace_back([&, r] {
            const Filter f = Filter::eq("category", static_cast<std::int64_t>(r));
            while (!stop) {
                for (const auto& x : db->search(vec_for(1000 + r, dim), 10, 64, &f)) {
                    wrong += x.id % 10 != static_cast<VectorId>(r);
                }
                ++searches;
            }
        });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(800));
    stop = true;
    for (auto& t : threads) t.join();
    EXPECT_GT(searches.load(), 20u);
    EXPECT_EQ(wrong.load(), 0u);
}
