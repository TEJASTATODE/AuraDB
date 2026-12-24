#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "aura/wal.hpp"

using namespace aura;

namespace {
std::string temp_path(const std::string& name) {
    const std::string p = ::testing::TempDir() + name;
    std::remove(p.c_str());
    return p;
}
}  // namespace

TEST(Wal, MissingFileIsAnEmptyLog) {
    const auto r = read_wal(temp_path("aura_wal_missing.log"));
    EXPECT_TRUE(r.records.empty());
    EXPECT_FALSE(r.torn_tail);
}

TEST(Wal, WriteThenReadBackExactly) {
    const std::string path = temp_path("aura_wal_rt.log");
    {
        WalWriter w(path);
        for (std::uint64_t i = 0; i < 1000; ++i) {
            w.append({WalOp::Add, i, {float(i), float(i) + 0.5f, -float(i)}});
            if (i % 10 == 0) w.append({WalOp::Remove, i, {}});
        }
        w.sync();
    }
    const auto r = read_wal(path);
    ASSERT_EQ(r.records.size(), 1100u);
    EXPECT_FALSE(r.torn_tail);
    EXPECT_EQ(r.records[0].op, WalOp::Add);
    EXPECT_EQ(r.records[1].op, WalOp::Remove);
    EXPECT_EQ(r.records[1].id, 0u);
    EXPECT_EQ(r.records.back().id, 999u);
    EXPECT_FLOAT_EQ(r.records.back().vector[1], 999.5f);
    std::remove(path.c_str());
}

TEST(Wal, AppendsAfterReopen) {
    const std::string path = temp_path("aura_wal_reopen.log");
    { WalWriter w(path); w.append({WalOp::Add, 1, {1.0f}}); w.sync(); }
    { WalWriter w(path); w.append({WalOp::Add, 2, {2.0f}}); w.sync(); }
    EXPECT_EQ(read_wal(path).records.size(), 2u);
    std::remove(path.c_str());
}

TEST(Wal, TornTailIsDetectedAndCut) {
    const std::string path = temp_path("aura_wal_torn.log");
    { WalWriter w(path); for (int i = 0; i < 5; ++i) w.append({WalOp::Add, std::uint64_t(i), {1, 2, 3, 4}}); w.sync(); }
    const auto full = std::filesystem::file_size(path);
    // Simulate a crash in the middle of writing the last record.
    std::filesystem::resize_file(path, full - 7);
    auto r = read_wal(path);
    EXPECT_EQ(r.records.size(), 4u);
    EXPECT_TRUE(r.torn_tail);
    truncate_wal(path, r.valid_bytes);
    r = read_wal(path);
    EXPECT_EQ(r.records.size(), 4u);
    EXPECT_FALSE(r.torn_tail);
    std::remove(path.c_str());
}

TEST(Wal, CorruptedRecordStopsReplay) {
    const std::string path = temp_path("aura_wal_bad.log");
    { WalWriter w(path); for (int i = 0; i < 5; ++i) w.append({WalOp::Add, std::uint64_t(i), {1, 2, 3, 4}}); w.sync(); }
    // Flip a byte inside the 3rd record's payload: records 0,1 survive.
    const std::uintmax_t record = 8 + 13 + 16;
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(static_cast<std::streamoff>(2 * record + 12));
    f.put('\x7f');
    f.close();
    const auto r = read_wal(path);
    EXPECT_EQ(r.records.size(), 2u);
    EXPECT_TRUE(r.torn_tail);
    std::remove(path.c_str());
}

TEST(Wal, ResetEmptiesTheLog) {
    const std::string path = temp_path("aura_wal_reset.log");
    WalWriter w(path);
    w.append({WalOp::Add, 1, {1.0f}});
    w.reset();
    EXPECT_EQ(w.size_bytes(), 0u);
    w.append({WalOp::Add, 2, {2.0f}});
    w.sync();
    const auto r = read_wal(path);
    ASSERT_EQ(r.records.size(), 1u);
    EXPECT_EQ(r.records[0].id, 2u);
    std::remove(path.c_str());
}