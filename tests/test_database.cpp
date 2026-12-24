#include <gtest/gtest.h>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "aura/database.hpp"

using namespace aura;
namespace fs = std::filesystem;

namespace {

std::string fresh_dir(const std::string& name) {
    const std::string d = ::testing::TempDir() + name;
    fs::remove_all(d);
    return d;
}

// Deterministic vector for an id, so a test can recompute it after a restart.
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

}  // namespace

TEST(Database, NewDatabaseNeedsDimension) {
    EXPECT_THROW(Database::open(fresh_dir("aura_db_nodim"), {}), std::invalid_argument);
}

TEST(Database, WritesSurviveReopenWithoutCheckpoint) {
    const std::string dir = fresh_dir("aura_db_reopen");
    const std::size_t dim = 16;
    {
        auto db = Database::open(dir, {dim});
        for (VectorId i = 0; i < 300; ++i) db->add(i, vec_for(i, dim));
        EXPECT_TRUE(db->remove(5));
    }  // closed WITHOUT checkpoint: only the WAL has the data
    auto db = Database::open(dir, {dim});
    EXPECT_EQ(db->replayed_on_open(), 301u);
    EXPECT_EQ(db->size(), 299u);
    EXPECT_TRUE(finds_itself(*db, 42, dim));
    for (const auto& r : db->search(vec_for(5, dim), 10)) EXPECT_NE(r.id, 5u);
}

TEST(Database, CheckpointEmptiesWalAndKeepsData) {
    const std::string dir = fresh_dir("aura_db_ckpt");
    const std::size_t dim = 16;
    {
        auto db = Database::open(dir, {dim});
        for (VectorId i = 0; i < 200; ++i) db->add(i, vec_for(i, dim));
        db->checkpoint();
        EXPECT_EQ(db->wal_bytes(), 0u);
        for (VectorId i = 200; i < 250; ++i) db->add(i, vec_for(i, dim));  // after checkpoint
    }
    auto db = Database::open(dir, {dim});
    EXPECT_EQ(db->replayed_on_open(), 50u);  // only the post-checkpoint writes
    EXPECT_EQ(db->size(), 250u);
    EXPECT_TRUE(finds_itself(*db, 10, dim));
    EXPECT_TRUE(finds_itself(*db, 240, dim));
}

TEST(Database, ReplayIsIdempotent) {
    // Simulate a crash between "snapshot saved" and "WAL emptied": the WAL
    // still holds records that are already in the snapshot.
    const std::string dir = fresh_dir("aura_db_idem");
    const std::size_t dim = 8;
    {
        auto db = Database::open(dir, {dim});
        for (VectorId i = 0; i < 100; ++i) db->add(i, vec_for(i, dim));
        db->remove(3);
        fs::copy_file(dir + "/wal.log", dir + "/wal.keep");
        db->checkpoint();
    }
    fs::rename(dir + "/wal.keep", dir + "/wal.log");
    auto db = Database::open(dir, {dim});
    EXPECT_EQ(db->size(), 99u);
}

TEST(Database, RejectsBadInput) {
    auto db = Database::open(fresh_dir("aura_db_bad"), {4});
    EXPECT_THROW(db->add(1, std::vector<float>(3, 0.0f)), std::invalid_argument);
    db->add(1, std::vector<float>(4, 0.0f));
    EXPECT_THROW(db->add(1, std::vector<float>(4, 1.0f)), std::invalid_argument);
    EXPECT_FALSE(db->remove(99));
}

// THE durability test: a separate process writes as fast as it can and reports
// each id AFTER add() returns. We kill it with SIGKILL (no chance to clean up),
// reopen the database, and check that every reported id is there.
TEST(Database, SurvivesKillMinus9) {
    const std::string dir = fresh_dir("aura_db_kill");
    const std::size_t dim = 16;
    int pipe_fd[2];
    ASSERT_EQ(::pipe(pipe_fd), 0);

    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        ::close(pipe_fd[0]);
        auto db = Database::open(dir, {dim});
        for (VectorId id = 0;; ++id) {
            db->add(id, vec_for(id, dim));
            if (::write(pipe_fd[1], &id, sizeof(id)) != sizeof(id)) ::_exit(1);
            if (id == 400) db->checkpoint();  // crash may land before OR after a checkpoint
        }
    }
    ::close(pipe_fd[1]);
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    ::kill(child, SIGKILL);
    ::waitpid(child, nullptr, 0);

    VectorId acked = 0, last = 0;
    std::size_t count = 0;
    while (::read(pipe_fd[0], &last, sizeof(last)) == sizeof(last)) {
        acked = last;
        ++count;
    }
    ::close(pipe_fd[0]);
    ASSERT_GT(count, 0u) << "child wrote nothing before being killed";

    auto db = Database::open(dir, {dim});
    // Every acknowledged write must be there (one more may exist: written but
    // killed before it could report).
    EXPECT_GE(db->size(), count);
    EXPECT_LE(db->size(), count + 1);
    for (VectorId id = 0; id <= acked; id += std::max<VectorId>(1, acked / 50)) {
        EXPECT_TRUE(finds_itself(*db, id, dim)) << "lost acknowledged id " << id;
    }
    EXPECT_TRUE(finds_itself(*db, acked, dim));
}