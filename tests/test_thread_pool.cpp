#include <gtest/gtest.h>

#include <atomic>
#include <stdexcept>
#include <vector>

#include "aura/thread_pool.hpp"

using namespace aura;

TEST(ThreadPool, RunsSubmittedTasks) {
    ThreadPool pool(4);
    std::atomic<int> counter{0};
    std::vector<std::future<void>> futures;
    for (int i = 0; i < 100; ++i) {
        futures.push_back(pool.submit([&counter] { counter.fetch_add(1); }));
    }
    for (auto& f : futures) f.get();
    EXPECT_EQ(counter.load(), 100);
}

TEST(ThreadPool, ParallelForVisitsEveryIndexExactlyOnce) {
    ThreadPool pool(4);
    const std::size_t n = 10'007;  // not a multiple of the chunk count
    std::vector<std::atomic<int>> hits(n);
    pool.parallel_for(n, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) hits[i].fetch_add(1);
    });
    for (std::size_t i = 0; i < n; ++i) {
        ASSERT_EQ(hits[i].load(), 1) << "index " << i;
    }
}

TEST(ThreadPool, ParallelForWithZeroItemsDoesNothing) {
    ThreadPool pool(2);
    bool called = false;
    pool.parallel_for(0, [&](std::size_t, std::size_t) { called = true; });
    EXPECT_FALSE(called);
}

TEST(ThreadPool, ExceptionsReachTheCaller) {
    ThreadPool pool(4);
    EXPECT_THROW(pool.parallel_for(100,
                                   [](std::size_t begin, std::size_t) {
                                       if (begin == 0) throw std::runtime_error("boom");
                                   }),
                 std::runtime_error);
    // The pool still works afterwards.
    std::atomic<int> counter{0};
    pool.parallel_for(10, [&](std::size_t b, std::size_t e) {
        counter.fetch_add(static_cast<int>(e - b));
    });
    EXPECT_EQ(counter.load(), 10);
}

TEST(ThreadPool, DestructorFinishesQueuedWork) {
    std::atomic<int> counter{0};
    {
        ThreadPool pool(2);
        for (int i = 0; i < 50; ++i) {
            pool.submit([&counter] { counter.fetch_add(1); });
        }
    }  // destructor runs here
    EXPECT_EQ(counter.load(), 50);
}

TEST(ThreadPool, DefaultSizeIsAtLeastOne) {
    ThreadPool pool;
    EXPECT_GE(pool.size(), 1u);
}