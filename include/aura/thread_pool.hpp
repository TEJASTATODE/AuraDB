#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace aura {

// A fixed set of worker threads that run submitted tasks.
//
// Threads are created ONCE and reused: starting a thread costs tens of
// microseconds, far too much to pay per query.
//
// Rule: never call parallel_for() from inside a task running on the same
// pool. The waiting task would occupy a worker and could deadlock the pool.
class ThreadPool {
public:
    // threads == 0 means "one per hardware thread".
    explicit ThreadPool(std::size_t threads = 0);
    ~ThreadPool();  // finishes queued tasks, then joins all workers

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t size() const noexcept { return workers_.size(); }

    // Queues a task. The future reports completion and re-throws any exception.
    std::future<void> submit(std::function<void()> task);

    // Splits [0, n) into chunks and runs fn(begin, end) on the workers.
    // Blocks until every chunk is done. Re-throws the first exception.
    void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);

private:
    void worker_loop();

    std::vector<std::thread> workers_;
    std::queue<std::packaged_task<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_ = false;
};

}  // namespace aura