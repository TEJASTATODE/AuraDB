#include "aura/thread_pool.hpp"

#include <algorithm>
#include <stdexcept>

namespace aura {

ThreadPool::ThreadPool(std::size_t threads) {
    if (threads == 0) {
        threads = std::max(1u, std::thread::hardware_concurrency());
    }
    workers_.reserve(threads);
    for (std::size_t i = 0; i < threads; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
        w.join();
    }
}

std::future<void> ThreadPool::submit(std::function<void()> task) {
    std::packaged_task<void()> packaged(std::move(task));
    std::future<void> result = packaged.get_future();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) {
            throw std::runtime_error("ThreadPool: submit after shutdown");
        }
        tasks_.push(std::move(packaged));
    }
    cv_.notify_one();
    return result;
}

void ThreadPool::worker_loop() {
    for (;;) {
        std::packaged_task<void()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // Sleep (no CPU used) until there is work or we are shutting down.
            cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
            if (stopping_ && tasks_.empty()) {
                return;
            }
            task = std::move(tasks_.front());
            tasks_.pop();
        }
        task();  // run OUTSIDE the lock so other workers can grab tasks
    }
}

void ThreadPool::parallel_for(std::size_t n,
                              const std::function<void(std::size_t, std::size_t)>& fn) {
    if (n == 0) {
        return;
    }
    // About 4 chunks per worker: big enough to keep overhead low, small enough
    // that a slow core (e.g. an E-core) doesn't leave the others waiting.
    const std::size_t chunks = std::min(n, size() * 4);
    const std::size_t chunk_size = (n + chunks - 1) / chunks;

    std::vector<std::future<void>> futures;
    futures.reserve(chunks);
    for (std::size_t begin = 0; begin < n; begin += chunk_size) {
        const std::size_t end = std::min(n, begin + chunk_size);
        futures.push_back(submit([&fn, begin, end] { fn(begin, end); }));
    }
    // Wait for ALL chunks before re-throwing: tasks reference `fn`, which must
    // stay alive until every one of them has finished.
    for (auto& f : futures) {
        f.wait();
    }
    for (auto& f : futures) {
        f.get();  // re-throws the first exception, if any
    }
}

}  // namespace aura