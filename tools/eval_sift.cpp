// Runs exact search on an ANN benchmark dataset (e.g. SIFT1M) and reports
// recall, latency, throughput and memory: AuraDB's headline numbers.
//
// Usage: eval_sift <base.fvecs> <query.fvecs> <groundtruth.ivecs>
//                  [num_queries=100] [k=10] [threads=0 (all)]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "aura/dataset.hpp"
#include "aura/distance.hpp"
#include "aura/flat_index.hpp"
#include "aura/thread_pool.hpp"

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s <base.fvecs> <query.fvecs> <groundtruth.ivecs> "
                     "[num_queries=100] [k=10] [threads=0]\n",
                     argv[0]);
        return 1;
    }
    try {
        const std::size_t num_queries = argc > 4 ? std::stoul(argv[4]) : 100;
        const std::size_t k = argc > 5 ? std::stoul(argv[5]) : 10;
        const std::size_t threads = argc > 6 ? std::stoul(argv[6]) : 0;

        auto t0 = Clock::now();
        const auto base = aura::load_fvecs(argv[1]);
        const auto queries = aura::load_fvecs(argv[2], num_queries);
        const auto truth = aura::load_ivecs(argv[3], num_queries);
        std::printf("Loaded %zu base vectors (dim %zu), %zu queries in %.0f ms\n", base.rows,
                    base.cols, queries.rows, ms_since(t0));

        if (queries.cols != base.cols || truth.rows < queries.rows || truth.cols < k) {
            std::fprintf(stderr, "error: dataset files don't match each other\n");
            return 1;
        }

        t0 = Clock::now();
        aura::FlatIndex index(base.cols, aura::Metric::L2);
        index.reserve(base.rows);
        for (std::size_t i = 0; i < base.rows; ++i) {
            index.add(i, base.row(i));
        }
        std::printf("Built FlatIndex in %.0f ms, memory %.1f MiB\n", ms_since(t0),
                    static_cast<double>(index.memory_bytes()) / (1024.0 * 1024.0));

        // ---- 1. Latency: one query at a time, one thread ----
        std::vector<double> latencies;
        double recall_sum = 0.0;
        double tie_recall_sum = 0.0;
        for (std::size_t q = 0; q < queries.rows; ++q) {
            const auto start = Clock::now();
            const auto results = index.search(queries.row(q), k);
            latencies.push_back(ms_since(start));

            recall_sum += aura::recall_at_k(results, truth.row(q), k);
            // Exact distance of the TRUE k-th neighbor, for the tie-aware check.
            const auto kth_id = static_cast<std::size_t>(truth.row(q)[k - 1]);
            const float kth_dist =
                aura::scalar::l2_squared(queries.row(q).data(), base.row(kth_id).data(), base.cols);
            tie_recall_sum += aura::recall_at_k_with_ties(results, kth_dist, k);
        }
        std::sort(latencies.begin(), latencies.end());
        auto pct = [&](double p) {
            const auto i = static_cast<std::size_t>(p * static_cast<double>(latencies.size() - 1));
            return latencies[i];
        };
        double total = 0.0;
        for (double l : latencies) total += l;
        const auto nq = static_cast<double>(queries.rows);

        // ---- 2. Throughput: all queries at once, many threads ----
        aura::ThreadPool pool(threads);
        t0 = Clock::now();
        const auto batch = index.search_batch(queries.data, queries.rows, k, pool);
        const double batch_ms = ms_since(t0);

        std::printf("\n=== AuraDB FlatIndex (exact, kernels: %s) ===\n", aura::distance_kernels().name);
        auto line = [](const std::string& label, const std::string& value) {
            std::printf("%-22s: %s\n", label.c_str(), value.c_str());
        };
        auto num = [](double v, const char* fmt) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), fmt, v);
            return std::string(buf);
        };
        const std::string ks = std::to_string(k);
        line("queries", std::to_string(queries.rows));
        line("recall@" + ks, num(recall_sum / nq, "%.4f"));
        line("recall@" + ks + " (ties ok)", num(tie_recall_sum / nq, "%.4f"));
        line("latency p50", num(pct(0.50), "%.2f ms"));
        line("latency p95", num(pct(0.95), "%.2f ms"));
        line("latency p99", num(pct(0.99), "%.2f ms"));
        line("QPS, 1 thread", num(1000.0 * nq / total, "%.1f"));
        line("QPS, " + std::to_string(pool.size()) + " threads", num(1000.0 * nq / batch_ms, "%.1f"));
        (void)batch;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}