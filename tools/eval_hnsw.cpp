// Builds an HNSW index on an ANN benchmark dataset (e.g. SIFT1M) and prints the
// recall vs speed trade-off for several values of ef: the "curve" every vector
// database is judged by.
//
// Usage: eval_hnsw <base.fvecs> <query.fvecs> <groundtruth.ivecs>
//                  [max_base=all] [num_queries=1000] [M=16] [ef_construction=200]
//                  [build_threads=0 (all)] [index_file] [sq8=0]
//
// index_file: if it exists, the index is LOADED from it (no build);
//             otherwise the index is built and then SAVED to it.
// sq8=1:      compress the index with SQ8 (Step 6) after building, before saving.
//             Use a different index_file for compressed and uncompressed runs.
//
// Note: the ground truth is only valid for the FULL base set. With max_base,
// recall is checked against a flat search over the same subset instead.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <limits>
#include <string>
#include <vector>

#include "aura/dataset.hpp"
#include "aura/distance.hpp"
#include "aura/flat_index.hpp"
#include "aura/hnsw_index.hpp"
#include "aura/thread_pool.hpp"

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: %s <base.fvecs> <query.fvecs> <groundtruth.ivecs> "
                     "[max_base=all] [num_queries=1000] [M=16] [ef_construction=200] "
                     "[build_threads=0] [index_file] [sq8=0]\n",
                     argv[0]);
        return 1;
    }
    try {
        // "all" (or nothing) = use the whole base set and its official ground truth.
        const std::size_t max_base = argc > 4 && std::string(argv[4]) != "all"
                                         ? std::stoul(argv[4])
                                         : std::numeric_limits<std::size_t>::max();
        const std::size_t num_queries = argc > 5 ? std::stoul(argv[5]) : 1000;
        aura::HnswParams params;
        if (argc > 6) params.M = std::stoul(argv[6]);
        if (argc > 7) params.ef_construction = std::stoul(argv[7]);
        const std::size_t build_threads = argc > 8 ? std::stoul(argv[8]) : 0;
        const std::string index_file = argc > 9 ? argv[9] : "";
        const bool sq8 = argc > 10 && std::string(argv[10]) == "1";
        const std::size_t k = 10;

        const auto base = aura::load_fvecs(argv[1], max_base);
        const auto queries = aura::load_fvecs(argv[2], num_queries);
        auto truth = aura::load_ivecs(argv[3], num_queries);
        std::printf("Data: %zu base vectors (dim %zu), %zu queries, kernels: %s\n", base.rows,
                    base.cols, queries.rows, aura::distance_kernels().name);

        // Subset of the base: compute our own exact ground truth.
        const bool full_base = max_base == std::numeric_limits<std::size_t>::max();
        if (!full_base) {
            std::printf("Computing exact ground truth for the %zu-vector subset...\n", base.rows);
            aura::FlatIndex flat(base.cols, aura::Metric::L2);
            flat.reserve(base.rows);
            for (std::size_t i = 0; i < base.rows; ++i) flat.add(i, base.row(i));
            aura::ThreadPool pool;
            const auto exact = flat.search_batch(queries.data, queries.rows, k, pool);
            truth.cols = k;
            truth.data.assign(queries.rows * k, 0);
            for (std::size_t q = 0; q < queries.rows; ++q)
                for (std::size_t i = 0; i < k; ++i)
                    truth.data[q * k + i] = static_cast<std::int32_t>(exact[q][i].id);
        }

        // ---- Load an existing index, or build (and optionally save) one ----
        aura::ThreadPool pool(build_threads);
        std::unique_ptr<aura::HnswIndex> index;
        auto t0 = Clock::now();
        if (!index_file.empty() && std::filesystem::exists(index_file)) {
            // 1. Fast open: structure checks only, vector pages load lazily.
            aura::LoadOptions fast;
            fast.verify_checksum = false;
            (void)aura::HnswIndex::load(index_file, fast);
            std::printf("Opened %s (fast, no checksum) in %.3f s\n", index_file.c_str(),
                        ms_since(t0) / 1000.0);
            // 2. Safe open: also verifies the CRC-32 of every byte.
            t0 = Clock::now();
            index = aura::HnswIndex::load(index_file);
            std::printf("Opened %s (checksum verified) in %.3f s\n", index_file.c_str(),
                        ms_since(t0) / 1000.0);
            if (index->size() != base.rows || index->dim() != base.cols) {
                std::fprintf(stderr, "error: index file doesn't match this dataset\n");
                return 1;
            }
        } else {
            std::printf("Building HNSW (M=%zu, ef_construction=%zu) with %zu threads...\n",
                        params.M, params.ef_construction, pool.size());
            index = std::make_unique<aura::HnswIndex>(base.cols, aura::Metric::L2, params);
            std::vector<aura::VectorId> ids(base.rows);
            for (std::size_t i = 0; i < base.rows; ++i) ids[i] = i;
            index->add_batch(ids, base.data, pool);
            const double build_s = ms_since(t0) / 1000.0;
            std::printf("Built in %.1f s (%.0f vectors/s), levels: %d\n", build_s,
                        static_cast<double>(base.rows) / build_s, index->max_level() + 1);
            if (sq8) {
                t0 = Clock::now();
                index->compress();
                std::printf("Compressed with SQ8 in %.2f s\n", ms_since(t0) / 1000.0);
            }
            if (!index_file.empty()) {
                t0 = Clock::now();
                index->save(index_file);
                std::printf("Saved to %s in %.2f s (%.1f MiB on disk)\n", index_file.c_str(),
                            ms_since(t0) / 1000.0,
                            static_cast<double>(std::filesystem::file_size(index_file)) /
                                (1024.0 * 1024.0));
            }
        }
        std::printf("Memory: %.1f MiB on the heap + %.1f MiB memory-mapped from the file\n",
                    static_cast<double>(index->memory_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(index->mapped_bytes()) / (1024.0 * 1024.0));
        {
            const double mib = 1024.0 * 1024.0;
            const double floats = static_cast<double>(index->size() * index->dim() * sizeof(float)) / mib;
            if (index->is_compressed()) {
                std::printf("SQ8: the graph walk reads %.1f MiB of codes instead of %.1f MiB of floats "
                            "(%.1fx less); floats are read only to re-rank\n\n",
                            static_cast<double>(index->code_bytes()) / mib, floats,
                            floats / (static_cast<double>(index->code_bytes()) / mib));
            } else {
                std::printf("Not compressed: the graph walk reads %.1f MiB of float vectors\n\n", floats);
            }
        }

        // ---- Warm-up: touch the memory once so the first row isn't penalized ----
        for (std::size_t q = 0; q < queries.rows; ++q) (void)index->search(queries.row(q), k, 64);
        (void)index->search_batch(queries.data, queries.rows, k, 64, pool);

        // ---- Recall vs speed for several ef values ----
        std::printf("%6s  %10s  %10s  %10s  %12s  %12s\n", "ef", "recall@10", "p50 (ms)",
                    "p99 (ms)", "QPS 1 thr", "QPS all thr");
        for (std::size_t ef : {10, 16, 32, 64, 128, 256, 512}) {
            std::vector<double> latencies;
            double recall_sum = 0.0;
            for (std::size_t q = 0; q < queries.rows; ++q) {
                const auto start = Clock::now();
                const auto r = index->search(queries.row(q), k, ef);
                latencies.push_back(ms_since(start));
                recall_sum += aura::recall_at_k(r, truth.row(q), k);
            }
            std::sort(latencies.begin(), latencies.end());
            double total = 0.0;
            for (double l : latencies) total += l;
            const auto p = [&](double f) {
                return latencies[static_cast<std::size_t>(f * static_cast<double>(latencies.size() - 1))];
            };

            // Repeat the batch until at least 0.5 s has passed: very short
            // timings are dominated by noise (thread wake-up, timer resolution).
            std::size_t batch_queries = 0;
            t0 = Clock::now();
            do {
                (void)index->search_batch(queries.data, queries.rows, k, ef, pool);
                batch_queries += queries.rows;
            } while (ms_since(t0) < 500.0);
            const double batch_ms = ms_since(t0);

            const auto nq = static_cast<double>(queries.rows);
            std::printf("%6zu  %10.4f  %10.3f  %10.3f  %12.0f  %12.0f\n", ef, recall_sum / nq, p(0.5),
                        p(0.99), 1000.0 * nq / total,
                        1000.0 * static_cast<double>(batch_queries) / batch_ms);
        }
        std::printf("\n(QPS all thr uses %zu threads)\n", pool.size());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
