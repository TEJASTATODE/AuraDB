#include "aura/hnsw_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "aura/distance.hpp"
#include "aura/topk.hpp"

namespace aura {

namespace {

// Remembers which nodes a search already visited, without clearing memory per
// search: each search gets a new "epoch" number, and a node counts as visited
// only if its mark equals the current epoch. One list per thread, reused.
class VisitedList {
public:
    void prepare(std::size_t n) {
        if (marks_.size() < n) {
            marks_.assign(n, 0);
            epoch_ = 0;
        }
        if (++epoch_ == 0) {  // wrapped around: clear once, start again
            std::fill(marks_.begin(), marks_.end(), 0);
            epoch_ = 1;
        }
    }
    // Returns true if the node was NOT visited yet (and marks it).
    bool visit(InternalId node) noexcept {
        if (marks_[node] == epoch_) {
            return false;
        }
        marks_[node] = epoch_;
        return true;
    }

private:
    std::vector<std::uint16_t> marks_;
    std::uint16_t epoch_ = 0;
};

VisitedList& thread_visited_list() {
    thread_local VisitedList list;
    return list;
}

struct CloserFirst {  // min-heap order
    bool operator()(const std::pair<float, InternalId>& a,
                    const std::pair<float, InternalId>& b) const noexcept {
        return a.first > b.first;
    }
};
struct FartherFirst {  // max-heap order
    bool operator()(const std::pair<float, InternalId>& a,
                    const std::pair<float, InternalId>& b) const noexcept {
        return a.first < b.first;
    }
};

}  // namespace

// Exact distance: the query against a node's float row.
struct HnswIndex::FloatDistance {
    const HnswIndex& index;
    const float* query;
    float operator()(InternalId node) const noexcept { return index.distance(query, node); }
    void prefetch(InternalId node) const noexcept { HnswIndex::prefetch(index.store_.row(node)); }
};

// Approximate distance: the query against a node's SQ8 code row (4x less memory to read).
struct HnswIndex::Sq8Distance {
    const HnswIndex& index;
    const Sq8Query& query;
    float operator()(InternalId node) const noexcept { return query.distance(index.code(node)); }
    void prefetch(InternalId node) const noexcept { HnswIndex::prefetch(index.code(node)); }
};

HnswIndex::HnswIndex(std::size_t dim, Metric metric, HnswParams params)
    : store_(dim, metric),
      params_(params),
      m0_(2 * params.M),
      level_mult_(1.0 / std::log(static_cast<double>(std::max<std::size_t>(params.M, 2)))),
      rng_(params.seed) {
    if (params.M < 2) {
        throw std::invalid_argument("HnswIndex: M must be >= 2");
    }
    if (params.ef_construction < params.M) {
        throw std::invalid_argument("HnswIndex: ef_construction must be >= M");
    }
}

void HnswIndex::reserve(std::size_t n) {
    store_.reserve(n);
    level0_.reserve(n * (m0_ + 1));
    upper_.reserve(n);
    levels_.reserve(n);
    deleted_.reserve(n);
    if (sq8_) {
        codes_.reserve(n * store_.padded_dim());
    }
}

float HnswIndex::distance(const float* query, InternalId node) const noexcept {
    const DistanceKernels& k = distance_kernels();
    const float* row = store_.row(node);
    const std::size_t pdim = store_.padded_dim();
    switch (store_.metric()) {
        case Metric::L2:
            return k.l2_squared(query, row, pdim);
        case Metric::InnerProduct:
            return -k.inner_product(query, row, pdim);
        case Metric::Cosine:
            return 1.0f - k.inner_product(query, row, pdim);
    }
    return 0.0f;
}

void HnswIndex::prefetch(const void* p) noexcept {
    // The first two cache lines (128 bytes); the CPU's own prefetcher notices
    // the sequential pattern and fetches the rest of the row.
    const char* c = static_cast<const char*>(p);
    __builtin_prefetch(c);
    __builtin_prefetch(c + 64);
}

bool HnswIndex::remove(VectorId id) {
    const auto node = store_.find(id);
    if (!node.has_value() || deleted_[*node] != 0) {
        return false;
    }
    deleted_[*node] = 1;
    ++deleted_count_;
    return true;
}

bool HnswIndex::is_deleted(VectorId id) const {
    const auto node = store_.find(id);
    return node.has_value() && deleted_[*node] != 0;
}

float HnswIndex::distance_between(InternalId a, InternalId b) const noexcept {
    return distance(store_.row(a), b);
}

int HnswIndex::random_level() {
    // Exponentially fewer nodes per layer: P(level >= l) = M^-l.
    std::uniform_real_distribution<double> uniform(std::numeric_limits<double>::min(), 1.0);
    const double level = -std::log(uniform(rng_)) * level_mult_;
    return static_cast<int>(std::min(level, 30.0));
}

std::span<const InternalId> HnswIndex::neighbors(InternalId node, int level) const {
    if (level == 0) {
        const InternalId* block = level0_.data() + std::size_t{node} * (m0_ + 1);
        return {block + 1, block[0]};
    }
    const auto& lists = upper_[node];
    if (level > static_cast<int>(lists.size())) {
        return {};
    }
    return lists[static_cast<std::size_t>(level - 1)];
}

void HnswIndex::set_links(InternalId node, int level, const std::vector<InternalId>& links) {
    if (level == 0) {
        InternalId* block = level0_.data() + std::size_t{node} * (m0_ + 1);
        block[0] = static_cast<InternalId>(links.size());
        std::copy(links.begin(), links.end(), block + 1);
    } else {
        upper_[node][static_cast<std::size_t>(level - 1)] = links;
    }
}

template <bool kLocked, bool kSkipDeleted, typename Dist>
std::vector<HnswIndex::Candidate> HnswIndex::search_layer(const Dist& dist,
                                                          const std::vector<Candidate>& entry,
                                                          std::size_t ef, int level,
                                                          const IdFilter* filter) const {
    // May this node appear in the results? (Always true unless skipping.)
    auto returnable = [&](InternalId node) {
        if constexpr (!kSkipDeleted) {
            return true;
        } else {
            return deleted_[node] == 0 && (filter == nullptr || (*filter)(store_.id_at(node)));
        }
    };
    VisitedList& visited = thread_visited_list();
    visited.prepare(store_.size());

    // candidates: nodes still to explore, closest first.
    // results:    best ef found so far, farthest on top (easy to evict).
    std::priority_queue<Candidate, std::vector<Candidate>, CloserFirst> candidates;
    std::priority_queue<Candidate, std::vector<Candidate>, FartherFirst> results;
    for (const Candidate& c : entry) {
        visited.visit(c.second);
        candidates.push(c);
        if (returnable(c.second)) {
            results.push(c);
        }
    }
    while (results.size() > ef) results.pop();

    // Distance a new node must beat (infinite until we have ef results).
    auto bound = [&]() {
        return results.size() < ef ? std::numeric_limits<float>::infinity() : results.top().first;
    };

    std::vector<InternalId> scratch;  // copy of a link list (locked mode only)
    if constexpr (kLocked) {
        scratch.reserve(m0_);
    }

    while (!candidates.empty()) {
        const Candidate current = candidates.top();
        // Every remaining candidate is farther than our worst result: stop.
        if (current.first > bound()) {
            break;
        }
        candidates.pop();

        std::span<const InternalId> links;
        if constexpr (kLocked) {
            std::lock_guard<std::mutex> guard(node_locks_[current.second]);
            const auto live = neighbors(current.second, level);
            scratch.assign(live.begin(), live.end());
            links = scratch;
        } else {
            links = neighbors(current.second, level);
        }

        // Start loading the first neighbor's vector right away.
        if (!links.empty()) {
            dist.prefetch(links[0]);
        }
        for (std::size_t i = 0; i < links.size(); ++i) {
            const InternalId nb = links[i];
            // While we compute this distance, the next vector is on its way.
            if (i + 1 < links.size()) {
                dist.prefetch(links[i + 1]);
            }
            if (!visited.visit(nb)) {
                continue;
            }
            const float d = dist(nb);
            if (d < bound()) {
                candidates.emplace(d, nb);  // explore it either way...
                if (returnable(nb)) {
                    results.emplace(d, nb);  // ...but only return live nodes
                    if (results.size() > ef) {
                        results.pop();
                    }
                }
            }
        }
    }

    std::vector<Candidate> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top());
        results.pop();
    }
    return out;
}

std::vector<InternalId> HnswIndex::select_neighbors(std::vector<Candidate> candidates,
                                                    std::size_t m) const {
    // The HNSW heuristic: take candidates closest-first, but skip one if it is
    // closer to an already chosen neighbor than to the new node. This keeps
    // links pointing in DIFFERENT directions, so the graph stays navigable
    // (it can reach other clusters instead of only the nearest crowd).
    std::sort(candidates.begin(), candidates.end());
    std::vector<InternalId> selected;
    selected.reserve(m);
    for (const Candidate& c : candidates) {
        if (selected.size() >= m) {
            break;
        }
        bool diverse = true;
        for (InternalId s : selected) {
            if (distance_between(c.second, s) < c.first) {
                diverse = false;
                break;
            }
        }
        if (diverse) {
            selected.push_back(c.second);
        }
    }
    return selected;
}

void HnswIndex::connect(InternalId node, InternalId neighbor, int level) {
    // Add the reverse link neighbor -> node. If the neighbor is full,
    // re-pick its best links with the same heuristic.
    if (neighbor == node) {
        return;  // defensive: a node is never its own neighbor
    }
    std::lock_guard<std::mutex> guard(node_locks_[neighbor]);
    const auto current = neighbors(neighbor, level);
    std::vector<InternalId> links(current.begin(), current.end());
    if (std::find(links.begin(), links.end(), node) != links.end()) {
        return;
    }
    if (links.size() < max_links(level)) {
        links.push_back(node);
    } else {
        std::vector<Candidate> pool;
        pool.reserve(links.size() + 1);
        pool.emplace_back(distance_between(neighbor, node), node);
        for (InternalId l : links) {
            pool.emplace_back(distance_between(neighbor, l), l);
        }
        links = select_neighbors(std::move(pool), max_links(level));
    }
    set_links(neighbor, level, links);
}

void HnswIndex::ensure_locks(std::size_t n) {
    if (n <= lock_count_) {
        return;
    }
    // Only called while no other thread is using the locks (single-threaded
    // phase), so replacing the array is safe.
    const std::size_t count = std::max({n, lock_count_ * 2, std::size_t{1024}});
    node_locks_ = std::make_unique<std::mutex[]>(count);
    lock_count_ = count;
}

InternalId HnswIndex::store_node(VectorId id, std::span<const float> vec) {
    const InternalId node = store_.add(id, vec);  // validates dim + duplicate id
    const int level = random_level();
    level0_.resize(level0_.size() + m0_ + 1, 0);
    if (sq8_) {  // compressed index: new vectors get a code too
        const std::size_t pdim = store_.padded_dim();
        codes_.resize(codes_.size() + pdim, 0);
        sq8_->encode(store_.row(node), codes_.data() + std::size_t{node} * pdim);
    }
    // After growing, nothing points into a mapped file anymore: release it.
    if (mapping_ && !store_.is_external() && !level0_.is_mapped() && !codes_.is_mapped()) {
        mapping_.reset();
    }
    upper_.emplace_back(static_cast<std::size_t>(level));
    levels_.push_back(static_cast<std::uint8_t>(level));
    deleted_.push_back(0);
    ensure_locks(store_.size());
    return node;
}

void HnswIndex::link(InternalId node) {
    const int level = levels_[node];

    std::unique_lock<std::mutex> global(global_mutex_);
    if (max_level_ < 0) {  // first node of the graph
        entry_point_ = node;
        max_level_ = level;
        return;
    }
    const int top = max_level_;
    const InternalId start = entry_point_;
    // Rare case: this node becomes the new top of the graph. Keep the global
    // lock for the whole insert so no one else changes the entry point.
    if (level <= top) {
        global.unlock();
    }

    // Building always uses exact floats: the graph's quality decides recall.
    const FloatDistance dist{*this, store_.row(node)};  // stored copy: padded (+ normalized)
    std::vector<Candidate> entry{{dist(start), start}};

    // 1. Above the new node's level: greedy walk (ef = 1) to get close fast.
    for (int l = top; l > level; --l) {
        entry = search_layer<true>(dist, entry, 1, l);
    }
    // 2. On each of the node's levels: find good neighbors and link both ways.
    for (int l = std::min(level, top); l >= 0; --l) {
        std::vector<Candidate> found = search_layer<true>(dist, entry, params_.ef_construction, l);
        // With parallel inserts, another thread may already have linked TO this
        // node, so the search can find the node itself. Never link to yourself.
        std::erase_if(found, [node](const Candidate& c) { return c.second == node; });
        const std::vector<InternalId> links = select_neighbors(found, params_.M);
        {
            // Set our own links BEFORE others link to us, so anyone who finds
            // this node can already walk on from it.
            std::lock_guard<std::mutex> guard(node_locks_[node]);
            set_links(node, l, links);
        }
        for (InternalId nb : links) {
            connect(node, nb, l);
        }
        entry = std::move(found);
    }

    if (level > top) {  // we still hold the global lock
        entry_point_ = node;
        max_level_ = level;
    }
}

void HnswIndex::add(VectorId id, std::span<const float> vec) { link(store_node(id, vec)); }

void HnswIndex::add_batch(std::span<const VectorId> ids, std::span<const float> vectors,
                          ThreadPool& pool) {
    const std::size_t dim = store_.dim();
    const std::size_t n = ids.size();
    if (vectors.size() != n * dim) {
        throw std::invalid_argument("HnswIndex: add_batch expected " + std::to_string(n * dim) +
                                    " floats, got " + std::to_string(vectors.size()));
    }
    // Validate ALL ids first: failing halfway would leave stored-but-unlinked nodes.
    std::unordered_set<VectorId> seen;
    seen.reserve(n);
    for (VectorId id : ids) {
        if (store_.find(id).has_value() || !seen.insert(id).second) {
            throw std::invalid_argument("HnswIndex: duplicate id " + std::to_string(id));
        }
    }
    if (n == 0) {
        return;
    }

    // Phase 1 (one thread): store every vector and pick its level. After this,
    // no array grows, so threads can safely work on the graph in phase 2.
    reserve(store_.size() + n);
    const std::size_t first = store_.size();
    for (std::size_t i = 0; i < n; ++i) {
        store_node(ids[i], vectors.subspan(i * dim, dim));
    }

    // Phase 2 (all threads): link every node into the graph.
    pool.parallel_for(n, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            link(static_cast<InternalId>(first + i));
        }
    });
}

std::vector<SearchResult> HnswIndex::search(std::span<const float> query, std::size_t k,
                                            std::size_t ef) const {
    return search(query, k, ef, nullptr);
}

std::vector<SearchResult> HnswIndex::search(std::span<const float> query, std::size_t k,
                                            std::size_t ef, const IdFilter* filter) const {
    const std::size_t dim = store_.dim();
    if (query.size() != dim) {
        throw std::invalid_argument("HnswIndex: expected query dimension " + std::to_string(dim) +
                                    ", got " + std::to_string(query.size()));
    }
    if (max_level_ < 0 || k == 0) {
        return {};
    }
    std::vector<float> q(store_.padded_dim(), 0.0f);
    std::copy(query.begin(), query.end(), q.begin());
    if (store_.metric() == Metric::Cosine) {
        normalize(q.data(), dim);
    }

    const std::size_t width = std::max(ef, k);
    TopK top(k);
    if (sq8_) {
        // 1. Walk the graph using the small SQ8 codes (approximate distances).
        const Sq8Query sq = sq8_->prepare(q.data(), store_.metric());
        // 2. Re-rank the `width` candidates with the exact float vectors: this
        //    repairs most of the order quantization blurred. Only these few
        //    float rows are read, so the rest can stay cold on disk.
        for (const Candidate& c : search_graph(Sq8Distance{*this, sq}, width, filter)) {
            top.push(store_.id_at(c.second), distance(q.data(), c.second));
        }
    } else {
        for (const Candidate& c : search_graph(FloatDistance{*this, q.data()}, width, filter)) {
            top.push(store_.id_at(c.second), c.first);
        }
    }
    return top.take_sorted();
}

std::vector<SearchResult> HnswIndex::search_exact(std::span<const float> query, std::size_t k,
                                                  std::span<const VectorId> ids) const {
    const std::size_t dim = store_.dim();
    if (query.size() != dim) {
        throw std::invalid_argument("HnswIndex: expected query dimension " + std::to_string(dim) +
                                    ", got " + std::to_string(query.size()));
    }
    std::vector<float> q(store_.padded_dim(), 0.0f);
    std::copy(query.begin(), query.end(), q.begin());
    if (store_.metric() == Metric::Cosine) {
        normalize(q.data(), dim);
    }
    TopK top(k);
    for (VectorId id : ids) {
        const auto node = store_.find(id);
        if (node.has_value() && deleted_[*node] == 0) {
            top.push(id, distance(q.data(), *node));
        }
    }
    return top.take_sorted();
}

std::vector<SearchResult> HnswIndex::search_brute(std::span<const float> query, std::size_t k,
                                                  const IdFilter* filter) const {
    const std::size_t dim = store_.dim();
    if (query.size() != dim) {
        throw std::invalid_argument("HnswIndex: expected query dimension " + std::to_string(dim) +
                                    ", got " + std::to_string(query.size()));
    }
    std::vector<float> q(store_.padded_dim(), 0.0f);
    std::copy(query.begin(), query.end(), q.begin());
    if (store_.metric() == Metric::Cosine) {
        normalize(q.data(), dim);
    }
    TopK top(k);
    for (std::size_t i = 0; i < store_.size(); ++i) {
        const auto node = static_cast<InternalId>(i);
        if (deleted_[i] != 0) continue;
        if (filter != nullptr && !(*filter)(store_.id_at(node))) continue;
        top.push(store_.id_at(node), distance(q.data(), node));
    }
    return top.take_sorted();
}

template <typename Dist>
std::vector<HnswIndex::Candidate> HnswIndex::search_graph(const Dist& dist, std::size_t ef,
                                                          const IdFilter* filter) const {
    std::vector<Candidate> entry{{dist(entry_point_), entry_point_}};
    for (int l = max_level_; l > 0; --l) {
        entry = search_layer<false>(dist, entry, 1, l);
    }
    // The cheaper loop (no checks) when nothing can be excluded.
    const bool skip = deleted_count_ > 0 || filter != nullptr;
    return skip ? search_layer<false, true>(dist, entry, ef, 0, filter)
                : search_layer<false, false>(dist, entry, ef, 0);
}

void HnswIndex::compress() {
    const std::size_t n = store_.size();
    const std::size_t pdim = store_.padded_dim();
    auto quantizer = std::make_unique<Sq8Quantizer>(Sq8Quantizer::train(
        n > 0 ? store_.row(0) : nullptr, n, pdim, store_.dim(), pdim));
    MappedOrOwned<std::uint8_t> codes;
    codes.resize(n * pdim, 0);
    for (std::size_t i = 0; i < n; ++i) {
        quantizer->encode(store_.row(static_cast<InternalId>(i)), codes.data() + i * pdim);
    }
    sq8_ = std::move(quantizer);
    codes_ = std::move(codes);
}

void HnswIndex::for_each_live(
    const std::function<void(VectorId, std::span<const float>)>& fn) const {
    const std::size_t dim = store_.dim();
    for (std::size_t i = 0; i < store_.size(); ++i) {
        if (deleted_[i] == 0) {
            const auto node = static_cast<InternalId>(i);
            fn(store_.id_at(node), std::span<const float>(store_.row(node), dim));
        }
    }
}

std::vector<std::vector<SearchResult>> HnswIndex::search_batch(std::span<const float> queries,
                                                               std::size_t num_queries,
                                                               std::size_t k, std::size_t ef,
                                                               ThreadPool& pool) const {
    const std::size_t dim = store_.dim();
    if (queries.size() != num_queries * dim) {
        throw std::invalid_argument("HnswIndex: search_batch expected " +
                                    std::to_string(num_queries * dim) + " floats, got " +
                                    std::to_string(queries.size()));
    }
    std::vector<std::vector<SearchResult>> results(num_queries);
    pool.parallel_for(num_queries, [&](std::size_t begin, std::size_t end) {
        for (std::size_t q = begin; q < end; ++q) {
            results[q] = search(queries.subspan(q * dim, dim), k, ef);
        }
    });
    return results;
}

std::size_t HnswIndex::memory_bytes() const noexcept {
    std::size_t upper_bytes = upper_.capacity() * sizeof(upper_[0]);
    for (const auto& lists : upper_) {
        upper_bytes += lists.capacity() * sizeof(lists[0]);
        for (const auto& l : lists) {
            upper_bytes += l.capacity() * sizeof(InternalId);
        }
    }
    // Arrays that live in a mapped file are not heap: the OS page cache owns them.
    const std::size_t level0_bytes = level0_.is_mapped() ? 0 : level0_.capacity() * sizeof(InternalId);
    const std::size_t code_heap = codes_.is_mapped() ? 0 : codes_.capacity();
    const std::size_t sq8_params = sq8_ ? 2 * sq8_->padded_dim() * sizeof(float) : 0;
    return store_.memory_bytes() + level0_bytes + upper_bytes + levels_.capacity() +
           deleted_.capacity() + code_heap + sq8_params;
}

}  // namespace aura
