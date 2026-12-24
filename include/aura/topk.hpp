#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "aura/common.hpp"

namespace aura {

// Keeps the k best (smallest-distance) results seen so far.
//
// Internally a max-heap: the WORST kept result sits on top. A new candidate
// that is worse than the top is rejected with one comparison, which is what
// happens for almost every vector during a search. Cost: O(log k) per accepted
// candidate, O(1) per rejected one.
class TopK {
public:
    explicit TopK(std::size_t k) : k_(k) { heap_.reserve(k); }

    // The distance a new candidate must beat to get in.
    float threshold() const noexcept {
        return heap_.size() < k_ ? std::numeric_limits<float>::infinity()
                                 : heap_.front().distance;
    }

    void push(VectorId id, float distance) {
        if (k_ == 0) {
            return;
        }
        const SearchResult candidate{id, distance};
        if (heap_.size() < k_) {
            heap_.push_back(candidate);
            std::push_heap(heap_.begin(), heap_.end(), better);
        } else if (better(candidate, heap_.front())) {
            std::pop_heap(heap_.begin(), heap_.end(), better);
            heap_.back() = candidate;
            std::push_heap(heap_.begin(), heap_.end(), better);
        }
    }

    std::size_t size() const noexcept { return heap_.size(); }

    // Returns results sorted best-first and leaves this TopK empty.
    std::vector<SearchResult> take_sorted() {
        std::sort_heap(heap_.begin(), heap_.end(), better);
        std::vector<SearchResult> out = std::move(heap_);
        heap_.clear();
        return out;
    }

private:
    // Smaller distance wins; ties are broken by smaller id so results are
    // deterministic (the same query always gives the same answer).
    static bool better(const SearchResult& a, const SearchResult& b) noexcept {
        return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
    }

    std::size_t k_;
    std::vector<SearchResult> heap_;
};

}  // namespace aura