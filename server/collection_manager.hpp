#pragma once

#include <map>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "aura/database.hpp"

namespace aura {

// Thrown when creating a collection whose name is taken (HTTP 409).
struct CollectionExists : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string metric_name(Metric m);
std::optional<Metric> parse_metric(const std::string& name);  // "l2", "ip", "cosine"

// Many named collections (Step 7C), each one a full Database:
//
//   <data_dir>/<name>/collection.json   {"dim": 128, "metric": "cosine"}
//   <data_dir>/<name>/db/               the Database (MANIFEST, WAL, segments)
//
// collection.json lives OUTSIDE db/ because Database::open deletes every file
// in its directory that its MANIFEST doesn't list. It records the metric,
// which the database files alone don't keep.
//
// Thread-safe. get() hands out shared_ptrs, so a request still using a
// collection keeps it alive even if another request drops it meanwhile.
class CollectionManager {
public:
    // Opens every existing collection under data_dir (created if missing).
    explicit CollectionManager(std::string data_dir, bool background_compaction = true);

    std::shared_ptr<Database> create(const std::string& name, std::size_t dim, Metric metric);
    std::shared_ptr<Database> get(const std::string& name) const;  // nullptr if unknown
    bool drop(const std::string& name);
    std::vector<std::string> list() const;
    void checkpoint_all();  // on shutdown: next start needs no WAL replay

    // Letters, digits, '_' and '-', 1..64 chars: safe as a folder name.
    static bool valid_name(const std::string& name);

private:
    std::shared_ptr<Database> open_collection(const std::string& name, std::size_t dim, Metric metric);

    std::string data_dir_;
    bool background_compaction_;
    mutable std::shared_mutex mutex_;
    std::map<std::string, std::shared_ptr<Database>> collections_;
};

}  // namespace aura
