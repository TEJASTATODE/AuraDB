#include "collection_manager.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>

#include "aura/io.hpp"

namespace aura {

namespace fs = std::filesystem;

std::string metric_name(Metric m) {
    switch (m) {
        case Metric::L2: return "l2";
        case Metric::InnerProduct: return "ip";
        case Metric::Cosine: return "cosine";
    }
    return "l2";
}

std::optional<Metric> parse_metric(const std::string& name) {
    if (name == "l2") return Metric::L2;
    if (name == "ip" || name == "inner_product" || name == "dot") return Metric::InnerProduct;
    if (name == "cosine" || name == "cos") return Metric::Cosine;
    return std::nullopt;
}

bool CollectionManager::valid_name(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    for (char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                        c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

CollectionManager::CollectionManager(std::string data_dir, bool background_compaction)
    : data_dir_(std::move(data_dir)), background_compaction_(background_compaction) {
    fs::create_directories(data_dir_);
    for (const auto& entry : fs::directory_iterator(data_dir_)) {
        const std::string name = entry.path().filename().string();
        const std::string config_path = entry.path().string() + "/collection.json";
        if (!entry.is_directory() || !valid_name(name) || !fs::exists(config_path)) continue;
        std::ifstream in(config_path);
        const auto config = nlohmann::json::parse(in);
        const auto metric = parse_metric(config.at("metric").get<std::string>());
        if (!metric) throw std::runtime_error("bad metric in " + config_path);
        collections_[name] = open_collection(name, config.at("dim").get<std::size_t>(), *metric);
    }
}

std::shared_ptr<Database> CollectionManager::open_collection(const std::string& name, std::size_t dim,
                                                            Metric metric) {
    DatabaseOptions options;
    options.dim = dim;
    options.metric = metric;
    std::shared_ptr<Database> db = Database::open(data_dir_ + "/" + name + "/db", options);
    if (background_compaction_) db->start_background_compaction(std::chrono::seconds(5));
    return db;
}

std::shared_ptr<Database> CollectionManager::create(const std::string& name, std::size_t dim,
                                                    Metric metric) {
    if (!valid_name(name)) {
        throw std::invalid_argument("collection names use letters, digits, '_' and '-' (max 64)");
    }
    if (dim == 0 || dim > 65536) throw std::invalid_argument("dim must be between 1 and 65536");
    std::unique_lock lock(mutex_);
    if (collections_.contains(name)) throw CollectionExists("collection '" + name + "' already exists");

    const std::string dir = data_dir_ + "/" + name;
    fs::remove_all(dir);  // leftovers of a crash during an earlier create or drop
    fs::create_directories(dir);
    auto db = open_collection(name, dim, metric);
    // Written LAST and atomically: a folder without collection.json is ignored on startup.
    const std::string config = nlohmann::json{{"dim", dim}, {"metric", metric_name(metric)}}.dump();
    FileWriter out(dir + "/collection.json");
    out.write_bytes(config.data(), config.size());
    out.commit();
    collections_[name] = db;
    return db;
}

std::shared_ptr<Database> CollectionManager::get(const std::string& name) const {
    std::shared_lock lock(mutex_);
    const auto it = collections_.find(name);
    return it == collections_.end() ? nullptr : it->second;
}

bool CollectionManager::drop(const std::string& name) {
    std::shared_ptr<Database> db;
    {
        std::unique_lock lock(mutex_);
        const auto it = collections_.find(name);
        if (it == collections_.end()) return false;
        db = std::move(it->second);
        collections_.erase(it);
    }
    db->stop_background_compaction();
    // collection.json first: if we crash halfway, the folder is no longer a collection.
    fs::remove(data_dir_ + "/" + name + "/collection.json");
    fs::remove_all(data_dir_ + "/" + name);
    return true;
}

std::vector<std::string> CollectionManager::list() const {
    std::shared_lock lock(mutex_);
    std::vector<std::string> names;
    for (const auto& [name, db] : collections_) names.push_back(name);
    return names;
}

void CollectionManager::checkpoint_all() {
    std::shared_lock lock(mutex_);
    for (const auto& [name, db] : collections_) db->checkpoint();
}

}  // namespace aura
