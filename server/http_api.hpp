#pragma once

#include <nlohmann/json.hpp>

#include "aura/metadata.hpp"
#include "collection_manager.hpp"

namespace httplib {
class Server;
}

namespace aura {

// ---- JSON <-> AuraDB types (same rules as the Python package) ----
// Metadata values: bool, integer, float or string. Anything else is an error.
// Filters: MongoDB style, e.g. {"category": "shoes", "price": {"$lt": 100}}
//   operators: $eq $ne $lt $lte $gt $gte $in $exists, and $and $or $not.
// All of these throw std::invalid_argument on bad input (-> HTTP 400).
Metadata metadata_from_json(const nlohmann::json& j);
nlohmann::json metadata_to_json(const Metadata& m);
Filter filter_from_json(const nlohmann::json& j);

// Registers every REST endpoint (Step 7C) on `server`:
//   GET    /health
//   GET    /collections
//   PUT    /collections/{name}              {"dim": 128, "metric": "cosine"}
//   GET    /collections/{name}              stats
//   DELETE /collections/{name}
//   POST   /collections/{name}/vectors      {"vectors": [{"id", "values", "metadata"?}, ...]}
//   GET    /collections/{name}/vectors/{id} metadata of one vector
//   DELETE /collections/{name}/vectors/{id}
//   POST   /collections/{name}/search       {"vector", "k"?, "target_recall"? | "ef"?, "filter"?}
//   GET    /collections/{name}/tuning       ?target_recall=0.95 (self-tuning per segment)
//   POST   /collections/{name}/checkpoint
//   POST   /collections/{name}/compact
// Errors are always {"error": "..."} with 400, 404, 409 or 500.
void register_routes(httplib::Server& server, CollectionManager& collections);

}  // namespace aura
