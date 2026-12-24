#include "http_api.hpp"

#include <httplib.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace aura {

using json = nlohmann::json;

// ============================== JSON conversion ==============================

namespace {

Value value_from_json(const json& j) {
    if (j.is_boolean()) return j.get<bool>();
    if (j.is_number_integer()) return j.get<std::int64_t>();
    if (j.is_number_float()) return j.get<double>();
    if (j.is_string()) return j.get<std::string>();
    throw std::invalid_argument("values must be bool, number or string, not " + std::string(j.type_name()));
}

Filter field_condition(const std::string& field, const json& cond) {
    if (!cond.is_object()) return Filter::eq(field, value_from_json(cond));
    std::vector<Filter> parts;
    for (const auto& [op, v] : cond.items()) {
        if (op == "$eq") parts.push_back(Filter::eq(field, value_from_json(v)));
        else if (op == "$ne") parts.push_back(Filter::ne(field, value_from_json(v)));
        else if (op == "$lt") parts.push_back(Filter::lt(field, value_from_json(v)));
        else if (op == "$lte") parts.push_back(Filter::le(field, value_from_json(v)));
        else if (op == "$gt") parts.push_back(Filter::gt(field, value_from_json(v)));
        else if (op == "$gte") parts.push_back(Filter::ge(field, value_from_json(v)));
        else if (op == "$in") {
            if (!v.is_array()) throw std::invalid_argument("$in needs an array");
            std::vector<Value> values;
            for (const auto& x : v) values.push_back(value_from_json(x));
            parts.push_back(Filter::in(field, std::move(values)));
        } else if (op == "$exists") {
            if (!v.is_boolean()) throw std::invalid_argument("$exists needs true or false");
            parts.push_back(v.get<bool>() ? Filter::exists(field) : Filter::not_(Filter::exists(field)));
        } else {
            throw std::invalid_argument("unknown filter operator '" + op + "'");
        }
    }
    if (parts.empty()) throw std::invalid_argument("empty condition for field '" + field + "'");
    return parts.size() == 1 ? parts[0] : Filter::and_(std::move(parts));
}

}  // namespace

Metadata metadata_from_json(const json& j) {
    if (j.is_null()) return {};
    if (!j.is_object()) throw std::invalid_argument("metadata must be an object");
    Metadata m;
    for (const auto& [k, v] : j.items()) m[k] = value_from_json(v);
    return m;
}

json metadata_to_json(const Metadata& m) {
    json j = json::object();
    for (const auto& [k, v] : m) std::visit([&](const auto& x) { j[k] = x; }, v);
    return j;
}

Filter filter_from_json(const json& j) {
    if (!j.is_object()) throw std::invalid_argument("a filter must be an object");
    std::vector<Filter> parts;
    for (const auto& [key, v] : j.items()) {
        if (key == "$and" || key == "$or") {
            if (!v.is_array()) throw std::invalid_argument(key + " needs an array");
            std::vector<Filter> children;
            for (const auto& c : v) children.push_back(filter_from_json(c));
            parts.push_back(key == "$and" ? Filter::and_(std::move(children)) : Filter::or_(std::move(children)));
        } else if (key == "$not") {
            parts.push_back(Filter::not_(filter_from_json(v)));
        } else if (!key.empty() && key[0] == '$') {
            throw std::invalid_argument("unknown filter operator '" + key + "'");
        } else {
            parts.push_back(field_condition(key, v));
        }
    }
    if (parts.empty()) throw std::invalid_argument("empty filter");
    return parts.size() == 1 ? parts[0] : Filter::and_(std::move(parts));
}

// ============================== HTTP ==============================

namespace {

// An error with a specific HTTP status (404 and friends).
struct HttpError : std::runtime_error {
    int status;
    HttpError(int s, const std::string& m) : std::runtime_error(m), status(s) {}
};

void reply(httplib::Response& res, int status, const json& body) {
    res.status = status;
    res.set_content(body.dump(), "application/json");
}

// Wraps a handler so that no exception ever escapes: each kind of error
// becomes the right status code with {"error": "..."}.
template <typename F>
httplib::Server::Handler guarded(F handler) {
    return [handler](const httplib::Request& req, httplib::Response& res) {
        try {
            handler(req, res);
        } catch (const HttpError& e) {
            reply(res, e.status, {{"error", e.what()}});
        } catch (const json::exception& e) {
            reply(res, 400, {{"error", std::string("bad JSON: ") + e.what()}});
        } catch (const std::invalid_argument& e) {
            reply(res, 400, {{"error", e.what()}});
        } catch (const CollectionExists& e) {
            reply(res, 409, {{"error", e.what()}});
        } catch (const std::exception& e) {
            reply(res, 500, {{"error", e.what()}});
        }
    };
}

json body_of(const httplib::Request& req) {
    if (req.body.empty()) return json::object();
    return json::parse(req.body);  // throws json::exception -> 400
}

std::shared_ptr<Database> collection(CollectionManager& m, const std::string& name) {
    auto db = m.get(name);
    if (!db) throw HttpError(404, "collection '" + name + "' not found");
    return db;
}

std::vector<float> vector_from_json(const json& j, std::size_t dim, const char* what) {
    if (!j.is_array()) throw std::invalid_argument(std::string(what) + " must be an array of numbers");
    if (j.size() != dim) {
        throw std::invalid_argument(std::string(what) + " must have " + std::to_string(dim) +
                                    " numbers, got " + std::to_string(j.size()));
    }
    std::vector<float> v;
    v.reserve(dim);
    for (const auto& x : j) {
        if (!x.is_number()) throw std::invalid_argument(std::string(what) + " must contain only numbers");
        v.push_back(x.get<float>());
    }
    return v;
}

VectorId id_from_path(const std::string& s) {
    try {
        std::size_t used = 0;
        const auto id = std::stoull(s, &used);
        if (used == s.size()) return id;
    } catch (const std::exception&) {
    }
    throw std::invalid_argument("bad vector id '" + s + "'");
}

json stats(const std::string& name, const Database& db) {
    return {{"name", name}, {"dim", db.dim()}, {"metric", metric_name(db.metric())},
            {"size", db.size()}, {"segments", db.segment_count()}};
}

}  // namespace

void register_routes(httplib::Server& svr, CollectionManager& m) {
    const std::string coll = R"(/collections/([A-Za-z0-9_-]{1,64}))";

    svr.Get("/health", guarded([](const auto&, auto& res) { reply(res, 200, {{"status", "ok"}}); }));

    // A friendly answer for someone who opens the server in a browser.
    svr.Get("/", guarded([](const auto&, auto& res) {
        reply(res, 200, {{"name", "AuraDB"}, {"version", "0.1.0"},
                         {"docs", "https://github.com/TEJASTATODE/AuraDB#api-at-a-glance"},
                         {"endpoints", {"GET /health", "GET /collections", "PUT /collections/{name}",
                                        "GET /collections/{name}", "DELETE /collections/{name}",
                                        "POST /collections/{name}/vectors", "GET /collections/{name}/vectors/{id}",
                                        "DELETE /collections/{name}/vectors/{id}", "POST /collections/{name}/search",
                                        "GET /collections/{name}/tuning", "POST /collections/{name}/checkpoint",
                                        "POST /collections/{name}/compact"}}});
    }));

    svr.Get("/collections", guarded([&m](const auto&, auto& res) {
        json list = json::array();
        for (const auto& name : m.list()) {
            if (auto db = m.get(name)) list.push_back(stats(name, *db));
        }
        reply(res, 200, {{"collections", list}});
    }));

    svr.Put(coll, guarded([&m](const httplib::Request& req, auto& res) {
        const json body = body_of(req);
        const auto metric = parse_metric(body.value("metric", "l2"));
        if (!metric) throw std::invalid_argument("metric must be 'l2', 'ip' or 'cosine'");
        if (!body.contains("dim") || !body["dim"].is_number_unsigned()) {
            throw std::invalid_argument("'dim' (a positive integer) is required");
        }
        const std::string name = req.matches[1];
        auto db = m.create(name, body["dim"].get<std::size_t>(), *metric);
        reply(res, 201, stats(name, *db));
    }));

    svr.Get(coll, guarded([&m](const httplib::Request& req, auto& res) {
        const std::string name = req.matches[1];
        reply(res, 200, stats(name, *collection(m, name)));
    }));

    svr.Delete(coll, guarded([&m](const httplib::Request& req, auto& res) {
        const std::string name = req.matches[1];
        if (!m.drop(name)) throw HttpError(404, "collection '" + name + "' not found");
        reply(res, 200, {{"dropped", name}});
    }));

    // Add vectors: one WAL fsync for the whole request.
    svr.Post(coll + "/vectors", guarded([&m](const httplib::Request& req, auto& res) {
        auto db = collection(m, req.matches[1]);
        const json body = body_of(req);
        if (!body.contains("vectors") || !body["vectors"].is_array()) {
            throw std::invalid_argument("'vectors' must be an array of {id, values, metadata?}");
        }
        std::vector<VectorId> ids;
        std::vector<float> data;
        std::vector<Metadata> metas;
        bool any_meta = false;
        for (const auto& v : body["vectors"]) {
            if (!v.is_object() || !v.contains("id") || !v["id"].is_number_unsigned()) {
                throw std::invalid_argument("every vector needs a non-negative integer 'id'");
            }
            ids.push_back(v["id"].get<VectorId>());
            const auto values = vector_from_json(v.value("values", json()), db->dim(), "'values'");
            data.insert(data.end(), values.begin(), values.end());
            metas.push_back(metadata_from_json(v.value("metadata", json())));
            any_meta = any_meta || !metas.back().empty();
        }
        db->add_batch(ids, data, any_meta ? std::span<const Metadata>(metas) : std::span<const Metadata>());
        reply(res, 200, {{"added", ids.size()}});
    }));

    svr.Get(coll + R"(/vectors/(\d+))", guarded([&m](const httplib::Request& req, auto& res) {
        auto db = collection(m, req.matches[1]);
        const VectorId id = id_from_path(req.matches[2]);
        const auto meta = db->get_metadata(id);
        if (!meta) throw HttpError(404, "no metadata for vector " + std::to_string(id));
        reply(res, 200, {{"id", id}, {"metadata", metadata_to_json(*meta)}});
    }));

    svr.Delete(coll + R"(/vectors/(\d+))", guarded([&m](const httplib::Request& req, auto& res) {
        auto db = collection(m, req.matches[1]);
        const VectorId id = id_from_path(req.matches[2]);
        if (!db->remove(id)) throw HttpError(404, "vector " + std::to_string(id) + " not found");
        reply(res, 200, {{"removed", id}});
    }));

    svr.Post(coll + "/search", guarded([&m](const httplib::Request& req, auto& res) {
        auto db = collection(m, req.matches[1]);
        const json body = body_of(req);
        const auto query = vector_from_json(body.value("vector", json()), db->dim(), "'vector'");
        const auto k = body.value("k", 10);
        if (k < 1 || k > 1000) throw std::invalid_argument("'k' must be between 1 and 1000");
        std::optional<Filter> filter;
        if (body.contains("filter") && !body["filter"].is_null()) filter = filter_from_json(body["filter"]);
        // Default: self-tuned to 95% recall (Step 8A). "ef" sets the effort by hand.
        if (body.contains("ef") && body.contains("target_recall")) {
            throw std::invalid_argument("give 'ef' or 'target_recall', not both");
        }
        std::vector<SearchResult> results;
        if (body.contains("ef")) {
            const auto ef = body["ef"].get<int>();
            if (ef < 1 || ef > 4096) throw std::invalid_argument("'ef' must be between 1 and 4096");
            results = db->search(query, static_cast<std::size_t>(k), static_cast<std::size_t>(ef),
                                 filter ? &*filter : nullptr);
        } else {
            results = db->search_target(query, static_cast<std::size_t>(k), body.value("target_recall", 0.95),
                                        filter ? &*filter : nullptr);
        }
        json out = json::array();
        for (const auto& r : results) {
            json item = {{"id", r.id}, {"distance", r.distance}};
            if (const auto meta = db->get_metadata(r.id)) item["metadata"] = metadata_to_json(*meta);
            out.push_back(std::move(item));
        }
        reply(res, 200, {{"results", out}});
    }));

    // How the self-tuning searches each segment: GET .../tuning?target_recall=0.95
    svr.Get(coll + "/tuning", guarded([&m](const httplib::Request& req, auto& res) {
        auto db = collection(m, req.matches[1]);
        double target = 0.95;
        if (req.has_param("target_recall")) {
            try {
                target = std::stod(req.get_param_value("target_recall"));
            } catch (const std::exception&) {
                throw std::invalid_argument("target_recall must be a number");
            }
        }
        json segments = json::array();
        for (const auto& s : db->tuning_report(target)) {
            segments.push_back({{"segment", s.segment == UINT64_MAX ? json("active") : json(s.segment)},
                                {"size", s.size}, {"ef", s.ef}, {"measured_recall", s.recall},
                                {"learned_from_queries", s.from_real_queries}});
        }
        reply(res, 200, {{"target_recall", target}, {"segments", segments}});
    }));

    svr.Post(coll + "/checkpoint", guarded([&m](const httplib::Request& req, auto& res) {
        collection(m, req.matches[1])->checkpoint();
        reply(res, 200, {{"ok", true}});
    }));

    svr.Post(coll + "/compact", guarded([&m](const httplib::Request& req, auto& res) {
        const bool merged = collection(m, req.matches[1])->compact();
        reply(res, 200, {{"compacted", merged}});
    }));
}

}  // namespace aura
