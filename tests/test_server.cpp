// Step 7C: the HTTP API, tested through a real server on a local port.

#include <gtest/gtest.h>
#include <httplib.h>

#include <atomic>
#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "collection_manager.hpp"
#include "http_api.hpp"

using namespace aura;
using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

// A server running on a free port, for the duration of one test.
class TestServer {
public:
    explicit TestServer(const std::string& data_dir)
        : manager_(std::make_unique<CollectionManager>(data_dir, false)) {
        register_routes(server_, *manager_);
        port_ = server_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
    }
    ~TestServer() {
        server_.stop();
        thread_.join();
    }
    httplib::Client client() const { return httplib::Client("127.0.0.1", port_); }
    CollectionManager& manager() { return *manager_; }

private:
    std::unique_ptr<CollectionManager> manager_;
    httplib::Server server_;
    int port_ = 0;
    std::thread thread_;
};

std::string fresh_dir(const std::string& name) {
    const std::string d = ::testing::TempDir() + name;
    fs::remove_all(d);
    return d;
}

json call(httplib::Client& c, const std::string& method, const std::string& path,
          const json& body, int expected_status) {
    httplib::Result r = method == "GET"      ? c.Get(path)
                        : method == "DELETE" ? c.Delete(path)
                        : method == "PUT"    ? c.Put(path, body.dump(), "application/json")
                                             : c.Post(path, body.dump(), "application/json");
    EXPECT_TRUE(r) << method << " " << path << " failed to connect";
    if (!r) return json();
    EXPECT_EQ(r->status, expected_status) << method << " " << path << " -> " << r->body;
    return json::parse(r->body);
}

json vec_json(VectorId id, std::size_t dim) {
    std::mt19937 rng(static_cast<unsigned>(id + 1));
    std::normal_distribution<float> d(0.0f, 1.0f);
    json v = json::array();
    for (std::size_t i = 0; i < dim; ++i) v.push_back(d(rng));
    return v;
}

}  // namespace

TEST(Server, JsonFiltersFollowTheSameRules) {
    const Metadata m{{"cat", std::string("shoes")}, {"price", 49.5}, {"stock", std::int64_t{3}}};
    EXPECT_TRUE(filter_from_json(json::parse(R"({"cat": "shoes"})")).matches(m));
    EXPECT_TRUE(filter_from_json(json::parse(R"({"price": {"$gte": 10, "$lt": 50}})")).matches(m));
    EXPECT_FALSE(filter_from_json(json::parse(R"({"price": {"$gt": 50}})")).matches(m));
    EXPECT_TRUE(filter_from_json(json::parse(R"({"cat": {"$in": ["hats", "shoes"]}})")).matches(m));
    EXPECT_TRUE(filter_from_json(json::parse(R"({"$or": [{"stock": 0}, {"stock": 3}]})")).matches(m));
    EXPECT_FALSE(filter_from_json(json::parse(R"({"$not": {"cat": "shoes"}})")).matches(m));
    EXPECT_TRUE(filter_from_json(json::parse(R"({"brand": {"$exists": false}})")).matches(m));
    EXPECT_THROW(filter_from_json(json::parse(R"({"price": {"$near": 1}})")), std::invalid_argument);
    EXPECT_THROW(filter_from_json(json::parse(R"({"$xor": []})")), std::invalid_argument);
    EXPECT_THROW(metadata_from_json(json::parse(R"({"tags": ["a", "b"]})")), std::invalid_argument);
    EXPECT_EQ(metadata_from_json(metadata_to_json(m)), m);
}

TEST(Server, CollectionLifecycle) {
    TestServer server(fresh_dir("aura_srv_life"));
    auto c = server.client();
    EXPECT_EQ(call(c, "GET", "/health", {}, 200)["status"], "ok");
    EXPECT_EQ(call(c, "GET", "/", {}, 200)["name"], "AuraDB");
    const json created = call(c, "PUT", "/collections/docs", {{"dim", 4}, {"metric", "cosine"}}, 201);
    EXPECT_EQ(created["metric"], "cosine");
    EXPECT_EQ(created["size"], 0);
    call(c, "PUT", "/collections/docs", {{"dim", 4}}, 409);                 // exists
    call(c, "PUT", "/collections/bad", {{"dim", 4}, {"metric", "x"}}, 400);  // bad metric
    call(c, "PUT", "/collections/bad", {{"metric", "l2"}}, 400);              // no dim
    EXPECT_EQ(call(c, "GET", "/collections", {}, 200)["collections"].size(), 1u);
    call(c, "GET", "/collections/nope", {}, 404);
    call(c, "DELETE", "/collections/docs", {}, 200);
    call(c, "DELETE", "/collections/docs", {}, 404);
    EXPECT_EQ(call(c, "GET", "/collections", {}, 200)["collections"].size(), 0u);
    // A path that isn't a valid name never reaches a handler.
    auto r = c.Put("/collections/..%2Fetc", "{}", "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 404);
}

TEST(Server, AddSearchFilterGetDelete) {
    TestServer server(fresh_dir("aura_srv_crud"));
    auto c = server.client();
    const std::size_t dim = 8;
    call(c, "PUT", "/collections/items", {{"dim", dim}}, 201);
    json vectors = json::array();
    for (VectorId id = 0; id < 200; ++id) {
        vectors.push_back({{"id", id}, {"values", vec_json(id, dim)},
                           {"metadata", {{"cat", static_cast<int>(id % 4)}, {"name", "item" + std::to_string(id)}}}});
    }
    EXPECT_EQ(call(c, "POST", "/collections/items/vectors", {{"vectors", vectors}}, 200)["added"], 200);
    EXPECT_EQ(call(c, "GET", "/collections/items", {}, 200)["size"], 200);

    const json hit = call(c, "POST", "/collections/items/search", {{"vector", vec_json(42, dim)}, {"k", 3}}, 200);
    ASSERT_EQ(hit["results"].size(), 3u);
    EXPECT_EQ(hit["results"][0]["id"], 42);
    EXPECT_EQ(hit["results"][0]["metadata"]["name"], "item42");

    const json filtered = call(c, "POST", "/collections/items/search",
                               {{"vector", vec_json(42, dim)}, {"k", 10}, {"filter", {{"cat", 1}}}}, 200);
    ASSERT_EQ(filtered["results"].size(), 10u);
    for (const auto& r : filtered["results"]) EXPECT_EQ(r["id"].get<int>() % 4, 1);

    EXPECT_EQ(call(c, "GET", "/collections/items/vectors/7", {}, 200)["metadata"]["cat"], 3);
    call(c, "DELETE", "/collections/items/vectors/7", {}, 200);
    call(c, "DELETE", "/collections/items/vectors/7", {}, 404);
    call(c, "GET", "/collections/items/vectors/7", {}, 404);
    const json after = call(c, "POST", "/collections/items/search", {{"vector", vec_json(7, dim)}, {"k", 5}}, 200);
    for (const auto& r : after["results"]) EXPECT_NE(r["id"], 7);

    // Self-tuning (Step 8A): by target, by hand, never both; and the report.
    call(c, "POST", "/collections/items/search", {{"vector", vec_json(3, dim)}, {"target_recall", 0.99}}, 200);
    call(c, "POST", "/collections/items/search", {{"vector", vec_json(3, dim)}, {"ef", 32}}, 200);
    call(c, "POST", "/collections/items/search",
         {{"vector", vec_json(3, dim)}, {"ef", 32}, {"target_recall", 0.9}}, 400);
    call(c, "POST", "/collections/items/search", {{"vector", vec_json(3, dim)}, {"target_recall", 2}}, 400);
    const json tuning = call(c, "GET", "/collections/items/tuning?target_recall=0.9", {}, 200);
    EXPECT_EQ(tuning["segments"][0]["segment"], "active");

    call(c, "POST", "/collections/items/checkpoint", {}, 200);
    call(c, "POST", "/collections/items/compact", {}, 200);
}

TEST(Server, BadRequestsGetClearErrors) {
    TestServer server(fresh_dir("aura_srv_errors"));
    auto c = server.client();
    call(c, "PUT", "/collections/v", {{"dim", 3}}, 201);
    auto r = c.Post("/collections/v/search", "{not json", "application/json");
    ASSERT_TRUE(r);
    EXPECT_EQ(r->status, 400);
    EXPECT_TRUE(json::parse(r->body).contains("error"));
    call(c, "POST", "/collections/v/search", {{"vector", {1, 2}}}, 400);              // wrong dim
    call(c, "POST", "/collections/v/search", {{"vector", {1, 2, 3}}, {"k", 0}}, 400);  // bad k
    call(c, "POST", "/collections/v/search", {{"vector", {1, "x", 3}}}, 400);          // not numbers
    call(c, "POST", "/collections/v/vectors", {{"vectors", {{{"values", {1, 2, 3}}}}}}, 400);  // no id
    call(c, "POST", "/collections/v/vectors", {{"vectors", {{{"id", 1}, {"values", {1, 2, 3}}}}}}, 200);
    call(c, "POST", "/collections/v/vectors", {{"vectors", {{{"id", 1}, {"values", {1, 2, 3}}}}}}, 400);  // dup
    call(c, "POST", "/collections/nope/search", {{"vector", {1, 2, 3}}}, 404);
}

TEST(Server, CollectionsSurviveARestart) {
    const std::string dir = fresh_dir("aura_srv_restart");
    const std::size_t dim = 6;
    {
        TestServer server(dir);
        auto c = server.client();
        call(c, "PUT", "/collections/a", {{"dim", dim}, {"metric", "ip"}}, 201);
        call(c, "PUT", "/collections/b", {{"dim", dim}}, 201);
        json vectors = json::array();
        for (VectorId id = 0; id < 50; ++id)
            vectors.push_back({{"id", id}, {"values", vec_json(id, dim)}, {"metadata", {{"n", id}}}});
        call(c, "POST", "/collections/a/vectors", {{"vectors", vectors}}, 200);
    }  // no checkpoint: the WAL must bring everything back
    TestServer server(dir);
    auto c = server.client();
    const json a = call(c, "GET", "/collections/a", {}, 200);
    EXPECT_EQ(a["size"], 50);
    EXPECT_EQ(a["metric"], "ip");  // from collection.json
    EXPECT_EQ(call(c, "GET", "/collections/b", {}, 200)["size"], 0);
    EXPECT_EQ(call(c, "GET", "/collections/a/vectors/9", {}, 200)["metadata"]["n"], 9);
}

// Many clients at once. Run under ThreadSanitizer to prove there are no races.
TEST(Server, ManyClientsAtOnce) {
    TestServer server(fresh_dir("aura_srv_concurrent"));
    const std::size_t dim = 8;
    {
        auto c = server.client();
        call(c, "PUT", "/collections/x", {{"dim", dim}}, 201);
    }
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 6; ++t) {
        threads.emplace_back([&, t] {
            auto c = server.client();
            for (int i = 0; i < 30; ++i) {
                const VectorId id = static_cast<VectorId>(t * 1000 + i);
                json one = {{"vectors", {{{"id", id}, {"values", vec_json(id, dim)}}}}};
                auto w = c.Post("/collections/x/vectors", one.dump(), "application/json");
                auto s = c.Post("/collections/x/search", json{{"vector", vec_json(id, dim)}, {"k", 1}}.dump(),
                                "application/json");
                if (!w || w->status != 200 || !s || s->status != 200) ++failures;
            }
        });
    }
    for (auto& th : threads) th.join();
    EXPECT_EQ(failures.load(), 0);
    auto c = server.client();
    EXPECT_EQ(call(c, "GET", "/collections/x", {}, 200)["size"], 180);
}
