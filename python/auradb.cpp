// Python bindings (Step 7B): `import auradb`.
//
// A thin layer over aura::Database. It converts Python values (lists, NumPy
// arrays, dicts) into C++ ones and releases the GIL during heavy work, so
// other Python threads keep running while AuraDB searches or builds.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <string>
#include <vector>

#include "aura/database.hpp"

namespace py = pybind11;
using namespace aura;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

Metric parse_metric(const std::string& name) {
    if (name == "l2") return Metric::L2;
    if (name == "ip" || name == "inner_product" || name == "dot") return Metric::InnerProduct;
    if (name == "cosine" || name == "cos") return Metric::Cosine;
    throw py::value_error("metric must be 'l2', 'ip' or 'cosine', not '" + name + "'");
}

Value to_value(const py::handle& v) {
    // bool first: in Python, True is also an int.
    if (py::isinstance<py::bool_>(v)) return v.cast<bool>();
    if (py::isinstance<py::int_>(v)) return v.cast<std::int64_t>();
    if (py::isinstance<py::float_>(v)) return v.cast<double>();
    if (py::isinstance<py::str>(v)) return v.cast<std::string>();
    throw py::type_error("metadata values must be bool, int, float or str, not " +
                         std::string(py::str(py::type::of(v).attr("__name__"))));
}

py::object from_value(const Value& v) {
    return std::visit([](const auto& x) -> py::object { return py::cast(x); }, v);
}

Metadata to_metadata(const py::handle& obj) {
    Metadata m;
    if (obj.is_none()) return m;
    for (const auto& [k, v] : obj.cast<py::dict>()) m[k.cast<std::string>()] = to_value(v);
    return m;
}

py::dict from_metadata(const Metadata& m) {
    py::dict d;
    for (const auto& [k, v] : m) d[py::str(k)] = from_value(v);
    return d;
}

// MongoDB-style filters, the format most vector databases use:
//   {"category": "shoes"}                        equal
//   {"price": {"$lt": 100}}                      $eq $ne $lt $lte $gt $gte
//   {"color": {"$in": ["red", "blue"]}}          $in, {"$exists": True}
//   {"$and": [...]}, {"$or": [...]}, {"$not": {...}}
//   several keys in one dict = all must match
Filter to_filter(const py::handle& obj);

Filter field_condition(const std::string& field, const py::handle& cond) {
    if (!py::isinstance<py::dict>(cond)) return Filter::eq(field, to_value(cond));
    std::vector<Filter> parts;
    for (const auto& [k, v] : cond.cast<py::dict>()) {
        const auto op = k.cast<std::string>();
        if (op == "$eq") parts.push_back(Filter::eq(field, to_value(v)));
        else if (op == "$ne") parts.push_back(Filter::ne(field, to_value(v)));
        else if (op == "$lt") parts.push_back(Filter::lt(field, to_value(v)));
        else if (op == "$lte") parts.push_back(Filter::le(field, to_value(v)));
        else if (op == "$gt") parts.push_back(Filter::gt(field, to_value(v)));
        else if (op == "$gte") parts.push_back(Filter::ge(field, to_value(v)));
        else if (op == "$in") {
            std::vector<Value> values;
            for (const auto& x : v.cast<py::list>()) values.push_back(to_value(x));
            parts.push_back(Filter::in(field, std::move(values)));
        } else if (op == "$exists") {
            parts.push_back(v.cast<bool>() ? Filter::exists(field) : Filter::not_(Filter::exists(field)));
        } else {
            throw py::value_error("unknown filter operator '" + op + "'");
        }
    }
    if (parts.empty()) throw py::value_error("empty condition for field '" + field + "'");
    return parts.size() == 1 ? parts[0] : Filter::and_(std::move(parts));
}

Filter to_filter(const py::handle& obj) {
    if (!py::isinstance<py::dict>(obj)) throw py::type_error("a filter must be a dict");
    std::vector<Filter> parts;
    for (const auto& [k, v] : obj.cast<py::dict>()) {
        const auto key = k.cast<std::string>();
        if (key == "$and" || key == "$or") {
            std::vector<Filter> children;
            for (const auto& c : v.cast<py::list>()) children.push_back(to_filter(c));
            parts.push_back(key == "$and" ? Filter::and_(std::move(children))
                                          : Filter::or_(std::move(children)));
        } else if (key == "$not") {
            parts.push_back(Filter::not_(to_filter(v)));
        } else if (!key.empty() && key[0] == '$') {
            throw py::value_error("unknown filter operator '" + key + "'");
        } else {
            parts.push_back(field_condition(key, v));
        }
    }
    if (parts.empty()) throw py::value_error("empty filter");
    return parts.size() == 1 ? parts[0] : Filter::and_(std::move(parts));
}

std::span<const float> as_vector(const FloatArray& a, std::size_t dim) {
    if (a.ndim() != 1 || static_cast<std::size_t>(a.shape(0)) != dim) {
        throw py::value_error("expected a vector of " + std::to_string(dim) + " floats");
    }
    return {a.data(), dim};
}

py::list to_results(const std::vector<SearchResult>& results) {
    py::list out;
    for (const auto& r : results) out.append(py::make_tuple(r.id, r.distance));
    return out;
}

}  // namespace

PYBIND11_MODULE(auradb, m) {
    m.doc() = "AuraDB: a self-tuning vector database in C++";
    m.attr("__version__") = "0.1.0";

    py::class_<Database>(m, "Database", "A durable vector collection stored in one directory.")
        .def(py::init([](const std::string& path, std::size_t dim, const std::string& metric,
                         bool sync_every_write, std::size_t seal_threshold, bool compress,
                         std::size_t M, std::size_t ef_construction) {
                 DatabaseOptions o;
                 o.dim = dim;
                 o.metric = parse_metric(metric);
                 o.sync_every_write = sync_every_write;
                 o.seal_threshold = seal_threshold;
                 o.compress_segments = compress;
                 o.hnsw.M = M;
                 o.hnsw.ef_construction = ef_construction;
                 py::gil_scoped_release release;  // opening can replay a long WAL
                 return Database::open(path, o);
             }),
             py::arg("path"), py::arg("dim") = 0, py::arg("metric") = "l2",
             py::arg("sync_every_write") = true, py::arg("seal_threshold") = 100'000,
             py::arg("compress") = true, py::arg("M") = 16, py::arg("ef_construction") = 200,
             "Opens the database at `path`, creating it if needed (then `dim` is required).")

        .def("add",
             [](Database& db, VectorId id, const FloatArray& vector, const py::object& metadata) {
                 const auto vec = as_vector(vector, db.dim());
                 const Metadata meta = to_metadata(metadata);
                 py::gil_scoped_release release;
                 db.add(id, vec, meta);
             },
             py::arg("id"), py::arg("vector"), py::arg("metadata") = py::none())

        .def("add_batch",
             [](Database& db, const std::vector<VectorId>& ids, const FloatArray& vectors,
                const py::object& metadata) {
                 const std::size_t dim = db.dim();
                 if (vectors.ndim() != 2 || static_cast<std::size_t>(vectors.shape(0)) != ids.size() ||
                     static_cast<std::size_t>(vectors.shape(1)) != dim) {
                     throw py::value_error("vectors must have shape (len(ids), " + std::to_string(dim) + ")");
                 }
                 std::vector<Metadata> metas;
                 if (!metadata.is_none()) {
                     for (const auto& x : metadata.cast<py::list>()) metas.push_back(to_metadata(x));
                 }
                 py::gil_scoped_release release;
                 db.add_batch(ids, std::span<const float>(vectors.data(), ids.size() * dim), metas);
             },
             py::arg("ids"), py::arg("vectors"), py::arg("metadata") = py::none(),
             "Adds many vectors (a 2-D float array) with one disk sync.")

        .def("search",
             [](const Database& db, const FloatArray& query, std::size_t k, const py::object& ef,
                const py::object& target_recall, const py::object& filter) {
                 const auto q = as_vector(query, db.dim());
                 std::unique_ptr<Filter> f;
                 if (!filter.is_none()) f = std::make_unique<Filter>(to_filter(filter));
                 if (!ef.is_none() && !target_recall.is_none()) {
                     throw py::value_error("give ef or target_recall, not both");
                 }
                 const double target = target_recall.is_none() ? 0.95 : target_recall.cast<double>();
                 const std::size_t fixed_ef = ef.is_none() ? 0 : ef.cast<std::size_t>();
                 std::vector<SearchResult> results;
                 {
                     py::gil_scoped_release release;
                     results = fixed_ef > 0 ? db.search(q, k, fixed_ef, f.get())
                                            : db.search_target(q, k, target, f.get());
                 }
                 return to_results(results);
             },
             py::arg("query"), py::arg("k") = 10, py::arg("ef") = py::none(),
             py::arg("target_recall") = py::none(), py::arg("filter") = py::none(),
             "Returns [(id, distance), ...], closest first. Smaller distance = more similar.\n"
             "By default AuraDB tunes itself to find >= 95% of the true neighbours\n"
             "(target_recall=0.95). Pass target_recall to choose, or ef to set the effort by hand.")
        .def("tuning_report",
             [](const Database& db, double target_recall) {
                 std::vector<Database::SegmentTuning> report;
                 {
                     py::gil_scoped_release release;
                     report = db.tuning_report(target_recall);
                 }
                 py::list out;
                 for (const auto& s : report) {
                     py::dict d;
                     d["segment"] = s.segment == UINT64_MAX ? py::object(py::str("active")) : py::cast(s.segment);
                     d["size"] = s.size;
                     d["ef"] = s.ef;
                     d["measured_recall"] = s.recall;
                     d["learned_from_queries"] = s.from_real_queries;
                     out.append(d);
                 }
                 return out;
             },
             py::arg("target_recall") = 0.95,
             "How each segment is searched for this target: ef chosen and recall measured.")

        .def("remove", [](Database& db, VectorId id) { return db.remove(id); }, py::arg("id"))
        .def("get_metadata",
             [](const Database& db, VectorId id) -> py::object {
                 const auto m = db.get_metadata(id);
                 return m ? py::object(from_metadata(*m)) : py::object(py::none());
             },
             py::arg("id"))
        .def("sync", &Database::sync, py::call_guard<py::gil_scoped_release>())
        .def("checkpoint", &Database::checkpoint, py::call_guard<py::gil_scoped_release>())
        .def("compact", &Database::compact, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("segment_count", &Database::segment_count)
        .def_property_readonly("path", &Database::dir)
        .def("__len__", &Database::size)
        .def("__repr__", [](const Database& db) {
            return "<auradb.Database '" + db.dir() + "' with " + std::to_string(db.size()) + " vectors>";
        });
}
