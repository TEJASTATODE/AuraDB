"""Python API tests (Step 7B). Run: pytest tests/python -q"""
import threading

import numpy as np
import pytest

import auradb


def vectors(n, dim, seed=0):
    return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)


def test_add_search_and_reopen(tmp_path):
    path = str(tmp_path / "db")
    data = vectors(500, 16)
    db = auradb.Database(path, dim=16, sync_every_write=False, seal_threshold=200)
    db.add_batch(list(range(500)), data)
    assert len(db) == 500
    assert db.segment_count == 2
    hits = db.search(data[42], k=3)
    assert hits[0][0] == 42 and hits[0][1] == pytest.approx(0.0, abs=1e-3)
    db.sync()
    del db
    db = auradb.Database(path)  # dim comes from the files
    assert len(db) == 500
    assert db.search(data[499], k=1)[0][0] == 499


def test_lists_work_as_vectors(tmp_path):
    db = auradb.Database(str(tmp_path / "db"), dim=3, metric="cosine")
    db.add(7, [1.0, 0.0, 0.0])
    db.add(8, [0.0, 1.0, 0.0])
    assert db.search([2.0, 0.1, 0.0], k=1)[0][0] == 7


def test_metadata_and_filters(tmp_path):
    db = auradb.Database(str(tmp_path / "db"), dim=8, sync_every_write=False)
    data = vectors(300, 8, seed=1)
    meta = [{"cat": i % 3, "price": float(i), "name": f"item{i}", "sale": i % 2 == 0}
            for i in range(300)]
    db.add_batch(list(range(300)), data, meta)
    assert db.get_metadata(5) == {"cat": 2, "price": 5.0, "name": "item5", "sale": False}
    assert db.get_metadata(9999) is None

    def ids(flt):
        return [i for i, _ in db.search(data[0], k=300, ef=400, filter=flt)]

    assert all(i % 3 == 1 for i in ids({"cat": 1}))
    assert sorted(ids({"price": {"$gte": 10, "$lt": 13}})) == [10, 11, 12]
    assert sorted(ids({"name": {"$in": ["item3", "item4"]}})) == [3, 4]
    assert sorted(ids({"$or": [{"price": 1.0}, {"price": 2.0}]})) == [1, 2]
    assert all(i % 2 == 0 and i % 3 == 0 for i in ids({"cat": 0, "sale": True}))
    assert 0 not in ids({"$not": {"cat": 0}})
    assert ids({"missing": {"$exists": True}}) == []
    with pytest.raises(ValueError):
        db.search(data[0], filter={"price": {"$near": 1}})
    with pytest.raises(TypeError):
        db.add(1000, data[0], {"bad": [1, 2]})


def test_remove_checkpoint_compact(tmp_path):
    db = auradb.Database(str(tmp_path / "db"), dim=8, sync_every_write=False, seal_threshold=100)
    data = vectors(400, 8, seed=2)
    db.add_batch(list(range(400)), data)
    assert db.remove(10) and not db.remove(10)
    assert 10 not in [i for i, _ in db.search(data[10], k=5)]
    db.checkpoint()
    assert db.compact()
    assert db.segment_count == 1 and len(db) == 399


def test_errors_are_python_exceptions(tmp_path):
    with pytest.raises(ValueError):
        auradb.Database(str(tmp_path / "x"))  # new database without dim
    db = auradb.Database(str(tmp_path / "db"), dim=4)
    with pytest.raises(ValueError):
        db.add(1, [1.0, 2.0])  # wrong dimension
    db.add(1, [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        db.add(1, [1.0, 2.0, 3.0, 4.0])  # duplicate id
    with pytest.raises(ValueError):
        auradb.Database(str(tmp_path / "y"), dim=4, metric="hamming")


def test_searches_run_in_parallel_threads(tmp_path):
    db = auradb.Database(str(tmp_path / "db"), dim=16, sync_every_write=False)
    data = vectors(2000, 16, seed=3)
    db.add_batch(list(range(2000)), data)
    errors = []

    def worker(offset):
        for i in range(offset, 2000, 50):
            if db.search(data[i], k=1)[0][0] != i:
                errors.append(i)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(errors) <= 2  # HNSW is approximate


def test_self_tuning_search(tmp_path):
    db = auradb.Database(str(tmp_path / "db"), dim=16, sync_every_write=False, seal_threshold=500)
    data = vectors(1500, 16, seed=4)
    db.add_batch(list(range(1500)), data)
    assert db.search(data[7], k=1)[0][0] == 7                       # default: tuned to 0.95
    assert db.search(data[7], k=1, target_recall=0.99)[0][0] == 7
    assert db.search(data[7], k=1, ef=32)[0][0] == 7                # by hand
    with pytest.raises(ValueError):
        db.search(data[7], ef=32, target_recall=0.9)
    report = db.tuning_report(0.95)
    assert report[0]["segment"] == "active" and len(report) == 4
    assert all(0.0 <= s["measured_recall"] <= 1.0 for s in report)
