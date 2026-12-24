"""AuraDB quickstart: python examples/quickstart.py"""
import numpy as np

import auradb

rng = np.random.default_rng(0)
db = auradb.Database("./quickstart_db", dim=64, metric="cosine")

# 10,000 products with metadata, added with one disk sync.
vectors = rng.normal(size=(10_000, 64)).astype(np.float32)
metadata = [{"category": ["shoes", "shirts", "hats"][i % 3], "price": float(i % 200)}
            for i in range(10_000)]
db.add_batch(list(range(10_000)), vectors, metadata)
print(db)

query = vectors[123]
print("nearest:", db.search(query, k=3))
print("cheap shoes:", db.search(query, k=3, filter={"category": "shoes", "price": {"$lt": 50}}))
print("metadata of 123:", db.get_metadata(123))
