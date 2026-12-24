"""The RAG demo (Step 8B), with the offline 'hash' embedder so it runs anywhere."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("rag", ROOT / "examples" / "rag" / "rag.py")
rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rag)


def test_chunking_keeps_overlap_and_size():
    text = "\n\n".join(f"paragraph {i} " + "word " * 50 for i in range(10))
    chunks = rag.chunk_text(text, max_words=120, overlap=30)
    assert len(chunks) > 3
    assert all(len(c.split()) <= 120 for c in chunks)
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]  # overlap


def test_ingest_ask_filter_and_reopen(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "durability.md").write_text(
        "The write-ahead log is fsynced before every acknowledged write.\n\n"
        "After a crash, the log is replayed and a torn tail record is truncated.")
    (docs / "speed.md").write_text(
        "AVX2 kernels and a cache friendly graph make search fast.\n\n"
        "SQ8 compression stores each float as one byte.")
    db_path = str(tmp_path / "rag_db")
    store = rag.RagStore(db_path, "hash")
    assert store.ingest([str(docs)]) == 2  # short paragraphs merge into one passage per file
    top = store.ask("what happens to the write-ahead log after a crash?", k=2)
    assert top[0]["source"] == "durability.md"
    assert {"text", "score", "chunk"} <= set(top[0])
    only_speed = store.ask("write-ahead log crash", k=5, source="speed.md")
    assert only_speed and all(h["source"] == "speed.md" for h in only_speed)
    prompt = rag.build_prompt("q?", top)
    assert "[1]" in prompt and "Question: q?" in prompt
    del store
    again = rag.RagStore(db_path)  # remembers the embedder and sources
    assert again.embedder.name == "hash"
    assert again.sources() == ["durability.md", "speed.md"]
    assert again.ingest([str(docs / "speed.md")]) == 1  # new ids, nothing overwritten
    assert len(again.db) == 3


def test_wrong_embedder_for_existing_db_is_refused(tmp_path):
    db_path = str(tmp_path / "rag_db")
    rag.RagStore(db_path, "hash")
    with pytest.raises(SystemExit):
        rag.RagStore(db_path, "fastembed")
