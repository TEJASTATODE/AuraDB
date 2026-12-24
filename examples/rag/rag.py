"""AuraDB RAG demo (Step 8B): semantic search over your own documents.

    python examples/rag/rag.py ingest docs/ README.md      # chunk, embed, store
    python examples/rag/rag.py ask "how does AuraDB survive a crash?"
    python examples/rag/rag.py ask "what is SQ8?" --source ARCHITECTURE.md
    python examples/rag/rag.py serve                        # web page on http://localhost:8000

This is the RETRIEVAL half of RAG: it finds the passages an LLM would need
to answer a question. Send the printed passages to any LLM as context to
get a written answer (see build_prompt()).

Embedders:
    fastembed (default)  BAAI/bge-small-en-v1.5, 384 dims, runs on CPU (pip install fastembed)
    hash                 no download, offline: word hashing. Only a toy, but it lets
                         the demo and its tests run anywhere (e.g. in CI).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import auradb

DEFAULT_DB = "./rag_db"
TEXT_SUFFIXES = {".md", ".txt", ".rst"}


# ----------------------------------------------------------------- embedders

class FastEmbedder:
    """A real sentence-embedding model (ONNX, CPU). Downloads ~130 MB once."""

    name = "fastembed"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # imported here: only needed for this embedder

        self.model = TextEmbedding(model)
        self.dim = len(next(iter(self.model.embed(["dimension probe"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(list(self.model.embed(texts)), dtype=np.float32)


class HashEmbedder:
    """Offline stand-in: hashes words and word pairs into a fixed-size vector.
    Finds passages that share words with the question; it does not understand
    meaning the way a real model does."""

    name = "hash"
    dim = 384

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = re.findall(r"[a-z0-9]+", text.lower())
            for token in words + [a + " " + b for a, b in zip(words, words[1:])]:
                h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) else -1.0
            norm = float(np.linalg.norm(out[row]))
            if norm > 0:
                out[row] /= norm
        return out


def make_embedder(name: str):
    if name == "fastembed":
        try:
            return FastEmbedder()
        except ImportError:
            sys.exit("fastembed is not installed: pip install fastembed   (or use --embedder hash)")
    if name == "hash":
        return HashEmbedder()
    sys.exit(f"unknown embedder '{name}' (use fastembed or hash)")


# ----------------------------------------------------------------- documents

def chunk_text(text: str, max_words: int = 120, overlap: int = 30) -> list[str]:
    """Split into passages of about max_words words, keeping paragraphs whole
    when they fit; consecutive passages overlap so no sentence is cut off from
    its context."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    for paragraph in paragraphs:
        words = paragraph.split()
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap:]
        current.extend(words)
        while len(current) > max_words:  # a single very long paragraph
            chunks.append(" ".join(current[:max_words]))
            current = current[max_words - overlap:]
    if current:
        chunks.append(" ".join(current))
    return chunks


def find_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in TEXT_SUFFIXES and f.is_file())
        elif p.is_file():
            files.append(p)
        else:
            print(f"skipping {p}: not found", file=sys.stderr)
    return files


# ----------------------------------------------------------------- the store

class RagStore:
    """Passages in an AuraDB collection: vector = embedding of the passage;
    metadata = {source, chunk, text}. A small config file remembers which
    embedder built the collection, so questions are embedded the same way."""

    def __init__(self, path: str = DEFAULT_DB, embedder: str | None = None):
        self.path = Path(path)
        config_file = self.path / "rag.json"
        if config_file.exists():
            config = json.loads(config_file.read_text())
            if embedder and embedder != config["embedder"]:
                sys.exit(f"{path} was built with --embedder {config['embedder']}; "
                         f"use that, or a new --db")
            embedder = config["embedder"]
        self.embedder = make_embedder(embedder or "fastembed")
        self.db = auradb.Database(str(self.path / "vectors"), dim=self.embedder.dim, metric="cosine",
                                  sync_every_write=False)
        self.config_file = config_file
        self.config = json.loads(config_file.read_text()) if config_file.exists() else \
            {"embedder": self.embedder.name, "sources": [], "next_id": 0}
        self._save_config()

    def _save_config(self) -> None:
        self.config_file.write_text(json.dumps(self.config, indent=2))

    def ingest(self, paths: list[str], batch: int = 64) -> int:
        next_id = self.config["next_id"]  # ids are never reused
        texts, metas = [], []
        files = find_files(paths)
        for f in files:
            for i, chunk in enumerate(chunk_text(f.read_text(errors="replace"))):
                texts.append(chunk)
                metas.append({"source": f.name, "chunk": i, "text": chunk})
        for start in range(0, len(texts), batch):
            vectors = self.embedder.embed(texts[start:start + batch])
            ids = list(range(next_id + start, next_id + start + len(vectors)))
            self.db.add_batch(ids, vectors, metas[start:start + batch])
        self.db.checkpoint()  # durable, and sealed (compressed) for fast search
        self.config["next_id"] = next_id + len(texts)
        self.config["sources"] = sorted(set(self.config["sources"]) | {f.name for f in files})
        self._save_config()
        return len(texts)

    def ask(self, question: str, k: int = 5, source: str | None = None) -> list[dict]:
        query = self.embedder.embed([question])[0]
        flt = {"source": source} if source else None
        hits = self.db.search(query, k=k, filter=flt)  # self-tuned to 95% recall
        results = []
        for vid, distance in hits:
            meta = self.db.get_metadata(vid) or {}
            results.append({"id": vid, "score": round(1.0 - distance, 4), **meta})
        return results

    def sources(self) -> list[str]:
        return list(self.config["sources"])


def build_prompt(question: str, passages: list[dict]) -> str:
    """The prompt you would send to an LLM to turn passages into an answer."""
    context = "\n\n".join(f"[{i + 1}] ({p['source']}) {p['text']}" for i, p in enumerate(passages))
    return (f"Answer the question using only these passages. Cite them like [1].\n\n"
            f"{context}\n\nQuestion: {question}\nAnswer:")


# ----------------------------------------------------------------- web page

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>AuraDB RAG demo</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,sans-serif;max-width:780px;margin:40px auto;padding:0 16px;color:#222;line-height:1.55}
 h1{font-size:22px;font-weight:600} form{display:flex;gap:8px;margin:16px 0}
 input,select,button{font-size:15px;padding:8px 10px;border:1px solid #ccc;border-radius:8px}
 input{flex:1} button{background:#222;color:#fff;cursor:pointer}
 .hit{border:1px solid #e4e4e4;border-radius:10px;padding:12px 14px;margin:10px 0}
 .meta{font-size:13px;color:#666;margin-bottom:6px} .muted{color:#777;font-size:14px}
</style></head><body>
<h1>AuraDB RAG demo</h1>
<p class="muted">Semantic search over your documents. Embedder: <b>__EMBEDDER__</b> &middot;
__COUNT__ passages &middot; self-tuned to 95% recall.</p>
<form id="f"><input id="q" placeholder="Ask a question..." autofocus>
<select id="s"><option value="">all documents</option>__OPTIONS__</select><button>Search</button></form>
<div id="out"></div>
<script>
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
document.getElementById('f').onsubmit = async e => {
  e.preventDefault();
  const q = document.getElementById('q').value.trim(); if (!q) return;
  const s = document.getElementById('s').value;
  const out = document.getElementById('out'); out.textContent = 'Searching...';
  const r = await fetch('/api/ask?' + new URLSearchParams({q, source: s}));
  const data = await r.json();
  out.innerHTML = data.results.length ? data.results.map(h =>
    `<div class="hit"><div class="meta">${esc(h.source)} &middot; passage ${h.chunk} &middot; score ${h.score}</div>${esc(h.text)}</div>`
  ).join('') : '<p class="muted">No passages found.</p>';
};
</script></body></html>"""


def serve(store: RagStore, port: int) -> None:
    from urllib.parse import parse_qs, urlparse

    options = "".join(f'<option value="{html.escape(s)}">{html.escape(s)}</option>' for s in store.sources())
    page = (PAGE.replace("__EMBEDDER__", store.embedder.name)
                .replace("__COUNT__", str(len(store.db))).replace("__OPTIONS__", options)).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                body, kind, status = page, "text/html; charset=utf-8", 200
            elif url.path == "/api/ask":
                q = parse_qs(url.query)
                question = q.get("q", [""])[0]
                source = q.get("source", [""])[0] or None
                results = store.ask(question, k=5, source=source) if question else []
                body, kind, status = json.dumps({"results": results}).encode(), "application/json", 200
            else:
                body, kind, status = b"not found", "text/plain", 404
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep the terminal quiet
            pass

    print(f"AuraDB RAG demo on http://localhost:{port}  (Ctrl+C to stop)")
    try:
        ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass


# ----------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AuraDB RAG demo")
    parser.add_argument("--db", default=DEFAULT_DB, help="where the collection lives")
    parser.add_argument("--embedder", choices=["fastembed", "hash"], default=None,
                        help="default: fastembed (or whatever built --db)")
    sub = parser.add_subparsers(dest="command", required=True)
    p_ingest = sub.add_parser("ingest", help="add .md/.txt/.rst files or folders")
    p_ingest.add_argument("paths", nargs="+")
    p_ask = sub.add_parser("ask", help="find passages that answer a question")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=5)
    p_ask.add_argument("--source", help="only search this file (e.g. README.md)")
    p_ask.add_argument("--prompt", action="store_true", help="print an LLM prompt with the passages")
    p_serve = sub.add_parser("serve", help="web page for asking questions")
    p_serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    store = RagStore(args.db, args.embedder)
    if args.command == "ingest":
        n = store.ingest(args.paths)
        print(f"ingested {n} passages into {args.db} ({len(store.db)} total, embedder: {store.embedder.name})")
    elif args.command == "ask":
        hits = store.ask(args.question, k=args.k, source=args.source)
        if args.prompt:
            print(build_prompt(args.question, hits))
            return
        for i, h in enumerate(hits, 1):
            text = h["text"] if len(h["text"]) < 400 else h["text"][:400] + "..."
            print(f"\n[{i}] {h['source']} (passage {h['chunk']}, score {h['score']})\n    {text}")
        if not hits:
            print("no passages found")
    else:
        serve(store, args.port)


if __name__ == "__main__":
    main()
