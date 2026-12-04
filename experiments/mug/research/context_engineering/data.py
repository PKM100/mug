"""Data loading + retrieval index for the C1 study.

Corpus: MedRAG Textbooks (18 books, ~126k snippets), cached under data/textbooks/.
Questions: MIRAGE benchmark (medqa, medmcqa, pubmedqa, bioasq, mmlu).

We build a dense index with a small sentence-transformer (all-MiniLM-L6-v2)
and cache embeddings to disk so retrieval is fast and reproducible.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

DATA_DIR = Path(__file__).parent / "data"
CORPUS_DIR = DATA_DIR / "textbooks"
BENCHMARK_FILE = DATA_DIR / "mirage_benchmark.json"
INDEX_DIR = DATA_DIR / "index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_MODEL = None


def get_embedder():
    """Lazy-load the sentence-transformer (CPU-friendly, 384-dim)."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(EMBED_MODEL)
    return _MODEL


def embed(texts: list[str], batch_size: int = 256) -> np.ndarray:
    """Return L2-normalized embeddings (float32)."""
    model = get_embedder()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vecs.astype(np.float32)


def load_corpus() -> list[dict]:
    """Load all textbook snippets: [{id, title, content}, ...]."""
    snippets: list[dict] = []
    for f in sorted(glob.glob(str(CORPUS_DIR / "*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                snippets.append(
                    {"id": d["id"], "title": d["title"], "content": d.get("content", d.get("contents", ""))}
                )
    return snippets


def load_questions(dataset: str) -> list[dict]:
    """Load one MIRAGE sub-dataset as a list of {qid, question, options, answer}."""
    data = json.loads(BENCHMARK_FILE.read_text())
    if dataset not in data:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {list(data)}")
    out = []
    for qid, q in data[dataset].items():
        out.append(
            {
                "qid": f"{dataset}:{qid}",
                "question": q["question"],
                "options": q.get("options", {}),
                "answer": q["answer"],
            }
        )
    return out


class CorpusIndex:
    """In-memory dense retrieval over the textbook corpus (cached to disk)."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.titles: list[str] = []
        self.contents: list[str] = []
        self.emb: Optional[np.ndarray] = None

    def build(self, force: bool = False) -> "CorpusIndex":
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        emb_path = INDEX_DIR / "emb.npy"
        meta_path = INDEX_DIR / "meta.jsonl"
        if emb_path.exists() and meta_path.exists() and not force:
            self.emb = np.load(emb_path)
            with open(meta_path) as fh:
                for line in fh:
                    d = json.loads(line)
                    self.ids.append(d["id"])
                    self.titles.append(d["title"])
                    self.contents.append(d["content"])
            return self

        snippets = load_corpus()
        self.ids = [s["id"] for s in snippets]
        self.titles = [s["title"] for s in snippets]
        self.contents = [s["content"] for s in snippets]
        self.emb = embed(self.contents)
        np.save(emb_path, self.emb)
        with open(meta_path, "w") as fh:
            for s in snippets:
                fh.write(json.dumps(s) + "\n")
        return self

    def search(self, query: str, k: int = 20) -> list[dict]:
        """Top-k snippets by cosine similarity. Returns [{id,title,content,score,rank}]."""
        assert self.emb is not None, "call build() first"
        qv = embed([query])[0]
        sims = self.emb @ qv
        idx = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [
            {
                "id": self.ids[i],
                "title": self.titles[i],
                "content": self.contents[i],
                "score": float(sims[i]),
                "rank": r,
            }
            for r, i in enumerate(idx)
        ]

    def random_snippets(self, n: int, seed: int = 0) -> list[dict]:
        """Sample n random snippets (used as hard distractors)."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(self.ids), size=n, replace=False)
        return [
            {"id": self.ids[i], "title": self.titles[i], "content": self.contents[i], "score": 0.0, "rank": -1}
            for i in idx
        ]
