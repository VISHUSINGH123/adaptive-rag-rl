"""BM25 sparse lexical retriever over paragraph chunks."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from adaptive_rag_rl.data.hotpotqa import ParagraphChunk

_TOKEN_RE = re.compile(r"\b\w+\b")


def tokenize_bm25(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """BM25Okapi retriever with optional disk serialization."""

    def __init__(
        self,
        corpus: list[ParagraphChunk],
        index_dir: str | Path | None = None,
    ) -> None:
        self.corpus = corpus
        self.chunk_ids = [c.chunk_id for c in corpus]
        self.index_path = Path(index_dir) / "bm25.pkl" if index_dir else None

        if self.index_path and self.index_path.exists():
            with open(self.index_path, "rb") as f:
                saved = pickle.load(f)
            if saved.get("chunk_ids") == self.chunk_ids:
                self.bm25: BM25Okapi = saved["bm25"]
                return

        tokenized = [tokenize_bm25(c.formatted) for c in corpus]
        self.bm25 = BM25Okapi(tokenized)

        if self.index_path:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.index_path, "wb") as f:
                pickle.dump({"chunk_ids": self.chunk_ids, "bm25": self.bm25}, f)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return top_k (chunk_id, normalized_score) pairs sorted descending."""
        if not self.corpus:
            return []
        q_tokens = tokenize_bm25(query)
        raw_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        k = min(top_k, len(self.corpus))
        if k <= 0:
            return []

        top_idx = np.argpartition(-raw_scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-raw_scores[top_idx])]

        # Map non-negative BM25 scores into [0, 1) via s / (s + 10.0) for stable RL state stats
        results: list[tuple[str, float]] = []
        for idx in top_idx:
            raw = max(float(raw_scores[int(idx)]), 0.0)
            norm_score = raw / (raw + 10.0)
            results.append((self.chunk_ids[int(idx)], float(norm_score)))
        return results
