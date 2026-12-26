"""Unified RetrieverHub combining BM25, Dense FAISS, RRF hybrid fusion, Reranker, and DiskCache."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from adaptive_rag_rl.data.hotpotqa import ParagraphChunk
from adaptive_rag_rl.retriever.bm25 import BM25Retriever
from adaptive_rag_rl.retriever.dense import DenseRetriever
from adaptive_rag_rl.retriever.reranker import CrossEncoderReranker
from adaptive_rag_rl.utils.cache import DiskCache


class RetrieverHub:
    """Centralized retrieval and reranking interface with persistent SQLite caching."""

    def __init__(
        self,
        corpus: list[ParagraphChunk],
        cache: DiskCache,
        mode: str = "hybrid",
        dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        index_dir: str | Path | None = None,
        batch_size: int = 64,
        device: str | None = None,
    ) -> None:
        if mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(f"Unsupported retriever mode: {mode}")
        self.mode = mode
        self.corpus = corpus
        self.chunk_by_id = {c.chunk_id: c for c in corpus}
        self.cache = cache

        # Dense encoder is always loaded because RagEnv uses MiniLM for question state embeddings
        self.dense = DenseRetriever(
            corpus=corpus,
            model_name=dense_model,
            index_dir=index_dir,
            batch_size=batch_size,
            device=device,
        )
        self.bm25 = (
            BM25Retriever(corpus=corpus, index_dir=index_dir)
            if mode in {"bm25", "hybrid"}
            else None
        )
        self.reranker = CrossEncoderReranker(
            model_name=reranker_model,
            device=device,
            batch_size=min(batch_size, 32),
        )

    @property
    def embedding_dim(self) -> int:
        return self.dense.embedding_dim

    def embed_question(self, question: str) -> np.ndarray:
        """Return 384-dim L2-normalized MiniLM embedding for RL state representation."""
        return self.dense.encode_query(question)

    def retrieve_ranked_pool(
        self, query: str, pool_size: int = 30
    ) -> list[tuple[str, float]]:
        """Retrieve a ranked candidate pool (chunk_id, score) for query, cached to disk."""
        norm_q = " ".join(query.strip().split())
        key = DiskCache.make_key(
            "retrieve",
            mode=self.mode,
            dense_model=self.dense.model_name,
            corpus_len=len(self.corpus),
            query=norm_q,
            pool_size=pool_size,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return [(cid, float(score)) for cid, score in cached]

        if self.mode == "dense":
            ranked = self.dense.search(norm_q, top_k=pool_size)
        elif self.mode == "bm25":
            assert self.bm25 is not None
            ranked = self.bm25.search(norm_q, top_k=pool_size)
        else:
            # Reciprocal Rank Fusion + calibrated mean similarity score
            assert self.bm25 is not None
            cand_k = min(max(pool_size * 2, 30), len(self.corpus))
            dense_res = self.dense.search(norm_q, top_k=cand_k)
            bm25_res = self.bm25.search(norm_q, top_k=cand_k)

            dense_scores = dict(dense_res)
            bm25_scores = dict(bm25_res)
            rrf: dict[str, float] = {}
            for rank, (cid, _) in enumerate(dense_res):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60.0 + rank + 1.0)
            for rank, (cid, _) in enumerate(bm25_res):
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60.0 + rank + 1.0)

            ordered_cids = sorted(rrf.keys(), key=lambda c: rrf[c], reverse=True)[
                :pool_size
            ]
            # Expose calibrated relevance score in [0, 1] combining dense cosine & BM25
            ranked = []
            for cid in ordered_cids:
                d_s = max(dense_scores.get(cid, 0.0), 0.0)
                b_s = max(bm25_scores.get(cid, 0.0), 0.0)
                fused_score = 0.65 * d_s + 0.35 * b_s
                ranked.append((cid, float(fused_score)))

        self.cache.set(key, ranked, namespace="retrieve")
        return ranked

    def retrieve_incremental(
        self,
        query: str,
        k: int,
        exclude_chunk_ids: set[str] | None = None,
        max_pool: int = 50,
    ) -> list[tuple[ParagraphChunk, float]]:
        """Fetch up to k NEW chunks not in exclude_chunk_ids, ordered by relevance."""
        exclude = exclude_chunk_ids or set()
        pool = self.retrieve_ranked_pool(query, pool_size=max(max_pool, k + len(exclude)))
        selected: list[tuple[ParagraphChunk, float]] = []
        for cid, score in pool:
            if cid in exclude:
                continue
            selected.append((self.chunk_by_id[cid], score))
            if len(selected) >= k:
                break
        return selected

    def rerank_chunks(
        self, query: str, chunk_ids: list[str]
    ) -> list[tuple[ParagraphChunk, float]]:
        """Cross-encode rerank a set of chunk IDs for query, cached by (query, sorted chunk_ids)."""
        if not chunk_ids:
            return []
        norm_q = " ".join(query.strip().split())
        unique_sorted_ids = sorted(set(chunk_ids))
        key = DiskCache.make_key(
            "rerank",
            model=self.reranker.model_name,
            query=norm_q,
            chunk_ids=unique_sorted_ids,
        )
        cached = self.cache.get(key)
        if cached is None:
            chunks = [self.chunk_by_id[cid] for cid in unique_sorted_ids]
            scored = self.reranker.rerank(norm_q, chunks)
            self.cache.set(key, scored, namespace="rerank")
        else:
            scored = [(cid, float(score)) for cid, score in cached]

        return [(self.chunk_by_id[cid], float(score)) for cid, score in scored]


def compute_score_stats(scores: list[float]) -> tuple[float, float, float]:
    """Compute (max_score, mean_score, top1_top2_gap) for RL observation vector."""
    if not scores:
        return 0.0, 0.0, 0.0
    ordered = sorted((float(s) for s in scores), reverse=True)
    max_s = ordered[0]
    mean_s = float(sum(ordered) / len(ordered))
    gap = float(ordered[0] - ordered[1]) if len(ordered) >= 2 else float(ordered[0])
    return max_s, mean_s, gap
