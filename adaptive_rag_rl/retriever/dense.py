"""Dense bi-encoder retriever using sentence-transformers/all-MiniLM-L6-v2 and FAISS."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from adaptive_rag_rl.data.hotpotqa import ParagraphChunk


class DenseRetriever:
    """FAISS inner-product retriever over L2-normalized MiniLM embeddings."""

    def __init__(
        self,
        corpus: list[ParagraphChunk],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_dir: str | Path | None = None,
        batch_size: int = 64,
        device: str | None = None,
    ) -> None:
        self.corpus = corpus
        self.chunk_ids = [c.chunk_id for c in corpus]
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name, device=device)
        dim_fn = getattr(
            self.encoder,
            "get_embedding_dimension",
            self.encoder.get_sentence_embedding_dimension,
        )
        self.embedding_dim = int(dim_fn())

        self._query_emb_cache: dict[str, np.ndarray] = {}

        idx_dir = Path(index_dir) if index_dir else None
        faiss_path = idx_dir / "dense.faiss" if idx_dir else None
        meta_path = idx_dir / "dense_meta.json" if idx_dir else None

        if faiss_path and meta_path and faiss_path.exists() and meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if (
                meta.get("model_name") == model_name
                and meta.get("chunk_ids") == self.chunk_ids
            ):
                self.index = faiss.read_index(str(faiss_path))
                return

        texts = [c.formatted for c in corpus]
        embeddings = self.encoder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 200,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        self.index = faiss.IndexFlatIP(self.embedding_dim)
        if len(embeddings) > 0:
            self.index.add(embeddings)

        if idx_dir and faiss_path and meta_path:
            idx_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(faiss_path))
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {"model_name": model_name, "chunk_ids": self.chunk_ids},
                    f,
                )

    def encode_query(self, query: str) -> np.ndarray:
        """Encode and L2-normalize a single query (cached in-memory for RL speed)."""
        key = query.strip()
        cached = self._query_emb_cache.get(key)
        if cached is not None:
            return cached
        vec = self.encoder.encode(
            [key],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].astype(np.float32)
        self._query_emb_cache[key] = vec
        return vec

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Return top_k (chunk_id, cosine_similarity) pairs sorted descending."""
        if not self.corpus:
            return []
        k = min(top_k, len(self.corpus))
        if k <= 0:
            return []
        q_vec = self.encode_query(query)[None, :]
        scores, indices = self.index.search(q_vec, k)
        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.chunk_ids[int(idx)], float(score)))
        return results
