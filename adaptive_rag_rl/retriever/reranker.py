"""Cross-Encoder reranker for fine-grained relevance scoring of held chunks."""

from __future__ import annotations

import math

import numpy as np
from sentence_transformers import CrossEncoder

from adaptive_rag_rl.data.hotpotqa import ParagraphChunk


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Cross-encoder wrapper returning sigmoid-normalized relevance scores in (0, 1)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self, query: str, chunks: list[ParagraphChunk]
    ) -> list[tuple[str, float]]:
        """Score (query, chunk.formatted) pairs and return (chunk_id, prob_score) descending."""
        if not chunks:
            return []
        pairs = [(query, c.formatted) for c in chunks]
        raw_logits = np.asarray(
            self.model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        ).reshape(-1)

        scored = [
            (c.chunk_id, float(_sigmoid(float(logit))))
            for c, logit in zip(chunks, raw_logits)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored
