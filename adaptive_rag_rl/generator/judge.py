"""Optional OpenAI-compatible API judge (--api-judge) for semantic answer equivalence.

Disabled by default so the entire project runs 100% offline with open models.
When enabled via CLI `--api-judge` or YAML `generator.use_api_judge: true`, reads
`OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`, e.g. Groq / Ollama / OpenRouter / OpenAI)
and caches judge verdicts to DiskCache.
"""

from __future__ import annotations

import os

import httpx

from adaptive_rag_rl.utils.cache import DiskCache
from adaptive_rag_rl.utils.metrics import f1_score


class OptionalAPIJudge:
    """Optional LLM-as-a-judge scorer with automatic token-F1 fallback if unconfigured."""

    def __init__(
        self,
        cache: DiskCache,
        enabled: bool = False,
        model: str = "gpt-4o-mini",
        timeout: float = 15.0,
    ) -> None:
        self.cache = cache
        self.enabled = enabled
        self.model = model
        self.timeout = timeout
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.base_url = os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")

    def score(self, question: str, prediction: str, ground_truth: str) -> float:
        """Return 1.0 if semantically equivalent, 0.0 otherwise (falls back to F1 if no key)."""
        if not self.enabled or not self.api_key:
            return f1_score(prediction, ground_truth)[0]

        key = DiskCache.make_key(
            "api_judge",
            model=self.model,
            question=question.strip(),
            prediction=prediction.strip(),
            ground_truth=ground_truth.strip(),
        )
        cached = self.cache.get(key)
        if cached is not None:
            return float(cached["score"])

        prompt = (
            f"Question: {question}\n"
            f"Gold Answer: {ground_truth}\n"
            f"Predicted Answer: {prediction}\n\n"
            "Does the Predicted Answer accurately match the Gold Answer for the Question? "
            "Reply with ONLY '1' if correct or '0' if incorrect."
        )
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            content = (
                resp.json()["choices"][0]["message"]["content"].strip()
            )
            verdict = 1.0 if content.startswith("1") else 0.0
        except Exception:
            verdict = f1_score(prediction, ground_truth)[0]

        self.cache.set(key, {"score": verdict}, namespace="api_judge")
        return verdict
