"""Gymnasium environment (RagEnv) for step-by-step adaptive retrieval on multi-hop QA.

State (394 dims for 384-d MiniLM question embeddings):
  - question_embedding: (D,) L2-normalized vector
  - step_fraction: step / max_steps
  - remaining_budget_fraction: (max_steps - step) / max_steps
  - chunks_held_fraction: min(len(held_chunks) / max_chunks, 1.0)
  - retrieval_score_max: max relevance score in latest retrieval/rerank
  - retrieval_score_mean: mean relevance score in latest retrieval/rerank
  - retrieval_score_gap: top1 - top2 score gap
  - generator_confidence_prob: exp(clipped mean token logprob) in [0, 1] (0 if ablated)
  - generator_logprob_norm: clipped mean_logprob / 5.0 in [-1, 0] (0 if ablated)
  - has_retrieved_flag: 1.0 if at least one retrieval step has occurred else 0.0
  - is_reranked_flag: 1.0 if current chunk set has been cross-encoder reranked else 0.0

Discrete Actions (6):
  0: RETRIEVE_3
  1: RETRIEVE_5
  2: RETRIEVE_10
  3: REWRITE_QUERY
  4: RERANK
  5: ANSWER_AND_STOP
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from adaptive_rag_rl.data.hotpotqa import ParagraphChunk, QAExample
from adaptive_rag_rl.generator.judge import OptionalAPIJudge
from adaptive_rag_rl.generator.llm import GenerationResult
from adaptive_rag_rl.retriever.hybrid import compute_score_stats
from adaptive_rag_rl.utils.metrics import exact_match_score, f1_score


class RagAction(IntEnum):
    RETRIEVE_3 = 0
    RETRIEVE_5 = 1
    RETRIEVE_10 = 2
    REWRITE_QUERY = 3
    RERANK = 4
    ANSWER_AND_STOP = 5


ACTION_NAMES: dict[int, str] = {
    int(RagAction.RETRIEVE_3): "RETRIEVE_3",
    int(RagAction.RETRIEVE_5): "RETRIEVE_5",
    int(RagAction.RETRIEVE_10): "RETRIEVE_10",
    int(RagAction.REWRITE_QUERY): "REWRITE_QUERY",
    int(RagAction.RERANK): "RERANK",
    int(RagAction.ANSWER_AND_STOP): "ANSWER_AND_STOP",
}


class RetrieverProtocol(Protocol):
    @property
    def embedding_dim(self) -> int: ...
    def embed_question(self, question: str) -> np.ndarray: ...
    def retrieve_incremental(
        self,
        query: str,
        k: int,
        exclude_chunk_ids: set[str] | None = None,
    ) -> list[tuple[ParagraphChunk, float]]: ...
    def rerank_chunks(
        self, query: str, chunk_ids: list[str]
    ) -> list[tuple[ParagraphChunk, float]]: ...


class GeneratorProtocol(Protocol):
    def generate_answer(
        self, question: str, chunks: list[ParagraphChunk]
    ) -> GenerationResult: ...
    def rewrite_query(
        self,
        question: str,
        chunks: list[ParagraphChunk],
        draft_answer: str | None = None,
    ) -> tuple[str, bool]: ...


class RagEnv(gym.Env[np.ndarray, int]):
    """Multi-hop adaptive RAG environment compatible with Stable-Baselines3 and MaskablePPO."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        examples: list[QAExample],
        retriever: RetrieverProtocol,
        generator: GeneratorProtocol,
        judge: OptionalAPIJudge | None = None,
        max_steps: int = 5,
        max_chunks: int = 20,
        reward_metric: str = "f1",
        lambda_cost: float = 0.015,
        chunk_cost: float = 0.20,
        rewrite_cost: float = 1.50,
        rerank_cost: float = 0.50,
        compute_initial_draft: bool = True,
        ablate_confidence: bool = False,
        ablate_rewrite: bool = False,
        sequential_eval: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not examples:
            raise ValueError("RagEnv requires at least one QAExample.")
        if reward_metric not in {"f1", "em", "judge"}:
            raise ValueError(f"Unsupported reward_metric: {reward_metric}")

        self.examples = examples
        self.retriever = retriever
        self.generator = generator
        self.judge = judge

        self.max_steps = int(max_steps)
        self.max_chunks = int(max_chunks)
        self.reward_metric = reward_metric
        self.lambda_cost = float(lambda_cost)
        self.chunk_cost = float(chunk_cost)
        self.rewrite_cost = float(rewrite_cost)
        self.rerank_cost = float(rerank_cost)
        self.compute_initial_draft = bool(compute_initial_draft)
        self.ablate_confidence = bool(ablate_confidence)
        self.ablate_rewrite = bool(ablate_rewrite)
        self.sequential_eval = bool(sequential_eval)

        self._rng = np.random.default_rng(seed)
        self._seq_cursor = 0

        self.emb_dim = int(self.retriever.embedding_dim)
        self.scalar_dim = 10
        obs_dim = self.emb_dim + self.scalar_dim

        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(RagAction))

        # Per-episode state fields initialized in reset()
        self.current_example: QAExample = self.examples[0]
        self._q_emb: np.ndarray = np.zeros(self.emb_dim, dtype=np.float32)
        self.step_count: int = 0
        self.current_query: str = ""
        self.held_chunks: list[ParagraphChunk] = []
        self.held_scores: list[float] = []
        self.latest_scores: list[float] = []
        self.draft_result: GenerationResult | None = None
        self.has_retrieved: bool = False
        self.is_reranked: bool = False
        self.rewrote_since_last_retrieve: bool = False

        # Accounting metrics for evaluation
        self.episode_cost: float = 0.0
        self.episode_chunks_fetched: int = 0
        self.episode_llm_calls: int = 0       # Logical pipeline LLM invocations (draft/answer + rewrite)
        self.episode_rewrite_calls: int = 0
        self.episode_rerank_calls: int = 0
        self.action_trace: list[int] = []
        self._draft_chunk_signature: tuple[str, ...] | None = None

    def set_example_index(self, idx: int) -> None:
        """Pin the next reset() in sequential_eval mode to a specific example index."""
        self._seq_cursor = idx % len(self.examples)

    def _refresh_draft(self) -> None:
        """Ensure draft answer and log-prob confidence match current held_chunks without duplicate calls."""
        sig = tuple(c.chunk_id for c in self.held_chunks)
        if self.draft_result is not None and self._draft_chunk_signature == sig:
            return
        self.draft_result = self.generator.generate_answer(
            self.current_example.question, self.held_chunks
        )
        self._draft_chunk_signature = sig
        self.episode_llm_calls += 1

    def action_masks(self) -> np.ndarray:
        """Return boolean mask of valid actions for sb3-contrib MaskablePPO."""
        mask = np.ones(len(RagAction), dtype=bool)

        # Cannot retrieve more chunks once held buffer hits max_chunks
        if len(self.held_chunks) >= self.max_chunks:
            mask[int(RagAction.RETRIEVE_3)] = False
            mask[int(RagAction.RETRIEVE_5)] = False
            mask[int(RagAction.RETRIEVE_10)] = False

        # Rewrite masking: disabled in ablation or if already rewritten without retrieving yet
        if self.ablate_rewrite or self.rewrote_since_last_retrieve:
            mask[int(RagAction.REWRITE_QUERY)] = False

        # Rerank requires >= 2 held chunks and cannot be repeated back-to-back on unchanged chunks
        if len(self.held_chunks) <= 1 or self.is_reranked:
            mask[int(RagAction.RERANK)] = False

        # ANSWER_AND_STOP is always valid
        mask[int(RagAction.ANSWER_AND_STOP)] = True
        return mask

    def _build_obs(self) -> np.ndarray:
        step_frac = float(self.step_count) / float(self.max_steps)
        rem_frac = float(max(self.max_steps - self.step_count, 0)) / float(self.max_steps)
        chunks_frac = min(float(len(self.held_chunks)) / float(max(self.max_chunks, 1)), 1.0)

        max_s, mean_s, gap_s = compute_score_stats(self.latest_scores)

        if self.ablate_confidence or self.draft_result is None:
            conf_prob = 0.0
            lp_norm = 0.0
        else:
            conf_prob = float(np.clip(self.draft_result.confidence, 0.0, 1.0))
            lp_norm = float(np.clip(self.draft_result.mean_logprob / 5.0, -1.0, 0.0))

        scalars = np.array(
            [
                step_frac,
                rem_frac,
                chunks_frac,
                max_s,
                mean_s,
                gap_s,
                conf_prob,
                lp_norm,
                1.0 if self.has_retrieved else 0.0,
                1.0 if self.is_reranked else 0.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([self._q_emb, scalars], axis=0).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if options and "example_idx" in options:
            idx = int(options["example_idx"]) % len(self.examples)
        elif self.sequential_eval:
            idx = self._seq_cursor % len(self.examples)
            self._seq_cursor += 1
        else:
            idx = int(self._rng.integers(0, len(self.examples)))

        self.current_example = self.examples[idx]
        self._q_emb = self.retriever.embed_question(self.current_example.question)
        self.step_count = 0
        self.current_query = self.current_example.question
        self.held_chunks = []
        self.held_scores = []
        self.latest_scores = []
        self.draft_result = None
        self._draft_chunk_signature = None
        self.has_retrieved = False
        self.is_reranked = False
        self.rewrote_since_last_retrieve = False

        self.episode_cost = 0.0
        self.episode_chunks_fetched = 0
        self.episode_llm_calls = 0
        self.episode_rewrite_calls = 0
        self.episode_rerank_calls = 0
        self.action_trace = []

        if self.compute_initial_draft:
            self._refresh_draft()

        return self._build_obs(), {"example_id": self.current_example.id}

    def _compute_quality_score(self, prediction: str, ground_truth: str) -> tuple[float, float, float]:
        """Return (primary_reward_quality, em, f1)."""
        em = exact_match_score(prediction, ground_truth)
        f1, _, _ = f1_score(prediction, ground_truth)
        if self.reward_metric == "em":
            quality = em
        elif self.reward_metric == "judge" and self.judge is not None:
            quality = self.judge.score(
                self.current_example.question, prediction, ground_truth
            )
        else:
            quality = f1
        return float(quality), float(em), float(f1)

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = int(action)
        if act < 0 or act >= len(RagAction):
            raise ValueError(f"Invalid action {act}")

        self.step_count += 1
        self.action_trace.append(act)
        step_cost = 0.0

        if act in (
            int(RagAction.RETRIEVE_3),
            int(RagAction.RETRIEVE_5),
            int(RagAction.RETRIEVE_10),
        ):
            k_map = {
                int(RagAction.RETRIEVE_3): 3,
                int(RagAction.RETRIEVE_5): 5,
                int(RagAction.RETRIEVE_10): 10,
            }
            requested_k = k_map[act]
            remaining_capacity = max(self.max_chunks - len(self.held_chunks), 0)
            fetch_k = min(requested_k, remaining_capacity)

            if fetch_k > 0:
                existing_ids = {c.chunk_id for c in self.held_chunks}
                fetched = self.retriever.retrieve_incremental(
                    query=self.current_query,
                    k=fetch_k,
                    exclude_chunk_ids=existing_ids,
                )
                if fetched:
                    for ch, sc in fetched:
                        self.held_chunks.append(ch)
                        self.held_scores.append(sc)
                    self.latest_scores = [sc for _, sc in fetched]
                    num_added = len(fetched)
                    self.episode_chunks_fetched += num_added
                    step_cost += self.chunk_cost * float(num_added)
                    self.has_retrieved = True
                    self.is_reranked = False
                    self.rewrote_since_last_retrieve = False
                    self._refresh_draft()
                else:
                    # Unmasked fallback penalty for no-op fetch
                    step_cost += 0.1
            else:
                step_cost += 0.1

        elif act == int(RagAction.REWRITE_QUERY):
            if not self.ablate_rewrite and not self.rewrote_since_last_retrieve:
                draft_ans = self.draft_result.answer if self.draft_result else None
                new_q, _ = self.generator.rewrite_query(
                    question=self.current_example.question,
                    chunks=self.held_chunks,
                    draft_answer=draft_ans,
                )
                self.current_query = new_q
                self.rewrote_since_last_retrieve = True
                self.episode_llm_calls += 1
                self.episode_rewrite_calls += 1
                step_cost += self.rewrite_cost
            else:
                step_cost += 0.2

        elif act == int(RagAction.RERANK):
            if len(self.held_chunks) > 1 and not self.is_reranked:
                cids = [c.chunk_id for c in self.held_chunks]
                reranked = self.retriever.rerank_chunks(
                    query=self.current_example.question,
                    chunk_ids=cids,
                )
                self.held_chunks = [c for c, _ in reranked]
                self.held_scores = [sc for _, sc in reranked]
                self.latest_scores = list(self.held_scores)
                self.is_reranked = True
                self.episode_rerank_calls += 1
                step_cost += self.rerank_cost
                self._refresh_draft()
            else:
                step_cost += 0.2

        elif act == int(RagAction.ANSWER_AND_STOP):
            self._refresh_draft()

        self.episode_cost += step_cost

        terminated = (act == int(RagAction.ANSWER_AND_STOP)) or (
            self.step_count >= self.max_steps
        )
        truncated = False

        reward = -self.lambda_cost * step_cost
        info: dict[str, Any] = {
            "example_id": self.current_example.id,
            "step": self.step_count,
            "action_name": ACTION_NAMES[act],
            "step_cost": step_cost,
        }

        if terminated:
            # Ensure final answer exists if episode hit max_steps without draft
            self._refresh_draft()
            assert self.draft_result is not None
            pred = self.draft_result.answer
            gold = self.current_example.answer
            quality, em, f1 = self._compute_quality_score(pred, gold)
            reward += quality

            held_id_set = {c.chunk_id for c in self.held_chunks}
            gold_ids = set(self.current_example.gold_chunk_ids)
            gold_recall = (
                len(held_id_set & gold_ids) / len(gold_ids) if gold_ids else 0.0
            )

            info.update(
                {
                    "question": self.current_example.question,
                    "question_type": self.current_example.question_type,
                    "level": self.current_example.level,
                    "prediction": pred,
                    "ground_truth": gold,
                    "confidence": self.draft_result.confidence,
                    "mean_logprob": self.draft_result.mean_logprob,
                    "em": em,
                    "f1": f1,
                    "quality": quality,
                    "total_cost": self.episode_cost,
                    "net_return": quality - self.lambda_cost * self.episode_cost,
                    "chunks_retrieved": self.episode_chunks_fetched,
                    "llm_calls": self.episode_llm_calls,
                    "rewrite_calls": self.episode_rewrite_calls,
                    "rerank_calls": self.episode_rerank_calls,
                    "gold_chunk_recall": gold_recall,
                    "action_trace": [ACTION_NAMES[a] for a in self.action_trace],
                }
            )

        return self._build_obs(), float(reward), terminated, truncated, info
