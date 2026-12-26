"""Unit tests for RagEnv state shapes, action masking, cost accounting, reward, and termination."""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_rag_rl.data.hotpotqa import ParagraphChunk, QAExample
from adaptive_rag_rl.env.rag_env import RagAction, RagEnv
from adaptive_rag_rl.generator.llm import GenerationResult


class MockRetriever:
    embedding_dim = 16

    def __init__(self, corpus: list[ParagraphChunk]) -> None:
        self.corpus = corpus

    def embed_question(self, question: str) -> np.ndarray:
        vec = np.ones(self.embedding_dim, dtype=np.float32)
        return vec / np.linalg.norm(vec)

    def retrieve_incremental(
        self,
        query: str,
        k: int,
        exclude_chunk_ids: set[str] | None = None,
    ) -> list[tuple[ParagraphChunk, float]]:
        excl = exclude_chunk_ids or set()
        out: list[tuple[ParagraphChunk, float]] = []
        for idx, c in enumerate(self.corpus):
            if c.chunk_id in excl:
                continue
            score = max(0.95 - 0.05 * idx, 0.1)
            out.append((c, score))
            if len(out) >= k:
                break
        return out

    def rerank_chunks(
        self, query: str, chunk_ids: list[str]
    ) -> list[tuple[ParagraphChunk, float]]:
        by_id = {c.chunk_id: c for c in self.corpus}
        # Reverse sort by chunk_id so reranking visibly reorders chunks
        ordered = sorted(chunk_ids, reverse=True)
        return [
            (by_id[cid], max(0.99 - 0.08 * i, 0.05))
            for i, cid in enumerate(ordered)
        ]


class MockGenerator:
    def __init__(self) -> None:
        self.answer_calls = 0
        self.rewrite_calls = 0

    def generate_answer(
        self, question: str, chunks: list[ParagraphChunk]
    ) -> GenerationResult:
        self.answer_calls += 1
        cids = {c.chunk_id for c in chunks}
        # Multi-hop behavior: needs both chunk_001 and chunk_005 for exact answer
        if "chunk_001" in cids and "chunk_005" in cids:
            return GenerationResult(
                answer="Scott Derrickson",
                mean_logprob=-0.08,
                confidence=float(np.exp(-0.08)),
                from_cache=False,
            )
        if "chunk_001" in cids:
            return GenerationResult(
                answer="Scott",
                mean_logprob=-0.70,
                confidence=float(np.exp(-0.70)),
                from_cache=False,
            )
        return GenerationResult(
            answer="Unknown Director",
            mean_logprob=-2.10,
            confidence=float(np.exp(-2.10)),
            from_cache=False,
        )

    def rewrite_query(
        self,
        question: str,
        chunks: list[ParagraphChunk],
        draft_answer: str | None = None,
    ) -> tuple[str, bool]:
        self.rewrite_calls += 1
        return f"{question} follow-up bridge entity", False


@pytest.fixture
def sample_env() -> RagEnv:
    corpus = [
        ParagraphChunk(chunk_id=f"chunk_{i:03d}", title=f"Doc {i}", text=f"Fact {i}")
        for i in range(15)
    ]
    example = QAExample(
        id="ex_1",
        question="Were Scott Derrickson and Ed Wood of the same nationality?",
        answer="Scott Derrickson",
        question_type="bridge",
        level="hard",
        supporting_titles=["Doc 1", "Doc 5"],
        gold_chunk_ids=["chunk_001", "chunk_005"],
    )
    return RagEnv(
        examples=[example],
        retriever=MockRetriever(corpus),
        generator=MockGenerator(),
        max_steps=5,
        max_chunks=12,
        reward_metric="f1",
        lambda_cost=0.02,
        chunk_cost=0.20,
        rewrite_cost=1.50,
        rerank_cost=0.50,
        compute_initial_draft=True,
        sequential_eval=True,
    )


def test_reset_observation_shape_and_initial_masks(sample_env: RagEnv) -> None:
    obs, info = sample_env.reset()
    assert obs.shape == (16 + 10,)
    assert obs.dtype == np.float32
    assert info["example_id"] == "ex_1"

    masks = sample_env.action_masks()
    # Before retrieving chunks, RERANK must be masked out (<= 1 chunk held)
    assert bool(masks[int(RagAction.RETRIEVE_3)]) is True
    assert bool(masks[int(RagAction.REWRITE_QUERY)]) is True
    assert bool(masks[int(RagAction.RERANK)]) is False
    assert bool(masks[int(RagAction.ANSWER_AND_STOP)]) is True


def test_immediate_stop_reward_and_zero_retrieval_cost(sample_env: RagEnv) -> None:
    sample_env.reset()
    obs, reward, terminated, truncated, info = sample_env.step(
        int(RagAction.ANSWER_AND_STOP)
    )
    assert terminated is True
    assert truncated is False
    assert info["chunks_retrieved"] == 0
    assert info["total_cost"] == pytest.approx(0.0)
    # Initial draft was already computed on reset, so stopping reuses draft (1 total LLM call)
    assert info["llm_calls"] == 1
    assert reward == pytest.approx(info["f1"])


def test_multistep_reward_equals_f1_minus_lambda_times_cost(sample_env: RagEnv) -> None:
    sample_env.reset()
    total_reward = 0.0

    # Step 1: Retrieve 3 -> chunk_000, chunk_001, chunk_002 (partial match "Scott" -> F1 = 2*(1)*(0.5)/1.5 = 2/3)
    _, r1, term1, _, _ = sample_env.step(int(RagAction.RETRIEVE_3))
    total_reward += r1
    assert term1 is False
    assert r1 == pytest.approx(-0.02 * (3 * 0.20))

    # Step 2: Rewrite query -> cost 1.50
    _, r2, term2, _, _ = sample_env.step(int(RagAction.REWRITE_QUERY))
    total_reward += r2
    assert term2 is False
    assert r2 == pytest.approx(-0.02 * 1.50)
    # Consecutive rewrite should now be masked out until next retrieval
    assert bool(sample_env.action_masks()[int(RagAction.REWRITE_QUERY)]) is False

    # Step 3: Retrieve 5 more -> adds chunk_003..chunk_007 (includes chunk_005 -> full F1 = 1.0)
    _, r3, term3, _, _ = sample_env.step(int(RagAction.RETRIEVE_5))
    total_reward += r3
    assert term3 is False

    # Step 4: Rerank -> cost 0.50
    _, r4, term4, _, _ = sample_env.step(int(RagAction.RERANK))
    total_reward += r4
    assert term4 is False
    # Back-to-back rerank on unchanged set must now be masked
    assert bool(sample_env.action_masks()[int(RagAction.RERANK)]) is False

    # Step 5: Answer and stop
    _, r5, term5, _, info = sample_env.step(int(RagAction.ANSWER_AND_STOP))
    total_reward += r5
    assert term5 is True

    expected_cost = (8 * 0.20) + 1.50 + 0.50
    assert info["chunks_retrieved"] == 8
    assert info["total_cost"] == pytest.approx(expected_cost)
    assert info["f1"] == pytest.approx(1.0)
    assert total_reward == pytest.approx(1.0 - 0.02 * expected_cost)
    assert info["net_return"] == pytest.approx(total_reward)


def test_max_steps_forced_termination(sample_env: RagEnv) -> None:
    sample_env.max_steps = 3
    sample_env.reset()

    _, _, t1, _, _ = sample_env.step(int(RagAction.RETRIEVE_3))
    assert t1 is False
    _, _, t2, _, _ = sample_env.step(int(RagAction.REWRITE_QUERY))
    assert t2 is False
    # 3rd step is not ANSWER_AND_STOP, yet must terminate because step_count == max_steps (3)
    _, _, t3, trunc3, info = sample_env.step(int(RagAction.RETRIEVE_3))
    assert t3 is True
    assert trunc3 is False
    assert "prediction" in info
    assert info["step"] == 3


def test_ablations_confidence_and_rewrite(sample_env: RagEnv) -> None:
    sample_env.ablate_confidence = True
    sample_env.ablate_rewrite = True
    obs, _ = sample_env.reset()

    # Scalar indices -4 and -3 correspond to (conf_prob, lp_norm)
    assert obs[-4] == pytest.approx(0.0)
    assert obs[-3] == pytest.approx(0.0)
    assert bool(sample_env.action_masks()[int(RagAction.REWRITE_QUERY)]) is False
