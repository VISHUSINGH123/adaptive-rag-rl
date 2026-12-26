"""Baseline retrieval policies evaluated inside the exact same RagEnv accounting harness.

Baselines required:
  (a) no_retrieval: answer immediately without retrieving
  (b) fixed_top3, fixed_top5, fixed_top10: single retrieve-k then answer
  (c) rewrite_retrieve_rerank: retrieve -> rewrite -> retrieve -> rerank -> answer
  (d) random_policy: uniform random valid action at each step
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from adaptive_rag_rl.env.rag_env import RagAction, RagEnv


class PolicyInterface(ABC):
    """Common policy signature shared across heuristic baselines and trained RL models."""

    name: str

    @abstractmethod
    def act(self, obs: np.ndarray, env: RagEnv) -> int:
        """Select discrete action index given current observation and RagEnv state."""


class NoRetrievalPolicy(PolicyInterface):
    """(a) No retrieval: rely purely on parametric generator knowledge."""

    name = "no_retrieval"

    def act(self, obs: np.ndarray, env: RagEnv) -> int:
        return int(RagAction.ANSWER_AND_STOP)


class FixedTopKPolicy(PolicyInterface):
    """(b) Fixed top-k RAG for k in {3, 5, 10}: fetch k chunks once, then answer."""

    def __init__(self, k: int) -> None:
        if k not in {3, 5, 10}:
            raise ValueError("FixedTopKPolicy supports k in {3, 5, 10}.")
        self.k = k
        self.name = f"fixed_top{k}"
        self._retrieve_action = {
            3: int(RagAction.RETRIEVE_3),
            5: int(RagAction.RETRIEVE_5),
            10: int(RagAction.RETRIEVE_10),
        }[k]

    def act(self, obs: np.ndarray, env: RagEnv) -> int:
        if env.step_count == 0:
            return self._retrieve_action
        return int(RagAction.ANSWER_AND_STOP)


class AlwaysRewriteRetrieveRerankPolicy(PolicyInterface):
    """(c) Multi-hop fixed pipeline: retrieve-5 -> rewrite -> retrieve-5 -> rerank -> answer.

    Also adapts gracefully when max_steps < 5 (e.g. rewrite -> retrieve-5 -> rerank -> answer).
    """

    name = "rewrite_retrieve_rerank"

    def act(self, obs: np.ndarray, env: RagEnv) -> int:
        masks = env.action_masks()
        step = env.step_count
        remaining = env.max_steps - step

        if remaining <= 1:
            return int(RagAction.ANSWER_AND_STOP)

        if env.max_steps >= 5:
            schedule = [
                int(RagAction.RETRIEVE_5),
                int(RagAction.REWRITE_QUERY),
                int(RagAction.RETRIEVE_5),
                int(RagAction.RERANK),
                int(RagAction.ANSWER_AND_STOP),
            ]
            candidate = schedule[min(step, len(schedule) - 1)]
        else:
            schedule = [
                int(RagAction.REWRITE_QUERY),
                int(RagAction.RETRIEVE_5),
                int(RagAction.RERANK),
                int(RagAction.ANSWER_AND_STOP),
            ]
            candidate = schedule[min(step, len(schedule) - 1)]

        if masks[candidate]:
            return candidate
        return int(RagAction.ANSWER_AND_STOP)


class RandomValidPolicy(PolicyInterface):
    """(d) Uniformly sample from valid (unmasked) actions at every step."""

    name = "random_policy"

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray, env: RagEnv) -> int:
        masks = env.action_masks()
        valid_actions = np.flatnonzero(masks)
        return int(self._rng.choice(valid_actions))


def build_all_baselines(seed: int = 42) -> list[PolicyInterface]:
    """Instantiate the standard suite of 6 comparison baselines."""
    return [
        NoRetrievalPolicy(),
        FixedTopKPolicy(3),
        FixedTopKPolicy(5),
        FixedTopKPolicy(10),
        AlwaysRewriteRetrieveRerankPolicy(),
        RandomValidPolicy(seed=seed),
    ]
