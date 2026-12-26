"""Unified evaluation suite measuring EM, F1, chunks retrieved, LLM calls, latency, and action stats."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
from tqdm import tqdm

from adaptive_rag_rl.baselines.policies import PolicyInterface
from adaptive_rag_rl.env.rag_env import ACTION_NAMES, RagEnv


def evaluate_policy(
    policy: PolicyInterface,
    env: RagEnv,
    num_episodes: int | None = None,
    show_progress: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic sequential evaluation across `num_episodes` examples."""
    total_eps = num_episodes if num_episodes is not None else len(env.examples)
    prev_seq = env.sequential_eval
    env.sequential_eval = True

    episode_records: list[dict[str, Any]] = []
    action_counter: Counter[str] = Counter()
    first_action_counter: Counter[str] = Counter()

    iterator = range(total_eps)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Eval [{policy.name}]", leave=False)

    for idx in iterator:
        t0 = time.perf_counter()
        obs, _ = env.reset(options={"example_idx": idx})
        terminated = False
        truncated = False
        ep_reward = 0.0
        final_info: dict[str, Any] = {}

        while not (terminated or truncated):
            action = policy.act(obs, env)
            obs, reward, terminated, truncated, final_info = env.step(action)
            ep_reward += reward

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace: list[str] = list(final_info.get("action_trace", []))
        for a_name in trace:
            action_counter[a_name] += 1
        if trace:
            first_action_counter[trace[0]] += 1

        rec = {
            "policy": policy.name,
            "example_id": final_info.get("example_id", ""),
            "question": final_info.get("question", ""),
            "question_type": final_info.get("question_type", ""),
            "level": final_info.get("level", ""),
            "prediction": final_info.get("prediction", ""),
            "ground_truth": final_info.get("ground_truth", ""),
            "em": float(final_info.get("em", 0.0)),
            "f1": float(final_info.get("f1", 0.0)),
            "quality": float(final_info.get("quality", 0.0)),
            "chunks_retrieved": int(final_info.get("chunks_retrieved", 0)),
            "llm_calls": int(final_info.get("llm_calls", 0)),
            "rewrite_calls": int(final_info.get("rewrite_calls", 0)),
            "rerank_calls": int(final_info.get("rerank_calls", 0)),
            "steps": int(final_info.get("step", len(trace))),
            "total_cost": float(final_info.get("total_cost", 0.0)),
            "net_return": float(final_info.get("net_return", ep_reward)),
            "gold_chunk_recall": float(final_info.get("gold_chunk_recall", 0.0)),
            "confidence": float(final_info.get("confidence", 0.0)),
            "latency_ms": float(elapsed_ms),
            "skipped_retrieval": int(final_info.get("chunks_retrieved", 0)) == 0,
            "action_trace": trace,
        }
        episode_records.append(rec)

    env.sequential_eval = prev_seq

    total_actions = max(sum(action_counter.values()), 1)
    all_action_names = list(ACTION_NAMES.values())
    action_rates = {
        name: float(action_counter[name]) / float(total_actions)
        for name in all_action_names
    }
    action_counts = {name: int(action_counter[name]) for name in all_action_names}

    summary = {
        "policy": policy.name,
        "num_examples": len(episode_records),
        "em": float(np.mean([r["em"] for r in episode_records])),
        "f1": float(np.mean([r["f1"] for r in episode_records])),
        "avg_chunks": float(np.mean([r["chunks_retrieved"] for r in episode_records])),
        "avg_llm_calls": float(np.mean([r["llm_calls"] for r in episode_records])),
        "avg_rewrite_calls": float(np.mean([r["rewrite_calls"] for r in episode_records])),
        "avg_rerank_calls": float(np.mean([r["rerank_calls"] for r in episode_records])),
        "avg_steps": float(np.mean([r["steps"] for r in episode_records])),
        "avg_cost": float(np.mean([r["total_cost"] for r in episode_records])),
        "mean_net_return": float(np.mean([r["net_return"] for r in episode_records])),
        "gold_chunk_recall": float(np.mean([r["gold_chunk_recall"] for r in episode_records])),
        "skip_retrieval_rate": float(np.mean([1.0 if r["skipped_retrieval"] else 0.0 for r in episode_records])),
        "avg_latency_ms": float(np.mean([r["latency_ms"] for r in episode_records])),
        "lambda_cost": float(env.lambda_cost),
        "action_counts": action_counts,
        "action_rates": action_rates,
        "first_action_counts": dict(first_action_counter),
    }
    return summary, episode_records
