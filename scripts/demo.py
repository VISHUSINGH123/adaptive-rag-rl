#!/usr/bin/env python
"""Interactive step-by-step demonstration of Adaptive-RAG-RL vs Fixed-Pipeline RAG.

Prints the exact observation signals (chunks held, retrieval score stats, draft answer,
generator token log-prob confidence), valid action masks, chosen RL actions, step costs,
and final rewards across sample HotpotQA multi-hop questions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_rag_rl.agent.ppo import RLPolicyAdapter, load_trained_agent
from adaptive_rag_rl.baselines.policies import FixedTopKPolicy
from adaptive_rag_rl.env.rag_env import ACTION_NAMES, RagEnv
from adaptive_rag_rl.retriever.hybrid import compute_score_stats
from adaptive_rag_rl.runtime import build_runtime, make_env
from adaptive_rag_rl.utils.config import load_config


def describe_state(env: RagEnv) -> str:
    max_s, mean_s, gap_s = compute_score_stats(env.latest_scores)
    draft_ans = env.draft_result.answer if env.draft_result else "<none>"
    conf = env.draft_result.confidence if env.draft_result else 0.0
    lp = env.draft_result.mean_logprob if env.draft_result else -5.0
    valid_actions = [
        ACTION_NAMES[i] for i, ok in enumerate(env.action_masks()) if ok
    ]
    titles = [c.title for c in env.held_chunks[:6]]
    if len(env.held_chunks) > 6:
        titles.append(f"...+{len(env.held_chunks) - 6} more")
    return (
        f"    State @ Step {env.step_count}/{env.max_steps} | Chunks Held: {len(env.held_chunks)} {titles}\n"
        f"    Retrieval Stats -> max={max_s:.3f}, mean={mean_s:.3f}, top1-top2 gap={gap_s:.3f} | Reranked={env.is_reranked}\n"
        f"    Current Draft   -> {draft_ans!r} (confidence={conf:.3f}, mean_logprob={lp:.3f})\n"
        f"    Valid Actions   -> {valid_actions}"
    )


def run_trace(policy, env: RagEnv, example_idx: int) -> dict:
    obs, _ = env.reset(options={"example_idx": example_idx})
    print(f"  --- Policy: {policy.name} (lambda={env.lambda_cost}) ---")
    print(describe_state(env))

    terminated = False
    truncated = False
    info = {}
    while not (terminated or truncated):
        action = policy.act(obs, env)
        act_name = ACTION_NAMES[action]
        obs, reward, terminated, truncated, info = env.step(action)
        print(
            f"\n  >> Step {env.step_count} Action Chosen: [{act_name}] "
            f"(step_cost={info['step_cost']:.2f}, step_reward={reward:+.4f})"
        )
        if not terminated:
            print(describe_state(env))

    print(
        f"\n  => EPISODE END | Final Answer: {info['prediction']!r} | Gold: {info['ground_truth']!r}\n"
        f"     F1={info['f1']*100:.1f}% | EM={info['em']*100:.1f}% | "
        f"Chunks={info['chunks_retrieved']} | LLM Calls={info['llm_calls']} | "
        f"Total Cost={info['total_cost']:.2f} | Net Return={info['net_return']:.4f}\n"
    )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstrate Adaptive-RAG-RL step-by-step traces")
    parser.add_argument("--config", type=str, default="configs/dev_50.yaml")
    parser.add_argument("--indices", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rt = build_runtime(cfg)
    out_dir = Path(cfg["project"]["output_dir"])

    ckpt_balanced = out_dir / "runs" / "ppo_lam0.04_steps5_seed42" / "best_model.zip"
    ckpt_frugal = out_dir / "runs" / "ppo_lam0.065_steps5_seed42" / "best_model.zip"

    rl_balanced = RLPolicyAdapter(
        load_trained_agent(ckpt_balanced), name="Adaptive-RL (λ=0.04, Accuracy-Focused)"
    )
    rl_frugal = RLPolicyAdapter(
        load_trained_agent(ckpt_frugal), name="Adaptive-RL (λ=0.065, Budget-Frugal)"
    )
    fixed5 = FixedTopKPolicy(5)

    env_bal = make_env(rt.bundle.test, rt, {**cfg["env"], "lambda_cost": 0.04}, sequential_eval=True)
    env_frug = make_env(rt.bundle.test, rt, {**cfg["env"], "lambda_cost": 0.065}, sequential_eval=True)

    # Auto-pick 3 illustrative examples if none specified:
    # (1) A multi-hop question where Adaptive-RL beats Fixed-Top5 by retrieving more + reranking
    # (2) A question where Frugal Adaptive-RL skips retrieval completely (0 chunks)
    # (3) A question where Frugal Adaptive-RL fetches just 3 chunks and stops immediately
    chosen_indices = args.indices
    if not chosen_indices:
        chosen_indices = []
        # Find where rl_balanced beats fixed5
        for idx in range(len(rt.bundle.test)):
            o1, _ = env_bal.reset(options={"example_idx": idx})
            done = False
            while not done:
                o1, _, done, _, inf_rl = env_bal.step(rl_balanced.act(o1, env_bal))
            o2, _ = env_bal.reset(options={"example_idx": idx})
            done = False
            while not done:
                o2, _, done, _, inf_f5 = env_bal.step(fixed5.act(o2, env_bal))
            if inf_rl["f1"] > inf_f5["f1"] + 0.3:
                chosen_indices.append(idx)
                break

        # Find where rl_frugal skips retrieval with right/partial answer
        for idx in range(len(rt.bundle.test)):
            if idx in chosen_indices:
                continue
            o1, _ = env_frug.reset(options={"example_idx": idx})
            done = False
            while not done:
                o1, _, done, _, inf_fr = env_frug.step(rl_frugal.act(o1, env_frug))
            if inf_fr["chunks_retrieved"] == 0 and inf_fr["f1"] > 0.0:
                chosen_indices.append(idx)
                break

        # Find where rl_frugal does light 3-chunk retrieval & gets F1=1.0
        for idx in range(len(rt.bundle.test)):
            if idx in chosen_indices:
                continue
            o1, _ = env_frug.reset(options={"example_idx": idx})
            done = False
            while not done:
                o1, _, done, _, inf_fr = env_frug.step(rl_frugal.act(o1, env_frug))
            if inf_fr["chunks_retrieved"] == 3 and inf_fr["f1"] == 1.0:
                chosen_indices.append(idx)
                break

    for case_num, idx in enumerate(chosen_indices, start=1):
        ex = rt.bundle.test[idx]
        gold_titles = [rt.bundle.chunk_by_id[cid].title for cid in ex.gold_chunk_ids]
        print("=" * 92)
        print(f"DEMO CASE {case_num} (Test Example #{idx} | Type: {ex.question_type} | Level: {ex.level})")
        print(f"Question    : {ex.question}")
        print(f"Gold Answer : {ex.answer!r} | Supporting Paragraphs Needed: {gold_titles}")
        print("=" * 92)
        run_trace(fixed5, env_bal, idx)
        run_trace(rl_balanced, env_bal, idx)
        run_trace(rl_frugal, env_frug, idx)

    rt.cache.close()


if __name__ == "__main__":
    main()
