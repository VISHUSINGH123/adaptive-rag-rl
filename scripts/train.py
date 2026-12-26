#!/usr/bin/env python
"""Train Adaptive-RAG-RL (MaskablePPO / PPO) with optional ablations and cost sweeps.

Examples:
  # Verify on 50-example dev config
  python scripts/train.py --config configs/dev_50.yaml

  # Full 5k train on Colab T4
  python scripts/train.py --config configs/default.yaml --lambda-cost 0.015 --seed 42

  # Ablation: remove generator confidence feature
  python scripts/train.py --config configs/default.yaml --override configs/ablations/no_confidence.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_rag_rl.agent.ppo import RLPolicyAdapter, train_ppo_agent
from adaptive_rag_rl.eval.evaluator import evaluate_policy
from adaptive_rag_rl.runtime import build_runtime, make_env
from adaptive_rag_rl.utils.config import load_config
from adaptive_rag_rl.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Adaptive-RAG-RL policy")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help="Optional override YAML files (e.g. configs/ablations/no_confidence.yaml)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lambda-cost", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--ablate-no-confidence", action="store_true")
    parser.add_argument("--ablate-no-rewrite", action="store_true")
    parser.add_argument("--api-judge", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cli_overrides = {
        "project.seed": args.seed,
        "env.lambda_cost": args.lambda_cost,
        "env.max_steps": args.max_steps,
        "agent.total_timesteps": args.timesteps,
    }
    if args.ablate_no_confidence:
        cli_overrides["env.ablate_confidence"] = True
    if args.ablate_no_rewrite:
        cli_overrides["env.ablate_rewrite"] = True
    if args.api_judge:
        cli_overrides["generator.use_api_judge"] = True
        cli_overrides["env.reward_metric"] = "judge"

    cfg = load_config(args.config, override_paths=args.override, cli_overrides=cli_overrides)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    lam = float(cfg["env"]["lambda_cost"])
    msteps = int(cfg["env"]["max_steps"])
    default_tag = f"ppo_lam{lam:g}_steps{msteps}_seed{seed}"
    if cfg["env"].get("ablate_confidence"):
        default_tag += "_noconf"
    if cfg["env"].get("ablate_rewrite"):
        default_tag += "_norewrite"
    run_name = args.run_name or default_tag

    run_dir = Path(cfg["project"]["output_dir"]) / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"=== Initializing Adaptive-RAG-RL Runtime [{run_name}] ===")
    runtime = build_runtime(cfg)
    print(
        f"Loaded HotpotQA: train={len(runtime.bundle.train)}, "
        f"val={len(runtime.bundle.val)}, test={len(runtime.bundle.test)}, "
        f"corpus={len(runtime.bundle.corpus)} paragraphs"
    )

    train_env = make_env(
        runtime.bundle.train, runtime, cfg["env"], sequential_eval=False, seed=seed
    )
    val_env = make_env(
        runtime.bundle.val, runtime, cfg["env"], sequential_eval=True, seed=seed + 1
    )
    test_env = make_env(
        runtime.bundle.test, runtime, cfg["env"], sequential_eval=True, seed=seed + 2
    )

    model, best_ckpt = train_ppo_agent(
        train_env=train_env,
        val_env=val_env,
        agent_cfg=cfg["agent"],
        save_dir=run_dir,
        seed=seed,
    )

    use_masking = str(cfg["agent"].get("algorithm", "maskable_ppo")).lower() == "maskable_ppo"
    rl_policy = RLPolicyAdapter(
        model=model,
        name=run_name,
        use_masking=use_masking,
        deterministic=True,
    )
    test_summary, test_episodes = evaluate_policy(rl_policy, test_env)
    test_summary["checkpoint"] = str(best_ckpt)
    test_summary["ablate_confidence"] = bool(cfg["env"].get("ablate_confidence", False))
    test_summary["ablate_rewrite"] = bool(cfg["env"].get("ablate_rewrite", False))
    test_summary["max_steps"] = int(cfg["env"].get("max_steps", 5))

    with open(run_dir / "test_summary.json", "w", encoding="utf-8") as f:
        json.dump(test_summary, f, indent=2)
    with open(run_dir / "test_episodes.json", "w", encoding="utf-8") as f:
        json.dump(test_episodes, f, indent=2)

    print(
        f"\n[Test Summary — {run_name}] "
        f"EM={test_summary['em']*100:.1f}% | F1={test_summary['f1']*100:.1f}% | "
        f"AvgChunks={test_summary['avg_chunks']:.2f} | AvgLLMCalls={test_summary['avg_llm_calls']:.2f} | "
        f"SkipRetrieval={test_summary['skip_retrieval_rate']*100:.1f}%"
    )
    print("Disk cache stats:", runtime.cache.stats())
    runtime.cache.close()


if __name__ == "__main__":
    main()
