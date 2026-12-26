#!/usr/bin/env python
"""Run full Pareto lambda sweep + ablations in a single process sharing loaded models & DiskCache."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_rag_rl.agent.ppo import RLPolicyAdapter, train_ppo_agent
from adaptive_rag_rl.eval.evaluator import evaluate_policy
from adaptive_rag_rl.runtime import build_runtime, make_env
from adaptive_rag_rl.utils.config import load_config
from adaptive_rag_rl.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pareto sweep and ablations")
    parser.add_argument("--config", type=str, default="configs/dev_50.yaml")
    parser.add_argument("--timesteps", type=int, default=1536)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    base_cfg["agent"]["total_timesteps"] = int(args.timesteps)
    seed = int(base_cfg["project"]["seed"])
    set_global_seed(seed)

    runtime = build_runtime(base_cfg)

    experiments: list[dict[str, Any]] = [
        {"name": "ppo_lam0_steps5_seed42", "lambda_cost": 0.0, "max_steps": 5, "ablate_confidence": False, "ablate_rewrite": False},
        {"name": "ppo_lam0.04_steps5_seed42", "lambda_cost": 0.04, "max_steps": 5, "ablate_confidence": False, "ablate_rewrite": False},
        {"name": "ppo_lam0.09_steps5_seed42", "lambda_cost": 0.09, "max_steps": 5, "ablate_confidence": False, "ablate_rewrite": False},
        {"name": "ppo_lam0.015_steps5_seed42_noconf", "lambda_cost": 0.015, "max_steps": 5, "ablate_confidence": True, "ablate_rewrite": False},
        {"name": "ppo_lam0.015_steps5_seed42_norewrite", "lambda_cost": 0.015, "max_steps": 5, "ablate_confidence": False, "ablate_rewrite": True},
        {"name": "ppo_lam0.015_steps3_seed42", "lambda_cost": 0.015, "max_steps": 3, "ablate_confidence": False, "ablate_rewrite": False},
    ]

    for spec in experiments:
        run_name = spec["name"]
        run_dir = Path(base_cfg["project"]["output_dir"]) / "runs" / run_name
        if (run_dir / "best_model.zip").exists() and (run_dir / "test_summary.json").exists():
            print(f"Skipping completed run: {run_name}")
            continue

        cfg_i = copy.deepcopy(base_cfg)
        cfg_i["env"]["lambda_cost"] = float(spec["lambda_cost"])
        cfg_i["env"]["max_steps"] = int(spec["max_steps"])
        cfg_i["env"]["ablate_confidence"] = bool(spec["ablate_confidence"])
        cfg_i["env"]["ablate_rewrite"] = bool(spec["ablate_rewrite"])

        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "resolved_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg_i, f, indent=2)

        print(f"\n>>> Training [{run_name}] (cache entries={runtime.cache.count()}) <<<")
        set_global_seed(seed)
        train_env = make_env(runtime.bundle.train, runtime, cfg_i["env"], sequential_eval=False, seed=seed)
        val_env = make_env(runtime.bundle.val, runtime, cfg_i["env"], sequential_eval=True, seed=seed + 1)
        test_env = make_env(runtime.bundle.test, runtime, cfg_i["env"], sequential_eval=True, seed=seed + 2)

        model, best_ckpt = train_ppo_agent(
            train_env=train_env,
            val_env=val_env,
            agent_cfg=cfg_i["agent"],
            save_dir=run_dir,
            seed=seed,
        )
        rl_policy = RLPolicyAdapter(model=model, name=run_name, use_masking=True, deterministic=True)
        test_summary, test_episodes = evaluate_policy(rl_policy, test_env)
        test_summary["checkpoint"] = str(best_ckpt)
        test_summary["ablate_confidence"] = bool(spec["ablate_confidence"])
        test_summary["ablate_rewrite"] = bool(spec["ablate_rewrite"])
        test_summary["max_steps"] = int(spec["max_steps"])

        with open(run_dir / "test_summary.json", "w", encoding="utf-8") as f:
            json.dump(test_summary, f, indent=2)
        with open(run_dir / "test_episodes.json", "w", encoding="utf-8") as f:
            json.dump(test_episodes, f, indent=2)

        print(
            f"[{run_name}] F1={test_summary['f1']*100:.2f}% | EM={test_summary['em']*100:.2f}% | "
            f"Chunks={test_summary['avg_chunks']:.2f} | Skip={test_summary['skip_retrieval_rate']*100:.1f}% | "
            f"CacheHitRate={runtime.cache.stats()['hit_rate']*100:.1f}%"
        )

    runtime.cache.close()


if __name__ == "__main__":
    main()
