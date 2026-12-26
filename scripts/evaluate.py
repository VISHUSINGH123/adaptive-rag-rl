#!/usr/bin/env python
"""Evaluate all RAG baselines and trained RL checkpoints on the test split.

Outputs:
  - <output_dir>/eval/baselines_summary.json
  - <output_dir>/eval/rl_summaries.json
  - <output_dir>/eval/results_table.csv
  - <output_dir>/eval/results_table.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from tabulate import tabulate

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_rag_rl.agent.ppo import RLPolicyAdapter, load_trained_agent
from adaptive_rag_rl.baselines.policies import build_all_baselines
from adaptive_rag_rl.eval.evaluator import evaluate_policy
from adaptive_rag_rl.runtime import build_runtime, make_env
from adaptive_rag_rl.utils.config import load_config
from adaptive_rag_rl.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baselines and trained RL policies")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="*",
        default=[],
        help="Optional explicit best_model.zip paths; defaults to discovering runs/*/best_model.zip",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on test examples")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--api-judge", action="store_true")
    return parser.parse_args()


def _format_table_rows(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for s in summaries:
        rows.append(
            {
                "Policy": s.get("display_label") or s["policy"],
                "EM (%)": round(float(s["em"]) * 100.0, 2),
                "F1 (%)": round(float(s["f1"]) * 100.0, 2),
                "Avg Chunks": round(float(s["avg_chunks"]), 2),
                "Avg LLM Calls": round(float(s["avg_llm_calls"]), 2),
                "Skip Retr (%)": round(float(s.get("skip_retrieval_rate", 0.0)) * 100.0, 1),
                "Gold Recall (%)": round(float(s.get("gold_chunk_recall", 0.0)) * 100.0, 1),
                "Latency (ms)": round(float(s["avg_latency_ms"]), 1),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    cli_overrides: dict[str, Any] = {}
    if args.api_judge:
        cli_overrides["generator.use_api_judge"] = True

    cfg = load_config(args.config, cli_overrides=cli_overrides)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    out_dir = Path(cfg["project"]["output_dir"])
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    runtime = build_runtime(cfg)
    test_examples = runtime.bundle.test[: args.limit] if args.limit else runtime.bundle.test

    baseline_summaries: list[dict[str, Any]] = []
    baseline_episodes: dict[str, list[dict[str, Any]]] = {}

    if not args.skip_baselines:
        base_env = make_env(
            test_examples, runtime, cfg["env"], sequential_eval=True, seed=seed
        )
        for policy in build_all_baselines(seed=seed):
            summary, episodes = evaluate_policy(policy, base_env)
            baseline_summaries.append(summary)
            baseline_episodes[policy.name] = episodes

        with open(eval_dir / "baselines_summary.json", "w", encoding="utf-8") as f:
            json.dump(baseline_summaries, f, indent=2)
        with open(eval_dir / "baselines_episodes.json", "w", encoding="utf-8") as f:
            json.dump(baseline_episodes, f, indent=2)

    # Discover or use provided RL checkpoints
    ckpt_paths: list[Path] = [Path(p) for p in args.checkpoints]
    if not ckpt_paths:
        runs_dir = out_dir / "runs"
        if runs_dir.exists():
            ckpt_paths = sorted(runs_dir.glob("*/best_model.zip"))

    rl_summaries: list[dict[str, Any]] = []
    rl_episodes: dict[str, list[dict[str, Any]]] = {}

    for ckpt in ckpt_paths:
        run_folder = ckpt.parent
        resolved_cfg_path = run_folder / "resolved_config.json"
        if resolved_cfg_path.exists():
            with open(resolved_cfg_path, "r", encoding="utf-8") as f:
                run_cfg = json.load(f)
        else:
            run_cfg = cfg

        algo = str(run_cfg["agent"].get("algorithm", "maskable_ppo"))
        use_masking = algo.lower() == "maskable_ppo"
        model = load_trained_agent(ckpt, algorithm=algo)

        env_i = make_env(
            test_examples,
            runtime,
            run_cfg["env"],
            sequential_eval=True,
            seed=seed,
        )
        adapter = RLPolicyAdapter(
            model=model,
            name=run_folder.name,
            use_masking=use_masking,
            deterministic=True,
        )
        summary, episodes = evaluate_policy(adapter, env_i)
        summary["ablate_confidence"] = bool(run_cfg["env"].get("ablate_confidence", False))
        summary["ablate_rewrite"] = bool(run_cfg["env"].get("ablate_rewrite", False))
        summary["max_steps"] = int(run_cfg["env"].get("max_steps", 5))
        rl_summaries.append(summary)
        rl_episodes[run_folder.name] = episodes

    if rl_summaries:
        with open(eval_dir / "rl_summaries.json", "w", encoding="utf-8") as f:
            json.dump(rl_summaries, f, indent=2)
        with open(eval_dir / "rl_episodes.json", "w", encoding="utf-8") as f:
            json.dump(rl_episodes, f, indent=2)

    all_summaries = baseline_summaries + rl_summaries
    if all_summaries:
        df = _format_table_rows(all_summaries)
        df.to_csv(eval_dir / "results_table.csv", index=False)
        md_table = tabulate(df.to_dict(orient="records"), headers="keys", tablefmt="github")
        with open(eval_dir / "results_table.md", "w", encoding="utf-8") as f:
            f.write(md_table + "\n")
        print("\n=== Evaluation Results ===")
        print(md_table)

    print("\nCache statistics:", runtime.cache.stats())
    runtime.cache.close()


if __name__ == "__main__":
    main()
