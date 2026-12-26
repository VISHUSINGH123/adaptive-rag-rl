#!/usr/bin/env python
"""Reproduce all figures (Pareto frontier, per-action usage, ablation comparison) from evaluation JSONs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_rag_rl.eval.plots import (
    plot_ablation_comparison,
    plot_action_usage,
    plot_pareto_curve,
)
from adaptive_rag_rl.utils.config import load_config


def _label_run(s: dict[str, Any]) -> str:
    if s.get("ablate_confidence"):
        return f"RL w/o Confidence (λ={s['lambda_cost']:g})"
    if s.get("ablate_rewrite"):
        return f"RL w/o Rewrite (λ={s['lambda_cost']:g})"
    msteps = int(s.get("max_steps", 5))
    if msteps != 5:
        return f"RL max_steps={msteps} (λ={s['lambda_cost']:g})"
    return f"RL (λ={s['lambda_cost']:g})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Pareto & action usage figures")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--figures-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["project"]["output_dir"])
    eval_dir = out_dir / "eval"
    fig_dir = Path(args.figures_dir) if args.figures_dir else (out_dir / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    base_path = eval_dir / "baselines_summary.json"
    rl_path = eval_dir / "rl_summaries.json"

    baselines: list[dict[str, Any]] = []
    if base_path.exists():
        with open(base_path, "r", encoding="utf-8") as f:
            baselines = json.load(f)

    rl_runs: list[dict[str, Any]] = []
    if rl_path.exists():
        with open(rl_path, "r", encoding="utf-8") as f:
            rl_runs = json.load(f)

    for r in rl_runs:
        r["display_label"] = _label_run(r)

    # Filter main lambda-sweep runs (no feature ablations, standard max_steps=5) for Pareto frontier
    pareto_rl = [
        r
        for r in rl_runs
        if not r.get("ablate_confidence")
        and not r.get("ablate_rewrite")
        and int(r.get("max_steps", 5)) == 5
    ]
    if not pareto_rl:
        pareto_rl = rl_runs

    p1 = plot_pareto_curve(
        baseline_summaries=baselines,
        rl_summaries=pareto_rl,
        out_path=fig_dir / "pareto_f1_vs_chunks.png",
        cost_key="avg_chunks",
        metric_key="f1",
    )
    print(f"Saved Pareto plot: {p1}")

    p2 = plot_pareto_curve(
        baseline_summaries=baselines,
        rl_summaries=pareto_rl,
        out_path=fig_dir / "pareto_f1_vs_total_cost.png",
        cost_key="avg_cost",
        metric_key="f1",
    )
    print(f"Saved composite-cost Pareto plot: {p2}")

    # Action usage across RL runs + random & multi-hop baseline
    selected_for_actions = [
        b
        for b in baselines
        if b["policy"] in {"fixed_top5", "rewrite_retrieve_rerank", "random_policy"}
    ] + rl_runs
    if selected_for_actions:
        p3 = plot_action_usage(
            summaries=selected_for_actions,
            out_path=fig_dir / "action_usage_distribution.png",
        )
        print(f"Saved action distribution plot: {p3}")

    if len(rl_runs) >= 2:
        p4 = plot_ablation_comparison(
            ablation_summaries=rl_runs,
            out_path=fig_dir / "ablations_comparison.png",
        )
        print(f"Saved ablation comparison plot: {p4}")


if __name__ == "__main__":
    main()
