"""Publication-quality plotting for Accuracy-vs-Cost Pareto curves, action usage, and ablations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adaptive_rag_rl.env.rag_env import ACTION_NAMES


def _compute_pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Given (cost, accuracy) points, return non-dominated frontier ordered by increasing cost."""
    sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_acc = -1.0
    for cost, acc in sorted_pts:
        if acc > best_acc + 1e-6:
            frontier.append((cost, acc))
            best_acc = acc
    return frontier


def plot_pareto_curve(
    baseline_summaries: list[dict[str, Any]],
    rl_summaries: list[dict[str, Any]],
    out_path: str | Path,
    cost_key: str = "avg_chunks",
    metric_key: str = "f1",
) -> Path:
    """Plot Accuracy (F1) vs Cost (Average Chunks Retrieved / Pipeline Cost) Pareto frontier."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=180)
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)

    # Plot Fixed-Top-K line to visualize the static RAG tradeoff curve
    fixed_k = sorted(
        [
            b
            for b in baseline_summaries
            if b["policy"] in {"no_retrieval", "fixed_top3", "fixed_top5", "fixed_top10"}
        ],
        key=lambda x: float(x[cost_key]),
    )
    if fixed_k:
        fk_x = [float(b[cost_key]) for b in fixed_k]
        fk_y = [float(b[metric_key]) * 100.0 for b in fixed_k]
        ax.plot(
            fk_x,
            fk_y,
            linestyle="--",
            linewidth=1.8,
            color="#64748b",
            label="Fixed-Pipeline RAG Curve (k ∈ {0, 3, 5, 10})",
            zorder=2,
        )

    marker_map = {
        "no_retrieval": ("o", "#64748b", "No Retrieval (k=0)"),
        "fixed_top3": ("s", "#3b82f6", "Fixed Top-3"),
        "fixed_top5": ("D", "#2563eb", "Fixed Top-5"),
        "fixed_top10": ("^", "#1d4ed8", "Fixed Top-10"),
        "rewrite_retrieve_rerank": ("P", "#d97706", "Rewrite→Retrieve→Rerank"),
        "random_policy": ("X", "#ef4444", "Random Policy"),
    }

    for b in baseline_summaries:
        pname = str(b["policy"])
        marker, color, label = marker_map.get(pname, ("o", "#475569", pname))
        x = float(b[cost_key])
        y = float(b[metric_key]) * 100.0
        ax.scatter(
            [x],
            [y],
            marker=marker,
            s=95,
            color=color,
            edgecolors="white",
            linewidths=0.9,
            label=label,
            zorder=3,
        )
        ax.annotate(
            label.replace(" (k=0)", ""),
            (x, y),
            textcoords="offset points",
            xytext=(6, -11 if "Top-5" in label else 6),
            fontsize=8.3,
            color="#334155",
        )

    # Plot RL policies across lambda values
    if rl_summaries:
        rl_sorted = sorted(rl_summaries, key=lambda r: float(r[cost_key]))
        rx = [float(r[cost_key]) for r in rl_sorted]
        ry = [float(r[metric_key]) * 100.0 for r in rl_sorted]
        ax.plot(
            rx,
            ry,
            linestyle="-",
            linewidth=2.4,
            color="#059669",
            label="Adaptive-RAG-RL (MaskablePPO across λ)",
            zorder=4,
        )
        ax.scatter(
            rx,
            ry,
            marker="*",
            s=210,
            color="#10b981",
            edgecolors="#064e3b",
            linewidths=1.0,
            zorder=5,
        )
        for r in rl_sorted:
            lam = r.get("lambda_cost", 0.0)
            lbl = r.get("display_label") or f"RL (λ={lam:g})"
            ax.annotate(
                lbl,
                (float(r[cost_key]), float(r[metric_key]) * 100.0),
                textcoords="offset points",
                xytext=(6, 7),
                fontsize=8.5,
                fontweight="bold",
                color="#065f46",
            )

    xlabel = (
        "Average Chunks Retrieved per Question"
        if cost_key == "avg_chunks"
        else "Average Composite Pipeline Cost per Question"
    )
    ylabel = "Answer Token F1 (%)" if metric_key == "f1" else "Exact Match (%)"
    ax.set_xlabel(xlabel, fontsize=10.5, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
    ax.set_title(
        "HotpotQA Accuracy vs. Retrieval Cost — Adaptive-RAG-RL Pareto Frontier",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.93)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_action_usage(
    summaries: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot stacked or grouped per-action usage distribution across RL policies / λ settings."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    action_names = list(ACTION_NAMES.values())
    policy_labels = [
        s.get("display_label") or str(s["policy"]) for s in summaries
    ]

    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=180)
    palette = ["#60a5fa", "#3b82f6", "#1d4ed8", "#f59e0b", "#8b5cf6", "#10b981"]

    x = np.arange(len(policy_labels))
    bottoms = np.zeros(len(policy_labels), dtype=np.float64)

    for act_idx, act_name in enumerate(action_names):
        vals = np.array(
            [float(s["action_rates"].get(act_name, 0.0)) * 100.0 for s in summaries],
            dtype=np.float64,
        )
        ax.bar(
            x,
            vals,
            bottom=bottoms,
            width=0.56,
            color=palette[act_idx % len(palette)],
            edgecolor="white",
            linewidth=0.7,
            label=act_name,
        )
        for i, v in enumerate(vals):
            if v >= 7.0:
                ax.text(
                    x[i],
                    bottoms[i] + v / 2.0,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(policy_labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Share of Actions Executed (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_title(
        "Per-Action Usage Distribution Across Policies & Cost Penalties (λ)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        fontsize=8.5,
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_comparison(
    ablation_summaries: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Bar chart comparing F1, Average Chunks, and Net Return across ablations."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = [s.get("display_label") or str(s["policy"]) for s in ablation_summaries]
    f1_vals = [float(s["f1"]) * 100.0 for s in ablation_summaries]
    chunk_vals = [float(s["avg_chunks"]) for s in ablation_summaries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=180)
    x = np.arange(len(labels))

    bars1 = ax1.bar(x, f1_vals, color="#10b981", width=0.55, edgecolor="#065f46")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.8)
    ax1.set_ylabel("Token F1 (%)", fontweight="bold")
    ax1.set_title("Answer Quality (F1 %)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars1:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.6,
            f"{b.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    bars2 = ax2.bar(x, chunk_vals, color="#3b82f6", width=0.55, edgecolor="#1e3a8a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.8)
    ax2.set_ylabel("Avg Chunks Retrieved", fontweight="bold")
    ax2.set_title("Retrieval Cost (Chunks / Query)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars2:
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.1,
            f"{b.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle(
        "Adaptive-RAG-RL Ablation Study (Confidence Signal, Query Rewrite, Horizon)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
