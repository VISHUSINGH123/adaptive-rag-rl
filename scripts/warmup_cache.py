#!/usr/bin/env python
"""Pre-populate DiskCache for standard trajectory states on train/val/test splits.

Pre-caching common (question, chunk_ids) states once before running multi-seed /
multi-lambda / ablation PPO sweeps eliminates >90% of redundant CPU LLM calls during
stochastic policy exploration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_rag_rl.baselines.policies import (
    AlwaysRewriteRetrieveRerankPolicy,
    FixedTopKPolicy,
    NoRetrievalPolicy,
)
from adaptive_rag_rl.eval.evaluator import evaluate_policy
from adaptive_rag_rl.runtime import build_runtime, make_env
from adaptive_rag_rl.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm up SQLite DiskCache across train & val splits")
    parser.add_argument("--config", type=str, default="configs/dev_50.yaml")
    parser.add_argument("--include-rewrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rt = build_runtime(cfg)

    policies = [
        NoRetrievalPolicy(),
        FixedTopKPolicy(3),
        FixedTopKPolicy(5),
        FixedTopKPolicy(10),
    ]
    if args.include_rewrite:
        policies.append(AlwaysRewriteRetrieveRerankPolicy())

    for split_name, split_examples in [
        ("train", rt.bundle.train),
        ("val", rt.bundle.val),
    ]:
        env = make_env(split_examples, rt, cfg["env"], sequential_eval=True)
        for pol in tqdm(policies, desc=f"Warming {split_name} cache"):
            evaluate_policy(pol, env, show_progress=True)

    print("Warmup complete. Disk cache stats:", rt.cache.stats())
    rt.cache.close()


if __name__ == "__main__":
    main()
