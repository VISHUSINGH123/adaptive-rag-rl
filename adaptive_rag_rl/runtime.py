"""Shared runtime builder to instantiate dataset, disk cache, retriever, generator, and RagEnv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from adaptive_rag_rl.data.hotpotqa import HotpotDatasetBundle, QAExample, load_or_build_hotpotqa
from adaptive_rag_rl.env.rag_env import RagEnv
from adaptive_rag_rl.generator.judge import OptionalAPIJudge
from adaptive_rag_rl.generator.llm import OpenLLMGenerator
from adaptive_rag_rl.retriever.hybrid import RetrieverHub
from adaptive_rag_rl.utils.cache import DiskCache


@dataclass
class RuntimeComponents:
    bundle: HotpotDatasetBundle
    cache: DiskCache
    retriever: RetrieverHub
    generator: OpenLLMGenerator
    judge: OptionalAPIJudge


def build_runtime(cfg: dict[str, Any]) -> RuntimeComponents:
    """Instantiate data bundle, SQLite DiskCache, RetrieverHub, and OpenLLMGenerator from config."""
    proj_cfg = cfg["project"]
    data_cfg = cfg["data"]
    ret_cfg = cfg["retriever"]
    gen_cfg = cfg["generator"]

    bundle = load_or_build_hotpotqa(
        data_dir=data_cfg["data_dir"],
        train_size=int(data_cfg["train_size"]),
        val_size=int(data_cfg["val_size"]),
        test_size=int(data_cfg["test_size"]),
        seed=int(proj_cfg.get("seed", 42)),
        dataset_name=str(data_cfg.get("dataset_name", "hotpotqa/hotpot_qa")),
        dataset_config=str(data_cfg.get("dataset_config", "distractor")),
    )

    cache = DiskCache(proj_cfg["cache_path"])

    retriever = RetrieverHub(
        corpus=bundle.corpus,
        cache=cache,
        mode=str(ret_cfg.get("mode", "hybrid")),
        dense_model=str(ret_cfg.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2")),
        reranker_model=str(ret_cfg.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
        index_dir=ret_cfg.get("index_dir"),
        batch_size=int(ret_cfg.get("batch_size", 64)),
    )

    generator = OpenLLMGenerator(
        cache=cache,
        model_name=str(gen_cfg.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct")),
        device=str(gen_cfg.get("device", "auto")),
        dtype=str(gen_cfg.get("dtype", "auto")),
        max_new_tokens_answer=int(gen_cfg.get("max_new_tokens_answer", 32)),
        max_new_tokens_rewrite=int(gen_cfg.get("max_new_tokens_rewrite", 36)),
        max_context_chunks=int(gen_cfg.get("max_context_chunks", 10)),
    )

    judge = OptionalAPIJudge(
        cache=cache,
        enabled=bool(gen_cfg.get("use_api_judge", False)),
        model=str(gen_cfg.get("api_judge_model", "gpt-4o-mini")),
    )

    return RuntimeComponents(
        bundle=bundle,
        cache=cache,
        retriever=retriever,
        generator=generator,
        judge=judge,
    )


def make_env(
    examples: list[QAExample],
    runtime: RuntimeComponents,
    env_cfg: dict[str, Any],
    sequential_eval: bool = False,
    seed: int = 42,
) -> RagEnv:
    """Create a configured RagEnv instance sharing the runtime's retriever, generator, and cache."""
    return RagEnv(
        examples=examples,
        retriever=runtime.retriever,
        generator=runtime.generator,
        judge=runtime.judge,
        max_steps=int(env_cfg.get("max_steps", 5)),
        max_chunks=int(env_cfg.get("max_chunks", 20)),
        reward_metric=str(env_cfg.get("reward_metric", "f1")),
        lambda_cost=float(env_cfg.get("lambda_cost", 0.015)),
        chunk_cost=float(env_cfg.get("chunk_cost", 0.20)),
        rewrite_cost=float(env_cfg.get("rewrite_cost", 1.50)),
        rerank_cost=float(env_cfg.get("rerank_cost", 0.50)),
        compute_initial_draft=bool(env_cfg.get("compute_initial_draft", True)),
        ablate_confidence=bool(env_cfg.get("ablate_confidence", False)),
        ablate_rewrite=bool(env_cfg.get("ablate_rewrite", False)),
        sequential_eval=sequential_eval,
        seed=seed,
    )
