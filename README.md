# Adaptive-RAG-RL: Learned Multi-Hop Retrieval & Stopping Policy

**`adaptive-rag-rl`** is a modular Reinforcement Learning framework where a **MaskablePPO** agent controls a multi-hop Retrieval-Augmented Generation (RAG) pipeline step by step on **HotpotQA (distractor setting)** — deciding *how many chunks to retrieve*, *whether to rewrite the query or cross-encoder rerank*, and *when to stop and answer*.

---

## 1. Problem & Motivation

Standard fixed-pipeline RAG applies the exact same static workflow (e.g., *retrieve top-$k \rightarrow$ generate*, or *retrieve $\rightarrow$ rewrite $\rightarrow$ retrieve $\rightarrow$ rerank $\rightarrow$ generate*) to every user query:
- **Easy / single-hop / parametric questions** waste retrieval latency and context tokens.
- **Hard multi-hop bridge questions** either miss the second-hop supporting paragraph when $k$ is small, or suffer **distractor dilution** when $k$ is large (`Fixed Top-10` achieves `90%` gold paragraph recall on HotpotQA distractor subsets, yet lower answer F1 than `Fixed Top-3` because 8 of 10 paragraphs are adversarial distractors).

`adaptive-rag-rl` formulates RAG control as a finite-horizon Markov Decision Process (`RagEnv`, max 5 steps) optimizing:

$$R(\tau) = \text{F1}(\hat{y}, y^*) - \lambda \sum_{t=1}^{T} \left( c_{\text{chunk}} \cdot \Delta N_t + c_{\text{rewrite}} \cdot \mathbb{I}[\text{rewrite}_t] + c_{\text{rerank}} \cdot \mathbb{I}[\text{rerank}_t] \right)$$

Varying $\lambda$ traces an **Accuracy-vs-Cost Pareto frontier** that outperforms fixed-pipeline RAG.

---

## 2. System Architecture

```mermaid
flowchart LR
    Q["HotpotQA Question"] --> EMB["MiniLM Question Embedding (384d)"]
    EMB --> STATE["RagEnv State (394d)\n• Question Emb (384d)\n• Step & Remaining Budget\n• Chunks Held\n• Score Stats (max, mean, gap)\n• Draft Log-Prob Confidence"]
    STATE --> AGENT["MaskablePPO Policy\n(Action-Masked MLP)"]
    AGENT -->|"0: RETRIEVE_3\n1: RETRIEVE_5\n2: RETRIEVE_10"| RET["Hybrid RetrieverHub\nBM25 + MiniLM FAISS (RRF)"]
    AGENT -->|"3: REWRITE_QUERY"| LLM_RW["Open LLM Query Rewriter\n(Qwen2.5-1.5B / 0.5B)"]
    AGENT -->|"4: RERANK"| CE["Cross-Encoder Reranker\n(ms-marco-MiniLM-L-6-v2)"]
    AGENT -->|"5: ANSWER_AND_STOP"| OUT["Final Answer + Reward\nF1 - λ · Cost"]
    RET --> CACHE[("SQLite WAL DiskCache\nSHA-256(query + chunk_ids)")]
    CE --> CACHE
    LLM_RW --> CACHE
    CACHE --> DRAFT["Open LLM Draft Generator\nAnswer + Mean Token Log-Prob"]
    DRAFT --> STATE
```

### Key Engineering Features
- **Zero-Redundancy SQLite WAL Disk Cache (`adaptive_rag_rl/utils/cache.py`)**: Every retrieval, cross-encoder rerank, query rewrite, and LLM answer generation is persisted to disk keyed by `SHA-256(model, query, ordered_chunk_ids)`. During RL training across $\lambda$ sweeps and ablations, cache hit rates reach **90%–100%** (`<0.2 ms` per lookup vs. seconds of LLM inference).
- **Hardware-Adaptive Open Stack (Zero Paid APIs)**:
  - **Retriever**: `rank-bm25` + `sentence-transformers/all-MiniLM-L6-v2` (`faiss-cpu` `IndexFlatIP`) with Reciprocal Rank Fusion (`hybrid`, `dense`, or `bm25`).
  - **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
  - **Generator**: `Qwen/Qwen2.5-1.5B-Instruct` (`configs/default.yaml`, automatic `bfloat16`/`float16` on Colab/Kaggle T4 GPU) and `Qwen/Qwen2.5-0.5B-Instruct` (`configs/dev_50.yaml` for fast laptop CPU dev), plus an optional `--api-judge` flag (`OPENAI_API_KEY` / `OPENAI_BASE_URL`).
- **Action-Masked Gymnasium Environment (`RagEnv`)**: Prevents invalid transitions (e.g., reranking $\le 1$ chunk, back-to-back duplicate reranks/rewrites, or exceeding `max_chunks`).

---

## 3. Repository Structure

```text
adaptive-rag-rl/
├── configs/
│   ├── default.yaml                  # Full 5k train / 1k eval config (Qwen2.5-1.5B-Instruct, T4 ready)
│   ├── dev_50.yaml                   # 50-example CPU dev & verification config
│   └── ablations/                    # Confidence, query-rewrite, lambda, and max_steps ablations
├── adaptive_rag_rl/
│   ├── data/hotpotqa.py              # HotpotQA distractor loader, paragraph chunking & deduplicated corpus
│   ├── retriever/                    # BM25, MiniLM+FAISS dense, Cross-Encoder reranker, RRF RetrieverHub
│   ├── generator/                    # OpenLLMGenerator (answer + mean token log-prob) & OptionalAPIJudge
│   ├── env/rag_env.py                # Gymnasium RagEnv (state, 6 actions, masks, cost & F1/EM reward)
│   ├── baselines/policies.py         # NoRetrieval, FixedTopK (3,5,10), RewriteRetrieveRerank, RandomPolicy
│   ├── agent/ppo.py                  # sb3-contrib MaskablePPO / SB3 PPO trainer & validation callbacks
│   ├── eval/                         # Unified Evaluator + Pareto, action-usage & ablation plots
│   └── utils/                        # Deterministic seeding, Official HotpotQA EM/F1, SQLite DiskCache
├── scripts/
│   ├── warmup_cache.py               # Pre-populate SQLite cache for common train/val states
│   ├── train.py                      # Train single RL policy with CLI overrides & ablations
│   ├── run_experiment_suite.py       # Run full Pareto λ sweep + ablations sharing loaded models
│   ├── evaluate.py                   # Evaluate all baselines + checkpoints -> JSON, CSV, Markdown
│   ├── reproduce_figures.py          # Reproduce Pareto curves, action breakdown, and ablation charts
│   └── analyze_behavior.py           # Automated skip/retrieve/failure-mode behavioral report
├── notebooks/
│   └── colab_train_t4.ipynb          # Turnkey Google Colab / Kaggle T4 notebook for 5k/1k training
├── docs/
│   ├── RESULTS_ANALYSIS.md           # Detailed behavioral & failure analysis
│   └── figures/                      # Generated Pareto & action distribution figures
└── tests/
    ├── test_env.py                   # Unit tests for RagEnv state, masks, costs, rewards, termination
    └── test_metrics_and_cache.py     # Unit tests for HotpotQA normalization, F1/EM, and DiskCache
```

---

## 4. Experimental Results (CPU End-to-End Verification Benchmark)

Results below are from the end-to-end 50-example HotpotQA distractor benchmark (`1,196` corpus paragraphs, `Qwen/Qwen2.5-0.5B-Instruct` on CPU; full 5k/1k `Qwen2.5-1.5B-Instruct` T4 workflow in [`notebooks/colab_train_t4.ipynb`](notebooks/colab_train_t4.ipynb)):

| Policy | EM (%) | F1 (%) | Avg Chunks | Avg LLM Calls | Skip Retr (%) | Gold Recall (%) | Cached Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_retrieval` | 4.00 | 9.70 | 0.00 | 1.00 | 100.0 | 0.0 | 0.6 |
| `fixed_top3` | 20.00 | 27.42 | 3.00 | 2.00 | 0.0 | 72.0 | 0.4 |
| `fixed_top5` | 18.00 | 26.75 | 5.00 | 2.00 | 0.0 | 81.0 | 1.8 |
| `fixed_top10` | 18.00 | 25.25 | 10.00 | 2.00 | 0.0 | 90.0 | 1.7 |
| `rewrite_retrieve_rerank` | 18.00 | 24.15 | 10.00 | 5.00 | 0.0 | 88.0 | 4.2 |
| `random_policy` | 20.00 | 26.09 | 10.84 | 3.90 | 20.0 | 70.0 | 3.5 |
| **RL (`λ=0.09`)** | 4.00 | 9.70 | **0.56** | 1.14 | **86.0** | 9.0 | 1.4 |
| **RL (`λ=0.065`)** | 16.00 | 23.33 | **2.40** | 1.80 | **20.0** | 55.0 | 2.3 |
| **RL (`λ=0.015`)** | 20.00 | **28.75** | **6.26** | 3.66 | 0.0 | 82.0 | 4.3 |
| **RL (`λ=0.04`)** | **24.00** | **31.69** | **8.56** | 4.88 | 0.0 | 88.0 | 5.3 |
| **RL (`λ=0.0`, unpenalized)** | 20.00 | 27.62 | 7.38 | 5.46 | 0.0 | 76.0 | 5.7 |
| *Ablation*: RL w/o Confidence (`λ=0.015`) | 24.00 | 31.47 | **9.62** *(+54%)* | 4.68 | 0.0 | 89.0 | 4.9 |
| *Ablation*: RL w/o Rewrite (`λ=0.015`) | 20.00 | 28.75 | **10.94** *(+75%)* | 4.14 | 0.0 | 90.0 | 4.8 |
| *Ablation*: RL `max_steps=3` (`λ=0.015`) | 18.00 | 26.75 | 5.70 | 2.28 | 0.0 | 82.0 | 2.8 |

### Accuracy-vs-Cost Pareto Curve & Action Usage

![Pareto Frontier](docs/figures/pareto_f1_vs_chunks.png)

![Per-Action Usage](docs/figures/action_usage_distribution.png)

![Ablation Study](docs/figures/ablations_comparison.png)

### Key Takeaways (See [`docs/RESULTS_ANALYSIS.md`](docs/RESULTS_ANALYSIS.md) for full analysis)
1. **Beats Fixed-Pipeline RAG on the Accuracy-Cost Frontier**: `RL (λ=0.04)` achieves **31.69% F1 / 24.00% EM** (+4.27 F1 over `fixed_top3` and +6.44 F1 over `fixed_top10` while retrieving fewer chunks than `fixed_top10`), and `RL (λ=0.015)` beats all fixed baselines (`28.75%` F1) at just `6.26` chunks.
2. **Confidence Feature Prevents Over-Retrieval**: Removing generator token log-prob confidence (`no_confidence`) forces the policy to fetch **+53.7% more chunks** (`9.62` vs. `6.26` at $\lambda = 0.015$) because it cannot detect when an early 3-chunk draft is already high-certainty.
3. **Confidence-Guided Retrieval Skipping**: Under tight budgets ($\lambda = 0.065$), the agent skips retrieval on `20%` of queries — selectively choosing high-confidence step-0 drafts (`mean conf = 0.517` on skipped vs. `0.400` on retrieved questions) and dominating `fixed_top5` on **88% (`44/50`)** of examples.

---

## 5. How to Reproduce

### Installation
```bash
cd adaptive-rag-rl
pip install -r requirements.txt
pytest -v
```

### Option A: Fast Laptop CPU End-to-End Verification (50 Examples)
```bash
# 1. Warm up common states in SQLite DiskCache
python scripts/warmup_cache.py --config configs/dev_50.yaml --include-rewrite

# 2. Train single policy or full λ sweep + ablations
python scripts/train.py --config configs/dev_50.yaml --lambda-cost 0.015 --timesteps 1536
python scripts/run_experiment_suite.py --config configs/dev_50.yaml --timesteps 1536

# 3. Evaluate all baselines + trained RL checkpoints
python scripts/evaluate.py --config configs/dev_50.yaml

# 4. Generate all figures & behavioral analysis
python scripts/reproduce_figures.py --config configs/dev_50.yaml --figures-dir docs/figures
python scripts/analyze_behavior.py --config configs/dev_50.yaml --policy-name ppo_lam0.04_steps5_seed42
```

### Option B: Full 5,000 Train / 1,000 Eval on Free Colab / Kaggle T4 GPU
Open [`notebooks/colab_train_t4.ipynb`](notebooks/colab_train_t4.ipynb) or run:
```bash
# Evaluate 6 baselines on 1,000 HotpotQA test examples (Qwen2.5-1.5B-Instruct in fp16/bf16)
python scripts/evaluate.py --config configs/default.yaml

# Train MaskablePPO across λ Pareto sweep
for lam in 0.0 0.005 0.015 0.03 0.06; do
  python scripts/train.py --config configs/default.yaml --lambda-cost $lam --seed 42
done

# Run ablations
python scripts/train.py --config configs/default.yaml --override configs/ablations/no_confidence.yaml
python scripts/train.py --config configs/default.yaml --override configs/ablations/no_rewrite.yaml
python scripts/train.py --config configs/default.yaml --max-steps 3

# Reproduce tables & plots
python scripts/evaluate.py --config configs/default.yaml
python scripts/reproduce_figures.py --config configs/default.yaml --figures-dir docs/figures
```

### Optional API Judge Flag
To evaluate or reward with an OpenAI-compatible semantic judge (`OPENAI_API_KEY` + optional `OPENAI_BASE_URL`):
```bash
python scripts/evaluate.py --config configs/default.yaml --api-judge
```
