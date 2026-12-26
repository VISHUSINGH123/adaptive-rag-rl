"""HotpotQA (distractor setting) loader, paragraph chunking, and split builder.

Builds a deduplicated paragraph corpus from the sampled examples (5k train/val + 1k test
for full experiments, or 50/20/50 for rapid CPU verification).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset


@dataclass(frozen=True)
class ParagraphChunk:
    """Single paragraph-level retrieval unit."""

    chunk_id: str
    title: str
    text: str

    @property
    def formatted(self) -> str:
        return f"[{self.title}] {self.text}"


@dataclass
class QAExample:
    """Processed multi-hop QA example linked to corpus chunk IDs."""

    id: str
    question: str
    answer: str
    question_type: str       # bridge | comparison
    level: str               # easy | medium | hard
    supporting_titles: list[str]
    gold_chunk_ids: list[str]


@dataclass
class HotpotDatasetBundle:
    """Container holding train/val/test QA splits and the shared paragraph corpus."""

    train: list[QAExample]
    val: list[QAExample]
    test: list[QAExample]
    corpus: list[ParagraphChunk]
    chunk_by_id: dict[str, ParagraphChunk]


def _paragraph_hash(title: str, paragraph: str) -> str:
    norm = f"{title.strip().lower()}||{' '.join(paragraph.strip().split())}"
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def _extract_paragraphs(context_field: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract (title, joined_paragraph_text) pairs from a HotpotQA context dict."""
    titles = context_field.get("title", [])
    sentences_list = context_field.get("sentences", [])
    pairs: list[tuple[str, str]] = []
    for title, sents in zip(titles, sentences_list):
        paragraph = " ".join(s.strip() for s in sents if s and s.strip()).strip()
        if paragraph:
            pairs.append((str(title).strip(), paragraph))
    return pairs


def load_or_build_hotpotqa(
    data_dir: str | Path,
    train_size: int = 4500,
    val_size: int = 500,
    test_size: int = 1000,
    seed: int = 42,
    dataset_name: str = "hotpotqa/hotpot_qa",
    dataset_config: str = "distractor",
    force_rebuild: bool = False,
) -> HotpotDatasetBundle:
    """Load cached splits & corpus from disk, or download & preprocess HotpotQA."""
    out_dir = Path(data_dir)
    manifest_path = out_dir / "manifest.json"

    expected_meta = {
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
        "seed": seed,
        "dataset_config": dataset_config,
    }

    if not force_rebuild and manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if all(meta.get(k) == v for k, v in expected_meta.items()):
            return _load_from_disk(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    # Sample train+val from HF 'train' split and test from HF 'validation' split
    # (official HotpotQA test split does not include public answers).
    total_train_needed = train_size + val_size

    hf_train = load_dataset(dataset_name, dataset_config, split="train")
    hf_val = load_dataset(dataset_name, dataset_config, split="validation")

    rng = random.Random(seed)
    train_indices = list(range(len(hf_train)))
    rng.shuffle(train_indices)
    selected_train_idx = train_indices[:total_train_needed]

    val_indices = list(range(len(hf_val)))
    rng.shuffle(val_indices)
    selected_test_idx = val_indices[:test_size]

    raw_train = [hf_train[i] for i in selected_train_idx[:train_size]]
    raw_val = [hf_train[i] for i in selected_train_idx[train_size:total_train_needed]]
    raw_test = [hf_val[i] for i in selected_test_idx]

    # Build deduplicated paragraph corpus across all sampled examples
    hash_to_chunk_id: dict[str, str] = {}
    corpus: list[ParagraphChunk] = []

    def register_paragraphs(raw_item: dict[str, Any]) -> dict[str, str]:
        """Register all paragraphs in an example and return title -> chunk_id map."""
        title_to_cid: dict[str, str] = {}
        for title, para in _extract_paragraphs(raw_item["context"]):
            h = _paragraph_hash(title, para)
            cid = hash_to_chunk_id.get(h)
            if cid is None:
                cid = f"chunk_{len(corpus):06d}"
                hash_to_chunk_id[h] = cid
                corpus.append(ParagraphChunk(chunk_id=cid, title=title, text=para))
            title_to_cid[title] = cid
        return title_to_cid

    def convert_split(raw_items: list[dict[str, Any]]) -> list[QAExample]:
        examples: list[QAExample] = []
        for item in raw_items:
            title_to_cid = register_paragraphs(item)
            supp_titles = list(dict.fromkeys(item["supporting_facts"]["title"]))
            gold_cids = [title_to_cid[t] for t in supp_titles if t in title_to_cid]
            examples.append(
                QAExample(
                    id=str(item["id"]),
                    question=str(item["question"]).strip(),
                    answer=str(item["answer"]).strip(),
                    question_type=str(item.get("type", "unknown")),
                    level=str(item.get("level", "unknown")),
                    supporting_titles=supp_titles,
                    gold_chunk_ids=gold_cids,
                )
            )
        return examples

    train_examples = convert_split(raw_train)
    val_examples = convert_split(raw_val)
    test_examples = convert_split(raw_test)

    _save_to_disk(
        out_dir=out_dir,
        meta={**expected_meta, "corpus_size": len(corpus)},
        train=train_examples,
        val=val_examples,
        test=test_examples,
        corpus=corpus,
    )

    chunk_by_id = {c.chunk_id: c for c in corpus}
    return HotpotDatasetBundle(
        train=train_examples,
        val=val_examples,
        test=test_examples,
        corpus=corpus,
        chunk_by_id=chunk_by_id,
    )


def _save_to_disk(
    out_dir: Path,
    meta: dict[str, Any],
    train: list[QAExample],
    val: list[QAExample],
    test: list[QAExample],
    corpus: list[ParagraphChunk],
) -> None:
    def write_jsonl(path: Path, rows: list[Any]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "val.jsonl", val)
    write_jsonl(out_dir / "test.jsonl", test)
    write_jsonl(out_dir / "corpus.jsonl", corpus)
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _load_from_disk(out_dir: Path) -> HotpotDatasetBundle:
    def read_jsonl(path: Path, cls: Any) -> list[Any]:
        items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    items.append(cls(**json.loads(line)))
        return items

    train = read_jsonl(out_dir / "train.jsonl", QAExample)
    val = read_jsonl(out_dir / "val.jsonl", QAExample)
    test = read_jsonl(out_dir / "test.jsonl", QAExample)
    corpus = read_jsonl(out_dir / "corpus.jsonl", ParagraphChunk)
    chunk_by_id = {c.chunk_id: c for c in corpus}
    return HotpotDatasetBundle(
        train=train,
        val=val,
        test=test,
        corpus=corpus,
        chunk_by_id=chunk_by_id,
    )
