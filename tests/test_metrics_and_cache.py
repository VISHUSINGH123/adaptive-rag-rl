"""Unit tests for HotpotQA evaluation metrics and SQLite DiskCache."""

from pathlib import Path

import pytest

from adaptive_rag_rl.utils.cache import DiskCache
from adaptive_rag_rl.utils.metrics import (
    exact_match_score,
    f1_score,
    normalize_answer,
)


def test_normalize_and_em() -> None:
    assert normalize_answer("The Apple, Inc.") == "apple inc"
    assert exact_match_score("The Scott Derrickson!", "scott derrickson") == 1.0
    assert exact_match_score("Ed Wood", "Scott Derrickson") == 0.0


def test_hotpotqa_f1_yes_no_rule() -> None:
    # yes/no answers must match strictly under HotpotQA rules
    assert f1_score("yes", "yes")[0] == 1.0
    assert f1_score("yes it is", "yes")[0] == 0.0
    f1, prec, rec = f1_score("New York City", "New York")
    assert f1 == pytest.approx(2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0))
    assert prec == pytest.approx(2 / 3)
    assert rec == pytest.approx(1.0)


def test_disk_cache_persistence_and_keying(tmp_path: Path) -> None:
    db_file = tmp_path / "test_cache.sqlite"
    cache = DiskCache(db_file)

    k1 = DiskCache.make_key(
        "generate_answer",
        question="Who directed Inception?",
        chunk_ids=["chunk_001", "chunk_004"],
    )
    k2 = DiskCache.make_key(
        "generate_answer",
        question="Who directed Inception?",
        chunk_ids=["chunk_004", "chunk_001"],
    )
    assert k1 != k2  # chunk order matters for generation context

    assert cache.get(k1) is None
    cache.set(k1, {"answer": "Christopher Nolan", "confidence": 0.94}, namespace="gen")
    hit = cache.get(k1)
    assert hit is not None
    assert hit["answer"] == "Christopher Nolan"
    assert cache.stats()["hits"] == 1
    assert cache.stats()["misses"] == 1
    cache.close()

    # Re-open from disk and confirm persistence
    cache2 = DiskCache(db_file)
    assert cache2.get(k1)["confidence"] == pytest.approx(0.94)
    cache2.close()
