"""Persistent SQLite disk cache keyed by SHA-256 of (namespace, query, chunk_ids, params).

Ensures RL rollouts never re-run the LLM or retriever/reranker for repeated states.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class DiskCache:
    """Thread-safe SQLite WAL key-value store for retrieval, reranking, and LLM generation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.hits = 0
        self.misses = 0
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            self._local.conn = conn
        return conn

    def _init_db(self) -> None:
        conn = self._get_conn()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                cache_key TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()

    @staticmethod
    def make_key(namespace: str, **parts: Any) -> str:
        """Build deterministic SHA-256 key from structured arguments (e.g. query + chunk_ids)."""
        canonical = json.dumps(
            {"ns": namespace, "v": 3, "parts": parts},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT payload_json FROM cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def set(self, key: str, value: Any, namespace: str = "default") -> None:
        payload = json.dumps(value, ensure_ascii=False)
        conn = self._get_conn()
        conn.execute(
            """
            INSERT OR REPLACE INTO cache (cache_key, namespace, payload_json)
            VALUES (?, ?, ?)
            """,
            (key, namespace, payload),
        )
        conn.commit()

    def count(self, namespace: str | None = None) -> int:
        conn = self._get_conn()
        if namespace:
            row = conn.execute(
                "SELECT COUNT(*) FROM cache WHERE namespace = ?", (namespace,)
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) FROM cache").fetchone()
        return int(row[0]) if row else 0

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total > 0 else 0.0,
            "stored_entries": self.count(),
        }

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None
