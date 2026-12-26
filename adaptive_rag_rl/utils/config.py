"""YAML configuration loading and deep override merging."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into a copy of base."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_config(
    config_path: str | Path,
    override_paths: list[str | Path] | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load base YAML config, apply optional override YAMLs, and apply dot-key CLI overrides."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    for ov_path in override_paths or []:
        with open(ov_path, "r", encoding="utf-8") as f:
            ov = yaml.safe_load(f) or {}
        cfg = deep_merge(cfg, ov)

    if cli_overrides:
        for dot_key, value in cli_overrides.items():
            if value is None:
                continue
            parts = dot_key.split(".")
            cursor = cfg
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = value

    return cfg
