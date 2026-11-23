"""YAML config loading with _base_ inheritance and dotted CLI overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(
    base: dict[str, Any], override: dict[str, Any]
) -> dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    merged = deepcopy(base)
    for key, val in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(val, dict)
        ):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = deepcopy(val)
    return merged


def _parse_scalar(raw: str) -> Any:
    """Parse a scalar CLI override string via YAML safe_load."""
    return yaml.safe_load(raw)


def _apply_dotted_override(cfg: dict[str, Any], expr: str) -> None:
    """Apply a 'section.key=value' override to cfg in-place."""
    if "=" not in expr:
        raise ValueError(
            f"Invalid override '{expr}'; expected key=value format."
        )
    dotted_key, raw_val = expr.split("=", 1)
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid override key in '{expr}'.")

    cursor: dict[str, Any] = cfg
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = _parse_scalar(raw_val)


def load_config(
    path: str | Path, overrides: list[str] | None = None
) -> dict[str, Any]:
    """Load YAML config with relative _base_ inheritance and overrides."""
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    base_ref = raw_cfg.pop("_base_", None)
    if base_ref is not None:
        base_paths = (
            [base_ref] if isinstance(base_ref, (str, Path)) else list(base_ref)
        )
        merged: dict[str, Any] = {}
        for ref in base_paths:
            parent_cfg = load_config((cfg_path.parent / ref).resolve())
            merged = _deep_merge(merged, parent_cfg)
        cfg = _deep_merge(merged, raw_cfg)
    else:
        cfg = raw_cfg

    if overrides:
        for expr in overrides:
            _apply_dotted_override(cfg, expr)
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """Write a resolved configuration dictionary to YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, default_flow_style=False)
    return out_path
