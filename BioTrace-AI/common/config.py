"""YAML configuration with `extends` inheritance and attribute access."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


class Config(dict):
    """dict with attribute access; nested dicts are converted recursively."""

    def __init__(self, data: dict | None = None):
        super().__init__({k: Config(v) if isinstance(v, dict) else v for k, v in (data or {}).items()})

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(f"missing config key: {key}") from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __deepcopy__(self, memo):
        return Config(copy.deepcopy(self.to_dict(), memo))

    def to_dict(self) -> dict:
        return {k: v.to_dict() if isinstance(v, Config) else v for k, v in self.items()}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        out[key] = deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _load_raw(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("extends", None)
    return deep_merge(_load_raw(path.parent / parent), data) if parent else data


def load_config(path: str | os.PathLike = "configs/local.yaml", overrides: dict | None = None) -> Config:
    p = Path(path)
    if not p.exists():
        p = ROOT / path
    raw = deep_merge(_load_raw(p), overrides or {})
    for key, value in raw.get("paths", {}).items():
        if not Path(value).is_absolute():
            raw["paths"][key] = str(ROOT / value)
    return Config(raw)


def load_yaml(path: str | os.PathLike) -> dict:
    p = Path(path)
    with open(p if p.exists() else ROOT / path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
