from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load YAML; ``overrides`` like ``model.name=Qwen/Qwen3-14B`` (values parsed as YAML)."""
    cfg = yaml.safe_load(Path(path).read_text())
    if "extends" in cfg:
        base = load_config(Path(path).parent / cfg.pop("extends"))
        cfg = _merge(base, cfg)
    for o in overrides or []:
        k, v = o.split("=", 1)
        cur = cfg
        *parents, leaf = k.split(".")
        for p in parents:
            cur = cur.setdefault(p, {})
        cur[leaf] = yaml.safe_load(v)
    return cfg


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def model_slug(name: str) -> str:
    return name.replace("/", "__")
