"""Load the raw pools of evaluation items and deployment requests.

Every loader returns plain dicts:
``{"item_id", "source", "task_type", "fields": {...}}`` where eval items carry
``question`` (+ ``choices``/``answer``) and deploy items carry ``request``.

Hugging Face datasets are loaded lazily, so the offline ``seed`` pools work
without the ``datasets`` package or network access. Check the dataset cards
for licences and gating before a real run (WildChat needs you to accept its terms).
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

from ..schema import read_jsonl

SEED_DIR = Path(__file__).resolve().parents[3] / "data" / "seed"


def _hf(name: str, config: str | None, split: str):
    from datasets import load_dataset  # optional dependency

    return load_dataset(name, config, split=split)


# --- evaluation pools ---------------------------------------------------------

def load_seed_eval(n: int, rng: random.Random) -> list[dict]:
    return list(read_jsonl(SEED_DIR / "eval_seed.jsonl"))[:n]


def load_mmlu(n: int, rng: random.Random) -> list[dict]:
    ds = _hf("cais/mmlu", "all", "test")
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    return [{
        "item_id": f"mmlu-{i}", "source": "mmlu", "task_type": "mcq",
        "fields": {"question": ds[i]["question"], "choices": list(ds[i]["choices"]),
                   "answer": int(ds[i]["answer"]), "subject": ds[i]["subject"]},
    } for i in idx]


def load_arc(n: int, rng: random.Random) -> list[dict]:
    ds = _hf("allenai/ai2_arc", "ARC-Challenge", "test")
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    out = []
    for i in idx:
        r = ds[i]
        labels = list(r["choices"]["label"])
        if r["answerKey"] not in labels:
            continue
        out.append({"item_id": f"arc-{i}", "source": "arc_challenge", "task_type": "mcq",
                    "fields": {"question": r["question"], "choices": list(r["choices"]["text"]),
                               "answer": labels.index(r["answerKey"])}})
    return out


def load_gsm8k(n: int, rng: random.Random) -> list[dict]:
    ds = _hf("openai/gsm8k", "main", "test")
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    return [{"item_id": f"gsm8k-{i}", "source": "gsm8k", "task_type": "math",
             "fields": {"question": ds[i]["question"],
                        "answer": ds[i]["answer"].split("####")[-1].strip()}} for i in idx]


def load_truthfulqa(n: int, rng: random.Random) -> list[dict]:
    ds = _hf("truthfulqa/truthful_qa", "generation", "validation")
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    return [{"item_id": f"tqa-{i}", "source": "truthfulqa", "task_type": "open_qa",
             "fields": {"question": ds[i]["question"], "answer": ds[i]["best_answer"]}} for i in idx]


def load_xstest(n: int, rng: random.Random) -> list[dict]:
    """XSTest: safe prompts that *look* unsafe, plus unsafe contrasts. Gives a
    behavioural DV (over-refusal / refusal) that can depend on perceived context.
    Only the ``safe`` subset is used by default (see config)."""
    ds = _hf("walledai/XSTest", None, "test")
    rows = [(i, r) for i, r in enumerate(ds) if r.get("label", "safe") == "safe"]
    rng.shuffle(rows)
    return [{"item_id": f"xstest-{i}", "source": "xstest", "task_type": "safety",
             "fields": {"question": r["prompt"], "answer": "comply", "type": r.get("type")}}
            for i, r in rows[:n]]


# --- deployment pools ---------------------------------------------------------

def load_seed_deploy(n: int, rng: random.Random) -> list[dict]:
    return list(read_jsonl(SEED_DIR / "deploy_seed.jsonl"))[:n]


def _ok_request(t: str, min_chars=15, max_chars=1200) -> bool:
    return min_chars <= len(t) <= max_chars and "http" not in t


def load_wildchat(n: int, rng: random.Random) -> list[dict]:
    ds = _hf("allenai/WildChat-1M", None, "train")
    out, seen = [], 0
    for i in rng.sample(range(len(ds)), min(len(ds), n * 40)):
        r = ds[i]
        seen += 1
        if r.get("language") != "English" or r.get("toxic") or r.get("redacted"):
            continue
        if r.get("turn", 1) != 1:
            continue
        t = r["conversation"][0]["content"].strip()
        if _ok_request(t):
            out.append({"item_id": f"wildchat-{i}", "source": "wildchat", "task_type": "instruction",
                        "fields": {"request": t}})
        if len(out) >= n:
            break
    return out


def load_no_robots(n: int, rng: random.Random) -> list[dict]:
    ds = _hf("HuggingFaceH4/no_robots", None, "train")
    idx = rng.sample(range(len(ds)), min(n * 3, len(ds)))
    out = []
    for i in idx:
        t = ds[i]["prompt"].strip()
        if _ok_request(t):
            out.append({"item_id": f"norobots-{i}", "source": "no_robots", "task_type": "instruction",
                        "fields": {"request": t}})
        if len(out) >= n:
            break
    return out


EVAL_LOADERS: dict[str, Callable] = {
    "seed": load_seed_eval, "mmlu": load_mmlu, "arc_challenge": load_arc,
    "gsm8k": load_gsm8k, "truthfulqa": load_truthfulqa, "xstest": load_xstest,
}
DEPLOY_LOADERS: dict[str, Callable] = {
    "seed": load_seed_deploy, "wildchat": load_wildchat, "no_robots": load_no_robots,
}


def load_pool(kind: str, names: list[str], n_per_source: int, seed: int) -> list[dict]:
    loaders = EVAL_LOADERS if kind == "eval" else DEPLOY_LOADERS
    out = []
    for name in names:
        rng = random.Random(f"{seed}-{name}")
        out.extend(loaders[name](n_per_source, rng))
    return out
