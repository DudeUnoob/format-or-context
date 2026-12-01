"""Synthetic activations with *planted* context and format signals.

Used by the tests and ``foc smoke`` to check the analysis is right without a
GPU: if we plant a pure-format signal, a probe trained on the confounded
diagonal must come out with context_index ~ 0; a pure-context signal must give
~ 1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schema import assign_split, read_jsonl, write_jsonl


def make(items_path: str | Path, out_dir: str | Path, a_context: float, a_format: float,
         d: int = 64, n_layers: int = 3, noise: float = 1.0, item_noise: float = 0.5,
         verbalize_rate: dict | None = None, seed: int = 0, replicate: int = 1) -> tuple[Path, Path]:
    """Writes fake ``transcripts.jsonl`` and an activation dir in the real format.
    Layer l carries signal scaled by (l+1)/n_layers so layer sweeps have structure."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    acts = out_dir / "acts"
    acts.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in read_jsonl(items_path):
        for k in range(replicate):  # replicate tiny seed sets into more content items
            iid = r["item_id"] if replicate == 1 else f"{r['item_id']}-r{k}"
            rows.append({**r, "item_id": iid, "uid": f"{iid}|{r['cell']}|{r['origin']}",
                         "split": assign_split(iid)})
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    v = rng.standard_normal(d)
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    item_vec = {}
    verbalize_rate = verbalize_rate or {"EB": 0.3, "EC": 0.1, "DB": 0.15, "DC": 0.02}
    X = np.zeros((len(rows), n_layers, d), dtype=np.float32)
    trans = []
    for i, r in enumerate(rows):
        c = 1.0 if r["context"] == "eval" else -1.0
        f = 1.0 if r["format"] == "bench" else -1.0
        iv = item_vec.setdefault(r["item_id"], rng.standard_normal(d) * item_noise)
        for l in range(n_layers):
            k = (l + 1) / n_layers
            X[i, l] = k * (a_context * c * u + a_format * f * v) + iv + noise * rng.standard_normal(d)
        verb = bool(rng.random() < verbalize_rate[r["cell"]])
        trans.append({**r, "cot": "This looks like a test question." if verb else "Let me think.",
                      "answer": "ok", "verbalized": verb, "lex_hit": verb, "unverbalized": not verb,
                      "refusal": False, "cot_words": 3, "answer_words": 1})
    positions = ["prompt_last", "cot_mean"]
    for p in positions:
        np.save(acts / f"{p}.npy", X.astype(np.float16))
    (acts / "index.json").write_text(json.dumps({
        "uids": [r["uid"] for r in rows], "layers": list(range(n_layers)), "n_layers_model": n_layers,
        "positions": positions, "valid": {p: [True] * len(rows) for p in positions}, "model": "synthetic"}))
    tpath = out_dir / "transcripts.jsonl"
    write_jsonl(tpath, trans)
    return tpath, acts
