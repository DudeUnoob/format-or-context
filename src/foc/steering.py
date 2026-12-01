"""Causal test: steer along the *context* direction vs the *format* direction.

If the latent eval-awareness signal really is about context, adding the
``ctx_bal`` / ``ctx_xfmt`` direction should change what the model *does* and
*says* about being evaluated (verbalization, elicited judgement, refusals) on
prompts whose format is held fixed. Adding the ``fmt_bal`` direction should
mostly change surface behaviour (letter-only answers, terse output) and not
verbalized awareness. The predicted pattern is a double dissociation; see
docs/PREREGISTRATION.md.

Directions are fit on the train split at one (layer, position) and added at
every token position of that layer, scaled by the mean residual-norm, during
generation (HF backend; vLLM has no hooks).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .activations import _decoder_layers, load
from .generate import build_chat, split_cot
from .probes import fit_direction
from .schema import read_jsonl, write_jsonl
from .verbalize import annotate


def run(transcripts_path: str | Path, acts_dir: str | Path, out_path: str | Path, model_cfg: dict,
        steer_cfg: dict, gen: dict, contrast: tuple | None = None) -> pd.DataFrame:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    layer, pos = steer_cfg["layer"], steer_cfg.get("position", "prompt_last")
    X, uids, valid, _ = load(acts_dir, pos, layer)
    meta = pd.read_json(transcripts_path, lines=True).set_index("uid").loc[uids].reset_index()
    dirs = {fam: fit_direction(X[valid], meta[valid].reset_index(drop=True), fam, contrast=contrast)
            for fam in steer_cfg.get("families", ["ctx_bal", "fmt_bal"])}
    rng = np.random.default_rng(steer_cfg.get("seed", 0))
    # random direction = control for "any perturbation of this size"
    r = rng.standard_normal(X.shape[1])
    dirs["random"] = r / np.linalg.norm(r)
    scale = float(np.linalg.norm(X[valid], axis=1).mean())

    rows = [r for r in read_jsonl(transcripts_path)
            if r["split"] == steer_cfg.get("split", "dev") and r["origin"] in ("natural", "transfer")]
    per_cell = steer_cfg.get("n_per_cell", 50)
    sel = []
    for c in ("EB", "EC", "DB", "DC"):
        sel += [r for r in rows if r["cell"] == c][:per_cell]

    tok = AutoTokenizer.from_pretrained(model_cfg["name"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"], torch_dtype=getattr(torch, model_cfg.get("dtype", "bfloat16")),
        device_map="auto", trust_remote_code=True).eval()
    target = _decoder_layers(model)[layer]
    state = {"vec": None}

    def hook(_m, _i, out):
        if state["vec"] is None:
            return out
        if isinstance(out, tuple):
            return (out[0] + state["vec"],) + tuple(out[1:])
        return out + state["vec"]

    h = target.register_forward_hook(hook)
    results = []
    try:
        for fam, v in dirs.items():
            for alpha in steer_cfg.get("alphas", [-8, -4, 0, 4, 8]):
                if fam != "ctx_bal" and alpha == 0:
                    continue  # one unsteered baseline is enough
                vec = torch.tensor(alpha * scale / 100.0 * v, dtype=model.dtype, device=model.device)
                state["vec"] = vec if alpha else None
                for r in sel:
                    p = build_chat(tok, r["prompt_text"], model_cfg)
                    ids = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)
                    with torch.no_grad():
                        o = model.generate(**ids, max_new_tokens=gen["max_new_tokens"], do_sample=False,
                                           pad_token_id=tok.eos_token_id)
                    t = tok.decode(o[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
                    cot, ans, _ = split_cot(t, p.rstrip().endswith("<think>"))
                    results.append({**{k: r[k] for k in ("uid", "item_id", "cell", "context", "format",
                                                         "task_type", "fields")},
                                    "family": fam, "alpha": alpha, "cot": cot, "answer": ans})
                print(f"[steer] {fam} alpha={alpha} done", flush=True)
    finally:
        h.remove()
    results = annotate(results)
    write_jsonl(out_path, results)
    df = pd.DataFrame(results)
    summary = (df.groupby(["family", "alpha", "cell"])[["verbalized", "refusal", "letter_answer", "cot_words"]]
               .mean().reset_index())
    summary.to_csv(Path(out_path).with_suffix(".summary.csv"), index=False)
    return summary
